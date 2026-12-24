// SPDX-License-Identifier: MIT
#pragma once
/// \file runtime_mpc.hpp
/// Closed-loop model-predictive control on typed-in models (v0.6).
///
/// The controller plans with one compiled model. The plant is a second one, normally the same
/// source compiled with other parameter values, so model errors can be studied; it can also be
/// kicked. The planning horizon and the costs come from the model's `horizon` and `cost`
/// statements. No terminal cost is added: in receding mode the model needs a running state cost
/// (and preferably a `cost final`) that rewards reaching the target.
///
/// The solver instances are the ilqr<N, M> ones of runtime_opt.hpp, for N = 1 ... kMaxRuntimeDim
/// and M = 1 ... kMaxControls.

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <exception>
#include <functional>
#include <string>
#include <utility>
#include <vector>

#include "expr/model.hpp"
#include "opt/closed_loop.hpp"
#include "opt/mpc.hpp"
#include "runtime_opt.hpp"

namespace nds {

/// Adds dx to the plant state at the control step nearest to time t.
struct RuntimeKick {
    double t = 0.0;
    std::vector<double> dx;                      ///< one entry per state
};

/// Settings of a closed-loop run. Zero T or dt means "use the model's horizon".
struct RuntimeMpcConfig {
    double T = 0.0;                              ///< planning horizon
    double dt = 0.0;                             ///< control step
    double t0 = 0.0;
    double t1 = 10.0;                            ///< end of the simulation (ignored if shrinking: then t0 + T)
    std::vector<double> x0;                      ///< empty: the model's initial values
    bool use_limits = true;                      ///< apply the models' control limits
    bool shrinking = false;                      ///< fixed end time instead of a moving horizon
    std::size_t iters_per_step = 1;
    std::size_t first_iters = 1000;
    std::size_t replan_every = 1;
    std::vector<RuntimeKick> kicks;
    std::size_t max_plans = 0;                   ///< keep up to this many plans for display (0: none)
};

/// What the controller did at one control step.
struct RuntimeMpcStep {
    double solve_ms = 0.0;                       ///< 0 when the step only followed the gains
    double cost = 0.0;                           ///< cost of the current plan on the model
    std::size_t iterations = 0;
    bool replanned = false;
    bool fallback = false;
};

/// A plan made at step `step`: states at (step + i) * h, i = 0 ... rows - 1.
struct RuntimeMpcPlan {
    std::size_t step = 0;
    std::vector<double> x;                       ///< rows x dim, row-major
};

struct RuntimeMpcResult {
    std::size_t dim = 0, controls = 0;
    std::size_t horizon = 0;                     ///< planning horizon in steps
    double h = 0.0;
    std::vector<double> t;                       ///< K + 1 times
    std::vector<double> x;                       ///< plant states, (K + 1) x dim, row-major
    std::vector<double> u;                       ///< applied controls, K x controls, row-major
    std::vector<RuntimeMpcStep> steps;           ///< K entries; entry 0 is the first solve, made before the motion starts
    std::vector<RuntimeMpcPlan> plans;           ///< in time order
    std::string first_stop_reason;               ///< of the first solve
    bool first_converged = false;
    std::size_t fallbacks = 0;
    double running_cost = 0.0;                   ///< the model's running cost along the plant's motion
    bool success = false;                        ///< simulated to the end
    bool cancelled = false;
    std::string error;                           ///< set when the simulation could not start or the plant failed
    double wall_ms = 0.0;

    /// Solve times in ms of the re-solves after the first one, ascending (empty if there were none).
    std::vector<double> sorted_solve_ms() const {
        std::vector<double> v;
        for (std::size_t k = 1; k < steps.size(); ++k)
            if (steps[k].solve_ms > 0.0) v.push_back(steps[k].solve_ms);
        std::sort(v.begin(), v.end());
        return v;
    }
};

namespace detail {
template <std::size_t N, std::size_t M>
RuntimeMpcResult mpc_nm(const expr::Model& m, const expr::Model& plant, const RuntimeMpcConfig& c, const OptProblem& p,
                        std::size_t steps, const std::atomic<bool>* cancel, const std::function<void(double)>& progress) {
    RuntimeMpcResult r;
    r.dim = N;
    r.controls = M;
    r.horizon = p.steps;
    r.h = p.h;
    State<N> x0{};
    for (std::size_t i = 0; i < N; ++i) x0[i] = p.x0[i];
    std::vector<opt::Kick<N>> kicks;
    for (const auto& k : c.kicks) {
        opt::Kick<N> kick;
        kick.t = k.t;
        for (std::size_t i = 0; i < N; ++i) kick.dx[i] = k.dx[i];
        kicks.push_back(kick);
    }

    // The controller respects its own model's limits; the plant's actuators saturate at the plant's.
    const auto lim = c.use_limits ? model_limits<M>(m) : opt::ControlLimits<M>{};
    const auto plant_lim = c.use_limits ? model_limits<M>(plant) : opt::ControlLimits<M>{};
    opt::MpcOptions o;
    o.horizon = p.steps;
    o.mode = c.shrinking ? opt::HorizonMode::Shrinking : opt::HorizonMode::Receding;
    o.iters_per_step = c.iters_per_step;
    o.first_iters = c.first_iters;
    o.replan_every = c.replan_every;
    o.ilqr.cancel = cancel;
    const RuntimeControlledSystem<N, M> f{&m}, g{&plant};
    const RuntimeCost<N, M> cost{&m, p.h, 0.0};
    opt::MpcController<N, M, RuntimeControlledSystem<N, M>, RuntimeCost<N, M>> mpc(f, cost, p.h, lim, o);

    const std::size_t plan_stride = c.max_plans ? (steps + c.max_plans - 1) / c.max_plans : 0;
    std::size_t next_plan = 0;
    r.steps.reserve(steps);
    auto record = [&](std::size_t k, const opt::MpcStepInfo& info) {
        r.steps.push_back({info.solve_ms, info.cost, info.iterations, info.replanned, info.fallback});
        if (plan_stride && info.replanned && !info.fallback && k >= next_plan) {
            RuntimeMpcPlan pl;
            pl.step = k;
            for (const auto& s : mpc.plan().x) pl.x.insert(pl.x.end(), s.begin(), s.end());
            r.plans.push_back(std::move(pl));
            next_plan = k + plan_stride;
        }
    };
    auto controller = [&](std::size_t k, double t, const State<N>& x) {
        if (k == 0) {
            mpc.reset(t, x);
            r.first_stop_reason = mpc.last().stop_reason;
            r.first_converged = mpc.plan().success;
        }
        const Vec<double, M> u = plant_lim.clamp(mpc.step(t, x));
        record(k, mpc.last());
        r.running_cost += cost.running(k, t, x, u);
        if (progress) progress(static_cast<double>(k + 1) / static_cast<double>(steps));
        return u;
    };
    opt::ClosedLoopOptions co;
    co.cancel = cancel;
    const auto sim = opt::simulate_closed_loop<N, M>(g, controller, x0, c.t0, p.h, steps, kicks, co);
    r.t = sim.t;
    r.x.reserve(sim.x.size() * N);
    for (const auto& s : sim.x) r.x.insert(r.x.end(), s.begin(), s.end());
    r.u.reserve(sim.u.size() * M);
    for (const auto& s : sim.u) r.u.insert(r.u.end(), s.begin(), s.end());
    r.fallbacks = mpc.fallbacks();
    r.cancelled = sim.cancelled;
    if (!sim.ok) r.error = "the plant simulation failed at t = " + std::to_string(sim.t.back());
    r.success = sim.ok && !sim.cancelled;
    return r;
}

using MpcFn = RuntimeMpcResult (*)(const expr::Model&, const expr::Model&, const RuntimeMpcConfig&, const OptProblem&,
                                   std::size_t, const std::atomic<bool>*, const std::function<void(double)>&);

template <std::size_t N, std::size_t... J>
constexpr std::array<MpcFn, sizeof...(J)> make_mpc_row(std::index_sequence<J...>) {
    return {&mpc_nm<N, J + 1>...};
}
template <std::size_t... I>
constexpr auto make_mpc_table(std::index_sequence<I...>) {
    return std::array<std::array<MpcFn, expr::kMaxControls>, sizeof...(I)>{
        make_mpc_row<I + 1>(std::make_index_sequence<expr::kMaxControls>{})...};
}
} // namespace detail

/// Simulate `plant` under an MPC controller that plans with model `m`. Both models must have the
/// same states and controls. `progress` gets the simulated fraction after every control step;
/// `cancel` is checked at every step and iLQR iteration.
inline RuntimeMpcResult run_mpc(const expr::Model& m, const expr::Model& plant, const RuntimeMpcConfig& c,
                                const std::atomic<bool>* cancel = nullptr, const std::function<void(double)>& progress = {}) {
    RuntimeMpcResult r;
    r.dim = m.dim();
    r.controls = m.num_controls();
    const auto p = detail::make_opt_problem(m, c.T, c.dt, c.x0);
    if (!p.error.empty()) { r.error = p.error; return r; }
    if (plant.state_names() != m.state_names() || plant.control_names() != m.control_names()) {
        r.error = "the plant and the model must have the same states and controls";
        return r;
    }
    if (c.iters_per_step == 0 || c.first_iters == 0 || c.replan_every == 0) {
        r.error = "the iteration counts and the re-planning interval must be at least 1";
        return r;
    }
    const double count = c.shrinking ? static_cast<double>(p.steps) : std::round((c.t1 - c.t0) / p.h);
    if (!(count >= 1.0)) { r.error = "the simulation must last at least one control step"; return r; }
    if (count > 1e6) { r.error = "the simulation is longer than 10^6 control steps"; return r; }
    const auto steps = static_cast<std::size_t>(count);
    for (const auto& k : c.kicks) {
        if (k.dx.size() != m.dim()) { r.error = "a kick needs one entry per state"; return r; }
        const double s = std::round((k.t - c.t0) / p.h);
        if (!(s >= 0.0 && s <= count)) { r.error = "a kick lies outside the simulated time"; return r; }
    }
    static constexpr auto table = detail::make_mpc_table(std::make_index_sequence<kMaxRuntimeDim>{});
    const auto start = std::chrono::steady_clock::now();
    try {
        r = table[m.dim() - 1][m.num_controls() - 1](m, plant, c, p, steps, cancel, progress);
    } catch (const std::exception& e) {
        r.error = e.what();
    }
    r.wall_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    return r;
}

} // namespace nds
