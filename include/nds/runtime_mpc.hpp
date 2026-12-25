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
/// Sensors and estimation (v0.7): the controller can be given noisy or incomplete measurements, and
/// an extended Kalman filter (opt/estimator.hpp) can learn parameters of the model while it runs.
/// The filter differentiates a copy of the model in which those parameters are variables; the
/// controller's copy is compiled again with the new values at every step, so it plans at full speed.
///
/// The solver instances are the ilqr<N, M> ones of runtime_opt.hpp, for N = 1 ... kMaxRuntimeDim
/// and M = 1 ... kMaxControls.

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <functional>
#include <map>
#include <string>
#include <utility>
#include <vector>

#include "expr/model.hpp"
#include "opt/closed_loop.hpp"
#include "opt/estimator.hpp"
#include "opt/mpc.hpp"
#include "runtime_opt.hpp"

namespace nds {

/// Adds dx to the plant state at the control step nearest to time t.
struct RuntimeKick {
    double t = 0.0;
    std::vector<double> dx;                      ///< one entry per state
};

inline constexpr std::size_t kMaxEstimated = 4;  ///< parameters that can be estimated at once

/// A parameter to estimate online, starting from the model's own value.
struct RuntimeEstimate {
    std::string param;
    double sd = 0.0;                             ///< uncertainty of the first guess (standard deviation), > 0
    double lo = 0.0, hi = 0.0;                   ///< the estimate is kept within these bounds
    double rate = 0.0;                           ///< how fast it may change, per sqrt(s); 0: sd / 20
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
    // Sensors and estimation (v0.7). The filter runs when `estimate` or `measured` is given;
    // otherwise the controller uses the raw measurements. The filter is told the noise.
    std::vector<double> noise;                   ///< sensor noise per state (standard deviation); empty: exact
    std::vector<bool> measured;                  ///< per state; empty: all, without a filter
    std::uint64_t seed = 1;                      ///< of the noise
    std::vector<RuntimeEstimate> estimate;       ///< at most kMaxEstimated
};

/// What the controller did at one control step.
struct RuntimeMpcStep {
    double solve_ms = 0.0;                       ///< 0 when the step only followed the gains
    double warm_ms = 0.0;                        ///< parts of solve_ms (v0.8): warm-start rollouts,
    double derivs_ms = 0.0;                      ///< derivatives,
    double backward_ms = 0.0;                    ///< backward passes
    double search_ms = 0.0;                      ///< and line searches
    double estimate_ms = 0.0;                    ///< filter update and recompilation (0 without a filter)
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
    // filter (v0.7), empty unless it ran; K entries, made before the control of that step
    std::vector<std::string> estimated;          ///< names of the P estimated parameters
    std::vector<double> x_est;                   ///< estimated states, K x dim, row-major
    std::vector<double> p_est, p_sd;             ///< estimates and their standard deviations, K x P, row-major
    std::vector<double> nis;                     ///< normalised innovation squared; its mean is the number of sensors if the model is right
    std::size_t jumps = 0;                       ///< how often the filter assumed a kick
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

/// Adapter: a model compiled with free parameters, as f(t, x, u, p, dx). Entries of p beyond the
/// model's free parameters are ignored.
template <std::size_t N, std::size_t M, std::size_t P>
struct RuntimeParametricSystem {
    const expr::Model* model;
    template <class T>
    void operator()(double t, const Vec<T, N>& x, const Vec<T, M>& u, const Vec<T, P>& p, Vec<T, N>& dx) const {
        std::array<T, M + P> up;
        for (std::size_t i = 0; i < M; ++i) up[i] = u[i];
        for (std::size_t i = 0; i < P; ++i) up[M + i] = p[i];
        model->eval(t, x.data(), up.data(), dx.data());
    }
};

namespace detail {
/// Filter settings from the run's settings. Unused parameter slots have no uncertainty, so they
/// stay 0 and influence nothing; one P for all keeps the number of instances down.
template <std::size_t N>
opt::EstimatorOptions<N, kMaxEstimated> estimator_options(const expr::Model& m, const RuntimeMpcConfig& c) {
    opt::EstimatorOptions<N, kMaxEstimated> o;
    for (std::size_t i = 0; i < c.estimate.size(); ++i) {
        const auto& e = c.estimate[i];
        for (std::size_t j = 0; j < m.param_names().size(); ++j)
            if (m.param_names()[j] == e.param) o.p0[i] = m.param_values()[j];
        o.p_sd[i] = e.sd;
        o.p_rate[i] = e.rate > 0.0 ? e.rate : e.sd / 20.0;
        o.p_min[i] = e.lo;
        o.p_max[i] = e.hi;
    }
    for (std::size_t i = 0; i < N; ++i) {
        o.measured[i] = c.measured.empty() || c.measured[i];
        o.y_sd[i] = o.x_sd[i] = !c.noise.empty() && o.measured[i] ? c.noise[i] : 0.0;
        // model error: small beside the noise, but never zero, or the filter would stop listening
        o.x_rate[i] = std::max(0.05 * o.y_sd[i], 1e-4);
    }
    return o;
}

template <std::size_t N, std::size_t M>
RuntimeMpcResult mpc_nm(const expr::Model& m, const expr::Model& plant, const expr::Model* free, const RuntimeMpcConfig& c, const OptProblem& p,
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
    const RuntimeCost<N, M> cost{&m, p.h, 0.0};
    expr::Model current = m;   // the controller's model; gets the estimated values
    const RuntimeControlledSystem<N, M> f{&current}, g{&plant};
    const RuntimeCost<N, M> plan_cost{&current, p.h, 0.0};
    opt::MpcController<N, M, RuntimeControlledSystem<N, M>, RuntimeCost<N, M>> mpc(f, plan_cost, p.h, lim, o);

    const std::size_t np = c.estimate.size();
    const bool noisy = !c.noise.empty();
    State<N> noise_sd{};
    for (std::size_t i = 0; i < N && noisy; ++i) noise_sd[i] = c.noise[i];
    opt::NoisySensor<N> sensor(noise_sd, c.seed);
    opt::Estimator<N, M, kMaxEstimated, RuntimeParametricSystem<N, M, kMaxEstimated>> est({free}, p.h, estimator_options<N>(m, c));
    est.reset(x0);
    std::map<std::string, double> values;
    for (std::size_t i = 0; i < m.param_names().size(); ++i) values[m.param_names()[i]] = m.param_values()[i];
    for (const auto& e : c.estimate) r.estimated.push_back(e.param);
    Vec<double, M> u_prev{};
    double estimate_ms = 0.0;
    /// What the controller knows about the state x; also updates its model.
    auto observe = [&](double t, const State<N>& x) {
        const State<N> y = noisy ? sensor(x) : x;
        if (!free) return y;
        const auto start = std::chrono::steady_clock::now();
        est.update(t, y, u_prev);
        const auto pe = est.p();
        bool changed = false;
        for (std::size_t i = 0; i < np; ++i) {
            double& v = values[c.estimate[i].param];
            changed = changed || v != pe[i];
            v = pe[i];
            r.p_est.push_back(pe[i]);
            r.p_sd.push_back(est.p_sd(i));
        }
        if (changed) {
            current = expr::Model::compile(m.source(), values);
            mpc.set_problem(f, plan_cost);
        }
        estimate_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
        const State<N> xe = est.x();
        r.x_est.insert(r.x_est.end(), xe.begin(), xe.end());
        r.nis.push_back(est.nis());
        r.jumps = est.jumps();
        return xe;
    };

    const std::size_t plan_stride = c.max_plans ? (steps + c.max_plans - 1) / c.max_plans : 0;
    std::size_t next_plan = 0;
    r.steps.reserve(steps);
    auto record = [&](std::size_t k, const opt::MpcStepInfo& info) {
        r.steps.push_back({info.solve_ms, info.warm_ms, info.derivs_ms, info.backward_ms, info.search_ms, estimate_ms, info.cost, info.iterations, info.replanned, info.fallback});
        if (plan_stride && info.replanned && !info.fallback && k >= next_plan) {
            RuntimeMpcPlan pl;
            pl.step = k;
            for (const auto& s : mpc.plan().x) pl.x.insert(pl.x.end(), s.begin(), s.end());
            r.plans.push_back(std::move(pl));
            next_plan = k + plan_stride;
        }
    };
    auto controller = [&](std::size_t k, double t, const State<N>& x) {
        const State<N> xc = observe(t, x);
        if (k == 0) {
            mpc.reset(t, xc);
            r.first_stop_reason = mpc.last().stop_reason;
            r.first_converged = mpc.plan().success;
        }
        const Vec<double, M> u = plant_lim.clamp(mpc.step(t, xc));
        u_prev = u;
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

using MpcFn = RuntimeMpcResult (*)(const expr::Model&, const expr::Model&, const expr::Model*, const RuntimeMpcConfig&, const OptProblem&,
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

/// What is wrong with the sensor and estimation settings (empty if nothing).
inline std::string check_sensors(const expr::Model& m, const RuntimeMpcConfig& c) {
    if (!c.noise.empty() && c.noise.size() != m.dim()) return "the noise needs one entry per state";
    for (double v : c.noise)
        if (!(v >= 0.0 && std::isfinite(v))) return "the sensor noise must not be negative";
    if (!c.measured.empty()) {
        if (c.measured.size() != m.dim()) return "the list of measured states needs one entry per state";
        if (std::find(c.measured.begin(), c.measured.end(), true) == c.measured.end()) return "at least one state must be measured";
    }
    if (c.estimate.size() > kMaxEstimated) return "at most " + std::to_string(kMaxEstimated) + " parameters can be estimated";
    for (std::size_t i = 0; i < c.estimate.size(); ++i) {
        const auto& e = c.estimate[i];
        const auto& names = m.param_names();
        const auto it = std::find(names.begin(), names.end(), e.param);
        if (it == names.end()) return "cannot estimate '" + e.param + "': the model has no such parameter";
        for (std::size_t j = 0; j < i; ++j)
            if (c.estimate[j].param == e.param) return "'" + e.param + "' is estimated twice";
        if (!(e.sd > 0.0 && std::isfinite(e.sd)) || !(e.rate >= 0.0 && std::isfinite(e.rate)))
            return "the uncertainty of '" + e.param + "' must be positive";
        const double v = m.param_values()[static_cast<std::size_t>(it - names.begin())];
        if (!(e.lo < e.hi && e.lo <= v && v <= e.hi))
            return "the bounds of '" + e.param + "' must enclose the model's value";
    }
    return {};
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
    if (r.error = detail::check_sensors(m, c); !r.error.empty()) return r;
    static constexpr auto table = detail::make_mpc_table(std::make_index_sequence<kMaxRuntimeDim>{});
    const auto start = std::chrono::steady_clock::now();
    try {
        expr::Model free;
        const bool filter = !c.estimate.empty() || !c.measured.empty();
        if (filter) {
            std::map<std::string, double> values;
            for (std::size_t i = 0; i < m.param_names().size(); ++i) values[m.param_names()[i]] = m.param_values()[i];
            std::vector<std::string> names;
            for (const auto& e : c.estimate) names.push_back(e.param);
            free = expr::Model::compile(m.source(), values, names);
        }
        r = table[m.dim() - 1][m.num_controls() - 1](m, plant, filter ? &free : nullptr, c, p, steps, cancel, progress);
    } catch (const std::exception& e) {
        r.error = e.what();
    }
    r.wall_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    return r;
}

} // namespace nds
