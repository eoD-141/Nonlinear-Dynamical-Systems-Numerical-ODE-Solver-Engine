// SPDX-License-Identifier: MIT
#pragma once
/// \file runtime_opt.hpp
/// iLQR trajectory optimisation on typed-in models (v0.5): models with `control`, `cost` and
/// `horizon` statements, dimension known only at run time.
///
/// Like runtime.hpp, the compile-time solver is instantiated for every state dimension
/// N = 1 ... kMaxRuntimeDim and every control count M = 1 ... kMaxControls, and the right
/// instance is picked from a table. Dynamics, running cost and terminal cost are evaluated on
/// the model's tape: with double for values, Dual<double> for the RK4 Jacobians and
/// Dual<Dual<double>> for exact cost gradients and Hessians.

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <functional>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include "expr/model.hpp"
#include "runtime.hpp"
#include "trajectory_opt.hpp"

namespace nds {

/// Settings of a runtime optimisation. Zero T or dt means "use the model's horizon".
struct RuntimeOptConfig {
    double T = 0.0;
    double dt = 0.0;
    double t0 = 0.0;
    std::vector<double> x0;                      ///< empty: the model's initial values
    bool use_limits = true;                      ///< apply the model's control limits
    opt::LimitMethod limit_method = opt::LimitMethod::BoxQP;
    enum class Init { Zero, Random } init = Init::Zero;
    unsigned seed = 1;                           ///< for Init::Random (uniform within the limits, else [-1, 1])
    std::size_t max_iter = 1000;
    double tol_rel = 1e-8;
};

struct RuntimeOptResult {
    std::size_t dim = 0, controls = 0;
    std::vector<double> t;                       ///< K + 1 times
    std::vector<double> x;                       ///< (K + 1) x dim, row-major
    std::vector<double> u;                       ///< K x controls, row-major
    std::vector<double> K;                       ///< K x (controls x dim): gain of step k, row-major
    std::vector<opt::IlqrIteration> history;
    double cost = 0.0, initial_cost = 0.0;
    std::size_t iterations = 0, f_evals = 0, dual_sweeps = 0;
    std::string stop_reason;
    bool success = false;
    bool cancelled = false;
    std::string error;                           ///< set when the optimisation could not start
    double wall_ms = 0.0;
};

/// Adapter: a compiled model as a controlled system f(t, x, u, dx).
template <std::size_t N, std::size_t M>
struct RuntimeControlledSystem {
    const expr::Model* model;
    template <class T>
    void operator()(double t, const Vec<T, N>& x, const Vec<T, M>& u, Vec<T, N>& dx) const {
        model->eval(t, x.data(), u.data(), dx.data());
    }
};

/// Adapter: the model's `cost running` (times dt) and `cost final` as an iLQR cost.
template <std::size_t N, std::size_t M>
struct RuntimeCost {
    const expr::Model* model;
    double h = 0.01;
    double t_final = 0.0;                        ///< time passed to `cost final`

    void set_end_time(double t) { t_final = t; } ///< the MPC controller moves the horizon with this

    double running(std::size_t, double t, const State<N>& x, const Vec<double, M>& u) const {
        return h * model->eval_running_cost(t, x.data(), u.data());
    }
    void running_derivs(std::size_t, double t, const State<N>& x, const Vec<double, M>& u,
                        opt::RunningDerivs<N, M>& d) const {
        using D2 = Dual<Dual<double>>;
        Vec<double, N + M> z{};
        for (std::size_t i = 0; i < N; ++i) z[i] = x[i];
        for (std::size_t i = 0; i < M; ++i) z[N + i] = u[i];
        Vec<double, N + M> g{};
        Mat<N + M, N + M> H{};
        const double v = opt::value_grad_hess<N + M>(
            [&](const Vec<D2, N + M>& zd) { return model->eval_running_cost(t, zd.data(), zd.data() + N); }, z, g, H,
            model->running_cost_pattern());
        d.l = h * v;
        for (std::size_t i = 0; i < N; ++i) {
            d.lx[i] = h * g[i];
            for (std::size_t j = 0; j < N; ++j) d.lxx[i][j] = h * H[i][j];
        }
        for (std::size_t i = 0; i < M; ++i) {
            d.lu[i] = h * g[N + i];
            for (std::size_t j = 0; j < M; ++j) d.luu[i][j] = h * H[N + i][N + j];
            for (std::size_t j = 0; j < N; ++j) d.lux[i][j] = h * H[N + i][j];
        }
    }
    double terminal(const State<N>& x) const { return model->eval_final_cost(t_final, x.data()); }
    void terminal_derivs(const State<N>& x, opt::TerminalDerivs<N>& d) const {
        using D2 = Dual<Dual<double>>;
        d.phi = opt::value_grad_hess<N>([&](const Vec<D2, N>& xd) { return model->eval_final_cost(t_final, xd.data()); },
                                        x, d.px, d.pxx, model->final_cost_pattern());
    }
};

namespace detail {
/// The box limits of the model's `control` statements.
template <std::size_t M>
opt::ControlLimits<M> model_limits(const expr::Model& m) {
    opt::ControlLimits<M> lim;
    for (std::size_t i = 0; i < M; ++i) { lim.lo[i] = m.control_lo()[i]; lim.hi[i] = m.control_hi()[i]; }
    return lim;
}

/// Horizon and start state of a control problem on model `m`; T or dt = 0 means the model's own.
struct OptProblem {
    std::size_t steps = 0;
    double h = 0.0;
    std::vector<double> x0;
    std::string error;                           ///< empty if the problem can be solved
};
inline OptProblem make_opt_problem(const expr::Model& m, double T, double dt, const std::vector<double>& x0) {
    OptProblem p;
    const std::size_t n = m.dim();
    if (n == 0 || n > kMaxRuntimeDim) {
        p.error = "the model has " + std::to_string(n) + " states; this build supports 1 to " + std::to_string(kMaxRuntimeDim);
        return p;
    }
    if (m.num_controls() == 0) { p.error = "the model has no control: declare one with  control u in [lo, hi]"; return p; }
    if (!m.has_running_cost() && !m.has_final_cost()) {
        p.error = "the model has no cost: add  cost running = ...  and/or  cost final = ...";
        return p;
    }
    if (!(T > 0.0)) T = m.horizon_T();
    if (!(dt > 0.0)) dt = m.horizon_dt();
    if (!(T > 0.0) || !(dt > 0.0) || dt > T) { p.error = "need 0 < dt <= T"; return p; }
    const double steps = std::round(T / dt);
    if (steps > 1e6) { p.error = "T / dt is above 10^6 steps"; return p; }
    p.steps = static_cast<std::size_t>(std::max(1.0, steps));
    p.h = T / static_cast<double>(p.steps);      // the steps land exactly on T
    p.x0 = x0.empty() ? m.initial_state() : x0;
    if (p.x0.size() != n) p.error = "initial state has the wrong length";
    return p;
}

template <std::size_t N, std::size_t M>
RuntimeOptResult optimize_nm(const expr::Model& m, const RuntimeOptConfig& c, const std::vector<double>& x0v,
                             std::size_t K, double h, const std::atomic<bool>* cancel,
                             const std::function<void(const opt::IlqrIteration&)>& progress) {
    RuntimeOptResult r;
    r.dim = N;
    r.controls = M;
    State<N> x0{};
    for (std::size_t i = 0; i < N; ++i) x0[i] = x0v[i];
    const auto lim = c.use_limits ? model_limits<M>(m) : opt::ControlLimits<M>{};
    std::vector<Vec<double, M>> u0(K);
    for (auto& u : u0) u.fill(0.0);
    if (c.init == RuntimeOptConfig::Init::Random) {
        std::mt19937 rng(c.seed);
        for (auto& u : u0)
            for (std::size_t i = 0; i < M; ++i) {
                const double lo = std::isfinite(lim.lo[i]) ? lim.lo[i] : -1.0;
                const double hi = std::isfinite(lim.hi[i]) ? lim.hi[i] : 1.0;
                u[i] = std::uniform_real_distribution<double>(lo, hi)(rng);
            }
    }
    opt::IlqrOptions o;
    o.max_iter = c.max_iter;
    o.tol_rel = c.tol_rel;
    o.limit_method = c.limit_method;
    o.cancel = cancel;
    o.on_iteration = progress;
    const RuntimeControlledSystem<N, M> f{&m};
    const RuntimeCost<N, M> cost{&m, h, c.t0 + static_cast<double>(K) * h};
    const auto res = opt::ilqr<N, M>(f, cost, x0, std::move(u0), h, lim, o, c.t0);
    r.t.resize(res.x.size());
    for (std::size_t k = 0; k < res.x.size(); ++k) r.t[k] = c.t0 + static_cast<double>(k) * h;
    r.x.reserve(res.x.size() * N);
    for (const auto& s : res.x) r.x.insert(r.x.end(), s.begin(), s.end());
    r.u.reserve(res.u.size() * M);
    for (const auto& s : res.u) r.u.insert(r.u.end(), s.begin(), s.end());
    r.K.reserve(res.K.size() * M * N);
    for (const auto& g : res.K)
        for (const auto& row : g) r.K.insert(r.K.end(), row.begin(), row.end());
    r.history = res.history;
    r.cost = res.cost;
    r.initial_cost = res.initial_cost;
    r.iterations = res.iterations;
    r.f_evals = res.f_evals;
    r.dual_sweeps = res.dual_sweeps;
    r.stop_reason = res.stop_reason;
    r.success = res.success;
    r.cancelled = res.stop_reason == "cancelled";
    return r;
}

using OptFn = RuntimeOptResult (*)(const expr::Model&, const RuntimeOptConfig&, const std::vector<double>&, std::size_t,
                                   double, const std::atomic<bool>*, const std::function<void(const opt::IlqrIteration&)>&);

template <std::size_t N, std::size_t... J>
constexpr std::array<OptFn, sizeof...(J)> make_opt_row(std::index_sequence<J...>) {
    return {&optimize_nm<N, J + 1>...};
}
template <std::size_t... I>
constexpr auto make_opt_table(std::index_sequence<I...>) {
    return std::array<std::array<OptFn, expr::kMaxControls>, sizeof...(I)>{
        make_opt_row<I + 1>(std::make_index_sequence<expr::kMaxControls>{})...};
}
} // namespace detail

/// Optimise the controls of model `m` over its horizon (or c.T, c.dt) with iLQR.
/// `progress` is called after every iteration; `cancel` is checked once per iteration.
inline RuntimeOptResult optimize(const expr::Model& m, const RuntimeOptConfig& c, const std::atomic<bool>* cancel = nullptr,
                                 const std::function<void(const opt::IlqrIteration&)>& progress = {}) {
    RuntimeOptResult r;
    const std::size_t n = m.dim(), nu = m.num_controls();
    r.dim = n;
    r.controls = nu;
    const auto p = detail::make_opt_problem(m, c.T, c.dt, c.x0);
    if (!p.error.empty()) { r.error = p.error; return r; }
    static constexpr auto table = detail::make_opt_table(std::make_index_sequence<kMaxRuntimeDim>{});
    const auto t_start = std::chrono::steady_clock::now();
    try {
        r = table[n - 1][nu - 1](m, c, p.x0, p.steps, p.h, cancel, progress);
    } catch (const std::exception& e) {
        r.error = e.what();
    }
    r.wall_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_start).count();
    return r;
}

} // namespace nds
