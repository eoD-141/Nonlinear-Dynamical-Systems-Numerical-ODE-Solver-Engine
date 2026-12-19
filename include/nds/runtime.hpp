// SPDX-License-Identifier: MIT
#pragma once
/// \file runtime.hpp
/// Runs a typed-in model (expr::Model, dimension known only at runtime) with the
/// compile-time-dimension solvers (v0.3).
///
/// Every solver is instantiated for N = 1 ... kMaxRuntimeDim and the right instance is picked
/// from a table at runtime. The v0.1/v0.2 solvers are used unchanged; `RuntimeSystem<N>`
/// adapts the model to their `f(t, x, dx)` interface.

#include <array>
#include <cmath>
#include <complex>
#include <cstddef>
#include <functional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "expr/model.hpp"
#include "integrators.hpp"
#include "stability.hpp"
#include "symplectic.hpp"
#include "types.hpp"

namespace nds {

inline constexpr std::size_t kMaxRuntimeDim = 12;

/// Adapter: a compiled model as an ODE right-hand side of fixed dimension N.
template <std::size_t N>
struct RuntimeSystem {
    const expr::Model* model;
    template <class T>
    void operator()(double t, const Vec<T, N>& x, Vec<T, N>& dx) const { model->eval(t, x.data(), dx.data()); }
};

/// Adapter for partitioned models q' = g(p), p' = F(q): gives Verlet its dT/dp = g(p) and
/// dV/dq = -F(q). (For a Hamiltonian model these are the true gradients; for any other
/// partitioned model Verlet is still a 2nd-order method, just not symplectic.)
template <std::size_t M>
struct RuntimeSeparable {
    const expr::Model* model;
    void dT_dp(const State<M>& p, State<M>& g) const {
        std::array<double, 2 * M> x{}, dx{};
        for (std::size_t i = 0; i < M; ++i) x[M + i] = p[i];
        model->eval(0.0, x.data(), dx.data());
        for (std::size_t i = 0; i < M; ++i) g[i] = dx[i];
    }
    void dV_dq(const State<M>& q, State<M>& g) const {
        std::array<double, 2 * M> x{}, dx{};
        for (std::size_t i = 0; i < M; ++i) x[i] = q[i];
        model->eval(0.0, x.data(), dx.data());
        for (std::size_t i = 0; i < M; ++i) g[i] = -dx[M + i];
    }
};

enum class SolverKind { RK4, DP45, CrankNicolson, BackwardEuler, Midpoint, Gauss4, Verlet, ForestRuth4 };

struct SolverInfo {
    SolverKind kind;
    std::string_view key;     ///< command-line name
    std::string_view label;   ///< human-readable name
    bool adaptive;            ///< uses rtol/atol (else the fixed step h)
    bool needs_partitioned;   ///< Verlet / Forest-Ruth
};

inline constexpr std::array<SolverInfo, 8> solver_table{{
    {SolverKind::RK4, "rk4", "RK4 (fixed step)", false, false},
    {SolverKind::DP45, "dp45", "Dormand-Prince 5(4) (adaptive)", true, false},
    {SolverKind::CrankNicolson, "cn", "Crank-Nicolson (implicit, adaptive)", true, false},
    {SolverKind::BackwardEuler, "be", "Backward Euler (implicit, adaptive)", true, false},
    {SolverKind::Midpoint, "midpoint", "Implicit midpoint (symplectic, fixed step)", false, false},
    {SolverKind::Gauss4, "gl4", "Gauss-Legendre 4 (symplectic, fixed step)", false, false},
    {SolverKind::Verlet, "verlet", "Velocity Verlet (partitioned models, fixed step)", false, true},
    {SolverKind::ForestRuth4, "fr4", "Forest-Ruth 4 (partitioned models, fixed step)", false, true},
}};

inline const SolverInfo& solver_info(SolverKind k) {
    for (const auto& s : solver_table)
        if (s.kind == k) return s;
    return solver_table[0];
}
inline const SolverInfo* find_solver(std::string_view key) {
    for (const auto& s : solver_table)
        if (s.key == key) return &s;
    return nullptr;
}

struct RunConfig {
    SolverKind solver = SolverKind::DP45;
    double t0 = 0.0, t1 = 10.0;
    double h = 0.01;                    ///< fixed-step solvers
    double rtol = 1e-6, atol = 1e-9;    ///< adaptive solvers (and Newton tolerances of CN/BE)
    std::size_t max_steps = 50'000'000;
};

/// Called at t0 and after every accepted step with (t, x, dim). Return false to cancel.
using RunObserver = std::function<bool(double, const double*, std::size_t)>;

struct RunResult {
    SolverStats stats;
    bool cancelled = false;
    std::string error;   ///< non-empty if the run could not start or threw
};

namespace detail {
struct RunCancelled {};

/// Integrate a runtime model of dimension N on [t0, t1] with the solver in `c`, calling
/// obs(t, x) at t0 and after every accepted step. `h0` is the initial step of the adaptive
/// solvers (0 = automatic). Throws std::invalid_argument for Verlet/FR4 on an odd dimension.
template <std::size_t N, class Obs>
SolverStats integrate_n(const expr::Model& m, const RunConfig& c, double t0, double t1, State<N>& x, Obs&& o,
                        double h0 = 0.0) {
    const RuntimeSystem<N> f{&m};
    SolverOptions opt;
    opt.rtol = c.rtol;
    opt.atol = c.atol;
    opt.max_steps = c.max_steps;
    opt.h0 = h0;
    switch (c.solver) {
        case SolverKind::RK4: return RK4(c.h).integrate(f, t0, t1, x, o);
        case SolverKind::DP45: return DormandPrince45(opt).integrate(f, t0, t1, x, o);
        case SolverKind::CrankNicolson: return CrankNicolsonNewton(opt).integrate(f, t0, t1, x, o);
        case SolverKind::BackwardEuler: return BackwardEulerNewton(opt).integrate(f, t0, t1, x, o);
        case SolverKind::Midpoint: return ImplicitMidpoint(c.h).integrate(f, t0, t1, x, o);
        case SolverKind::Gauss4: return GaussLegendre4(c.h).integrate(f, t0, t1, x, o);
        case SolverKind::Verlet:
        case SolverKind::ForestRuth4:
            if constexpr (N % 2 == 0) {
                const RuntimeSeparable<N / 2> sep{&m};
                if (c.solver == SolverKind::Verlet) return VelocityVerlet(c.h).integrate(sep, t0, t1, x, o);
                return ForestRuth4(c.h).integrate(sep, t0, t1, x, o);
            } else {
                throw std::invalid_argument("Verlet / Forest-Ruth need an even number of states");
            }
    }
    throw std::invalid_argument("unknown solver");
}

template <std::size_t N>
RunResult run_n(const expr::Model& m, const RunConfig& c, const std::vector<double>& x0, const RunObserver& obs) {
    RunResult r;
    State<N> x{};
    for (std::size_t i = 0; i < N; ++i) x[i] = x0[i];
    auto o = [&](double t, const State<N>& s) {
        if (obs && !obs(t, s.data(), N)) throw RunCancelled{};
    };
    try {
        r.stats = integrate_n<N>(m, c, c.t0, c.t1, x, o);
    } catch (const RunCancelled&) {
        r.cancelled = true;
    } catch (const std::exception& e) {
        r.error = e.what();
    }
    return r;
}

template <std::size_t... I>
constexpr auto make_run_table(std::index_sequence<I...>) {
    return std::array<RunResult (*)(const expr::Model&, const RunConfig&, const std::vector<double>&, const RunObserver&),
                      sizeof...(I)>{&run_n<I + 1>...};
}
} // namespace detail

/// Integrate model `m` from x0 (defaults to the model's initial values).
inline RunResult run(const expr::Model& m, const RunConfig& c, std::vector<double> x0 = {}, const RunObserver& obs = {}) {
    RunResult r;
    const std::size_t n = m.dim();
    if (x0.empty()) x0 = m.initial_state();
    if (n == 0 || n > kMaxRuntimeDim) {
        r.error = "the model has " + std::to_string(n) + " states; this build supports 1 to " + std::to_string(kMaxRuntimeDim);
        return r;
    }
    if (x0.size() != n) { r.error = "initial state has the wrong length"; return r; }
    const auto& info = solver_info(c.solver);
    if (info.needs_partitioned && !m.partitioned()) {
        r.error = std::string(info.label) +
                  " needs a partitioned model: an even number of states where the first half's equations use only the "
                  "second half (q' = g(p)), the second half's use only the first half (p' = F(q)), and no t";
        return r;
    }
    if (!(c.t1 != c.t0)) { r.error = "t1 must differ from t0"; return r; }
    if (!info.adaptive) {
        if (!(c.h > 0.0)) { r.error = "step h must be positive"; return r; }
        const double steps = std::abs(c.t1 - c.t0) / c.h;
        if (steps > static_cast<double>(c.max_steps)) {
            r.error = "fixed step h = " + std::to_string(c.h) + " would need about " + std::to_string(static_cast<long long>(steps)) +
                      " steps (limit " + std::to_string(c.max_steps) + ")";
            return r;
        }
    } else if (!(c.rtol > 0.0) || !(c.atol > 0.0)) {
        r.error = "rtol and atol must be positive";
        return r;
    }
    static constexpr auto table = detail::make_run_table(std::make_index_sequence<kMaxRuntimeDim>{});
    return table[n - 1](m, c, x0, obs);
}

// ---------------------------------------------------------------------------
// Equilibria of runtime models
// ---------------------------------------------------------------------------

struct RuntimeEquilibrium {
    std::vector<double> x;
    double residual = 0.0;
    std::size_t iterations = 0;
    bool converged = false;
    std::vector<std::complex<double>> eigenvalues;
    EquilibriumType type = EquilibriumType::NonHyperbolic;
    std::size_t n_stable = 0, n_center = 0, n_unstable = 0;
    std::string error;
};

namespace detail {
template <std::size_t N>
RuntimeEquilibrium equilibrium_n(const expr::Model& m, const std::vector<double>& guess, double t) {
    RuntimeEquilibrium r;
    State<N> x{};
    for (std::size_t i = 0; i < N; ++i) x[i] = guess[i];
    EquilibriumOptions o;
    o.t = t;
    const auto a = analyze<N>(RuntimeSystem<N>{&m}, x, o);
    r.x.assign(a.point.x.begin(), a.point.x.end());
    r.residual = a.point.residual;
    r.iterations = a.point.iterations;
    r.converged = a.point.converged;
    r.eigenvalues.assign(a.stability.eig.values.begin(), a.stability.eig.values.end());
    r.type = a.stability.type;
    r.n_stable = a.stability.n_stable;
    r.n_center = a.stability.n_center;
    r.n_unstable = a.stability.n_unstable;
    return r;
}
template <std::size_t... I>
constexpr auto make_eq_table(std::index_sequence<I...>) {
    return std::array<RuntimeEquilibrium (*)(const expr::Model&, const std::vector<double>&, double), sizeof...(I)>{
        &equilibrium_n<I + 1>...};
}
} // namespace detail

/// Newton search for f(x*) = 0 from `guess` (at time t for non-autonomous models), then classify.
inline RuntimeEquilibrium find_equilibrium(const expr::Model& m, const std::vector<double>& guess, double t = 0.0) {
    const std::size_t n = m.dim();
    if (n == 0 || n > kMaxRuntimeDim || guess.size() != n) {
        RuntimeEquilibrium r;
        r.error = "dimension mismatch or unsupported dimension";
        return r;
    }
    static constexpr auto table = detail::make_eq_table(std::make_index_sequence<kMaxRuntimeDim>{});
    return table[n - 1](m, guess, t);
}

} // namespace nds
