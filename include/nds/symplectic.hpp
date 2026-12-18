// SPDX-License-Identifier: MIT
#pragma once
/// \file symplectic.hpp
/// Fixed-step symplectic integrators (v0.2).
///
///  * VelocityVerlet   - Stormer-Verlet, kick-drift-kick, order 2, explicit.
///  * ForestRuth4      - symmetric triple-jump composition of Verlet, order 4, explicit.
///  * GaussLegendre<s> - s-stage Gauss-Legendre implicit Runge-Kutta, order 2s.
///                       GaussLegendre<1> is the implicit midpoint rule.
///
/// Verlet and Forest-Ruth need a SEPARABLE Hamiltonian H(q, p) = T(p) + V(q)
/// (Hairer, Lubich & Wanner, "Geometric numerical integration illustrated by the
/// Stormer-Verlet method", Acta Numerica 12 (2003) 399-450, sec. 1 and 3.2).
/// Gauss-Legendre methods are symplectic for any Hamiltonian system and work on any
/// ODE written for the implicit solvers (templated on the scalar type).
///
/// All methods here are fixed-step on purpose: the bounded long-time energy error of
/// symplectic methods is a constant-step result (Acta Numerica 2003, sec. 4-5), and naive
/// variable steps destroy it (Calvo & Sanz-Serna, SIAM J. Sci. Comput. 14 (1993) 936).
///
/// State layout for separable systems: x = (q, p) in R^{2M}, q = x[0..M), p = x[M..2M).

#include <algorithm>
#include <array>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <limits>
#include <stdexcept>

#include "autodiff.hpp"
#include "integrators.hpp"
#include "linalg.hpp"
#include "types.hpp"

namespace nds {

// ---------------------------------------------------------------------------
// Separable Hamiltonians
// ---------------------------------------------------------------------------

/// A separable system supplies dV/dq directly, or V(q) templated on the scalar type
/// (the gradient is then computed exactly with Dual numbers, M sweeps).
template <class S, std::size_t M>
concept HasForce = requires(const S& s, const State<M>& q, State<M>& g) { s.dV_dq(q, g); };
template <class S, std::size_t M>
concept HasPotential = requires(const S& s, const Vec<Dual<double>, M>& qd, const State<M>& q) {
    { s.potential(qd) } -> std::convertible_to<Dual<double>>;
    { s.potential(q) } -> std::convertible_to<double>;
};
template <class S, std::size_t M>
concept HasVelocity = requires(const S& s, const State<M>& p, State<M>& g) { s.dT_dp(p, g); };
template <class S, std::size_t M>
concept HasKinetic = requires(const S& s, const Vec<Dual<double>, M>& pd, const State<M>& p) {
    { s.kinetic(pd) } -> std::convertible_to<Dual<double>>;
    { s.kinetic(p) } -> std::convertible_to<double>;
};

template <class S, std::size_t M>
concept SeparableHamiltonian = (HasForce<S, M> || HasPotential<S, M>) && (HasVelocity<S, M> || HasKinetic<S, M>);

namespace detail {
template <std::size_t M, class S>
void grad_V(const S& s, const State<M>& q, State<M>& g) {
    if constexpr (HasForce<S, M>) s.dV_dq(q, g);
    else g = gradient<M>([&](const Vec<Dual<double>, M>& qd) { return s.potential(qd); }, q);
}
template <std::size_t M, class S>
void grad_T(const S& s, const State<M>& p, State<M>& g) {
    if constexpr (HasVelocity<S, M>) s.dT_dp(p, g);
    else g = gradient<M>([&](const Vec<Dual<double>, M>& pd) { return s.kinetic(pd); }, p);
}

/// Fixed-step driver shared by the separable methods: n = ceil(|t1-t0|/h) equal steps that
/// land exactly on t1 (same grid rule as RK4).
template <std::size_t N, class StepFn, class Observer>
SolverStats run_fixed(double h_req, double t0, double t1, State<N>& x, Observer& obs, StepFn&& step) {
    SolverStats s;
    double t = t0;
    obs(t, x);
    const auto n = static_cast<std::size_t>(std::ceil(std::abs(t1 - t0) / h_req - 1e-12));
    const double h = n ? (t1 - t0) / static_cast<double>(n) : 0.0;
    for (std::size_t k = 0; k < n; ++k) {
        ++s.steps;
        if (!step(t, x, h, s)) { s.success = false; break; }
        ++s.accepted;
        s.record_step(h);
        t = (k + 1 == n) ? t1 : t0 + static_cast<double>(k + 1) * h;
        obs(t, x);
    }
    return s;
}
} // namespace detail

/// H(q, p) for a separable system: uses s.energy(q, p) if present, else T(p) + V(q).
template <std::size_t M, class S>
double hamiltonian(const S& s, const State<M>& q, const State<M>& p) {
    if constexpr (requires { { s.energy(q, p) } -> std::convertible_to<double>; }) return s.energy(q, p);
    else return s.kinetic(p) + s.potential(q);
}

/// Stormer-Verlet in velocity (kick-drift-kick) form, order 2:
///   p_{n+1/2} = p_n - (h/2) dV/dq(q_n)
///   q_{n+1}   = q_n + h dT/dp(p_{n+1/2})
///   p_{n+1}   = p_{n+1/2} - (h/2) dV/dq(q_{n+1})
/// Symmetric, reversible and symplectic (Acta Numerica 2003, Thm 2.1 and Thm 3.2).
/// dV/dq(q_{n+1}) is reused at the start of the next step, so a step costs one force
/// evaluation after the first. `SolverStats::f_evals` counts dV/dq evaluations.
class VelocityVerlet {
public:
    explicit VelocityVerlet(double h) : h_(h) {
        if (!(h > 0.0)) throw std::invalid_argument("VelocityVerlet: step must be positive");
    }

    /// One step on (q, p) given the cached force g = dV/dq(q); updates g to dV/dq(q_new).
    template <std::size_t M, class S>
    static void step(const S& sys, State<M>& q, State<M>& p, State<M>& g, double h, SolverStats& st) {
        State<M> v;
        for (std::size_t i = 0; i < M; ++i) p[i] -= 0.5 * h * g[i];
        detail::grad_T<M>(sys, p, v);
        for (std::size_t i = 0; i < M; ++i) q[i] += h * v[i];
        detail::grad_V<M>(sys, q, g);
        ++st.f_evals;
        for (std::size_t i = 0; i < M; ++i) p[i] -= 0.5 * h * g[i];
    }

    template <std::size_t N, class S, class Observer = NullObserver>
        requires(N % 2 == 0 && SeparableHamiltonian<S, N / 2>)
    SolverStats integrate(const S& sys, double t0, double t1, State<N>& x, Observer&& obs = {}) const {
        constexpr std::size_t M = N / 2;
        State<M> q, p, g;
        split(x, q, p);
        detail::grad_V<M>(sys, q, g);
        auto s = detail::run_fixed<N>(h_, t0, t1, x, obs, [&](double, State<N>& xs, double h, SolverStats& st) {
            step<M>(sys, q, p, g, h, st);
            join(q, p, xs);
            return true;
        });
        s.f_evals += 1;  // initial force evaluation
        return s;
    }

    double h() const noexcept { return h_; }

    template <std::size_t N>
    static void split(const State<N>& x, State<N / 2>& q, State<N / 2>& p) {
        for (std::size_t i = 0; i < N / 2; ++i) { q[i] = x[i]; p[i] = x[N / 2 + i]; }
    }
    template <std::size_t M>
    static void join(const State<M>& q, const State<M>& p, State<2 * M>& x) {
        for (std::size_t i = 0; i < M; ++i) { x[i] = q[i]; x[M + i] = p[i]; }
    }

private:
    double h_;
};

/// Fourth-order symmetric composition of Verlet steps (Forest & Ruth, Physica D 43 (1990) 105;
/// Yoshida, Phys. Lett. A 150 (1990) 262, eq. 4.6):
///   Phi_h = V(x1 h) o V(x0 h) o V(x1 h),  x1 = 1/(2 - 2^{1/3}),  x0 = -2^{1/3}/(2 - 2^{1/3}).
/// x0 < 0: the middle sub-step runs backwards in time. Three force evaluations per step.
class ForestRuth4 {
public:
    static inline const double cbrt2 = std::cbrt(2.0);
    static inline const double x1 = 1.0 / (2.0 - cbrt2);
    static inline const double x0 = -cbrt2 / (2.0 - cbrt2);

    explicit ForestRuth4(double h) : h_(h) {
        if (!(h > 0.0)) throw std::invalid_argument("ForestRuth4: step must be positive");
    }

    template <std::size_t M, class S>
    static void step(const S& sys, State<M>& q, State<M>& p, State<M>& g, double h, SolverStats& st) {
        VelocityVerlet::step<M>(sys, q, p, g, x1 * h, st);
        VelocityVerlet::step<M>(sys, q, p, g, x0 * h, st);
        VelocityVerlet::step<M>(sys, q, p, g, x1 * h, st);
    }

    template <std::size_t N, class S, class Observer = NullObserver>
        requires(N % 2 == 0 && SeparableHamiltonian<S, N / 2>)
    SolverStats integrate(const S& sys, double t0, double t1, State<N>& x, Observer&& obs = {}) const {
        constexpr std::size_t M = N / 2;
        State<M> q, p, g;
        VelocityVerlet::split(x, q, p);
        detail::grad_V<M>(sys, q, g);
        auto s = detail::run_fixed<N>(h_, t0, t1, x, obs, [&](double, State<N>& xs, double h, SolverStats& st) {
            step<M>(sys, q, p, g, h, st);
            VelocityVerlet::join(q, p, xs);
            return true;
        });
        s.f_evals += 1;
        return s;
    }

    double h() const noexcept { return h_; }

private:
    double h_;
};

// ---------------------------------------------------------------------------
// Gauss-Legendre implicit Runge-Kutta (symplectic for any Hamiltonian)
// ---------------------------------------------------------------------------

/// Butcher tableaux of the Gauss-Legendre (Kuntzmann-Butcher) methods, order 2s.
/// s = 1: implicit midpoint rule. s = 2: c = 1/2 -+ sqrt(3)/6,
/// A = [[1/4, 1/4 - sqrt(3)/6], [1/4 + sqrt(3)/6, 1/4]], b = (1/2, 1/2)
/// (Hairer, Norsett & Wanner, "Solving ODEs I", ch. II, implicit Runge-Kutta methods). The tests check the
/// order conditions, row sums and the symplecticity condition b_i a_ij + b_j a_ji = b_i b_j.
template <std::size_t S>
struct GaussTableau;

template <>
struct GaussTableau<1> {
    static constexpr std::array<std::array<double, 1>, 1> A{{{0.5}}};
    static constexpr std::array<double, 1> b{1.0};
    static constexpr std::array<double, 1> c{0.5};
};

template <>
struct GaussTableau<2> {
    static constexpr double r = 0.28867513459481288225;  // sqrt(3)/6
    static constexpr std::array<std::array<double, 2>, 2> A{{{0.25, 0.25 - r}, {0.25 + r, 0.25}}};
    static constexpr std::array<double, 2> b{0.5, 0.5};
    static constexpr std::array<double, 2> c{0.5 - r, 0.5 + r};
};

/// Newton parameters for the Gauss-Legendre stage equations.
/// The default tolerance asks for (near) round-off convergence, because the energy
/// behaviour of an implicit symplectic method depends on solving its equations accurately.
/// Iteration also stops when the update stagnates at round-off level.
struct GaussNewtonParams {
    std::size_t max_iter = 30;
    double tol = 1e-14;   ///< stop when ||dZ||_inf <= tol * (1 + ||x||_inf)
};

/// s-stage Gauss-Legendre method, order 2s, A-stable and symplectic.
/// Stage equations in the increment form Z_i = h sum_j a_ij f(t + c_j h, x + Z_j)
/// are solved with full Newton (exact Dual-number Jacobian at every stage, dense LU on
/// the sN x sN system). The update is x_{n+1} = x_n + h sum_i b_i f(t + c_i h, x + Z_i).
template <std::size_t S>
class GaussLegendre {
public:
    using Tableau = GaussTableau<S>;
    static constexpr int order = 2 * static_cast<int>(S);

    explicit GaussLegendre(double h, GaussNewtonParams np = {}) : h_(h), np_(np) {
        if (!(h > 0.0)) throw std::invalid_argument("GaussLegendre: step must be positive");
    }

    /// One step. Returns false if Newton did not converge (x untouched).
    template <std::size_t N, DifferentiableOdeRhs<N> F>
    bool step(const F& f, double t, State<N>& x, double h, SolverStats& st) const {
        constexpr std::size_t K = S * N;
        const auto& A = Tableau::A;
        const auto& c = Tableau::c;
        const auto& b = Tableau::b;

        // predictor: Z_i = c_i h f(t, x)
        State<N> f0;
        f(t, x, f0);
        ++st.f_evals;
        State<K> Z;
        for (std::size_t i = 0; i < S; ++i)
            for (std::size_t k = 0; k < N; ++k) Z[i * N + k] = c[i] * h * f0[k];

        double xscale = 1.0;
        for (double v : x) xscale = std::max(xscale, 1.0 + std::abs(v));

        std::array<State<N>, S> fz;      // f at the stage points
        std::array<Matrix<N>, S> Jz;     // Jacobians at the stage points
        double prev_dn = std::numeric_limits<double>::infinity();

        for (std::size_t it = 0; it < np_.max_iter; ++it) {
            ++st.newton_iters;
            for (std::size_t j = 0; j < S; ++j) {
                State<N> y;
                for (std::size_t k = 0; k < N; ++k) y[k] = x[k] + Z[j * N + k];
                f(t + c[j] * h, y, fz[j]);
                ++st.f_evals;
                Jz[j] = jacobian<N>(f, t + c[j] * h, y);
                ++st.jac_evals;
            }
            // residual G_i = Z_i - h sum_j a_ij f_j ; Newton matrix dG_i/dZ_j = delta_ij I - h a_ij J_j
            State<K> negG;
            Matrix<K> Mx{};
            for (std::size_t i = 0; i < S; ++i)
                for (std::size_t k = 0; k < N; ++k) {
                    double gsum = Z[i * N + k];
                    for (std::size_t j = 0; j < S; ++j) gsum -= h * A[i][j] * fz[j][k];
                    negG[i * N + k] = -gsum;
                    for (std::size_t j = 0; j < S; ++j)
                        for (std::size_t l = 0; l < N; ++l)
                            Mx[i * N + k][j * N + l] = (i == j && k == l ? 1.0 : 0.0) - h * A[i][j] * Jz[j][k][l];
                }
            const auto lu = linalg::lu_factor(Mx);
            ++st.lu_factorizations;
            if (lu.singular) break;
            const State<K> dZ = linalg::lu_solve(lu, negG);
            double dn = 0.0;
            for (std::size_t k = 0; k < K; ++k) { Z[k] += dZ[k]; dn = std::max(dn, std::abs(dZ[k])); }
            if (!std::isfinite(dn)) break;
            const bool small = dn <= np_.tol * xscale;
            // round-off stagnation: the update stopped shrinking while already tiny
            const bool stagnated = it > 0 && dn >= prev_dn && dn <= 1e-10 * xscale;
            if (small || stagnated) {
                State<N> xn = x;
                for (std::size_t j = 0; j < S; ++j) {
                    State<N> y, fy;
                    for (std::size_t k = 0; k < N; ++k) y[k] = x[k] + Z[j * N + k];
                    f(t + c[j] * h, y, fy);
                    ++st.f_evals;
                    for (std::size_t k = 0; k < N; ++k) xn[k] += h * b[j] * fy[k];
                }
                x = xn;
                return true;
            }
            prev_dn = dn;
        }
        ++st.newton_failures;
        return false;
    }

    template <std::size_t N, DifferentiableOdeRhs<N> F, class Observer = NullObserver>
    SolverStats integrate(const F& f, double t0, double t1, State<N>& x, Observer&& obs = {}) const {
        return detail::run_fixed<N>(h_, t0, t1, x, obs,
                                    [&](double t, State<N>& xs, double h, SolverStats& st) { return step(f, t, xs, h, st); });
    }

    double h() const noexcept { return h_; }

private:
    double h_;
    GaussNewtonParams np_;
};

using ImplicitMidpoint = GaussLegendre<1>;
using GaussLegendre4 = GaussLegendre<2>;

} // namespace nds
