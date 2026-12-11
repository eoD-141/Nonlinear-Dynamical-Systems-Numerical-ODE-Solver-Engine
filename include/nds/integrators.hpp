// SPDX-License-Identifier: MIT
#pragma once
/// \file integrators.hpp
/// Numerical ODE integrators for x' = f(t, x), x in R^N.
///
///  * RK4                 - classical explicit 4th-order Runge-Kutta, fixed step.
///  * DormandPrince45     - embedded explicit RK5(4) with FSAL and PI step control
///                          (Dormand & Prince 1980; controller as in Hairer's DOPRI5).
///  * ThetaMethod         - implicit theta-method solved by damped Newton-Raphson with
///                          an exact dual-number Jacobian. theta = 1/2 is the trapezoidal
///                          (Crank-Nicolson) rule, theta = 1 is Backward Euler.
///
/// A right-hand side is any callable `f(double t, const Vec<T,N>& x, Vec<T,N>& dx)`.
/// The implicit solver additionally needs it to accept T = Dual<double>, so write
/// systems as templates on the scalar type T.
///
/// All solvers share the same driver signature:
///     SolverStats integrate(const F& f, double t0, double t1, State<N>& x, Observer&& obs);
/// `obs(t, x)` is called at t0 and after every accepted step.

#include <algorithm>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <stdexcept>
#include <utility>

#include "autodiff.hpp"
#include "linalg.hpp"
#include "types.hpp"

namespace nds {

// ---------------------------------------------------------------------------
// Concepts
// ---------------------------------------------------------------------------

/// f(t, x, dx) with double states.
template <class F, std::size_t N>
concept OdeRhs = requires(const F& f, double t, const State<N>& x, State<N>& dx) {
    f(t, x, dx);
};

/// f(t, x, dx) callable with both double and Dual<double> states (needed for Jacobians).
template <class F, std::size_t N>
concept DifferentiableOdeRhs =
    OdeRhs<F, N> &&
    requires(const F& f, double t, const Vec<Dual<double>, N>& x, Vec<Dual<double>, N>& dx) {
        f(t, x, dx);
    };

/// No-op observer.
struct NullObserver {
    template <std::size_t N>
    void operator()(double, const State<N>&) const noexcept {}
};

namespace detail {
template <std::size_t N>
inline State<N> axpy(const State<N>& x, double a, const State<N>& y) {
    State<N> r;
    for (std::size_t i = 0; i < N; ++i) r[i] = x[i] + a * y[i];
    return r;
}
/// Clamp the final step so that integration lands exactly on t1
/// (same 1.01 look-ahead as DOPRI5, to avoid a tiny last step).
inline bool clamp_last(double t, double t1, double& h) {
    if ((t + 1.01 * h - t1) * (h > 0 ? 1.0 : -1.0) > 0.0) { h = t1 - t; return true; }
    return false;
}
} // namespace detail

/// Step-size controller parameters of DormandPrince45 (defaults = DOPRI5 defaults).
struct DP45Params {
    double safe = 0.9;   ///< safety factor
    double beta = 0.04;  ///< PI stabilisation exponent (0 => classical I controller)
    double fac1 = 0.2;   ///< h_new/h >= fac1
    double fac2 = 10.0;  ///< h_new/h <= fac2
};

/// Newton-Raphson parameters of the implicit solver.
struct NewtonParams {
    std::size_t max_iter = 12;       ///< Newton iterations per implicit solve
    std::size_t max_backtrack = 10;  ///< step halvings in the line search
    double kappa = 1e-2;             ///< convergence: ||dy||_wrms <= kappa (tolerance-scaled)
    double armijo = 1e-4;            ///< sufficient-decrease constant
};

/// Step-doubling controller parameters of the implicit solver.
struct ThetaStepParams {
    double safe = 0.9;
    double fac1 = 0.2;   ///< h_new/h >= fac1
    double fac2 = 5.0;   ///< h_new/h <= fac2
};

// ---------------------------------------------------------------------------
// RK4
// ---------------------------------------------------------------------------

/// Classical 4th-order Runge-Kutta (Hairer, Norsett & Wanner, "Solving ODEs I", sec. II.1).
class RK4 {
public:
    explicit RK4(double h) : h_(h) {
        if (!(h > 0.0)) throw std::invalid_argument("RK4: step must be positive");
    }

    template <std::size_t N, OdeRhs<N> F>
    void step(const F& f, double t, State<N>& x, double h, SolverStats& s) const {
        State<N> k1, k2, k3, k4;
        f(t, x, k1);
        f(t + 0.5 * h, detail::axpy(x, 0.5 * h, k1), k2);
        f(t + 0.5 * h, detail::axpy(x, 0.5 * h, k2), k3);
        f(t + h, detail::axpy(x, h, k3), k4);
        for (std::size_t i = 0; i < N; ++i) x[i] += h / 6.0 * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i]);
        s.f_evals += 4;
    }

    template <std::size_t N, OdeRhs<N> F, class Observer = NullObserver>
    SolverStats integrate(const F& f, double t0, double t1, State<N>& x, Observer&& obs = {}) const {
        SolverStats s;
        double t = t0;
        obs(t, x);
        // number of steps chosen so the grid lands exactly on t1
        const auto n = static_cast<std::size_t>(std::ceil(std::abs(t1 - t0) / h_ - 1e-12));
        const double h = n ? (t1 - t0) / static_cast<double>(n) : 0.0;
        for (std::size_t k = 0; k < n; ++k) {
            step(f, t, x, h, s);
            t = (k + 1 == n) ? t1 : t0 + static_cast<double>(k + 1) * h;
            ++s.steps; ++s.accepted; s.record_step(h);
            obs(t, x);
        }
        return s;
    }

    double h() const noexcept { return h_; }

private:
    double h_;
};

// ---------------------------------------------------------------------------
// Dormand-Prince 5(4)
// ---------------------------------------------------------------------------

/// Embedded Runge-Kutta pair RK5(4)7M of Dormand & Prince (1980), propagating the
/// 5th-order solution (local extrapolation). FSAL: stage 7 is f at the new point and
/// is reused as stage 1 of the next step, so an accepted step costs 6 evaluations.
///
/// Step-size control follows Hairer's DOPRI5 code (PI / "Lund stabilisation",
/// Gustafsson, Lundh & Soderlind 1988):
///   fac = err^(0.2 - 0.75*beta) / err_old^beta,   h_new = h / clamp(fac/safe, 1/fac2, 1/fac1)
class DormandPrince45 {
public:
    using Params = DP45Params;

    // Butcher tableau (Dormand & Prince 1980; Hairer I, sec. II.5; checked against DOPRI5).
    static constexpr double c2 = 1.0 / 5, c3 = 3.0 / 10, c4 = 4.0 / 5, c5 = 8.0 / 9;
    static constexpr double a21 = 1.0 / 5;
    static constexpr double a31 = 3.0 / 40, a32 = 9.0 / 40;
    static constexpr double a41 = 44.0 / 45, a42 = -56.0 / 15, a43 = 32.0 / 9;
    static constexpr double a51 = 19372.0 / 6561, a52 = -25360.0 / 2187, a53 = 64448.0 / 6561, a54 = -212.0 / 729;
    static constexpr double a61 = 9017.0 / 3168, a62 = -355.0 / 33, a63 = 46732.0 / 5247, a64 = 49.0 / 176,
                            a65 = -5103.0 / 18656;
    static constexpr double a71 = 35.0 / 384, a73 = 500.0 / 1113, a74 = 125.0 / 192, a75 = -2187.0 / 6784,
                            a76 = 11.0 / 84;
    // e_i = b_i - bhat_i (5th minus 4th order weights)
    static constexpr double e1 = 71.0 / 57600, e3 = -71.0 / 16695, e4 = 71.0 / 1920, e5 = -17253.0 / 339200,
                            e6 = 22.0 / 525, e7 = -1.0 / 40;

    explicit DormandPrince45(SolverOptions opt = {}, Params p = {}) : opt_(opt), p_(p) {}

    /// One DP step of size h from (t, x) given k1 = f(t, x).
    /// Writes the 5th-order solution to x_new, the error vector to err and f(t+h, x_new) to k7.
    template <std::size_t N, OdeRhs<N> F>
    void step(const F& f, double t, const State<N>& x, const State<N>& k1, double h,
              State<N>& x_new, State<N>& k7, State<N>& err, SolverStats& s) const {
        State<N> k2, k3, k4, k5, k6, y;
        for (std::size_t i = 0; i < N; ++i) y[i] = x[i] + h * a21 * k1[i];
        f(t + c2 * h, y, k2);
        for (std::size_t i = 0; i < N; ++i) y[i] = x[i] + h * (a31 * k1[i] + a32 * k2[i]);
        f(t + c3 * h, y, k3);
        for (std::size_t i = 0; i < N; ++i) y[i] = x[i] + h * (a41 * k1[i] + a42 * k2[i] + a43 * k3[i]);
        f(t + c4 * h, y, k4);
        for (std::size_t i = 0; i < N; ++i)
            y[i] = x[i] + h * (a51 * k1[i] + a52 * k2[i] + a53 * k3[i] + a54 * k4[i]);
        f(t + c5 * h, y, k5);
        for (std::size_t i = 0; i < N; ++i)
            y[i] = x[i] + h * (a61 * k1[i] + a62 * k2[i] + a63 * k3[i] + a64 * k4[i] + a65 * k5[i]);
        f(t + h, y, k6);
        for (std::size_t i = 0; i < N; ++i)
            x_new[i] = x[i] + h * (a71 * k1[i] + a73 * k3[i] + a74 * k4[i] + a75 * k5[i] + a76 * k6[i]);
        f(t + h, x_new, k7);
        for (std::size_t i = 0; i < N; ++i)
            err[i] = h * (e1 * k1[i] + e3 * k3[i] + e4 * k4[i] + e5 * k5[i] + e6 * k6[i] + e7 * k7[i]);
        s.f_evals += 6;
    }

    /// Initial step guess (Hairer I, sec. II.4; DOPRI5 routine HINIT with order 5).
    template <std::size_t N, OdeRhs<N> F>
    double initial_step(const F& f, double t, const State<N>& x, const State<N>& f0, double dir,
                        SolverStats& s) const {
        double dnf = 0.0, dny = 0.0;
        for (std::size_t i = 0; i < N; ++i) {
            const double sk = opt_.atol + opt_.rtol * std::abs(x[i]);
            dnf += (f0[i] / sk) * (f0[i] / sk);
            dny += (x[i] / sk) * (x[i] / sk);
        }
        double h = (dnf <= 1e-10 || dny <= 1e-10) ? 1e-6 : std::sqrt(dny / dnf) * 0.01;
        h = std::min(h, opt_.h_max) * dir;
        State<N> f1;
        f(t + h, detail::axpy(x, h, f0), f1);
        ++s.f_evals;
        double der2 = 0.0;
        for (std::size_t i = 0; i < N; ++i) {
            const double sk = opt_.atol + opt_.rtol * std::abs(x[i]);
            der2 += ((f1[i] - f0[i]) / sk) * ((f1[i] - f0[i]) / sk);
        }
        der2 = std::sqrt(der2) / std::abs(h);
        const double der12 = std::max(der2, std::sqrt(dnf));
        const double h1 = der12 <= 1e-15 ? std::max(1e-6, std::abs(h) * 1e-3) : std::pow(0.01 / der12, 1.0 / 5.0);
        return std::min({100.0 * std::abs(h), h1, opt_.h_max}) * dir;
    }

    template <std::size_t N, OdeRhs<N> F, class Observer = NullObserver>
    SolverStats integrate(const F& f, double t0, double t1, State<N>& x, Observer&& obs = {}) const {
        SolverStats s;
        const double dir = t1 >= t0 ? 1.0 : -1.0;
        double t = t0;
        obs(t, x);
        if (t0 == t1) return s;

        State<N> k1, k7, xn, err;
        f(t, x, k1);
        ++s.f_evals;
        double h = opt_.h0 > 0 ? opt_.h0 * dir : initial_step(f, t, x, k1, dir, s);

        const double expo1 = 0.2 - 0.75 * p_.beta;
        const double facc1 = 1.0 / p_.fac1, facc2 = 1.0 / p_.fac2;
        double facold = 1e-4;
        bool reject = false;

        for (;;) {
            if (s.steps >= opt_.max_steps || std::abs(h) < opt_.h_min) { s.success = false; break; }
            const bool last = detail::clamp_last(t, t1, h);
            ++s.steps;
            step(f, t, x, k1, h, xn, k7, err, s);
            const double e = linalg::wrms_norm(err, x, xn, opt_.rtol, opt_.atol);

            const double fac11 = std::pow(e, expo1);
            double fac = fac11 / std::pow(facold, p_.beta);
            fac = std::max(facc2, std::min(facc1, fac / p_.safe));
            double hnew = h / fac;

            if (e <= 1.0) {                                 // accept
                facold = std::max(e, 1e-4);
                ++s.accepted;
                s.record_step(h);
                k1 = k7;                                    // FSAL
                x = xn;
                t = last ? t1 : t + h;
                obs(t, x);
                if (last) break;
                if (std::abs(hnew) > opt_.h_max) hnew = dir * opt_.h_max;
                if (reject) hnew = dir * std::min(std::abs(hnew), std::abs(h));
                reject = false;
            } else {                                        // reject
                hnew = h / std::min(facc1, fac11 / p_.safe);
                reject = true;
                if (s.accepted >= 1) ++s.rejected;
            }
            h = hnew;
        }
        return s;
    }

    const SolverOptions& options() const noexcept { return opt_; }

private:
    SolverOptions opt_;
    Params p_;
};

// ---------------------------------------------------------------------------
// Implicit theta-method (Crank-Nicolson / Backward Euler) with damped Newton
// ---------------------------------------------------------------------------

/// x_{n+1} = x_n + h [ (1-theta) f(t_n, x_n) + theta f(t_{n+1}, x_{n+1}) ].
///
/// theta = 1/2: trapezoidal rule / Crank-Nicolson, order 2, A-stable but not L-stable.
/// theta = 1  : Backward Euler, order 1, L-stable.
/// (Hairer & Wanner, "Solving ODEs II", ch. IV.)
///
/// The nonlinear system G(y) = y - x_n - h(1-theta) f_n - h theta f(t_{n+1}, y) = 0 is solved
/// by Newton's method with the exact Jacobian dG/dy = I - h theta J(y) (J from Dual numbers)
/// and a backtracking line search on ||G|| (Armijo condition, step halving).
///
/// Step control (adaptive mode): step doubling / Richardson estimate. One step of h and two
/// steps of h/2 are taken; the local error of the two-half-step result is estimated by
/// (y_half - y_full) / (2^p - 1) and the half-step result is kept.
class ThetaMethod {
public:
    using NewtonParams = nds::NewtonParams;
    using Params = ThetaStepParams;

    /// Fixed-step constructor.
    ThetaMethod(double theta, double h_fixed, SolverOptions opt = {}, NewtonParams np = {})
        : theta_(theta), h_fixed_(h_fixed), adaptive_(false), opt_(opt), np_(np) { check(); }

    /// Adaptive constructor (step doubling).
    ThetaMethod(double theta, SolverOptions opt, NewtonParams np = {}, Params p = {})
        : theta_(theta), h_fixed_(0.0), adaptive_(true), opt_(opt), np_(np), p_(p) { check(); }

    static ThetaMethod crank_nicolson(SolverOptions opt) { return ThetaMethod(0.5, opt); }
    static ThetaMethod backward_euler(SolverOptions opt) { return ThetaMethod(1.0, opt); }

    /// Classical order of the method.
    int order() const noexcept { return theta_ == 0.5 ? 2 : 1; }
    double theta() const noexcept { return theta_; }

    /// One implicit step. Returns false if Newton failed to converge (x untouched).
    template <std::size_t N, DifferentiableOdeRhs<N> F>
    bool step(const F& f, double t, State<N>& x, double h, SolverStats& s) const {
        State<N> fn;
        f(t, x, fn);
        ++s.f_evals;
        // r = x_n + h (1-theta) f_n : constant part of G
        const State<N> r = detail::axpy(x, h * (1.0 - theta_), fn);
        const double tn1 = t + h;
        const double ht = h * theta_;

        auto residual = [&](const State<N>& y, State<N>& G) {
            State<N> fy;
            f(tn1, y, fy);
            ++s.f_evals;
            for (std::size_t i = 0; i < N; ++i) G[i] = y[i] - r[i] - ht * fy[i];
        };

        State<N> y = detail::axpy(x, h, fn);    // explicit Euler predictor
        State<N> G;
        residual(y, G);
        double gnorm = linalg::norm2(G);

        for (std::size_t it = 0; it < np_.max_iter; ++it) {
            ++s.newton_iters;
            // Newton matrix M = I - h theta J(y)
            Matrix<N> M = jacobian<N>(f, tn1, y);
            ++s.jac_evals;
            for (std::size_t i = 0; i < N; ++i) {
                for (std::size_t j = 0; j < N; ++j) M[i][j] *= -ht;
                M[i][i] += 1.0;
            }
            const auto lu = linalg::lu_factor(M);
            ++s.lu_factorizations;
            if (lu.singular) break;
            State<N> negG;
            for (std::size_t i = 0; i < N; ++i) negG[i] = -G[i];
            const State<N> dy = linalg::lu_solve(lu, negG);

            // backtracking line search on ||G||_2
            double lambda = 1.0;
            State<N> ytrial, Gtrial;
            double gtrial = 0.0;
            std::size_t bt = 0;
            for (;; ++bt) {
                ytrial = detail::axpy(y, lambda, dy);
                residual(ytrial, Gtrial);
                gtrial = linalg::norm2(Gtrial);
                if (std::isfinite(gtrial) && gtrial <= (1.0 - np_.armijo * lambda) * gnorm) break;
                if (bt + 1 >= np_.max_backtrack) break;
                lambda *= 0.5;
            }
            State<N> step_taken;
            for (std::size_t i = 0; i < N; ++i) step_taken[i] = lambda * dy[i];
            y = ytrial; G = Gtrial; gnorm = gtrial;
            if (!std::isfinite(gnorm)) break;

            const double dnorm = linalg::wrms_norm(step_taken, y, y, opt_.rtol, opt_.atol);
            const double tiny = 64.0 * 2.220446049250313e-16 * (1.0 + linalg::norm2(y));
            if (dnorm <= np_.kappa || linalg::norm2(step_taken) <= tiny) {
                x = y;
                return true;
            }
        }
        ++s.newton_failures;
        return false;
    }

    template <std::size_t N, DifferentiableOdeRhs<N> F, class Observer = NullObserver>
    SolverStats integrate(const F& f, double t0, double t1, State<N>& x, Observer&& obs = {}) const {
        return adaptive_ ? integrate_adaptive(f, t0, t1, x, obs) : integrate_fixed(f, t0, t1, x, obs);
    }

private:
    void check() const {
        if (!(theta_ >= 0.5 && theta_ <= 1.0)) throw std::invalid_argument("ThetaMethod: theta must be in [0.5, 1]");
        if (!adaptive_ && !(h_fixed_ > 0.0)) throw std::invalid_argument("ThetaMethod: step must be positive");
    }

    template <std::size_t N, class F, class Observer>
    SolverStats integrate_fixed(const F& f, double t0, double t1, State<N>& x, Observer& obs) const {
        SolverStats s;
        double t = t0;
        obs(t, x);
        const auto n = static_cast<std::size_t>(std::ceil(std::abs(t1 - t0) / h_fixed_ - 1e-12));
        const double h = n ? (t1 - t0) / static_cast<double>(n) : 0.0;
        for (std::size_t k = 0; k < n; ++k) {
            ++s.steps;
            if (!step(f, t, x, h, s)) { s.success = false; break; }
            ++s.accepted; s.record_step(h);
            t = (k + 1 == n) ? t1 : t0 + static_cast<double>(k + 1) * h;
            obs(t, x);
        }
        return s;
    }

    template <std::size_t N, class F, class Observer>
    SolverStats integrate_adaptive(const F& f, double t0, double t1, State<N>& x, Observer& obs) const {
        SolverStats s;
        const double dir = t1 >= t0 ? 1.0 : -1.0;
        double t = t0;
        obs(t, x);
        if (t0 == t1) return s;
        double h = (opt_.h0 > 0 ? opt_.h0 : 1e-4) * dir;
        h = dir * std::min(std::abs(h), opt_.h_max);
        const int p = order();
        const double richardson = std::pow(2.0, p) - 1.0;

        for (;;) {
            if (s.steps >= opt_.max_steps || std::abs(h) < opt_.h_min) { s.success = false; break; }
            const bool last = detail::clamp_last(t, t1, h);
            ++s.steps;

            State<N> y_full = x, y_half = x;
            const bool ok = step(f, t, y_full, h, s) && step(f, t, y_half, 0.5 * h, s) &&
                            step(f, t + 0.5 * h, y_half, 0.5 * h, s);
            if (!ok) {                                       // Newton failure: cut step
                h *= 0.25;
                ++s.rejected;
                continue;
            }
            State<N> e;
            for (std::size_t i = 0; i < N; ++i) e[i] = (y_half[i] - y_full[i]) / richardson;
            const double err = linalg::wrms_norm(e, x, y_half, opt_.rtol, opt_.atol);
            const double fac = std::min(p_.fac2, std::max(p_.fac1, p_.safe * std::pow(std::max(err, 1e-10), -1.0 / (p + 1))));

            if (err <= 1.0) {
                ++s.accepted;
                s.record_step(h);
                x = y_half;
                t = last ? t1 : t + h;
                obs(t, x);
                if (last) break;
                h = dir * std::min(std::abs(h * fac), opt_.h_max);
            } else {
                ++s.rejected;
                h *= std::min(1.0, fac);
            }
        }
        return s;
    }

    double theta_;
    double h_fixed_;
    bool adaptive_;
    SolverOptions opt_;
    NewtonParams np_;
    Params p_{};
};

/// Convenience aliases matching the plan's naming.
inline ThetaMethod CrankNicolsonNewton(SolverOptions opt) { return ThetaMethod::crank_nicolson(opt); }
inline ThetaMethod BackwardEulerNewton(SolverOptions opt) { return ThetaMethod::backward_euler(opt); }

} // namespace nds
