// SPDX-License-Identifier: MIT
#pragma once
/// \file opt/ilqr.hpp
/// Iterative linear-quadratic regulator (iLQR) for trajectory optimisation (v0.5).
///
/// Problem (Li & Todorov, ICINCO 2004, Eqs. 1-2; box limits from Tassa, Mansard &
/// Todorov, ICRA 2014, Eq. 8):
///   minimise J = phi(x_K) + sum_k l_k(x_k, u_k)
///   subject to x_{k+1} = F(x_k, u_k) (RK4 with zero-order hold, opt/discretize.hpp),
///              x_0 given, lo <= u_k <= hi.
///
/// Each iteration linearises F along the current trajectory (exact A_k, B_k from Dual
/// sweeps), runs the backward pass in the Q-function form of Tassa, Erez & Todorov,
/// IROS 2012, Eqs. 5a-5e WITHOUT the second-order dynamics terms (the Gauss-Newton
/// approximation of iLQR/iLQG), with the regularisation mu added to V'_xx (Eqs. 10a-10d)
/// and the "improved" value update (Eqs. 11a-11c), then a forward pass with a backtracking
/// line search on alpha (Eq. 12) accepted by the ratio of actual to expected reduction
/// (Eq. 13). mu follows the quadratic modification schedule of Sec. III-F
/// (mu_min = 1e-6, Delta_0 = 2). With control limits, the step at each time is the
/// box-constrained QP of Tassa et al. 2014 (opt/box_qp.hpp) and the feedback-gain rows of
/// clamped controls are zero.

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <functional>
#include <limits>
#include <optional>
#include <string>
#include <vector>

#include "../linalg.hpp"
#include "../types.hpp"
#include "box_qp.hpp"
#include "cost.hpp"
#include "discretize.hpp"

namespace nds::opt {

/// Box limits lo <= u <= hi. Default: unbounded.
template <std::size_t M>
struct ControlLimits {
    Vec<double, M> lo;
    Vec<double, M> hi;
    ControlLimits() {
        lo.fill(-std::numeric_limits<double>::infinity());
        hi.fill(std::numeric_limits<double>::infinity());
    }
    ControlLimits(const Vec<double, M>& l, const Vec<double, M>& h) : lo(l), hi(h) {}
    bool active() const {
        for (std::size_t i = 0; i < M; ++i)
            if (std::isfinite(lo[i]) || std::isfinite(hi[i])) return true;
        return false;
    }
    Vec<double, M> clamp(Vec<double, M> u) const {
        for (std::size_t i = 0; i < M; ++i) u[i] = std::clamp(u[i], lo[i], hi[i]);
        return u;
    }
};

/// How control limits are imposed.
enum class LimitMethod {
    BoxQP,   ///< box-constrained QP in the backward pass (Tassa et al. 2014; default)
    Clamp,   ///< unconstrained backward pass, controls clamped in the forward pass
             ///< (the "naive clamping" of Tassa et al. 2014, Sec. III-A; for comparison)
};

/// One line of the iteration history.
struct IlqrIteration {
    std::size_t iter = 0;
    double cost = 0.0;            ///< J after this iteration
    double expected = 0.0;        ///< expected reduction -DeltaJ(alpha) of the accepted step
    double actual = 0.0;          ///< actual reduction J_old - J_new
    double z = 0.0;               ///< actual / expected
    double alpha = 0.0;           ///< accepted step (0 = rejected)
    double mu = 0.0;              ///< regularisation used in the backward pass
    double k_max = 0.0;           ///< max_k ||k_k||_inf
    std::size_t backward_restarts = 0;
    double ms = 0.0;              ///< wall time of the iteration
    double derivs_ms = 0.0;       ///< of which: linearisation and cost derivatives (v0.8)
    double backward_ms = 0.0;     ///< of which: backward pass with its restarts
    double search_ms = 0.0;       ///< of which: forward passes of the line search
};

/// Solver settings. mu_min and delta0 are from Tassa et al. 2012, Sec. III-F; the rest are
/// this library's choices (the papers give no values).
struct IlqrOptions {
    std::size_t max_iter = 200;
    double tol_rel = 1e-8;           ///< stop when an accepted step lowers J by less than tol_rel * |J|
    double tol_k = 1e-8;             ///< stop when max_k ||k_k||_inf < tol_k (with mu == 0)
    double mu_init = 0.0;            ///< initial regularisation (0 = plain Gauss-Newton)
    double delta_init = 1.0;         ///< initial factor Delta of the mu schedule (v0.6: with mu_init, continues
                                     ///< the schedule of an earlier solve; see IlqrResult::mu_final)
    double mu_min = 1e-6;
    double mu_max = 1e10;
    double delta0 = 2.0;
    double c1 = 1e-4;                ///< accept when actual / expected reduction > c1
    std::size_t max_halvings = 10;   ///< alpha = 1, 1/2, ..., 2^-max_halvings
    LimitMethod limit_method = LimitMethod::BoxQP;
    ZohMethod discretization = ZohMethod::RK4;   ///< RK4 (default) or explicit Euler (comparison only)
    BoxQPOptions qp{};
    const std::atomic<bool>* cancel = nullptr;   ///< checked once per iteration
    std::function<void(const IlqrIteration&)> on_iteration;   ///< called after every iteration (v0.5 Studio)
};


/// The rollout of the initial controls, if the caller has already done it (v0.8): what rollout()
/// gives for x0 and u_init on the same model, cost and time grid. u_init must be inside the limits.
template <std::size_t N>
struct InitialRollout {
    std::vector<State<N>> x;   ///< K + 1 states
    double cost = 0.0;
};

template <std::size_t N, std::size_t M>
struct IlqrResult {
    std::vector<State<N>> x;               ///< K + 1 states
    std::vector<Vec<double, M>> u;         ///< K controls
    std::vector<Mat<M, N>> K;              ///< feedback gains of the last backward pass
    double cost = 0.0;
    double initial_cost = 0.0;
    std::vector<IlqrIteration> history;
    std::size_t iterations = 0;            ///< accepted iterations
    std::size_t f_evals = 0;               ///< double evaluations of f
    std::size_t dual_sweeps = 0;           ///< RK4 Dual sweeps (N + M per linearisation step)
    std::string stop_reason;
    bool success = false;
    double mu_final = 0.0;                 ///< regularisation the next iteration would have used (v0.6)
    double delta_final = 1.0;              ///< the schedule's factor Delta at that point (v0.6)
    bool gains_valid = false;              ///< K comes from a completed backward pass (v0.6)
    double h = 0.0, t0 = 0.0;
    ZohMethod discretization = ZohMethod::RK4;
};

namespace detail {
template <std::size_t N>
bool all_finite(const State<N>& x) {
    for (double v : x)
        if (!std::isfinite(v)) return false;
    return true;
}
} // namespace detail

/// Simulate x_{k+1} = F(x_k, u_k) and evaluate J. Returns +inf if the state stops being finite.
template <std::size_t N, std::size_t M, class F, class Cost>
double rollout(const F& f, const Cost& cost, const State<N>& x0, const std::vector<Vec<double, M>>& u,
               double t0, double h, std::vector<State<N>>& x, ZohMethod method = ZohMethod::RK4) {
    const std::size_t K = u.size();
    x.resize(K + 1);
    x[0] = x0;
    double J = 0.0;
    for (std::size_t k = 0; k < K; ++k) {
        const double t = t0 + static_cast<double>(k) * h;
        J += cost.running(k, t, x[k], u[k]);
        x[k + 1] = zoh_step<N, M>(method, f, t, x[k], u[k], h);
        if (!detail::all_finite(x[k + 1])) return std::numeric_limits<double>::infinity();
    }
    J += cost.terminal(x[K]);
    return std::isfinite(J) ? J : std::numeric_limits<double>::infinity();
}

/// Total cost of a given control sequence (convenience wrapper around rollout).
template <std::size_t N, std::size_t M, class F, class Cost>
double total_cost(const F& f, const Cost& cost, const State<N>& x0, const std::vector<Vec<double, M>>& u,
                  double t0, double h) {
    std::vector<State<N>> x;
    return rollout<N, M>(f, cost, x0, u, t0, h, x);
}

/// Gradient dJ/du_k of the total cost by the adjoint (backward) recursion with the exact
/// Jacobians: lambda_K = phi_x, g_k = l_u + B^T lambda_{k+1}, lambda_k = l_x + A^T lambda_{k+1}.
/// Equals Q_u of the backward pass with mu = 0 and no limits; used in tests.
template <std::size_t N, std::size_t M, class F, class Cost>
std::vector<Vec<double, M>> cost_gradient(const F& f, const Cost& cost, const State<N>& x0,
                                          const std::vector<Vec<double, M>>& u, double t0, double h) {
    std::vector<State<N>> x;
    rollout<N, M>(f, cost, x0, u, t0, h, x);
    const std::size_t K = u.size();
    TerminalDerivs<N> td;
    cost.terminal_derivs(x[K], td);
    State<N> lam = td.px;
    std::vector<Vec<double, M>> g(K);
    for (std::size_t k = K; k-- > 0;) {
        const double t = t0 + static_cast<double>(k) * h;
        Mat<N, N> A{};
        Mat<N, M> B{};
        rk4_zoh_jacobian<N, M>(f, t, x[k], u[k], h, A, B);
        RunningDerivs<N, M> rd;
        cost.running_derivs(k, t, x[k], u[k], rd);
        const Vec<double, M> bl = linalg::matTvec(B, lam);
        const State<N> al = linalg::matTvec(A, lam);
        for (std::size_t i = 0; i < M; ++i) g[k][i] = rd.lu[i] + bl[i];
        for (std::size_t i = 0; i < N; ++i) lam[i] = rd.lx[i] + al[i];
    }
    return g;
}

/// Run iLQR from the initial control sequence u_init (its length sets the horizon K).
/// Time step h, start time t0. Controls outside the limits are projected first.
/// `initial` saves the first rollout if the caller has it.
template <std::size_t N, std::size_t M, class F, class Cost>
    requires ControlledRhs<F, N, M>
IlqrResult<N, M> ilqr(const F& f, const Cost& cost, const State<N>& x0, std::vector<Vec<double, M>> u_init,
                      double h, const ControlLimits<M>& limits = {}, const IlqrOptions& opt = {},
                      double t0 = 0.0, std::optional<InitialRollout<N>> initial = std::nullopt) {
    using clock = std::chrono::steady_clock;
    const auto ms_between = [](clock::time_point a, clock::time_point b) {
        return std::chrono::duration<double, std::milli>(b - a).count();
    };
    IlqrResult<N, M> res;
    res.h = h;
    res.t0 = t0;
    res.discretization = opt.discretization;
    res.mu_final = opt.mu_init;
    res.delta_final = opt.delta_init;
    const std::size_t K = u_init.size();
    const bool limited = limits.active();
    const bool use_qp = limited && opt.limit_method == LimitMethod::BoxQP;
    for (auto& uk : u_init) uk = limits.clamp(uk);

    std::vector<Vec<double, M>> u = std::move(u_init), u_new(K);
    std::vector<State<N>> x, x_new;
    const ZohMethod zm = opt.discretization;
    const std::size_t evals_per_step = zm == ZohMethod::RK4 ? 4 : 1;
    double J = 0.0;
    if (initial && initial->x.size() == K + 1) {
        x = std::move(initial->x);
        J = initial->cost;
    } else {
        J = rollout<N, M>(f, cost, x0, u, t0, h, x, zm);
        res.f_evals += evals_per_step * K;
    }
    res.initial_cost = J;
    if (!std::isfinite(J)) {
        res.stop_reason = "initial rollout is not finite";
        res.x = x; res.u = u; res.cost = J;
        return res;
    }

    std::vector<Mat<N, N>> A(K);
    std::vector<Mat<N, M>> B(K);
    std::vector<RunningDerivs<N, M>> ld(K);
    std::vector<Vec<double, M>> kff(K);
    std::vector<Mat<M, N>> Kfb(K);
    for (auto& v : kff) v.fill(0.0);
    for (auto& m : Kfb)
        for (auto& row : m) row.fill(0.0);
    TerminalDerivs<N> td;

    double mu = opt.mu_init, delta = opt.delta_init;
    auto increase_mu = [&] {
        delta = std::max(opt.delta0, delta * opt.delta0);
        mu = std::max(opt.mu_min, mu * delta);
    };
    auto decrease_mu = [&] {
        delta = std::min(1.0 / opt.delta0, delta / opt.delta0);
        mu = (mu * delta > opt.mu_min) ? mu * delta : 0.0;
    };

    bool need_derivs = true;
    for (std::size_t iter = 0; iter < opt.max_iter; ++iter) {
        if (opt.cancel && opt.cancel->load()) { res.stop_reason = "cancelled"; break; }
        const auto t_start = clock::now();
        IlqrIteration log;
        log.iter = iter + 1;

        // ---- linearise along the current trajectory ----------------------------------
        if (need_derivs) {
            for (std::size_t k = 0; k < K; ++k) {
                const double t = t0 + static_cast<double>(k) * h;
                zoh_jacobian<N, M>(zm, f, t, x[k], u[k], h, A[k], B[k]);
                cost.running_derivs(k, t, x[k], u[k], ld[k]);
            }
            cost.terminal_derivs(x[K], td);
            res.dual_sweeps += K * (N + M);
            need_derivs = false;
        }
        const auto t_derivs = clock::now();
        log.derivs_ms = ms_between(t_start, t_derivs);

        // ---- backward pass, restarted with larger mu on failure -----------------------
        double dV1 = 0.0, dV2 = 0.0;
        bool backward_ok = false;
        while (true) {
            dV1 = dV2 = 0.0;
            State<N> Vx = td.px;
            Matrix<N> Vxx = td.pxx;
            bool ok = true;
            for (std::size_t k = K; k-- > 0;) {
                const Mat<N, N>& Ak = A[k];
                const Mat<N, M>& Bk = B[k];
                const RunningDerivs<N, M>& d = ld[k];
                // Q expansions (Tassa 2012, Eqs. 5a-5e without the f_xx, f_uu, f_ux terms)
                const State<N> ATVx = linalg::matTvec(Ak, Vx);
                const Vec<double, M> BTVx = linalg::matTvec(Bk, Vx);
                State<N> Qx;
                Vec<double, M> Qu;
                for (std::size_t i = 0; i < N; ++i) Qx[i] = d.lx[i] + ATVx[i];
                for (std::size_t i = 0; i < M; ++i) Qu[i] = d.lu[i] + BTVx[i];
                const Mat<N, N> VA = linalg::matmul(Vxx, Ak);
                const Mat<N, M> VB = linalg::matmul(Vxx, Bk);
                Matrix<N> Qxx = linalg::matTmul(Ak, VA);
                Matrix<M> Quu = linalg::matTmul(Bk, VB);
                Mat<M, N> Qux = linalg::matTmul(Bk, VA);
                // regularised versions (Eqs. 10a-10b): B^T (V'xx + mu I) B, B^T (V'xx + mu I) A
                Matrix<M> Quu_r = Quu;
                Mat<M, N> Qux_r = Qux;
                if (mu > 0.0) {
                    const Matrix<M> BB = linalg::matTmul(Bk, Bk);
                    const Mat<M, N> BA = linalg::matTmul(Bk, Ak);
                    for (std::size_t i = 0; i < M; ++i) {
                        for (std::size_t j = 0; j < M; ++j) Quu_r[i][j] += mu * BB[i][j];
                        for (std::size_t j = 0; j < N; ++j) Qux_r[i][j] += mu * BA[i][j];
                    }
                }
                for (std::size_t i = 0; i < N; ++i)
                    for (std::size_t j = 0; j < N; ++j) Qxx[i][j] += d.lxx[i][j];
                for (std::size_t i = 0; i < M; ++i) {
                    for (std::size_t j = 0; j < M; ++j) { Quu[i][j] += d.luu[i][j]; Quu_r[i][j] += d.luu[i][j]; }
                    for (std::size_t j = 0; j < N; ++j) { Qux[i][j] += d.lux[i][j]; Qux_r[i][j] += d.lux[i][j]; }
                }
                linalg::symmetrize(Quu_r);

                // gains (Eqs. 10c-10d), or the box QP of Tassa et al. 2014
                Vec<double, M>& kk = kff[k];
                Mat<M, N>& KK = Kfb[k];
                if (use_qp) {
                    Vec<double, M> lo, hi;
                    for (std::size_t i = 0; i < M; ++i) { lo[i] = limits.lo[i] - u[k][i]; hi[i] = limits.hi[i] - u[k][i]; }
                    const BoxQPResult<M> qp = box_qp(Quu_r, Qu, lo, hi, kk, opt.qp);   // warm start
                    if (!qp.ok()) { ok = false; break; }
                    kk = qp.x;
                    // K_f = -(Quu_r)_ff^{-1} (Qux_r)_f ; rows of clamped controls are zero
                    for (std::size_t i = 0; i < M; ++i)
                        for (std::size_t j = 0; j < N; ++j) {
                            double s = 0.0;
                            for (std::size_t l = 0; l < M; ++l) s -= qp.H_free_inv[i][l] * Qux_r[l][j];
                            KK[i][j] = qp.is_free[i] ? s : 0.0;
                        }
                } else {
                    const linalg::Cholesky<M> ch = linalg::cholesky(Quu_r);
                    if (!ch.ok) { ok = false; break; }
                    const Vec<double, M> sol = linalg::chol_solve(ch, Qu);
                    for (std::size_t i = 0; i < M; ++i) kk[i] = -sol[i];
                    for (std::size_t j = 0; j < N; ++j) {
                        Vec<double, M> col;
                        for (std::size_t i = 0; i < M; ++i) col[i] = Qux_r[i][j];
                        const Vec<double, M> sc = linalg::chol_solve(ch, col);
                        for (std::size_t i = 0; i < M; ++i) KK[i][j] = -sc[i];
                    }
                }
                // expected reduction terms and improved value update (Eqs. 11a-11c)
                const Vec<double, M> Quu_k = linalg::matvec(Quu, kk);
                for (std::size_t i = 0; i < M; ++i) { dV1 += kk[i] * Qu[i]; dV2 += 0.5 * kk[i] * Quu_k[i]; }
                const State<N> KtQuuk = linalg::matTvec(KK, Quu_k);
                const State<N> KtQu = linalg::matTvec(KK, Qu);
                const State<N> QuxTk = linalg::matTvec(Qux, kk);
                for (std::size_t i = 0; i < N; ++i) Vx[i] = Qx[i] + KtQuuk[i] + KtQu[i] + QuxTk[i];
                const Mat<M, N> QuuK = linalg::matmul(Quu, KK);
                const Matrix<N> KtQuuK = linalg::matTmul(KK, QuuK);
                const Matrix<N> KtQux = linalg::matTmul(KK, Qux);
                for (std::size_t i = 0; i < N; ++i)
                    for (std::size_t j = 0; j < N; ++j)
                        Vxx[i][j] = Qxx[i][j] + KtQuuK[i][j] + KtQux[i][j] + KtQux[j][i];
                linalg::symmetrize(Vxx);
            }
            if (ok) { backward_ok = true; break; }
            ++log.backward_restarts;
            increase_mu();
            if (mu > opt.mu_max) break;
        }
        const auto t_backward = clock::now();
        log.backward_ms = ms_between(t_derivs, t_backward);
        log.mu = mu;
        res.gains_valid = backward_ok;
        if (!backward_ok) {
            res.stop_reason = "mu > mu_max (backward pass)";
            log.cost = J;
            log.ms = ms_between(t_start, clock::now());
            res.history.push_back(log);
            if (opt.on_iteration) opt.on_iteration(log);
            break;
        }

        double kmax = 0.0;
        for (const auto& kk : kff)
            for (double v : kk) kmax = std::max(kmax, std::abs(v));
        log.k_max = kmax;
        if (kmax < opt.tol_k && mu == 0.0) {
            res.stop_reason = "step tol";
            res.success = true;
            log.cost = J;
            log.ms = ms_between(t_start, clock::now());
            res.history.push_back(log);
            if (opt.on_iteration) opt.on_iteration(log);
            break;
        }

        // ---- forward pass with backtracking on alpha (Eq. 12), acceptance (Eq. 13) ---------
        bool accepted = false;
        double alpha = 1.0, J_new = J;
        for (std::size_t ls = 0; ls <= opt.max_halvings; ++ls, alpha *= 0.5) {
            x_new.resize(K + 1);
            x_new[0] = x0;
            J_new = 0.0;
            bool finite = true;
            for (std::size_t k = 0; k < K; ++k) {
                const double t = t0 + static_cast<double>(k) * h;
                State<N> dx;
                for (std::size_t i = 0; i < N; ++i) dx[i] = x_new[k][i] - x[k][i];
                const Vec<double, M> Kdx = linalg::matvec(Kfb[k], dx);
                Vec<double, M> un;
                for (std::size_t i = 0; i < M; ++i) un[i] = u[k][i] + alpha * kff[k][i] + Kdx[i];
                if (limited) un = limits.clamp(un);
                u_new[k] = un;
                J_new += cost.running(k, t, x_new[k], un);
                x_new[k + 1] = zoh_step<N, M>(zm, f, t, x_new[k], un, h);
                if (!detail::all_finite(x_new[k + 1])) { finite = false; break; }
            }
            res.f_evals += evals_per_step * K;
            if (!finite) continue;
            J_new += cost.terminal(x_new[K]);
            if (!std::isfinite(J_new)) continue;
            const double expected = -(alpha * dV1 + alpha * alpha * dV2);
            const double actual = J - J_new;
            const double z = expected > 0.0 ? actual / expected : (actual > 0.0 ? 1.0 : -1.0);
            if (z > opt.c1) {
                accepted = true;
                log.expected = expected;
                log.actual = actual;
                log.z = z;
                log.alpha = alpha;
                break;
            }
        }

        log.search_ms = ms_between(t_backward, clock::now());

        if (accepted) {
            const double rel = (J - J_new) / std::max(std::abs(J), 1e-300);
            std::swap(x, x_new);
            std::swap(u, u_new);
            J = J_new;
            need_derivs = true;
            ++res.iterations;
            decrease_mu();
            log.cost = J;
            log.ms = ms_between(t_start, clock::now());
            res.history.push_back(log);
            if (opt.on_iteration) opt.on_iteration(log);
            if (rel < opt.tol_rel) { res.stop_reason = "rel tol"; res.success = true; break; }
        } else {
            increase_mu();
            log.cost = J;
            log.ms = ms_between(t_start, clock::now());
            res.history.push_back(log);
            if (opt.on_iteration) opt.on_iteration(log);
            if (mu > opt.mu_max) { res.stop_reason = "mu > mu_max (line search)"; break; }
        }
        if (iter + 1 == opt.max_iter) res.stop_reason = "max iter";
    }

    res.x = std::move(x);
    res.u = std::move(u);
    res.K = std::move(Kfb);
    res.cost = J;
    res.mu_final = mu;
    res.delta_final = delta;
    return res;
}

/// Closed-loop rollout with the iLQR feedback law u_k = clamp(u_bar_k + K_k (x_k - x_bar_k))
/// on a (possibly different) plant g. With feedback = false the open-loop u_bar is applied.
template <std::size_t N, std::size_t M, class G>
std::vector<State<N>> track(const G& plant, const IlqrResult<N, M>& ref, const State<N>& x0,
                            const ControlLimits<M>& limits = {}, bool feedback = true,
                            std::vector<Vec<double, M>>* u_applied = nullptr) {
    const std::size_t K = ref.u.size();
    std::vector<State<N>> x(K + 1);
    x[0] = x0;
    if (u_applied) u_applied->resize(K);
    for (std::size_t k = 0; k < K; ++k) {
        Vec<double, M> u = ref.u[k];
        if (feedback) {
            State<N> dx;
            for (std::size_t i = 0; i < N; ++i) dx[i] = x[k][i] - ref.x[k][i];
            const Vec<double, M> Kdx = linalg::matvec(ref.K[k], dx);
            for (std::size_t i = 0; i < M; ++i) u[i] += Kdx[i];
        }
        u = limits.clamp(u);
        if (u_applied) (*u_applied)[k] = u;
        x[k + 1] = zoh_step<N, M>(ref.discretization, plant, ref.t0 + static_cast<double>(k) * ref.h, x[k], u, ref.h);
    }
    return x;
}

} // namespace nds::opt
