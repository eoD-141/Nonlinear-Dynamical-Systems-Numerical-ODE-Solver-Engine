// SPDX-License-Identifier: MIT
#pragma once
/// \file opt/dare.hpp
/// Discrete algebraic Riccati equation (v0.6), used for the terminal cost of model-predictive
/// control and for the LQR law close to the target.
///
///   P = Q + A^T P A - A^T P B (B^T P B + R)^{-1} B^T P A,   K = -(B^T P B + R)^{-1} B^T P A
///
/// (Rawlings, Mayne & Diehl, "Model Predictive Control", 2nd ed., Eq. 1.18; control law u = K x.)
/// Solved by repeating the backward Riccati iteration (their Eq. 1.10) from P = Q until it stops
/// changing. It converges linearly, at a rate set by the closed-loop eigenvalues, which is fast
/// enough for the small systems here and needs nothing beyond linalg.hpp.

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstddef>

#include "../eigen.hpp"
#include "../linalg.hpp"
#include "../types.hpp"
#include "discretize.hpp"

namespace nds::opt {

template <std::size_t N, std::size_t M>
struct DareResult {
    Matrix<N> P{};
    Mat<M, N> K{};                    ///< u = K x (negative-feedback sign included)
    std::size_t iterations = 0;
    double residual = 0.0;            ///< max-norm residual of the equation, relative to max |P|
    double spectral_radius = 0.0;     ///< largest |eigenvalue| of A + B K
    bool converged = false;           ///< the iteration settled and A + B K is stable
};

namespace detail {
template <std::size_t R, std::size_t C>
double max_abs(const Mat<R, C>& A) {
    double m = 0.0;
    for (const auto& row : A)
        for (double v : row) m = std::max(m, std::abs(v));
    return m;
}

/// One backward Riccati step P -> P_next, with the gain K for P. False if B^T P B + R is not
/// positive definite.
template <std::size_t N, std::size_t M>
bool riccati_step(const Matrix<N>& A, const Mat<N, M>& B, const Matrix<N>& Q, const Matrix<M>& R,
                  const Matrix<N>& P, Matrix<N>& P_next, Mat<M, N>& K) {
    const Matrix<N> PA = linalg::matmul(P, A);
    const Mat<N, M> PB = linalg::matmul(P, B);
    Matrix<M> S = linalg::matTmul(B, PB);
    for (std::size_t i = 0; i < M; ++i)
        for (std::size_t j = 0; j < M; ++j) S[i][j] += R[i][j];
    linalg::symmetrize(S);
    const Mat<M, N> BPA = linalg::matTmul(B, PA);
    const linalg::Cholesky<M> ch = linalg::cholesky(S);
    if (!ch.ok) return false;
    for (std::size_t j = 0; j < N; ++j) {
        Vec<double, M> col;
        for (std::size_t i = 0; i < M; ++i) col[i] = BPA[i][j];
        const Vec<double, M> s = linalg::chol_solve(ch, col);
        for (std::size_t i = 0; i < M; ++i) K[i][j] = -s[i];
    }
    P_next = linalg::matTmul(A, PA);
    const Matrix<N> corr = linalg::matTmul(BPA, K);   // A^T P B K
    for (std::size_t i = 0; i < N; ++i)
        for (std::size_t j = 0; j < N; ++j) P_next[i][j] += Q[i][j] + corr[i][j];
    linalg::symmetrize(P_next);
    return true;
}
} // namespace detail

/// Solve the discrete Riccati equation. Q symmetric positive semidefinite, R symmetric positive
/// definite. `tol` is the relative change of P at which the iteration stops.
template <std::size_t N, std::size_t M>
DareResult<N, M> solve_dare(const Matrix<N>& A, const Mat<N, M>& B, const Matrix<N>& Q, const Matrix<M>& R,
                            double tol = 1e-13, std::size_t max_iter = 200000) {
    DareResult<N, M> r;
    r.P = Q;
    Matrix<N> next{};
    bool settled = false;
    auto change = [&] {
        double d = 0.0;
        for (std::size_t i = 0; i < N; ++i)
            for (std::size_t j = 0; j < N; ++j) d = std::max(d, std::abs(next[i][j] - r.P[i][j]));
        return d;
    };
    while (r.iterations < max_iter) {
        if (!detail::riccati_step(A, B, Q, R, r.P, next, r.K)) return r;
        ++r.iterations;
        const double d = change(), scale = detail::max_abs(next);
        if (!std::isfinite(scale)) return r;
        r.P = next;
        if (d <= tol * scale) { settled = true; break; }
    }
    if (!detail::riccati_step(A, B, Q, R, r.P, next, r.K)) return r;   // K for the final P, and the residual
    const double scale = detail::max_abs(r.P);
    r.residual = scale > 0.0 ? change() / scale : change();
    Matrix<N> Acl = A;
    const Matrix<N> BK = linalg::matmul(B, r.K);
    for (std::size_t i = 0; i < N; ++i)
        for (std::size_t j = 0; j < N; ++j) Acl[i][j] += BK[i][j];
    const auto ev = eigenvalues<N>(Acl);
    for (const auto& l : ev.values) r.spectral_radius = std::max(r.spectral_radius, std::abs(l));
    r.converged = settled && ev.converged && r.spectral_radius < 1.0;
    return r;
}

/// The LQR law u = clamp(u* + K (x - x*)) around an equilibrium, and the matrix P of its cost
/// (x - x*)^T P (x - x*) / 2, for the RK4 zero-order-hold model with running weights h Q, h R
/// (the scaling of QuadraticCost).
template <std::size_t N, std::size_t M>
struct LocalLqr {
    State<N> x_target{};
    Vec<double, M> u_target{};
    DareResult<N, M> dare;
    bool valid = false;               ///< x* is an equilibrium of the discrete map and the Riccati solve converged

    Vec<double, M> control(const State<N>& x) const {
        Vec<double, M> u = u_target;
        for (std::size_t i = 0; i < M; ++i)
            for (std::size_t j = 0; j < N; ++j) u[i] += dare.K[i][j] * (x[j] - x_target[j]);
        return u;
    }
};

/// Linearise the RK4 map at (x*, u*) with exact Jacobians and solve the Riccati equation there.
template <std::size_t N, std::size_t M, class F>
LocalLqr<N, M> local_lqr(const F& f, const State<N>& x_target, const Vec<double, M>& u_target, const Matrix<N>& Q,
                         const Matrix<M>& R, double h, double equilibrium_tol = 1e-9) {
    LocalLqr<N, M> r;
    r.x_target = x_target;
    r.u_target = u_target;
    Mat<N, N> A{};
    Mat<N, M> B{};
    const State<N> x1 = rk4_zoh_jacobian<N, M>(f, 0.0, x_target, u_target, h, A, B);
    double drift = 0.0;
    for (std::size_t i = 0; i < N; ++i) drift = std::max(drift, std::abs(x1[i] - x_target[i]));
    Matrix<N> Qd = Q;
    Matrix<M> Rd = R;
    for (auto& row : Qd) for (double& v : row) v *= h;
    for (auto& row : Rd) for (double& v : row) v *= h;
    r.dare = solve_dare<N, M>(A, B, Qd, Rd);
    r.valid = drift <= equilibrium_tol && r.dare.converged;
    return r;
}

} // namespace nds::opt
