// SPDX-License-Identifier: MIT
#pragma once
/// \file opt/box_qp.hpp
/// Small box-constrained quadratic programme (v0.5):
///
///   minimise  v(x) = g^T x + x^T H x / 2   subject to  lo <= x <= hi,   H symmetric.
///
/// Projected-Newton active-set method of Tassa, Mansard & Todorov, "Control-limited
/// differential dynamic programming", ICRA 2014 (Sec. III-C, Eqs. 15-19): indices whose
/// bound is active and whose gradient pushes outward are "clamped"; a Newton step is taken
/// in the free subspace (Cholesky of H_ff, Eq. 17); a projected backtracking line search
/// with the Armijo condition, gamma = 0.1 (Eqs. 18-19), keeps the iterate feasible.
/// The free-subspace factor is returned so that iLQR can form its feedback gain
/// K_f = -H_ff^{-1} Q_ux,f with zero rows for clamped controls.

#include <algorithm>
#include <cmath>
#include <cstddef>

#include "../linalg.hpp"
#include "../types.hpp"

namespace nds::opt {

/// Tolerances of the box-QP solver. `armijo` is from Tassa et al. 2014 (gamma = 0.1);
/// the others are this library's choices.
struct BoxQPOptions {
    std::size_t max_iter = 100;
    double min_grad = 1e-10;        ///< stop when the free-subspace gradient norm is below this
    double min_rel_improve = 1e-12; ///< stop when the relative decrease of v is below this
    double step_dec = 0.6;          ///< backtracking factor
    double min_step = 1e-22;        ///< give up the line search below this step
    double armijo = 0.1;            ///< sufficient-decrease constant (Tassa et al. 2014)
};

enum class BoxQPStatus {
    Converged,      ///< small gradient or small improvement
    AllClamped,     ///< every index is at an active bound
    NotPositive,    ///< H_ff is not positive definite
    LineSearchFail, ///< no step satisfied the Armijo condition (result still feasible)
    MaxIter,
};

template <std::size_t M>
struct BoxQPResult {
    Vec<double, M> x{};
    std::array<bool, M> is_free{};   ///< free set at the solution
    Matrix<M> H_free_inv{};          ///< (H_ff)^{-1} embedded in M x M, zero rows/cols for clamped
    BoxQPStatus status = BoxQPStatus::MaxIter;
    std::size_t iterations = 0;
    std::size_t factorizations = 0;
    bool ok() const { return status != BoxQPStatus::NotPositive; }
};

namespace detail {
template <std::size_t M>
double qp_value(const Matrix<M>& H, const Vec<double, M>& g, const Vec<double, M>& x) {
    double v = 0.0;
    for (std::size_t i = 0; i < M; ++i) {
        double hx = 0.0;
        for (std::size_t j = 0; j < M; ++j) hx += H[i][j] * x[j];
        v += x[i] * (g[i] + 0.5 * hx);
    }
    return v;
}

/// Cholesky of the free block of H; writes its inverse into an M x M matrix
/// (zero rows/columns for clamped indices). Returns false if H_ff is not positive definite.
template <std::size_t M>
bool free_block_inverse(const Matrix<M>& H, const std::array<bool, M>& is_free, Matrix<M>& inv) {
    std::array<std::size_t, M> idx{};
    std::size_t nf = 0;
    for (std::size_t i = 0; i < M; ++i)
        if (is_free[i]) idx[nf++] = i;
    // Cholesky of the nf x nf block in place (small M, so a fixed M x M buffer).
    Matrix<M> L{};
    for (std::size_t j = 0; j < nf; ++j) {
        double d = H[idx[j]][idx[j]];
        for (std::size_t k = 0; k < j; ++k) d -= L[j][k] * L[j][k];
        if (!(d > 0.0) || !std::isfinite(d)) return false;
        L[j][j] = std::sqrt(d);
        for (std::size_t i = j + 1; i < nf; ++i) {
            double s = H[idx[i]][idx[j]];
            for (std::size_t k = 0; k < j; ++k) s -= L[i][k] * L[j][k];
            L[i][j] = s / L[j][j];
        }
    }
    for (auto& row : inv) row.fill(0.0);
    // Columns of (L L^T)^{-1}: solve for each unit vector.
    for (std::size_t c = 0; c < nf; ++c) {
        Vec<double, M> y{}, x{};
        for (std::size_t i = 0; i < nf; ++i) {
            double s = (i == c) ? 1.0 : 0.0;
            for (std::size_t k = 0; k < i; ++k) s -= L[i][k] * y[k];
            y[i] = s / L[i][i];
        }
        for (std::size_t ii = nf; ii-- > 0;) {
            double s = y[ii];
            for (std::size_t k = ii + 1; k < nf; ++k) s -= L[k][ii] * x[k];
            x[ii] = s / L[ii][ii];
        }
        for (std::size_t i = 0; i < nf; ++i) inv[idx[i]][idx[c]] = x[i];
    }
    return true;
}
} // namespace detail

/// Solve the box QP starting from x0 (projected onto the box). lo[i] may be -inf and
/// hi[i] +inf. Requires lo <= hi.
template <std::size_t M>
BoxQPResult<M> box_qp(const Matrix<M>& H, const Vec<double, M>& g, const Vec<double, M>& lo,
                      const Vec<double, M>& hi, const Vec<double, M>& x0, const BoxQPOptions& opt = {}) {
    BoxQPResult<M> r;
    Vec<double, M> x;
    for (std::size_t i = 0; i < M; ++i) x[i] = std::clamp(x0[i], lo[i], hi[i]);
    double value = detail::qp_value(H, g, x);
    std::array<bool, M> old_free{};
    bool have_factor = false;

    for (std::size_t iter = 0; iter < opt.max_iter; ++iter) {
        r.iterations = iter + 1;
        Vec<double, M> grad;
        for (std::size_t i = 0; i < M; ++i) {
            double s = g[i];
            for (std::size_t j = 0; j < M; ++j) s += H[i][j] * x[j];
            grad[i] = s;
        }
        // clamped set (Eq. 15): at a bound with the gradient pointing out of the box
        std::array<bool, M> is_free{};
        std::size_t nfree = 0;
        for (std::size_t i = 0; i < M; ++i) {
            const bool clamped = (x[i] <= lo[i] && grad[i] > 0.0) || (x[i] >= hi[i] && grad[i] < 0.0);
            is_free[i] = !clamped;
            nfree += is_free[i] ? 1 : 0;
        }
        if (nfree == 0) {
            r.status = BoxQPStatus::AllClamped;
            r.is_free = is_free;
            for (auto& row : r.H_free_inv) row.fill(0.0);
            r.x = x;
            return r;
        }
        if (!have_factor || is_free != old_free) {
            if (!detail::free_block_inverse(H, is_free, r.H_free_inv)) {
                r.status = BoxQPStatus::NotPositive;
                r.is_free = is_free;
                r.x = x;
                return r;
            }
            ++r.factorizations;
            have_factor = true;
            old_free = is_free;
        }
        double gnorm = 0.0;
        for (std::size_t i = 0; i < M; ++i)
            if (is_free[i]) gnorm += grad[i] * grad[i];
        if (std::sqrt(gnorm) < opt.min_grad) { r.status = BoxQPStatus::Converged; break; }

        // Newton step in the free subspace (Eq. 17): x_f <- -H_ff^{-1} (g_f + H_fc x_c)
        Vec<double, M> gc{};   // gradient with the free part of x set to zero
        for (std::size_t i = 0; i < M; ++i) {
            double s = g[i];
            for (std::size_t j = 0; j < M; ++j)
                if (!is_free[j]) s += H[i][j] * x[j];
            gc[i] = s;
        }
        Vec<double, M> search{};
        for (std::size_t i = 0; i < M; ++i) {
            if (!is_free[i]) continue;
            double s = 0.0;
            for (std::size_t j = 0; j < M; ++j) s -= r.H_free_inv[i][j] * gc[j];
            search[i] = s - x[i];
        }
        double sdotg = 0.0;
        for (std::size_t i = 0; i < M; ++i) sdotg += search[i] * grad[i];
        if (sdotg >= 0.0) { r.status = BoxQPStatus::Converged; break; }   // no descent left

        // projected Armijo line search (Eqs. 18-19)
        double step = 1.0;
        Vec<double, M> xc{};
        double vc = 0.0;
        bool found = false;
        while (step >= opt.min_step) {
            for (std::size_t i = 0; i < M; ++i) xc[i] = std::clamp(x[i] + step * search[i], lo[i], hi[i]);
            vc = detail::qp_value(H, g, xc);
            if ((vc - value) / (step * sdotg) >= opt.armijo) { found = true; break; }
            step *= opt.step_dec;
        }
        if (!found) { r.status = BoxQPStatus::LineSearchFail; break; }
        const double improve = value - vc;
        x = xc;
        const double old_value = value;
        value = vc;
        if (improve <= opt.min_rel_improve * std::max(1.0, std::abs(old_value))) {
            r.status = BoxQPStatus::Converged;
            break;
        }
    }
    // final free set and factor at the returned point
    Vec<double, M> grad;
    for (std::size_t i = 0; i < M; ++i) {
        double s = g[i];
        for (std::size_t j = 0; j < M; ++j) s += H[i][j] * x[j];
        grad[i] = s;
    }
    std::array<bool, M> is_free{};
    for (std::size_t i = 0; i < M; ++i)
        is_free[i] = !((x[i] <= lo[i] && grad[i] > 0.0) || (x[i] >= hi[i] && grad[i] < 0.0));
    if (!have_factor || is_free != old_free) {
        if (!detail::free_block_inverse(H, is_free, r.H_free_inv)) {
            r.status = BoxQPStatus::NotPositive;
        } else {
            ++r.factorizations;
        }
    }
    r.is_free = is_free;
    r.x = x;
    return r;
}

} // namespace nds::opt
