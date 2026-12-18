// SPDX-License-Identifier: MIT
#pragma once
/// \file eigen.hpp
/// Eigenvalues of a small dense real N x N matrix (v0.2).
///
/// Algorithm (Golub & Van Loan, "Matrix Computations", 4th ed., ch. 7):
///  1. Reduce A to upper Hessenberg form H = Q^T A Q with Householder reflections.
///  2. Run the Francis implicit double-shift QR iteration on H, deflating when a
///     subdiagonal entry becomes negligible, until H is in real Schur form
///     (1x1 and 2x2 diagonal blocks).
///  3. Read the eigenvalues off the blocks; a 2x2 block with complex eigenvalues
///     gives a conjugate pair. Real arithmetic throughout.
/// Cost is about 10 N^3 operations (Stanford CME 335, lecture 5). Eigenvectors are not
/// computed (not needed for classification in v0.2).

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstddef>
#include <limits>

#include "types.hpp"

namespace nds {

template <std::size_t N>
struct EigenResult {
    std::array<std::complex<double>, N> values{};  ///< sorted by real part, descending
    bool converged = true;
    std::size_t iterations = 0;                    ///< total Francis QR sweeps
};

namespace detail {

/// Householder reflector for a vector a of length m (2 or 3): returns u, beta with
/// (I - beta u u^T) a = alpha e1. Returns false if a is already zero below a[0].
template <std::size_t m>
inline bool householder(const std::array<double, m>& a, std::array<double, m>& u, double& beta) {
    double s = 0.0;
    for (std::size_t i = 1; i < m; ++i) s += a[i] * a[i];
    if (s == 0.0) return false;
    const double norm = std::sqrt(a[0] * a[0] + s);
    const double alpha = a[0] > 0 ? -norm : norm;   // avoid cancellation in u[0]
    u = a;
    u[0] -= alpha;
    double uu = 0.0;
    for (double v : u) uu += v * v;
    beta = 2.0 / uu;
    return true;
}

/// Apply P = I - beta u u^T from the left to rows r0..r0+m-1, columns c0..c1 (inclusive).
template <std::size_t N, std::size_t m>
inline void apply_left(Matrix<N>& H, const std::array<double, m>& u, double beta, std::size_t r0, std::size_t c0,
                       std::size_t c1) {
    for (std::size_t j = c0; j <= c1; ++j) {
        double d = 0.0;
        for (std::size_t i = 0; i < m; ++i) d += u[i] * H[r0 + i][j];
        d *= beta;
        for (std::size_t i = 0; i < m; ++i) H[r0 + i][j] -= d * u[i];
    }
}

/// Apply P from the right to columns c0..c0+m-1, rows r0..r1 (inclusive).
template <std::size_t N, std::size_t m>
inline void apply_right(Matrix<N>& H, const std::array<double, m>& u, double beta, std::size_t c0, std::size_t r0,
                        std::size_t r1) {
    for (std::size_t i = r0; i <= r1; ++i) {
        double d = 0.0;
        for (std::size_t j = 0; j < m; ++j) d += H[i][c0 + j] * u[j];
        d *= beta;
        for (std::size_t j = 0; j < m; ++j) H[i][c0 + j] -= d * u[j];
    }
}

/// Eigenvalues of the 2x2 block [[a, b], [c, d]].
inline void eig2x2(double a, double b, double c, double d, std::complex<double>& l1, std::complex<double>& l2) {
    const double mid = 0.5 * (a + d);
    const double half = 0.5 * (a - d);
    const double disc = half * half + b * c;
    if (disc >= 0.0) {
        const double sq = std::sqrt(disc);
        const double big = mid + (mid >= 0 ? sq : -sq);   // larger-magnitude root without cancellation
        const double det = a * d - b * c;
        const double small = big != 0.0 ? det / big : mid - sq;
        l1 = {big, 0.0};
        l2 = {small, 0.0};
    } else {
        const double im = std::sqrt(-disc);
        l1 = {mid, im};
        l2 = {mid, -im};
    }
}

} // namespace detail

/// Reduce A to upper Hessenberg form in place (similarity transform, Householder).
template <std::size_t N>
void hessenberg(Matrix<N>& A) {
    if constexpr (N > 2) {
        for (std::size_t k = 0; k + 2 < N; ++k) {
            // reflector for the column below the subdiagonal: A[k+1..N-1][k]
            double s = 0.0;
            for (std::size_t i = k + 2; i < N; ++i) s += A[i][k] * A[i][k];
            if (s == 0.0) continue;
            const double norm = std::sqrt(A[k + 1][k] * A[k + 1][k] + s);
            const double alpha = A[k + 1][k] > 0 ? -norm : norm;
            std::array<double, N> u{};
            for (std::size_t i = k + 1; i < N; ++i) u[i] = A[i][k];
            u[k + 1] -= alpha;
            double uu = 0.0;
            for (std::size_t i = k + 1; i < N; ++i) uu += u[i] * u[i];
            const double beta = 2.0 / uu;
            for (std::size_t j = k; j < N; ++j) {                 // left: rows k+1.., all relevant columns
                double d = 0.0;
                for (std::size_t i = k + 1; i < N; ++i) d += u[i] * A[i][j];
                d *= beta;
                for (std::size_t i = k + 1; i < N; ++i) A[i][j] -= d * u[i];
            }
            for (std::size_t i = 0; i < N; ++i) {                 // right: columns k+1..
                double d = 0.0;
                for (std::size_t j = k + 1; j < N; ++j) d += A[i][j] * u[j];
                d *= beta;
                for (std::size_t j = k + 1; j < N; ++j) A[i][j] -= d * u[j];
            }
            A[k + 1][k] = alpha;
            for (std::size_t i = k + 2; i < N; ++i) A[i][k] = 0.0;
        }
    }
}

/// All eigenvalues of a real N x N matrix.
template <std::size_t N>
EigenResult<N> eigenvalues(Matrix<N> H) {
    EigenResult<N> res;
    if constexpr (N == 0) {
        return res;
    } else if constexpr (N == 1) {
        res.values[0] = {H[0][0], 0.0};
        return res;
    } else {
        hessenberg(H);
        constexpr double eps = std::numeric_limits<double>::epsilon();
        const std::size_t max_iter_per_eig = 60;

        std::size_t found = 0;
        auto put = [&](std::complex<double> v) { res.values[found++] = v; };

        long hi = static_cast<long>(N) - 1;
        std::size_t iter = 0;      // sweeps since the last deflation
        double exshift_norm = 0.0;
        for (std::size_t i = 0; i < N; ++i)
            for (std::size_t j = (i ? i - 1 : 0); j < N; ++j) exshift_norm = std::max(exshift_norm, std::abs(H[i][j]));

        while (hi >= 0) {
            // find the start l of the active unreduced block [l, hi]
            long l = hi;
            while (l > 0) {
                const auto ul = static_cast<std::size_t>(l);
                double s = std::abs(H[ul - 1][ul - 1]) + std::abs(H[ul][ul]);
                if (s == 0.0) s = exshift_norm;
                if (std::abs(H[ul][ul - 1]) <= eps * s) { H[ul][ul - 1] = 0.0; break; }
                --l;
            }
            const auto uh = static_cast<std::size_t>(hi);
            if (l == hi) {                                   // 1x1 block converged
                put({H[uh][uh], 0.0});
                --hi;
                iter = 0;
                continue;
            }
            if (l == hi - 1) {                               // 2x2 block converged
                std::complex<double> a, b;
                detail::eig2x2(H[uh - 1][uh - 1], H[uh - 1][uh], H[uh][uh - 1], H[uh][uh], a, b);
                put(a);
                put(b);
                hi -= 2;
                iter = 0;
                continue;
            }
            if constexpr (N >= 3) {   // a 3x3 or larger unreduced block needs a Francis sweep
                if (iter >= max_iter_per_eig) { res.converged = false; break; }
                ++iter;
                ++res.iterations;

                const auto ul = static_cast<std::size_t>(l);
                // shifts: eigenvalues of the trailing 2x2 (via s = sum, t = product), or an
                // exceptional shift every 10 sweeps without deflation to break cycles
                double s, t;
                if (iter % 10 == 0) {
                    const double w = std::abs(H[uh][uh - 1]) + std::abs(H[uh - 1][uh - 2]);
                    s = 1.5 * w;
                    t = w * w;
                } else {
                    s = H[uh - 1][uh - 1] + H[uh][uh];
                    t = H[uh - 1][uh - 1] * H[uh][uh] - H[uh - 1][uh] * H[uh][uh - 1];
                }
                // first column of (H - s1 I)(H - s2 I) = H^2 - s H + t I, restricted to the active block
                double x = H[ul][ul] * H[ul][ul] + H[ul][ul + 1] * H[ul + 1][ul] - s * H[ul][ul] + t;
                double y = H[ul + 1][ul] * (H[ul][ul] + H[ul + 1][ul + 1] - s);
                double z = H[ul + 1][ul] * H[ul + 2][ul + 1];

                // chase the bulge down the active block
                for (std::size_t k = ul; k + 2 <= uh; ++k) {
                    std::array<double, 3> v{x, y, z}, u{};
                    double beta = 0.0;
                    if (detail::householder<3>(v, u, beta)) {
                        const std::size_t c0 = k > ul ? k - 1 : ul;
                        detail::apply_left<N, 3>(H, u, beta, k, c0, uh);
                        const std::size_t r1 = std::min(k + 3, uh);
                        detail::apply_right<N, 3>(H, u, beta, k, ul, r1);
                    }
                    x = H[k + 1][k];
                    y = H[k + 2][k];
                    if (k + 3 <= uh && k + 3 < N) z = H[k + 3][k];
                }
                // final 2-element reflector on rows/cols uh-1, uh
                {
                    std::array<double, 2> v{x, y}, u{};
                    double beta = 0.0;
                    if (detail::householder<2>(v, u, beta)) {
                        detail::apply_left<N, 2>(H, u, beta, uh - 1, uh - 2, uh);
                        detail::apply_right<N, 2>(H, u, beta, uh - 1, ul, uh);
                    }
                }
            }
        }

        // fill unconverged slots with NaN so callers cannot mistake them for eigenvalues
        while (found < N) res.values[found++] = {std::numeric_limits<double>::quiet_NaN(), 0.0};
        std::sort(res.values.begin(), res.values.end(), [](const auto& a, const auto& b) {
            if (a.real() != b.real()) return a.real() > b.real();
            return a.imag() > b.imag();
        });
        return res;
    }
}

} // namespace nds
