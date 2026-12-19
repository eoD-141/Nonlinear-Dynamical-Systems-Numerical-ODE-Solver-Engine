// SPDX-License-Identifier: MIT
#pragma once
/// \file linalg.hpp
/// Small dense linear algebra: LU factorisation with partial pivoting
/// (Gaussian elimination with partial pivoting; see Golub & Van Loan,
/// "Matrix Computations", ch. 3) and norms.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <utility>

#include "types.hpp"

namespace nds::linalg {

template <std::size_t N>
struct LU {
    Matrix<N> a{};                      ///< packed L (unit diagonal) and U
    std::array<std::size_t, N> piv{};   ///< row permutation
    bool singular = false;
};

/// In-place LU with partial pivoting: P A = L U.
template <std::size_t N>
LU<N> lu_factor(const Matrix<N>& A) {
    LU<N> f{A, {}, false};
    for (std::size_t i = 0; i < N; ++i) f.piv[i] = i;
    for (std::size_t k = 0; k < N; ++k) {
        std::size_t p = k;
        double maxv = std::abs(f.a[k][k]);
        for (std::size_t i = k + 1; i < N; ++i)
            if (std::abs(f.a[i][k]) > maxv) { maxv = std::abs(f.a[i][k]); p = i; }
        if (maxv == 0.0) { f.singular = true; return f; }
        if (p != k) { std::swap(f.a[p], f.a[k]); std::swap(f.piv[p], f.piv[k]); }
        for (std::size_t i = k + 1; i < N; ++i) {
            f.a[i][k] /= f.a[k][k];
            const double l = f.a[i][k];
            for (std::size_t j = k + 1; j < N; ++j) f.a[i][j] -= l * f.a[k][j];
        }
    }
    return f;
}

/// Solve A x = b given the factorisation of A.
template <std::size_t N>
State<N> lu_solve(const LU<N>& f, const State<N>& b) {
    State<N> x{};
    for (std::size_t i = 0; i < N; ++i) x[i] = b[f.piv[i]];
    for (std::size_t i = 0; i < N; ++i)            // forward: L y = P b
        for (std::size_t j = 0; j < i; ++j) x[i] -= f.a[i][j] * x[j];
    for (std::size_t ii = N; ii-- > 0;) {          // backward: U x = y
        for (std::size_t j = ii + 1; j < N; ++j) x[ii] -= f.a[ii][j] * x[j];
        x[ii] /= f.a[ii][ii];
    }
    return x;
}

/// Weighted RMS norm used for error control (Hairer, Norsett & Wanner,
/// "Solving ODEs I", sec. II.4; identical to the DOPRI5 reference code):
/// sqrt( (1/N) sum_i (e_i / (atol + rtol * max(|y_i|, |z_i|)))^2 ).
template <std::size_t N>
double wrms_norm(const State<N>& e, const State<N>& y, const State<N>& z, double rtol, double atol) {
    double s = 0.0;
    for (std::size_t i = 0; i < N; ++i) {
        const double sk = atol + rtol * std::max(std::abs(y[i]), std::abs(z[i]));
        const double r = e[i] / sk;
        s += r * r;
    }
    return std::sqrt(s / static_cast<double>(N));
}

template <std::size_t N>
double norm2(const State<N>& v) {
    double s = 0.0;
    for (double c : v) s += c * c;
    return std::sqrt(s);
}

// ---- v0.5: Cholesky and small rectangular products ---------------------------

/// Cholesky factorisation A = L L^T of a symmetric matrix (Golub & Van Loan,
/// "Matrix Computations", ch. 4). `ok` is false when A is not (numerically) positive
/// definite, i.e. a pivot is <= 0 or not finite; this is the definiteness test of iLQR.
template <std::size_t N>
struct Cholesky {
    Matrix<N> L{};   ///< lower triangle holds L; the strict upper triangle is zero
    bool ok = false;
};

template <std::size_t N>
Cholesky<N> cholesky(const Matrix<N>& A) {
    Cholesky<N> c;
    for (std::size_t j = 0; j < N; ++j) {
        double d = A[j][j];
        for (std::size_t k = 0; k < j; ++k) d -= c.L[j][k] * c.L[j][k];
        if (!(d > 0.0) || !std::isfinite(d)) return c;   // ok stays false
        const double ljj = std::sqrt(d);
        c.L[j][j] = ljj;
        for (std::size_t i = j + 1; i < N; ++i) {
            double s = A[i][j];
            for (std::size_t k = 0; k < j; ++k) s -= c.L[i][k] * c.L[j][k];
            c.L[i][j] = s / ljj;
        }
    }
    c.ok = true;
    return c;
}

/// Solve A x = b given A = L L^T.
template <std::size_t N>
State<N> chol_solve(const Cholesky<N>& c, const State<N>& b) {
    State<N> y{};
    for (std::size_t i = 0; i < N; ++i) {          // L y = b
        double s = b[i];
        for (std::size_t k = 0; k < i; ++k) s -= c.L[i][k] * y[k];
        y[i] = s / c.L[i][i];
    }
    State<N> x{};
    for (std::size_t ii = N; ii-- > 0;) {          // L^T x = y
        double s = y[ii];
        for (std::size_t k = ii + 1; k < N; ++k) s -= c.L[k][ii] * x[k];
        x[ii] = s / c.L[ii][ii];
    }
    return x;
}

/// C = A B with A (R x K) and B (K x C).
template <std::size_t R, std::size_t K, std::size_t C>
Mat<R, C> matmul(const Mat<R, K>& A, const Mat<K, C>& B) {
    Mat<R, C> out{};
    for (std::size_t i = 0; i < R; ++i)
        for (std::size_t k = 0; k < K; ++k) {
            const double a = A[i][k];
            for (std::size_t j = 0; j < C; ++j) out[i][j] += a * B[k][j];
        }
    return out;
}

/// C = A^T B with A (K x R) and B (K x C).
template <std::size_t K, std::size_t R, std::size_t C>
Mat<R, C> matTmul(const Mat<K, R>& A, const Mat<K, C>& B) {
    Mat<R, C> out{};
    for (std::size_t k = 0; k < K; ++k)
        for (std::size_t i = 0; i < R; ++i) {
            const double a = A[k][i];
            for (std::size_t j = 0; j < C; ++j) out[i][j] += a * B[k][j];
        }
    return out;
}

/// y = A x with A (R x C).
template <std::size_t R, std::size_t C>
Vec<double, R> matvec(const Mat<R, C>& A, const Vec<double, C>& x) {
    Vec<double, R> y{};
    for (std::size_t i = 0; i < R; ++i)
        for (std::size_t j = 0; j < C; ++j) y[i] += A[i][j] * x[j];
    return y;
}

/// y = A^T x with A (R x C).
template <std::size_t R, std::size_t C>
Vec<double, C> matTvec(const Mat<R, C>& A, const Vec<double, R>& x) {
    Vec<double, C> y{};
    for (std::size_t i = 0; i < R; ++i)
        for (std::size_t j = 0; j < C; ++j) y[j] += A[i][j] * x[i];
    return y;
}

/// A <- (A + A^T) / 2, to remove rounding asymmetry from products such as B^T V B.
template <std::size_t N>
void symmetrize(Matrix<N>& A) {
    for (std::size_t i = 0; i < N; ++i)
        for (std::size_t j = i + 1; j < N; ++j) {
            const double m = 0.5 * (A[i][j] + A[j][i]);
            A[i][j] = m;
            A[j][i] = m;
        }
}

} // namespace nds::linalg
