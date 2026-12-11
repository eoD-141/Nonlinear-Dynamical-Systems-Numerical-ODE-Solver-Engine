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

} // namespace nds::linalg
