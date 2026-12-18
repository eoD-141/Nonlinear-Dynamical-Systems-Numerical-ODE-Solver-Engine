// SPDX-License-Identifier: MIT
#pragma once
/// \file autodiff.hpp
/// Forward-mode automatic differentiation with dual numbers.
///
/// A dual number a + b*eps with eps^2 = 0 carries a value and one directional
/// derivative. Evaluating f on x + e_j*eps yields f(x) + (df/dx_j)*eps, i.e.
/// column j of the Jacobian, exact up to floating-point rounding (no
/// finite-difference truncation error). Background: A. Griewank, A. Walther,
/// "Evaluating Derivatives", 2nd ed., SIAM, 2008 (forward mode).

#include <cmath>
#include <cstddef>
#include <ostream>
#include <type_traits>

#include "types.hpp"

namespace nds {

template <class T>
struct Dual {
    T v{};  ///< value
    T d{};  ///< derivative (tangent) component

    constexpr Dual() = default;
    constexpr Dual(T value) : v(value), d(T{}) {}            // NOLINT: implicit lift of constants
    constexpr Dual(T value, T deriv) : v(value), d(deriv) {}

    constexpr Dual& operator+=(const Dual& o) { v += o.v; d += o.d; return *this; }
    constexpr Dual& operator-=(const Dual& o) { v -= o.v; d -= o.d; return *this; }
    constexpr Dual& operator*=(const Dual& o) { d = d * o.v + v * o.d; v *= o.v; return *this; }
    constexpr Dual& operator/=(const Dual& o) {
        d = (d * o.v - v * o.d) / (o.v * o.v);
        v /= o.v;
        return *this;
    }
};

// ---- arithmetic -----------------------------------------------------------
template <class T> constexpr Dual<T> operator+(Dual<T> a) { return a; }
template <class T> constexpr Dual<T> operator-(Dual<T> a) { return {-a.v, -a.d}; }

template <class T> constexpr Dual<T> operator+(Dual<T> a, const Dual<T>& b) { return a += b; }
template <class T> constexpr Dual<T> operator-(Dual<T> a, const Dual<T>& b) { return a -= b; }
template <class T> constexpr Dual<T> operator*(Dual<T> a, const Dual<T>& b) { return a *= b; }
template <class T> constexpr Dual<T> operator/(Dual<T> a, const Dual<T>& b) { return a /= b; }

// mixed with arithmetic scalars (int, double, ...) without ambiguity
template <class T, class S, class = std::enable_if_t<std::is_arithmetic_v<S>>>
constexpr Dual<T> operator+(Dual<T> a, S s) { a.v += static_cast<T>(s); return a; }
template <class T, class S, class = std::enable_if_t<std::is_arithmetic_v<S>>>
constexpr Dual<T> operator+(S s, Dual<T> a) { a.v += static_cast<T>(s); return a; }
template <class T, class S, class = std::enable_if_t<std::is_arithmetic_v<S>>>
constexpr Dual<T> operator-(Dual<T> a, S s) { a.v -= static_cast<T>(s); return a; }
template <class T, class S, class = std::enable_if_t<std::is_arithmetic_v<S>>>
constexpr Dual<T> operator-(S s, const Dual<T>& a) { return {static_cast<T>(s) - a.v, -a.d}; }
template <class T, class S, class = std::enable_if_t<std::is_arithmetic_v<S>>>
constexpr Dual<T> operator*(Dual<T> a, S s) { a.v *= static_cast<T>(s); a.d *= static_cast<T>(s); return a; }
template <class T, class S, class = std::enable_if_t<std::is_arithmetic_v<S>>>
constexpr Dual<T> operator*(S s, Dual<T> a) { return a * s; }
template <class T, class S, class = std::enable_if_t<std::is_arithmetic_v<S>>>
constexpr Dual<T> operator/(Dual<T> a, S s) { a.v /= static_cast<T>(s); a.d /= static_cast<T>(s); return a; }
template <class T, class S, class = std::enable_if_t<std::is_arithmetic_v<S>>>
constexpr Dual<T> operator/(S s, const Dual<T>& a) {
    const T sv = static_cast<T>(s);
    return {sv / a.v, -sv * a.d / (a.v * a.v)};
}

// comparisons act on the value part (needed for branches such as abs/max)
template <class T> constexpr bool operator<(const Dual<T>& a, const Dual<T>& b) { return a.v < b.v; }
template <class T> constexpr bool operator>(const Dual<T>& a, const Dual<T>& b) { return a.v > b.v; }
template <class T> constexpr bool operator==(const Dual<T>& a, const Dual<T>& b) { return a.v == b.v && a.d == b.d; }

template <class T>
std::ostream& operator<<(std::ostream& os, const Dual<T>& a) { return os << '(' << a.v << " + " << a.d << " eps)"; }

// ---- elementary functions (chain rule) ------------------------------------
template <class T> Dual<T> sin(const Dual<T>& a)  { using std::sin; using std::cos; return {sin(a.v),  cos(a.v) * a.d}; }
template <class T> Dual<T> cos(const Dual<T>& a)  { using std::sin; using std::cos; return {cos(a.v), -sin(a.v) * a.d}; }
template <class T> Dual<T> tan(const Dual<T>& a)  { using std::tan; const T t = tan(a.v); return {t, (T(1) + t * t) * a.d}; }
template <class T> Dual<T> exp(const Dual<T>& a)  { using std::exp; const T e = exp(a.v); return {e, e * a.d}; }
template <class T> Dual<T> log(const Dual<T>& a)  { using std::log; return {log(a.v), a.d / a.v}; }
template <class T> Dual<T> sqrt(const Dual<T>& a) { using std::sqrt; const T s = sqrt(a.v); return {s, a.d / (T(2) * s)}; }
template <class T> Dual<T> tanh(const Dual<T>& a) { using std::tanh; const T t = tanh(a.v); return {t, (T(1) - t * t) * a.d}; }
template <class T> Dual<T> sinh(const Dual<T>& a) { using std::sinh; using std::cosh; return {sinh(a.v), cosh(a.v) * a.d}; }
template <class T> Dual<T> cosh(const Dual<T>& a) { using std::sinh; using std::cosh; return {cosh(a.v), sinh(a.v) * a.d}; }
template <class T> Dual<T> atan(const Dual<T>& a) { using std::atan; return {atan(a.v), a.d / (T(1) + a.v * a.v)}; }
template <class T> Dual<T> abs(const Dual<T>& a)  { return a.v < T(0) ? -a : a; }  // derivative undefined at 0; returns +d
template <class T> Dual<T> asin(const Dual<T>& a) { using std::asin; using std::sqrt; return {asin(a.v), a.d / sqrt(T(1) - a.v * a.v)}; }
template <class T> Dual<T> acos(const Dual<T>& a) { using std::acos; using std::sqrt; return {acos(a.v), -a.d / sqrt(T(1) - a.v * a.v)}; }
/// atan2(y, x): d = (x y' - y x') / (x^2 + y^2).
template <class T> Dual<T> atan2(const Dual<T>& y, const Dual<T>& x) {
    using std::atan2;
    return {atan2(y.v, x.v), (x.v * y.d - y.v * x.d) / (x.v * x.v + y.v * y.v)};
}

/// u^p for constant real exponent p: d = p u^(p-1) u'.
template <class T> Dual<T> pow(const Dual<T>& a, double p) {
    using std::pow;
    const T vp = pow(a.v, static_cast<T>(p));
    return {vp, static_cast<T>(p) * pow(a.v, static_cast<T>(p - 1.0)) * a.d};
}
/// u^w for dual exponent: d = u^w (w' ln u + w u'/u). Requires u > 0.
template <class T> Dual<T> pow(const Dual<T>& a, const Dual<T>& w) {
    using std::pow; using std::log;
    const T vp = pow(a.v, w.v);
    return {vp, vp * (w.d * log(a.v) + w.v * a.d / a.v)};
}
/// c^u for constant base c > 0.
template <class T> Dual<T> pow(double c, const Dual<T>& a) {
    using std::pow; using std::log;
    const T vp = pow(static_cast<T>(c), a.v);
    return {vp, vp * log(static_cast<T>(c)) * a.d};
}

// ---- Jacobian -------------------------------------------------------------

/// Exact Jacobian J_ij = d f_i / d x_j of an autonomous-or-not system
/// f(t, x, dx) at (t, x), computed with N forward-mode sweeps.
/// The system must be callable with Vec<Dual<double>, N>.
template <std::size_t N, class F>
Matrix<N> jacobian(const F& f, double t, const State<N>& x) {
    Matrix<N> J{};
    Vec<Dual<double>, N> xd{};
    Vec<Dual<double>, N> fd{};
    for (std::size_t j = 0; j < N; ++j) {
        for (std::size_t k = 0; k < N; ++k) xd[k] = Dual<double>(x[k], k == j ? 1.0 : 0.0);
        f(t, xd, fd);
        for (std::size_t i = 0; i < N; ++i) J[i][j] = fd[i].d;
    }
    return J;
}

/// Exact gradient of a scalar function V(q), q in R^M, with M forward-mode sweeps.
/// `V` must be callable as V(const Vec<Dual<double>, M>&) -> Dual<double>.
template <std::size_t M, class Fn>
State<M> gradient(const Fn& V, const State<M>& q) {
    State<M> g{};
    Vec<Dual<double>, M> qd{};
    for (std::size_t j = 0; j < M; ++j) {
        for (std::size_t k = 0; k < M; ++k) qd[k] = Dual<double>(q[k], k == j ? 1.0 : 0.0);
        g[j] = V(qd).d;
    }
    return g;
}

} // namespace nds
