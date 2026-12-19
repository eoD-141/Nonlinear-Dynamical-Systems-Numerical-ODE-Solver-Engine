// SPDX-License-Identifier: MIT
#pragma once
/// \file opt/discretize.hpp
/// Discrete dynamics for trajectory optimisation (v0.5).
///
/// A controlled system f(t, x, u, dx) becomes the map x_{k+1} = F(x_k, u_k): one classical
/// RK4 step of size h with u held constant over the step (zero-order hold). Its Jacobians
/// A = dF/dx and B = dF/du are computed exactly (up to rounding) by pushing Dual numbers
/// through the whole RK4 step, one forward-mode sweep per column: the optimiser gets the
/// derivatives of the map it actually uses ("discretise, then differentiate").

#include <cstddef>

#include "../autodiff.hpp"
#include "../types.hpp"

namespace nds::opt {

/// f(t, x, u, dx) callable with double and Dual<double> states and controls.
template <class F, std::size_t N, std::size_t M>
concept ControlledRhs =
    requires(const F& f, double t, const Vec<double, N>& x, const Vec<double, M>& u, Vec<double, N>& dx) {
        f(t, x, u, dx);
    } &&
    requires(const F& f, double t, const Vec<Dual<double>, N>& x, const Vec<Dual<double>, M>& u,
             Vec<Dual<double>, N>& dx) {
        f(t, x, u, dx);
    };

/// One RK4 step of size h from (t, x) with constant control u, for any scalar type T.
/// Same tableau as nds::RK4::step (Hairer, Norsett & Wanner, "Solving ODEs I", sec. II.1).
template <std::size_t N, std::size_t M, class F, class T>
Vec<T, N> rk4_zoh(const F& f, double t, const Vec<T, N>& x, const Vec<T, M>& u, double h) {
    Vec<T, N> k1, k2, k3, k4, y;
    f(t, x, u, k1);
    for (std::size_t i = 0; i < N; ++i) y[i] = x[i] + (0.5 * h) * k1[i];
    f(t + 0.5 * h, y, u, k2);
    for (std::size_t i = 0; i < N; ++i) y[i] = x[i] + (0.5 * h) * k2[i];
    f(t + 0.5 * h, y, u, k3);
    for (std::size_t i = 0; i < N; ++i) y[i] = x[i] + h * k3[i];
    f(t + h, y, u, k4);
    Vec<T, N> out;
    for (std::size_t i = 0; i < N; ++i) out[i] = x[i] + (h / 6.0) * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i]);
    return out;
}

/// One explicit Euler step x + h f(t, x, u). First order; offered only so the benchmark can
/// show what a low-order discrete model does to the optimal controls.
template <std::size_t N, std::size_t M, class F, class T>
Vec<T, N> euler_zoh(const F& f, double t, const Vec<T, N>& x, const Vec<T, M>& u, double h) {
    Vec<T, N> k1, out;
    f(t, x, u, k1);
    for (std::size_t i = 0; i < N; ++i) out[i] = x[i] + h * k1[i];
    return out;
}

/// Which one-step map defines x_{k+1} = F(x_k, u_k).
enum class ZohMethod { RK4, Euler };

/// F(x, u) with the chosen one-step map, for any scalar type T.
template <std::size_t N, std::size_t M, class F, class T>
Vec<T, N> zoh_step(ZohMethod m, const F& f, double t, const Vec<T, N>& x, const Vec<T, M>& u, double h) {
    return m == ZohMethod::Euler ? euler_zoh<N, M>(f, t, x, u, h) : rk4_zoh<N, M>(f, t, x, u, h);
}

/// F(x, u) together with A = dF/dx (N x N) and B = dF/du (N x M), using N + M Dual sweeps
/// through the step (4 Dual evaluations of f each for RK4). Returns F(x, u) (the value part).
template <std::size_t N, std::size_t M, class F>
State<N> zoh_jacobian(ZohMethod method, const F& f, double t, const State<N>& x, const Vec<double, M>& u,
                      double h, Mat<N, N>& A, Mat<N, M>& B) {
    Vec<Dual<double>, N> xd;
    Vec<Dual<double>, M> ud;
    State<N> value{};
    for (std::size_t j = 0; j < N + M; ++j) {
        for (std::size_t i = 0; i < N; ++i) xd[i] = Dual<double>(x[i], i == j ? 1.0 : 0.0);
        for (std::size_t i = 0; i < M; ++i) ud[i] = Dual<double>(u[i], N + i == j ? 1.0 : 0.0);
        const Vec<Dual<double>, N> y = zoh_step<N, M>(method, f, t, xd, ud, h);
        for (std::size_t i = 0; i < N; ++i) {
            if (j < N) A[i][j] = y[i].d;
            else B[i][j - N] = y[i].d;
            if (j == 0) value[i] = y[i].v;
        }
    }
    return value;
}

/// RK4 version of zoh_jacobian.
template <std::size_t N, std::size_t M, class F>
State<N> rk4_zoh_jacobian(const F& f, double t, const State<N>& x, const Vec<double, M>& u, double h,
                          Mat<N, N>& A, Mat<N, M>& B) {
    return zoh_jacobian<N, M>(ZohMethod::RK4, f, t, x, u, h, A, B);
}

} // namespace nds::opt
