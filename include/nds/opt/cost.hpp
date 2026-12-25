// SPDX-License-Identifier: MIT
#pragma once
/// \file opt/cost.hpp
/// Cost functions for trajectory optimisation (v0.5).
///
///   J = phi(x_K) + sum_{k=0}^{K-1} l_k(x_k, u_k)
///
/// A cost type provides
///   double running(std::size_t k, double t, const State<N>& x, const Vec<double, M>& u) const;
///   void   running_derivs(std::size_t k, double t, const State<N>& x, const Vec<double, M>& u,
///                         RunningDerivs<N, M>& d) const;
///   double terminal(const State<N>& x) const;
///   void   terminal_derivs(const State<N>& x, TerminalDerivs<N>& d) const;
///
/// Two implementations: QuadraticCost (analytic derivatives) and GeneralCost (any functor
/// templated on the scalar type, differentiated exactly with nested Dual numbers).
/// Running costs are multiplied by the time step h, so sum_k l_k is a Riemann sum of the
/// continuous running cost and the weights keep their meaning when h changes.

#include <cstddef>

#include "../autodiff.hpp"
#include "../types.hpp"

namespace nds::opt {

/// Derivatives of the running cost at one time step.
template <std::size_t N, std::size_t M>
struct RunningDerivs {
    double l = 0.0;
    State<N> lx{};
    Vec<double, M> lu{};
    Mat<N, N> lxx{};
    Mat<M, M> luu{};
    Mat<M, N> lux{};
};

/// Derivatives of the terminal cost.
template <std::size_t N>
struct TerminalDerivs {
    double phi = 0.0;
    State<N> px{};
    Mat<N, N> pxx{};
};

/// l_k = h [ (x - x*)^T Q (x - x*) / 2 + (u - u*)^T R (u - u*) / 2 ],
/// phi = (x_K - x*)^T Qf (x_K - x*) / 2  (the form of Li & Todorov, ICINCO 2004, Eq. 2,
/// with targets). Q, R, Qf are used as given; pass symmetric matrices.
template <std::size_t N, std::size_t M>
struct QuadraticCost {
    Mat<N, N> Q{};
    Mat<M, M> R{};
    Mat<N, N> Qf{};
    State<N> x_target{};
    Vec<double, M> u_target{};
    double h = 1.0;

    double running(std::size_t, double, const State<N>& x, const Vec<double, M>& u) const {
        return h * (quad(Q, diff(x, x_target)) + quad(R, diff(u, u_target)));
    }
    void running_derivs(std::size_t, double, const State<N>& x, const Vec<double, M>& u,
                        RunningDerivs<N, M>& d) const {
        const State<N> dx = diff(x, x_target);
        const Vec<double, M> du = diff(u, u_target);
        d.l = h * (quad(Q, dx) + quad(R, du));
        for (std::size_t i = 0; i < N; ++i) {
            double s = 0.0;
            for (std::size_t j = 0; j < N; ++j) { s += Q[i][j] * dx[j]; d.lxx[i][j] = h * Q[i][j]; }
            d.lx[i] = h * s;
        }
        for (std::size_t i = 0; i < M; ++i) {
            double s = 0.0;
            for (std::size_t j = 0; j < M; ++j) { s += R[i][j] * du[j]; d.luu[i][j] = h * R[i][j]; }
            d.lu[i] = h * s;
            for (std::size_t j = 0; j < N; ++j) d.lux[i][j] = 0.0;
        }
    }
    double terminal(const State<N>& x) const { return quad(Qf, diff(x, x_target)); }
    void terminal_derivs(const State<N>& x, TerminalDerivs<N>& d) const {
        const State<N> dx = diff(x, x_target);
        d.phi = quad(Qf, dx);
        for (std::size_t i = 0; i < N; ++i) {
            double s = 0.0;
            for (std::size_t j = 0; j < N; ++j) { s += Qf[i][j] * dx[j]; d.pxx[i][j] = Qf[i][j]; }
            d.px[i] = s;
        }
    }

private:
    template <std::size_t P>
    static Vec<double, P> diff(const Vec<double, P>& a, const Vec<double, P>& b) {
        Vec<double, P> r;
        for (std::size_t i = 0; i < P; ++i) r[i] = a[i] - b[i];
        return r;
    }
    template <std::size_t P>
    static double quad(const Mat<P, P>& W, const Vec<double, P>& v) {
        double s = 0.0;
        for (std::size_t i = 0; i < P; ++i)
            for (std::size_t j = 0; j < P; ++j) s += v[i] * W[i][j] * v[j];
        return 0.5 * s;
    }
};

/// Exact gradient and Hessian of a scalar function of z in R^P with nested Dual numbers:
/// z_k = Dual<Dual>(Dual(z_k, [k == j]), Dual([k == i], 0)) gives d.v = df/dz_i (outer) and
/// d.d = d2f/dz_i dz_j. P (P + 1) / 2 sweeps; the gradient comes from the diagonal sweeps.
/// `fn` is called as fn(const Vec<Dual<Dual<double>>, P>&) -> Dual<Dual<double>>.
///
/// `pattern` (v0.8) names the entries that can be non-zero: gradient(i) and hessian(i, j). The others
/// are set to 0 without a sweep. The value is returned by the first sweep; if nothing is non-zero
/// there is one sweep for it.
template <std::size_t P, class Fn, class Pattern>
double value_grad_hess(const Fn& fn, const Vec<double, P>& z, Vec<double, P>& g, Mat<P, P>& H, const Pattern& pattern) {
    using D1 = Dual<double>;
    using D2 = Dual<D1>;
    Vec<D2, P> zd;
    double value = 0.0;
    bool have_value = false;
    for (std::size_t i = 0; i < P; ++i)
        for (std::size_t j = i; j < P; ++j) {
            const bool last = i + 1 == P;   // (P - 1, P - 1) is the last sweep
            if (!(pattern.hessian(i, j) || (i == j && pattern.gradient(i)) || (last && !have_value))) {
                H[i][j] = H[j][i] = 0.0;
                if (i == j) g[i] = 0.0;
                continue;
            }
            for (std::size_t k = 0; k < P; ++k)
                zd[k] = D2(D1(z[k], k == j ? 1.0 : 0.0), D1(k == i ? 1.0 : 0.0, 0.0));
            const D2 r = fn(zd);
            H[i][j] = r.d.d;
            H[j][i] = r.d.d;
            if (i == j) g[i] = r.d.v;
            if (!have_value) { value = r.v.v; have_value = true; }
        }
    return value;
}

/// The same with every entry computed.
template <std::size_t P, class Fn>
double value_grad_hess(const Fn& fn, const Vec<double, P>& z, Vec<double, P>& g, Mat<P, P>& H) {
    struct Dense {
        static constexpr bool gradient(std::size_t) { return true; }
        static constexpr bool hessian(std::size_t, std::size_t) { return true; }
    };
    return value_grad_hess<P>(fn, z, g, H, Dense{});
}

/// Cost from two functors templated on the scalar type T:
///   l(double t, const Vec<T, N>& x, const Vec<T, M>& u) -> T   (multiplied by h here)
///   phi(const Vec<T, N>& x) -> T
/// Both are called with double, and with Dual<Dual<double>> for exact derivatives.
template <std::size_t N, std::size_t M, class L, class Phi>
struct GeneralCost {
    L l;
    Phi phi;
    double h = 1.0;

    double running(std::size_t, double t, const State<N>& x, const Vec<double, M>& u) const {
        return h * static_cast<double>(l(t, x, u));
    }
    void running_derivs(std::size_t, double t, const State<N>& x, const Vec<double, M>& u,
                        RunningDerivs<N, M>& d) const {
        using D2 = Dual<Dual<double>>;
        Vec<double, N + M> z{};
        for (std::size_t i = 0; i < N; ++i) z[i] = x[i];
        for (std::size_t i = 0; i < M; ++i) z[N + i] = u[i];
        Vec<double, N + M> g{};
        Mat<N + M, N + M> H{};
        const double v = value_grad_hess<N + M>(
            [&](const Vec<D2, N + M>& zd) {
                Vec<D2, N> xd;
                Vec<D2, M> ud;
                for (std::size_t i = 0; i < N; ++i) xd[i] = zd[i];
                for (std::size_t i = 0; i < M; ++i) ud[i] = zd[N + i];
                return D2(l(t, xd, ud));
            },
            z, g, H);
        d.l = h * v;
        for (std::size_t i = 0; i < N; ++i) {
            d.lx[i] = h * g[i];
            for (std::size_t j = 0; j < N; ++j) d.lxx[i][j] = h * H[i][j];
        }
        for (std::size_t i = 0; i < M; ++i) {
            d.lu[i] = h * g[N + i];
            for (std::size_t j = 0; j < M; ++j) d.luu[i][j] = h * H[N + i][N + j];
            for (std::size_t j = 0; j < N; ++j) d.lux[i][j] = h * H[N + i][j];
        }
    }
    double terminal(const State<N>& x) const { return static_cast<double>(phi(x)); }
    void terminal_derivs(const State<N>& x, TerminalDerivs<N>& d) const {
        using D2 = Dual<Dual<double>>;
        d.phi = value_grad_hess<N>([&](const Vec<D2, N>& xd) { return D2(phi(xd)); }, x, d.px, d.pxx);
    }
};

/// Helper that deduces the functor types: make_general_cost<N, M>(l, phi, h).
template <std::size_t N, std::size_t M, class L, class Phi>
GeneralCost<N, M, L, Phi> make_general_cost(L l, Phi phi, double h) {
    return GeneralCost<N, M, L, Phi>{l, phi, h};
}

} // namespace nds::opt
