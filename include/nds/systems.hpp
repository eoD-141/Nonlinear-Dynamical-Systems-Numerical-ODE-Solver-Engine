// SPDX-License-Identifier: MIT
#pragma once
/// \file systems.hpp
/// Benchmark dynamical systems, written as templates on the scalar type so the same
/// code is integrated with double and differentiated with Dual<double>.

#include <array>
#include <cmath>

#include "types.hpp"

namespace nds::systems {

/// Lorenz (1963): x' = sigma (y - x), y' = x (rho - z) - y, z' = x y - beta z.
struct Lorenz {
    double sigma = 10.0, rho = 28.0, beta = 8.0 / 3.0;
    template <class T>
    void operator()(double, const Vec<T, 3>& s, Vec<T, 3>& ds) const {
        ds[0] = sigma * (s[1] - s[0]);
        ds[1] = s[0] * (rho - s[2]) - s[1];
        ds[2] = s[0] * s[1] - beta * s[2];
    }
    /// Divergence of the vector field (constant): -(sigma + 1 + beta).
    double divergence() const { return -(sigma + 1.0 + beta); }
};

/// Van der Pol oscillator x'' - mu (1 - x^2) x' + x = 0 as a first-order system
/// (x0 = x, x1 = x'). Stiff for large mu.
struct VanDerPol {
    double mu = 1.0;
    template <class T>
    void operator()(double, const Vec<T, 2>& s, Vec<T, 2>& ds) const {
        ds[0] = s[1];
        ds[1] = mu * (1.0 - s[0] * s[0]) * s[1] - s[0];
    }
};

// ---------------------------------------------------------------------------
// Hamiltonian benchmarks (v0.2). State layout for canonical systems: x = (q, p).
// ---------------------------------------------------------------------------

/// Kepler problem in the plane: H(q, p) = |p|^2 / 2 - 1 / |q| (separable).
/// Used as the separable symplectic benchmark, following the example in
/// Hairer, Lubich & Wanner, Acta Numerica 12 (2003), sec. 1, with initial values
/// q = (1 - e, 0), p = (0, sqrt((1 + e) / (1 - e))), which give H = -1/2 and period 2 pi.
struct Kepler {
    // --- separable-Hamiltonian interface (q, p in R^2) ---
    template <class T>
    T kinetic(const Vec<T, 2>& p) const { return 0.5 * (p[0] * p[0] + p[1] * p[1]); }
    template <class T>
    T potential(const Vec<T, 2>& q) const { using std::sqrt; return -1.0 / sqrt(q[0] * q[0] + q[1] * q[1]); }
    void dT_dp(const State<2>& p, State<2>& g) const { g = p; }
    void dV_dq(const State<2>& q, State<2>& g) const {
        const double r2 = q[0] * q[0] + q[1] * q[1];
        const double r3 = r2 * std::sqrt(r2);
        g[0] = q[0] / r3;
        g[1] = q[1] / r3;
    }
    double energy(const State<2>& q, const State<2>& p) const { return kinetic(p) + potential(q); }

    // --- first-order ODE form, x = (q1, q2, p1, p2) ---
    template <class T>
    void operator()(double, const Vec<T, 4>& x, Vec<T, 4>& dx) const {
        using std::sqrt;
        const T r2 = x[0] * x[0] + x[1] * x[1];
        const T r3 = r2 * sqrt(r2);
        dx[0] = x[2];
        dx[1] = x[3];
        dx[2] = -x[0] / r3;
        dx[3] = -x[1] / r3;
    }
    double energy(const State<4>& x) const { return energy(State<2>{x[0], x[1]}, State<2>{x[2], x[3]}); }

    static State<4> initial(double e) { return {1.0 - e, 0.0, 0.0, std::sqrt((1.0 + e) / (1.0 - e))}; }
};

/// Simple pendulum q'' = -w0^2 sin q: H(q, p) = p^2 / 2 - w0^2 cos q (separable).
struct SimplePendulum {
    double w0 = 1.0;

    template <class T>
    T kinetic(const Vec<T, 1>& p) const { return 0.5 * p[0] * p[0]; }
    template <class T>
    T potential(const Vec<T, 1>& q) const { using std::cos; return -w0 * w0 * cos(q[0]); }
    void dT_dp(const State<1>& p, State<1>& g) const { g = p; }
    void dV_dq(const State<1>& q, State<1>& g) const { g[0] = w0 * w0 * std::sin(q[0]); }
    double energy(const State<1>& q, const State<1>& p) const { return kinetic(p) + potential(q); }

    template <class T>
    void operator()(double, const Vec<T, 2>& x, Vec<T, 2>& dx) const {
        using std::sin;
        dx[0] = x[1];
        dx[1] = -w0 * w0 * sin(x[0]);
    }
    double energy(const State<2>& x) const { return energy(State<1>{x[0]}, State<1>{x[1]}); }
};

/// Planar double pendulum (point masses m1, m2 on massless rods l1, l2, gravity g),
/// angles measured from the downward vertical.
///
/// Canonical form, x = (theta1, theta2, p1, p2). With D = theta1 - theta2 the mass matrix is
///   M(theta) = [[(m1+m2) l1^2, m2 l1 l2 cos D], [m2 l1 l2 cos D, m2 l2^2]],
/// p = M theta', and H = p^T M^{-1} p / 2 + V(theta), V = -(m1+m2) g l1 cos theta1 - m2 g l2 cos theta2.
/// M depends on theta, so H is NOT separable: explicit Verlet / Forest-Ruth do not apply.
/// (Lagrangian and momenta: Brown University APMA 0340 notes; Hamilton's equations derived
/// from them and verified in tests/test_symplectic.cpp against a Dual-number gradient of H.)
struct DoublePendulum {
    double m1 = 1.0, m2 = 1.0, l1 = 1.0, l2 = 1.0, g = 9.81;

    /// H(theta, p), templated so tests can differentiate it with Dual numbers.
    template <class T>
    T hamiltonian(const Vec<T, 4>& x) const {
        using std::cos;
        const T cd = cos(x[0] - x[1]);
        const double a = (m1 + m2) * l1 * l1, c = m2 * l2 * l2;
        const T b = m2 * l1 * l2 * cd;
        const T det = a * c - b * b;
        const T kin = (c * x[2] * x[2] - 2.0 * b * x[2] * x[3] + a * x[3] * x[3]) / (2.0 * det);
        const T pot = -(m1 + m2) * g * l1 * cos(x[0]) - m2 * g * l2 * cos(x[1]);
        return kin + pot;
    }
    double energy(const State<4>& x) const { return hamiltonian(x); }

    /// Hamilton's equations: theta' = M^{-1} p, p' = -dH/dtheta.
    template <class T>
    void operator()(double, const Vec<T, 4>& x, Vec<T, 4>& dx) const {
        using std::cos; using std::sin;
        const T d = x[0] - x[1];
        const T cd = cos(d), sd = sin(d);
        const double a = (m1 + m2) * l1 * l1, c = m2 * l2 * l2, k = m2 * l1 * l2;
        const T b = k * cd;
        const T det = a * c - b * b;                       // = m2 l1^2 l2^2 (m1 + m2 sin^2 D) > 0
        const T& p1 = x[2];
        const T& p2 = x[3];
        dx[0] = (c * p1 - b * p2) / det;
        dx[1] = (a * p2 - b * p1) / det;
        // T_kin = Nk / (2 det), Nk = c p1^2 - 2 b p1 p2 + a p2^2; dT_kin/dD by the quotient rule.
        const T Nk = c * p1 * p1 - 2.0 * b * p1 * p2 + a * p2 * p2;
        const T dNk = 2.0 * k * sd * p1 * p2;              // d b / dD = -k sin D
        const T ddet = 2.0 * k * k * sd * cd;              // d det / dD = -2 b db/dD
        const T dTdD = (dNk * det - Nk * ddet) / (2.0 * det * det);
        dx[2] = -dTdD - (m1 + m2) * g * l1 * sin(x[0]);
        dx[3] = dTdD - m2 * g * l2 * sin(x[1]);
    }

    /// Canonical momenta from angular velocities: p = M(theta) omega.
    State<4> to_canonical(const State<4>& s) const {
        const double cd = std::cos(s[0] - s[1]);
        const double a = (m1 + m2) * l1 * l1, b = m2 * l1 * l2 * cd, c = m2 * l2 * l2;
        return {s[0], s[1], a * s[2] + b * s[3], b * s[2] + c * s[3]};
    }
};

/// The same double pendulum in Lagrangian form, x = (theta1, theta2, omega1, omega2),
/// from the Euler-Lagrange equations of the Lagrangian above:
///   (m1+m2) l1 w1' + m2 l2 cos D w2' = -m2 l2 w2^2 sin D - (m1+m2) g sin theta1
///   l1 cos D w1' + l2 w2'           =  l1 w1^2 sin D - g sin theta2
/// Used to cross-check the canonical form.
struct DoublePendulumLagrangian {
    double m1 = 1.0, m2 = 1.0, l1 = 1.0, l2 = 1.0, g = 9.81;

    template <class T>
    void operator()(double, const Vec<T, 4>& x, Vec<T, 4>& dx) const {
        using std::cos; using std::sin;
        const T d = x[0] - x[1];
        const T cd = cos(d), sd = sin(d);
        const T& w1 = x[2];
        const T& w2 = x[3];
        // 2x2 system [A11 A12; A21 A22] [w1'; w2'] = [r1; r2]
        const double A11 = (m1 + m2) * l1, A22 = l2;
        const T A12 = m2 * l2 * cd, A21 = l1 * cd;
        const T r1 = -m2 * l2 * w2 * w2 * sd - (m1 + m2) * g * sin(x[0]);
        const T r2 = l1 * w1 * w1 * sd - g * sin(x[1]);
        const T det = A11 * A22 - A12 * A21;
        dx[0] = w1;
        dx[1] = w2;
        dx[2] = (r1 * A22 - A12 * r2) / det;
        dx[3] = (A11 * r2 - A21 * r1) / det;
    }

    double energy(const State<4>& x) const {
        const double cd = std::cos(x[0] - x[1]);
        const double kin = 0.5 * (m1 + m2) * l1 * l1 * x[2] * x[2] + 0.5 * m2 * l2 * l2 * x[3] * x[3] +
                           m2 * l1 * l2 * x[2] * x[3] * cd;
        return kin - (m1 + m2) * g * l1 * std::cos(x[0]) - m2 * g * l2 * std::cos(x[1]);
    }
};

// ---------------------------------------------------------------------------
// Chaos benchmark (v0.4)
// ---------------------------------------------------------------------------

/// Forced Duffing oscillator x'' + delta x' + alpha x + beta x^3 = gamma cos(omega t)
/// as x0 = x, x1 = x'. Defaults are the v0.4 benchmark set (delta 0.1, alpha -1, beta 1,
/// omega 1.4), used on the Brown University APMA 0340 Duffing notes with gamma in [0.30, 0.35].
struct Duffing {
    double delta = 0.1, alpha = -1.0, beta = 1.0, gamma = 0.35, omega = 1.4;
    template <class T>
    void operator()(double t, const Vec<T, 2>& s, Vec<T, 2>& ds) const {
        using std::cos;
        ds[0] = s[1];
        ds[1] = -delta * s[1] - alpha * s[0] - beta * s[0] * s[0] * s[0] + gamma * cos(omega * t);
    }
    /// Forcing period 2 pi / omega.
    double period() const { return 2.0 * 3.14159265358979323846 / omega; }
    /// Trace of the Jacobian (constant): -delta, so lambda_1 + lambda_2 = -delta.
    double divergence() const { return -delta; }
};

// ---------------------------------------------------------------------------
// Controlled systems (v0.5): f(t, x, u, dx), templated on T for both x and u
// ---------------------------------------------------------------------------

/// Torque-driven damped pendulum, angle theta from the DOWNWARD vertical (as SimplePendulum):
///   theta'' = -(g/l) sin theta - mu/(m l^2) theta' + u/(m l^2),  x = (theta, theta'), u = torque.
/// This is Li & Todorov (ICINCO 2004), Eqs. 33-34, with their angle x1 (from upright)
/// replaced by theta = x1 + pi (sin(x1 + pi) = -sin x1). Defaults are their parameters:
/// m = l = 1, g = 9.8, mu = 0.01. The swing-up goes from theta = 0 to theta = pi.
struct ControlledPendulum {
    double m = 1.0, l = 1.0, g = 9.8, mu = 0.01;

    template <class T>
    void operator()(double, const Vec<T, 2>& x, const Vec<T, 1>& u, Vec<T, 2>& dx) const {
        using std::sin;
        const double ml2 = m * l * l;
        dx[0] = x[1];
        dx[1] = -(g / l) * sin(x[0]) - (mu / ml2) * x[1] + u[0] / ml2;
    }
    /// E = m l^2 theta'^2 / 2 - m g l cos theta; dE/dt = -mu theta'^2 + u theta'.
    template <class T>
    T energy(const Vec<T, 2>& x) const {
        using std::cos;
        return 0.5 * m * l * l * x[1] * x[1] - m * g * l * cos(x[0]);
    }
};

/// ControlledPendulum with parameters p = (mass, torque bias d) as an argument, for online
/// estimation (v0.7): theta'' = -(g/l) sin theta + (u + d - mu theta') / (m l^2).
/// The mass shows only while u + d - mu theta' is not zero, because it cancels out of gravity.
struct PendulumMassBias {
    double l = 1.0, g = 9.8, mu = 0.01;

    template <class T>
    void operator()(double, const Vec<T, 2>& x, const Vec<T, 1>& u, const Vec<T, 2>& p, Vec<T, 2>& dx) const {
        using std::sin;
        dx[0] = x[1];
        dx[1] = -(g / l) * sin(x[0]) + (u[0] + p[1] - mu * x[1]) / (p[0] * (l * l));
    }
};

namespace detail {
/// Double pendulum in Lagrangian form (as DoublePendulumLagrangian) with generalised
/// forces Q1, Q2 on the absolute angles. A shoulder torque tau1 (ground -> link 1) and an
/// elbow torque tau2 (link 1 -> link 2) do virtual work tau1 d(theta1) + tau2 d(theta2 - theta1),
/// so Q1 = tau1 - tau2 and Q2 = tau2. The Euler-Lagrange equations are the ones of
/// DoublePendulumLagrangian with the first divided by l1 and the second by m2 l2, so the
/// forces enter as Q1 / l1 and Q2 / (m2 l2).
/// m2 may be a plain number or, for its estimation, a T.
template <class T, class Mass>
void double_pendulum_forced(double m1, const Mass& m2, double l1, double l2, double g, const Vec<T, 4>& x,
                            const T& Q1, const T& Q2, Vec<T, 4>& dx) {
    using std::cos; using std::sin;
    const T d = x[0] - x[1];
    const T cd = cos(d), sd = sin(d);
    const T& w1 = x[2];
    const T& w2 = x[3];
    const Mass A11 = (m1 + m2) * l1;
    const double A22 = l2;
    const T A12 = m2 * l2 * cd, A21 = l1 * cd;
    const T r1 = -m2 * l2 * w2 * w2 * sd - (m1 + m2) * g * sin(x[0]) + Q1 / l1;
    const T r2 = l1 * w1 * w1 * sd - g * sin(x[1]) + Q2 / (m2 * l2);
    const T det = A11 * A22 - A12 * A21;
    dx[0] = w1;
    dx[1] = w2;
    dx[2] = (r1 * A22 - A12 * r2) / det;
    dx[3] = (A11 * r2 - A21 * r1) / det;
}
} // namespace detail

/// Double pendulum with a shoulder torque u0 and an elbow torque u1,
/// x = (theta1, theta2, omega1, omega2), absolute angles from the downward vertical.
/// Input power: dE/dt = u0 omega1 + u1 (omega2 - omega1).
struct ControlledDoublePendulum {
    double m1 = 1.0, m2 = 1.0, l1 = 1.0, l2 = 1.0, g = 9.81;

    template <class T>
    void operator()(double, const Vec<T, 4>& x, const Vec<T, 2>& u, Vec<T, 4>& dx) const {
        detail::double_pendulum_forced(m1, m2, l1, l2, g, x, T(u[0] - u[1]), u[1], dx);
    }
    double energy(const State<4>& x) const {
        return DoublePendulumLagrangian{m1, m2, l1, l2, g}.energy(x);
    }
};

/// ControlledDoublePendulum with the second mass as parameter p[0], for online estimation (v0.7).
struct DoublePendulumMass2 {
    double m1 = 1.0, l1 = 1.0, l2 = 1.0, g = 9.81;

    template <class T>
    void operator()(double, const Vec<T, 4>& x, const Vec<T, 2>& u, const Vec<T, 1>& p, Vec<T, 4>& dx) const {
        detail::double_pendulum_forced(m1, p[0], l1, l2, g, x, T(u[0] - u[1]), u[1], dx);
    }
};

/// Acrobot: the same double pendulum with the elbow torque only (u0 = tau2, tau1 = 0).
/// Underactuated swing-up benchmark (M. W. Spong, IEEE Control Systems 15(1), 1995);
/// parameters here are the library's unit defaults, not Spong's.
struct Acrobot {
    double m1 = 1.0, m2 = 1.0, l1 = 1.0, l2 = 1.0, g = 9.81;

    template <class T>
    void operator()(double, const Vec<T, 4>& x, const Vec<T, 1>& u, Vec<T, 4>& dx) const {
        detail::double_pendulum_forced(m1, m2, l1, l2, g, x, T(-u[0]), u[0], dx);
    }
    double energy(const State<4>& x) const {
        return DoublePendulumLagrangian{m1, m2, l1, l2, g}.energy(x);
    }
};

} // namespace nds::systems
