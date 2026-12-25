// SPDX-License-Identifier: MIT
#pragma once
/// \file expr/presets.hpp
/// Example models in the NDS model language, shared by nds_run and NDS Studio.

#include <array>
#include <string_view>

namespace nds::expr {

struct Preset {
    std::string_view name;
    std::string_view title;
    std::string_view source;
    std::string_view solver;   ///< suggested solver key (see runtime.hpp)
    double t1;                 ///< suggested end time
};

inline constexpr std::array<Preset, 13> presets{{
    {"lorenz", "Lorenz attractor", R"(# Lorenz (1963): chaotic attractor
param sigma = 10, rho = 28, beta = 8/3
x' = sigma*(y - x)
y' = x*(rho - z) - y
z' = x*y - beta*z
init x = 1, y = 1, z = 1
)", "dp45", 50.0},
    {"vanderpol", "Van der Pol (stiff, mu = 500)", R"(# Van der Pol oscillator  x'' - mu (1 - x^2) x' + x = 0,  stiff for large mu
param mu = 500
x' = v
v' = mu*(1 - x^2)*v - x
init x = 2, v = 0
)", "cn", 3000.0},
    {"double_pendulum", "Double pendulum (Lagrangian form)", R"(# Double pendulum, point masses m1, m2 on rods l1, l2; angles from the downward vertical
param m1 = 1, m2 = 1, l1 = 1, l2 = 1, g = 9.81
let d   = th1 - th2
let a11 = (m1 + m2)*l1
let a12 = m2*l2*cos(d)
let a21 = l1*cos(d)
let a22 = l2
let r1  = -m2*l2*w2^2*sin(d) - (m1 + m2)*g*sin(th1)
let r2  = l1*w1^2*sin(d) - g*sin(th2)
let det = a11*a22 - a12*a21
th1' = w1
th2' = w2
w1'  = (r1*a22 - a12*r2)/det
w2'  = (a11*r2 - a21*r1)/det
init th1 = pi/2, th2 = pi/2, w1 = 0, w2 = 0
)", "gl4", 20.0},
    {"kepler", "Kepler orbit (e = 0.6)", R"(# Kepler problem H = |p|^2/2 - 1/|q|  (partitioned: Verlet / Forest-Ruth apply)
param e = 0.6
let r3 = (q1^2 + q2^2)^1.5
q1' = p1
q2' = p2
p1' = -q1/r3
p2' = -q2/r3
init q1 = 1 - e, q2 = 0, p1 = 0, p2 = sqrt((1 + e)/(1 - e))
)", "fr4", 62.83185307179586},
    {"pendulum", "Simple pendulum", R"(# Simple pendulum q'' = -w0^2 sin q  (partitioned: Verlet / Forest-Ruth apply)
param w0 = 1
q' = p
p' = -w0^2*sin(q)
init q = 2, p = 0
)", "verlet", 100.0},
    {"duffing", "Forced Duffing oscillator", R"(# Duffing oscillator x'' + d x' + a x + b x^3 = gam cos(w t)
param d = 0.3, a = -1, b = 1, gam = 0.5, w = 1.2
x' = v
v' = -d*v - a*x - b*x^3 + gam*cos(w*t)
init x = 1, v = 0
)", "dp45", 200.0},
    {"rossler", "Rossler attractor", R"(# Rossler (1976)
param a = 0.2, b = 0.2, c = 5.7
x' = -y - z
y' = x + a*y
z' = b + z*(x - c)
init x = 1, y = 1, z = 1
)", "dp45", 200.0},
    {"duffing_pd", "Duffing, period doubling (v0.4 benchmark)", R"(# Duffing x'' + d x' + a x + b x^3 = gam cos(w t), benchmark set of NDS v0.4:
# d = 0.1, a = -1, b = 1, w = 1.4, gam swept 0.30 .. 0.35 (Brown University APMA 0340 notes:
# period 4 at gam = 0.338, strange attractor at gam = 0.35). Stroboscopic period: 2*pi/w
param d = 0.1, a = -1, b = 1, gam = 0.35, w = 1.4
x' = v
v' = -d*v - a*x - b*x^3 + gam*cos(w*t)
init x = 1, v = 0
)", "dp45", 2000.0},
    {"henon_heiles", "Henon-Heiles (E = 1/8)", R"(# Henon & Heiles (1964): H = (px^2 + py^2)/2 + (x^2 + y^2)/2 + x^2 y - y^3/3
# Partitioned, so Verlet / Forest-Ruth apply. px(0) is chosen so that H = E; section: x = 0 upwards.
# y0 = 0.1 lies on a regular torus; y0 = -0.1 gives a chaotic orbit (lambda_1 about 0.06)
param E = 1/8, y0 = 0.1
x' = px
y' = py
px' = -x - 2*x*y
py' = -y - x^2 + y^2
init x = 0, y = y0, px = sqrt(2*E - y0^2 + 2*y0^3/3), py = 0
)", "dp45", 2000.0},
    {"pendulum_swingup", "Pendulum swing-up, |u| <= 2 (v0.5 iLQR)", R"(# Torque-limited pendulum swing-up (NDS v0.5 benchmark P2). Parameters and cost from
# Li & Todorov, ICINCO 2004, Eqs. 33-35; theta from the downward vertical (0 = hanging).
# Optimise tab / nds_run --ilqr; the other tabs simulate with u = 0.
param g = 9.8, l = 1, m = 1, mu = 0.01, umax = 2
control u in [-umax, umax]
th' = w
w'  = -(g/l)*sin(th) - mu/(m*l^2)*w + u/(m*l^2)
init th = 0, w = 0
cost running = 0.5e-5*u^2
cost final   = 0.5*((th - pi)^2 + w^2)
horizon T = 6, dt = 0.01
)", "rk4", 6.0},
    {"double_pendulum_swingup", "Double pendulum swing-up, 2 torques (v0.5 iLQR)", R"(# Double pendulum with a shoulder torque u1 and an elbow torque u2 (NDS v0.5 benchmark D1).
# Generalised forces Q1 = u1 - u2, Q2 = u2; angles from the downward vertical.
param m1 = 1, m2 = 1, l1 = 1, l2 = 1, g = 9.81, umax = 20
control u1 in [-umax, umax], u2 in [-umax, umax]
let d   = th1 - th2
let a11 = (m1 + m2)*l1
let a12 = m2*l2*cos(d)
let a21 = l1*cos(d)
let a22 = l2
let r1  = -m2*l2*w2^2*sin(d) - (m1 + m2)*g*sin(th1) + (u1 - u2)/l1
let r2  = l1*w1^2*sin(d) - g*sin(th2) + u2/(m2*l2)
let det = a11*a22 - a12*a21
th1' = w1
th2' = w2
w1'  = (r1*a22 - a12*r2)/det
w2'  = (a11*r2 - a21*r1)/det
init th1 = 0, th2 = 0, w1 = 0, w2 = 0
cost running = 0.5e-3*(u1^2 + u2^2)
cost final   = 50*((th1 - pi)^2 + (th2 - pi)^2) + 5*(w1^2 + w2^2)
horizon T = 5, dt = 0.01
)", "rk4", 5.0},
    {"pendulum_mpc", "Pendulum under MPC, |u| <= 2 (v0.6)", R"(# Torque-limited pendulum for model-predictive control (NDS v0.6 benchmark R2):
# Optimise tab, Closed loop (MPC), or  nds_run --mpc --plant m=1.1 --kick 15:w=0.3
# The running state cost rewards arriving early and staying up; without it, a horizon that moves
# with the clock would never be in a hurry. theta from the downward vertical (0 = hanging).
param g = 9.8, l = 1, m = 1, mu = 0.01, umax = 2
control u in [-umax, umax]
let e = th - pi
th' = w
w'  = -(g/l)*sin(th) - mu/(m*l^2)*w + u/(m*l^2)
init th = 0, w = 0
cost running = 0.5*(e^2 + 0.1*w^2) + 0.25*u^2
# Riccati solution for these parameters, weights and dt (nds::opt::local_lqr at th = pi)
cost final   = 0.5*(31.2122*e^2 + 2*9.85157*e*w + 3.14232*w^2)
horizon T = 5, dt = 0.01
)", "rk4", 20.0},
    {"pendulum_adaptive", "Pendulum that learns its mass and a torque bias (v0.7)", R"(# The pendulum of pendulum_mpc with an unknown mass m and an unknown constant torque d
# (NDS v0.7 benchmark R3): Optimise tab, Closed loop (MPC), or
#   nds_run --preset pendulum_adaptive --mpc --plant m=1.1 --plant d=0.2 --noise th=0.002
#           --noise w=0.02 --estimate m=0.2:0.5:2 --estimate d=0.3:-1:1
# The cost asks for u + d = 0: holding the pendulum against a bias d takes u = -d.
param g = 9.8, l = 1, m = 1, mu = 0.01, umax = 2, d = 0
control u in [-umax, umax]
let e = th - pi
th' = w
w'  = -(g/l)*sin(th) + (u + d - mu*w)/(m*l^2)
init th = 0, w = 0
cost running = 0.5*(e^2 + 0.1*w^2) + 0.25*(u + d)^2
# Riccati solution for m = 1 (as in pendulum_mpc); it is not updated with the mass
cost final   = 0.5*(31.2122*e^2 + 2*9.85157*e*w + 3.14232*w^2)
horizon T = 5, dt = 0.01
)", "rk4", 20.0},
}};

inline const Preset* find_preset(std::string_view name) {
    for (const auto& p : presets)
        if (p.name == name) return &p;
    return nullptr;
}

} // namespace nds::expr
