// SPDX-License-Identifier: MIT
// Benchmark (v0.5): swing-up by iLQR trajectory optimisation.
//
// Cases (T = horizon, h = 0.01 s, controls start at zero):
//   P1   pendulum, Li & Todorov (ICINCO 2004) parameters and cost (Eqs. 33-35), no limit, T = 4 s
//   P2s  same with |u| <= 2 N m and T = 4 s (reported: what iLQR finds from u = 0)
//   P2   same with |u| <= 2 N m and T = 6 s, box-QP limits (Tassa, Mansard & Todorov 2014)
//   P2c  P2 with naive clamping in the forward pass instead of the box QP
//   P1e  P1 with an explicit-Euler discrete model instead of RK4 (comparison only)
//   D1   double pendulum, torques at both joints, |tau| <= 20 N m, T = 5 s
//   A1   acrobot (elbow torque only), |tau| <= 20 N m, T = 5 s: attempted and reported
//
// For each case: iterations, final cost, end-point error, wall time, how many controls sit
// on a limit, and the gap between the RK4 trajectory and a DP45 (rtol 1e-10) re-simulation
// of the same piecewise-constant controls. Then: random restarts for P2, and closed-loop
// (u = u_bar + K (x - x_bar)) vs open-loop tracking under +10 % mass and a 0.05 rad offset.
//
// Usage: swing_up [out_dir] [--quick]
// Writes swingup_<case>_traj.csv (t, x..., u...) and swingup_<case>_iters.csv per case,
// swingup_restarts.csv and swingup_tracking.csv.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <random>
#include <string>
#include <vector>

#include "nds/nds.hpp"

namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;
using namespace nds;
using namespace nds::opt;

namespace {

constexpr double kPi = 3.14159265358979323846;

double wrap_pi(double a) { return std::remainder(a - kPi, 2.0 * kPi); }   // distance from pi mod 2 pi

template <std::size_t N>
double endpoint_error(const State<N>& x) {
    // angles (first N/2 states) measured from upright mod 2 pi, rates as they are
    double e = 0.0;
    for (std::size_t i = 0; i < N; ++i) e = std::max(e, std::abs(i < N / 2 ? wrap_pi(x[i]) : x[i]));
    return e;
}

/// Gap between the discrete trajectory and a DP45 re-simulation of the same controls.
template <std::size_t N, std::size_t M, class F>
double dp45_gap(const F& f, const IlqrResult<N, M>& r) {
    SolverOptions o;
    o.rtol = 1e-10;
    o.atol = 1e-12;
    DormandPrince45 dp(o);
    State<N> x = r.x[0];
    double gap = 0.0;
    for (std::size_t k = 0; k < r.u.size(); ++k) {
        const Vec<double, M> u = r.u[k];
        auto fk = [&](double t, const State<N>& s, State<N>& ds) { f(t, s, u, ds); };
        const double t = r.t0 + static_cast<double>(k) * r.h;
        dp.integrate(fk, t, t + r.h, x);
        for (std::size_t i = 0; i < N; ++i) gap = std::max(gap, std::abs(x[i] - r.x[k + 1][i]));
    }
    return gap;
}

template <std::size_t N, std::size_t M>
void write_case(const fs::path& dir, const std::string& name, const IlqrResult<N, M>& r) {
    std::ofstream t(dir / ("swingup_" + name + "_traj.csv"));
    t << std::setprecision(10) << "t";
    for (std::size_t i = 0; i < N; ++i) t << ",x" << i;
    for (std::size_t i = 0; i < M; ++i) t << ",u" << i;
    t << "\n";
    for (std::size_t k = 0; k < r.x.size(); ++k) {
        t << r.t0 + static_cast<double>(k) * r.h;
        for (double v : r.x[k]) t << "," << v;
        for (std::size_t i = 0; i < M; ++i) t << "," << (k < r.u.size() ? r.u[k][i] : r.u.back()[i]);
        t << "\n";
    }
    std::ofstream it(dir / ("swingup_" + name + "_iters.csv"));
    it << std::setprecision(12) << "iter,cost,expected,actual,z,alpha,mu,k_max,restarts,ms\n";
    for (const auto& l : r.history)
        it << l.iter << "," << l.cost << "," << l.expected << "," << l.actual << "," << l.z << "," << l.alpha << ","
           << l.mu << "," << l.k_max << "," << l.backward_restarts << "," << l.ms << "\n";
}

template <std::size_t N, std::size_t M, class F>
void report(const char* name, const F& f, const IlqrResult<N, M>& r, double ms, const ControlLimits<M>& lim,
            const fs::path& dir) {
    std::size_t on_limit = 0;
    double umax = 0.0;
    for (const auto& u : r.u)
        for (std::size_t i = 0; i < M; ++i) {
            umax = std::max(umax, std::abs(u[i]));
            if (std::isfinite(lim.hi[i]) && (u[i] >= lim.hi[i] - 1e-12 || u[i] <= lim.lo[i] + 1e-12)) ++on_limit;
        }
    std::printf("%-4s %5zu %-10s %12.6g %10.3e %9.1f %8.3f %6.1f%% %10.2e\n", name, r.iterations, r.stop_reason.c_str(),
                r.cost, endpoint_error(r.x.back()), ms, umax,
                100.0 * static_cast<double>(on_limit) / static_cast<double>(r.u.size() * M), dp45_gap(f, r));
    write_case(dir, name, r);
}

double ms_since(Clock::time_point t0) { return std::chrono::duration<double, std::milli>(Clock::now() - t0).count(); }

QuadraticCost<2, 1> pendulum_cost(double h) {
    QuadraticCost<2, 1> c;
    c.h = h;
    c.R[0][0] = 1e-5;
    c.Qf = {{{1.0, 0.0}, {0.0, 1.0}}};
    c.x_target = {kPi, 0.0};
    return c;
}

} // namespace

int main(int argc, char** argv) {
    fs::path dir = "out";
    bool quick = false;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--quick") quick = true;
        else dir = a;
    }
    fs::create_directories(dir);
    const double h = 0.01;
    const std::size_t restarts = quick ? 3 : 10;

    std::printf("iLQR swing-up benchmark (h = %.2f s, controls start at 0)\n\n", h);
    std::printf("%-4s %5s %-10s %12s %10s %9s %8s %7s %10s\n", "case", "iters", "stop", "cost J", "end err",
                "time ms", "max|u|", "on lim", "DP45 gap");

    systems::ControlledPendulum pend;
    const auto pc = pendulum_cost(h);
    const State<2> p0{0.0, 0.0};
    ControlLimits<1> none1;
    ControlLimits<1> lim2({-2.0}, {2.0});

    // P1: unlimited, T = 4 s
    auto t0 = Clock::now();
    const auto P1 = ilqr<2, 1>(pend, pc, p0, std::vector<Vec<double, 1>>(400, {0.0}), h);
    report("P1", pend, P1, ms_since(t0), none1, dir);

    // P1e: explicit Euler discrete model
    IlqrOptions eul;
    eul.discretization = ZohMethod::Euler;
    t0 = Clock::now();
    const auto P1e = ilqr<2, 1>(pend, pc, p0, std::vector<Vec<double, 1>>(400, {0.0}), h, none1, eul);
    report("P1e", pend, P1e, ms_since(t0), none1, dir);

    // P2s: |u| <= 2, T = 4 s
    t0 = Clock::now();
    const auto P2s = ilqr<2, 1>(pend, pc, p0, std::vector<Vec<double, 1>>(400, {0.0}), h, lim2);
    report("P2s", pend, P2s, ms_since(t0), lim2, dir);

    // P2: |u| <= 2, T = 6 s, box QP
    t0 = Clock::now();
    const auto P2 = ilqr<2, 1>(pend, pc, p0, std::vector<Vec<double, 1>>(600, {0.0}), h, lim2);
    report("P2", pend, P2, ms_since(t0), lim2, dir);

    // P2c: naive clamping
    IlqrOptions clamp;
    clamp.limit_method = LimitMethod::Clamp;
    t0 = Clock::now();
    const auto P2c = ilqr<2, 1>(pend, pc, p0, std::vector<Vec<double, 1>>(600, {0.0}), h, lim2, clamp);
    report("P2c", pend, P2c, ms_since(t0), lim2, dir);

    // D1: double pendulum, both joints
    systems::ControlledDoublePendulum dpend;
    QuadraticCost<4, 2> dc;
    dc.h = h;
    dc.R = {{{1e-3, 0.0}, {0.0, 1e-3}}};
    dc.Qf = {{{100.0, 0, 0, 0}, {0, 100.0, 0, 0}, {0, 0, 10.0, 0}, {0, 0, 0, 10.0}}};
    dc.x_target = {kPi, kPi, 0.0, 0.0};
    ControlLimits<2> lim20({-20.0, -20.0}, {20.0, 20.0});
    IlqrOptions longer;
    longer.max_iter = 1000;
    t0 = Clock::now();
    const auto D1 = ilqr<4, 2>(dpend, dc, State<4>{}, std::vector<Vec<double, 2>>(500, {0.0, 0.0}), h, lim20, longer);
    report("D1", dpend, D1, ms_since(t0), lim20, dir);

    // A1: acrobot, elbow torque only
    systems::Acrobot acro;
    QuadraticCost<4, 1> ac;
    ac.h = h;
    ac.R[0][0] = 1e-3;
    ac.Qf = dc.Qf;
    ac.x_target = dc.x_target;
    ControlLimits<1> lim20a({-20.0}, {20.0});
    t0 = Clock::now();
    const auto A1 = ilqr<4, 1>(acro, ac, State<4>{}, std::vector<Vec<double, 1>>(500, {0.0}), h, lim20a, longer);
    report("A1", acro, A1, ms_since(t0), lim20a, dir);

    // ---- random restarts on P2 --------------------------------------------------------
    std::printf("\nRandom restarts, P2 (|u| <= 2, T = 6 s), initial u_k ~ U(-2, 2), seed 2026:\n");
    std::printf("%4s %6s %12s %10s\n", "run", "iters", "cost J", "end err");
    std::ofstream rs(dir / "swingup_restarts.csv");
    rs << std::setprecision(12) << "run,iters,cost,end_err,stop\n";
    std::mt19937 rng(2026u);
    std::uniform_real_distribution<double> ud(-2.0, 2.0);
    for (std::size_t r = 0; r < restarts; ++r) {
        std::vector<Vec<double, 1>> u0(600);
        for (auto& u : u0) u[0] = ud(rng);
        const auto R = ilqr<2, 1>(pend, pc, p0, u0, h, lim2);
        std::printf("%4zu %6zu %12.6g %10.3e\n", r, R.iterations, R.cost, endpoint_error(R.x.back()));
        rs << r << "," << R.iterations << "," << R.cost << "," << endpoint_error(R.x.back()) << "," << R.stop_reason << "\n";
    }

    // ---- feedback gains under model error ----------------------------------------------
    std::printf("\nTracking the P2 solution on a perturbed plant (end-point error, max over states):\n");
    std::printf("%-28s %12s %12s\n", "perturbation", "open loop", "closed loop");
    std::ofstream tr(dir / "swingup_tracking.csv");
    tr << std::setprecision(12) << "perturbation,open_loop,closed_loop\n";
    struct Pert { const char* name; double mass; double dtheta; };
    for (const Pert& pz : {Pert{"none", 1.0, 0.0}, Pert{"mass +2%", 1.02, 0.0}, Pert{"mass +10%", 1.1, 0.0},
                          Pert{"theta0 + 0.05 rad", 1.0, 0.05}, Pert{"mass +10% and theta0 + 0.05", 1.1, 0.05}}) {
        systems::ControlledPendulum plant = pend;
        plant.m = pz.mass;
        const State<2> x0{pz.dtheta, 0.0};
        const auto xo = track<2, 1>(plant, P2, x0, lim2, false);
        const auto xc = track<2, 1>(plant, P2, x0, lim2, true);
        const double eo = endpoint_error(xo.back()), ec = endpoint_error(xc.back());
        std::printf("%-28s %12.3e %12.3e\n", pz.name, eo, ec);
        tr << '"' << pz.name << "\"," << eo << "," << ec << "\n";
    }
    std::printf("\nCSV files written to %s\n", dir.string().c_str());
    return 0;
}
