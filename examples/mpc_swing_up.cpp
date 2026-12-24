// SPDX-License-Identifier: MIT
// Benchmark (v0.6): swing-up and balancing by model-predictive control (MPC).
//
// The controller always plans with the nominal model (RK4, h = 0.01 s). The plant is integrated
// by DP45 (rtol 1e-10) and may have another mass, another start angle, or be kicked. The state is
// measured exactly and computation time is not simulated.
//
//   R1  shrinking horizon (fixed end time) with the v0.5 cost of case P2, T = 6 s and T = 8 s,
//       against the open-loop plan and its feedback gains, on the five v0.5 perturbations
//   R2  receding horizon, 5 s, running state cost + Riccati terminal cost, 20 s of simulation
//   R3  the same controller, kicked at t = 15 s while balancing: 0.3 and 1.5 rad/s
//   R4  horizon length, R5 iterations per step, R6 steps between solves (m = 1.0 and 1.1)
//   R7  double pendulum with two torques, R8 acrobot: nominal and m2 +10 %
//
// The receding-horizon weights were chosen on nominal plants only.
// Usage: mpc_swing_up [out_dir] [--quick]    (--quick: only R1, R2 and R3)
// Writes mpc_<run>_traj.csv (t, x..., u..., solve_ms, iterations, fallback) and mpc_summary.csv.

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <limits>
#include <optional>
#include <string>
#include <vector>

#include "nds/nds.hpp"

namespace fs = std::filesystem;
using namespace nds;
using namespace nds::opt;

namespace {

constexpr double kPi = 3.14159265358979323846;
constexpr double kH = 0.01;

double wrap_pi(double a) { return std::remainder(a - kPi, 2.0 * kPi); }   // distance from pi mod 2 pi

template <std::size_t N>
double angle_error(const State<N>& x) {
    double e = 0.0;
    for (std::size_t i = 0; i < N / 2; ++i) e = std::max(e, std::abs(wrap_pi(x[i])));
    return e;
}
template <std::size_t N>
double rate_error(const State<N>& x) {
    double e = 0.0;
    for (std::size_t i = N / 2; i < N; ++i) e = std::max(e, std::abs(x[i]));
    return e;
}
template <std::size_t N>
double endpoint_error(const State<N>& x) { return std::max(angle_error<N>(x), rate_error<N>(x)); }

/// First sample from which the plant stays within 0.05 rad and 0.1 rad/s of upright until the
/// end of the run; -1 if it is not upright at the end.
template <std::size_t N>
double time_upright(const std::vector<double>& t, const std::vector<State<N>>& x) {
    double since = -1.0;
    for (std::size_t k = x.size(); k-- > 0;) {
        if (angle_error<N>(x[k]) >= 0.05 || rate_error<N>(x[k]) >= 0.1) break;
        since = t[k];
    }
    return since;
}

struct Stats {
    double t_up = -1.0, end_err = 0.0, effort = 0.0, saturated = 0.0;
    double ms_median = 0.0, ms_p99 = 0.0, ms_max = 0.0;
    std::size_t fallbacks = 0;
};

std::ofstream g_summary;

/// Run controller + plant, write the trajectory, print and return the statistics.
template <std::size_t N, std::size_t M, class Model, class Plant>
Stats run(const std::string& name, const Model& model, const Plant& plant, const QuadraticCost<N, M>& cost,
          const ControlLimits<M>& lim, const MpcOptions& opt, const LocalLqr<N, M>* lqr, const State<N>& x0,
          std::size_t steps, const std::vector<Kick<N>>& kicks, const fs::path& dir) {
    MpcController<N, M, Model, QuadraticCost<N, M>> mpc(
        model, cost, kH, lim, opt, lqr ? std::optional<LocalLqr<N, M>>(*lqr) : std::nullopt);
    mpc.reset(0.0, State<N>{});   // first solve, to convergence; planned offline for the nominal start (hanging at rest)
    const double first_ms = mpc.last().solve_ms;
    std::vector<double> ms;
    std::vector<MpcStepInfo> info;
    const auto r = simulate_closed_loop<N, M>(
        plant, [&](std::size_t, double t, const State<N>& x) { return mpc.step(t, x); }, x0, 0.0, kH, steps, kicks,
        ClosedLoopOptions{}, [&](std::size_t k) {
            info.push_back(mpc.last());
            if (k > 0 && mpc.last().replanned) ms.push_back(mpc.last().solve_ms);
        });

    Stats s;
    s.t_up = r.ok ? time_upright<N>(r.t, r.x) : -1.0;
    s.end_err = r.ok ? endpoint_error<N>(r.x.back()) : std::numeric_limits<double>::infinity();
    s.fallbacks = mpc.fallbacks();
    std::size_t sat = 0;
    for (const auto& u : r.u)
        for (std::size_t i = 0; i < M; ++i) {
            s.effort += u[i] * u[i] * kH;
            if (u[i] >= lim.hi[i] - 1e-12 || u[i] <= lim.lo[i] + 1e-12) ++sat;
        }
    s.saturated = 100.0 * static_cast<double>(sat) / static_cast<double>(std::max<std::size_t>(1, r.u.size() * M));
    if (!ms.empty()) {
        std::sort(ms.begin(), ms.end());
        s.ms_median = ms[ms.size() / 2];
        s.ms_p99 = ms[(ms.size() - 1) * 99 / 100];
        s.ms_max = ms.back();
    }
    std::printf("%-22s %8.2f %10.2e %8.2f %6.1f%% %5zu %8.3f %8.3f %8.3f %8.2f\n", name.c_str(), s.t_up, s.end_err, s.effort,
                s.saturated, s.fallbacks, s.ms_median, s.ms_p99, s.ms_max, first_ms);
    g_summary << name << "," << s.t_up << "," << s.end_err << "," << s.effort << "," << s.saturated << "," << s.fallbacks
              << "," << s.ms_median << "," << s.ms_p99 << "," << s.ms_max << ","
              << first_ms << "\n";

    std::ofstream f(dir / ("mpc_" + name + "_traj.csv"));
    f << std::setprecision(10) << "t";
    for (std::size_t i = 0; i < N; ++i) f << ",x" << i;
    for (std::size_t i = 0; i < M; ++i) f << ",u" << i;
    f << ",solve_ms,iterations,fallback\n";
    for (std::size_t k = 0; k < r.u.size(); ++k) {
        f << r.t[k];
        for (double v : r.x[k]) f << "," << v;
        for (double v : r.u[k]) f << "," << v;
        f << "," << info[k].solve_ms << "," << info[k].iterations << "," << (info[k].fallback ? 1 : 0) << "\n";
    }
    return s;
}

void header(const char* title) {
    std::printf("\n%s\n%-22s %8s %10s %8s %7s %5s %8s %8s %8s %8s\n", title, "run", "upright", "end err", "int u^2", "sat",
                "fallb", "med ms", "p99 ms", "max ms", "first ms");
}

struct Pert { const char* tag; const char* name; double mass; double dtheta; };
const Pert kPerts[] = {{"none", "none", 1.0, 0.0},
                       {"m102", "mass +2%", 1.02, 0.0},
                       {"m110", "mass +10%", 1.1, 0.0},
                       {"th05", "theta0 + 0.05 rad", 1.0, 0.05},
                       {"m110th05", "mass +10%, theta0 + 0.05", 1.1, 0.05}};

/// Diagonal weights for N/2 angles and N/2 rates, and the Riccati terminal cost at upright.
template <std::size_t N, std::size_t M, class Model>
LocalLqr<N, M> receding_cost(const Model& model, double q_rate, double r, QuadraticCost<N, M>& c) {
    c.h = kH;
    for (std::size_t i = 0; i < N; ++i) {
        c.Q[i][i] = i < N / 2 ? 1.0 : q_rate;
        c.x_target[i] = i < N / 2 ? kPi : 0.0;
    }
    for (std::size_t i = 0; i < M; ++i) c.R[i][i] = r;
    const auto lqr = local_lqr<N, M>(model, c.x_target, Vec<double, M>{}, c.Q, c.R, kH);
    c.Qf = lqr.dare.P;
    std::printf("Riccati terminal cost (N = %zu, M = %zu): %s, %zu iterations, residual %.1e, spectral radius %.5f\n", N, M,
                lqr.valid ? "ok" : "FAILED", lqr.dare.iterations, lqr.dare.residual, lqr.dare.spectral_radius);
    return lqr;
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
    g_summary.open(dir / "mpc_summary.csv");
    g_summary << std::setprecision(10) << "run,t_upright,end_err,int_u2,saturated_pct,fallbacks,ms_median,ms_p99,ms_max,first_solve_ms\n";

    const systems::ControlledPendulum model;
    const ControlLimits<1> lim({-2.0}, {2.0});
    std::printf("MPC swing-up benchmark, h = %.2f s, model RK4, plant DP45 (rtol 1e-10)\n", kH);
    std::printf("upright = first time from which angle error < 0.05 rad and rate < 0.1 rad/s until the end (-1: never)\n\n");

    // ---- R1: shrinking horizon, cost of v0.5 case P2 -------------------------------------
    QuadraticCost<2, 1> p2;
    p2.h = kH;
    p2.R[0][0] = 1e-5;
    p2.Qf = {{{1.0, 0.0}, {0.0, 1.0}}};
    p2.x_target = {kPi, 0.0};
    struct R1Row { double open, gains, mpc; };
    for (const std::size_t K : {std::size_t{600}, std::size_t{800}}) {
        const std::string T = std::to_string(K / 100);
        header(("R1: shrinking horizon, T = " + T + " s, cost of P2, 1 iteration per step").c_str());
        MpcOptions o;
        o.horizon = K;
        o.mode = HorizonMode::Shrinking;
        const auto plan = ilqr<2, 1>(model, p2, State<2>{}, std::vector<Vec<double, 1>>(K, {0.0}), kH, lim);
        std::vector<R1Row> rows;
        for (const auto& p : kPerts) {
            systems::ControlledPendulum plant = model;
            plant.m = p.mass;
            const State<2> x0{p.dtheta, 0.0};
            const Stats s = run<2, 1>("R1_T" + T + "_" + p.tag, model, plant, p2, lim, o, nullptr, x0, K, {}, dir);
            rows.push_back({endpoint_error<2>(track<2, 1>(plant, plan, x0, lim, false).back()),
                            endpoint_error<2>(track<2, 1>(plant, plan, x0, lim, true).back()), s.end_err});
        }
        std::printf("\nEnd-point error at T = %s s:\n%-28s %12s %12s %12s\n", T.c_str(), "perturbation", "open loop", "gains", "MPC");
        for (std::size_t i = 0; i < rows.size(); ++i)
            std::printf("%-28s %12.3e %12.3e %12.3e\n", kPerts[i].name, rows[i].open, rows[i].gains, rows[i].mpc);
    }

    // ---- R2: receding horizon ------------------------------------------------------------
    std::printf("\n");
    QuadraticCost<2, 1> rc;
    const auto lqr = receding_cost<2, 1>(model, 0.1, 0.5, rc);
    MpcOptions ro;
    ro.horizon = 500;
    header("R2: receding horizon 5 s, 1 iteration per step, 20 s");
    for (const auto& p : kPerts) {
        systems::ControlledPendulum plant = model;
        plant.m = p.mass;
        run<2, 1>(std::string("R2_") + p.tag, model, plant, rc, lim, ro, &lqr, State<2>{p.dtheta, 0.0}, 2000, {}, dir);
    }

    // ---- R3: kicks -------------------------------------------------------------------------
    header("R3: kicked at t = 15 s while upright, 30 s");
    for (const double dw : {0.3, 1.5})
        for (const double mass : {1.0, 1.1}) {
            systems::ControlledPendulum plant = model;
            plant.m = mass;
            const std::string name = std::string("R3_kick") + (dw < 1.0 ? "03" : "15") + (mass > 1.0 ? "_m110" : "_none");
            run<2, 1>(name, model, plant, rc, lim, ro, &lqr, State<2>{}, 3000, {Kick<2>{15.0, {0.0, dw}}}, dir);
        }
    if (quick) return 0;

    // ---- R4-R6: horizon, iterations per step, steps between solves --------------------------
    auto sweep = [&](const std::string& tag, const MpcOptions& o) {
        for (const double mass : {1.0, 1.1}) {
            systems::ControlledPendulum plant = model;
            plant.m = mass;
            run<2, 1>(tag + (mass > 1.0 ? "_m110" : "_none"), model, plant, rc, lim, o, &lqr, State<2>{}, 2000, {}, dir);
        }
    };
    header("R4: horizon length");
    for (const std::size_t K : {50u, 100u, 200u, 300u, 400u, 500u, 600u}) {
        MpcOptions o = ro;
        o.horizon = K;
        sweep("R4_K" + std::to_string(K), o);
    }
    header("R5: iterations per step (conv = up to 200, until converged)");
    for (const std::size_t it : {1u, 2u, 5u, 200u}) {
        MpcOptions o = ro;
        o.iters_per_step = it;
        sweep("R5_it" + (it == 200 ? std::string("conv") : std::to_string(it)), o);
    }
    header("R5 (switched off): warm start without feedback gains; regularisation not carried over");
    {
        MpcOptions o = ro;
        o.warm_start_gains = false;
        sweep("R5_plainwarm", o);
        o = ro;
        o.carry_mu = false;
        sweep("R5_nocarry", o);
    }
    header("R6: control steps between solves (feedback gains in between)");
    for (const std::size_t n : {1u, 5u, 10u, 20u}) {
        MpcOptions o = ro;
        o.replan_every = n;
        sweep("R6_n" + std::to_string(n), o);
    }

    // ---- R7, R8: double pendulum and acrobot ----------------------------------------------
    std::printf("\n");
    {
        const systems::ControlledDoublePendulum dp;
        QuadraticCost<4, 2> c;
        const auto l = receding_cost<4, 2>(dp, 0.1, 0.1, c);
        MpcOptions o;
        o.horizon = 300;
        header("R7: double pendulum, |tau| <= 20 N m, receding 3 s, 20 s");
        for (const double m2 : {1.0, 1.1}) {
            systems::ControlledDoublePendulum plant = dp;
            plant.m2 = m2;
            run<4, 2>(m2 > 1.0 ? "R7_m110" : "R7_none", dp, plant, c, ControlLimits<2>({-20.0, -20.0}, {20.0, 20.0}), o, &l,
                      State<4>{}, 2000, {}, dir);
        }
    }
    std::printf("\n");
    {
        const systems::Acrobot ac;
        QuadraticCost<4, 1> c;
        const auto l = receding_cost<4, 1>(ac, 0.1, 0.1, c);
        MpcOptions o;
        o.horizon = 500;
        header("R8: acrobot, |tau| <= 20 N m, receding 5 s, 20 s");
        for (const double m2 : {1.0, 1.1}) {
            systems::Acrobot plant = ac;
            plant.m2 = m2;
            run<4, 1>(m2 > 1.0 ? "R8_m110" : "R8_none", ac, plant, c, ControlLimits<1>({-20.0}, {20.0}), o, &l, State<4>{},
                      2000, {}, dir);
        }
    }
    std::printf("\nCSV files written to %s\n", dir.string().c_str());
    return 0;
}
