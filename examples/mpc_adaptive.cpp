// SPDX-License-Identifier: MIT
// Benchmark (v0.7): model-predictive control that learns an unknown mass or torque bias online.
//
// Four controllers get the same noisy sensors and plan with the v0.6 receding-horizon MPC:
//   A  v0.6: raw measurements, nominal parameters
//   B  filter: state from the extended Kalman filter, nominal parameters
//   C  adaptive: state and parameters from the filter, handed to MPC at every step
//   D  oracle: state from the filter, true parameters from the start
//
//   R1 mass error          R2 torque bias          R3 both, both estimated
//   R4 bias present, only the mass estimated       R5 only the angle is measured
//   R6 kicks, with and without the filter's gate   R7 the mass jumps while balancing, kick later
//   R8 noise level         R9 double pendulum with a wrong second mass
//
// Every case is run with 20 noise seeds. The filter settings are first guesses, checked on nominal
// plants only (the mean normalised innovation squared should equal the number of sensors).
// Usage: mpc_adaptive [out_dir] [--quick]     (--quick: 4 seeds)
// Writes adaptive_summary.csv, adaptive_runs.csv (one line per run) and adaptive_<name>_traj.csv.

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <functional>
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

enum class Ctl { A_Raw, B_Filter, C_Adaptive, D_Oracle };
constexpr std::array<Ctl, 4> kAll{Ctl::A_Raw, Ctl::B_Filter, Ctl::C_Adaptive, Ctl::D_Oracle};
const char* name_of(Ctl c) {
    constexpr const char* names[] = {"A", "B", "C", "D"};
    return names[static_cast<int>(c)];
}

/// What is controlled: dynamics with parameters, weights, limits, filter settings.
template <std::size_t N, std::size_t M, std::size_t P, class F>
struct Problem {
    F f;
    QuadraticCost<N, M> cost;                 ///< Qf is filled in by tuned()
    ControlLimits<M> limits;
    std::size_t horizon = 500;
    EstimatorOptions<N, P> est;               ///< p0 = nominal parameters
    Vec<double, P> p_step{};                  ///< re-solve the Riccati equation when p moved by more
    std::size_t bias = P;                     ///< index of a torque bias on control 0 (P: none)
};

template <std::size_t N, std::size_t P>
struct Case {
    Vec<double, P> p{};                       ///< true parameters
    std::array<bool, P> estimate{};           ///< which ones controller C estimates
    std::vector<Kick<N>> kicks;
    double t_end = 20.0;
    double noise = 1.0;                       ///< multiplies the sensor noise; the filter knows it
    bool angles_only = false;
    double gate = 30.0;
    double t_jump = -1.0;                     ///< the parameters are p_before until then
    Vec<double, P> p_before{};
};

struct Outcome {
    double t_up = -1.0;                       ///< upright from then to the end; -1: never
    double err = 0.0;                         ///< mean signed error of the first angle, last 5 s
    std::array<double, 2> p_mid{};            ///< estimates at t = 5 s, late in the swing-up (first two parameters)
    double p_end = 0.0;                       ///< final estimate of p[0]
    double p_swing = 0.0;                     ///< largest |change| of p[0] in the 1 s after the last kick
    double nis = 0.0;                         ///< mean normalised innovation squared
    std::size_t jumps = 0, fallbacks = 0;
};

template <std::size_t N, std::size_t M, std::size_t P, class F>
class Adaptive {
public:
    using Model = FixedParameters<N, M, P, F>;
    Adaptive(const Problem<N, M, P, F>& pr, const Vec<double, P>& p) : pr_(pr) { rebuild(p); }

    /// Model, cost and LQR law for parameters p. True if the Riccati equation was solved again.
    bool update(const Vec<double, P>& p) {
        bool moved = false;
        for (std::size_t i = 0; i < P; ++i) moved = moved || std::abs(p[i] - p_lqr_[i]) > pr_.p_step[i];
        if (moved) { rebuild(p); return true; }
        model.p = p;
        set_target(p);
        return false;
    }

    Model model;
    QuadraticCost<N, M> cost;
    LocalLqr<N, M> lqr;

private:
    void rebuild(const Vec<double, P>& p) {
        model = {pr_.f, p};
        cost = pr_.cost;
        set_target(p);
        lqr = local_lqr<N, M>(model, cost.x_target, cost.u_target, cost.Q, cost.R, kH);
        cost.Qf = lqr.dare.P;
        p_lqr_ = p;
    }
    /// Balancing against a torque bias d needs u = -d, so that is what the cost must ask for.
    void set_target(const Vec<double, P>& p) {
        if (pr_.bias < P) cost.u_target[0] = lqr.u_target[0] = -p[pr_.bias];
    }
    const Problem<N, M, P, F>& pr_;
    Vec<double, P> p_lqr_{};
};

template <std::size_t N, std::size_t M, std::size_t P, class F>
Outcome run(const Problem<N, M, P, F>& pr, const Case<N, P>& c, Ctl ctl, std::uint64_t seed, const fs::path& csv = {}) {
    EstimatorOptions<N, P> eo = pr.est;
    for (double& s : eo.y_sd) s *= c.noise;
    eo.x_sd = eo.y_sd;
    eo.gate = c.gate;
    for (std::size_t i = 0; i < P; ++i) {
        if (ctl == Ctl::C_Adaptive && c.estimate[i]) continue;
        if (ctl == Ctl::D_Oracle) eo.p0[i] = c.p[i];
        eo.p_sd[i] = eo.p_rate[i] = 0.0;
    }
    if (c.angles_only)
        for (std::size_t i = N / 2; i < N; ++i) eo.measured[i] = false;

    Estimator<N, M, P, F> est(pr.f, kH, eo);
    est.reset(State<N>{});
    Adaptive<N, M, P, F> plan(pr, eo.p0);
    MpcOptions mo;
    mo.horizon = pr.horizon;
    MpcController<N, M, FixedParameters<N, M, P, F>, QuadraticCost<N, M>> mpc(plan.model, plan.cost, kH, pr.limits, mo, plan.lqr);
    mpc.reset(0.0, State<N>{});   // solved offline, for the nominal start (hanging at rest)

    NoisySensor<N> sensor(eo.y_sd, seed);
    Vec<double, M> u_prev{};
    Outcome o;
    std::vector<Vec<double, P>> ph, psd;
    std::vector<State<N>> xh;
    const auto steps = static_cast<std::size_t>(std::llround(c.t_end / kH));
    const auto plant = [&](double t, const State<N>& x, const Vec<double, M>& u, State<N>& dx) {
        pr.f(t, x, u, t < c.t_jump - 1e-9 ? c.p_before : c.p, dx);
    };
    const auto r = simulate_closed_loop<N, M>(
        plant,
        [&](std::size_t, double t, const State<N>& x) {
            const State<N> y = sensor(x);
            est.update(t, y, u_prev);
            if (ctl == Ctl::C_Adaptive) {
                plan.update(est.p());
                mpc.set_problem(plan.model, plan.cost, plan.lqr);
            }
            u_prev = mpc.step(t, ctl == Ctl::A_Raw ? y : est.x());
            o.nis += est.nis();
            ph.push_back(est.p());
            Vec<double, P> s;
            for (std::size_t i = 0; i < P; ++i) s[i] = est.p_sd(i);
            psd.push_back(s);
            xh.push_back(ctl == Ctl::A_Raw ? y : est.x());
            return u_prev;
        },
        State<N>{}, 0.0, kH, steps, c.kicks);

    o.nis /= static_cast<double>(ph.size());
    o.jumps = est.jumps();
    o.fallbacks = mpc.fallbacks();
    o.p_end = ph.back()[0];
    for (std::size_t i = 0; i < std::min<std::size_t>(P, 2); ++i) o.p_mid[i] = ph[std::min<std::size_t>(500, ph.size() - 1)][i];
    if (!c.kicks.empty()) {
        const auto k0 = static_cast<std::size_t>(std::llround(c.kicks.back().t / kH));
        for (std::size_t k = k0; k < std::min(k0 + 100, ph.size()); ++k)
            o.p_swing = std::max(o.p_swing, std::abs(ph[k][0] - ph[k0 - 1][0]));
    }
    if (!r.ok) { o.err = std::numeric_limits<double>::quiet_NaN(); return o; }
    for (std::size_t k = r.x.size(); k-- > 0;) {   // the v0.6 definition of upright, on the true state
        double a = 0.0, w = 0.0;
        for (std::size_t i = 0; i < N / 2; ++i) {
            a = std::max(a, std::abs(std::remainder(r.x[k][i] - kPi, 2.0 * kPi)));
            w = std::max(w, std::abs(r.x[k][N / 2 + i]));
        }
        if (a >= 0.05 || w >= 0.1) break;
        o.t_up = r.t[k];
    }
    for (std::size_t k = r.x.size() - 500; k < r.x.size(); ++k) o.err += std::remainder(r.x[k][0] - kPi, 2.0 * kPi) / 500.0;

    if (!csv.empty()) {
        std::ofstream s(csv);
        s << std::setprecision(8) << "t";
        for (std::size_t i = 0; i < N; ++i) s << ",x" << i << ",xh" << i;
        for (std::size_t i = 0; i < M; ++i) s << ",u" << i;
        for (std::size_t i = 0; i < P; ++i) s << ",p" << i << ",ph" << i << ",psd" << i;
        s << "\n";
        for (std::size_t k = 0; k < r.u.size(); ++k) {
            s << r.t[k];
            for (std::size_t i = 0; i < N; ++i) s << "," << r.x[k][i] << "," << xh[k][i];
            for (std::size_t i = 0; i < M; ++i) s << "," << r.u[k][i];
            const auto& p = r.t[k] < c.t_jump - 1e-9 ? c.p_before : c.p;
            for (std::size_t i = 0; i < P; ++i) s << "," << p[i] << "," << ph[k][i] << "," << psd[k][i];
            s << "\n";
        }
    }
    return o;
}

struct Quantiles { double med = 0.0, lo = 0.0, hi = 0.0; };
Quantiles quantiles(std::vector<double> v) {
    if (v.empty()) return {-1.0, -1.0, -1.0};
    std::sort(v.begin(), v.end());
    const std::size_t n = v.size();
    return {0.5 * (v[(n - 1) / 2] + v[n / 2]), v.front(), v.back()};
}

std::ofstream g_summary, g_runs;
int g_seeds = 20;

void header(const char* title) {
    std::printf("\n%s\n%-26s %3s %6s %7s %15s %10s %18s %18s %6s %6s %6s\n", title, "case", "ctl", "up", "median", "range (s)",
                "mean err", "p0 at 5 s [range]", "p1 at 5 s [range]", "p0 end", "NIS", "jumps");
}

/// Run one case with every seed and print one line. Times are of the runs that end upright.
template <std::size_t N, std::size_t M, std::size_t P, class F>
void row(const std::string& name, const Problem<N, M, P, F>& pr, const Case<N, P>& c, Ctl ctl, const fs::path& csv = {}) {
    std::vector<Outcome> o(static_cast<std::size_t>(g_seeds));
#ifdef NDS_HAS_OPENMP
#pragma omp parallel for schedule(dynamic)
#endif
    for (int s = 0; s < g_seeds; ++s)
        o[static_cast<std::size_t>(s)] = run<N, M, P, F>(pr, c, ctl, static_cast<std::uint64_t>(s + 1), s == 0 ? csv : fs::path{});
    std::vector<double> up, err, p0, p1, pe, sw;
    double nis = 0.0, jumps = 0.0;
    std::size_t fallbacks = 0;
    const double after = c.kicks.empty() ? 0.0 : c.kicks.back().t;
    for (std::size_t s = 0; s < o.size(); ++s) {
        if (o[s].t_up >= 0.0) up.push_back(std::max(0.0, o[s].t_up - after));
        err.push_back(o[s].err);
        p0.push_back(o[s].p_mid[0]);
        p1.push_back(o[s].p_mid[1]);
        pe.push_back(o[s].p_end);
        sw.push_back(o[s].p_swing);
        nis += o[s].nis / static_cast<double>(o.size());
        jumps += static_cast<double>(o[s].jumps) / static_cast<double>(o.size());
        fallbacks += o[s].fallbacks;
        g_runs << name << "," << name_of(ctl) << "," << s + 1 << "," << o[s].t_up << "," << o[s].err << "," << o[s].p_mid[0] << ","
               << o[s].p_mid[1] << "," << o[s].p_end << "," << o[s].p_swing << "," << o[s].nis << "," << o[s].jumps << "," << o[s].fallbacks << "\n";
    }
    const auto T = quantiles(up), E = quantiles(err), A = quantiles(p0), B = quantiles(p1), Z = quantiles(pe), S = quantiles(sw);
    std::printf("%-26s %3s %3zu/%-2d %7.2f %7.2f-%-7.2f %10.5f %6.3f[%5.3f,%5.3f] %6.3f[%5.2f,%5.2f] %6.3f %6.2f %6.1f", name.c_str(),
                name_of(ctl), up.size(), g_seeds, T.med, T.lo, T.hi, E.med, A.med, A.lo, A.hi, B.med, B.lo, B.hi, Z.med, nis, jumps);
    if (!c.kicks.empty()) std::printf("  p0 moved %.4f", S.med);
    if (fallbacks) std::printf("  fallbacks %zu", fallbacks);
    std::printf("\n");
    g_summary << name << "," << name_of(ctl) << "," << up.size() << "," << g_seeds << "," << T.med << "," << T.lo << "," << T.hi
              << "," << E.med << "," << E.lo << "," << E.hi << "," << A.med << "," << A.lo << "," << A.hi << "," << B.med << ","
              << B.lo << "," << B.hi << "," << Z.med << "," << Z.lo << "," << Z.hi << "," << S.med << "," << S.hi << "," << nis << "," << jumps << "," << fallbacks << "\n";
}

using Pend = Problem<2, 1, 2, systems::PendulumMassBias>;
using Case2 = Case<2, 2>;
Pend pendulum() {
    Pend pr;
    pr.cost.h = kH;   // the v0.6 weights
    pr.cost.Q = {{{1.0, 0.0}, {0.0, 0.1}}};
    pr.cost.R[0][0] = 0.5;
    pr.cost.x_target = {kPi, 0.0};
    pr.limits = ControlLimits<1>({-2.0}, {2.0});
    pr.est.p0 = {1.0, 0.0};
    pr.est.p_sd = {0.2, 0.3};
    pr.est.p_rate = {0.01, 0.02};
    pr.est.p_min = {0.5, -1.0};
    pr.est.p_max = {2.0, 1.0};
    pr.est.x_rate = {1e-4, 1e-3};
    pr.est.y_sd = {0.002, 0.02};
    pr.p_step = {0.01, std::numeric_limits<double>::infinity()};   // the bias does not enter the linearisation
    pr.bias = 1;
    return pr;
}

using Dbl = Problem<4, 2, 1, systems::DoublePendulumMass2>;
Dbl double_pendulum() {
    Dbl pr;
    pr.cost.h = kH;
    for (std::size_t i = 0; i < 4; ++i) {
        pr.cost.Q[i][i] = i < 2 ? 1.0 : 0.1;
        pr.cost.x_target[i] = i < 2 ? kPi : 0.0;
    }
    pr.cost.R[0][0] = pr.cost.R[1][1] = 0.1;
    pr.limits = ControlLimits<2>({-20.0, -20.0}, {20.0, 20.0});
    pr.horizon = 300;
    pr.est.p0 = {1.0};
    pr.est.p_sd = {0.2};
    pr.est.p_rate = {0.01};
    pr.est.p_min = {0.5};
    pr.est.p_max = {2.0};
    pr.est.x_rate = {1e-4, 1e-4, 1e-3, 1e-3};
    pr.est.y_sd = {0.002, 0.002, 0.02, 0.02};
    pr.p_step = {0.01};
    return pr;
}

/// Wall time of the parts that v0.7 adds to a control step, one thread, nothing else running.
void timing(const Pend& pr) {
    using Clock = std::chrono::steady_clock;
    const auto us = [](Clock::time_point a, int n) {
        return std::chrono::duration<double, std::micro>(Clock::now() - a).count() / n;
    };
    Estimator<2, 1, 2, systems::PendulumMassBias> est(pr.f, kH, pr.est);
    auto t0 = Clock::now();
    for (int k = 0; k < 20000; ++k) est.update(k * kH, {0.0, 0.0}, {0.0});
    const double filter = us(t0, 20000);
    double sink = est.nis();
    t0 = Clock::now();
    for (int k = 0; k < 200; ++k) {
        const Adaptive<2, 1, 2, systems::PendulumMassBias> a(pr, {1.0 + 0.001 * k, 0.0});
        sink += a.cost.Qf[0][0];
    }
    std::printf("\nTime per call: filter update %.2f us, Riccati equation and LQR law %.1f us (check %.3g)\n", filter, us(t0, 200), sink);
}

} // namespace

int main(int argc, char** argv) {
    fs::path dir = "out";
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--quick") g_seeds = 4;
        else dir = a;
    }
    fs::create_directories(dir);
    g_summary.open(dir / "adaptive_summary.csv");
    g_runs.open(dir / "adaptive_runs.csv");
    g_summary << std::setprecision(8)
              << "case,ctl,upright,seeds,t_med,t_min,t_max,err_med,err_min,err_max,p0_med,p0_min,p0_max,p1_med,p1_min,p1_max,"
                 "p0_end_med,p0_end_min,p0_end_max,p0_moved_med,p0_moved_max,nis,jumps,fallbacks\n";
    g_runs << std::setprecision(8) << "case,ctl,seed,t_upright,mean_err,p0,p1,p0_end,p0_moved,nis,jumps,fallbacks\n";
    std::printf("Adaptive MPC benchmark: h = %.2f s, %d noise seeds, sensor noise 0.002 rad and 0.02 rad/s\n", kH, g_seeds);
    std::printf("up = runs that end upright; times are for those runs, after the kick if there is one\n");
    const Pend pr = pendulum();
    const auto csv = [&](const std::string& n) { return dir / ("adaptive_" + n + "_traj.csv"); };

    header("R1: mass error, C estimates the mass");
    for (const double m : {0.8, 0.9, 1.0, 1.02, 1.1, 1.2}) {
        Case2 c;
        c.p = {m, 0.0};
        c.estimate = {true, false};
        char n[32];
        std::snprintf(n, sizeof n, "R1_m%.2f", m);
        for (const Ctl k : kAll) row(n, pr, c, k, m == 1.1 ? csv(std::string("R1_m110_") + name_of(k)) : fs::path{});
    }
    header("R2: torque bias, C estimates the bias");
    for (const double d : {-0.2, 0.1, 0.2, 0.3}) {
        Case2 c;
        c.p = {1.0, d};
        c.estimate = {false, true};
        char n[32];
        std::snprintf(n, sizeof n, "R2_d%+.1f", d);
        for (const Ctl k : kAll) row(n, pr, c, k, d == 0.2 ? csv(std::string("R2_d02_") + name_of(k)) : fs::path{});
    }
    header("R3: mass +10 % and bias 0.2 N m, C estimates both");
    {
        Case2 c;
        c.p = {1.1, 0.2};
        c.estimate = {true, true};
        for (const Ctl k : kAll) row("R3_both", pr, c, k, k == Ctl::C_Adaptive ? csv("R3_both_C") : fs::path{});
        c.p = {1.0, 0.0};
        row("R3_nominal_est_both", pr, c, Ctl::C_Adaptive);
    }
    header("R4: bias 0.2 N m, C estimates only the mass");
    {
        Case2 c;
        c.p = {1.0, 0.2};
        c.estimate = {true, false};
        row("R4_wrong_model", pr, c, Ctl::C_Adaptive, csv("R4_C"));
    }
    header("R5: only the angle is measured");
    for (const bool bias : {false, true}) {
        Case2 c;
        c.p = {bias ? 1.0 : 1.1, bias ? 0.2 : 0.0};
        c.estimate = {!bias, bias};
        c.angles_only = true;
        for (const Ctl k : {Ctl::B_Filter, Ctl::C_Adaptive, Ctl::D_Oracle}) row(bias ? "R5_d+0.2" : "R5_m1.10", pr, c, k);
    }
    header("R6: kick at t = 15 s, mass +10 %, C estimates both; p0 moved = largest change of the mass estimate within 1 s");
    for (const double dw : {0.3, 1.5})
        for (const bool gate : {true, false}) {
            Case2 c;
            c.p = {1.1, 0.0};
            c.estimate = {true, true};
            c.t_end = 30.0;
            c.kicks = {Kick<2>{15.0, {0.0, dw}}};
            if (!gate) c.gate = std::numeric_limits<double>::infinity();
            char n[48];
            std::snprintf(n, sizeof n, "R6_kick%.1f_%s", dw, gate ? "gate" : "nogate");
            row(n, pr, c, Ctl::C_Adaptive);
        }
    header("R7: mass 1.0 -> 1.1 at t = 10 s while balancing, kick of 1.5 rad/s at t = 15 s");
    {
        Case2 c;
        c.p = {1.1, 0.0};
        c.p_before = {1.0, 0.0};
        c.t_jump = 10.0;
        c.estimate = {true, false};
        c.t_end = 30.0;
        c.kicks = {Kick<2>{15.0, {0.0, 1.5}}};
        for (const Ctl k : {Ctl::B_Filter, Ctl::C_Adaptive}) row("R7_payload", pr, c, k, csv(std::string("R7_") + name_of(k)));
    }
    header("R8: sensor noise, mass +10 %");
    for (const double s : {0.1, 1.0, 5.0}) {
        Case2 c;
        c.p = {1.1, 0.0};
        c.estimate = {true, false};
        c.noise = s;
        char n[32];
        std::snprintf(n, sizeof n, "R8_noise_x%.1f", s);
        for (const Ctl k : kAll) row(n, pr, c, k);
    }
    header("R9: double pendulum, second mass +10 %, C estimates it");
    {
        const Dbl dp = double_pendulum();
        for (const double m2 : {1.0, 1.1}) {
            Case<4, 1> c;
            c.p = {m2};
            c.estimate = {true};
            for (const Ctl k : kAll) row(m2 > 1.0 ? "R9_m2_1.10" : "R9_m2_1.00", dp, c, k);
        }
    }
    timing(pr);
    return 0;
}
