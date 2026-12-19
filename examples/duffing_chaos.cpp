// SPDX-License-Identifier: MIT
// Benchmark (v0.4): chaos tools on the forced Duffing oscillator
//     x'' + delta x' + alpha x + beta x^3 = gamma cos(omega t),
//     delta = 0.1, alpha = -1, beta = 1, omega = 1.4, gamma in [0.30, 0.35]
// (parameter set from the Brown University APMA 0340 Duffing notes, which report a period-4
// orbit at gamma = 0.338 and a strange attractor at gamma = 0.35).
//
//  1. Bifurcation diagram: stroboscopic x at t = m T, T = 2 pi / omega, for n_gamma values.
//  2. Lyapunov spectrum (lambda_1, lambda_2) at the same gamma values; checks
//     lambda_1 + lambda_2 = -delta (tr J = -delta everywhere) and compares the sign of
//     lambda_1 with the period read off the diagram.
//  3. Poincare sections (stroboscopic) at gamma = 0.338 and 0.35.
//  4. Section accuracy: hyperplane x = 1 crossings (gamma = 0.30) located with Henon's method
//     and with linear interpolation at rtol 1e-6, 1e-8, 1e-10, against a rtol 1e-13 reference.
//  5. OpenMP scaling of a smaller sweep for 1, 2, 4, ... threads, with a bit-for-bit comparison.
//
// Usage: duffing_chaos [out_dir] [--quick]
// Writes duffing_bifurcation.csv, duffing_lyapunov.csv, duffing_section_0.338.csv,
// duffing_section_0.350.csv, duffing_accuracy.csv, duffing_scaling.csv.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <limits>
#include <map>
#include <set>
#include <string>
#include <vector>

#if defined(NDS_HAS_OPENMP)
#include <omp.h>
#endif

#include "nds/nds.hpp"

namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;
using namespace nds::chaos;
using nds::systems::Duffing;

namespace {

double ms_since(Clock::time_point t0) { return std::chrono::duration<double, std::milli>(Clock::now() - t0).count(); }

nds::SolverOptions tol(double rtol, double atol) {
    nds::SolverOptions o;
    o.rtol = rtol;
    o.atol = atol;
    return o;
}

/// Number of distinct points after rounding to 1e-6 (a period-p orbit gives p).
std::size_t distinct(const std::vector<std::vector<double>>& pts) {
    std::set<std::pair<long long, long long>> c;
    for (const auto& p : pts) c.insert({std::llround(p[0] * 1e6), std::llround(p[1] * 1e6)});
    return c.size();
}

struct Settings {
    std::size_t n_gamma = 1000;
    std::size_t transient_periods = 1000;
    std::size_t sample_periods = 200;
    std::size_t lyap_periods = 2000;
    std::size_t section_points = 10000;
    std::size_t scaling_n = 200;
};

/// Stroboscopic samples and Lyapunov spectrum for one gamma (compiled system, DP45 rtol 1e-10).
/// The transient is integrated once; the samples and the Lyapunov run both start from the state
/// after the transient, so they describe the same attractor even where several coexist.
SweepPoint one_gamma(double g, const Settings& s) {
    Duffing d;
    d.gamma = g;
    const double T = d.period();
    const double t_tr = static_cast<double>(s.transient_periods) * T;
    nds::State<2> x{1.0, 0.0};
    SweepPoint p;
    p.stats = nds::DormandPrince45(tol(1e-10, 1e-12)).integrate(d, 0.0, t_tr, x);
    SectionOptions so;
    so.max_points = s.sample_periods;
    so.t_max = 1e12;
    const auto sec = poincare_section<2>(d, t_tr, x, Section<2>::strobe(T), so, tol(1e-10, 1e-12));
    for (const auto& q : sec.points) p.samples.push_back({q.x[0], q.x[1]});
    p.stats.accepted += sec.stats.accepted;
    p.stats.f_evals += sec.stats.f_evals;
    LyapunovOptions lo;
    lo.t_transient = 0.0;
    lo.t_total = static_cast<double>(s.lyap_periods) * T;
    lo.tau = T;
    const auto l = lyapunov_spectrum<2>(d, t_tr, x, lo);
    p.lambda1 = l.exponents[0];
    p.has_lambda1 = l.success;
    p.x_end = {l.exponents[1], l.std_error[0]};   // reused slot: lambda_2 and the standard error of lambda_1
    p.stats.f_evals += l.stats.f_evals;
    p.stats.accepted += l.stats.accepted;
    return p;
}

} // namespace

int main(int argc, char** argv) {
    fs::path out = "out";
    Settings s;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--quick") {
            s.n_gamma = 101;
            s.transient_periods = 300;
            s.sample_periods = 64;
            s.lyap_periods = 500;
            s.section_points = 2000;
            s.scaling_n = 48;
        } else out = a;
    }
    fs::create_directories(out);
    const Duffing d0;
    const double T = d0.period();
    std::printf("Duffing benchmark: delta %.2f, alpha %.0f, beta %.0f, omega %.1f, T = %.12f\n", d0.delta, d0.alpha, d0.beta,
                d0.omega, T);
    std::printf("threads available: %d\n\n", sweep_thread_count(0));

    // ---- 1 + 2. bifurcation diagram and Lyapunov spectrum ---------------------------------
    const auto gammas = linspace(0.30, 0.35, s.n_gamma);
    auto t0 = Clock::now();
    const auto sw = sweep(gammas, {1.0, 0.0}, [&](double g, const std::vector<double>&) { return one_gamma(g, s); });
    const double sweep_ms = ms_since(t0);
    {
        std::ofstream f(out / "duffing_bifurcation.csv");
        f << std::setprecision(std::numeric_limits<double>::max_digits10) << "gamma,x,v\n";
        for (const auto& p : sw.points)
            for (const auto& q : p.samples) f << p.p << ',' << q[0] << ',' << q[1] << '\n';
    }
    std::size_t periodic = 0, aperiodic = 0, disagree = 0, n_lyap_pos = 0;
    double max_sum_err = 0.0, max_se = 0.0;
    std::size_t steps = 0, fevals = 0;
    std::vector<std::string> disagreements;
    std::map<std::size_t, std::size_t> period_hist;
    {
        std::ofstream f(out / "duffing_lyapunov.csv");
        f << std::setprecision(std::numeric_limits<double>::max_digits10)
          << "gamma,lambda1,lambda2,lambda1_stderr,sum_plus_delta,distinct_points\n";
        for (const auto& p : sw.points) {
            const double l2 = p.x_end[0], se = p.x_end[1];
            const std::size_t k = distinct(p.samples);
            const bool is_periodic = k <= s.sample_periods / 4;   // period <= 1/4 of the samples
            const double sum_err = std::abs(p.lambda1 + l2 + d0.delta);
            max_sum_err = std::max(max_sum_err, sum_err);
            max_se = std::max(max_se, se);
            steps += p.stats.accepted;
            fevals += p.stats.f_evals;
            if (p.lambda1 > 0.0) ++n_lyap_pos;
            if (is_periodic) { ++periodic; ++period_hist[k]; } else ++aperiodic;
            // periodic attractor <=> lambda_1 < 0 (strictly, up to its error bar)
            const bool lyap_says_chaos = p.lambda1 > 3.0 * se;
            const bool lyap_says_regular = p.lambda1 < -3.0 * se;
            if ((is_periodic && lyap_says_chaos) || (!is_periodic && lyap_says_regular)) {
                ++disagree;
                char buf[160];
                std::snprintf(buf, sizeof buf, "gamma %.5f: %zu distinct points, lambda1 %.5f +- %.1e", p.p, k, p.lambda1, se);
                disagreements.emplace_back(buf);
            }
            f << p.p << ',' << p.lambda1 << ',' << l2 << ',' << se << ',' << (p.lambda1 + l2 + d0.delta) << ',' << k << '\n';
        }
    }
    std::printf("1-2. sweep of %zu gamma values (transient %zu periods, %zu strobe samples, Lyapunov over %zu periods)\n",
                s.n_gamma, s.transient_periods, s.sample_periods, s.lyap_periods);
    std::printf("     wall %.1f s on %d thread(s); %zu accepted steps, %zu f evals in total\n", sweep_ms / 1000.0,
                sw.threads_used, steps, fevals);
    std::printf("     periodic (<= %zu distinct strobe points): %zu values; aperiodic: %zu; lambda1 > 0: %zu\n",
                s.sample_periods / 4, periodic, aperiodic, n_lyap_pos);
    std::printf("     periods found:");
    for (const auto& [k, n] : period_hist) std::printf(" %zu (x%zu)", k, n);
    std::printf("\n     max |lambda1 + lambda2 + delta| = %.2e;  max standard error of lambda1 = %.1e\n", max_sum_err, max_se);
    std::printf("     sign disagreements (periodic but lambda1 > 3 se, or aperiodic but lambda1 < -3 se): %zu\n", disagree);
    for (std::size_t i = 0; i < std::min<std::size_t>(disagreements.size(), 15); ++i)
        std::printf("       %s\n", disagreements[i].c_str());
    for (double g : {0.338, 0.35}) {
        std::size_t best = 0;
        for (std::size_t i = 1; i < gammas.size(); ++i)
            if (std::abs(gammas[i] - g) < std::abs(gammas[best] - g)) best = i;
        const auto& p = sw.points[best];
        std::printf("     gamma = %.5f: %zu distinct strobe points, lambda1 = %.5f\n", p.p, distinct(p.samples), p.lambda1);
    }

    // ---- 3. Poincare sections -----------------------------------------------------------
    for (double g : {0.338, 0.35}) {
        Duffing d;
        d.gamma = g;
        SectionOptions so;
        so.t_transient = 3000.0 * T;
        so.max_points = s.section_points;
        so.t_max = 1e12;
        t0 = Clock::now();
        const auto r = poincare_section<2>(d, 0.0, nds::State<2>{1.0, 0.0}, Section<2>::strobe(T), so, tol(1e-10, 1e-12));
        char name[64];
        std::snprintf(name, sizeof name, "duffing_section_%.3f.csv", g);
        std::ofstream f(out / name);
        f << std::setprecision(std::numeric_limits<double>::max_digits10) << "t,x,v\n";
        std::vector<std::vector<double>> pts;
        for (const auto& p : r.points) {
            f << p.t << ',' << p.x[0] << ',' << p.x[1] << '\n';
            pts.push_back({p.x[0], p.x[1]});
        }
        std::printf("3.   section gamma = %.3f: %zu points, %zu distinct, %zu steps, %.1f ms\n", g, r.points.size(), distinct(pts),
                    r.stats.accepted, ms_since(t0));
    }

    // ---- 4. section accuracy: Henon step vs linear interpolation -------------------------
    {
        // gamma = 0.30 has a stable periodic attractor, so differences are not amplified by chaos
        Duffing d;
        d.gamma = 0.30;
        const std::size_t n_cross = 20;
        const double xc = 1.0;
        // start on the attractor: 500 periods from (1, 0) at rtol 1e-13
        const double ts = 500.0 * T;
        nds::State<2> xs0{1.0, 0.0};
        nds::DormandPrince45(tol(1e-13, 1e-15)).integrate(d, 0.0, ts, xs0);
        SectionOptions so;
        so.max_points = n_cross;
        const auto ref = poincare_section<2>(d, ts, xs0, Section<2>::plane(0, xc, +1), so, tol(1e-13, 1e-15));
        std::ofstream f(out / "duffing_accuracy.csv");
        f << "rtol,henon_max_err_v,linear_max_err_v,henon_max_err_t,linear_max_err_t\n";
        std::printf("4.   x = 1 upward crossings, gamma = 0.30, first %zu crossings vs rtol 1e-13 reference:\n", n_cross);
        std::printf("       rtol      Henon |dv|   linear |dv|   Henon |dt|   linear |dt|\n");
        for (double rt : {1e-6, 1e-8, 1e-10}) {
            const auto h = poincare_section<2>(d, ts, xs0, Section<2>::plane(0, xc, +1), so, tol(rt, rt * 1e-2));
            // linear interpolation between the same accepted steps
            std::vector<std::pair<double, double>> lin;
            nds::State<2> x = xs0, xp{};
            double tp = ts;
            bool first = true;
            try {
                nds::DormandPrince45(tol(rt, rt * 1e-2)).integrate(d, ts, ts + 1e6, x, [&](double t, const nds::State<2>& xs) {
                    if (!first && xp[0] < xc && xs[0] >= xc) {
                        const double a = (xc - xp[0]) / (xs[0] - xp[0]);
                        lin.push_back({tp + a * (t - tp), xp[1] + a * (xs[1] - xp[1])});
                        if (lin.size() >= n_cross) throw 0;
                    }
                    first = false;
                    tp = t;
                    xp = xs;
                });
            } catch (int) {
            }
            double eh = 0, el = 0, eht = 0, elt = 0;
            for (std::size_t i = 0; i < n_cross; ++i) {
                eh = std::max(eh, std::abs(h.points[i].x[1] - ref.points[i].x[1]));
                eht = std::max(eht, std::abs(h.points[i].t - ref.points[i].t));
                el = std::max(el, std::abs(lin[i].second - ref.points[i].x[1]));
                elt = std::max(elt, std::abs(lin[i].first - ref.points[i].t));
            }
            std::printf("       %.0e   %.2e     %.2e      %.2e     %.2e\n", rt, eh, el, eht, elt);
            f << rt << ',' << eh << ',' << el << ',' << eht << ',' << elt << '\n';
        }
    }

    // ---- 5. OpenMP scaling --------------------------------------------------------------
    {
        Settings sm = s;
        sm.lyap_periods = s.lyap_periods / 4;
        const auto g2 = linspace(0.30, 0.35, s.scaling_n);
        std::ofstream f(out / "duffing_scaling.csv");
        f << "threads,wall_ms,speedup,identical_to_serial\n";
        std::printf("5.   OpenMP scaling, %zu gamma values (transient %zu periods, Lyapunov over %zu periods):\n",
                    s.scaling_n, sm.transient_periods, sm.lyap_periods);
        SweepResult serial;
        double t1ms = 0.0;
        const int maxt = sweep_thread_count(0);
        for (int th = 1; th <= std::max(1, maxt); th *= 2) {
            SweepOptions o;
            o.threads = th;
            t0 = Clock::now();
            const auto r = sweep(g2, {1.0, 0.0}, [&](double g, const std::vector<double>&) { return one_gamma(g, sm); }, o);
            const double ms = ms_since(t0);
            bool same = true;
            if (th == 1) { serial = r; t1ms = ms; }
            else
                for (std::size_t i = 0; i < r.points.size(); ++i)
                    same = same && r.points[i].samples == serial.points[i].samples && r.points[i].lambda1 == serial.points[i].lambda1;
            std::printf("       %2d thread(s): %8.1f ms   speedup %.2f   identical to serial: %s\n", r.threads_used, ms, t1ms / ms,
                        same ? "yes" : "NO");
            f << r.threads_used << ',' << ms << ',' << t1ms / ms << ',' << (same ? 1 : 0) << '\n';
            if (th == maxt) break;
            if (th * 2 > maxt) th = maxt / 2;   // finish on the maximum thread count
        }
    }
    std::printf("\nCSV files written to %s\n", out.string().c_str());
    return 0;
}
