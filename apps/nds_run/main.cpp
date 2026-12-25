// SPDX-License-Identifier: MIT
// nds_run: solve a model written in the NDS model language from the command line (v0.3; chaos tools v0.4,
// trajectory optimisation v0.5, model-predictive control v0.6, online estimation v0.7).
//
//   nds_run MODEL.ode [options]          or      nds_run --preset lorenz [options]
//
// Options:
//   --solver KEY        rk4 | dp45 | cn | be | midpoint | gl4 | verlet | fr4   (default dp45)
//   --t0 T  --t1 T      time interval (default 0 .. 10, or the preset's suggestion)
//   --h H               step for fixed-step solvers (default 0.01)
//   --rtol R --atol A   tolerances for adaptive solvers (default 1e-6, 1e-9)
//   --param NAME=VALUE  override a parameter (repeatable)
//   --init NAME=VALUE   override an initial value (repeatable)
//   --out FILE.csv      write the trajectory (t, states..., h); --stride K keeps every K-th row
//   --equilibrium V1,V2,...   find and classify an equilibrium from this guess instead of integrating
//   --list-presets      print the built-in example models;  --print-preset NAME  print one
//   --check             only compile the model and report its states, parameters and warnings
//
// Chaos tools (v0.4):
//   --lyapunov full|max         Lyapunov spectrum (DP45 on orbit + variational equations)
//       --transient T  --average T  --tau T     (defaults 100, 1e4, 1; DP45 rtol/atol default 1e-10/1e-12)
//   --section VAR=VALUE[:up|down|both]   Poincare section of the hyperplane VAR = VALUE (default up)
//   --maxima VAR | --minima VAR          successive maxima / minima of a state
//   --strobe EXPR                        stroboscopic section with period EXPR (e.g. 2*pi/w)
//       --points N  --transient T  --t-max T    (defaults 1000, 0, 1e6)
//   --sweep NAME=LO:HI:N        bifurcation sweep of a parameter, sampled with the section option above
//       --lyap1  also compute lambda_1 per value;  --threads N;  --follow (start each value from the last state)
//   --out FILE.csv              section: t, states;  sweep: p, states (one row per sample);  lyapunov: history
//
// Trajectory optimisation (v0.5), for models with control / cost / horizon statements:
//   --ilqr                      optimise the controls with iLQR (box limits from the model's control lines)
//       --horizon T  --dt H     override the model's horizon;  --max-iter N (default 1000)
//       --clamp                 clamp in the forward pass instead of the box QP (comparison only)
//       --no-limits             ignore the control limits;  --random-init SEED  random initial controls
//       --iterations            print one line per iteration
//   --out FILE.csv              t, states, controls (the last row repeats the last control)
//
// Model-predictive control (v0.6), for the same models; the planning horizon is the model's:
//   --mpc                       simulate the closed loop from t0 to t1, re-planning at every control step
//       --plant NAME=VALUE      parameter of the simulated plant only; the controller keeps its own (repeatable)
//       --kick T:NAME=DELTA     add DELTA to a state of the plant at time T (repeatable)
//       --mpc-iters N           iLQR iterations per re-solve (default 1);  --replan N  solve every N steps (default 1)
//       --shrinking             fixed end time t0 + horizon instead of a moving horizon
//       --horizon, --dt, --no-limits as above;  --max-iter N limits the first solve
//   --out FILE.csv              t, states, controls, plan cost, iterations, solve time in ms, fallback flag
//
// Sensors and online estimation (v0.7), with --mpc:
//   --noise STATE=SD            Gaussian sensor noise with this standard deviation (repeatable);  --seed N (default 1)
//   --measure STATE             only the named states are measured (repeatable); turns on a Kalman filter, which supplies the rest
//   --estimate NAME=SD:MIN:MAX[:RATE]   learn this parameter while running (repeatable, at most 4): uncertainty of the
//                               model's value, bounds, and how fast it may change per sqrt(s) (default SD/20)
//   --out FILE.csv then also gets the filter's states, estimates, standard deviations and innovation (nis)

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <sstream>
#include <string>
#include <vector>

#include "nds/nds.hpp"
#include "nds/runtime_mpc.hpp"
#include "nds/runtime_opt.hpp"

namespace {

int usage(const char* msg = nullptr) {
    if (msg) std::fprintf(stderr, "nds_run: %s\n\n", msg);
    std::fprintf(stderr,
                 "usage: nds_run MODEL.ode | --preset NAME  [--solver KEY] [--t0 T] [--t1 T] [--h H]\n"
                 "              [--rtol R] [--atol A] [--param NAME=VALUE]... [--init NAME=VALUE]...\n"
                 "              [--out FILE.csv] [--stride K] [--equilibrium V1,V2,...] [--check]\n"
                 "       nds_run ... --lyapunov full|max [--transient T] [--average T] [--tau T]\n"
                 "       nds_run ... (--section VAR=VALUE[:up|down|both] | --maxima VAR | --minima VAR | --strobe EXPR)\n"
                 "                   [--points N] [--transient T] [--t-max T] [--sweep NAME=LO:HI:N [--lyap1] [--threads N] [--follow]]\n"
                 "       nds_run ... --ilqr [--horizon T] [--dt H] [--max-iter N] [--clamp] [--no-limits]\n"
                 "                   [--random-init SEED] [--iterations]\n"
                 "       nds_run ... --mpc [--plant NAME=VALUE]... [--kick T:NAME=DELTA]... [--mpc-iters N] [--replan N]\n"
                 "                   [--shrinking] [--horizon T] [--dt H] [--max-iter N] [--no-limits]\n"
                 "                   [--noise STATE=SD]... [--measure STATE]... [--seed N] [--estimate NAME=SD:MIN:MAX[:RATE]]...\n"
                 "       nds_run --list-presets | --print-preset NAME\n"
                 "solvers:");
    for (const auto& s : nds::solver_table) std::fprintf(stderr, " %.*s", static_cast<int>(s.key.size()), s.key.data());
    std::fprintf(stderr, "\n");
    return 2;
}

bool parse_double(const std::string& s, double& v) {
    char* end = nullptr;
    v = std::strtod(s.c_str(), &end);
    return end && *end == '\0' && !s.empty();
}

bool split_assign(const std::string& s, std::string& name, double& v) {
    const auto eq = s.find('=');
    if (eq == std::string::npos) return false;
    name = s.substr(0, eq);
    return parse_double(s.substr(eq + 1), v);
}


struct ChaosArgs {
    std::string lyap_mode, section_spec, maxima_var, minima_var, strobe_expr, sweep_spec, out_path;
    double transient, average, tau, t_max;
    std::size_t points;
    bool lyap1, follow;
    int threads;
    bool rtol_given, atol_given;
};

std::size_t find_state(const std::vector<std::string>& names, const std::string& n) {
    for (std::size_t i = 0; i < names.size(); ++i)
        if (names[i] == n) return i;
    std::fprintf(stderr, "nds_run: unknown state '%s'\n", n.c_str());
    std::exit(2);
}

int run_chaos(const nds::expr::Model& model, const std::string& src, const std::vector<std::string>& names,
              const std::vector<double>& x0, nds::RunConfig cfg, const std::map<std::string, double>& params,
              const ChaosArgs& a) {
    using namespace nds::chaos;
    std::ofstream out;
    if (!a.out_path.empty()) {
        out.open(a.out_path);
        if (!out) { std::fprintf(stderr, "nds_run: cannot write %s\n", a.out_path.c_str()); return 1; }
        out << std::setprecision(std::numeric_limits<double>::max_digits10);
    }
    const auto start = std::chrono::steady_clock::now();
    auto elapsed = [&] { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count(); };

    // ---- Lyapunov
    if (!a.lyap_mode.empty() && a.sweep_spec.empty()) {
        if (a.lyap_mode != "full" && a.lyap_mode != "max") { std::fprintf(stderr, "nds_run: --lyapunov full|max\n"); return 2; }
        LyapunovOptions o;
        o.t_transient = a.transient >= 0.0 ? a.transient : 100.0;
        o.t_total = a.average;
        o.tau = a.tau;
        if (cfg.solver == nds::SolverKind::RK4) { o.solver = LyapunovSolver::RK4; o.h = cfg.h; }
        if (a.rtol_given) o.ode.rtol = cfg.rtol;
        if (a.atol_given) o.ode.atol = cfg.atol;
        const auto r = nds::lyapunov(model, x0, cfg.t0, a.lyap_mode == "full", o);
        if (!r.error.empty()) { std::fprintf(stderr, "nds_run: %s\n", r.error.c_str()); return 1; }
        std::printf("Lyapunov exponents (%s, transient %g, averaging %g, tau %g, %s):\n", a.lyap_mode.c_str(), o.t_transient,
                    o.t_total, o.tau, o.solver == LyapunovSolver::RK4 ? "RK4" : "DP45");
        for (std::size_t j = 0; j < r.exponents.size(); ++j)
            std::printf("  lambda_%zu = % .6f  +- %.1e (batch-means standard error)\n", j + 1, r.exponents[j], r.std_error[j]);
        std::printf("  sum = %.10f", r.sum);
        if (std::isfinite(r.kaplan_yorke)) std::printf(", Kaplan-Yorke dimension = %.5f", r.kaplan_yorke);
        std::printf("\n  steps %zu (rejected %zu), f evals %zu, J*w sweeps %zu, renormalizations %zu, max |QtQ-I| %.1e, %.1f ms%s\n",
                    r.stats.accepted, r.stats.rejected, r.stats.f_evals, r.jvp_sweeps, r.renormalizations,
                    r.orthogonality_error, elapsed(), r.success ? "" : "  (FAILED)");
        if (out.is_open()) {
            out << "t";
            for (std::size_t j = 0; j < r.exponents.size(); ++j) out << ",lambda" << j + 1;
            out << "\n";
            for (std::size_t i = 0; i < r.t.size(); ++i) {
                out << r.t[i];
                for (double v : r.history[i]) out << ',' << v;
                out << '\n';
            }
        }
        return r.success ? 0 : 1;
    }

    // ---- section definition
    nds::RuntimeSection sec;
    int kinds = 0;
    if (!a.section_spec.empty()) {
        ++kinds;
        const auto eq = a.section_spec.find('=');
        if (eq == std::string::npos) { std::fprintf(stderr, "nds_run: --section VAR=VALUE[:up|down|both]\n"); return 2; }
        std::string var = a.section_spec.substr(0, eq), rest = a.section_spec.substr(eq + 1), dir = "up";
        if (const auto c = rest.find(':'); c != std::string::npos) { dir = rest.substr(c + 1); rest = rest.substr(0, c); }
        double v;
        if (!parse_double(rest, v)) { std::fprintf(stderr, "nds_run: bad section value '%s'\n", rest.c_str()); return 2; }
        sec.kind = SectionKind::Hyperplane;
        sec.var = find_state(names, var);
        sec.offset = v;
        sec.direction = dir == "up" ? 1 : dir == "down" ? -1 : dir == "both" ? 0 : 2;
        if (sec.direction == 2) { std::fprintf(stderr, "nds_run: section direction must be up, down or both\n"); return 2; }
    }
    if (!a.maxima_var.empty()) { ++kinds; sec.kind = SectionKind::Maxima; sec.var = find_state(names, a.maxima_var); }
    if (!a.minima_var.empty()) { ++kinds; sec.kind = SectionKind::Minima; sec.var = find_state(names, a.minima_var); }
    if (!a.strobe_expr.empty()) { ++kinds; sec.kind = SectionKind::Stroboscopic; sec.period_expr = a.strobe_expr; }
    if (kinds != 1) { std::fprintf(stderr, "nds_run: give exactly one of --section, --maxima, --minima, --strobe\n"); return 2; }
    SectionOptions so;
    so.max_points = a.points;
    so.t_transient = a.transient >= 0.0 ? a.transient : 0.0;
    so.t_max = a.t_max;

    if (a.sweep_spec.empty()) {
        const auto r = nds::poincare(model, cfg, x0, sec, so);
        if (!r.error.empty()) { std::fprintf(stderr, "nds_run: %s\n", r.error.c_str()); return 1; }
        std::printf("section: %zu points, accepted steps %zu, extra f evals %zu, max |g| at points %.1e, %.1f ms\n",
                    r.x.size(), r.stats.accepted, r.extra_f_evals, r.max_residual, elapsed());
        if (sec.kind == SectionKind::Stroboscopic) std::printf("period T = %.15g\n", r.period);
        if (out.is_open()) {
            out << 't';
            for (const auto& n : names) out << ',' << n;
            out << '\n';
            for (std::size_t i = 0; i < r.x.size(); ++i) {
                out << r.t[i];
                for (double v : r.x[i]) out << ',' << v;
                out << '\n';
            }
        } else {
            for (std::size_t i = 0; i < std::min<std::size_t>(r.x.size(), 10); ++i) {
                std::printf("  t=%.10g", r.t[i]);
                for (std::size_t k = 0; k < names.size(); ++k) std::printf(" %s=%.10g", names[k].c_str(), r.x[i][k]);
                std::printf("\n");
            }
            if (r.x.size() > 10) std::printf("  ... (use --out to save all points)\n");
        }
        return r.success ? 0 : 1;
    }

    // ---- sweep
    nds::RuntimeSweepConfig sc;
    {
        const auto eq = a.sweep_spec.find('=');
        const auto c1 = a.sweep_spec.find(':', eq == std::string::npos ? 0 : eq);
        const auto c2 = c1 == std::string::npos ? std::string::npos : a.sweep_spec.find(':', c1 + 1);
        double lo = 0.0, hi = 0.0, n = 0.0;
        if (eq == std::string::npos || c1 == std::string::npos || c2 == std::string::npos ||
            !parse_double(a.sweep_spec.substr(eq + 1, c1 - eq - 1), lo) ||
            !parse_double(a.sweep_spec.substr(c1 + 1, c2 - c1 - 1), hi) || !parse_double(a.sweep_spec.substr(c2 + 1), n) ||
            n < 1) {
            std::fprintf(stderr, "nds_run: --sweep NAME=LO:HI:N\n");
            return 2;
        }
        sc.param = a.sweep_spec.substr(0, eq);
        sc.values = linspace(lo, hi, static_cast<std::size_t>(n));
    }
    sc.overrides = params;
    sc.x0 = x0;
    sc.run = cfg;
    sc.section = sec;
    sc.samples = so;
    sc.lyapunov1 = a.lyap1;
    sc.lyap.t_transient = a.transient >= 0.0 ? a.transient : 100.0;
    sc.lyap.t_total = a.average;
    sc.lyap.tau = a.tau;
    if (a.rtol_given) sc.lyap.ode.rtol = cfg.rtol;
    if (a.atol_given) sc.lyap.ode.atol = cfg.atol;
    sc.sweep.mode = a.follow ? SweepMode::Follow : SweepMode::Restart;
    sc.sweep.threads = a.threads;
    const auto r = nds::bifurcation(src, sc);
    if (!r.error.empty()) { std::fprintf(stderr, "nds_run: %s\n", r.error.c_str()); return 1; }
    std::size_t samples = 0, errors = 0;
    for (const auto& p : r.result.points) {
        samples += p.samples.size();
        if (!p.error.empty()) {
            ++errors;
            std::fprintf(stderr, "  %s = %g: %s\n", sc.param.c_str(), p.p, p.error.c_str());
        }
    }
    std::printf("sweep %s: %zu values, %zu samples, %d thread(s) (%s), %zu errors, wall %.1f ms, model compiles %.2f ms total\n",
                sc.param.c_str(), sc.values.size(), samples, r.result.threads_used, a.follow ? "follow" : "restart", errors,
                r.wall_ms, r.compile_ms);
    if (out.is_open()) {
        out << sc.param;
        for (const auto& n : names) out << ',' << n;
        if (a.lyap1) out << ",lambda1";
        out << '\n';
        for (const auto& p : r.result.points)
            for (const auto& x : p.samples) {
                out << p.p;
                for (double v : x) out << ',' << v;
                if (a.lyap1) out << ',' << (p.has_lambda1 ? p.lambda1 : std::numeric_limits<double>::quiet_NaN());
                out << '\n';
            }
    } else if (a.lyap1) {
        for (const auto& p : r.result.points) std::printf("  %s = %.6g  lambda1 = % .5f\n", sc.param.c_str(), p.p, p.lambda1);
    }
    return errors == 0 ? 0 : 1;
}

/// NAME=SD:MIN:MAX or NAME=SD:MIN:MAX:RATE
bool parse_estimate(const std::string& s, nds::RuntimeEstimate& e) {
    const auto eq = s.find('=');
    if (eq == std::string::npos) return false;
    e.param = s.substr(0, eq);
    std::vector<double> v;
    std::stringstream ss(s.substr(eq + 1));
    for (std::string tok; std::getline(ss, tok, ':');) {
        double x;
        if (!parse_double(tok, x)) return false;
        v.push_back(x);
    }
    if (v.size() < 3 || v.size() > 4) return false;
    e.sd = v[0];
    e.lo = v[1];
    e.hi = v[2];
    if (v.size() == 4) e.rate = v[3];
    return true;
}

struct KickArg {
    double t = 0.0, delta = 0.0;
    std::string state;
};

int run_mpc_mode(const nds::expr::Model& model, const std::string& src, std::map<std::string, double> params,
                 const std::map<std::string, double>& plant_params, const std::vector<KickArg>& kicks,
                 const std::map<std::string, double>& noise, const std::vector<std::string>& measured,
                 nds::RuntimeMpcConfig c, const std::string& out_path) {
    const auto& names = model.state_names();
    if (!noise.empty()) c.noise.assign(names.size(), 0.0);
    for (const auto& [n, sd] : noise) c.noise[find_state(names, n)] = sd;
    if (!measured.empty()) c.measured.assign(names.size(), false);
    for (const auto& n : measured) c.measured[find_state(names, n)] = true;
    for (const auto& k : kicks) {
        nds::RuntimeKick kick;
        kick.t = k.t;
        kick.dx.assign(names.size(), 0.0);
        kick.dx[find_state(names, k.state)] = k.delta;
        c.kicks.push_back(std::move(kick));
    }
    nds::expr::Model plant = model;
    if (!plant_params.empty()) {
        for (const auto& [n, v] : plant_params) params[n] = v;
        try {
            plant = nds::expr::Model::compile(src, params);
        } catch (const nds::expr::CompileError& e) {
            std::fprintf(stderr, "nds_run: the plant (--plant) has errors:\n%s\n", e.what());
            return 1;
        }
    }
    const auto r = nds::run_mpc(model, plant, c);
    if (r.u.empty()) { std::fprintf(stderr, "nds_run: %s\n", r.error.c_str()); return 1; }
    const std::size_t n = r.dim, m = r.controls, K = r.u.size() / m;
    std::printf("MPC (%s horizon, %zu steps of %g): first solve %s after %zu iterations, %.1f ms\n",
                c.shrinking ? "shrinking" : "receding", r.horizon, r.h, r.first_stop_reason.c_str(),
                r.steps.front().iterations, r.steps.front().solve_ms);
    if (!r.first_converged) std::printf("  note: the first solve did not converge (see --max-iter)\n");
    const auto ms = r.sorted_solve_ms();
    std::printf("%zu control steps, %zu re-solves, %zu fallback(s)", K, ms.size(), r.fallbacks);
    if (!ms.empty())
        std::printf("; solve time median %.3f, 99%% %.3f, max %.3f ms", ms[ms.size() / 2],
                    ms[std::min(ms.size() - 1, ms.size() * 99 / 100)], ms.back());
    std::printf("\n");
    if (!ms.empty()) {
        // with an estimator, its time counts too
        std::size_t late = 0;
        for (std::size_t k = 1; k < r.steps.size(); ++k) late += r.steps[k].solve_ms + r.steps[k].estimate_ms > 1000.0 * r.h ? 1U : 0U;
        std::printf("steps that computed for longer than dt = %g ms: %zu\n", 1000.0 * r.h, late);
    }
    if (model.has_running_cost()) std::printf("running cost along the motion %.10g\n", r.running_cost);
    const std::size_t np = r.estimated.size();
    if (!r.nis.empty()) {
        double nis = 0.0;
        std::vector<double> us;
        for (double v : r.nis) nis += v;
        for (const auto& s : r.steps) us.push_back(1000.0 * s.estimate_ms);
        std::sort(us.begin(), us.end());
        const auto sensors = c.measured.empty() ? n : static_cast<std::size_t>(std::count(c.measured.begin(), c.measured.end(), true));
        std::printf("filter: mean normalised innovation squared %.3f (%zu sensor(s): about %zu if the model is right), "
                    "%zu assumed kick(s), median %.1f us per step\n",
                    nis / static_cast<double>(r.nis.size()), sensors, sensors, r.jumps, us[us.size() / 2]);
    }
    for (std::size_t j = 0; j < np; ++j) {
        const std::size_t row = (r.p_est.size() / np - 1) * np + j;
        const auto it = std::find(plant.param_names().begin(), plant.param_names().end(), r.estimated[j]);
        std::printf("estimate at the end: %s = %.6g +- %.2g (plant: %g)\n", r.estimated[j].c_str(), r.p_est[row], r.p_sd[row],
                    plant.param_values()[static_cast<std::size_t>(it - plant.param_names().begin())]);
    }
    const std::size_t last = r.t.size() - 1;
    std::printf("x(%g) =", r.t.back());
    for (std::size_t i = 0; i < n; ++i) std::printf(" %s=%.12g", names[i].c_str(), r.x[last * n + i]);
    std::printf("\n");
    if (!r.error.empty()) std::fprintf(stderr, "nds_run: %s\n", r.error.c_str());
    if (!out_path.empty()) {
        std::ofstream out(out_path);
        if (!out) { std::fprintf(stderr, "nds_run: cannot write %s\n", out_path.c_str()); return 1; }
        out << std::setprecision(std::numeric_limits<double>::max_digits10);
        out << 't';
        for (const auto& nm : names) out << ',' << nm;
        for (const auto& nm : model.control_names()) out << ',' << nm;
        out << ",plan_cost,iterations,solve_ms,fallback";
        if (!r.nis.empty()) {
            for (const auto& nm : names) out << ',' << nm << "_est";
            for (const auto& nm : r.estimated) out << ',' << nm << "_est," << nm << "_sd";
            out << ",nis";
        }
        out << '\n';
        for (std::size_t k = 0; k <= last; ++k) {
            const std::size_t ku = std::min(k, K - 1);
            out << r.t[k];
            for (std::size_t i = 0; i < n; ++i) out << ',' << r.x[k * n + i];
            for (std::size_t j = 0; j < m; ++j) out << ',' << r.u[ku * m + j];
            const auto& s = r.steps[ku];
            out << ',' << s.cost << ',' << s.iterations << ',' << s.solve_ms << ',' << (s.fallback ? 1 : 0);
            if (!r.nis.empty()) {
                for (std::size_t i = 0; i < n; ++i) out << ',' << r.x_est[ku * n + i];
                for (std::size_t j = 0; j < np; ++j) out << ',' << r.p_est[ku * np + j] << ',' << r.p_sd[ku * np + j];
                out << ',' << r.nis[ku];
            }
            out << '\n';
        }
    }
    return r.success ? 0 : 1;
}
} // namespace

int main(int argc, char** argv) {
    std::vector<std::string> args(argv + 1, argv + argc);
    if (args.empty()) return usage();

    std::string model_path, preset_name, out_path;
    nds::RunConfig cfg;
    bool t1_given = false, solver_given = false, check_only = false;
    std::size_t stride = 1;
    std::map<std::string, double> params, inits;
    std::vector<double> eq_guess;
    bool want_eq = false;
    // v0.4 chaos options
    std::string lyap_mode, section_spec, maxima_var, minima_var, strobe_expr, sweep_spec;
    double transient = -1.0, average = 1.0e4, tau = 1.0, t_max = 1.0e6;
    std::size_t points = 1000;
    bool lyap1 = false, follow = false, rtol_given = false, atol_given = false;
    int threads = 0;
    // v0.5 iLQR options
    bool want_ilqr = false, ilqr_clamp = false, ilqr_no_limits = false, ilqr_print_iters = false;
    double horizon = 0.0, ilqr_dt = 0.0;
    std::size_t max_iter = 1000;
    long random_seed = -1;
    // v0.6 MPC options
    bool want_mpc = false, mpc_only_option = false;
    std::map<std::string, double> plant_params;
    std::vector<KickArg> kicks;
    nds::RuntimeMpcConfig mc;
    // v0.7 sensors and estimation
    std::map<std::string, double> noise;
    std::vector<std::string> measured;

    for (std::size_t i = 0; i < args.size(); ++i) {
        const std::string& a = args[i];
        auto val = [&](const char* what) -> std::string {
            if (i + 1 >= args.size()) { std::fprintf(stderr, "nds_run: %s needs a value\n", what); std::exit(2); }
            return args[++i];
        };
        auto num = [&](const char* what) {
            double v;
            const std::string s = val(what);
            if (!parse_double(s, v)) { std::fprintf(stderr, "nds_run: bad number for %s: '%s'\n", what, s.c_str()); std::exit(2); }
            return v;
        };
        if (a == "--list-presets") {
            for (const auto& p : nds::expr::presets)
                std::printf("%-16.*s %.*s\n", static_cast<int>(p.name.size()), p.name.data(), static_cast<int>(p.title.size()), p.title.data());
            return 0;
        } else if (a == "--print-preset") {
            const auto* p = nds::expr::find_preset(val("--print-preset"));
            if (!p) return usage("unknown preset");
            std::fwrite(p->source.data(), 1, p->source.size(), stdout);
            return 0;
        } else if (a == "--preset") preset_name = val("--preset");
        else if (a == "--solver") {
            const auto* s = nds::find_solver(val("--solver"));
            if (!s) return usage("unknown solver");
            cfg.solver = s->kind;
            solver_given = true;
        } else if (a == "--t0") cfg.t0 = num("--t0");
        else if (a == "--t1") { cfg.t1 = num("--t1"); t1_given = true; }
        else if (a == "--h") cfg.h = num("--h");
        else if (a == "--rtol") { cfg.rtol = num("--rtol"); rtol_given = true; }
        else if (a == "--atol") { cfg.atol = num("--atol"); atol_given = true; }
        else if (a == "--lyapunov") lyap_mode = val("--lyapunov");
        else if (a == "--transient") transient = num("--transient");
        else if (a == "--average") average = num("--average");
        else if (a == "--tau") tau = num("--tau");
        else if (a == "--section") section_spec = val("--section");
        else if (a == "--maxima") maxima_var = val("--maxima");
        else if (a == "--minima") minima_var = val("--minima");
        else if (a == "--strobe") strobe_expr = val("--strobe");
        else if (a == "--points") points = static_cast<std::size_t>(std::max(1.0, num("--points")));
        else if (a == "--t-max") t_max = num("--t-max");
        else if (a == "--sweep") sweep_spec = val("--sweep");
        else if (a == "--lyap1") lyap1 = true;
        else if (a == "--follow") follow = true;
        else if (a == "--threads") threads = static_cast<int>(num("--threads"));
        else if (a == "--out") out_path = val("--out");
        else if (a == "--stride") stride = static_cast<std::size_t>(std::max(1.0, num("--stride")));
        else if (a == "--check") check_only = true;
        else if (a == "--ilqr") want_ilqr = true;
        else if (a == "--horizon") horizon = num("--horizon");
        else if (a == "--dt") ilqr_dt = num("--dt");
        else if (a == "--max-iter") max_iter = static_cast<std::size_t>(std::max(1.0, num("--max-iter")));
        else if (a == "--clamp") ilqr_clamp = true;
        else if (a == "--no-limits") ilqr_no_limits = true;
        else if (a == "--random-init") random_seed = static_cast<long>(num("--random-init"));
        else if (a == "--iterations") ilqr_print_iters = true;
        else if (a == "--mpc") want_mpc = true;
        else if (a == "--shrinking") mc.shrinking = mpc_only_option = true;
        else if (a == "--mpc-iters") { mc.iters_per_step = static_cast<std::size_t>(std::max(1.0, num("--mpc-iters"))); mpc_only_option = true; }
        else if (a == "--replan") { mc.replan_every = static_cast<std::size_t>(std::max(1.0, num("--replan"))); mpc_only_option = true; }
        else if (a == "--plant") {
            std::string name;
            double v;
            if (!split_assign(val("--plant"), name, v)) return usage("expected --plant NAME=VALUE");
            plant_params[name] = v;
            mpc_only_option = true;
        } else if (a == "--noise") {
            std::string name;
            double v;
            if (!split_assign(val("--noise"), name, v)) return usage("expected --noise STATE=SD");
            noise[name] = v;
            mpc_only_option = true;
        } else if (a == "--measure") { measured.push_back(val("--measure")); mpc_only_option = true; }
        else if (a == "--seed") {
            const double v = num("--seed");
            if (!(v >= 0.0 && v <= 1e15)) return usage("--seed must be between 0 and 1e15");
            mc.seed = static_cast<std::uint64_t>(v);
            mpc_only_option = true;
        } else if (a == "--estimate") {
            nds::RuntimeEstimate e;
            if (!parse_estimate(val("--estimate"), e)) return usage("expected --estimate NAME=SD:MIN:MAX[:RATE]");
            mc.estimate.push_back(e);
            mpc_only_option = true;
        } else if (a == "--kick") {
            const std::string s = val("--kick");
            const auto colon = s.find(':');
            KickArg k;
            if (colon == std::string::npos || !parse_double(s.substr(0, colon), k.t) ||
                !split_assign(s.substr(colon + 1), k.state, k.delta))
                return usage("expected --kick T:NAME=DELTA");
            kicks.push_back(k);
            mpc_only_option = true;
        }
        else if (a == "--param" || a == "--init") {
            std::string name;
            double v;
            if (!split_assign(val(a.c_str()), name, v)) return usage("expected NAME=VALUE");
            (a == "--param" ? params : inits)[name] = v;
        } else if (a == "--equilibrium") {
            want_eq = true;
            std::stringstream ss(val("--equilibrium"));
            std::string tok;
            while (std::getline(ss, tok, ',')) {
                double v;
                if (!parse_double(tok, v)) return usage("bad number in --equilibrium");
                eq_guess.push_back(v);
            }
        } else if (!a.empty() && a[0] == '-') return usage(("unknown option " + a).c_str());
        else model_path = a;
    }

    if (mpc_only_option && !want_mpc) return usage("--plant, --kick, --mpc-iters, --replan, --shrinking, --noise, --measure, --seed and --estimate need --mpc");
    if (want_mpc && want_ilqr) return usage("give either --ilqr or --mpc");
    if (want_mpc && (ilqr_clamp || random_seed >= 0 || ilqr_print_iters))
        return usage("--clamp, --random-init and --iterations work with --ilqr only");
    if (mc.shrinking && t1_given) return usage("--shrinking ends at t0 + horizon: use --horizon instead of --t1");

    std::string src;
    if (!preset_name.empty()) {
        const auto* p = nds::expr::find_preset(preset_name);
        if (!p) return usage("unknown preset (see --list-presets)");
        src = std::string(p->source);
        if (!t1_given) cfg.t1 = p->t1;
        if (!solver_given) cfg.solver = nds::find_solver(p->solver)->kind;
    } else if (!model_path.empty()) {
        std::ifstream f(model_path);
        if (!f) { std::fprintf(stderr, "nds_run: cannot open %s\n", model_path.c_str()); return 1; }
        std::stringstream ss;
        ss << f.rdbuf();
        src = ss.str();
    } else return usage("no model given");

    nds::expr::Model model;
    try {
        model = nds::expr::Model::compile(src, params);
    } catch (const nds::expr::CompileError& e) {
        std::fprintf(stderr, "%s: model has errors:\n%s\n", model_path.empty() ? preset_name.c_str() : model_path.c_str(), e.what());
        return 1;
    }
    for (const auto& w : model.warnings())
        std::fprintf(stderr, "warning: line %d, col %d: %s\n", w.pos.line, w.pos.col, w.message.c_str());

    std::vector<double> x0 = model.initial_state();
    const auto& names = model.state_names();
    for (const auto& [n, v] : inits) {
        bool found = false;
        for (std::size_t i = 0; i < names.size(); ++i)
            if (names[i] == n) { x0[i] = v; found = true; }
        if (!found) { std::fprintf(stderr, "nds_run: --init for unknown state '%s'\n", n.c_str()); return 2; }
    }

    if (check_only) {
        std::printf("states (%zu):", names.size());
        for (std::size_t i = 0; i < names.size(); ++i) std::printf(" %s=%g", names[i].c_str(), x0[i]);
        std::printf("\nparameters:");
        for (std::size_t i = 0; i < model.param_names().size(); ++i)
            std::printf(" %s=%g", model.param_names()[i].c_str(), model.param_values()[i]);
        std::printf("\ntime-dependent: %s, partitioned (Verlet/FR4 usable): %s, tape: %zu instructions\n",
                    model.depends_on_time() ? "yes" : "no", model.partitioned() ? "yes" : "no", model.tape_size());
        if (model.num_controls() > 0) {
            std::printf("controls (%zu):", model.num_controls());
            for (std::size_t i = 0; i < model.num_controls(); ++i)
                std::printf(" %s in [%g, %g]", model.control_names()[i].c_str(), model.control_lo()[i], model.control_hi()[i]);
            std::printf("\ncost: running %s, final %s; horizon T = %g, dt = %g%s\n", model.has_running_cost() ? "yes" : "no",
                        model.has_final_cost() ? "yes" : "no", model.horizon_T(), model.horizon_dt(),
                        model.has_horizon() ? "" : " (defaults)");
        }
        return 0;
    }

    if (want_eq) {
        if (eq_guess.size() != model.dim()) { std::fprintf(stderr, "nds_run: --equilibrium needs %zu values\n", model.dim()); return 2; }
        const auto e = nds::find_equilibrium(model, eq_guess, cfg.t0);
        if (!e.error.empty()) { std::fprintf(stderr, "nds_run: %s\n", e.error.c_str()); return 1; }
        std::printf("%s after %zu Newton iterations, |f| = %.3e\n", e.converged ? "converged" : "NOT converged", e.iterations, e.residual);
        for (std::size_t i = 0; i < e.x.size(); ++i) std::printf("  %s* = %.15g\n", names[i].c_str(), e.x[i]);
        std::printf("eigenvalues of the Jacobian:\n");
        for (const auto& l : e.eigenvalues) std::printf("  % .12g %+.12gi\n", l.real(), l.imag());
        std::printf("type: %s  (stable %zu, centre %zu, unstable %zu)\n", std::string(nds::to_string(e.type)).c_str(),
                    e.n_stable, e.n_center, e.n_unstable);
        return e.converged ? 0 : 1;
    }

    // ---------------------------------------------------------------- MPC (v0.6)
    if (want_mpc) {
        mc.T = horizon;
        mc.dt = ilqr_dt;
        mc.t0 = cfg.t0;
        mc.t1 = cfg.t1;
        mc.x0 = x0;
        mc.first_iters = max_iter;
        mc.use_limits = !ilqr_no_limits;
        return run_mpc_mode(model, src, params, plant_params, kicks, noise, measured, mc, out_path);
    }

    // ---------------------------------------------------------------- iLQR (v0.5)
    if (want_ilqr) {
        nds::RuntimeOptConfig oc;
        oc.T = horizon;
        oc.dt = ilqr_dt;
        oc.t0 = cfg.t0;
        oc.x0 = x0;
        oc.max_iter = max_iter;
        oc.use_limits = !ilqr_no_limits;
        if (ilqr_clamp) oc.limit_method = nds::opt::LimitMethod::Clamp;
        if (random_seed >= 0) { oc.init = nds::RuntimeOptConfig::Init::Random; oc.seed = static_cast<unsigned>(random_seed); }
        auto print_iter = [&](const nds::opt::IlqrIteration& l) {
            std::printf("  iter %4zu  J = %.10g  alpha = %-9g mu = %-9g max|k| = %.2e%s\n", l.iter, l.cost, l.alpha, l.mu,
                        l.k_max, l.alpha == 0.0 ? "  (rejected)" : "");
        };
        const auto r = nds::optimize(model, oc, nullptr,
                                     ilqr_print_iters ? std::function<void(const nds::opt::IlqrIteration&)>(print_iter)
                                                      : std::function<void(const nds::opt::IlqrIteration&)>());
        if (!r.error.empty()) { std::fprintf(stderr, "nds_run: %s\n", r.error.c_str()); return 1; }
        const std::size_t n = r.dim, m = r.controls, K = r.u.size() / m;
        std::printf("iLQR (%s): %s after %zu iterations, J = %.10g (initial %.10g), %zu steps of %g, %.1f ms\n",
                    ilqr_clamp ? "clamping" : "box QP", r.stop_reason.c_str(), r.iterations, r.cost, r.initial_cost, K,
                    r.t.size() > 1 ? r.t[1] - r.t[0] : 0.0, r.wall_ms);
        std::printf("x(%g) =", r.t.back());
        for (std::size_t i = 0; i < n; ++i) std::printf(" %s=%.12g", names[i].c_str(), r.x[K * n + i]);
        std::printf("\nf evals %zu, dual sweeps %zu\n", r.f_evals, r.dual_sweeps);
        if (!out_path.empty()) {
            std::ofstream out(out_path);
            if (!out) { std::fprintf(stderr, "nds_run: cannot write %s\n", out_path.c_str()); return 1; }
            out << std::setprecision(std::numeric_limits<double>::max_digits10);
            out << 't';
            for (const auto& nm : names) out << ',' << nm;
            for (const auto& nm : model.control_names()) out << ',' << nm;
            out << '\n';
            for (std::size_t k = 0; k <= K; ++k) {
                out << r.t[k];
                for (std::size_t i = 0; i < n; ++i) out << ',' << r.x[k * n + i];
                const std::size_t ku = std::min(k, K - 1);
                for (std::size_t j = 0; j < m; ++j) out << ',' << r.u[ku * m + j];
                out << '\n';
            }
        }
        return r.success ? 0 : 1;
    }

    // ---------------------------------------------------------------- chaos tools (v0.4)
    if (!lyap_mode.empty() || !section_spec.empty() || !maxima_var.empty() || !minima_var.empty() || !strobe_expr.empty() ||
        !sweep_spec.empty()) {
        return run_chaos(model, src, names, x0, cfg, params, ChaosArgs{lyap_mode, section_spec, maxima_var, minima_var,
                                                                      strobe_expr, sweep_spec, out_path, transient, average,
                                                                      tau, t_max, points, lyap1, follow, threads,
                                                                      rtol_given, atol_given});
    }

    std::ofstream out;
    std::size_t row = 0;
    double t_prev = cfg.t0;
    if (!out_path.empty()) {
        out.open(out_path);
        if (!out) { std::fprintf(stderr, "nds_run: cannot write %s\n", out_path.c_str()); return 1; }
        out << std::setprecision(std::numeric_limits<double>::max_digits10);
        out << "# model=" << (model_path.empty() ? preset_name : model_path) << " solver=" << nds::solver_info(cfg.solver).key << '\n';
        out << 't';
        for (const auto& n : names) out << ',' << n;
        out << ",h\n";
    }
    std::vector<double> x_end(x0);
    double t_end = cfg.t0;
    const auto start = std::chrono::steady_clock::now();
    const auto res = nds::run(model, cfg, x0, [&](double t, const double* x, std::size_t n) {
        if (out.is_open() && row++ % stride == 0) {
            out << t;
            for (std::size_t i = 0; i < n; ++i) out << ',' << x[i];
            out << ',' << (t - t_prev) << '\n';
        }
        t_prev = t;
        t_end = t;
        x_end.assign(x, x + n);
        return true;
    });
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    if (!res.error.empty()) { std::fprintf(stderr, "nds_run: %s\n", res.error.c_str()); return 1; }
    const auto& s = res.stats;
    std::printf("solver %.*s: %s, steps %zu (accepted %zu, rejected %zu), f evals %zu, Jacobians %zu, Newton %zu, %.1f ms\n",
                static_cast<int>(nds::solver_info(cfg.solver).key.size()), nds::solver_info(cfg.solver).key.data(),
                s.success ? "ok" : "FAILED", s.steps, s.accepted, s.rejected, s.f_evals, s.jac_evals, s.newton_iters, ms);
    std::printf("x(%g) =", t_end);
    for (std::size_t i = 0; i < x_end.size(); ++i) std::printf(" %s=%.12g", names[i].c_str(), x_end[i]);
    std::printf("\n");
    return s.success ? 0 : 1;
}
