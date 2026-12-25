// SPDX-License-Identifier: MIT
/// How fast are typed-in models under iLQR and MPC? (v0.8)
///
///   typed_in_speed [--runs N] [--quick]
///
///   S1  double pendulum swing-up, MPC, shrinking 5 s horizon (the slowest preset)
///   S2  pendulum_mpc, plant as modelled and with 10 % more mass
///   S3  pendulum_adaptive: mass and torque bias estimated, so the model is recompiled at every step
///   S4  S1 with a cost that uses one of the dynamics' `let` lines
///   S5  one full iLQR optimisation of each swing-up preset
/// S1, S2 and S5 also run as compiled C++ models with the same cost. Every case is repeated N times
/// (default 5), one after another. The fingerprint is a hash over the bits of all states, controls,
/// costs and iteration counts: two builds with equal fingerprints computed exactly the same numbers.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <vector>

#include "nds/nds.hpp"
#include "nds/runtime_mpc.hpp"

using namespace nds;
using namespace nds::opt;

namespace {
class Fingerprint {   // FNV-1a, 64 bit
public:
    void add(double v) {
        unsigned char b[sizeof v];
        std::memcpy(b, &v, sizeof v);
        for (unsigned char c : b) h_ = (h_ ^ c) * 1099511628211ULL;
    }
    void add(const std::vector<double>& v) { for (double d : v) add(d); }
    std::uint64_t value() const { return h_; }

private:
    std::uint64_t h_ = 14695981039346656037ULL;
};

double percentile(std::vector<double> v, double p) {
    std::sort(v.begin(), v.end());
    return v[std::min(v.size() - 1, static_cast<std::size_t>(p * static_cast<double>(v.size())))];
}

/// Mean time per re-solve in each phase; stays 0 when built against v0.7, which has no such fields.
struct Phases {
    double warm = 0.0, derivs = 0.0, backward = 0.0, search = 0.0;
    std::size_t n = 0;
    template <class Step>
    void add(const Step& s) {
        if constexpr (requires { s.warm_ms; }) {
            warm += s.warm_ms;
            derivs += s.derivs_ms;
            backward += s.backward_ms;
            search += s.search_ms;
        }
        ++n;
    }
    void print() const {
        if (warm + derivs + search <= 0.0) return;
        const double d = static_cast<double>(n);
        std::printf("      mean per solve: warm start %.3f, derivatives %.3f, backward %.3f, line search %.3f ms\n", warm / d,
                    derivs / d, backward / d, search / d);
    }
};

/// Prints one line per run and one over all runs.
class Report {
public:
    explicit Report(const char* name) : name_(name) { std::printf("\n%s\n", name); }
    void run(const std::vector<double>& ms, std::uint64_t fp) {
        std::printf("  run %zu: median %7.3f  99%% %7.3f  max %7.3f ms, over 10 ms: %zu\n", ++runs_, percentile(ms, 0.5),
                    percentile(ms, 0.99), percentile(ms, 1.0),
                    static_cast<std::size_t>(std::count_if(ms.begin(), ms.end(), [](double v) { return v > 10.0; })));
        all_.push_back(ms);
        same_ = same_ && (runs_ == 1 || fp == fp_);
        fp_ = fp;
    }
    ~Report() {
        std::vector<double> med(all_.front().size());   // step by step, over the runs
        for (std::size_t k = 0; k < med.size(); ++k) {
            std::vector<double> v;
            for (const auto& r : all_) v.push_back(r[k]);
            med[k] = percentile(v, 0.5);
        }
        std::printf("  all:   median %7.3f  99%% %7.3f  max %7.3f ms (median over the runs at each solve)\n",
                    percentile(med, 0.5), percentile(med, 0.99), percentile(med, 1.0));
        phases.print();
        std::printf("  fingerprint %016llx%s\n", static_cast<unsigned long long>(fp_), same_ ? "" : "  RUNS DIFFER");
        std::fflush(stdout);
    }
    Report(const Report&) = delete;
    Report& operator=(const Report&) = delete;
    Phases phases;

private:
    const char* name_;
    std::size_t runs_ = 0;
    std::vector<std::vector<double>> all_;
    std::uint64_t fp_ = 0;
    bool same_ = true;
};

/// Typed-in model under MPC. Calls the solver for this N and M directly: run_mpc() would compile
/// the solvers for all 48 sizes.
template <std::size_t N, std::size_t M>
void typed_mpc(const char* name, std::size_t runs, const std::string& src, RuntimeMpcConfig c,
               const std::map<std::string, double>& plant_params = {}) {
    Report rep(name);
    const auto model = expr::Model::compile(src);
    const auto plant = expr::Model::compile(src, plant_params);
    std::vector<std::string> names;
    for (const auto& e : c.estimate) names.push_back(e.param);
    const auto free = expr::Model::compile(src, {}, names);
    const auto p = nds::detail::make_opt_problem(model, c.T, c.dt, c.x0);
    const auto steps = c.shrinking ? p.steps : static_cast<std::size_t>(std::round(c.t1 / p.h));
    for (std::size_t i = 0; i < runs; ++i) {
        const auto r = nds::detail::mpc_nm<N, M>(model, plant, names.empty() ? nullptr : &free, c, p, steps, nullptr, {});
        std::vector<double> ms;
        Fingerprint fp;
        fp.add(r.x);
        fp.add(r.u);
        fp.add(r.p_est);
        for (std::size_t k = 0; k < r.steps.size(); ++k) {
            const auto& s = r.steps[k];
            fp.add(s.cost);
            fp.add(static_cast<double>(s.iterations));
            if (k == 0) continue;   // the first solve is made before the motion starts
            ms.push_back(s.solve_ms + s.estimate_ms);
            rep.phases.add(s);
        }
        rep.run(ms, fp.value());
    }
}

/// The same controller around a compiled model.
template <std::size_t N, std::size_t M, class F>
void compiled_mpc(const char* name, std::size_t runs, const F& f, const F& plant, const QuadraticCost<N, M>& cost,
                  const ControlLimits<M>& lim, std::size_t horizon, std::size_t steps, HorizonMode mode) {
    Report rep(name);
    for (std::size_t i = 0; i < runs; ++i) {
        MpcOptions o;
        o.horizon = horizon;
        o.mode = mode;
        MpcController<N, M, F, QuadraticCost<N, M>> mpc(f, cost, cost.h, lim, o);
        std::vector<double> ms;
        Fingerprint fp;
        const auto controller = [&](std::size_t k, double t, const State<N>& x) {
            if (k == 0) mpc.reset(t, x);
            const auto u = mpc.step(t, x);
            for (double v : x) fp.add(v);
            for (double v : u) fp.add(v);
            if (k > 0) {
                ms.push_back(mpc.last().solve_ms);
                rep.phases.add(mpc.last());
            }
            return u;
        };
        simulate_closed_loop<N, M>(plant, controller, State<N>{}, 0.0, cost.h, steps);
        rep.run(ms, fp.value());
    }
}

template <std::size_t N, std::size_t M>
void typed_ilqr(const char* name, std::size_t runs, const std::string& src) {
    Report rep(name);
    const auto model = expr::Model::compile(src);
    const RuntimeOptConfig c;
    const auto p = nds::detail::make_opt_problem(model, 0.0, 0.0, {});
    for (std::size_t i = 0; i < runs; ++i) {
        const auto start = std::chrono::steady_clock::now();
        const auto r = nds::detail::optimize_nm<N, M>(model, c, p.x0, p.steps, p.h, nullptr, {});
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
        Fingerprint fp;
        fp.add(r.x);
        fp.add(r.u);
        fp.add(r.K);
        fp.add(r.cost);
        fp.add(static_cast<double>(r.iterations));
        rep.run({ms}, fp.value());
    }
}

template <std::size_t N, std::size_t M, class F>
void compiled_ilqr(const char* name, std::size_t runs, const F& f, const QuadraticCost<N, M>& cost, const ControlLimits<M>& lim,
                   std::size_t steps) {
    Report rep(name);
    IlqrOptions o;
    o.max_iter = 1000;
    for (std::size_t i = 0; i < runs; ++i) {
        const auto start = std::chrono::steady_clock::now();
        const auto r = ilqr<N, M>(f, cost, State<N>{}, std::vector<Vec<double, M>>(steps, Vec<double, M>{}), cost.h, lim, o);
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
        Fingerprint fp;
        fp.add(r.cost);
        fp.add(static_cast<double>(r.iterations));
        rep.run({ms}, fp.value());
    }
}

std::string source(const char* preset) { return std::string(expr::find_preset(preset)->source); }
} // namespace

int main(int argc, char** argv) {
    std::size_t runs = 5;
    bool quick = false;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--quick") quick = true;
        else if (a == "--runs" && i + 1 < argc) runs = std::max<std::size_t>(1, std::strtoul(argv[++i], nullptr, 10));
        else { std::printf("usage: typed_in_speed [--runs N] [--quick]\n"); return 2; }
    }
    constexpr double pi = 3.14159265358979323846, h = 0.01;

    // the presets' costs as compiled quadratic costs
    QuadraticCost<4, 2> dc;
    dc.h = h;
    dc.R = {{{1e-3, 0.0}, {0.0, 1e-3}}};
    for (std::size_t i = 0; i < 4; ++i) dc.Qf[i][i] = i < 2 ? 100.0 : 10.0;
    dc.x_target = {pi, pi, 0.0, 0.0};
    const ControlLimits<2> dlim({-20.0, -20.0}, {20.0, 20.0});
    const systems::ControlledDoublePendulum dp;

    const std::string dsrc = source("double_pendulum_swingup");
    RuntimeMpcConfig shrink;
    shrink.shrinking = true;
    typed_mpc<4, 2>("S1 double pendulum, shrinking 5 s, typed-in", runs, dsrc, shrink);
    compiled_mpc<4, 2>("S1 double pendulum, shrinking 5 s, compiled", runs, dp, dp, dc, dlim, 500, 500, HorizonMode::Shrinking);
    if (quick) return 0;

    RuntimeMpcConfig rec;
    rec.t1 = 20.0;
    QuadraticCost<2, 1> pc;
    pc.h = h;
    pc.Q = {{{1.0, 0.0}, {0.0, 0.1}}};
    pc.R = {{{0.5}}};
    pc.Qf = {{{31.2122, 9.85157}, {9.85157, 3.14232}}};
    pc.x_target = {pi, 0.0};
    const ControlLimits<1> plim({-2.0}, {2.0});
    const systems::ControlledPendulum pend;
    auto heavy = pend;
    heavy.m = 1.1;
    typed_mpc<2, 1>("S2 pendulum_mpc, nominal, typed-in", runs, source("pendulum_mpc"), rec);
    typed_mpc<2, 1>("S2 pendulum_mpc, mass +10 %, typed-in", runs, source("pendulum_mpc"), rec, {{"m", 1.1}});
    compiled_mpc<2, 1>("S2 pendulum, mass +10 %, compiled", runs, pend, heavy, pc, plim, 500, 2000, HorizonMode::Receding);

    RuntimeMpcConfig ad = rec;
    ad.noise = {0.002, 0.02};
    ad.estimate = {{"m", 0.2, 0.5, 2.0}, {"d", 0.3, -1.0, 1.0}};
    typed_mpc<2, 1>("S3 pendulum_adaptive, m +10 % and d = 0.2, typed-in (with the filter's time)", runs,
                    source("pendulum_adaptive"), ad, {{"m", 1.1}, {"d", 0.2}});

    std::string coupled = dsrc;
    const std::string line = "cost running = 0.5e-3*(u1^2 + u2^2)";
    const auto at = coupled.find(line);
    if (at == std::string::npos) { std::printf("S4: the preset has changed\n"); return 1; }
    coupled.replace(at, line.size(), line + " + 1e-3*(a12 - m2*l2)^2");
    typed_mpc<4, 2>("S4 double pendulum, cost uses the let a12, typed-in", runs, coupled, shrink);

    typed_ilqr<2, 1>("S5 iLQR pendulum_swingup, typed-in (whole optimisation)", runs, source("pendulum_swingup"));
    QuadraticCost<2, 1> p2;
    p2.h = h;
    p2.R = {{{1e-5}}};
    p2.Qf = {{{1.0, 0.0}, {0.0, 1.0}}};
    p2.x_target = {pi, 0.0};
    compiled_ilqr<2, 1>("S5 iLQR pendulum, compiled", runs, pend, p2, plim, 600);
    typed_ilqr<4, 2>("S5 iLQR double_pendulum_swingup, typed-in (whole optimisation)", runs, dsrc);
    compiled_ilqr<4, 2>("S5 iLQR double pendulum, compiled", runs, dp, dc, dlim, 500);
    return 0;
}
