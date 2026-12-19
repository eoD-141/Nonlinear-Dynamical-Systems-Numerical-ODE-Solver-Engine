#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include <atomic>
#include <cmath>
#include <numbers>
#include <stdexcept>
#include <vector>

#include "nds/nds.hpp"

using Catch::Matchers::WithinAbs;
using namespace nds::chaos;

namespace {
nds::RuntimeSweepConfig duffing_sweep(std::size_t n) {
    nds::RuntimeSweepConfig c;
    c.param = "gam";
    c.values = linspace(0.30, 0.35, n);
    c.run.rtol = 1e-9;
    c.run.atol = 1e-11;
    c.section.kind = SectionKind::Stroboscopic;
    c.section.period_expr = "2*pi/w";
    c.samples.t_transient = 100 * 2.0 * std::numbers::pi / 1.4;
    c.samples.max_points = 20;
    c.samples.t_max = 1e9;
    return c;
}
} // namespace

TEST_CASE("linspace", "[bifurcation]") {
    const auto v = linspace(0.0, 1.0, 5);
    REQUIRE(v.size() == 5);
    REQUIRE(v.front() == 0.0);
    REQUIRE(v.back() == 1.0);
    REQUIRE(v[2] == 0.5);
    REQUIRE(linspace(2.0, 3.0, 1).front() == 2.0);
}

TEST_CASE("Sweep output does not depend on the number of threads", "[bifurcation][openmp]") {
    const auto src = nds::expr::find_preset("duffing_pd")->source;
    auto c = duffing_sweep(24);
    c.lyapunov1 = true;
    c.lyap.t_transient = 50.0;
    c.lyap.t_total = 200.0;
    c.sweep.threads = 1;
    const auto a = nds::bifurcation(src, c);
    c.sweep.threads = 4;
    const auto b = nds::bifurcation(src, c);
    REQUIRE(a.error.empty());
    REQUIRE(b.error.empty());
    REQUIRE(a.result.points.size() == 24);
    REQUIRE(b.result.points.size() == 24);
    for (std::size_t i = 0; i < 24; ++i) {
        const auto& p = a.result.points[i];
        const auto& q = b.result.points[i];
        REQUIRE(p.done);
        REQUIRE(p.error.empty());
        REQUIRE(p.p == q.p);
        REQUIRE(p.samples.size() == 20);
        REQUIRE(p.samples == q.samples);           // bit for bit
        REQUIRE(p.has_lambda1);
        REQUIRE(p.lambda1 == q.lambda1);
    }
#if defined(NDS_HAS_OPENMP)
    REQUIRE(b.result.threads_used == 4);
#endif
}

TEST_CASE("Sweep matches direct computations at each value", "[bifurcation]") {
    const auto src = nds::expr::find_preset("duffing_pd")->source;
    const auto c = duffing_sweep(3);
    const auto r = nds::bifurcation(src, c);
    REQUIRE(r.error.empty());
    REQUIRE(r.compile_ms >= 0.0);
    for (const auto& p : r.result.points) {
        const auto m = nds::expr::Model::compile(src, {{"gam", p.p}});
        const auto s = nds::poincare(m, c.run, {}, c.section, c.samples);
        REQUIRE(s.x == p.samples);
    }
}

TEST_CASE("Follow mode passes the end state on", "[bifurcation]") {
    std::vector<std::vector<double>> starts;
    SweepOptions o;
    o.mode = SweepMode::Follow;
    const auto r = sweep({1.0, 2.0, 3.0}, {0.0},
                         [&](double p, const std::vector<double>& x0) {
                             starts.push_back(x0);
                             SweepPoint s;
                             s.x_end = {x0[0] + p};
                             return s;
                         },
                         o);
    REQUIRE(starts.size() == 3);
    REQUIRE(starts[1][0] == 1.0);
    REQUIRE(starts[2][0] == 3.0);
    REQUIRE(r.points[2].x_end[0] == 6.0);
}

TEST_CASE("Errors stay in their slot; cancel skips the rest", "[bifurcation]") {
    SweepOptions o;
    o.threads = 2;
    const auto r = sweep(linspace(0.0, 9.0, 10), {0.0}, [](double p, const std::vector<double>&) {
        if (p == 4.0) throw std::runtime_error("bad value");
        SweepPoint s;
        s.lambda1 = p;
        return s;
    }, o);
    for (const auto& p : r.points) {
        REQUIRE(p.done);
        if (p.p == 4.0) REQUIRE(p.error == "bad value");
        else REQUIRE(p.error.empty());
    }

    std::atomic<bool> cancel{false};
    std::atomic<std::size_t> progress{0};
    SweepOptions oc;
    oc.mode = SweepMode::Follow;   // serial, so the cut-off point is deterministic
    oc.cancel = &cancel;
    oc.progress = &progress;
    const auto rc = sweep(linspace(0.0, 9.0, 10), {0.0}, [&](double p, const std::vector<double>&) {
        if (p >= 2.0) cancel = true;
        return SweepPoint{};
    }, oc);
    REQUIRE(rc.cancelled);
    REQUIRE(progress.load() == 3);
    REQUIRE(rc.points[2].done);
    REQUIRE_FALSE(rc.points[3].done);
}

TEST_CASE("Bifurcation with the maxima sampler on Lorenz (rho sweep)", "[bifurcation][lorenz]") {
    nds::RuntimeSweepConfig c;
    c.param = "rho";
    c.values = {20.0, 28.0};
    c.section.kind = SectionKind::Maxima;
    c.section.var = 2;   // z
    c.samples.t_transient = 100.0;
    c.samples.max_points = 30;
    c.samples.t_max = 1e4;
    c.run.rtol = 1e-10;
    c.run.atol = 1e-12;
    const auto r = nds::bifurcation(nds::expr::find_preset("lorenz")->source, c);
    REQUIRE(r.error.empty());
    // rho = 20 < rho_H: the orbit spirals into C+-, maxima shrink toward z = rho - 1 = 19
    // (oscillation decays, so after the transient there may be few or no maxima left)
    for (const auto& s : r.result.points[0].samples) REQUIRE_THAT(s[2], WithinAbs(19.0, 1.0));
    // rho = 28: chaotic, 30 maxima above z = 27
    REQUIRE(r.result.points[1].samples.size() == 30);
}

TEST_CASE("Bifurcation reports configuration errors", "[bifurcation]") {
    nds::RuntimeSweepConfig c;
    c.param = "nope";
    c.values = {1.0};
    REQUIRE_FALSE(nds::bifurcation(nds::expr::find_preset("lorenz")->source, c).error.empty());
}
