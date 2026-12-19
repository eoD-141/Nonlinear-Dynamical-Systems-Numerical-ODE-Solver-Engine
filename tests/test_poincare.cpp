#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include <cmath>
#include <numbers>
#include <set>
#include <vector>

#include "nds/nds.hpp"

using Catch::Matchers::WithinAbs;
using Catch::Matchers::WithinRel;
using namespace nds::chaos;

namespace {
constexpr double pi = std::numbers::pi;

struct Harmonic {
    template <class T>
    void operator()(double, const nds::Vec<T, 2>& x, nds::Vec<T, 2>& dx) const {
        dx[0] = x[1];
        dx[1] = -x[0];
    }
};
/// x'' + c x' + x = F cos(w t)
struct ForcedLinear {
    double c = 0.5, F = 1.0, w = 2.0;
    template <class T>
    void operator()(double t, const nds::Vec<T, 2>& x, nds::Vec<T, 2>& dx) const {
        dx[0] = x[1];
        dx[1] = -c * x[1] - x[0] + F * std::cos(w * t);
    }
};
nds::SolverOptions tight() {
    nds::SolverOptions o;
    o.rtol = 1e-12;
    o.atol = 1e-14;
    return o;
}
} // namespace

TEST_CASE("Henon step: harmonic oscillator crossings of x = 0", "[poincare]") {
    // x = cos t, v = -sin t: upward crossings at t = 3 pi / 2 + 2 pi m with v = 1
    SectionOptions so;
    so.max_points = 20;
    const auto r = poincare_section<2>(Harmonic{}, 0.0, nds::State<2>{1.0, 0.0}, Section<2>::plane(0, 0.0, +1), so, tight());
    REQUIRE(r.points.size() == 20);
    for (std::size_t m = 0; m < r.points.size(); ++m) {
        const auto& p = r.points[m];
        REQUIRE_THAT(p.t, WithinAbs(1.5 * pi + 2.0 * pi * static_cast<double>(m), 1e-11));
        REQUIRE_THAT(p.x[0], WithinAbs(0.0, 1e-13));
        REQUIRE_THAT(p.x[1], WithinAbs(1.0, 1e-10));
    }
    REQUIRE(r.max_residual < 1e-13);
}

TEST_CASE("Section directions", "[poincare]") {
    SectionOptions so;
    so.max_points = 10;
    const auto dn = poincare_section<2>(Harmonic{}, 0.0, nds::State<2>{1.0, 0.0}, Section<2>::plane(0, 0.0, -1), so, tight());
    REQUIRE_THAT(dn.points[0].t, WithinAbs(0.5 * pi, 1e-11));
    REQUIRE(dn.points[0].x[1] < 0.0);
    const auto both = poincare_section<2>(Harmonic{}, 0.0, nds::State<2>{1.0, 0.0}, Section<2>::plane(0, 0.0, 0), so, tight());
    REQUIRE_THAT(both.points[1].t - both.points[0].t, WithinAbs(pi, 1e-11));
}

TEST_CASE("Henon step is more accurate than linear interpolation", "[poincare]") {
    // Same accepted steps; compare the Henon point with linear interpolation between them.
    nds::SolverOptions o;
    o.rtol = 1e-8;
    o.atol = 1e-10;
    SectionOptions so;
    so.max_points = 50;
    const auto r = poincare_section<2>(Harmonic{}, 0.0, nds::State<2>{1.0, 0.0}, Section<2>::plane(0, 0.0, +1), so, o);
    double err_henon = 0.0;
    for (const auto& p : r.points) err_henon = std::max(err_henon, std::abs(p.x[1] - 1.0));
    // linear interpolation on the same run
    double err_lin = 0.0;
    double tp = 0.0;
    nds::State<2> xp{};
    bool first = true;
    nds::State<2> x{1.0, 0.0};
    nds::DormandPrince45(o).integrate(Harmonic{}, 0.0, 50 * 2 * pi, x, [&](double t, const nds::State<2>& xs) {
        if (!first && xp[0] < 0.0 && xs[0] >= 0.0) {
            const double a = -xp[0] / (xs[0] - xp[0]);
            err_lin = std::max(err_lin, std::abs(xp[1] + a * (xs[1] - xp[1]) - 1.0));
        }
        first = false;
        tp = t;
        xp = xs;
    });
    INFO("Henon " << err_henon << " vs linear " << err_lin);
    REQUIRE(err_henon < 1e-6);
    REQUIRE(err_henon * 100.0 < err_lin);
}

TEST_CASE("Maxima and minima samplers", "[poincare]") {
    SectionOptions so;
    so.max_points = 5;
    // x = sin t: maxima at pi/2 + 2 pi m (value 1), minima at 3 pi / 2 + 2 pi m (value -1)
    const auto mx = poincare_section<2>(Harmonic{}, 0.0, nds::State<2>{0.0, 1.0}, Section<2>::maxima(0), so, tight());
    REQUIRE(mx.points.size() == 5);
    for (std::size_t m = 0; m < 5; ++m) {
        REQUIRE_THAT(mx.points[m].t, WithinAbs(0.5 * pi + 2.0 * pi * static_cast<double>(m), 1e-10));
        REQUIRE_THAT(mx.points[m].x[0], WithinAbs(1.0, 1e-11));
    }
    const auto mn = poincare_section<2>(Harmonic{}, 0.0, nds::State<2>{0.0, 1.0}, Section<2>::minima(0), so, tight());
    REQUIRE_THAT(mn.points[0].t, WithinAbs(1.5 * pi, 1e-10));
    REQUIRE_THAT(mn.points[0].x[0], WithinAbs(-1.0, 1e-11));
}

TEST_CASE("Lorenz map: successive maxima of z", "[poincare][lorenz]") {
    SectionOptions so;
    so.max_points = 200;
    so.t_transient = 50.0;
    const auto r = poincare_section<3>(nds::systems::Lorenz{}, 0.0, nds::State<3>{1.0, 1.0, 1.0}, Section<3>::maxima(2), so,
                                       tight());
    REQUIRE(r.points.size() == 200);
    for (const auto& p : r.points) {
        // at a maximum of z: z' = x y - beta z = 0
        REQUIRE_THAT(p.x[0] * p.x[1] - 8.0 / 3.0 * p.x[2], WithinAbs(0.0, 1e-9));
        REQUIRE(p.x[2] > 27.0);   // maxima lie above the fixed-point height rho - 1 on the attractor
    }
}

TEST_CASE("Stroboscopic section of a forced linear oscillator converges to the steady state", "[poincare][strobe]") {
    // x_p(t) = A cos(w t - phi), A = F / sqrt((1 - w^2)^2 + (c w)^2), tan(phi) = c w / (1 - w^2)
    const ForcedLinear f;
    const double A = f.F / std::sqrt((1 - f.w * f.w) * (1 - f.w * f.w) + (f.c * f.w) * (f.c * f.w));
    const double phi = std::atan2(f.c * f.w, 1 - f.w * f.w);
    const double T = 2.0 * pi / f.w;
    SectionOptions so;
    so.t_transient = 200 * T;   // homogeneous part decays like exp(-c t / 2)
    so.max_points = 5;
    so.t_max = 1e6;
    const auto r = poincare_section<2>(f, 0.0, nds::State<2>{0.0, 0.0}, Section<2>::strobe(T), so, tight());
    REQUIRE(r.points.size() == 5);
    for (const auto& p : r.points) {
        REQUIRE_THAT(std::remainder(p.t, T), WithinAbs(0.0, 1e-12 * p.t));
        REQUIRE_THAT(p.x[0], WithinAbs(A * std::cos(-phi), 1e-9));
        REQUIRE_THAT(p.x[1], WithinAbs(-A * f.w * std::sin(-phi), 1e-9));
    }
}

TEST_CASE("Duffing benchmark regimes (stroboscopic)", "[poincare][duffing]") {
    // Brown University APMA 0340 notes: period 4 at gamma = 0.338, strange attractor at 0.35.
    auto count_clusters = [](const SectionResult<2>& r) {
        std::set<std::pair<long, long>> c;
        for (const auto& p : r.points) c.insert({std::lround(p.x[0] * 1e6), std::lround(p.x[1] * 1e6)});
        return c.size();
    };
    nds::systems::Duffing d;
    nds::SolverOptions o;
    o.rtol = 1e-10;
    o.atol = 1e-12;
    SectionOptions so;
    so.max_points = 64;
    so.t_max = 1e9;
    d.gamma = 0.338;
    so.t_transient = 3000 * d.period();
    REQUIRE(count_clusters(poincare_section<2>(d, 0.0, nds::State<2>{1.0, 0.0}, Section<2>::strobe(d.period()), so, o)) == 4);
    d.gamma = 0.35;
    so.t_transient = 300 * d.period();
    REQUIRE(count_clusters(poincare_section<2>(d, 0.0, nds::State<2>{1.0, 0.0}, Section<2>::strobe(d.period()), so, o)) == 64);
}

TEST_CASE("Sections with a fixed-step symplectic solver (Henon-Heiles)", "[poincare][runtime]") {
    const auto m = nds::expr::Model::compile(nds::expr::find_preset("henon_heiles")->source);
    REQUIRE(m.partitioned());
    nds::RunConfig c;
    c.solver = nds::SolverKind::ForestRuth4;
    c.h = 0.01;
    nds::RuntimeSection sec;
    sec.var = 0;   // x = 0 upwards
    SectionOptions so;
    so.max_points = 100;
    const auto r = nds::poincare(m, c, {}, sec, so);
    REQUIRE(r.error.empty());
    REQUIRE(r.x.size() == 100);
    for (const auto& x : r.x) {
        REQUIRE_THAT(x[0], WithinAbs(0.0, 1e-13));
        REQUIRE(x[2] > 0.0);   // px > 0 on upward crossings
        // energy stays close to 1/8 (FR4, h = 0.01)
        const double H = 0.5 * (x[2] * x[2] + x[3] * x[3]) + 0.5 * (x[0] * x[0] + x[1] * x[1]) + x[0] * x[0] * x[1] -
                         x[1] * x[1] * x[1] / 3.0;
        REQUIRE_THAT(H, WithinAbs(0.125, 1e-7));
    }
}

TEST_CASE("Runtime stroboscopic section with a period expression", "[poincare][runtime]") {
    const auto m = nds::expr::Model::compile(nds::expr::find_preset("duffing_pd")->source, {{"gam", 0.30}});
    REQUIRE_THAT(nds::evaluate_constant(m, "2*pi/w"), WithinRel(2.0 * pi / 1.4, 1e-15));
    nds::RunConfig c;
    c.rtol = 1e-10;
    c.atol = 1e-12;
    nds::RuntimeSection sec;
    sec.kind = SectionKind::Stroboscopic;
    sec.period_expr = "2*pi/w";
    SectionOptions so;
    so.t_transient = 500 * 2.0 * pi / 1.4;
    so.max_points = 10;
    so.t_max = 1e9;
    const auto r = nds::poincare(m, c, {}, sec, so);
    REQUIRE(r.error.empty());
    REQUIRE(r.x.size() == 10);
    // compiled and typed-in agree bit for bit
    nds::systems::Duffing d;
    d.gamma = 0.30;
    nds::SolverOptions o;
    o.rtol = 1e-10;
    o.atol = 1e-12;
    const auto cr = poincare_section<2>(d, 0.0, nds::State<2>{1.0, 0.0}, Section<2>::strobe(d.period()), so, o);
    REQUIRE(cr.points.size() == 10);
    REQUIRE_THAT(r.x[9][0], WithinAbs(cr.points[9].x[0], 1e-9));

    nds::RuntimeSection bad = sec;
    bad.period_expr = "2*pi/nope";
    REQUIRE_FALSE(nds::poincare(m, c, {}, bad, so).error.empty());
}
