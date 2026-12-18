#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include <cmath>
#include <cstdio>
#include <numbers>
#include <vector>

#include "nds/nds.hpp"

using Catch::Matchers::WithinAbs;
using Catch::Matchers::WithinRel;

namespace {

/// Harmonic oscillator H = (p^2 + q^2) / 2, separable interface + ODE form.
struct HarmonicH {
    template <class T> T kinetic(const nds::Vec<T, 1>& p) const { return 0.5 * p[0] * p[0]; }
    template <class T> T potential(const nds::Vec<T, 1>& q) const { return 0.5 * q[0] * q[0]; }
    template <class T>
    void operator()(double, const nds::Vec<T, 2>& x, nds::Vec<T, 2>& dx) const {
        dx[0] = x[1];
        dx[1] = -x[0];
    }
    double energy(const nds::State<2>& x) const { return 0.5 * (x[0] * x[0] + x[1] * x[1]); }
};

double err_harmonic(const nds::State<2>& x, double T) { return std::hypot(x[0] - std::cos(T), x[1] + std::sin(T)); }

std::vector<double> orders(const std::vector<double>& e) {
    std::vector<double> p;
    for (std::size_t k = 0; k + 1 < e.size(); ++k) p.push_back(std::log2(e[k] / e[k + 1]));
    return p;
}

void print_table(const char* name, double h0, const std::vector<double>& e) {
    const auto p = orders(e);
    std::printf("\n%s\n%10s %14s %8s\n", name, "h", "global error", "order");
    for (std::size_t k = 0; k < e.size(); ++k)
        std::printf("%10.5f %14.6e %8s\n", h0 / std::pow(2.0, double(k)), e[k],
                    k ? std::to_string(p[k - 1]).substr(0, 5).c_str() : "-");
}

template <class Solver>
std::vector<double> convergence(double h0, int levels, double T) {
    std::vector<double> e;
    for (int k = 0; k < levels; ++k) {
        nds::State<2> x{1.0, 0.0};
        Solver(h0 / std::pow(2.0, k)).integrate(HarmonicH{}, 0.0, T, x);
        e.push_back(err_harmonic(x, T));
    }
    return e;
}

} // namespace

namespace {
struct KeplerAuto {
    nds::systems::Kepler k;
    template <class T> T kinetic(const nds::Vec<T, 2>& p) const { return k.kinetic(p); }
    template <class T> T potential(const nds::Vec<T, 2>& q) const { return k.potential(q); }
};
} // namespace

TEST_CASE("Forest-Ruth coefficients", "[symplectic][fr4]") {
    using FR = nds::ForestRuth4;
    REQUIRE_THAT(FR::x0 + 2.0 * FR::x1, WithinAbs(1.0, 1e-15));
    // Yoshida (1990) eq. 2.11: d1 = 1/(2 - 2^{1/3}), d2 = -2^{1/3}/(2 - 2^{1/3}); the cubic order
    // condition of the triple jump is x0^3 + 2 x1^3 = 0.
    REQUIRE_THAT(std::pow(FR::x0, 3) + 2.0 * std::pow(FR::x1, 3), WithinAbs(0.0, 1e-14));
    REQUIRE_THAT(FR::x1, WithinRel(1.3512071919596578, 1e-15));
    REQUIRE_THAT(FR::x0, WithinRel(-1.7024143839193153, 1e-15));
}

TEST_CASE("Gauss-Legendre tableaux satisfy order and symplecticity conditions", "[symplectic][gauss]") {
    using G = nds::GaussTableau<2>;
    for (std::size_t i = 0; i < 2; ++i) REQUIRE_THAT(G::A[i][0] + G::A[i][1], WithinAbs(G::c[i], 1e-16));  // row sums
    // quadrature order 4: sum b_i c_i^k = 1/(k+1), k = 0..3
    for (int k = 0; k < 4; ++k)
        REQUIRE_THAT(G::b[0] * std::pow(G::c[0], k) + G::b[1] * std::pow(G::c[1], k), WithinAbs(1.0 / (k + 1), 1e-15));
    // symplecticity: b_i a_ij + b_j a_ji - b_i b_j = 0
    for (std::size_t i = 0; i < 2; ++i)
        for (std::size_t j = 0; j < 2; ++j)
            REQUIRE_THAT(G::b[i] * G::A[i][j] + G::b[j] * G::A[j][i] - G::b[i] * G::b[j], WithinAbs(0.0, 1e-16));
    using M = nds::GaussTableau<1>;
    REQUIRE(2.0 * M::b[0] * M::A[0][0] - M::b[0] * M::b[0] == 0.0);
}

TEST_CASE("Observed orders of the symplectic methods", "[symplectic][convergence]") {
    const double T = 10.0;
    auto ev = convergence<nds::VelocityVerlet>(0.2, 5, T);
    print_table("Velocity Verlet, harmonic oscillator, T = 10", 0.2, ev);
    for (double p : orders(ev)) REQUIRE_THAT(p, WithinAbs(2.0, 0.1));

    auto ef = convergence<nds::ForestRuth4>(0.2, 5, T);
    print_table("Forest-Ruth 4, harmonic oscillator, T = 10", 0.2, ef);
    for (double p : orders(ef)) REQUIRE_THAT(p, WithinAbs(4.0, 0.1));

    auto em = convergence<nds::ImplicitMidpoint>(0.2, 5, T);
    print_table("Implicit midpoint, harmonic oscillator, T = 10", 0.2, em);
    for (double p : orders(em)) REQUIRE_THAT(p, WithinAbs(2.0, 0.1));

    auto eg = convergence<nds::GaussLegendre4>(0.4, 5, T);
    print_table("Gauss-Legendre 4, harmonic oscillator, T = 10", 0.4, eg);
    for (double p : orders(eg)) REQUIRE_THAT(p, WithinAbs(4.0, 0.1));
}

TEST_CASE("Symmetric methods retrace a step of -h", "[symplectic][symmetry]") {
    const nds::systems::Kepler kep;
    const nds::State<4> x0 = nds::systems::Kepler::initial(0.6);
    const double h = 0.05;
    auto back_and_forth = [&](auto make) {
        nds::State<4> x = x0;
        make(h).integrate(kep, 0.0, h, x);
        make(h).integrate(kep, h, 0.0, x);   // t1 < t0 gives a step of -h
        double d = 0.0;
        for (std::size_t i = 0; i < 4; ++i) d = std::max(d, std::abs(x[i] - x0[i]));
        return d;
    };
    REQUIRE(back_and_forth([](double s) { return nds::VelocityVerlet(s); }) < 1e-14);
    REQUIRE(back_and_forth([](double s) { return nds::ForestRuth4(s); }) < 1e-14);
    REQUIRE(back_and_forth([](double s) { return nds::ImplicitMidpoint(s); }) < 1e-13);
    REQUIRE(back_and_forth([](double s) { return nds::GaussLegendre4(s); }) < 1e-13);
}

TEST_CASE("Dual-number force equals the hand-written force", "[symplectic][autodiff]") {
    // A system that only provides kinetic()/potential() gets dV/dq from Dual numbers.
    static_assert(nds::SeparableHamiltonian<KeplerAuto, 2>);
    static_assert(!nds::HasForce<KeplerAuto, 2>);
    nds::State<4> a = nds::systems::Kepler::initial(0.6), b = a;
    const auto sa = nds::VelocityVerlet(0.01).integrate(nds::systems::Kepler{}, 0.0, 20.0, a);
    const auto sb = nds::VelocityVerlet(0.01).integrate(KeplerAuto{}, 0.0, 20.0, b);
    REQUIRE(sa.f_evals == sb.f_evals);
    for (std::size_t i = 0; i < 4; ++i) REQUIRE_THAT(a[i], WithinAbs(b[i], 1e-12));
}

TEST_CASE("Verlet energy error stays bounded over 10^6 steps", "[symplectic][energy]") {
    // Harmonic oscillator, h = 0.05: Verlet conserves a modified energy, so |H - H0| oscillates
    // with amplitude O(h^2) and does not grow (Hairer, Lubich & Wanner 2003, sec. 5).
    nds::State<2> x{1.0, 0.0};
    const HarmonicH ho;
    const double H0 = ho.energy(x);
    const double h = 0.05;
    const std::size_t n = 1'000'000;
    double max_first = 0.0, max_last = 0.0;
    std::size_t k = 0;
    auto obs = [&](double, const nds::State<2>& s) {
        const double e = std::abs(ho.energy(s) - H0);
        if (k < n / 10) max_first = std::max(max_first, e);
        if (k > n - n / 10) max_last = std::max(max_last, e);
        ++k;
    };
    nds::VelocityVerlet(h).integrate(ho, 0.0, h * static_cast<double>(n), x, obs);
    std::printf("\nVerlet, harmonic oscillator, h = 0.05, 1e6 steps: max |dH| first 10%% = %.3e, last 10%% = %.3e\n",
                max_first, max_last);
    REQUIRE(max_first < 1e-3);                    // O(h^2) = 2.5e-3 times a constant < 1
    REQUIRE(max_last < 1.01 * max_first + 1e-12); // no secular growth
}

TEST_CASE("Gauss methods conserve quadratic invariants", "[symplectic][gauss]") {
    // Harmonic oscillator energy is quadratic, so Gauss methods conserve it up to Newton
    // tolerance and round-off (Hairer, "Numerical Geometric Integration", 1999, sec. III.3).
    const HarmonicH ho;
    for (int s = 1; s <= 2; ++s) {
        nds::State<2> x{1.0, 0.0};
        if (s == 1) nds::ImplicitMidpoint(0.1).integrate(ho, 0.0, 1000.0, x);
        else nds::GaussLegendre4(0.1).integrate(ho, 0.0, 1000.0, x);
        REQUIRE_THAT(ho.energy(x), WithinAbs(0.5, 1e-12));
    }
}

TEST_CASE("Double pendulum: canonical equations match H and the Lagrangian form", "[systems][double_pendulum]") {
    const nds::systems::DoublePendulum dp{1.0, 2.0, 1.5, 0.7, 9.81};
    const nds::systems::DoublePendulumLagrangian dl{1.0, 2.0, 1.5, 0.7, 9.81};
    // Hamilton's equations: x' = (dH/dp, -dH/dtheta), checked against a Dual-number gradient of H.
    for (const nds::State<4>& x : {nds::State<4>{0.3, -1.1, 0.7, -0.2}, nds::State<4>{2.0, 0.5, -1.3, 0.9}}) {
        const auto g = nds::gradient<4>([&](const nds::Vec<nds::Dual<double>, 4>& v) { return dp.hamiltonian(v); }, x);
        nds::State<4> dx;
        dp(0.0, x, dx);
        REQUIRE_THAT(dx[0], WithinAbs(g[2], 1e-12));
        REQUIRE_THAT(dx[1], WithinAbs(g[3], 1e-12));
        REQUIRE_THAT(dx[2], WithinAbs(-g[0], 1e-12));
        REQUIRE_THAT(dx[3], WithinAbs(-g[1], 1e-12));
    }
    // Same initial condition in both forms, integrated tightly, must agree (non-chaotic, short).
    nds::State<4> s{0.4, -0.3, 0.2, -0.1};   // (theta, omega)
    nds::State<4> c = dp.to_canonical(s);     // (theta, p)
    REQUIRE_THAT(dl.energy(s), WithinAbs(dp.energy(c), 1e-13));
    nds::SolverOptions o;
    o.rtol = 1e-12; o.atol = 1e-12;
    nds::DormandPrince45(o).integrate(dl, 0.0, 5.0, s);
    nds::DormandPrince45(o).integrate(dp, 0.0, 5.0, c);
    REQUIRE_THAT(s[0], WithinAbs(c[0], 1e-8));
    REQUIRE_THAT(s[1], WithinAbs(c[1], 1e-8));
    const nds::State<4> c2 = dp.to_canonical(s);
    REQUIRE_THAT(c2[2], WithinAbs(c[2], 1e-8));
    REQUIRE_THAT(c2[3], WithinAbs(c[3], 1e-8));
}

TEST_CASE("Double pendulum separability is detected", "[systems][double_pendulum]") {
    static_assert(nds::SeparableHamiltonian<nds::systems::Kepler, 2>);
    static_assert(nds::SeparableHamiltonian<nds::systems::SimplePendulum, 1>);
    static_assert(!nds::SeparableHamiltonian<nds::systems::DoublePendulum, 2>);
    SUCCEED();
}
