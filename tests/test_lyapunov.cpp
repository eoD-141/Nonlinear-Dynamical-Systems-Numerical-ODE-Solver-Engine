#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include <cmath>
#include <vector>

#include "nds/nds.hpp"

using Catch::Matchers::WithinAbs;
using Catch::Matchers::WithinRel;
using namespace nds::chaos;

namespace {
/// x' = A x with constant A (2 x 2).
struct Linear2 {
    double a, b, c, d;
    template <class T>
    void operator()(double, const nds::Vec<T, 2>& x, nds::Vec<T, 2>& dx) const {
        dx[0] = a * x[0] + b * x[1];
        dx[1] = c * x[0] + d * x[1];
    }
};
struct Harmonic {
    template <class T>
    void operator()(double, const nds::Vec<T, 2>& x, nds::Vec<T, 2>& dx) const {
        dx[0] = x[1];
        dx[1] = -x[0];
    }
};
LyapunovOptions quick(double t_total, double t_transient = 0.0) {
    LyapunovOptions o;
    o.t_total = t_total;
    o.t_transient = t_transient;
    return o;
}
} // namespace

TEST_CASE("Linear systems: exponents are the real parts of the eigenvalues", "[lyapunov]") {
    // For constant A, ||exp(A t) w|| grows like exp(Re(lambda) t).
    SECTION("upper triangular, eigenvalues -1 and -3") {
        const auto r = lyapunov_spectrum<2>(Linear2{-1.0, 2.0, 0.0, -3.0}, 0.0, nds::State<2>{1.0, 1.0}, quick(200.0));
        REQUIRE(r.success);
        REQUIRE_THAT(r.exponents[0], WithinAbs(-1.0, 2e-2));
        REQUIRE_THAT(r.exponents[1], WithinAbs(-3.0, 2e-2));
        // the sum is the time average of tr A = -4, exact up to integration error
        REQUIRE_THAT(r.sum, WithinAbs(-4.0, 1e-8));
    }
    SECTION("rotation-scaling, eigenvalues 0.3 +- 2i: both exponents 0.3") {
        const auto r = lyapunov_spectrum<2>(Linear2{0.3, -2.0, 2.0, 0.3}, 0.0, nds::State<2>{1.0, 0.0}, quick(100.0));
        REQUIRE(r.success);
        REQUIRE_THAT(r.exponents[0], WithinAbs(0.3, 1e-8));
        REQUIRE_THAT(r.exponents[1], WithinAbs(0.3, 1e-8));
    }
}

TEST_CASE("Harmonic oscillator: the flow is a rotation, both exponents are zero", "[lyapunov]") {
    const auto r = lyapunov_spectrum<2>(Harmonic{}, 0.0, nds::State<2>{1.0, 0.0}, quick(1000.0));
    REQUIRE_THAT(r.exponents[0], WithinAbs(0.0, 1e-9));
    REQUIRE_THAT(r.exponents[1], WithinAbs(0.0, 1e-9));
}

TEST_CASE("Pendulum (regular orbit): finite-time lambda_1 decays toward zero", "[lyapunov]") {
    // Amplitude-dependent period makes deviations grow linearly (shear), so the finite-time
    // estimate decays roughly like ln(t)/t (Skokos, Lect. Notes Phys. 790, sec. 5.3).
    const nds::systems::SimplePendulum p;
    const auto r1 = max_lyapunov<2>(p, 0.0, nds::State<2>{2.0, 0.0}, quick(100.0));
    const auto r2 = max_lyapunov<2>(p, 0.0, nds::State<2>{2.0, 0.0}, quick(1000.0));
    const auto r3 = max_lyapunov<2>(p, 0.0, nds::State<2>{2.0, 0.0}, quick(10000.0));
    INFO(r1.exponents[0] << " " << r2.exponents[0] << " " << r3.exponents[0]);
    REQUIRE(r1.exponents[0] > 0.0);
    REQUIRE(r2.exponents[0] < r1.exponents[0]);
    REQUIRE(r3.exponents[0] < r2.exponents[0]);
    REQUIRE(r3.exponents[0] < 2e-3);
}

TEST_CASE("Lorenz spectrum matches the published values", "[lyapunov][lorenz]") {
    // Reference: J. C. Sprott, Lyapunov exponent spectrum software page:
    // 0.90563, 0, -14.57219 and Kaplan-Yorke dimension 2.06215 (sigma 10, rho 28, beta 8/3).
    const nds::systems::Lorenz lz;
    const auto r = lyapunov_spectrum<3>(lz, 0.0, nds::State<3>{1.0, 1.0, 1.0}, quick(1.0e4, 100.0));
    REQUIRE(r.success);
    INFO("lambda = " << r.exponents[0] << ", " << r.exponents[1] << ", " << r.exponents[2]);
    INFO("std error = " << r.std_error[0] << ", " << r.std_error[1] << ", " << r.std_error[2]);
    REQUIRE_THAT(r.exponents[0], WithinAbs(0.90563, 5e-3));
    REQUIRE_THAT(r.exponents[1], WithinAbs(0.0, 2e-3));
    REQUIRE_THAT(r.exponents[2], WithinAbs(-14.57219, 5e-3));
    // the batch-means error bars cover the reference values within 3 standard errors
    REQUIRE(std::abs(r.exponents[0] - 0.90563) < 3.0 * r.std_error[0] + 1e-3);
    // tr J = -(sigma + 1 + beta) is constant, so the sum is exact up to integration error
    REQUIRE_THAT(r.sum, WithinAbs(lz.divergence(), 1e-6));
    REQUIRE_THAT(r.kaplan_yorke, WithinAbs(2.06215, 1e-3));
    REQUIRE(r.orthogonality_error < 1e-14);
    REQUIRE(r.renormalizations == 10000);
    REQUIRE(r.jvp_sweeps > 0);
    REQUIRE(r.jvp_sweeps % 3 == 0);   // three tangent sweeps per right-hand-side evaluation
}

TEST_CASE("Largest exponent only agrees with the full spectrum", "[lyapunov][lorenz]") {
    const nds::systems::Lorenz lz;
    const auto r = max_lyapunov<3>(lz, 0.0, nds::State<3>{1.0, 1.0, 1.0}, quick(5.0e3, 100.0));
    REQUIRE(r.k == 1);
    REQUIRE_THAT(r.exponents[0], WithinAbs(0.90563, 1e-2));
}

TEST_CASE("Result does not depend on the renormalization interval", "[lyapunov][lorenz]") {
    const nds::systems::Lorenz lz;
    std::vector<double> l1;
    for (double tau : {0.1, 1.0, 5.0}) {
        auto o = quick(5.0e3, 100.0);
        o.tau = tau;
        const auto r = max_lyapunov<3>(lz, 0.0, nds::State<3>{1.0, 1.0, 1.0}, o);
        REQUIRE(r.success);
        l1.push_back(r.exponents[0]);
    }
    REQUIRE_THAT(l1[0], WithinAbs(l1[1], 1.5e-2));
    REQUIRE_THAT(l1[2], WithinAbs(l1[1], 1.5e-2));
}

TEST_CASE("RK4 path gives the same Lorenz exponent", "[lyapunov][lorenz]") {
    const nds::systems::Lorenz lz;
    auto o = quick(2.0e3, 50.0);
    o.solver = LyapunovSolver::RK4;
    o.h = 0.005;
    const auto r = max_lyapunov<3>(lz, 0.0, nds::State<3>{1.0, 1.0, 1.0}, o);
    REQUIRE_THAT(r.exponents[0], WithinAbs(0.90563, 3e-2));
}

TEST_CASE("Duffing: lambda1 + lambda2 = -delta", "[lyapunov][duffing]") {
    nds::systems::Duffing d;   // benchmark set, gamma = 0.35 (chaotic)
    for (double g : {0.30, 0.35}) {
        d.gamma = g;
        LyapunovOptions o = quick(500.0 * d.period(), 100.0 * d.period());
        o.tau = d.period();
        const auto r = lyapunov_spectrum<2>(d, 0.0, nds::State<2>{1.0, 0.0}, o);
        REQUIRE(r.success);
        REQUIRE_THAT(r.sum, WithinAbs(-d.delta, 1e-9));
    }
}

TEST_CASE("Kaplan-Yorke dimension", "[lyapunov]") {
    REQUIRE_THAT(kaplan_yorke_dimension<3>({0.90563, 0.0, -14.57219}), WithinAbs(2.0 + 0.90563 / 14.57219, 1e-15));
    REQUIRE(kaplan_yorke_dimension<2>({-0.1, -0.2}) == 0.0);
    REQUIRE(kaplan_yorke_dimension<2>({0.1, 0.0}) == 2.0);
}

TEST_CASE("Progress callback can cancel", "[lyapunov]") {
    const nds::systems::Lorenz lz;
    int calls = 0;
    const auto r = max_lyapunov<3>(lz, 0.0, nds::State<3>{1.0, 1.0, 1.0}, quick(1000.0),
                                   [&](double) { return ++calls < 5; });
    REQUIRE(r.cancelled);
    REQUIRE(r.renormalizations == 5);
}

TEST_CASE("Typed-in Lorenz gives bit-identical exponents to the compiled system", "[lyapunov][runtime]") {
    const auto m = nds::expr::Model::compile(nds::expr::find_preset("lorenz")->source);
    const auto o = quick(500.0, 20.0);
    const auto rt = nds::lyapunov(m, {1.0, 1.0, 1.0}, 0.0, true, o);
    const auto ct = lyapunov_spectrum<3>(nds::systems::Lorenz{}, 0.0, nds::State<3>{1.0, 1.0, 1.0}, o);
    REQUIRE(rt.error.empty());
    REQUIRE(rt.exponents.size() == 3);
    for (std::size_t j = 0; j < 3; ++j) REQUIRE(rt.exponents[j] == ct.exponents[j]);
    REQUIRE(rt.stats.f_evals == ct.stats.f_evals);

    const auto r1 = nds::lyapunov(m, {}, 0.0, false, o);
    REQUIRE(r1.exponents.size() == 1);
}
