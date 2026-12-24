#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include <cmath>

#include "nds/nds.hpp"

using Catch::Matchers::WithinRel;
using namespace nds;
using namespace nds::opt;

namespace {
constexpr double kPi = 3.14159265358979323846;
}

TEST_CASE("Riccati equation, scalar case: closed form", "[dare]") {
    // p = q + a^2 p - a^2 p^2 b^2 / (b^2 p + r)  <=>  b^2 p^2 + (r - a^2 r - q b^2) p - q r = 0
    const double a = 1.2, b = 0.5, q = 2.0, r = 3.0;
    const auto d = solve_dare<1, 1>({{{a}}}, {{{b}}}, {{{q}}}, {{{r}}});
    REQUIRE(d.converged);
    const double c1 = r - a * a * r - q * b * b;
    const double p = (-c1 + std::sqrt(c1 * c1 + 4.0 * b * b * q * r)) / (2.0 * b * b);
    CHECK_THAT(d.P[0][0], WithinRel(p, 1e-11));
    CHECK_THAT(d.K[0][0], WithinRel(-a * b * p / (b * b * p + r), 1e-11));
    CHECK(d.spectral_radius < 1.0);
}

TEST_CASE("Riccati equation: residual and closed-loop stability at upright", "[dare]") {
    SECTION("pendulum") {
        const auto l = local_lqr<2, 1>(systems::ControlledPendulum{}, {kPi, 0.0}, {0.0}, {{{1.0, 0.0}, {0.0, 0.1}}},
                                       {{{0.5}}}, 0.01);
        REQUIRE(l.valid);
        CHECK(l.dare.residual < 1e-10);
        CHECK(l.dare.spectral_radius < 1.0);
        CHECK(linalg::cholesky(l.dare.P).ok);
    }
    SECTION("acrobot (one torque, four states)") {
        Matrix<4> Q{};
        for (std::size_t i = 0; i < 4; ++i) Q[i][i] = i < 2 ? 1.0 : 0.1;
        const auto l = local_lqr<4, 1>(systems::Acrobot{}, {kPi, kPi, 0.0, 0.0}, {0.0}, Q, {{{0.1}}}, 0.01);
        REQUIRE(l.valid);
        CHECK(l.dare.residual < 1e-10);
        CHECK(l.dare.spectral_radius < 1.0);
        CHECK(linalg::cholesky(l.dare.P).ok);
    }
}

TEST_CASE("Riccati equation: bad inputs are reported, not hidden", "[dare]") {
    SECTION("target is not an equilibrium") {
        const auto l = local_lqr<2, 1>(systems::ControlledPendulum{}, {1.0, 0.0}, {0.0}, {{{1.0, 0.0}, {0.0, 0.1}}},
                                       {{{0.5}}}, 0.01);
        CHECK_FALSE(l.valid);
    }
    SECTION("unstable mode that the control cannot reach") {
        const Matrix<2> A{{{1.1, 0.0}, {0.0, 0.5}}};
        const auto d = solve_dare<2, 1>(A, {{{0.0}, {1.0}}}, {{{1.0, 0.0}, {0.0, 1.0}}}, {{{1.0}}});
        CHECK_FALSE(d.converged);
    }
}
