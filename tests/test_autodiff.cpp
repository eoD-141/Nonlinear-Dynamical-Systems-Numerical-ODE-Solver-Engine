#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include <cmath>

#include "nds/nds.hpp"

using Catch::Matchers::WithinRel;
using Catch::Matchers::WithinAbs;
using nds::Dual;

TEST_CASE("Dual arithmetic follows the derivative rules", "[autodiff]") {
    const Dual<double> x{1.3, 1.0};
    auto f = x * x * x - 2.0 * x + 1.0 / x;              // f' = 3x^2 - 2 - 1/x^2
    REQUIRE_THAT(f.v, WithinRel(1.3 * 1.3 * 1.3 - 2.6 + 1.0 / 1.3, 1e-15));
    REQUIRE_THAT(f.d, WithinRel(3 * 1.69 - 2.0 - 1.0 / 1.69, 1e-14));
}

TEST_CASE("Dual transcendental functions match analytic derivatives", "[autodiff]") {
    const double a = 0.7;
    const Dual<double> x{a, 1.0};
    REQUIRE_THAT(sin(x).d, WithinRel(std::cos(a), 1e-15));
    REQUIRE_THAT(cos(x).d, WithinRel(-std::sin(a), 1e-15));
    REQUIRE_THAT(exp(x).d, WithinRel(std::exp(a), 1e-15));
    REQUIRE_THAT(log(x).d, WithinRel(1.0 / a, 1e-15));
    REQUIRE_THAT(sqrt(x).d, WithinRel(0.5 / std::sqrt(a), 1e-15));
    REQUIRE_THAT(tanh(x).d, WithinRel(1.0 - std::tanh(a) * std::tanh(a), 1e-14));
    REQUIRE_THAT(pow(x, 3.5).d, WithinRel(3.5 * std::pow(a, 2.5), 1e-14));
    REQUIRE_THAT(pow(x, x).d, WithinRel(std::pow(a, a) * (std::log(a) + 1.0), 1e-14));
    // composite: d/dx exp(sin(x^2)) = exp(sin x^2) cos(x^2) 2x
    auto g = exp(sin(x * x));
    REQUIRE_THAT(g.d, WithinRel(std::exp(std::sin(a * a)) * std::cos(a * a) * 2 * a, 1e-14));
}

TEST_CASE("Lorenz Jacobian equals the hand-derived matrix", "[autodiff][jacobian]") {
    nds::systems::Lorenz L;
    const nds::State<3> x{1.5, -2.0, 20.0};
    const auto J = nds::jacobian<3>(L, 0.0, x);
    const double expect[3][3] = {{-L.sigma, L.sigma, 0.0},
                                 {L.rho - x[2], -1.0, -x[0]},
                                 {x[1], x[0], -L.beta}};
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) REQUIRE_THAT(J[i][j], WithinAbs(expect[i][j], 1e-14));
    // trace of J = divergence of the field
    REQUIRE_THAT(J[0][0] + J[1][1] + J[2][2], WithinRel(L.divergence(), 1e-15));
}

TEST_CASE("Van der Pol Jacobian equals the hand-derived matrix", "[autodiff][jacobian]") {
    nds::systems::VanDerPol V{500.0};
    const nds::State<2> x{1.7, -0.3};
    const auto J = nds::jacobian<2>(V, 0.0, x);
    REQUIRE(J[0][0] == 0.0);
    REQUIRE(J[0][1] == 1.0);
    REQUIRE_THAT(J[1][0], WithinRel(-2.0 * V.mu * x[0] * x[1] - 1.0, 1e-15));
    REQUIRE_THAT(J[1][1], WithinRel(V.mu * (1.0 - x[0] * x[0]), 1e-15));
}

TEST_CASE("Dual Jacobian beats central differences on a transcendental map", "[autodiff][jacobian]") {
    auto f = [](double, const auto& s, auto& ds) {
        using std::sin; using std::exp; using std::cos;
        ds[0] = sin(s[0] * s[1]) + exp(s[1]);
        ds[1] = pow(s[0], 3.0) * cos(s[1]);
    };
    const nds::State<2> x{0.9, 0.4};
    const auto J = nds::jacobian<2>(f, 0.0, x);
    const double exact[2][2] = {
        {std::cos(0.36) * 0.4, std::cos(0.36) * 0.9 + std::exp(0.4)},
        {3 * 0.81 * std::cos(0.4), -0.729 * std::sin(0.4)}};
    for (int i = 0; i < 2; ++i)
        for (int j = 0; j < 2; ++j) REQUIRE_THAT(J[i][j], WithinRel(exact[i][j], 1e-14));
}

TEST_CASE("LU solves a pivoting-required system", "[linalg]") {
    nds::Matrix<3> A{{{0.0, 2.0, 1.0}, {1.0, 1.0, 1.0}, {2.0, 1.0, 3.0}}};
    const nds::State<3> xs{1.0, -2.0, 3.0};
    nds::State<3> b{};
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) b[i] += A[i][j] * xs[j];
    const auto lu = nds::linalg::lu_factor(A);
    REQUIRE_FALSE(lu.singular);
    const auto x = nds::linalg::lu_solve(lu, b);
    for (int i = 0; i < 3; ++i) REQUIRE_THAT(x[i], WithinAbs(xs[i], 1e-14));
}
