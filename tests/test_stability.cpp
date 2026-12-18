#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include <cmath>
#include <numbers>
#include <vector>

#include "nds/nds.hpp"

using Catch::Matchers::WithinAbs;
using Catch::Matchers::WithinRel;
using nds::EquilibriumType;

namespace {
struct Damped {
    double c;
    template <class T>
    void operator()(double, const nds::Vec<T, 2>& x, nds::Vec<T, 2>& dx) const {
        dx[0] = x[1];
        dx[1] = -x[0] - c * x[1];
    }
};

struct SaddleSys {
    template <class T>
    void operator()(double, const nds::Vec<T, 2>& x, nds::Vec<T, 2>& dx) const {
        dx[0] = x[0];
        dx[1] = -x[1];
    }
};
} // namespace

TEST_CASE("Lorenz equilibria", "[stability]") {
    const nds::systems::Lorenz lz;   // sigma 10, rho 28, beta 8/3
    const double c = std::sqrt(lz.beta * (lz.rho - 1.0));

    const auto o = nds::analyze<3>(lz, nds::State<3>{0.1, -0.1, 0.1});
    REQUIRE(o.point.converged);
    REQUIRE_THAT(nds::linalg::norm2(o.point.x), WithinAbs(0.0, 1e-12));
    REQUIRE(o.stability.type == EquilibriumType::Saddle);
    REQUIRE(o.stability.n_unstable == 1);
    REQUIRE(o.stability.n_stable == 2);

    const auto p = nds::analyze<3>(lz, nds::State<3>{7.0, 9.0, 25.0});
    REQUIRE(p.point.converged);
    REQUIRE_THAT(p.point.x[0], WithinRel(c, 1e-12));
    REQUIRE_THAT(p.point.x[1], WithinRel(c, 1e-12));
    REQUIRE_THAT(p.point.x[2], WithinRel(lz.rho - 1.0, 1e-12));
    // rho = 28 > rho_H = sigma (sigma + beta + 3) / (sigma - beta - 1) ~ 24.74: complex pair with Re > 0
    REQUIRE(p.stability.type == EquilibriumType::SaddleFocus);
    REQUIRE(p.stability.n_unstable == 2);

    // below the Hopf value C+ is a stable focus-type point (all Re < 0, complex pair)
    nds::systems::Lorenz l20;
    l20.rho = 20.0;
    const double c20 = std::sqrt(l20.beta * 19.0);
    const auto q = nds::analyze<3>(l20, nds::State<3>{c20 + 0.5, c20 - 0.5, 18.0});
    REQUIRE(q.point.converged);
    REQUIRE(q.stability.type == EquilibriumType::StableFocus);
}

TEST_CASE("Multi-start finds all three Lorenz equilibria", "[stability]") {
    const nds::systems::Lorenz lz;
    std::vector<nds::State<3>> guesses;
    for (double a : {-10.0, -3.0, 0.5, 3.0, 10.0})
        for (double zz : {1.0, 20.0, 30.0}) guesses.push_back({a, a, zz});
    const auto eq = nds::analyze_all<3>(lz, guesses);
    REQUIRE(eq.size() == 3);
}

TEST_CASE("Van der Pol origin is an unstable node for mu = 500", "[stability]") {
    // J(0) = [[0, 1], [-1, mu]]: trace mu, det 1, tau^2 - 4 Delta > 0 -> unstable node
    const nds::systems::VanDerPol v{500.0};
    const auto a = nds::analyze<2>(v, nds::State<2>{0.01, -0.02});
    REQUIRE(a.point.converged);
    REQUIRE(a.stability.type == EquilibriumType::UnstableNode);
    REQUIRE_THAT(a.stability.trace, WithinAbs(500.0, 1e-12));
    REQUIRE_THAT(a.stability.det, WithinAbs(1.0, 1e-12));
    // mu = 1: tau^2 - 4 Delta < 0 -> unstable focus
    const auto b = nds::analyze<2>(nds::systems::VanDerPol{1.0}, nds::State<2>{0.01, 0.0});
    REQUIRE(b.stability.type == EquilibriumType::UnstableFocus);
}

TEST_CASE("Damped oscillator and saddle in 2-D", "[stability]") {
    REQUIRE(nds::analyze<2>(Damped{0.5}, nds::State<2>{1, 1}).stability.type == EquilibriumType::StableFocus);
    REQUIRE(nds::analyze<2>(Damped{3.0}, nds::State<2>{1, 1}).stability.type == EquilibriumType::StableNode);
    REQUIRE(nds::analyze<2>(Damped{0.0}, nds::State<2>{1, 1}).stability.type == EquilibriumType::NonHyperbolic);

    REQUIRE(nds::analyze<2>(SaddleSys{}, nds::State<2>{0.3, 0.2}).stability.type == EquilibriumType::Saddle);
}

TEST_CASE("Double pendulum equilibria", "[stability][double_pendulum]") {
    const nds::systems::DoublePendulum dp;
    const double pi = std::numbers::pi;
    // hanging: a centre of a Hamiltonian system (eigenvalues +-i w1, +-i w2) -> non-hyperbolic
    const auto down = nds::analyze<4>(dp, nds::State<4>{0.1, -0.1, 0.0, 0.0});
    REQUIRE(down.point.converged);
    REQUIRE(down.stability.type == EquilibriumType::NonHyperbolic);
    REQUIRE(down.stability.n_center == 4);
    // m = l = 1: linearization M0 theta'' = -K theta with M0 = [[2, 1], [1, 1]], K = diag(2g, g) gives
    // det(K - w^2 M0) = w^4 - 4 g w^2 + 2 g^2 = 0, i.e. w^2 = g (2 -+ sqrt 2) (hand derivation).
    const double w_lo = std::sqrt(dp.g * (2.0 - std::sqrt(2.0))), w_hi = std::sqrt(dp.g * (2.0 + std::sqrt(2.0)));
    std::size_t n_lo = 0, n_hi = 0;
    for (const auto& l : down.stability.eig.values) {
        if (std::abs(std::abs(l.imag()) - w_lo) < 1e-12) ++n_lo;
        if (std::abs(std::abs(l.imag()) - w_hi) < 1e-12) ++n_hi;
    }
    REQUIRE(n_lo == 2);
    REQUIRE(n_hi == 2);
    // both rods up: two real pairs +-lambda -> saddle with a 2-D unstable subspace
    const auto up = nds::analyze<4>(dp, nds::State<4>{pi - 0.05, pi + 0.05, 0.0, 0.0});
    REQUIRE(up.point.converged);
    REQUIRE_THAT(up.point.x[0], WithinAbs(pi, 1e-10));
    REQUIRE(up.stability.type == EquilibriumType::Saddle);
    REQUIRE(up.stability.n_unstable == 2);
    // mixed (0, pi) and (pi, 0): one real +-lambda pair and one centre pair -> non-hyperbolic,
    // but the eigenvalue with Re > 0 makes it unstable (linearized instability theorem)
    const auto mixed = nds::analyze<4>(dp, nds::State<4>{0.02, pi - 0.03, 0.0, 0.0});
    REQUIRE(mixed.point.converged);
    REQUIRE(mixed.stability.type == EquilibriumType::NonHyperbolicUnstable);
    REQUIRE(mixed.stability.n_unstable == 1);
}
