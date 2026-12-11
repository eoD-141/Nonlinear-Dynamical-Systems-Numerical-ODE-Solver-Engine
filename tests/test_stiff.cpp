#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include <cmath>
#include <cstdio>

#include "nds/nds.hpp"

using Catch::Matchers::WithinAbs;

TEST_CASE("Linear stiff problem: implicit methods are stable at large h", "[stiff]") {
    // y' = -1000 (y - cos t) - sin t, y(0) = 1; exact y = cos t.
    auto f = [](double t, const auto& s, auto& ds) { ds[0] = -1000.0 * (s[0] - std::cos(t)) - std::sin(t); };
    for (double theta : {0.5, 1.0}) {
        nds::State<1> x{1.0};
        const auto s = nds::ThetaMethod(theta, 0.05).integrate(f, 0.0, 5.0, x);   // h*lambda = -50
        REQUIRE(s.success);
        REQUIRE_THAT(x[0], WithinAbs(std::cos(5.0), 5e-3));
    }
}

TEST_CASE("Van der Pol mu = 500: implicit solvers vs DP45", "[stiff][vdp]") {
    nds::systems::VanDerPol vdp{500.0};
    const double T = 1000.0;
    nds::SolverOptions o;
    o.rtol = 1e-6; o.atol = 1e-6;

    nds::State<2> x_cn{2.0, 0.0}, x_be{2.0, 0.0}, x_dp{2.0, 0.0};
    const auto s_cn = nds::CrankNicolsonNewton(o).integrate(vdp, 0.0, T, x_cn);
    const auto s_be = nds::BackwardEulerNewton(o).integrate(vdp, 0.0, T, x_be);
    const auto s_dp = nds::DormandPrince45(o).integrate(vdp, 0.0, T, x_dp);

    std::printf("\nVan der Pol mu=500, T=%g, rtol=atol=1e-6\n%-16s %10s %10s %12s %10s\n", T, "solver", "accepted",
                "rejected", "f_evals", "x(T)");
    std::printf("%-16s %10zu %10zu %12zu %10.5f\n", "Crank-Nicolson", s_cn.accepted, s_cn.rejected, s_cn.f_evals, x_cn[0]);
    std::printf("%-16s %10zu %10zu %12zu %10.5f\n", "Backward Euler", s_be.accepted, s_be.rejected, s_be.f_evals, x_be[0]);
    std::printf("%-16s %10zu %10zu %12zu %10.5f\n", "DP45", s_dp.accepted, s_dp.rejected, s_dp.f_evals, x_dp[0]);

    REQUIRE(s_cn.success);
    REQUIRE(s_be.success);
    REQUIRE(s_dp.success);
    // The explicit method is stability-limited: it needs far more steps on the slow manifold.
    REQUIRE(s_dp.accepted > 10 * s_cn.accepted);
    // All three agree on the state (relaxation oscillation amplitude ~2).
    REQUIRE_THAT(x_cn[0], WithinAbs(x_dp[0], 0.05));
}
