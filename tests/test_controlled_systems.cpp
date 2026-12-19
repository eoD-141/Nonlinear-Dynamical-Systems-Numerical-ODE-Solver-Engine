#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include <cmath>

#include "nds/nds.hpp"

using Catch::Matchers::WithinAbs;
using namespace nds;

TEST_CASE("Controlled models with zero input match the uncontrolled ones", "[control]") {
    SECTION("pendulum: mu = 0, g = l = m = 1 vs SimplePendulum(w0 = 1)") {
        systems::ControlledPendulum cp{1.0, 1.0, 1.0, 0.0};
        systems::SimplePendulum sp{1.0};
        for (double th : {-2.0, 0.3, 1.7, 3.0}) {
            const State<2> x{th, 0.4 - th};
            State<2> a{}, b{};
            cp(0.0, x, Vec<double, 1>{0.0}, a);
            sp(0.0, x, b);
            CHECK(a[0] == b[0]);
            CHECK(a[1] == b[1]);
        }
    }
    SECTION("double pendulum and acrobot vs DoublePendulumLagrangian, bit for bit") {
        systems::ControlledDoublePendulum cdp;
        systems::Acrobot acro;
        systems::DoublePendulumLagrangian dpl;
        for (double s : {0.1, 1.3, -2.2}) {
            const State<4> x{s, 0.7 - s, 0.5 * s, -1.1 + s};
            State<4> a{}, b{}, c{};
            cdp(0.0, x, Vec<double, 2>{0.0, 0.0}, a);
            acro(0.0, x, Vec<double, 1>{0.0}, b);
            dpl(0.0, x, c);
            for (std::size_t i = 0; i < 4; ++i) {
                CHECK(a[i] == c[i]);
                CHECK(b[i] == c[i]);
            }
        }
    }
}

namespace {
/// dE/dt along f(x, u) using a Dual directional derivative of the energy: dE/dt = grad E . f.
template <std::size_t N, class Sys, class En>
double energy_rate(const Sys& sys, const En& energy, const State<N>& x, const State<N>& dx) {
    (void)sys;
    Vec<Dual<double>, N> xd;
    for (std::size_t i = 0; i < N; ++i) xd[i] = Dual<double>(x[i], dx[i]);
    return energy(xd).d;
}
} // namespace

TEST_CASE("Energy balance: dE/dt equals the input power", "[control]") {
    SECTION("pendulum: dE/dt = -mu w^2 + u w") {
        systems::ControlledPendulum p;   // Li & Todorov parameters, mu = 0.01
        for (double th : {0.2, 1.5, 2.9}) {
            const State<2> x{th, 1.3 - th};
            const double u = 0.7 * th - 0.5;
            State<2> dx{};
            p(0.0, x, Vec<double, 1>{u}, dx);
            const double rate = energy_rate<2>(p, [&](const Vec<Dual<double>, 2>& s) { return p.energy(s); }, x, dx);
            CHECK_THAT(rate, WithinAbs(-p.mu * x[1] * x[1] + u * x[1], 1e-13));
        }
    }
    SECTION("double pendulum: dE/dt = tau1 w1 + tau2 (w2 - w1)") {
        systems::ControlledDoublePendulum dp{1.3, 0.8, 1.1, 0.9, 9.81};
        auto E = [&](const Vec<Dual<double>, 4>& x) {
            using std::cos;
            const auto cd = cos(x[0] - x[1]);
            const auto kin = 0.5 * (dp.m1 + dp.m2) * dp.l1 * dp.l1 * x[2] * x[2] +
                             0.5 * dp.m2 * dp.l2 * dp.l2 * x[3] * x[3] + dp.m2 * dp.l1 * dp.l2 * x[2] * x[3] * cd;
            return kin - (dp.m1 + dp.m2) * dp.g * dp.l1 * cos(x[0]) - dp.m2 * dp.g * dp.l2 * cos(x[1]);
        };
        for (double s : {0.3, 1.9, -2.4}) {
            const State<4> x{s, 1.0 - s, 0.8 * s, -0.6 + s};
            CHECK_THAT(E(Vec<Dual<double>, 4>{x[0], x[1], x[2], x[3]}).v, WithinAbs(dp.energy(x), 1e-12));
            const Vec<double, 2> u{2.5 * s, -1.5 + s};
            State<4> dx{};
            dp(0.0, x, u, dx);
            const double rate = energy_rate<4>(dp, E, x, dx);
            CHECK_THAT(rate, WithinAbs(u[0] * x[2] + u[1] * (x[3] - x[2]), 1e-11));
        }
    }
    SECTION("acrobot: dE/dt = tau2 (w2 - w1)") {
        systems::Acrobot ac;
        systems::ControlledDoublePendulum dp;
        const State<4> x{0.4, -0.9, 1.2, 0.3};
        State<4> a{}, b{};
        ac(0.0, x, Vec<double, 1>{3.0}, a);
        dp(0.0, x, Vec<double, 2>{0.0, 3.0}, b);
        for (std::size_t i = 0; i < 4; ++i) CHECK_THAT(a[i], WithinAbs(b[i], 1e-15));
    }
}

TEST_CASE("RK4 zero-order-hold Jacobians match finite differences", "[control]") {
    const double h = 0.01;
    SECTION("pendulum") {
        systems::ControlledPendulum p;
        const State<2> x{2.1, -0.7};
        const Vec<double, 1> u{1.3};
        Mat<2, 2> A{};
        Mat<2, 1> B{};
        const State<2> y = opt::rk4_zoh_jacobian<2, 1>(p, 0.0, x, u, h, A, B);
        const State<2> y2 = opt::rk4_zoh<2, 1>(p, 0.0, x, u, h);
        CHECK(y == y2);
        const double e = 1e-6;
        for (std::size_t j = 0; j < 3; ++j) {
            State<2> xp = x, xm = x;
            Vec<double, 1> up = u, um = u;
            if (j < 2) { xp[j] += e; xm[j] -= e; } else { up[0] += e; um[0] -= e; }
            const State<2> fp = opt::rk4_zoh<2, 1>(p, 0.0, xp, up, h);
            const State<2> fm = opt::rk4_zoh<2, 1>(p, 0.0, xm, um, h);
            for (std::size_t i = 0; i < 2; ++i) {
                const double fd = (fp[i] - fm[i]) / (2 * e);
                const double ad = j < 2 ? A[i][j] : B[i][0];
                CHECK_THAT(ad, WithinAbs(fd, 1e-8));
            }
        }
    }
    SECTION("double pendulum") {
        systems::ControlledDoublePendulum dp;
        const State<4> x{2.5, 3.6, -0.4, 1.1};
        const Vec<double, 2> u{4.0, -2.0};
        Mat<4, 4> A{};
        Mat<4, 2> B{};
        opt::rk4_zoh_jacobian<4, 2>(dp, 0.0, x, u, h, A, B);
        const double e = 1e-6;
        for (std::size_t j = 0; j < 6; ++j) {
            State<4> xp = x, xm = x;
            Vec<double, 2> up = u, um = u;
            if (j < 4) { xp[j] += e; xm[j] -= e; } else { up[j - 4] += e; um[j - 4] -= e; }
            const State<4> fp = opt::rk4_zoh<4, 2>(dp, 0.0, xp, up, h);
            const State<4> fm = opt::rk4_zoh<4, 2>(dp, 0.0, xm, um, h);
            for (std::size_t i = 0; i < 4; ++i) {
                const double fd = (fp[i] - fm[i]) / (2 * e);
                const double ad = j < 4 ? A[i][j] : B[i][j - 4];
                CHECK_THAT(ad, WithinAbs(fd, 1e-8));
            }
        }
    }
}
