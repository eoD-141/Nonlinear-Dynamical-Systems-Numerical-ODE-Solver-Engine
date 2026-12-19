#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include <cmath>
#include <vector>

#include "nds/nds.hpp"

using Catch::Matchers::WithinAbs;
using Catch::Matchers::WithinRel;
using namespace nds;
using namespace nds::opt;

namespace {
constexpr double kPi = 3.14159265358979323846;

/// Double integrator p' = v, v' = u.
struct DoubleIntegrator {
    template <class T>
    void operator()(double, const Vec<T, 2>& x, const Vec<T, 1>& u, Vec<T, 2>& dx) const {
        dx[0] = x[1];
        dx[1] = u[0];
    }
};

QuadraticCost<2, 1> pendulum_cost(double h) {
    QuadraticCost<2, 1> c;
    c.h = h;
    c.R[0][0] = 1e-5;                         // Li & Todorov (2004), Eq. 35: r = 1e-5
    c.Qf = {{{1.0, 0.0}, {0.0, 1.0}}};        // 1/2 (x1(T)^2 + x2(T)^2)
    c.x_target = {kPi, 0.0};                  // upright, in the downward-angle convention
    return c;
}
} // namespace

TEST_CASE("Nested duals give exact cost gradients and Hessians", "[ilqr][cost]") {
    const double h = 0.1;
    QuadraticCost<2, 1> q;
    q.h = h;
    q.Q = {{{2.0, 0.3}, {0.3, 1.0}}};
    q.R[0][0] = 0.5;
    q.Qf = {{{4.0, -1.0}, {-1.0, 3.0}}};
    q.x_target = {0.4, -0.2};
    q.u_target = {0.1};
    auto lq = [&](double, const auto& x, const auto& u) {
        const auto d0 = x[0] - 0.4, d1 = x[1] + 0.2, du = u[0] - 0.1;
        return 0.5 * (2.0 * d0 * d0 + 2.0 * 0.3 * d0 * d1 + 1.0 * d1 * d1) + 0.5 * 0.5 * du * du;
    };
    auto pq = [&](const auto& x) {
        const auto d0 = x[0] - 0.4, d1 = x[1] + 0.2;
        return 0.5 * (4.0 * d0 * d0 - 2.0 * d0 * d1 + 3.0 * d1 * d1);
    };
    const auto g = make_general_cost<2, 1>(lq, pq, h);
    const State<2> x{1.3, -0.8};
    const Vec<double, 1> u{0.9};
    RunningDerivs<2, 1> a, b;
    q.running_derivs(0, 0.0, x, u, a);
    g.running_derivs(0, 0.0, x, u, b);
    CHECK_THAT(b.l, WithinAbs(a.l, 1e-14));
    for (std::size_t i = 0; i < 2; ++i) {
        CHECK_THAT(b.lx[i], WithinAbs(a.lx[i], 1e-14));
        CHECK_THAT(b.lux[0][i], WithinAbs(a.lux[0][i], 1e-14));
        for (std::size_t j = 0; j < 2; ++j) CHECK_THAT(b.lxx[i][j], WithinAbs(a.lxx[i][j], 1e-14));
    }
    CHECK_THAT(b.lu[0], WithinAbs(a.lu[0], 1e-14));
    CHECK_THAT(b.luu[0][0], WithinAbs(a.luu[0][0], 1e-14));
    TerminalDerivs<2> ta, tb;
    q.terminal_derivs(x, ta);
    g.terminal_derivs(x, tb);
    CHECK_THAT(tb.phi, WithinAbs(ta.phi, 1e-14));
    for (std::size_t i = 0; i < 2; ++i) {
        CHECK_THAT(tb.px[i], WithinAbs(ta.px[i], 1e-14));
        for (std::size_t j = 0; j < 2; ++j) CHECK_THAT(tb.pxx[i][j], WithinAbs(ta.pxx[i][j], 1e-14));
    }

    SECTION("non-quadratic: l = x0 u^2 + sin(x1), phi = 1 - cos(x0 - pi)") {
        auto ln = [](double, const auto& xx, const auto& uu) { using std::sin; return xx[0] * uu[0] * uu[0] + sin(xx[1]); };
        auto pn = [](const auto& xx) { using std::cos; return 1.0 - cos(xx[0] - kPi); };
        const auto c = make_general_cost<2, 1>(ln, pn, 1.0);
        RunningDerivs<2, 1> d;
        c.running_derivs(0, 0.0, x, u, d);
        CHECK_THAT(d.lx[0], WithinAbs(u[0] * u[0], 1e-14));
        CHECK_THAT(d.lx[1], WithinAbs(std::cos(x[1]), 1e-14));
        CHECK_THAT(d.lu[0], WithinAbs(2.0 * x[0] * u[0], 1e-14));
        CHECK_THAT(d.luu[0][0], WithinAbs(2.0 * x[0], 1e-14));
        CHECK_THAT(d.lux[0][0], WithinAbs(2.0 * u[0], 1e-14));
        CHECK_THAT(d.lux[0][1], WithinAbs(0.0, 1e-14));
        CHECK_THAT(d.lxx[1][1], WithinAbs(-std::sin(x[1]), 1e-14));
        CHECK_THAT(d.lxx[0][1], WithinAbs(0.0, 1e-14));
        TerminalDerivs<2> t;
        c.terminal_derivs(x, t);
        CHECK_THAT(t.px[0], WithinAbs(std::sin(x[0] - kPi), 1e-14));
        CHECK_THAT(t.pxx[0][0], WithinAbs(std::cos(x[0] - kPi), 1e-14));
    }
}

TEST_CASE("Adjoint gradient of J matches central differences", "[ilqr]") {
    systems::ControlledPendulum p;
    const double h = 0.02;
    const std::size_t K = 60;
    auto cost = pendulum_cost(h);
    cost.Q = {{{0.3, 0.0}, {0.0, 0.1}}};
    std::vector<Vec<double, 1>> u(K);
    for (std::size_t k = 0; k < K; ++k) u[k] = {2.0 * std::sin(0.1 * static_cast<double>(k))};
    const State<2> x0{0.2, 0.0};
    const auto g = cost_gradient<2, 1>(p, cost, x0, u, 0.0, h);
    const double e = 1e-6;
    for (std::size_t k : {std::size_t{0}, std::size_t{17}, std::size_t{42}, K - 1}) {
        auto up = u, um = u;
        up[k][0] += e;
        um[k][0] -= e;
        const double fd = (total_cost<2, 1>(p, cost, x0, up, 0.0, h) - total_cost<2, 1>(p, cost, x0, um, 0.0, h)) / (2 * e);
        CHECK_THAT(g[k][0], WithinAbs(fd, 1e-8 * std::max(1.0, std::abs(fd))));
    }
}

TEST_CASE("Linear dynamics, quadratic cost: one iLQR step is the exact optimum", "[ilqr]") {
    // For linear F and quadratic J the local model is exact, so one iteration with
    // alpha = 1 and mu = 0 reaches the optimum. Reference: the dense quadratic in
    // U = (u_0 ... u_{K-1}) solved with LU.
    constexpr std::size_t K = 50;
    const double h = 0.05;
    DoubleIntegrator f;
    QuadraticCost<2, 1> c;
    c.h = h;
    c.Q = {{{1.0, 0.0}, {0.0, 0.2}}};
    c.R[0][0] = 0.1;
    c.Qf = {{{50.0, 0.0}, {0.0, 10.0}}};
    c.x_target = {1.0, 0.0};
    const State<2> x0{-0.5, 0.3};

    // RK4 of a linear system is linear: x_{k+1} = Ad x_k + Bd u_k (exact Jacobians at any point)
    Mat<2, 2> Ad{};
    Mat<2, 1> Bd{};
    rk4_zoh_jacobian<2, 1>(f, 0.0, State<2>{}, Vec<double, 1>{0.0}, h, Ad, Bd);
    // x_k = Phi_k x0 + sum_{j<k} G_{k,j} u_j, with Phi_k = Ad^k and G_{k,j} = Ad^{k-1-j} Bd
    std::vector<Mat<2, 2>> P(K + 1);
    P[0] = {{{1.0, 0.0}, {0.0, 1.0}}};
    for (std::size_t k = 1; k <= K; ++k) P[k] = linalg::matmul(Ad, P[k - 1]);
    auto G = [&](std::size_t k, std::size_t j) { return linalg::matmul(P[k - 1 - j], Bd); };   // 2 x 1
    Matrix<K> H{};
    State<K> rhs{};
    auto add_state_term = [&](std::size_t k, const Mat<2, 2>& W) {
        // + 1/2 (x_k - x*)^T W (x_k - x*)
        const State<2> fx = linalg::matvec(P[k], x0);
        const State<2> r0{fx[0] - c.x_target[0], fx[1] - c.x_target[1]};
        for (std::size_t i = 0; i < k; ++i) {
            const auto Gi = G(k, i);
            const State<2> gi{Gi[0][0], Gi[1][0]};
            const State<2> Wgi = linalg::matvec(W, gi);
            rhs[i] -= Wgi[0] * r0[0] + Wgi[1] * r0[1];
            for (std::size_t j = 0; j < k; ++j) {
                const auto Gj = G(k, j);
                H[i][j] += Wgi[0] * Gj[0][0] + Wgi[1] * Gj[1][0];
            }
        }
    };
    Mat<2, 2> hQ = c.Q;
    for (auto& row : hQ)
        for (auto& v : row) v *= h;
    for (std::size_t k = 0; k < K; ++k) {
        add_state_term(k, hQ);
        H[k][k] += h * c.R[0][0];
    }
    add_state_term(K, c.Qf);
    const auto lu = linalg::lu_factor(H);
    REQUIRE_FALSE(lu.singular);
    const State<K> U = linalg::lu_solve(lu, rhs);

    std::vector<Vec<double, 1>> u0(K, Vec<double, 1>{0.0});
    IlqrOptions opt;
    const auto res = ilqr<2, 1>(f, c, x0, u0, h, {}, opt);
    REQUIRE(res.success);
    REQUIRE(res.history.size() >= 1);
    CHECK(res.history[0].alpha == 1.0);
    CHECK(res.history[0].mu == 0.0);
    CHECK_THAT(res.history[0].z, WithinAbs(1.0, 1e-8));   // actual = expected reduction
    CHECK(res.iterations <= 2);
    for (std::size_t k = 0; k < K; ++k) CHECK_THAT(res.u[k][0], WithinAbs(U[k], 1e-10));
}

TEST_CASE("Regularisation: an indefinite Q_uu triggers mu increase and recovers", "[ilqr]") {
    // l = -cos(u) has l_uu = cos(u) = -1 at u = pi, so Q_uu < 0 there.
    DoubleIntegrator f;
    const double h = 0.1;
    auto l = [](double, const auto& x, const auto& u) { using std::cos; return 0.01 * x[0] * x[0] - cos(u[0]); };
    auto phi = [](const auto& x) { return 0.5 * x[0] * x[0]; };
    const auto c = make_general_cost<2, 1>(l, phi, h);
    std::vector<Vec<double, 1>> u0(20, Vec<double, 1>{kPi - 0.1});
    const auto res = ilqr<2, 1>(f, c, State<2>{0.0, 0.0}, u0, h);
    REQUIRE_FALSE(res.history.empty());
    CHECK(res.history[0].backward_restarts > 0);
    CHECK(res.history[0].mu > 0.0);
    CHECK(res.cost < res.initial_cost);
    for (std::size_t i = 1; i < res.history.size(); ++i) CHECK(res.history[i].cost <= res.history[i - 1].cost);
}

TEST_CASE("Pendulum swing-up (Li & Todorov 2004 parameters)", "[ilqr][swingup]") {
    systems::ControlledPendulum p;
    const double h = 0.01;
    const std::size_t K = 400;   // T = 4 s
    const auto cost = pendulum_cost(h);
    const State<2> x0{0.0, 0.0};
    std::vector<Vec<double, 1>> u0(K, Vec<double, 1>{0.0});

    SECTION("unlimited torque") {
        const auto res = ilqr<2, 1>(p, cost, x0, u0, h);
        REQUIRE(res.success);
        const State<2>& xK = res.x.back();
        CHECK(std::abs(xK[0] - kPi) < 1e-2);
        CHECK(std::abs(xK[1]) < 1e-2);
        for (std::size_t i = 1; i < res.history.size(); ++i) CHECK(res.history[i].cost <= res.history[i - 1].cost);
    }
    SECTION("|u| <= 2 N m, box QP, T = 6 s") {
        // With T = 4 s, iLQR from u = 0 stops in a local minimum short of upright (see swing_up).
        ControlLimits<1> lim({-2.0}, {2.0});
        const auto res = ilqr<2, 1>(p, cost, x0, std::vector<Vec<double, 1>>(600, Vec<double, 1>{0.0}), h, lim);
        REQUIRE(res.success);
        const State<2>& xK = res.x.back();
        CHECK(std::abs(std::abs(xK[0]) - kPi) < 2e-2);
        CHECK(std::abs(xK[1]) < 2e-2);
        for (const auto& uk : res.u) CHECK(std::abs(uk[0]) <= 2.0);
    }
}

TEST_CASE("Double pendulum swing-up, both joints actuated", "[ilqr][swingup]") {
    systems::ControlledDoublePendulum dp;
    const double h = 0.01;
    const std::size_t K = 500;
    QuadraticCost<4, 2> c;
    c.h = h;
    c.R = {{{1e-3, 0.0}, {0.0, 1e-3}}};
    c.Qf = {{{100.0, 0, 0, 0}, {0, 100.0, 0, 0}, {0, 0, 10.0, 0}, {0, 0, 0, 10.0}}};
    c.x_target = {kPi, kPi, 0.0, 0.0};
    std::vector<Vec<double, 2>> u0(K, Vec<double, 2>{0.0, 0.0});
    ControlLimits<2> lim({-20.0, -20.0}, {20.0, 20.0});
    IlqrOptions opt;
    opt.max_iter = 1000;
    const auto res = ilqr<4, 2>(dp, c, State<4>{0.0, 0.0, 0.0, 0.0}, u0, h, lim, opt);
    REQUIRE(res.success);
    const State<4>& xK = res.x.back();
    // either direction of swing reaches an upright configuration (angles = pi mod 2 pi)
    auto wrapped = [](double a) { return std::remainder(a - kPi, 2.0 * kPi); };
    CHECK(std::abs(wrapped(xK[0])) < 5e-2);
    CHECK(std::abs(wrapped(xK[1])) < 5e-2);
    CHECK(std::abs(xK[2]) < 0.2);
    CHECK(std::abs(xK[3]) < 0.2);
    for (const auto& uk : res.u) {
        CHECK(std::abs(uk[0]) <= 20.0);
        CHECK(std::abs(uk[1]) <= 20.0);
    }
}
