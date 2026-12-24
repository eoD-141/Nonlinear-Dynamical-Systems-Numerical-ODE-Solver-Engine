#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <type_traits>
#include <vector>

#include "nds/nds.hpp"

using Catch::Matchers::WithinAbs;
using Catch::Matchers::WithinRel;
using namespace nds;
using namespace nds::opt;

namespace {
constexpr double kPi = 3.14159265358979323846;
constexpr double kH = 0.01;
constexpr double kInf = std::numeric_limits<double>::infinity();
using PendP = systems::PendulumMassBias;
using Est = Estimator<2, 1, 2, PendP>;
using Opt = EstimatorOptions<2, 2>;
using Model = FixedParameters<2, 1, 2, PendP>;
using Cost21 = QuadraticCost<2, 1>;

/// Filter settings of the benchmark, estimating the mass and / or the bias.
Opt options(bool mass, bool bias) {
    Opt o;
    o.p0 = {1.0, 0.0};
    o.p_sd = {mass ? 0.2 : 0.0, bias ? 0.3 : 0.0};
    o.p_rate = {mass ? 0.01 : 0.0, bias ? 0.02 : 0.0};
    o.p_min = {0.5, -1.0};
    o.p_max = {2.0, 1.0};
    o.x_rate = {1e-4, 1e-3};
    o.y_sd = {0.002, 0.02};
    o.x_sd = o.y_sd;
    return o;
}

/// x' = A x + [0; 1] (u + p): linear in the state and the parameter.
struct LinearWithBias {
    template <class T>
    void operator()(double, const Vec<T, 2>& x, const Vec<T, 1>& u, const Vec<T, 1>& p, Vec<T, 2>& dx) const {
        dx[0] = x[1];
        dx[1] = -2.0 * x[0] - 0.3 * x[1] + u[0] + p[0];
    }
};

template <std::size_t K>
bool positive_semidefinite(const Matrix<K>& C) {
    for (std::size_t i = 0; i < K; ++i)
        for (std::size_t j = 0; j < K; ++j)
            if (C[i][j] != C[j][i]) return false;
    double scale = 0.0;
    for (std::size_t i = 0; i < K; ++i) scale = std::max(scale, C[i][i]);
    for (const auto& l : eigenvalues<K>(C).values)
        if (l.real() < -1e-12 * scale) return false;
    return true;
}

/// The adaptive loop of the benchmark: filter, model and target control follow the estimates.
struct Loop {
    Model model;
    Cost21 cost;
    LocalLqr<2, 1> lqr;
    explicit Loop(const Vec<double, 2>& p) { set(p); }
    void set(const Vec<double, 2>& p) {
        model.p = p;
        cost.h = kH;
        cost.Q = {{{1.0, 0.0}, {0.0, 0.1}}};
        cost.R[0][0] = 0.5;
        cost.x_target = {kPi, 0.0};
        cost.u_target = {-p[1]};
        lqr = local_lqr<2, 1>(model, cost.x_target, cost.u_target, cost.Q, cost.R, kH);
        cost.Qf = lqr.dare.P;
    }
};
ClosedLoopResult<2, 1> closed_loop(const Vec<double, 2>& truth, Est& est, bool adapt, std::size_t steps, const State<2>& noise,
                                   std::uint64_t seed, const std::vector<Kick<2>>& kicks = {}) {
    Loop loop({1.0, 0.0});
    MpcOptions mo;
    mo.horizon = 500;
    MpcController<2, 1, Model, Cost21> mpc(loop.model, loop.cost, kH, ControlLimits<1>({-2.0}, {2.0}), mo, loop.lqr);
    mpc.reset(0.0, {0.0, 0.0});
    NoisySensor<2> sensor(noise, seed);
    Vec<double, 1> u{};
    return simulate_closed_loop<2, 1>(
        Model{{}, truth},
        [&](std::size_t, double t, const State<2>& x) {
            est.update(t, sensor(x), u);
            if (adapt) {
                loop.set(est.p());
                mpc.set_problem(loop.model, loop.cost, loop.lqr);
            }
            u = mpc.step(t, est.x());
            return u;
        },
        State<2>{}, 0.0, kH, steps, kicks);
}
} // namespace

TEST_CASE("EKF on a linear system reaches the steady Kalman covariance of the dual Riccati equation", "[estimator]") {
    // Duality of regulation and estimation: Rawlings, Mayne & Diehl, 2nd ed., Table 4.2.
    // The covariance before a measurement solves the DARE with (A', C', Q, R).
    EstimatorOptions<2, 1> o;
    o.p_sd = {1e3};   // cap far away
    o.p_rate = {0.5};
    o.x_rate = {0.1, 0.4};
    o.x_sd = {1.0, 1.0};
    o.y_sd = {0.05, 0.2};
    o.gate = kInf;
    Estimator<2, 1, 1, LinearWithBias> est({}, kH, o);
    for (int k = 0; k < 20000; ++k) est.update(k * kH, {0.0, 0.0}, {0.0});

    Mat<3, 3> A{};
    Mat<3, 1> B{};
    const auto aug = [](double, const auto& z, const auto& u, auto& dz) {
        dz[0] = z[1];
        dz[1] = -2.0 * z[0] - 0.3 * z[1] + u[0] + z[2];
        dz[2] = 0.0 * z[2];
    };
    rk4_zoh_jacobian<3, 1>(aug, 0.0, {0.0, 0.0, 0.0}, {0.0}, kH, A, B);
    Matrix<3> At{}, Q{};
    for (std::size_t i = 0; i < 3; ++i)
        for (std::size_t j = 0; j < 3; ++j) At[i][j] = A[j][i];
    Q[0][0] = kH * 0.01; Q[1][1] = kH * 0.16; Q[2][2] = kH * 0.25;
    const Mat<3, 2> Ct{{{1.0, 0.0}, {0.0, 1.0}, {0.0, 0.0}}};
    const Matrix<2> R{{{0.0025, 0.0}, {0.0, 0.04}}};
    const auto d = solve_dare<3, 2>(At, Ct, Q, R);
    REQUIRE(d.converged);

    // Joint measurement update of d.P: C+ = P - P C' (C P C' + R)^-1 C P. The filter works sensor by sensor.
    Matrix<2> S = R;
    for (std::size_t i = 0; i < 2; ++i)
        for (std::size_t j = 0; j < 2; ++j) S[i][j] += d.P[i][j];
    const auto ch = linalg::cholesky(S);
    for (std::size_t j = 0; j < 3; ++j) {
        const auto s = linalg::chol_solve(ch, {d.P[0][j], d.P[1][j]});
        for (std::size_t i = 0; i < 3; ++i) {
            const double expected = d.P[i][j] - d.P[i][0] * s[0] - d.P[i][1] * s[1];
            CHECK_THAT(est.covariance()[i][j], WithinAbs(expected, 1e-9 * d.P[2][2]));
        }
    }
}

TEST_CASE("Sensor-by-sensor correction equals the joint one, NIS included", "[estimator]") {
    Opt o = options(true, true);
    o.gate = kInf;
    Est est({}, kH, o);
    est.reset({0.3, -0.2});
    // correlate everything first
    for (int k = 0; k < 40; ++k) est.update(k * kH, est.x(), {k < 25 ? 2.0 : -1.0});
    Est before = est;
    est.update(0.40, {0.5, 0.1}, {1.0});

    // Joint update from the prediction, which a filter without sensors produces.
    const Matrix<4> C0 = before.covariance();
    const auto z0x = before.x();
    const auto z0p = before.p();
    const auto aug = [](double t, const auto& z, const auto& u, auto& dz) {
        using T = std::decay_t<decltype(z[0])>;
        Vec<T, 2> dx;
        PendP{}(t, Vec<T, 2>{z[0], z[1]}, u, Vec<T, 2>{z[2], z[3]}, dx);
        dz = {dx[0], dx[1], T(0.0), T(0.0)};
    };
    Mat<4, 4> A{};
    Mat<4, 1> B{};
    const State<4> z = rk4_zoh_jacobian<4, 1>(aug, 0.39, {z0x[0], z0x[1], z0p[0], z0p[1]}, {1.0}, kH, A, B);
    // The parameters are constant in the model: their rows of the Jacobian are exactly (0, I).
    CHECK(A[2] == std::array<double, 4>{0.0, 0.0, 1.0, 0.0});
    CHECK(A[3] == std::array<double, 4>{0.0, 0.0, 0.0, 1.0});
    // The mass column against central differences.
    const double e = 1e-5;
    const auto zp = rk4_zoh<4, 1>(aug, 0.39, State<4>{z0x[0], z0x[1], z0p[0] + e, z0p[1]}, Vec<double, 1>{1.0}, kH);
    const auto zm = rk4_zoh<4, 1>(aug, 0.39, State<4>{z0x[0], z0x[1], z0p[0] - e, z0p[1]}, Vec<double, 1>{1.0}, kH);
    for (std::size_t i = 0; i < 4; ++i) CHECK_THAT(A[i][2], WithinAbs((zp[i] - zm[i]) / (2.0 * e), 1e-9));

    Matrix<4> C{};
    const auto AC = linalg::matmul(A, C0);
    for (std::size_t i = 0; i < 4; ++i)
        for (std::size_t j = 0; j < 4; ++j)
            for (std::size_t k = 0; k < 4; ++k) C[i][j] += AC[i][k] * A[j][k];
    for (std::size_t i = 0; i < 2; ++i) {
        C[i][i] += kH * o.x_rate[i] * o.x_rate[i];
        C[2 + i][2 + i] += kH * o.p_rate[i] * o.p_rate[i];
    }
    Matrix<2> S{};
    for (std::size_t i = 0; i < 2; ++i) {
        for (std::size_t j = 0; j < 2; ++j) S[i][j] = C[i][j];
        S[i][i] += o.y_sd[i] * o.y_sd[i];
    }
    const State<2> innov{0.5 - z[0], 0.1 - z[1]};
    const auto ch = linalg::cholesky(S);
    const auto w = linalg::chol_solve(ch, innov);
    CHECK_THAT(est.nis(), WithinRel(innov[0] * w[0] + innov[1] * w[1], 1e-9));
    const auto x1 = est.x();
    const auto p1 = est.p();
    const State<4> got{x1[0], x1[1], p1[0], p1[1]};
    for (std::size_t i = 0; i < 4; ++i) {
        const double joint = z[i] + C[i][0] * w[0] + C[i][1] * w[1];
        const double clamped = i < 2 ? joint : std::clamp(joint, o.p_min[i - 2], o.p_max[i - 2]);
        CHECK_THAT(got[i], WithinAbs(clamped, 1e-10));
    }
}

TEST_CASE("Covariance stays symmetric and positive semidefinite over 1e5 steps", "[estimator]") {
    Est est({}, kH, options(true, true));
    const Model plant{{}, {1.1, 0.2}};
    NoisySensor<2> sensor({0.002, 0.02}, 3);
    State<2> x{};
    Vec<double, 1> u{};
    bool ok = true;
    for (int k = 0; k < 100000; ++k) {
        est.update(k * kH, sensor(x), u);
        if (k % 500 == 0) ok = ok && positive_semidefinite(est.covariance());
        // rocking about the bottom, with a pause of zero torque in every second minute
        u = {(k / 6000) % 2 ? 0.0 : 1.5 * std::sin(0.013 * k)};
        x = rk4_zoh<2, 1>(plant, k * kH, x, u, kH);
    }
    CHECK(ok);
    CHECK(positive_semidefinite(est.covariance()));
    CHECK(est.p_sd(0) <= 0.2 * (1.0 + 1e-12));
}

TEST_CASE("Mass and bias are recovered from noise-free motion", "[estimator]") {
    Opt o = options(true, true);
    o.p_rate = {0.0, 0.0};
    o.x_rate = {0.0, 0.0};
    Est est({}, kH, o);
    const Model plant{{}, {1.1, 0.2}};
    State<2> x{};
    Vec<double, 1> u{};
    for (int k = 0; k <= 1000; ++k) {
        est.update(k * kH, x, u);
        u = {(k / 80) % 2 ? -2.0 : 2.0};
        x = rk4_zoh<2, 1>(plant, k * kH, x, u, kH);
    }
    CHECK_THAT(est.p()[0], WithinAbs(1.1, 1e-3));
    CHECK_THAT(est.p()[1], WithinAbs(0.2, 1e-3));
}

TEST_CASE("The mass is invisible while the pendulum balances without torque", "[estimator]") {
    Est est({}, kH, options(true, false));
    est.reset({kPi, 0.0});
    for (int k = 0; k < 100000; ++k) est.update(k * kH, {kPi, 0.0}, {0.0});
    CHECK_THAT(est.p()[0], WithinAbs(1.0, 1e-9));
    CHECK_THAT(est.p_sd(0), WithinRel(0.2, 1e-9));   // at the cap, not beyond: uncapped it would be 0.37
}

TEST_CASE("Filter is consistent on a nominal plant", "[estimator]") {
    // The normalised innovation squared is chi-square with 2 degrees of freedom: mean 2, variance 4.
    // 4000 nearly independent values: the mean has standard deviation sqrt(4 / 4000) = 0.032.
    Est est({}, kH, options(true, true));
    const Model plant{{}, {1.0, 0.0}};
    NoisySensor<2> sensor({0.002, 0.02}, 11);
    State<2> x{};
    Vec<double, 1> u{};
    double sum = 0.0;
    for (int k = 0; k < 4000; ++k) {
        est.update(k * kH, sensor(x), u);
        sum += est.nis();
        u = {(k / 90) % 2 ? -2.0 : 2.0};
        x = rk4_zoh<2, 1>(plant, k * kH, x, u, kH);
    }
    CHECK_THAT(sum / 4000.0, WithinAbs(2.0, 0.16));   // 5 standard deviations
    CHECK(est.jumps() == 0);
}

TEST_CASE("The gate keeps a kick out of the parameters", "[estimator]") {
    Est est({}, kH, options(true, true));
    const Model plant{{}, {1.0, 0.0}};
    State<2> x{};
    Vec<double, 1> u{2.0};
    for (int k = 0; k < 50; ++k) {
        est.update(k * kH, x, u);
        x = rk4_zoh<2, 1>(plant, k * kH, x, u, kH);
    }
    const auto p = est.p();
    x[1] += 1.5;
    est.update(0.5, x, u);
    CHECK(est.jumped());
    CHECK(est.jumps() == 1);
    CHECK(est.nis() > 30.0);
    CHECK(est.p() == p);
    CHECK_THAT(est.x()[1], WithinAbs(x[1], 1e-3));   // the state follows at once
}

TEST_CASE("Estimates never leave their bounds, unmeasured states are ignored", "[estimator]") {
    Opt o = options(true, false);
    o.p_max = {1.05, 1.0};
    o.measured = {true, false};
    Est est({}, kH, o);
    const Model plant{{}, {1.4, 0.0}};
    State<2> x{};
    Vec<double, 1> u{};
    for (int k = 0; k < 500; ++k) {
        est.update(k * kH, {x[0], std::numeric_limits<double>::quiet_NaN()}, u);
        REQUIRE(est.p()[0] >= 0.5);
        REQUIRE(est.p()[0] <= 1.05);
        u = {(k / 80) % 2 ? -2.0 : 2.0};
        x = rk4_zoh<2, 1>(plant, k * kH, x, u, kH);
    }
    CHECK(est.p()[0] == 1.05);   // pushed against the bound by a plant beyond it
    CHECK(std::isfinite(est.x()[1]));
}

TEST_CASE("Adaptive MPC removes the steady error of a torque bias", "[estimator][mpc]") {
    // Without estimation the error is about d / (|K1| - m g l) = 0.2 / (19.40 - 9.8) = 0.0208 rad.
    const Vec<double, 2> truth{1.0, 0.2};
    Est off({}, kH, options(false, false));
    Est on({}, kH, options(false, true));
    // 0.02 rad/s and 0.002 rad are the filter's assumption; the sensors here are exact
    const auto r = closed_loop(truth, on, true, 2000, {0.0, 0.0}, 1);
    REQUIRE(r.ok);
    CHECK_THAT(r.x.back()[0], WithinAbs(kPi, 1e-4));
    CHECK_THAT(on.p()[1], WithinAbs(0.2, 1e-3));

    // nominal MPC on the exact state, started upright
    Loop loop({1.0, 0.0});
    MpcOptions mo;
    mo.horizon = 200;
    MpcController<2, 1, Model, Cost21> mpc(loop.model, loop.cost, kH, ControlLimits<1>({-2.0}, {2.0}), mo, loop.lqr);
    mpc.reset(0.0, {kPi, 0.0});
    const auto s = simulate_closed_loop<2, 1>(
        Model{{}, truth}, [&](std::size_t, double t, const State<2>& x) { return mpc.step(t, x); }, State<2>{kPi, 0.0}, 0.0, kH, 1000);
    CHECK_THAT(s.x.back()[0] - kPi, WithinAbs(0.0208, 2e-4));
}

TEST_CASE("Adaptive MPC swings up a 10 % heavier pendulum at the first attempt", "[estimator][mpc][swingup]") {
    Est est({}, kH, options(true, false));
    const auto r = closed_loop({1.1, 0.0}, est, true, 1000, {0.002, 0.02}, 1);
    REQUIRE(r.ok);
    for (std::size_t k = 750; k < r.x.size(); ++k) {   // v0.6 needs 11.1 s
        REQUIRE(std::abs(r.x[k][0] - kPi) < 0.05);
        REQUIRE(std::abs(r.x[k][1]) < 0.1);
    }
    for (const auto& u : r.u) REQUIRE(std::abs(u[0]) <= 2.0);
    CHECK_THAT(est.p()[0], WithinAbs(1.1, 0.05));
}

TEST_CASE("set_problem with the same problem changes nothing", "[estimator][mpc]") {
    const Loop loop({1.0, 0.0});
    const auto simulate = [&](bool set) {
        MpcOptions mo;
        mo.horizon = 300;
        MpcController<2, 1, Model, Cost21> mpc(loop.model, loop.cost, kH, ControlLimits<1>({-2.0}, {2.0}), mo, loop.lqr);
        mpc.reset(0.0, {0.0, 0.0});
        return simulate_closed_loop<2, 1>(
            Model{{}, {1.1, 0.0}},
            [&](std::size_t, double t, const State<2>& x) {
                if (set) mpc.set_problem(loop.model, loop.cost, loop.lqr);
                return mpc.step(t, x);
            },
            State<2>{}, 0.0, kH, 300);
    };
    const auto a = simulate(false), b = simulate(true);
    CHECK(a.x == b.x);
    CHECK(a.u == b.u);
}

TEST_CASE("NoisySensor: reproducible, with the requested mean and spread", "[estimator]") {
    NoisySensor<2> a({1.0, 0.5}, 7), b({1.0, 0.5}, 7), c({1.0, 0.5}, 8);
    const State<2> x{3.0, -1.0};
    CHECK(c(x) != NoisySensor<2>({1.0, 0.5}, 7)(x));
    double m0 = 0.0, m1 = 0.0, v0 = 0.0, v1 = 0.0;
    const int n = 100000;
    bool same = true;
    for (int i = 0; i < n; ++i) {
        const auto y = a(x);
        same = same && y == b(x);
        m0 += (y[0] - 3.0) / n;
        m1 += (y[1] + 1.0) / n;
        v0 += (y[0] - 3.0) * (y[0] - 3.0) / n;
        v1 += (y[1] + 1.0) * (y[1] + 1.0) / n;
    }
    CHECK(same);
    CHECK_THAT(m0, WithinAbs(0.0, 0.016));   // 5 standard deviations
    CHECK_THAT(m1, WithinAbs(0.0, 0.008));
    CHECK_THAT(v0, WithinAbs(1.0, 0.023));
    CHECK_THAT(v1, WithinAbs(0.25, 0.006));
    CHECK(NoisySensor<2>({0.0, 0.0})(x) == x);
}
