#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

#include "nds/nds.hpp"

using Catch::Matchers::WithinAbs;
using namespace nds;
using namespace nds::opt;

namespace {
constexpr double kPi = 3.14159265358979323846;
constexpr double kH = 0.01;
using Pend = systems::ControlledPendulum;
using Cost21 = QuadraticCost<2, 1>;
using Mpc21 = MpcController<2, 1, Pend, Cost21>;

/// Unstable linear system x' = [0 1; 4 0] x + [0; 1] u.
struct LinearUnstable {
    template <class T>
    void operator()(double, const Vec<T, 2>& x, const Vec<T, 1>& u, Vec<T, 2>& dx) const {
        dx[0] = x[1];
        dx[1] = 4.0 * x[0] + u[0];
    }
};

Cost21 p2_cost() {   // v0.5 benchmark case P2
    Cost21 c;
    c.h = kH;
    c.R[0][0] = 1e-5;
    c.Qf = {{{1.0, 0.0}, {0.0, 1.0}}};
    c.x_target = {kPi, 0.0};
    return c;
}

/// Receding-horizon cost of the v0.6 benchmark.
LocalLqr<2, 1> receding_cost(Cost21& c) {
    c.h = kH;
    c.Q = {{{1.0, 0.0}, {0.0, 0.1}}};
    c.R[0][0] = 0.5;
    c.x_target = {kPi, 0.0};
    const auto l = local_lqr<2, 1>(Pend{}, c.x_target, {0.0}, c.Q, c.R, kH);
    c.Qf = l.dare.P;
    return l;
}

const ControlLimits<1> kLim({-2.0}, {2.0});

bool upright(const State<2>& x) { return std::abs(x[0] - kPi) < 0.05 && std::abs(x[1]) < 0.1; }

template <class C>
ClosedLoopResult<2, 1> simulate(C& mpc, const Pend& plant, const State<2>& x0, std::size_t steps,
                                const std::vector<Kick<2>>& kicks = {}, const ClosedLoopOptions& o = {}) {
    return simulate_closed_loop<2, 1>(
        plant, [&](std::size_t, double t, const State<2>& x) { return mpc.step(t, x); }, x0, 0.0, kH, steps, kicks, o);
}
} // namespace

TEST_CASE("Unconstrained linear MPC with the Riccati terminal cost is the LQR law for any horizon", "[mpc]") {
    // Rawlings, Mayne & Diehl, 2nd ed., sec. 2.5.1
    const LinearUnstable f;
    Cost21 c;
    c.h = kH;
    c.Q = {{{1.0, 0.0}, {0.0, 0.5}}};
    c.R[0][0] = 0.2;
    const auto l = local_lqr<2, 1>(f, State<2>{}, Vec<double, 1>{}, c.Q, c.R, kH);
    REQUIRE(l.valid);
    c.Qf = l.dare.P;
    for (const std::size_t horizon : {1u, 5u, 50u}) {
        MpcOptions o;
        o.horizon = horizon;
        MpcController<2, 1, LinearUnstable, Cost21> mpc(f, c, kH, {}, o);   // LQR not passed on: it must be found
        State<2> x{0.7, -0.3};
        REQUIRE(mpc.reset(0.0, x));
        for (int k = 0; k < 5; ++k) {
            const auto u = mpc.step(k * kH, x);
            CHECK_THAT(u[0], WithinAbs(l.control(x)[0], 1e-8));
            x = State<2>{0.5 - 0.2 * k, 0.1 * k};   // jump: the law must hold at any state
        }
        CHECK(mpc.fallbacks() == 0);
    }
}

TEST_CASE("Shrinking-horizon MPC without mismatch follows the offline plan", "[mpc]") {
    // Principle of optimality: the tail of an optimal plan is optimal for the tail problem.
    const auto cost = p2_cost();
    const auto ref = ilqr<2, 1>(Pend{}, cost, State<2>{}, std::vector<Vec<double, 1>>(600, {0.0}), kH, kLim);
    REQUIRE(ref.success);
    MpcOptions o;
    o.horizon = 600;
    o.mode = HorizonMode::Shrinking;
    Mpc21 mpc(Pend{}, cost, kH, kLim, o);
    REQUIRE(mpc.reset(0.0, State<2>{}));
    ClosedLoopOptions rk4;
    rk4.method = PlantMethod::RK4;
    const auto r = simulate(mpc, Pend{}, State<2>{}, 600, {}, rk4);
    REQUIRE(r.ok);
    CHECK(mpc.finished());
    CHECK(mpc.fallbacks() == 0);
    double dx = 0.0;
    for (std::size_t k = 0; k <= 600; ++k)
        for (std::size_t i = 0; i < 2; ++i) dx = std::max(dx, std::abs(r.x[k][i] - ref.x[k][i]));
    INFO("largest state difference " << dx);
    CHECK(dx < 1e-2);
    std::vector<State<2>> xs;
    const double J = rollout<2, 1>(Pend{}, cost, State<2>{}, r.u, 0.0, kH, xs);
    CHECK(J <= ref.cost * (1.0 + 1e-6));   // re-solving may only improve the plan
}

TEST_CASE("Receding MPC swings up, holds, and respects the limits", "[mpc][swingup]") {
    Cost21 c;
    const auto l = receding_cost(c);
    MpcOptions o;
    o.horizon = 500;
    Mpc21 mpc(Pend{}, c, kH, kLim, o, l);
    REQUIRE(mpc.reset(0.0, State<2>{}));

    SECTION("nominal, with a small kick while balancing, twice: identical runs") {
        const std::vector<Kick<2>> kick{{9.0, {0.0, 0.3}}};
        const auto a = simulate(mpc, Pend{}, State<2>{}, 1200, kick);
        REQUIRE(a.ok);
        CHECK(upright(a.x[899]));
        CHECK_FALSE(upright(a.x[900]));   // the kick is applied
        for (std::size_t k = 1000; k <= 1200; ++k) CHECK(upright(a.x[k]));
        for (const auto& u : a.u) CHECK(std::abs(u[0]) <= 2.0);
        CHECK(mpc.fallbacks() == 0);
        mpc.reset(0.0, State<2>{});
        const auto b = simulate(mpc, Pend{}, State<2>{}, 1200, kick);
        CHECK(a.x == b.x);
        CHECK(a.u == b.u);
    }
    SECTION("10 % heavier pendulum than the model: upright within 14 s and stays there") {
        // regression of benchmark run R2 (upright from 11.1 s); no theorem behind it
        Pend heavy;
        heavy.m = 1.1;
        const auto r = simulate(mpc, heavy, State<2>{}, 1600);
        REQUIRE(r.ok);
        for (std::size_t k = 1400; k <= 1600; ++k) CHECK(upright(r.x[k]));
        for (const auto& u : r.u) CHECK(std::abs(u[0]) <= 2.0);
        CHECK(mpc.fallbacks() == 0);
    }
}

TEST_CASE("Warm start: same state gives the shifted plan, cost never rises", "[mpc]") {
    Cost21 c;
    const auto l = receding_cost(c);
    MpcOptions o;
    o.horizon = 500;
    Mpc21 mpc(Pend{}, c, kH, kLim, o, l);
    REQUIRE(mpc.reset(0.0, State<2>{}));
    State<2> x{};
    const auto first = mpc.plan();
    auto u = mpc.step(0.0, x);
    CHECK(u[0] == first.u[0][0]);
    x = rk4_zoh<2, 1>(Pend{}, 0.0, x, u, kH);
    CHECK(x == first.x[1]);
    x[1] += 0.02;   // small disturbance
    mpc.step(kH, x);
    const auto& i = mpc.last();
    CHECK(i.replanned);
    CHECK(i.cost <= i.warm_cost);
    // the warm start is the cheaper of the two candidates, so at most the plain shifted controls
    std::vector<Vec<double, 1>> plain(first.u.begin() + 1, first.u.end());
    std::vector<State<2>> xs;
    rollout<2, 1>(Pend{}, c, x, plain, kH, kH, xs);
    plain.push_back(kLim.clamp(l.control(xs.back())));
    CHECK(i.warm_cost <= rollout<2, 1>(Pend{}, c, x, plain, kH, kH, xs));
}

TEST_CASE("iLQR: the regularisation schedule continues across solves", "[mpc][ilqr]") {
    const auto cost = p2_cost();
    const std::vector<Vec<double, 1>> u0(300, {0.0});
    IlqrOptions one;
    one.max_iter = 1;
    one.c1 = 1e9;   // no step can be accepted: every line search fails
    const auto a = ilqr<2, 1>(Pend{}, cost, State<2>{}, u0, kH, kLim, one);
    CHECK(a.iterations == 0);
    CHECK(a.gains_valid);
    CHECK(a.mu_final == one.mu_min);
    CHECK(a.delta_final == 2.0);
    IlqrOptions two = one;
    two.max_iter = 2;
    const auto b = ilqr<2, 1>(Pend{}, cost, State<2>{}, u0, kH, kLim, two);
    one.mu_init = a.mu_final;
    one.delta_init = a.delta_final;
    const auto a2 = ilqr<2, 1>(Pend{}, cost, State<2>{}, u0, kH, kLim, one);
    CHECK(a2.mu_final == b.mu_final);         // 1 + 1 iterations = 2 iterations
    CHECK(a2.delta_final == b.delta_final);
    CHECK(b.mu_final > a.mu_final);
}

TEST_CASE("MPC fallback: finite, inside the limits, flagged, and recovers", "[mpc]") {
    Cost21 c;
    const auto l = receding_cost(c);
    MpcOptions o;
    o.horizon = 500;
    Mpc21 mpc(Pend{}, c, kH, kLim, o, l);
    REQUIRE(mpc.reset(0.0, State<2>{}));
    mpc.step(0.0, State<2>{});
    const double bad = std::numeric_limits<double>::quiet_NaN();
    const auto u = mpc.step(kH, State<2>{bad, 0.0});
    CHECK(std::isfinite(u[0]));
    CHECK(std::abs(u[0]) <= 2.0);
    CHECK(mpc.last().fallback);
    CHECK(mpc.fallbacks() == 1);
    // next step: cold start from a valid state
    mpc.step(2 * kH, State<2>{kPi - 0.05, 0.0});
    CHECK_FALSE(mpc.last().fallback);
    CHECK(mpc.last().cold_start);
    CHECK(mpc.fallbacks() == 1);

    SECTION("a huge state saturates the LQR fallback") {
        Mpc21 m2(Pend{}, c, kH, kLim, o, l);
        const double huge = std::numeric_limits<double>::infinity();
        m2.reset(0.0, State<2>{});
        m2.step(0.0, State<2>{});
        const auto v = m2.step(kH, State<2>{0.0, huge});
        CHECK(std::abs(v[0]) <= 2.0);
        CHECK(m2.last().fallback);
    }
}

TEST_CASE("MPC between solves follows the plan with its gains", "[mpc]") {
    Cost21 c;
    const auto l = receding_cost(c);
    MpcOptions o;
    o.horizon = 500;
    o.replan_every = 5;
    Mpc21 mpc(Pend{}, c, kH, kLim, o, l);
    REQUIRE(mpc.reset(0.0, State<2>{}));
    State<2> x{0.01, 0.0};
    std::size_t solves = 0;
    for (std::size_t k = 0; k < 20; ++k) {
        const auto plan = mpc.plan();
        const auto u = mpc.step(static_cast<double>(k) * kH, x);
        if (k > 0 && mpc.last().replanned) ++solves;
        if (k == 3) {
            const double want = plan.u[3][0] + plan.K[3][0][0] * (x[0] - plan.x[3][0]) + plan.K[3][0][1] * (x[1] - plan.x[3][1]);
            CHECK_THAT(u[0], WithinAbs(std::clamp(want, -2.0, 2.0), 1e-14));
        }
        x = rk4_zoh<2, 1>(Pend{}, 0.0, x, u, kH);
    }
    CHECK(solves == 3);   // at steps 5, 10, 15
}

TEST_CASE("iLQR: starting from a rollout the caller has done changes nothing", "[mpc]") {
    QuadraticCost<2, 1> cost;
    cost.h = kH;
    cost.R[0][0] = 1e-5;
    cost.Qf = {{{1.0, 0.0}, {0.0, 1.0}}};
    cost.x_target = {3.14159265358979323846, 0.0};
    const std::vector<Vec<double, 1>> u0(300, {0.5});
    nds::opt::IlqrOptions o;
    o.max_iter = 8;
    const auto a = ilqr<2, 1>(Pend{}, cost, State<2>{}, u0, kH, kLim, o);
    nds::opt::InitialRollout<2> first;
    first.cost = nds::opt::rollout<2, 1>(Pend{}, cost, State<2>{}, u0, 0.0, kH, first.x);
    const auto b = ilqr<2, 1>(Pend{}, cost, State<2>{}, u0, kH, kLim, o, 0.0, first);
    CHECK(a.iterations > 0);
    CHECK(a.x == b.x);
    CHECK(a.u == b.u);
    CHECK(a.K == b.K);
    CHECK(a.cost == b.cost);
    CHECK(a.initial_cost == b.initial_cost);
    CHECK(a.f_evals == b.f_evals + 4 * u0.size());   // one rollout saved
}
