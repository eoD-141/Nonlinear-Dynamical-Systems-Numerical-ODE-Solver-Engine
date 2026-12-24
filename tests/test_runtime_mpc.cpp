#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include <atomic>
#include <cmath>
#include <map>
#include <string>
#include <vector>

#include "nds/nds.hpp"
#include "nds/runtime_mpc.hpp"

using Catch::Matchers::WithinAbs;
using Catch::Matchers::WithinRel;
using nds::expr::Model;

namespace {
constexpr double kPi = 3.14159265358979323846;

Model pendulum(const std::map<std::string, double>& params = {}) {
    return Model::compile(nds::expr::find_preset("pendulum_mpc")->source, params);
}

nds::RuntimeMpcConfig until(double t1) {
    nds::RuntimeMpcConfig c;
    c.t1 = t1;
    return c;
}

/// First time from which the pendulum stays upright (0.05 rad, 0.1 rad/s); -1 if it does not.
double upright_from(const nds::RuntimeMpcResult& r) {
    double from = -1.0;
    for (std::size_t k = r.t.size(); k-- > 0;) {
        if (std::abs(r.x[2 * k] - kPi) >= 0.05 || std::abs(r.x[2 * k + 1]) >= 0.1) break;
        from = r.t[k];
    }
    return from;
}
} // namespace

TEST_CASE("pendulum_mpc: its cost is the benchmark's quadratic cost with the Riccati terminal cost", "[mpc][runtime][presets]") {
    const double h = 0.01;
    const nds::Mat<2, 2> Q{{{1.0, 0.0}, {0.0, 0.1}}};
    const nds::Mat<1, 1> R{{{0.5}}};
    const nds::State<2> up{kPi, 0.0};
    const auto lqr = nds::opt::local_lqr<2, 1>(nds::systems::ControlledPendulum{}, up, nds::Vec<double, 1>{}, Q, R, h);
    REQUIRE(lqr.valid);
    nds::opt::QuadraticCost<2, 1> q;
    q.h = h;
    q.Q = Q;
    q.R = R;
    q.Qf = lqr.dare.P;
    q.x_target = up;
    const Model m = pendulum();
    const nds::RuntimeCost<2, 1> rc{&m, h, 0.0};
    for (const nds::State<2>& x : {nds::State<2>{0.0, 0.0}, {2.5, -1.0}, {3.3, 0.4}}) {
        const nds::Vec<double, 1> u{1.3};
        CHECK_THAT(rc.running(0, 0.0, x, u), WithinRel(q.running(0, 0.0, x, u), 1e-12));
        CHECK_THAT(rc.terminal(x), WithinRel(q.terminal(x), 1e-5));   // P is written with 6 digits
    }
}

TEST_CASE("run_mpc: the typed-in pendulum swings up, holds and takes a small kick", "[mpc][runtime]") {
    const Model m = pendulum();
    auto c = until(12.0);
    c.kicks.push_back({9.0, {0.0, 0.3}});
    c.max_plans = 50;
    double last_progress = 0.0;
    const auto r = nds::run_mpc(m, m, c, nullptr, [&](double f) { CHECK(f > last_progress); last_progress = f; });
    REQUIRE(r.error.empty());
    REQUIRE(r.success);
    CHECK(last_progress == 1.0);
    CHECK(r.first_converged);
    CHECK(r.fallbacks == 0);
    CHECK(r.horizon == 500);
    REQUIRE(r.t.size() == 1201);
    CHECK(r.x.size() == 1201 * 2);
    CHECK(r.u.size() == 1200);
    CHECK(r.steps.size() == 1200);
    for (double u : r.u) CHECK(std::abs(u) <= 2.0);
    // upright before the kick, moved by it, upright again soon after
    CHECK(std::abs(r.x[2 * 899] - kPi) < 0.05);
    CHECK_THAT(r.x[2 * 900 + 1] - r.x[2 * 899 + 1], WithinAbs(0.3, 0.01));
    const double up = upright_from(r);
    CHECK(up > 9.0);
    CHECK(up < 9.5);
    // plans: at most the requested number, in order, full length, starting at the plant's state
    REQUIRE(!r.plans.empty());
    CHECK(r.plans.size() <= 50);
    CHECK(r.plans.front().step == 0);
    for (std::size_t i = 0; i < r.plans.size(); ++i) {
        const auto& p = r.plans[i];
        if (i) CHECK(p.step > r.plans[i - 1].step);
        CHECK(p.x.size() == 501 * 2);
        CHECK(p.x[0] == r.x[2 * p.step]);
        CHECK(p.x[1] == r.x[2 * p.step + 1]);
    }
}

TEST_CASE("run_mpc: a heavier plant than the model still gets upright, later", "[mpc][runtime]") {
    const Model m = pendulum();
    const auto r = nds::run_mpc(m, pendulum({{"m", 1.1}}), until(20.0));
    REQUIRE(r.success);
    CHECK(r.fallbacks == 0);
    const double up = upright_from(r);
    CHECK(up > 6.5);      // the nominal pendulum needs 6.2 s
    CHECK(up < 14.0);
}

TEST_CASE("run_mpc: shrinking horizon ends at T; re-planning interval; determinism", "[mpc][runtime]") {
    const Model m = Model::compile(nds::expr::find_preset("pendulum_swingup")->source);
    nds::RuntimeMpcConfig c;
    c.shrinking = true;
    c.replan_every = 5;
    const auto r = nds::run_mpc(m, m, c);
    REQUIRE(r.success);
    CHECK(r.t.size() == 601);
    CHECK_THAT(r.t.back(), WithinAbs(6.0, 1e-12));
    CHECK(std::abs(r.x[1200] - kPi) < 1e-2);
    CHECK(std::abs(r.x[1201]) < 1e-2);
    for (std::size_t k = 0; k < r.steps.size(); ++k) CHECK(r.steps[k].replanned == (k % 5 == 0));
    CHECK(r.sorted_solve_ms().size() == 119);
    const auto again = nds::run_mpc(m, m, c);
    CHECK(again.x == r.x);
    CHECK(again.u == r.u);
}

TEST_CASE("run_mpc: cost final sees the end of the moving horizon", "[mpc][runtime]") {
    // Minimise u^2 h + 1000 (x - t_end)^2 for x' = u: the plan must aim at the current t + T, so
    // from x(0) = 0 the closed loop follows a target that moves away at speed 1. With a frozen
    // target x would stop near T.
    const Model m = Model::compile("control u\nx' = u\ninit x = 0\ncost running = u^2\ncost final = 1000*(x - t)^2\n"
                                   "horizon T = 1, dt = 0.05");
    const auto r = nds::run_mpc(m, m, until(5.0));
    REQUIRE(r.success);
    // Continuous-time law for a hard end constraint: u = (t + 1 - x)/1, so x = t from x(0) = 0.
    CHECK_THAT(r.x.back(), WithinAbs(5.0, 0.02));
    CHECK_THAT(r.u.back(), WithinAbs(1.0, 0.02));
}

TEST_CASE("run_mpc: the plant's own control limits apply to the plant", "[mpc][runtime]") {
    const Model m = pendulum();
    const auto r = nds::run_mpc(m, pendulum({{"umax", 1.5}}), until(2.0));
    REQUIRE(r.success);
    double top = 0.0;
    for (double u : r.u) top = std::max(top, std::abs(u));
    CHECK(top == 1.5);
}

TEST_CASE("run_mpc: validation and cancel", "[mpc][runtime]") {
    const Model m = pendulum();
    const auto error = [&](const nds::RuntimeMpcConfig& c) { return nds::run_mpc(m, m, c).error; };
    CHECK(nds::run_mpc(Model::compile("x' = -x"), Model::compile("x' = -x"), {}).error.find("no control") != std::string::npos);
    CHECK(nds::run_mpc(m, Model::compile("control v\nth' = v\nw' = v"), {}).error.find("same states") != std::string::npos);
    auto c = until(0.0);
    CHECK(error(c).find("at least one") != std::string::npos);
    c = until(1.0);
    c.kicks.push_back({2.0, {0.0, 1.0}});
    CHECK(error(c).find("outside") != std::string::npos);
    c.kicks = {{0.5, {1.0}}};
    CHECK(error(c).find("one entry per state") != std::string::npos);
    c = until(1.0);
    c.replan_every = 0;
    CHECK(error(c).find("at least 1") != std::string::npos);

    std::atomic<bool> cancel{false};
    const auto r = nds::run_mpc(m, m, until(10.0), &cancel, [&](double f) { if (f >= 0.1) cancel = true; });
    CHECK(r.cancelled);
    CHECK_FALSE(r.success);
    CHECK(r.error.empty());
    CHECK(r.u.size() == 100);
}
