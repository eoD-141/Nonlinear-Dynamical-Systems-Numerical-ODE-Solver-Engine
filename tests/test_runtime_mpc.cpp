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

// ---------------------------------------------------------------- sensors and estimation (v0.7)
namespace {
Model adaptive(const std::map<std::string, double>& params = {}) {
    return Model::compile(nds::expr::find_preset("pendulum_adaptive")->source, params);
}

nds::RuntimeMpcConfig adaptive_config(double t1) {
    auto c = until(t1);
    c.noise = {0.002, 0.02};
    c.estimate = {{"m", 0.2, 0.5, 2.0}, {"d", 0.3, -1.0, 1.0}};
    return c;
}
} // namespace

TEST_CASE("Model: free parameters stay variables", "[expr][estimator]") {
    using D = nds::Dual<double>;
    const char* src = "param k = 2, m = 4, c = 3\ncontrol u\nlet a = u/m^2\nx' = v\nv' = -k*x/m + a*c + m\n";
    const Model fixed = Model::compile(src);
    const Model free = Model::compile(src, {}, {"m", "k"});
    CHECK(free.num_controls() == 1);
    CHECK(free.param_values() == fixed.param_values());
    const double x[2] = {0.7, -0.2}, u[1] = {1.5}, up[3] = {1.5, 4.0, 2.0};
    double a[2], b[2];
    fixed.eval(0.0, x, u, a);
    free.eval(0.0, x, up, b);
    CHECK(a[0] == b[0]);
    CHECK_THAT(b[1], WithinRel(a[1], 1e-15));
    // derivative with respect to m: k x / m^2 - 2 u c / m^3 + 1
    const D xd[2] = {D(0.7), D(-0.2)}, upd[3] = {D(1.5), D(4.0, 1.0), D(2.0)};
    D dx[2];
    free.eval(0.0, xd, upd, dx);
    CHECK_THAT(dx[1].d, WithinRel(2.0 * 0.7 / 16.0 - 2.0 * 1.5 * 3.0 / 64.0 + 1.0, 1e-14));

    const auto message = [](const std::string& s, const std::vector<std::string>& names) -> std::string {
        try { Model::compile(s, {}, names); } catch (const nds::expr::CompileError& e) { return e.what(); }
        return {};
    };
    CHECK(message("param m = 1\nx' = m", {"q"}).find("unknown parameter 'q'") != std::string::npos);
    CHECK(message("param m = 1, w = 2*m\nx' = w", {"m"}).find("estimated online") != std::string::npos);
    CHECK(message("param m = 1\ncontrol u in [-m, m]\nx' = u", {"m"}).find("estimated online") != std::string::npos);
    CHECK(message("param m = 1\nx' = m\ninit x = m", {"m"}).find("estimated online") != std::string::npos);
}

TEST_CASE("pendulum_adaptive: nominal values give pendulum_mpc", "[mpc][runtime][presets]") {
    const auto a = nds::run_mpc(adaptive(), adaptive(), until(7.0)), b = nds::run_mpc(pendulum(), pendulum(), until(7.0));
    REQUIRE(a.success);
    CHECK(a.x_est.empty());
    CHECK(a.nis.empty());
    CHECK_THAT(upright_from(a), WithinAbs(upright_from(b), 0.011));
}

TEST_CASE("run_mpc: learns mass and bias of a typed-in pendulum", "[mpc][runtime][estimator]") {
    const auto c = adaptive_config(12.0);
    const auto r = nds::run_mpc(adaptive(), adaptive({{"m", 1.1}, {"d", 0.2}}), c);
    REQUIRE(r.error.empty());
    REQUIRE(r.success);
    CHECK(r.fallbacks == 0);
    CHECK(r.jumps == 0);
    REQUIRE(r.p_est.size() == 1200 * 2);
    REQUIRE(r.p_sd.size() == 1200 * 2);
    REQUIRE(r.x_est.size() == 1200 * 2);
    CHECK(r.estimated == std::vector<std::string>{"m", "d"});
    CHECK_THAT(r.p_est[2 * 500], WithinAbs(1.1, 0.02));
    CHECK_THAT(r.p_est[2 * 500 + 1], WithinAbs(0.2, 0.03));
    CHECK(upright_from(r) > 6.0);
    CHECK(upright_from(r) < 12.0);
    double nis = 0.0;
    for (double v : r.nis) nis += v / 1200.0;
    CHECK_THAT(nis, WithinAbs(2.0, 5.0 * 2.0 / std::sqrt(1200.0)));   // 2 sensors; variance 4 per step

    // the same measurements and controls through the hand-written model give the same estimates
    nds::opt::EstimatorOptions<2, 2> eo;
    eo.p0 = {1.0, 0.0};
    eo.p_sd = {0.2, 0.3};
    eo.p_rate = {0.01, 0.015};
    eo.p_min = {0.5, -1.0};
    eo.p_max = {2.0, 1.0};
    eo.x_sd = eo.y_sd = {0.002, 0.02};
    eo.x_rate = {1e-4, 1e-3};
    nds::opt::Estimator<2, 1, 2, nds::systems::PendulumMassBias> est({}, r.h, eo);
    nds::opt::NoisySensor<2> sensor({0.002, 0.02}, 1);
    double worst = 0.0;
    nds::Vec<double, 1> u{0.0};
    for (std::size_t k = 0; k < 1200; ++k) {
        est.update(r.t[k], sensor({r.x[2 * k], r.x[2 * k + 1]}), u);
        for (std::size_t i = 0; i < 2; ++i) {
            worst = std::max(worst, std::abs(est.p()[i] - r.p_est[2 * k + i]));
            worst = std::max(worst, std::abs(est.x()[i] - r.x_est[2 * k + i]));
        }
        u[0] = r.u[k];
    }
    CHECK(worst < 1e-9);
}

TEST_CASE("run_mpc: sensors", "[mpc][runtime][estimator]") {
    const Model m = adaptive();
    auto c = until(3.0);
    const auto exact = nds::run_mpc(m, m, c);
    c.noise = {0.0, 0.0};
    CHECK(nds::run_mpc(m, m, c).x == exact.x);
    c.noise = {0.002, 0.02};
    const auto a = nds::run_mpc(m, m, c), b = nds::run_mpc(m, m, c);
    CHECK(a.x == b.x);
    CHECK(a.x != exact.x);
    CHECK(a.x_est.empty());
    c.seed = 2;
    CHECK(nds::run_mpc(m, m, c).x != a.x);

    // naming all states turns the filter on, which follows the motion more closely than the sensors
    c.measured = {true, true};
    const auto f = nds::run_mpc(m, m, c);
    REQUIRE(f.x_est.size() == 600);
    double sq = 0.0;
    for (std::size_t k = 100; k < 300; ++k) sq += std::pow(f.x_est[2 * k + 1] - f.x[2 * k + 1], 2) / 200.0;
    CHECK(std::sqrt(sq) < 0.01);   // the sensor has 0.02

    // angle only: the filter supplies the angular velocity
    c.measured = {true, false};
    const auto r = nds::run_mpc(m, m, c);
    REQUIRE(r.success);
    CHECK(r.estimated.empty());
    CHECK(r.p_est.empty());
    REQUIRE(r.x_est.size() == 600);
    for (std::size_t k = 50; k < 300; ++k) CHECK_THAT(r.x_est[2 * k + 1], WithinAbs(r.x[2 * k + 1], 0.05));
}

TEST_CASE("run_mpc: sensor and estimation settings are checked", "[mpc][runtime][estimator]") {
    const Model m = adaptive();
    const auto error = [&](auto change) {
        auto c = adaptive_config(1.0);
        change(c);
        return nds::run_mpc(m, m, c).error;
    };
    using C = nds::RuntimeMpcConfig;
    CHECK(error([](C& c) { c.noise = {0.1}; }).find("one entry per state") != std::string::npos);
    CHECK(error([](C& c) { c.noise = {0.1, -1.0}; }).find("negative") != std::string::npos);
    CHECK(error([](C& c) { c.measured = {false, false}; }).find("at least one state") != std::string::npos);
    CHECK(error([](C& c) { c.estimate[0].param = "zz"; }).find("no such parameter") != std::string::npos);
    CHECK(error([](C& c) { c.estimate[1].param = "m"; }).find("twice") != std::string::npos);
    CHECK(error([](C& c) { c.estimate[0].sd = 0.0; }).find("positive") != std::string::npos);
    CHECK(error([](C& c) { c.estimate[0].lo = 1.05; }).find("enclose") != std::string::npos);
    CHECK(error([](C& c) { c.estimate[0] = {"umax", 0.1, 1.0, 3.0}; }).find("estimated online") != std::string::npos);
    CHECK(error([](C& c) { c.estimate.resize(5); }).find("at most 4") != std::string::npos);
}
