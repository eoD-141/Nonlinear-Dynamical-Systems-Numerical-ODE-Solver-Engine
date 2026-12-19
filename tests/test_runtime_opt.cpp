#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include <atomic>
#include <cmath>
#include <random>
#include <string>
#include <vector>

#include "nds/nds.hpp"
#include "nds/runtime_opt.hpp"

using Catch::Matchers::WithinAbs;
using Catch::Matchers::WithinRel;
using nds::expr::CompileError;
using nds::expr::Model;

namespace {
constexpr double kPi = 3.14159265358979323846;

std::string compile_error(const char* src) {
    try {
        (void)Model::compile(src);
    } catch (const CompileError& e) {
        return e.what();
    }
    return {};
}
} // namespace

TEST_CASE("Model language: control, cost and horizon statements", "[opt][expr]") {
    const Model m = Model::compile(R"(
param umax = 3
control a in [-umax, 2*umax], b
let s = a + b
x' = s - x
y' = x*b
init x = 1, y = 0
cost running = a^2 + 0.5*b^2 + x^2
cost final = 10*y^2
horizon T = 2, dt = 0.05
)");
    REQUIRE(m.num_controls() == 2);
    CHECK(m.control_names() == std::vector<std::string>{"a", "b"});
    CHECK(m.control_lo()[0] == -3.0);
    CHECK(m.control_hi()[0] == 6.0);
    CHECK(std::isinf(m.control_lo()[1]));
    CHECK(std::isinf(m.control_hi()[1]));
    CHECK(m.has_running_cost());
    CHECK(m.has_final_cost());
    CHECK(m.has_horizon());
    CHECK(m.horizon_T() == 2.0);
    CHECK(m.horizon_dt() == 0.05);
    CHECK_FALSE(m.partitioned());

    const double x[2] = {0.5, -1.0}, u[2] = {2.0, -0.5};
    double dx[2];
    m.eval(0.0, x, u, dx);
    CHECK(dx[0] == 1.5 - 0.5);
    CHECK(dx[1] == 0.5 * -0.5);
    m.eval(0.0, x, dx);                     // controls are zero without u
    CHECK(dx[0] == -0.5);
    CHECK(dx[1] == 0.0);
    CHECK(m.eval_running_cost(0.0, x, u) == 4.0 + 0.125 + 0.25);
    CHECK(m.eval_final_cost(2.0, x) == 10.0);

    SECTION("defaults without horizon, and models without controls") {
        const Model d = Model::compile("control u\nx' = u - x\ncost final = x^2");
        CHECK_FALSE(d.has_horizon());
        CHECK(d.horizon_T() == 5.0);
        CHECK(d.horizon_dt() == 0.01);
        CHECK_FALSE(d.has_running_cost());
        const Model plain = Model::compile("x' = -x");
        CHECK(plain.num_controls() == 0);
        CHECK_FALSE(plain.has_running_cost());
        CHECK(plain.eval_running_cost(0.0, x, u) == 0.0);
    }
    SECTION("errors") {
        CHECK(compile_error("control u in [1, -1]\nx' = u").find("lower < upper") != std::string::npos);
        CHECK(compile_error("control u\nx' = x\ncost final = u").find("cannot depend on a control") != std::string::npos);
        CHECK(compile_error("control u\nlet v = 2*u\nx' = x\ncost final = v").find("cannot depend on a control") != std::string::npos);
        CHECK(compile_error("x' = -x\nhorizon T = 1, h = 2").find("horizon takes T") != std::string::npos);
        CHECK(compile_error("x' = -x\nhorizon T = 1, dt = 2").find("dt must not exceed T") != std::string::npos);
        CHECK(compile_error("x' = -x\nhorizon T = -1").find("must be positive") != std::string::npos);
        CHECK(compile_error("control u, u\nx' = u").find("already defined") != std::string::npos);
        CHECK(compile_error("control a, b, c, d, e\nx' = a").find("too many controls") != std::string::npos);
        CHECK(compile_error("control u\nx' = u\ncost middle = u").find("'running' or 'final'") != std::string::npos);
        CHECK(compile_error("control u\nx' = u\ncost final = x\ncost final = x").find("given twice") != std::string::npos);
        CHECK(compile_error("control u in [x, 1]\nx' = u").find("must be a constant") != std::string::npos);
        CHECK(compile_error("control x\nx' = -x").find("already defined") != std::string::npos);
        CHECK(compile_error("param cost = 1\nx' = -x").size() > 0);   // keyword
    }
}

TEST_CASE("Swing-up presets match the compiled controlled systems", "[opt][expr][presets]") {
    std::mt19937_64 g(5);
    std::uniform_real_distribution<double> ud(-3.0, 3.0);
    SECTION("pendulum") {
        const Model m = Model::compile(nds::expr::find_preset("pendulum_swingup")->source);
        const nds::systems::ControlledPendulum cp;
        for (int k = 0; k < 10; ++k) {
            const nds::State<2> x{ud(g), ud(g)};
            const nds::Vec<double, 1> u{ud(g)};
            nds::State<2> a{}, b{};
            cp(0.0, x, u, a);
            nds::RuntimeControlledSystem<2, 1>{&m}(0.0, x, u, b);
            for (std::size_t i = 0; i < 2; ++i) CHECK_THAT(b[i], WithinAbs(a[i], 1e-14 * (1 + std::abs(a[i]))));
        }
    }
    SECTION("double pendulum with two torques") {
        const Model m = Model::compile(nds::expr::find_preset("double_pendulum_swingup")->source);
        const nds::systems::ControlledDoublePendulum dp;
        for (int k = 0; k < 10; ++k) {
            const nds::State<4> x{ud(g), ud(g), ud(g), ud(g)};
            const nds::Vec<double, 2> u{5 * ud(g), 5 * ud(g)};
            nds::State<4> a{}, b{};
            dp(0.0, x, u, a);
            nds::RuntimeControlledSystem<4, 2>{&m}(0.0, x, u, b);
            for (std::size_t i = 0; i < 4; ++i) CHECK_THAT(b[i], WithinAbs(a[i], 1e-12 * (1 + std::abs(a[i]))));
        }
    }
}

TEST_CASE("Tape cost derivatives equal the analytic quadratic cost", "[opt][expr]") {
    const Model m = Model::compile(nds::expr::find_preset("pendulum_swingup")->source);
    const double h = 0.01;
    nds::opt::QuadraticCost<2, 1> q;
    q.h = h;
    q.R[0][0] = 1e-5;
    q.Qf = {{{1.0, 0.0}, {0.0, 1.0}}};
    q.x_target = {kPi, 0.0};
    const nds::RuntimeCost<2, 1> rc{&m, h, 6.0};
    const nds::State<2> x{1.2, -0.4};
    const nds::Vec<double, 1> u{0.7};
    nds::opt::RunningDerivs<2, 1> a, b;
    q.running_derivs(0, 0.0, x, u, a);
    rc.running_derivs(0, 0.0, x, u, b);
    CHECK_THAT(b.l, WithinAbs(a.l, 1e-18));
    CHECK_THAT(b.lu[0], WithinAbs(a.lu[0], 1e-18));
    CHECK_THAT(b.luu[0][0], WithinAbs(a.luu[0][0], 1e-18));
    for (std::size_t i = 0; i < 2; ++i) {
        CHECK(b.lx[i] == 0.0);
        CHECK(b.lux[0][i] == 0.0);
    }
    nds::opt::TerminalDerivs<2> ta, tb;
    q.terminal_derivs(x, ta);
    rc.terminal_derivs(x, tb);
    CHECK_THAT(tb.phi, WithinAbs(ta.phi, 1e-14));
    for (std::size_t i = 0; i < 2; ++i) {
        CHECK_THAT(tb.px[i], WithinAbs(ta.px[i], 1e-14));
        for (std::size_t j = 0; j < 2; ++j) CHECK_THAT(tb.pxx[i][j], WithinAbs(ta.pxx[i][j], 1e-14));
    }
}

TEST_CASE("optimize() on the typed-in swing-up reproduces the compiled iLQR run", "[opt][runtime]") {
    const Model m = Model::compile(nds::expr::find_preset("pendulum_swingup")->source);
    std::size_t calls = 0;
    const auto r = nds::optimize(m, nds::RuntimeOptConfig{}, nullptr, [&](const nds::opt::IlqrIteration&) { ++calls; });
    REQUIRE(r.error.empty());
    REQUIRE(r.success);

    nds::opt::QuadraticCost<2, 1> q;
    q.h = 0.01;
    q.R[0][0] = 1e-5;
    q.Qf = {{{1.0, 0.0}, {0.0, 1.0}}};
    q.x_target = {kPi, 0.0};
    const auto c = nds::opt::ilqr<2, 1>(nds::systems::ControlledPendulum{}, q, nds::State<2>{0.0, 0.0},
                                        std::vector<nds::Vec<double, 1>>(600, {0.0}), 0.01,
                                        nds::opt::ControlLimits<1>({-2.0}, {2.0}));
    CHECK(r.iterations == c.iterations);
    CHECK(calls == r.history.size());
    CHECK_THAT(r.cost, WithinRel(c.cost, 1e-10));
    CHECK_THAT(r.x[600 * 2 + 0], WithinAbs(c.x.back()[0], 1e-10));
    CHECK_THAT(r.x[600 * 2 + 1], WithinAbs(c.x.back()[1], 1e-10));
    CHECK(r.u.size() == 600);
    CHECK(r.K.size() == 600 * 2);
    CHECK(r.t.size() == 601);
    CHECK(r.t.back() == 6.0);
}

TEST_CASE("optimize(): validation, cancel, overrides and many controls", "[opt][runtime]") {
    SECTION("errors") {
        CHECK(nds::optimize(Model::compile("x' = -x"), {}).error.find("no control") != std::string::npos);
        CHECK(nds::optimize(Model::compile("control u\nx' = u"), {}).error.find("no cost") != std::string::npos);
        nds::RuntimeOptConfig c;
        c.x0 = {1.0, 2.0};
        CHECK(nds::optimize(Model::compile("control u\nx' = u\ncost final = x^2"), c).error.find("wrong length") !=
              std::string::npos);
    }
    SECTION("cancel before the first iteration") {
        std::atomic<bool> cancel{true};
        const auto r = nds::optimize(Model::compile(nds::expr::find_preset("pendulum_swingup")->source), {}, &cancel);
        CHECK(r.cancelled);
        CHECK(r.iterations == 0);
    }
    SECTION("horizon override, random start and no limits") {
        nds::RuntimeOptConfig c;
        c.T = 1.0;
        c.dt = 0.02;
        c.init = nds::RuntimeOptConfig::Init::Random;
        c.seed = 7;
        c.use_limits = false;
        const auto r = nds::optimize(Model::compile("control u in [-1, 1]\nx' = u\ninit x = 1\ncost running = u^2\ncost final = 100*x^2"), c);
        REQUIRE(r.error.empty());
        CHECK(r.u.size() == 50);
        // linear dynamics, quadratic cost: unconstrained optimum is reached
        CHECK(r.success);
        CHECK(std::abs(r.x.back()) < 0.02);
    }
    SECTION("four controls on a 4-state model") {
        const auto r = nds::optimize(Model::compile(R"(
control a in [-1, 1], b in [-1, 1], c in [-1, 1], d in [-1, 1]
w' = a; x' = b; y' = c; z' = d
init w = 1, x = -1, y = 0.5, z = 0.2
cost running = 0.01*(a^2 + b^2 + c^2 + d^2)
cost final = 10*(w^2 + x^2 + y^2 + z^2)
horizon T = 2, dt = 0.02
)"),
                                     {});
        REQUIRE(r.error.empty());
        CHECK(r.success);
        CHECK(r.controls == 4);
        for (double v : r.u) CHECK(std::abs(v) <= 1.0);
        for (std::size_t i = 0; i < 4; ++i) CHECK(std::abs(r.x[100 * 4 + i]) < 0.05);
    }
}
