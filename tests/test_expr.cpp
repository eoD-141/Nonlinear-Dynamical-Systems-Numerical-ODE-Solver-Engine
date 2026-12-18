#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include <cmath>
#include <numbers>
#include <random>
#include <string>

#include "nds/nds.hpp"

using Catch::Matchers::ContainsSubstring;
using Catch::Matchers::WithinAbs;
using Catch::Matchers::WithinRel;
using nds::expr::CompileError;
using nds::expr::Model;

namespace {

/// Value of x' for a one-state model "x' = <expr>" at x = xv, t = tv.
double rhs(const std::string& expr, double xv = 0.0, double tv = 0.0, const std::string& pre = "") {
    const Model m = Model::compile(pre + "\nx' = " + expr + "\n");
    double dx = 0.0;
    m.eval(tv, &xv, &dx);
    return dx;
}

/// First diagnostic of a model that must fail to compile.
nds::expr::Diagnostic first_error(const std::string& src) {
    try {
        (void)Model::compile(src);
    } catch (const CompileError& e) {
        REQUIRE(!e.diagnostics.empty());
        return e.diagnostics.front();
    }
    FAIL("expected a compile error for: " << src);
    return {};
}

template <std::size_t N>
nds::State<N> random_state(std::mt19937_64& g, double scale) {
    std::uniform_real_distribution<double> u(-scale, scale);
    nds::State<N> x;
    for (auto& v : x) v = u(g);
    return x;
}

} // namespace

TEST_CASE("Operator precedence and associativity", "[expr][parser]") {
    REQUIRE(rhs("2^3^2") == 512.0);          // right-associative
    REQUIRE(rhs("-x^2", 3.0) == -9.0);        // ^ binds tighter than unary minus
    REQUIRE(rhs("(-x)^2", 3.0) == 9.0);
    REQUIRE(rhs("2*-3") == -6.0);
    REQUIRE(rhs("2^-1") == 0.5);
    REQUIRE(rhs("1 + 2*3") == 7.0);
    REQUIRE(rhs("(1 + 2)*3") == 9.0);
    REQUIRE(rhs("1/2/2") == 0.25);            // left-associative
    REQUIRE(rhs("10 - 2 - 3") == 5.0);
    REQUIRE(rhs("2**3") == 8.0);              // ** is ^
    REQUIRE(rhs("--x", 4.0) == 4.0);
    REQUIRE(rhs("+x", 4.0) == 4.0);
    REQUIRE(rhs("1.5e2 + .5 + 2E-1") == 150.7);
    REQUIRE(rhs("x^0.5", 4.0) == 2.0);
    REQUIRE(rhs("x^y", 2.0, 0.0, "param y = 3") == 8.0);
}

TEST_CASE("Functions, constants and time", "[expr][parser]") {
    REQUIRE_THAT(rhs("sin(pi/2) + cos(0) + exp(0) + log(1) + sqrt(4)"), WithinAbs(5.0, 1e-15));
    REQUIRE(rhs("abs(-2) + sign(-3) + sign(0) + min(1, 2) + max(1, 2)") == 2.0 - 1.0 + 0.0 + 1.0 + 2.0);
    REQUIRE_THAT(rhs("atan2(1, 1)"), WithinAbs(std::numbers::pi / 4, 1e-15));
    REQUIRE_THAT(rhs("pow(2, 10) + tanh(0) + sinh(0) + cosh(0) + asin(0) + acos(1) + atan(0) + tan(0)"), WithinAbs(1025.0, 1e-12));
    REQUIRE(rhs("t^2", 0.0, 3.0) == 9.0);
    REQUIRE(rhs("k*x", 2.0, 0.0, "param a = 2, k = a*3") == 12.0);   // later params use earlier ones
}

TEST_CASE("Comments, separators and lets", "[expr][parser]") {
    const Model m = Model::compile(R"(
        # comment line
        param k = 2   // trailing comment
        let s = x + y ; let p = s*k
        x' = p ; y' = -x
        init x = 1, y = 2
    )");
    REQUIRE(m.dim() == 2);
    REQUIRE(m.state_names() == std::vector<std::string>{"x", "y"});
    const double x[2] = {1.0, 2.0};
    double dx[2];
    m.eval(0.0, x, dx);
    REQUIRE(dx[0] == 6.0);
    REQUIRE(dx[1] == -1.0);
    REQUIRE(m.initial_state() == std::vector<double>{1.0, 2.0});
    REQUIRE(m.warnings().empty());
}

TEST_CASE("Error messages carry line and column", "[expr][errors]") {
    auto d = first_error("x' = x +\n");
    REQUIRE(d.pos.line == 1);
    REQUIRE_THAT(d.message, ContainsSubstring("expected a number"));

    d = first_error("param a = 1\nx' = rhoo*x\n");
    REQUIRE(d.pos.line == 2);
    REQUIRE(d.pos.col == 6);
    REQUIRE_THAT(d.message, ContainsSubstring("unknown name 'rhoo'"));

    d = first_error("x' = foo(x)\n");
    REQUIRE_THAT(d.message, ContainsSubstring("unknown function 'foo'"));
    d = first_error("x' = atan2(x)\n");
    REQUIRE_THAT(d.message, ContainsSubstring("takes 2 arguments, got 1"));
    d = first_error("x' = (x + 1\n");
    REQUIRE_THAT(d.message, ContainsSubstring("expected ')'"));
    d = first_error("x' = 2 $ 3\n");
    REQUIRE(d.pos.col == 8);
    REQUIRE_THAT(d.message, ContainsSubstring("unexpected character '$'"));
    d = first_error("x = 3\n");
    REQUIRE_THAT(d.message, ContainsSubstring("is not a statement"));
    d = first_error("x'' = -x\n");
    REQUIRE_THAT(d.message, ContainsSubstring("second-order"));
    d = first_error("x' = y'\ny' = x\n");
    REQUIRE_THAT(d.message, ContainsSubstring("left of '='"));
    d = first_error("x' = 1 2\n");
    REQUIRE_THAT(d.message, ContainsSubstring("after the end of the statement"));
}

TEST_CASE("Checker: definitions", "[expr][errors]") {
    REQUIRE_THAT(first_error("param a = 1\n").message, ContainsSubstring("no equations"));
    REQUIRE_THAT(first_error("x' = 1\nx' = 2\n").message, ContainsSubstring("already defined"));
    REQUIRE_THAT(first_error("param x = 1\nx' = 2\n").message, ContainsSubstring("already defined"));
    REQUIRE_THAT(first_error("t' = 1\n").message, ContainsSubstring("reserved"));
    REQUIRE_THAT(first_error("sin' = 1\n").message, ContainsSubstring("function name"));
    REQUIRE_THAT(first_error("param a = b, b = 1\nx' = a\n").message, ContainsSubstring("defined before use"));
    REQUIRE_THAT(first_error("param a = x\nx' = a\n").message, ContainsSubstring("not a parameter"));
    REQUIRE_THAT(first_error("x' = 1\ninit y = 2\n").message, ContainsSubstring("not a state"));
    REQUIRE_THAT(first_error("x' = 1\ninit x = 1, x = 2\n").message, ContainsSubstring("given twice"));
    REQUIRE_THAT(first_error("x' = 1\ninit x = 1/0\n").message, ContainsSubstring("not a finite number"));
    REQUIRE_THAT(first_error("let a = b\nlet b = 1\nx' = a\n").message, ContainsSubstring("unknown name 'b'"));
    // several errors are reported together
    try {
        (void)Model::compile("x' = q\ny' = r\n");
        FAIL("expected errors");
    } catch (const CompileError& e) {
        REQUIRE(e.diagnostics.size() == 2);
    }
    // a missing initial value is a warning, not an error
    const Model m = Model::compile("x' = -x\n");
    REQUIRE(m.warnings().size() == 1);
    REQUIRE(m.initial_state()[0] == 0.0);
}

TEST_CASE("Parameter overrides", "[expr]") {
    const Model m = Model::compile("param a = 1, b = a*2\nx' = b\n", {{"a", 5.0}});
    REQUIRE(m.param_values() == std::vector<double>{5.0, 10.0});
    REQUIRE_THROWS_AS(Model::compile("x' = 1\n", {{"nope", 1.0}}), CompileError);
}

TEST_CASE("Typed-in models equal the compiled systems, values and Jacobians", "[expr][autodiff]") {
    std::mt19937_64 g(7);
    const Model lz = Model::compile(nds::expr::find_preset("lorenz")->source);
    const Model vdp = Model::compile(nds::expr::find_preset("vanderpol")->source);
    const nds::systems::Lorenz L;
    const nds::systems::VanDerPol V{500.0};
    for (int k = 0; k < 20; ++k) {
        const auto x3 = random_state<3>(g, 20.0);
        nds::State<3> a, b;
        L(0.0, x3, a);
        nds::RuntimeSystem<3>{&lz}(0.0, x3, b);
        for (std::size_t i = 0; i < 3; ++i) REQUIRE(a[i] == b[i]);   // same operations, bit-identical
        const auto Ja = nds::jacobian<3>(L, 0.0, x3);
        const auto Jb = nds::jacobian<3>(nds::RuntimeSystem<3>{&lz}, 0.0, x3);
        for (std::size_t i = 0; i < 3; ++i)
            for (std::size_t j = 0; j < 3; ++j) REQUIRE_THAT(Jb[i][j], WithinAbs(Ja[i][j], 1e-14 * (1 + std::abs(Ja[i][j]))));

        const auto x2 = random_state<2>(g, 3.0);
        const auto Va = nds::jacobian<2>(V, 0.0, x2);
        const auto Vb = nds::jacobian<2>(nds::RuntimeSystem<2>{&vdp}, 0.0, x2);
        for (std::size_t i = 0; i < 2; ++i)
            for (std::size_t j = 0; j < 2; ++j) REQUIRE_THAT(Vb[i][j], WithinAbs(Va[i][j], 1e-14 * (1 + std::abs(Va[i][j]))));
    }
}

TEST_CASE("Dual derivatives of every function match finite differences", "[expr][autodiff]") {
    const Model m = Model::compile(R"(
        a' = sin(a) + cos(b) * tan(a/3) + exp(b/4) + log(2 + a^2) + sqrt(3 + b^2)
        b' = abs(a - 2) + tanh(b) + sinh(a/2) + cosh(b/3) + asin(a/5) + acos(b/5) + atan(a*b)
        c' = atan2(a, b + 3) + min(a, b) + max(a, c) + pow(2 + a^2, b/3) + a^-2 + c^1.7 + t*a
    )");
    const nds::State<3> x{0.7, -0.4, 1.3};
    const auto J = nds::jacobian<3>(nds::RuntimeSystem<3>{&m}, 0.5, x);
    for (std::size_t j = 0; j < 3; ++j) {
        const double h = 1e-6;
        nds::State<3> xp = x, xm = x, fp, fm;
        xp[j] += h;
        xm[j] -= h;
        nds::RuntimeSystem<3>{&m}(0.5, xp, fp);
        nds::RuntimeSystem<3>{&m}(0.5, xm, fm);
        for (std::size_t i = 0; i < 3; ++i) REQUIRE_THAT(J[i][j], WithinAbs((fp[i] - fm[i]) / (2 * h), 1e-7));
    }
}

TEST_CASE("nds::run reproduces the v0.1 Lorenz DP45 run exactly", "[expr][runtime]") {
    // examples/lorenz_and_vanderpol: Lorenz, DP45, rtol 1e-8, atol 1e-10, T = 50 -> 5483 accepted,
    // 35 rejected, 33110 f evaluations (README v0.1 benchmark table).
    const Model lz = Model::compile(nds::expr::find_preset("lorenz")->source);
    nds::RunConfig c;
    c.solver = nds::SolverKind::DP45;
    c.t1 = 50.0;
    c.rtol = 1e-8;
    c.atol = 1e-10;
    std::vector<double> last;
    const auto r = nds::run(lz, c, {}, [&](double, const double* x, std::size_t n) { last.assign(x, x + n); return true; });
    REQUIRE(r.error.empty());
    REQUIRE(r.stats.accepted == 5483);
    REQUIRE(r.stats.rejected == 35);
    REQUIRE(r.stats.f_evals == 33110);

    nds::State<3> x{1, 1, 1};
    nds::SolverOptions o;
    o.rtol = 1e-8; o.atol = 1e-10;
    nds::DormandPrince45(o).integrate(nds::systems::Lorenz{}, 0.0, 50.0, x);
    for (std::size_t i = 0; i < 3; ++i) REQUIRE(last[i] == x[i]);
}

TEST_CASE("Every solver runs a typed-in model", "[expr][runtime]") {
    const Model kep = Model::compile(nds::expr::find_preset("kepler")->source);
    REQUIRE(kep.partitioned());
    for (const auto& s : nds::solver_table) {
        nds::RunConfig c;
        c.solver = s.kind;
        c.t1 = 2 * std::numbers::pi;   // one orbit
        c.h = 1e-3;
        c.rtol = c.atol = 1e-10;
        std::vector<double> last;
        const auto r = nds::run(kep, c, {}, [&](double, const double* x, std::size_t n) { last.assign(x, x + n); return true; });
        INFO(s.key);
        REQUIRE(r.error.empty());
        REQUIRE(r.stats.success);
        // back at the start after one period: q = (0.4, 0)
        // order 1: 5e-2; order 2 (CN, midpoint, Verlet): 1e-3; order >= 4: 1e-4
        double tol = 1e-4;
        if (s.kind == nds::SolverKind::BackwardEuler) tol = 5e-2;
        else if (s.kind == nds::SolverKind::Midpoint || s.kind == nds::SolverKind::Verlet || s.kind == nds::SolverKind::CrankNicolson) tol = 1e-3;
        REQUIRE_THAT(last[0], WithinAbs(0.4, tol));
        REQUIRE_THAT(last[1], WithinAbs(0.0, tol));
    }
}

TEST_CASE("Dispatcher limits, validation and cancel", "[expr][runtime]") {
    // N = 12 works, N = 13 is rejected with a clear message
    std::string src12, src13;
    for (int i = 0; i < 13; ++i) {
        const std::string line = "x" + std::to_string(i) + "' = -x" + std::to_string(i) + "\n";
        if (i < 12) src12 += line;
        src13 += line;
    }
    const Model m12 = Model::compile(src12 + "init x0 = 1\n");
    nds::RunConfig c;
    c.t1 = 1.0;
    std::vector<double> last;
    auto r = nds::run(m12, c, {}, [&](double, const double* x, std::size_t n) { last.assign(x, x + n); return true; });
    REQUIRE(r.error.empty());
    REQUIRE_THAT(last[0], WithinRel(std::exp(-1.0), 1e-5));
    const Model m13 = Model::compile(src13);
    r = nds::run(m13, c);
    REQUIRE_THAT(r.error, ContainsSubstring("supports 1 to 12"));

    const Model one = Model::compile("x' = -x\ninit x = 1\n");
    r = nds::run(one, c);
    REQUIRE(r.error.empty());
    REQUIRE(r.stats.success);

    // Verlet on a non-partitioned model
    c.solver = nds::SolverKind::Verlet;
    r = nds::run(Model::compile(nds::expr::find_preset("lorenz")->source), c);
    REQUIRE_THAT(r.error, ContainsSubstring("partitioned"));
    // too many fixed steps
    c.solver = nds::SolverKind::RK4;
    c.h = 1e-12;
    r = nds::run(one, c);
    REQUIRE_THAT(r.error, ContainsSubstring("would need"));

    // cancel after 10 observer calls
    c.h = 1e-3;
    int calls = 0;
    r = nds::run(one, c, {}, [&](double, const double*, std::size_t) { return ++calls < 10; });
    REQUIRE(r.cancelled);
    REQUIRE(calls == 10);
}

TEST_CASE("Partitioned detection", "[expr]") {
    REQUIRE(Model::compile(nds::expr::find_preset("pendulum")->source).partitioned());
    REQUIRE_FALSE(Model::compile(nds::expr::find_preset("vanderpol")->source).partitioned());
    REQUIRE_FALSE(Model::compile(nds::expr::find_preset("double_pendulum")->source).partitioned());
    REQUIRE_FALSE(Model::compile("q' = p\np' = -q + cos(t)\n").partitioned());   // explicit t
    REQUIRE_FALSE(Model::compile("q' = p + q\np' = -q\n").partitioned());
}

TEST_CASE("All presets compile and their equilibria can be analysed", "[expr][presets]") {
    for (const auto& p : nds::expr::presets) {
        INFO(p.name);
        const Model m = Model::compile(p.source);
        REQUIRE(m.dim() >= 2);
        REQUIRE(m.warnings().empty());
        REQUIRE(nds::find_solver(p.solver) != nullptr);
    }
    const Model lz = Model::compile(nds::expr::find_preset("lorenz")->source);
    const auto e = nds::find_equilibrium(lz, {8.0, 8.0, 27.0});
    REQUIRE(e.converged);
    REQUIRE(e.type == nds::EquilibriumType::SaddleFocus);
    REQUIRE_THAT(e.x[2], WithinRel(27.0, 1e-12));
}

TEST_CASE("Typed-in double pendulum matches the compiled Lagrangian form", "[expr][presets]") {
    const Model m = Model::compile(nds::expr::find_preset("double_pendulum")->source);
    const nds::systems::DoublePendulumLagrangian dl;
    std::mt19937_64 g(3);
    for (int k = 0; k < 10; ++k) {
        const auto x = random_state<4>(g, 3.0);
        nds::State<4> a, b;
        dl(0.0, x, a);
        nds::RuntimeSystem<4>{&m}(0.0, x, b);
        for (std::size_t i = 0; i < 4; ++i) REQUIRE_THAT(b[i], WithinAbs(a[i], 1e-12 * (1 + std::abs(a[i]))));
    }
}
