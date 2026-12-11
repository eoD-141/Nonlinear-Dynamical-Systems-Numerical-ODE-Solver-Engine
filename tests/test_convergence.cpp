#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include <cmath>
#include <cstdio>
#include <vector>

#include "nds/nds.hpp"

using Catch::Matchers::WithinAbs;

namespace {

/// Harmonic oscillator x'' = -x; exact solution (cos t, -sin t) from (1, 0).
struct Harmonic {
    template <class T>
    void operator()(double, const nds::Vec<T, 2>& s, nds::Vec<T, 2>& ds) const {
        ds[0] = s[1];
        ds[1] = -s[0];
    }
};

/// Non-autonomous scalar test y' = y cos t, y(0) = 1, exact y = exp(sin t).
struct ExpSin {
    template <class T>
    void operator()(double t, const nds::Vec<T, 1>& s, nds::Vec<T, 1>& ds) const {
        ds[0] = s[0] * std::cos(t);
    }
};

double err_harmonic(const nds::State<2>& x, double T) {
    return std::hypot(x[0] - std::cos(T), x[1] + std::sin(T));
}

/// Observed order p from errors at h, h/2, h/4, ... : p_k = log2(e_k / e_{k+1}).
std::vector<double> observed_orders(const std::vector<double>& e) {
    std::vector<double> p;
    for (std::size_t k = 0; k + 1 < e.size(); ++k) p.push_back(std::log2(e[k] / e[k + 1]));
    return p;
}

void print_table(const char* name, double h0, const std::vector<double>& e) {
    auto p = observed_orders(e);
    std::printf("\n%s\n%10s %14s %8s\n", name, "h", "global error", "order");
    for (std::size_t k = 0; k < e.size(); ++k)
        std::printf("%10.5f %14.6e %8s\n", h0 / std::pow(2.0, double(k)), e[k],
                    k ? (std::to_string(p[k - 1]).substr(0, 5)).c_str() : "-");
}

} // namespace

TEST_CASE("RK4 is 4th order", "[convergence][rk4]") {
    const double T = 10.0, h0 = 0.2;
    std::vector<double> e;
    for (int k = 0; k < 5; ++k) {
        nds::State<2> x{1.0, 0.0};
        nds::RK4(h0 / std::pow(2.0, k)).integrate(Harmonic{}, 0.0, T, x);
        e.push_back(err_harmonic(x, T));
    }
    print_table("RK4, harmonic oscillator, T = 10", h0, e);
    for (double p : observed_orders(e)) REQUIRE_THAT(p, WithinAbs(4.0, 0.1));
}

TEST_CASE("Dormand-Prince 5th-order solution is 5th order at fixed step", "[convergence][dp45]") {
    // h0 = 0.1: at h = 0.2 the error is still pre-asymptotic (observed p ~ 5.3).
    const double T = 2.0, h0 = 0.1;
    nds::DormandPrince45 dp;
    std::vector<double> e;
    for (int k = 0; k < 4; ++k) {
        const double h = h0 / std::pow(2.0, k);
        nds::State<1> x{1.0}, k1, k7, xn, er;
        nds::SolverStats s;
        double t = 0.0;
        const int n = static_cast<int>(std::lround(T / h));
        ExpSin f;
        f(t, x, k1);
        for (int i = 0; i < n; ++i) {
            dp.step(f, t, x, k1, h, xn, k7, er, s);
            x = xn; k1 = k7; t += h;   // FSAL
        }
        e.push_back(std::abs(x[0] - std::exp(std::sin(T))));
    }
    print_table("DP5 (fixed step), y' = y cos t, T = 2", h0, e);
    for (double p : observed_orders(e)) REQUIRE_THAT(p, WithinAbs(5.0, 0.2));
}

TEST_CASE("Dormand-Prince adaptive error tracks the tolerance", "[convergence][dp45]") {
    const double T = 20.0;
    double prev = 1.0;
    std::printf("\nDP45 adaptive, harmonic oscillator, T = 20\n%8s %8s %10s %14s\n", "rtol", "steps", "f_evals", "global error");
    for (double tol : {1e-4, 1e-6, 1e-8, 1e-10}) {
        nds::SolverOptions o;
        o.rtol = tol; o.atol = tol;
        nds::State<2> x{1.0, 0.0};
        const auto s = nds::DormandPrince45(o).integrate(Harmonic{}, 0.0, T, x);
        const double e = err_harmonic(x, T);
        std::printf("%8.0e %8zu %10zu %14.6e\n", tol, s.accepted, s.f_evals, e);
        REQUIRE(s.success);
        REQUIRE(e < prev);
        REQUIRE(e < 1000.0 * tol);
        // FSAL accounting: 1 initial f + 1 in HINIT + 6 per attempted step
        REQUIRE(s.f_evals == 2 + 6 * s.steps);
        prev = e;
    }
}

TEST_CASE("Crank-Nicolson is 2nd order and Backward Euler 1st order", "[convergence][implicit]") {
    const double T = 2.0, h0 = 0.1;
    for (double theta : {0.5, 1.0}) {
        std::vector<double> e;
        for (int k = 0; k < 5; ++k) {
            nds::SolverOptions o;
            o.rtol = 1e-13; o.atol = 1e-13;   // tight Newton so solver error dominates
            nds::State<1> x{1.0};
            const auto s = nds::ThetaMethod(theta, h0 / std::pow(2.0, k), o).integrate(ExpSin{}, 0.0, T, x);
            REQUIRE(s.success);
            e.push_back(std::abs(x[0] - std::exp(std::sin(T))));
        }
        print_table(theta == 0.5 ? "Crank-Nicolson, y' = y cos t" : "Backward Euler, y' = y cos t", h0, e);
        const double expected = theta == 0.5 ? 2.0 : 1.0;
        for (double p : observed_orders(e)) REQUIRE_THAT(p, WithinAbs(expected, 0.1));
    }
}
