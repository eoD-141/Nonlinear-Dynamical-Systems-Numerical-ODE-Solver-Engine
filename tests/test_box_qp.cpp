#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include <cmath>
#include <limits>
#include <random>

#include "nds/nds.hpp"

using Catch::Matchers::WithinAbs;
using namespace nds;

namespace {
/// Global minimiser of the convex box QP by enumerating every assignment of each index to
/// {lower bound, upper bound, free}: solve the free block with the others fixed and keep
/// the feasible candidate with the lowest value.
template <std::size_t M>
Vec<double, M> brute_force(const Matrix<M>& H, const Vec<double, M>& g, const Vec<double, M>& lo,
                           const Vec<double, M>& hi) {
    std::size_t total = 1;
    for (std::size_t i = 0; i < M; ++i) total *= 3;
    double best = std::numeric_limits<double>::infinity();
    Vec<double, M> best_x{};
    for (std::size_t code = 0; code < total; ++code) {
        std::array<int, M> st{};
        std::size_t c = code;
        for (std::size_t i = 0; i < M; ++i) { st[i] = static_cast<int>(c % 3); c /= 3; }
        Vec<double, M> x{};
        std::array<std::size_t, M> fidx{};
        std::size_t nf = 0;
        for (std::size_t i = 0; i < M; ++i) {
            if (st[i] == 0) x[i] = lo[i];
            else if (st[i] == 1) x[i] = hi[i];
            else fidx[nf++] = i;
        }
        // reduced system H_ff x_f = -(g_f + H_fc x_c), solved by Gaussian elimination
        Matrix<M> Hf{};
        Vec<double, M> rhs{};
        for (std::size_t a = 0; a < nf; ++a) {
            double s = -g[fidx[a]];
            for (std::size_t j = 0; j < M; ++j)
                if (st[j] != 2) s -= H[fidx[a]][j] * x[j];
            rhs[a] = s;
            for (std::size_t b = 0; b < nf; ++b) Hf[a][b] = H[fidx[a]][fidx[b]];
        }
        for (std::size_t a = nf; a < M; ++a) Hf[a][a] = 1.0;
        const auto lu = linalg::lu_factor(Hf);
        const auto sol = linalg::lu_solve(lu, rhs);
        bool feasible = true;
        for (std::size_t a = 0; a < nf; ++a) {
            x[fidx[a]] = sol[a];
            if (sol[a] < lo[fidx[a]] - 1e-12 || sol[a] > hi[fidx[a]] + 1e-12) feasible = false;
        }
        if (!feasible) continue;
        double v = 0.0;
        for (std::size_t i = 0; i < M; ++i) {
            double hx = 0.0;
            for (std::size_t j = 0; j < M; ++j) hx += H[i][j] * x[j];
            v += x[i] * (g[i] + 0.5 * hx);
        }
        if (v < best) { best = v; best_x = x; }
    }
    return best_x;
}

template <std::size_t M>
void random_problems(unsigned seed, int count) {
    std::mt19937 rng(seed);
    std::normal_distribution<double> nd(0.0, 1.0);
    std::uniform_real_distribution<double> ud(0.1, 1.5);
    for (int trial = 0; trial < count; ++trial) {
        Matrix<M> L{}, H{};
        for (auto& row : L)
            for (auto& v : row) v = nd(rng);
        for (std::size_t i = 0; i < M; ++i)
            for (std::size_t j = 0; j < M; ++j) {
                double s = (i == j) ? 0.1 : 0.0;
                for (std::size_t k = 0; k < M; ++k) s += L[i][k] * L[j][k];
                H[i][j] = s;
            }
        Vec<double, M> g{}, lo{}, hi{}, x0{};
        for (std::size_t i = 0; i < M; ++i) {
            g[i] = 3.0 * nd(rng);
            lo[i] = -ud(rng);
            hi[i] = ud(rng);
        }
        const auto r = opt::box_qp(H, g, lo, hi, x0);
        REQUIRE(r.ok());
        const auto ref = brute_force(H, g, lo, hi);
        for (std::size_t i = 0; i < M; ++i) CHECK_THAT(r.x[i], WithinAbs(ref[i], 1e-9));
    }
}
} // namespace

TEST_CASE("Box QP matches brute-force enumeration of active sets", "[boxqp]") {
    random_problems<2>(7u, 200);
    random_problems<4>(11u, 200);
}

TEST_CASE("Box QP: unconstrained, all clamped, and the one-step lemma", "[boxqp]") {
    const Matrix<2> H{{{2.0, 0.5}, {0.5, 1.0}}};
    const double inf = std::numeric_limits<double>::infinity();
    SECTION("no active bounds = Newton solution") {
        const Vec<double, 2> g{1.0, -1.0};
        const auto r = opt::box_qp(H, g, Vec<double, 2>{-inf, -inf}, Vec<double, 2>{inf, inf}, Vec<double, 2>{});
        // H x = -g: det = 1.75, x = (-(1*1) - 0.5, 2*1 + 0.5) / 1.75 ... solved directly:
        const double det = 2.0 * 1.0 - 0.25;
        CHECK_THAT(r.x[0], WithinAbs((-1.0 * 1.0 + 0.5 * -1.0) / det, 1e-14));
        CHECK_THAT(r.x[1], WithinAbs((-2.0 * -1.0 + 0.5 * 1.0) / det, 1e-14));
        CHECK(r.is_free[0]);
        CHECK(r.is_free[1]);
    }
    SECTION("both clamped: inverse block is zero") {
        const Vec<double, 2> g{10.0, 10.0};
        const auto r = opt::box_qp(H, g, Vec<double, 2>{-1.0, -1.0}, Vec<double, 2>{1.0, 1.0}, Vec<double, 2>{});
        CHECK(r.x[0] == -1.0);
        CHECK(r.x[1] == -1.0);
        CHECK(r.status == opt::BoxQPStatus::AllClamped);
        for (const auto& row : r.H_free_inv)
            for (double v : row) CHECK(v == 0.0);
    }
    SECTION("started on the optimal clamped set: one factorisation, one Newton step") {
        // x1 clamped at its upper bound 0.2, x0 free (Tassa et al. 2014, Appendix lemma)
        const Vec<double, 2> g{0.3, -3.0};
        const Vec<double, 2> lo{-5.0, -5.0}, hi{5.0, 0.2};
        const auto ref = brute_force(H, g, lo, hi);
        REQUIRE(ref[1] == 0.2);
        const auto r = opt::box_qp(H, g, lo, hi, Vec<double, 2>{0.0, 0.2});
        CHECK(r.factorizations == 1);
        CHECK(r.iterations <= 2);   // the step, then the convergence check
        CHECK_THAT(r.x[0], WithinAbs(ref[0], 1e-14));
        CHECK(r.x[1] == 0.2);
        CHECK(r.is_free[0]);
        CHECK_FALSE(r.is_free[1]);
    }
    SECTION("indefinite free block is reported") {
        const Matrix<2> Hn{{{-1.0, 0.0}, {0.0, 1.0}}};
        const auto r = opt::box_qp(Hn, Vec<double, 2>{0.1, 0.1}, Vec<double, 2>{-inf, -inf},
                                   Vec<double, 2>{inf, inf}, Vec<double, 2>{});
        CHECK_FALSE(r.ok());
    }
}
