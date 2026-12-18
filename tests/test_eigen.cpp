#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include <algorithm>
#include <cmath>
#include <complex>
#include <random>

#include "nds/nds.hpp"

using Catch::Matchers::WithinAbs;
using Catch::Matchers::WithinRel;

namespace {

/// Companion matrix of the monic polynomial with the given roots (real and complex-conjugate
/// pairs). Its eigenvalues are exactly those roots.
template <std::size_t N>
nds::Matrix<N> companion(const std::array<std::complex<double>, N>& roots) {
    std::array<std::complex<double>, N + 1> c{};   // coefficients, c[k] multiplies x^k
    c[0] = 1.0;
    for (std::size_t r = 0; r < N; ++r) {           // multiply by (x - root_r)
        for (std::size_t k = r + 1; k-- > 0;) {
            c[k + 1] += c[k];
            c[k] *= -roots[r];
        }
    }
    // after the loop c[N] = 1 (leading); rebuild as x^N + a_{N-1} x^{N-1} + ... + a_0
    nds::Matrix<N> C{};
    for (std::size_t i = 1; i < N; ++i) C[i][i - 1] = 1.0;
    for (std::size_t i = 0; i < N; ++i) C[i][N - 1] = -c[i].real();
    return C;
}

template <std::size_t N>
bool contains(const nds::EigenResult<N>& e, std::complex<double> z, double tol) {
    return std::any_of(e.values.begin(), e.values.end(), [&](auto v) { return std::abs(v - z) <= tol; });
}

} // namespace

TEST_CASE("Lorenz Jacobian eigenvalues at the origin and at C+", "[eigen]") {
    const double s = 10.0, r = 28.0, b = 8.0 / 3.0;
    const nds::Matrix<3> J0{{{-s, s, 0.0}, {r, -1.0, 0.0}, {0.0, 0.0, -b}}};
    const auto e0 = nds::eigenvalues<3>(J0);
    REQUIRE(e0.converged);
    // characteristic polynomial (l + b)(l^2 + 11 l - 270): l = (-11 +- sqrt(1201))/2, -8/3
    REQUIRE_THAT(e0.values[0].real(), WithinRel((-11.0 + std::sqrt(1201.0)) / 2.0, 1e-13));
    REQUIRE_THAT(e0.values[1].real(), WithinRel(-b, 1e-13));
    REQUIRE_THAT(e0.values[2].real(), WithinRel((-11.0 - std::sqrt(1201.0)) / 2.0, 1e-13));
    for (const auto& v : e0.values) REQUIRE(v.imag() == 0.0);

    const double c = std::sqrt(b * (r - 1.0));
    const nds::Matrix<3> Jc{{{-s, s, 0.0}, {1.0, -1.0, -c}, {c, c, -b}}};
    const auto ec = nds::eigenvalues<3>(Jc);
    REQUIRE(ec.converged);
    // cross-checked with numpy.linalg.eigvals
    REQUIRE(contains(ec, {0.0939556239646844, 10.1945052209278}, 1e-10));
    REQUIRE(contains(ec, {0.0939556239646844, -10.1945052209278}, 1e-10));
    REQUIRE(contains(ec, {-13.854577914596, 0.0}, 1e-10));
}

TEST_CASE("Companion matrices with known roots", "[eigen]") {
    using C = std::complex<double>;
    {
        const std::array<C, 4> roots{C{1, 2}, C{1, -2}, C{-3, 0}, C{0.5, 0}};
        const auto e = nds::eigenvalues<4>(companion<4>(roots));
        REQUIRE(e.converged);
        for (auto z : roots) REQUIRE(contains(e, z, 1e-10));
    }
    {
        const std::array<C, 6> roots{C{-1, 0}, C{-2, 0}, C{-3, 0}, C{0, 1}, C{0, -1}, C{4, 0}};
        const auto e = nds::eigenvalues<6>(companion<6>(roots));
        REQUIRE(e.converged);
        for (auto z : roots) REQUIRE(contains(e, z, 1e-9));
    }
    {   // double root: accuracy degrades to ~sqrt(eps)
        const std::array<C, 3> roots{C{2, 0}, C{2, 0}, C{-1, 0}};
        const auto e = nds::eigenvalues<3>(companion<3>(roots));
        REQUIRE(e.converged);
        for (auto z : roots) REQUIRE(contains(e, z, 1e-6));
    }
}

TEST_CASE("Special matrices", "[eigen]") {
    // already triangular
    const auto t = nds::eigenvalues<3>(nds::Matrix<3>{{{1, 2, 3}, {0, 4, 5}, {0, 0, 6}}});
    REQUIRE(t.values[0].real() == 6.0);
    REQUIRE(t.values[2].real() == 1.0);
    // rotation generator: +-i
    const auto r = nds::eigenvalues<2>(nds::Matrix<2>{{{0, -1}, {1, 0}}});
    REQUIRE_THAT(r.values[0].imag(), WithinAbs(1.0, 1e-15));
    REQUIRE_THAT(r.values[1].imag(), WithinAbs(-1.0, 1e-15));
    // zero matrix
    const auto z = nds::eigenvalues<4>(nds::Matrix<4>{});
    for (const auto& v : z.values) REQUIRE(std::abs(v) == 0.0);
    // 1x1
    const auto o = nds::eigenvalues<1>(nds::Matrix<1>{{{-7.5}}});
    REQUIRE(o.values[0].real() == -7.5);
    // cyclic permutation (all |lambda| = 1, a classic hard case for unshifted QR)
    nds::Matrix<5> P{};
    for (std::size_t i = 0; i < 5; ++i) P[(i + 1) % 5][i] = 1.0;
    const auto p = nds::eigenvalues<5>(P);
    REQUIRE(p.converged);
    for (const auto& v : p.values) REQUIRE_THAT(std::abs(v), WithinAbs(1.0, 1e-12));
}

TEST_CASE("Random matrices: sum = trace, product = det", "[eigen]") {
    std::mt19937_64 rng(12345);
    std::normal_distribution<double> nd;
    auto run = [&](auto tag) {
        constexpr std::size_t N = decltype(tag)::value;
        for (int trial = 0; trial < 50; ++trial) {
            nds::Matrix<N> A;
            for (auto& row : A)
                for (auto& v : row) v = nd(rng);
            const auto e = nds::eigenvalues<N>(A);
            REQUIRE(e.converged);
            std::complex<double> sum = 0.0, prod = 1.0;
            for (const auto& v : e.values) { sum += v; prod *= v; }
            double tr = 0.0;
            for (std::size_t i = 0; i < N; ++i) tr += A[i][i];
            const auto lu = nds::linalg::lu_factor(A);
            double det = 1.0;
            for (std::size_t i = 0; i < N; ++i) det *= lu.a[i][i];
            std::size_t swaps = 0;                       // parity of the pivot permutation
            auto piv = lu.piv;
            for (std::size_t i = 0; i < N; ++i)
                while (piv[i] != i) { std::swap(piv[i], piv[piv[i]]); ++swaps; }
            if (swaps % 2) det = -det;
            REQUIRE_THAT(sum.real(), WithinAbs(tr, 1e-10 * (1.0 + std::abs(tr))));
            REQUIRE_THAT(sum.imag(), WithinAbs(0.0, 1e-10));
            REQUIRE_THAT(prod.real(), WithinAbs(det, 1e-9 * (1.0 + std::abs(det))));
            REQUIRE_THAT(prod.imag(), WithinAbs(0.0, 1e-9 * (1.0 + std::abs(det))));
        }
    };
    run(std::integral_constant<std::size_t, 2>{});
    run(std::integral_constant<std::size_t, 3>{});
    run(std::integral_constant<std::size_t, 5>{});
    run(std::integral_constant<std::size_t, 8>{});
    run(std::integral_constant<std::size_t, 10>{});
}
