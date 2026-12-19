// SPDX-License-Identifier: MIT
#pragma once
/// \file chaos/lyapunov.hpp
/// Lyapunov exponents of x' = f(t, x) by the standard discrete-QR method (v0.4).
///
/// Method (Benettin, Galgani, Giorgilli & Strelcyn, Meccanica 15 (1980) 9-20 and 21-30;
/// Shimada & Nagashima 1979; as described in Ch. Skokos, Lect. Notes Phys. 790 (2010) 63-135,
/// sec. 6, eqs. 76 and 79):
///   1. integrate the orbit together with K deviation vectors w_j' = J(t, x) w_j,
///   2. every tau time units orthonormalize w_1..w_K (Gram-Schmidt) and keep the norms r_jj,
///   3. lambda_j ~ (1 / (m tau)) sum_i ln r_jj^(i) after m renormalizations.
///
/// J w_j is computed with one forward-mode Dual sweep seeded with w_j, so the Jacobian is
/// never formed: K sweeps per right-hand-side evaluation (K = N for the full spectrum,
/// K = 1 for the largest exponent only).
///
/// Orthonormalization is modified Gram-Schmidt applied twice. Geist, Parlitz & Lauterborn
/// (Prog. Theor. Phys. 83 (1990) 875-893, sec. 6) found the choice among discrete QR methods
/// "not critical" for flows and recommend repeated Gram-Schmidt or Householder for extreme
/// contraction; continuous QR methods are not recommended there.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <stdexcept>
#include <vector>

#include "../autodiff.hpp"
#include "../integrators.hpp"
#include "../types.hpp"

namespace nds::chaos {

enum class LyapunovSolver { DP45, RK4 };

struct LyapunovOptions {
    double t_transient = 100.0;   ///< orbit integrated first; nothing accumulated
    double t_total = 1.0e4;       ///< averaging time after the transient
    double tau = 1.0;             ///< renormalization interval (rounded so t_total is a whole number of intervals)
    LyapunovSolver solver = LyapunovSolver::DP45;
    double h = 0.01;              ///< RK4 step
    SolverOptions ode = [] { SolverOptions o; o.rtol = 1e-10; o.atol = 1e-12; return o; }();
    std::size_t max_history = 4000;  ///< convergence rows kept (evenly strided)
    std::size_t blocks = 10;         ///< batch-means blocks for the error estimate
    std::uint64_t seed = 12345;      ///< initial deviation vectors (fixed for reproducibility)
};

template <std::size_t N>
struct LyapunovResult {
    std::size_t k = 0;                         ///< number of exponents computed
    std::array<double, N> exponents{};         ///< first k valid, in QR order (descending once converged)
    std::array<double, N> std_error{};         ///< batch-means standard error of each exponent
    double sum = 0.0;                          ///< sum of the k exponents
    double kaplan_yorke = std::numeric_limits<double>::quiet_NaN();  ///< full spectrum only
    std::vector<double> t;                     ///< averaging time at each history row
    std::vector<std::array<double, N>> history;///< running estimates at each history row
    double orthogonality_error = 0.0;          ///< max |Q^T Q - I| seen after renormalization
    State<N> x_final{};                        ///< orbit at the end
    SolverStats stats;                         ///< summed over all segments (transient included)
    std::size_t renormalizations = 0;
    std::size_t jvp_sweeps = 0;                ///< Dual sweeps (each = one J w product)
    bool success = true;
    bool cancelled = false;
};

/// Called after every renormalization with the fraction done (0..1). Return false to cancel.
using ProgressFn = std::function<bool(double)>;

namespace detail {

/// Orbit plus K deviation vectors as one state of size N (1 + K): y = (x, w_1, ..., w_K).
template <std::size_t N, std::size_t K, class F>
struct Variational {
    const F* f;
    void operator()(double t, const State<N * (K + 1)>& y, State<N * (K + 1)>& dy) const {
        Vec<Dual<double>, N> xd{}, fd{};
        for (std::size_t j = 0; j < K; ++j) {
            for (std::size_t i = 0; i < N; ++i) xd[i] = Dual<double>(y[i], y[N * (j + 1) + i]);
            (*f)(t, xd, fd);
            if (j == 0)
                for (std::size_t i = 0; i < N; ++i) dy[i] = fd[i].v;
            for (std::size_t i = 0; i < N; ++i) dy[N * (j + 1) + i] = fd[i].d;
        }
    }
};

inline void add_stats(SolverStats& a, const SolverStats& b) {
    a.steps += b.steps;
    a.accepted += b.accepted;
    a.rejected += b.rejected;
    a.f_evals += b.f_evals;
    a.jac_evals += b.jac_evals;
    a.newton_iters += b.newton_iters;
    a.lu_factorizations += b.lu_factorizations;
    a.newton_failures += b.newton_failures;
    a.h_min_used = std::min(a.h_min_used, b.h_min_used);
    a.h_max_used = std::max(a.h_max_used, b.h_max_used);
    a.success = a.success && b.success;
}

/// Integrate [t0, t1] with the chosen solver; `h_carry` (DP45 only) is the step to start with
/// and is updated to the last full (unclamped) step.
template <std::size_t M, class G>
SolverStats segment(const G& g, double t0, double t1, State<M>& y, const LyapunovOptions& o, double& h_carry) {
    if (o.solver == LyapunovSolver::RK4) return RK4(o.h).integrate(g, t0, t1, y);
    SolverOptions so = o.ode;
    so.h0 = h_carry;
    double tp = t0, tl = t0, hl = 0.0;
    auto obs = [&](double t, const State<M>&) {
        if (t != tl) { hl = tl - tp; tp = tl; tl = t; }
    };
    const SolverStats s = DormandPrince45(so).integrate(g, t0, t1, y, obs);
    // tl - tp is the clamped last step; the one before it is a controller-chosen step
    if (hl > 0.0) h_carry = hl;
    else if (tl > tp) h_carry = tl - tp;
    return s;
}

/// Small deterministic generator (SplitMix64) for the initial deviation vectors.
inline double unit_random(std::uint64_t& s) {
    std::uint64_t z = (s += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    z ^= z >> 31;
    return static_cast<double>(z >> 11) * (1.0 / 9007199254740992.0) * 2.0 - 1.0;
}

/// Modified Gram-Schmidt, applied twice, on the K vectors stored in y[N .. N(K+1)).
/// Returns ln r_jj in `logr`; the vectors are replaced by the orthonormal Q.
template <std::size_t N, std::size_t K>
bool reorthonormalize(State<N * (K + 1)>& y, std::array<double, K>& logr) {
    auto v = [&](std::size_t j, std::size_t i) -> double& { return y[N * (j + 1) + i]; };
    std::array<double, K> rjj{};
    for (std::size_t j = 0; j < K; ++j) {
        for (int pass = 0; pass < 2; ++pass) {
            for (std::size_t q = 0; q < j; ++q) {
                double d = 0.0;
                for (std::size_t i = 0; i < N; ++i) d += v(q, i) * v(j, i);
                for (std::size_t i = 0; i < N; ++i) v(j, i) -= d * v(q, i);
            }
        }
        double nrm = 0.0;
        for (std::size_t i = 0; i < N; ++i) nrm += v(j, i) * v(j, i);
        nrm = std::sqrt(nrm);
        if (!(nrm > 0.0) || !std::isfinite(nrm)) return false;
        for (std::size_t i = 0; i < N; ++i) v(j, i) /= nrm;
        rjj[j] = nrm;
    }
    for (std::size_t j = 0; j < K; ++j) logr[j] = std::log(rjj[j]);
    return true;
}

template <std::size_t N, std::size_t K>
double orthogonality_error(const State<N * (K + 1)>& y) {
    double e = 0.0;
    for (std::size_t a = 0; a < K; ++a)
        for (std::size_t b = 0; b <= a; ++b) {
            double d = 0.0;
            for (std::size_t i = 0; i < N; ++i) d += y[N * (a + 1) + i] * y[N * (b + 1) + i];
            e = std::max(e, std::abs(d - (a == b ? 1.0 : 0.0)));
        }
    return e;
}

} // namespace detail

/// Kaplan-Yorke dimension from exponents sorted in descending order:
/// D = j + (l_1 + ... + l_j) / |l_{j+1}|, j the largest index with a non-negative partial sum.
template <std::size_t N>
double kaplan_yorke_dimension(std::array<double, N> l) {
    std::sort(l.begin(), l.end(), [](double a, double b) { return a > b; });
    double s = 0.0;
    std::size_t j = 0;
    while (j < N && s + l[j] >= 0.0) { s += l[j]; ++j; }
    if (j == 0) return 0.0;
    if (j == N) return static_cast<double>(N);
    return static_cast<double>(j) + s / std::abs(l[j]);
}

/// The K largest Lyapunov exponents of f from (t0, x0). K = N gives the full spectrum.
template <std::size_t K, std::size_t N, DifferentiableOdeRhs<N> F>
LyapunovResult<N> lyapunov(const F& f, double t0, const State<N>& x0, const LyapunovOptions& o = {},
                           const ProgressFn& progress = {}) {
    static_assert(K >= 1 && K <= N, "1 <= K <= N");
    if (!(o.tau > 0.0) || !(o.t_total > 0.0) || o.t_transient < 0.0 || o.blocks == 0)
        throw std::invalid_argument("lyapunov: tau and t_total must be positive, t_transient >= 0, blocks >= 1");
    if (o.solver == LyapunovSolver::RK4 && !(o.h > 0.0)) throw std::invalid_argument("lyapunov: RK4 step must be positive");

    constexpr std::size_t M = N * (K + 1);
    LyapunovResult<N> r;
    r.k = K;

    // 1. transient on the orbit alone
    State<N> x = x0;
    double t = t0;
    double h_orbit = o.ode.h0;
    if (o.t_transient > 0.0) {
        const SolverStats s = detail::segment<N>(f, t, t + o.t_transient, x, o, h_orbit);
        detail::add_stats(r.stats, s);
        if (!s.success) { r.success = false; r.x_final = x; return r; }
        t += o.t_transient;
    }

    // 2. orbit + K orthonormal deviation vectors (fixed pseudo-random start)
    State<M> y{};
    for (std::size_t i = 0; i < N; ++i) y[i] = x[i];
    std::uint64_t seed = o.seed;
    for (std::size_t j = 0; j < K; ++j)
        for (std::size_t i = 0; i < N; ++i) y[N * (j + 1) + i] = detail::unit_random(seed);
    {
        std::array<double, K> dummy{};
        if (!detail::reorthonormalize<N, K>(y, dummy)) throw std::logic_error("lyapunov: degenerate initial vectors");
    }

    const double steps_d = std::ceil(o.t_total / o.tau - 1e-9);
    const auto m_total = static_cast<std::size_t>(std::max(1.0, steps_d));
    const double tau = o.t_total / static_cast<double>(m_total);
    const std::size_t nb = std::min(o.blocks, m_total);
    const std::size_t stride = std::max<std::size_t>(1, (m_total + o.max_history - 1) / std::max<std::size_t>(1, o.max_history));

    const detail::Variational<N, K, F> g{&f};
    std::array<double, K> sum{}, logr{};
    std::vector<std::array<double, K>> block_sum(nb, std::array<double, K>{});
    std::vector<double> block_time(nb, 0.0);
    double h_aug = h_orbit;
    const double t_start = t;

    for (std::size_t m = 0; m < m_total; ++m) {
        const double ta = t_start + static_cast<double>(m) * tau;
        const double tb = (m + 1 == m_total) ? t_start + o.t_total : t_start + static_cast<double>(m + 1) * tau;
        const SolverStats s = detail::segment<M>(g, ta, tb, y, o, h_aug);
        detail::add_stats(r.stats, s);
        r.jvp_sweeps += s.f_evals * K;
        if (!s.success) { r.success = false; break; }
        if (!detail::reorthonormalize<N, K>(y, logr)) { r.success = false; break; }
        r.orthogonality_error = std::max(r.orthogonality_error, detail::orthogonality_error<N, K>(y));
        ++r.renormalizations;
        const std::size_t b = std::min(nb - 1, m * nb / m_total);
        for (std::size_t j = 0; j < K; ++j) { sum[j] += logr[j]; block_sum[b][j] += logr[j]; }
        block_time[b] += tb - ta;

        const double elapsed = tb - t_start;
        if ((m + 1) % stride == 0 || m + 1 == m_total) {
            std::array<double, N> row{};
            for (std::size_t j = 0; j < K; ++j) row[j] = sum[j] / elapsed;
            r.t.push_back(elapsed);
            r.history.push_back(row);
        }
        if (progress && !progress(static_cast<double>(m + 1) / static_cast<double>(m_total))) {
            r.cancelled = true;
            break;
        }
    }

    const double elapsed = r.t.empty() ? 0.0 : r.t.back();
    if (r.renormalizations > 0 && !r.cancelled && r.success) {
        const double total_time = o.t_total;
        for (std::size_t j = 0; j < K; ++j) {
            r.exponents[j] = sum[j] / total_time;
            r.sum += r.exponents[j];
            // batch means: spread of per-block estimates / sqrt(blocks)
            if (nb >= 2) {
                double mean = 0.0, var = 0.0;
                for (std::size_t b = 0; b < nb; ++b) mean += block_sum[b][j] / block_time[b];
                mean /= static_cast<double>(nb);
                for (std::size_t b = 0; b < nb; ++b) {
                    const double d = block_sum[b][j] / block_time[b] - mean;
                    var += d * d;
                }
                var /= static_cast<double>(nb - 1);
                r.std_error[j] = std::sqrt(var / static_cast<double>(nb));
            }
        }
        if constexpr (K == N) r.kaplan_yorke = kaplan_yorke_dimension<N>(r.exponents);
    } else if (r.renormalizations > 0) {
        for (std::size_t j = 0; j < K; ++j) { r.exponents[j] = sum[j] / elapsed; r.sum += r.exponents[j]; }
    }
    for (std::size_t i = 0; i < N; ++i) r.x_final[i] = y[i];
    return r;
}

/// Full spectrum (K = N).
template <std::size_t N, DifferentiableOdeRhs<N> F>
LyapunovResult<N> lyapunov_spectrum(const F& f, double t0, const State<N>& x0, const LyapunovOptions& o = {},
                                    const ProgressFn& progress = {}) {
    return lyapunov<N, N>(f, t0, x0, o, progress);
}

/// Largest exponent only (K = 1): one Dual sweep per right-hand-side evaluation.
template <std::size_t N, DifferentiableOdeRhs<N> F>
LyapunovResult<N> max_lyapunov(const F& f, double t0, const State<N>& x0, const LyapunovOptions& o = {},
                               const ProgressFn& progress = {}) {
    return lyapunov<1, N>(f, t0, x0, o, progress);
}

} // namespace nds::chaos
