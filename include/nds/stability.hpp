// SPDX-License-Identifier: MIT
#pragma once
/// \file stability.hpp
/// Equilibria and their linear stability (v0.2).
///
///  * find_equilibrium  - damped Newton on f(x*) = 0 with the exact Dual-number Jacobian.
///  * classify          - eigenvalues of J(x*) and a label (node / focus / saddle / ...).
///  * analyze           - both, plus multi-start search over a list of guesses.
///
/// For a hyperbolic equilibrium (no eigenvalue with zero real part) the linearization
/// determines the local phase portrait (Hartman-Grobman theorem; Strogatz, "Nonlinear
/// Dynamics and Chaos", 2nd ed., 2015, ch. 6). For a non-hyperbolic one the linearization
/// still decides one case: if some eigenvalue has Re > 0 the equilibrium is unstable whatever
/// the other eigenvalues are (linearized instability theorem; see e.g. O. Kincl, "Veta o
/// linearizovane nestabilite", Charles University lecture notes,
/// https://www.karlin.mff.cuni.cz/~prazak/uceni/Odr1/Prednaska/LinNestabilita.pdf).
/// Otherwise (no Re > 0, some Re = 0) it is inconclusive and the report says so instead of
/// guessing (e.g. centres of Hamiltonian systems such as the hanging double pendulum).

#include <cmath>
#include <complex>
#include <cstddef>
#include <string_view>
#include <vector>

#include "autodiff.hpp"
#include "eigen.hpp"
#include "integrators.hpp"
#include "linalg.hpp"
#include "types.hpp"

namespace nds {

struct EquilibriumOptions {
    std::size_t max_iter = 50;
    std::size_t max_backtrack = 30;
    double ftol = 1e-12;      ///< converged when ||f(x)||_2 <= ftol * (1 + ||x||_2) ...
    double xtol = 1e-14;      ///< ... or the Newton step is below xtol * (1 + ||x||_2)
    double t = 0.0;           ///< time at which f is evaluated (autonomous systems ignore it)
};

template <std::size_t N>
struct Equilibrium {
    State<N> x{};
    double residual = 0.0;    ///< ||f(x)||_2
    std::size_t iterations = 0;
    bool converged = false;
};

/// Damped Newton: J(x_k) dx = -f(x_k), x_{k+1} = x_k + lambda dx, lambda halved until ||f|| decreases.
template <std::size_t N, DifferentiableOdeRhs<N> F>
Equilibrium<N> find_equilibrium(const F& f, State<N> x, const EquilibriumOptions& o = {}) {
    Equilibrium<N> r;
    State<N> fx;
    f(o.t, x, fx);
    double fn = linalg::norm2(fx);
    for (std::size_t it = 0; it < o.max_iter; ++it) {
        if (fn <= o.ftol * (1.0 + linalg::norm2(x))) { r.converged = true; break; }
        const auto lu = linalg::lu_factor(jacobian<N>(f, o.t, x));
        if (lu.singular) break;
        State<N> neg;
        for (std::size_t i = 0; i < N; ++i) neg[i] = -fx[i];
        const State<N> dx = linalg::lu_solve(lu, neg);
        ++r.iterations;
        double lambda = 1.0;
        State<N> xt{}, ft{};
        double ftn = 0.0;
        for (std::size_t bt = 0; bt < o.max_backtrack; ++bt) {
            for (std::size_t i = 0; i < N; ++i) xt[i] = x[i] + lambda * dx[i];
            f(o.t, xt, ft);
            ftn = linalg::norm2(ft);
            if (std::isfinite(ftn) && ftn < fn) break;
            lambda *= 0.5;
        }
        if (!(std::isfinite(ftn) && ftn < fn)) {
            // no decrease possible: converged if the step is at round-off level, else stuck
            r.converged = lambda * linalg::norm2(dx) <= o.xtol * (1.0 + linalg::norm2(x)) ||
                          fn <= 1e3 * o.ftol * (1.0 + linalg::norm2(x));
            break;
        }
        const double stepn = lambda * linalg::norm2(dx);
        x = xt; fx = ft; fn = ftn;
        if (stepn <= o.xtol * (1.0 + linalg::norm2(x))) { r.converged = fn <= 1e3 * o.ftol * (1.0 + linalg::norm2(x)); break; }
    }
    if (!r.converged && fn <= o.ftol * (1.0 + linalg::norm2(x))) r.converged = true;
    r.x = x;
    r.residual = fn;
    return r;
}

enum class EquilibriumType {
    StableNode,      ///< all Re < 0, all real
    StableFocus,     ///< all Re < 0, some complex pair
    UnstableNode,    ///< all Re > 0, all real
    UnstableFocus,   ///< all Re > 0, some complex pair
    Saddle,          ///< Re of both signs, all real
    SaddleFocus,     ///< Re of both signs, some complex pair
    NonHyperbolic,   ///< some Re = 0 (within tolerance), none > 0: linearization inconclusive
    NonHyperbolicUnstable  ///< some Re = 0 and some Re > 0: unstable (linearized instability)
};

inline std::string_view to_string(EquilibriumType k) {
    switch (k) {
        case EquilibriumType::StableNode: return "stable node";
        case EquilibriumType::StableFocus: return "stable focus";
        case EquilibriumType::UnstableNode: return "unstable node";
        case EquilibriumType::UnstableFocus: return "unstable focus";
        case EquilibriumType::Saddle: return "saddle";
        case EquilibriumType::SaddleFocus: return "saddle-focus";
        case EquilibriumType::NonHyperbolic: return "non-hyperbolic (linearization inconclusive)";
        case EquilibriumType::NonHyperbolicUnstable: return "unstable, non-hyperbolic (some Re > 0, some Re = 0)";
    }
    return "unknown";
}

template <std::size_t N>
struct StabilityReport {
    EigenResult<N> eig;
    std::size_t n_stable = 0;     ///< eigenvalues with Re < 0 (dimension of the stable subspace)
    std::size_t n_center = 0;     ///< |Re| <= tolerance
    std::size_t n_unstable = 0;   ///< Re > 0
    bool hyperbolic = false;
    bool has_complex = false;
    EquilibriumType type = EquilibriumType::NonHyperbolic;
    // trace-determinant data (meaningful for N = 2; Strogatz ch. 5)
    double trace = 0.0;
    double det = 0.0;
};

/// Classify from a Jacobian. An eigenvalue counts as having zero real part when
/// |Re lambda| <= tol * max(1, ||J||_F); a pair counts as complex when |Im| exceeds the same bound.
template <std::size_t N>
StabilityReport<N> classify(const Matrix<N>& J, double tol = 1e-10) {
    StabilityReport<N> r;
    double fro = 0.0;
    for (const auto& row : J)
        for (double v : row) fro += v * v;
    const double bound = tol * std::max(1.0, std::sqrt(fro));
    r.eig = eigenvalues<N>(J);
    for (const auto& l : r.eig.values) {
        if (std::abs(l.real()) <= bound) ++r.n_center;
        else if (l.real() < 0) ++r.n_stable;
        else ++r.n_unstable;
        if (std::abs(l.imag()) > bound) r.has_complex = true;
    }
    for (std::size_t i = 0; i < N; ++i) r.trace += J[i][i];
    if constexpr (N == 2) r.det = J[0][0] * J[1][1] - J[0][1] * J[1][0];
    else {
        std::complex<double> p = 1.0;
        for (const auto& l : r.eig.values) p *= l;
        r.det = p.real();
    }
    r.hyperbolic = r.eig.converged && r.n_center == 0;
    if (!r.hyperbolic)
        r.type = (r.eig.converged && r.n_unstable > 0) ? EquilibriumType::NonHyperbolicUnstable
                                                       : EquilibriumType::NonHyperbolic;
    else if (r.n_unstable == 0) r.type = r.has_complex ? EquilibriumType::StableFocus : EquilibriumType::StableNode;
    else if (r.n_stable == 0) r.type = r.has_complex ? EquilibriumType::UnstableFocus : EquilibriumType::UnstableNode;
    else r.type = r.has_complex ? EquilibriumType::SaddleFocus : EquilibriumType::Saddle;
    return r;
}

template <std::size_t N>
struct EquilibriumAnalysis {
    Equilibrium<N> point;
    StabilityReport<N> stability;
};

/// Find an equilibrium from x0 and classify it.
template <std::size_t N, DifferentiableOdeRhs<N> F>
EquilibriumAnalysis<N> analyze(const F& f, const State<N>& x0, const EquilibriumOptions& o = {}, double tol = 1e-10) {
    EquilibriumAnalysis<N> a;
    a.point = find_equilibrium<N>(f, x0, o);
    a.stability = classify<N>(jacobian<N>(f, o.t, a.point.x), tol);
    return a;
}

/// Multi-start: analyze from each guess (OpenMP-parallel when enabled), keep converged
/// results, and drop duplicates closer than `merge_dist` (2-norm).
template <std::size_t N, DifferentiableOdeRhs<N> F>
std::vector<EquilibriumAnalysis<N>> analyze_all(const F& f, const std::vector<State<N>>& guesses,
                                                const EquilibriumOptions& o = {}, double tol = 1e-10,
                                                double merge_dist = 1e-6) {
    std::vector<EquilibriumAnalysis<N>> all(guesses.size());
    const long n = static_cast<long>(guesses.size());
#if defined(NDS_HAS_OPENMP)
#pragma omp parallel for schedule(dynamic)
#endif
    for (long i = 0; i < n; ++i) all[static_cast<std::size_t>(i)] = analyze<N>(f, guesses[static_cast<std::size_t>(i)], o, tol);

    std::vector<EquilibriumAnalysis<N>> out;
    for (const auto& a : all) {
        if (!a.point.converged) continue;
        bool dup = false;
        for (const auto& b : out) {
            State<N> d;
            for (std::size_t k = 0; k < N; ++k) d[k] = a.point.x[k] - b.point.x[k];
            if (linalg::norm2(d) < merge_dist) { dup = true; break; }
        }
        if (!dup) out.push_back(a);
    }
    return out;
}

} // namespace nds
