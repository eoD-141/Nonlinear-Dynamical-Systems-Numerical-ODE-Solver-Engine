// SPDX-License-Identifier: MIT
#pragma once
/// \file runtime_chaos.hpp
/// Chaos tools for typed-in models (dimension known only at runtime), v0.4.
///
/// Same pattern as runtime.hpp: every entry point is instantiated for N = 1 ... kMaxRuntimeDim
/// and picked from a table. The Lyapunov code builds its augmented N (1 + K) system inside
/// the N-th instance, with K = 1 (largest exponent) or K = N (full spectrum), so the runtime
/// dimension limit stays 12.
///
/// Parameter sweeps recompile the model for every parameter value (parameters are constant-
/// folded into the tape, expr/model.hpp). The time spent compiling is measured and reported.

#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "chaos.hpp"
#include "expr/model.hpp"
#include "runtime.hpp"

namespace nds {

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

/// Evaluate a constant expression (numbers, pi, the model's parameters), e.g. "2*pi/w".
/// Throws expr::CompileError with a message if the expression is invalid.
inline double evaluate_constant(const expr::Model& m, std::string_view expression) {
    std::ostringstream src;
    src.precision(17);
    const auto& names = m.param_names();
    const auto& vals = m.param_values();
    for (std::size_t i = 0; i < names.size(); ++i) src << "param " << names[i] << " = " << vals[i] << "\n";
    src << "nds_const_' = 0\ninit nds_const_ = " << expression << "\n";
    const auto h = expr::Model::compile(src.str());
    return h.initial_state()[0];
}

/// Index of a state by name, or dim() if not found.
inline std::size_t state_index(const expr::Model& m, std::string_view name) {
    const auto& s = m.state_names();
    for (std::size_t i = 0; i < s.size(); ++i)
        if (s[i] == name) return i;
    return s.size();
}

// ---------------------------------------------------------------------------
// Lyapunov exponents
// ---------------------------------------------------------------------------

struct RuntimeLyapunov {
    std::vector<double> exponents, std_error;   ///< k values
    double sum = 0.0;
    double kaplan_yorke = 0.0;                   ///< NaN unless the full spectrum was computed
    std::vector<double> t;                       ///< history times
    std::vector<std::vector<double>> history;    ///< history rows (k values each)
    double orthogonality_error = 0.0;
    std::vector<double> x_final;
    SolverStats stats;
    std::size_t renormalizations = 0, jvp_sweeps = 0;
    bool success = false, cancelled = false;
    std::string error;
};

namespace detail {
template <std::size_t N, std::size_t K>
RuntimeLyapunov lyapunov_nk(const expr::Model& m, const std::vector<double>& x0, double t0,
                            const chaos::LyapunovOptions& o, const chaos::ProgressFn& p) {
    State<N> x{};
    for (std::size_t i = 0; i < N; ++i) x[i] = x0[i];
    const auto r = chaos::lyapunov<K, N>(RuntimeSystem<N>{&m}, t0, x, o, p);
    RuntimeLyapunov out;
    out.exponents.assign(r.exponents.begin(), r.exponents.begin() + static_cast<std::ptrdiff_t>(K));
    out.std_error.assign(r.std_error.begin(), r.std_error.begin() + static_cast<std::ptrdiff_t>(K));
    out.sum = r.sum;
    out.kaplan_yorke = r.kaplan_yorke;
    out.t = r.t;
    out.history.reserve(r.history.size());
    for (const auto& row : r.history) out.history.emplace_back(row.begin(), row.begin() + static_cast<std::ptrdiff_t>(K));
    out.orthogonality_error = r.orthogonality_error;
    out.x_final.assign(r.x_final.begin(), r.x_final.end());
    out.stats = r.stats;
    out.renormalizations = r.renormalizations;
    out.jvp_sweeps = r.jvp_sweeps;
    out.success = r.success;
    out.cancelled = r.cancelled;
    return out;
}

using LyapFn = RuntimeLyapunov (*)(const expr::Model&, const std::vector<double>&, double, const chaos::LyapunovOptions&,
                                    const chaos::ProgressFn&);
template <std::size_t... I>
constexpr auto make_lyap_table(std::index_sequence<I...>) {
    return std::array<std::array<LyapFn, 2>, sizeof...(I)>{
        {{{&lyapunov_nk<I + 1, 1>, &lyapunov_nk<I + 1, I + 1>}}...}};
}
} // namespace detail

/// Lyapunov exponents of a typed-in model: the full spectrum (`full`) or the largest only.
inline RuntimeLyapunov lyapunov(const expr::Model& m, std::vector<double> x0, double t0, bool full,
                                const chaos::LyapunovOptions& o = {}, const chaos::ProgressFn& progress = {}) {
    const std::size_t n = m.dim();
    RuntimeLyapunov r;
    if (x0.empty()) x0 = m.initial_state();
    if (n == 0 || n > kMaxRuntimeDim || x0.size() != n) {
        r.error = "dimension mismatch or unsupported dimension (1 to " + std::to_string(kMaxRuntimeDim) + " states)";
        return r;
    }
    static constexpr auto table = detail::make_lyap_table(std::make_index_sequence<kMaxRuntimeDim>{});
    try {
        return table[n - 1][full ? 1 : 0](m, x0, t0, o, progress);
    } catch (const std::exception& e) {
        r.error = e.what();
        return r;
    }
}

// ---------------------------------------------------------------------------
// Poincare sections
// ---------------------------------------------------------------------------

/// Section definition for runtime models.
struct RuntimeSection {
    chaos::SectionKind kind = chaos::SectionKind::Hyperplane;
    std::vector<double> normal;      ///< hyperplane: length dim(); empty = unit vector of `var`
    double offset = 0.0;             ///< hyperplane: normal . x = offset
    int direction = +1;              ///< hyperplane: +1 up, -1 down, 0 both
    std::size_t var = 0;             ///< hyperplane (if normal empty) or maxima/minima variable
    double period = 0.0;             ///< stroboscopic period (used if period_expr is empty)
    std::string period_expr;         ///< stroboscopic period as an expression of the parameters, e.g. "2*pi/w"
};

struct RuntimeSectionResult {
    std::vector<double> t;
    std::vector<std::vector<double>> x;
    std::vector<double> x_end;       ///< state of the main integration when it stopped
    double t_end = 0.0;              ///< and its time
    double period = 0.0;             ///< stroboscopic period actually used
    SolverStats stats;
    std::size_t extra_f_evals = 0;
    double max_residual = 0.0;
    bool success = false, cancelled = false;
    std::string error;
};

namespace detail {
struct SectionCancelled {};

template <std::size_t N>
RuntimeSectionResult section_n(const expr::Model& m, const RunConfig& c, const std::vector<double>& x0,
                               const RuntimeSection& rs, double period, const chaos::SectionOptions& so,
                               const chaos::ProgressFn& progress) {
    RuntimeSectionResult out;
    State<N> x{};
    for (std::size_t i = 0; i < N; ++i) x[i] = x0[i];
    const RuntimeSystem<N> f{&m};
    const bool adaptive = solver_info(c.solver).adaptive;

    if (rs.kind == chaos::SectionKind::Stroboscopic) {
        double h_carry = 0.0;
        const auto r = chaos::stroboscopic_with<N>(
            [&](double ta, double tb, State<N>& xs) {
                double tp = ta, tl = ta, hl = 0.0;
                auto obs = [&](double t, const State<N>&) { if (t != tl) { hl = tl - tp; tp = tl; tl = t; } };
                const SolverStats s = integrate_n<N>(m, c, ta, tb, xs, obs, adaptive ? h_carry : 0.0);
                if (hl > 0.0) h_carry = hl;
                return s;
            },
            c.t0, x, period, so, progress);
        out.stats = r.stats;
        out.success = r.success;
        out.cancelled = r.cancelled;
        for (const auto& p : r.points) {
            out.t.push_back(p.t);
            out.x.emplace_back(p.x.begin(), p.x.end());
        }
        if (!r.points.empty()) { out.x_end = out.x.back(); out.t_end = r.points.back().t; }
        out.period = period;
        return out;
    }

    chaos::Section<N> sec;
    sec.kind = rs.kind;
    sec.offset = rs.offset;
    sec.direction = rs.direction;
    sec.var = rs.var;
    if (rs.kind == chaos::SectionKind::Hyperplane) {
        if (rs.normal.empty()) sec.normal[rs.var] = 1.0;
        else for (std::size_t i = 0; i < N; ++i) sec.normal[i] = rs.normal[i];
    }
    chaos::SectionDetector<N, RuntimeSystem<N>> det(f, sec, so, c.t0, !m.depends_on_time());
    State<N> last = x;
    double t_last = c.t0;
    std::size_t calls = 0;
    const double span = so.t_max;
    auto obs = [&](double t, const State<N>& xs) {
        last = xs;
        t_last = t;
        ++calls;
        if (det(t, xs)) throw chaos::detail::SectionStop{};
        if (progress) {
            const double fp = static_cast<double>(det.result().points.size()) / static_cast<double>(so.max_points);
            const double ft = span > 0.0 ? (t - c.t0) / span : 0.0;
            if (!progress(fp > ft ? fp : ft)) throw SectionCancelled{};
        }
    };
    SolverStats s;
    bool stopped_early = false;
    try {
        s = integrate_n<N>(m, c, c.t0, c.t0 + so.t_max, x, obs);
        out.success = s.success;
    } catch (const chaos::detail::SectionStop&) {
        out.success = true;
        stopped_early = true;
    } catch (const SectionCancelled&) {
        out.cancelled = true;
        stopped_early = true;
    }
    auto& r = det.result();
    if (stopped_early) s.accepted = s.steps = calls > 0 ? calls - 1 : 0;   // only accepted steps are known
    out.stats = s;
    out.extra_f_evals = r.extra_f_evals;
    out.max_residual = r.max_residual;
    for (const auto& p : r.points) {
        out.t.push_back(p.t);
        out.x.emplace_back(p.x.begin(), p.x.end());
    }
    out.x_end.assign(last.begin(), last.end());
    out.t_end = t_last;
    return out;
}

using SectionFn = RuntimeSectionResult (*)(const expr::Model&, const RunConfig&, const std::vector<double>&,
                                           const RuntimeSection&, double, const chaos::SectionOptions&,
                                           const chaos::ProgressFn&);
template <std::size_t... I>
constexpr auto make_section_table(std::index_sequence<I...>) {
    return std::array<SectionFn, sizeof...(I)>{&section_n<I + 1>...};
}
} // namespace detail

/// Poincare section of a typed-in model with the solver in `c` (integration starts at c.t0;
/// c.t1 is not used: sections run until so.max_points points or so.t_max time units).
/// When the main integration stops early (enough points, or cancel), `stats` holds only the
/// number of accepted steps, because the drivers report their counters only when they return.
inline RuntimeSectionResult poincare(const expr::Model& m, const RunConfig& c, std::vector<double> x0,
                                     const RuntimeSection& rs, const chaos::SectionOptions& so = {},
                                     const chaos::ProgressFn& progress = {}) {
    RuntimeSectionResult r;
    const std::size_t n = m.dim();
    if (x0.empty()) x0 = m.initial_state();
    if (n == 0 || n > kMaxRuntimeDim || x0.size() != n) {
        r.error = "dimension mismatch or unsupported dimension (1 to " + std::to_string(kMaxRuntimeDim) + " states)";
        return r;
    }
    const auto& info = solver_info(c.solver);
    if (info.needs_partitioned && !m.partitioned()) { r.error = std::string(info.label) + " needs a partitioned model"; return r; }
    if (so.max_points == 0 || !(so.t_max > 0.0)) { r.error = "max_points and t_max must be positive"; return r; }
    double period = rs.period;
    if (rs.kind == chaos::SectionKind::Stroboscopic) {
        if (!rs.period_expr.empty()) {
            try {
                period = evaluate_constant(m, rs.period_expr);
            } catch (const std::exception& e) {
                r.error = std::string("period expression: ") + e.what();
                return r;
            }
        }
        if (!(period > 0.0) || !std::isfinite(period)) { r.error = "the stroboscopic period must be positive"; return r; }
    } else if (rs.var >= n && rs.normal.empty()) {
        r.error = "section variable out of range";
        return r;
    } else if (rs.kind == chaos::SectionKind::Hyperplane && !rs.normal.empty() && rs.normal.size() != n) {
        r.error = "section normal has the wrong length";
        return r;
    }
    static constexpr auto table = detail::make_section_table(std::make_index_sequence<kMaxRuntimeDim>{});
    try {
        return table[n - 1](m, c, x0, rs, period, so, progress);
    } catch (const std::exception& e) {
        r.error = e.what();
        return r;
    }
}

// ---------------------------------------------------------------------------
// Bifurcation sweeps
// ---------------------------------------------------------------------------

struct RuntimeSweepConfig {
    std::string param;                           ///< parameter to sweep
    std::vector<double> values;                  ///< its values (see chaos::linspace)
    std::map<std::string, double> overrides;     ///< other parameter overrides
    std::vector<double> x0;                      ///< empty = the model's initial values
    RunConfig run;                               ///< solver, tolerances / step, t0
    RuntimeSection section;                      ///< sampler (stroboscopic, hyperplane, maxima)
    chaos::SectionOptions samples;               ///< transient, points per value, t_max
    bool lyapunov1 = false;                      ///< also compute the largest Lyapunov exponent
    chaos::LyapunovOptions lyap;                 ///< its options
    chaos::SweepOptions sweep;                   ///< mode, threads, cancel, progress
};

struct RuntimeSweepResult {
    chaos::SweepResult result;
    double compile_ms = 0.0;    ///< total time spent compiling the model (all threads)
    double wall_ms = 0.0;
    std::string error;          ///< set if the sweep could not start
};

/// Sweep one parameter of the model `source`: for each value, recompile, sample the attractor
/// with `section` after the transient, and optionally compute lambda_1, continuing from the
/// state where the sampling stopped (so both describe the same attractor when several coexist;
/// cfg.lyap.t_transient is applied again from there).
inline RuntimeSweepResult bifurcation(std::string_view source, const RuntimeSweepConfig& cfg) {
    RuntimeSweepResult out;
    const auto start = std::chrono::steady_clock::now();
    // validate once
    std::vector<double> x0 = cfg.x0;
    try {
        auto ov = cfg.overrides;
        ov[cfg.param] = cfg.values.empty() ? 0.0 : cfg.values.front();
        const auto m = expr::Model::compile(source, ov);
        if (x0.empty()) x0 = m.initial_state();
        if (x0.size() != m.dim()) { out.error = "initial state has the wrong length"; return out; }
    } catch (const std::exception& e) {
        out.error = e.what();
        return out;
    }
    if (cfg.values.empty()) { out.error = "no parameter values"; return out; }

    std::atomic<long long> compile_ns{0};
    const std::string src(source);
    auto point = [&](double p, const std::vector<double>& xs) {
        chaos::SweepPoint sp;
        auto ov = cfg.overrides;
        ov[cfg.param] = p;
        const auto c0 = std::chrono::steady_clock::now();
        const auto m = expr::Model::compile(src, ov);
        compile_ns.fetch_add(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - c0).count());
        const auto sec = poincare(m, cfg.run, xs, cfg.section, cfg.samples);
        if (!sec.error.empty()) throw std::runtime_error(sec.error);
        sp.samples = sec.x;
        sp.stats = sec.stats;
        sp.x_end = sec.x_end;
        if (cfg.lyapunov1) {
            // continue from where the sampling stopped, so lambda_1 describes the same attractor
            const bool cont = sec.x_end.size() == xs.size();
            const auto l = lyapunov(m, cont ? sec.x_end : xs, cont ? sec.t_end : cfg.run.t0, false, cfg.lyap);
            if (!l.error.empty()) throw std::runtime_error(l.error);
            if (l.success && !l.exponents.empty()) { sp.lambda1 = l.exponents[0]; sp.has_lambda1 = true; }
        }
        return sp;
    };
    out.result = chaos::sweep(cfg.values, x0, point, cfg.sweep);
    out.compile_ms = static_cast<double>(compile_ns.load()) * 1e-6;
    out.wall_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    return out;
}

} // namespace nds
