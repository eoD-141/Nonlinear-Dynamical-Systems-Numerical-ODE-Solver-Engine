// SPDX-License-Identifier: MIT
#pragma once
/// \file chaos/poincare.hpp
/// Poincare sections of x' = f(t, x) (v0.4).
///
///  * Hyperplane sections g(x) = n.x - c = 0, crossed upwards, downwards or both.
///  * Local maxima (or minima) of one state variable: the section g = f_i(t, x) = 0
///    (Lorenz, J. Atmos. Sci. 20 (1963) 130-141, sec. 7 and Fig. 4: successive maxima of Z).
///  * Stroboscopic sections t = t0 + m T for periodically forced systems.
///
/// Crossings are detected as sign changes of g between accepted steps and located with
/// Henon's method (M. Henon, "On the numerical computation of Poincare maps",
/// Physica D 5 (1982) 412-414): with s = g(x) as the independent variable,
///     dx/ds = f / (dg/dt),   dt/ds = 1 / (dg/dt),
/// so one Runge-Kutta step of size -g(x_a) from x_a lands on g = 0. The step is one
/// Dormand-Prince 5th-order step, repeated (at most 3 times) if |g| is still above
/// 1e-13 (1 + |c|). The section point is computed on the side; the main integration
/// continues unchanged, so fixed-step symplectic runs keep their step sequence.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <functional>
#include <stdexcept>
#include <vector>

#include "../autodiff.hpp"
#include "../integrators.hpp"
#include "../types.hpp"

namespace nds::chaos {

enum class SectionKind { Hyperplane, Maxima, Minima, Stroboscopic };

template <std::size_t N>
struct Section {
    SectionKind kind = SectionKind::Hyperplane;
    State<N> normal{};      ///< hyperplane: g = normal . x - offset
    double offset = 0.0;
    int direction = +1;     ///< hyperplane: +1 g increasing, -1 decreasing, 0 both
    std::size_t var = 0;    ///< maxima / minima: index of the variable
    double period = 0.0;    ///< stroboscopic: T

    static Section plane(std::size_t var, double value, int direction = +1) {
        Section s;
        s.normal[var] = 1.0;
        s.offset = value;
        s.direction = direction;
        return s;
    }
    static Section maxima(std::size_t var) { Section s; s.kind = SectionKind::Maxima; s.var = var; return s; }
    static Section minima(std::size_t var) { Section s; s.kind = SectionKind::Minima; s.var = var; return s; }
    static Section strobe(double period) { Section s; s.kind = SectionKind::Stroboscopic; s.period = period; return s; }
};

struct SectionOptions {
    double t_transient = 0.0;     ///< crossings before t0 + t_transient are not recorded
    std::size_t max_points = 1000;///< stop after this many points
    double t_max = 1.0e6;         ///< hard limit on integration time (after t0)
};

template <std::size_t N>
struct SectionPoint {
    double t;
    State<N> x;
};

template <std::size_t N>
struct SectionResult {
    std::vector<SectionPoint<N>> points;
    SolverStats stats;            ///< main integration
    std::size_t extra_f_evals = 0;  ///< f evaluations for g (extrema) and the Henon steps
    double max_residual = 0.0;    ///< max |g| at the reported points (0 for stroboscopic)
    bool success = true;
    bool cancelled = false;
};

namespace detail {

struct SectionStop {};

/// Central difference in t of f_i at (t, x) (only used for non-autonomous maxima/minima).
template <std::size_t N, class F>
double dfi_dt(const F& f, double t, const State<N>& x, std::size_t i) {
    const double ht = 1e-6 * (1.0 + std::abs(t));
    State<N> a, b;
    f(t + ht, x, a);
    f(t - ht, x, b);
    return (a[i] - b[i]) / (2.0 * ht);
}

/// g(t, x) and dg/dt along the flow for a hyperplane or extremum section.
/// For extrema, g = f_var(t, x) and dg/dt = (J f)_var + d f_var / dt, with J f from one Dual
/// sweep seeded with f. `autonomous` skips the t-derivative.
template <std::size_t N, class F>
void g_and_rate(const F& f, const Section<N>& sec, bool autonomous, double t, const State<N>& x, double& g,
                double& rate, State<N>& v, std::size_t& evals) {
    if (sec.kind == SectionKind::Hyperplane) {
        f(t, x, v);
        ++evals;
        g = -sec.offset;
        rate = 0.0;
        for (std::size_t i = 0; i < N; ++i) { g += sec.normal[i] * x[i]; rate += sec.normal[i] * v[i]; }
        return;
    }
    // extrema
    if constexpr (DifferentiableOdeRhs<F, N>) {
        Vec<Dual<double>, N> xd{}, fd{};
        f(t, x, v);
        for (std::size_t i = 0; i < N; ++i) xd[i] = Dual<double>(x[i], v[i]);
        f(t, xd, fd);
        evals += 2;
        g = v[sec.var];
        rate = fd[sec.var].d;
        if (!autonomous) { rate += dfi_dt<N>(f, t, x, sec.var); evals += 2; }
    } else {
        throw std::invalid_argument("maxima/minima sections need a system callable with Dual<double>");
    }
}

} // namespace detail

/// Watches accepted steps and records section crossings. Use it as (part of) an observer:
/// `operator()(t, x)` returns true when enough points have been collected.
template <std::size_t N, class F>
class SectionDetector {
public:
    SectionDetector(const F& f, Section<N> sec, SectionOptions opt, double t0, bool autonomous)
        : f_(f), sec_(sec), opt_(opt), t_rec_(t0 + opt.t_transient), autonomous_(autonomous) {
        if (sec_.kind == SectionKind::Stroboscopic) throw std::invalid_argument("SectionDetector: use stroboscopic_section");
        if (sec_.kind == SectionKind::Hyperplane) {
            double n2 = 0.0;
            for (double c : sec_.normal) n2 += c * c;
            if (!(n2 > 0.0)) throw std::invalid_argument("section normal must be non-zero");
        }
    }

    bool operator()(double t, const State<N>& x) {
        const double g = g_value(t, x);
        if (has_prev_ && t != tp_) {
            const bool up = gp_ < 0.0 && g >= 0.0;
            const bool down = gp_ > 0.0 && g <= 0.0;
            bool take;
            switch (sec_.kind) {
                case SectionKind::Maxima: take = down; break;   // x_var' goes + to -
                case SectionKind::Minima: take = up; break;
                default: take = (sec_.direction >= 0 && up) || (sec_.direction <= 0 && down); break;
            }
            if (take) {
                // step from the end point nearer to the section
                const bool from_prev = std::abs(gp_) < std::abs(g);
                SectionPoint<N> p = locate(from_prev ? tp_ : t, from_prev ? xp_ : x, from_prev ? gp_ : g);
                if (p.t >= t_rec_) {
                    res_.points.push_back(p);
                    if (res_.points.size() >= opt_.max_points) done_ = true;
                }
            }
        }
        has_prev_ = true;
        tp_ = t;
        xp_ = x;
        gp_ = g;
        return done_;
    }

    SectionResult<N>& result() noexcept { return res_; }
    bool done() const noexcept { return done_; }

private:
    /// g only (no rate): free for hyperplanes, one f evaluation for extrema.
    double g_value(double t, const State<N>& x) {
        if (sec_.kind == SectionKind::Hyperplane) {
            double g = -sec_.offset;
            for (std::size_t i = 0; i < N; ++i) g += sec_.normal[i] * x[i];
            return g;
        }
        State<N> v;
        f_(t, x, v);
        ++res_.extra_f_evals;
        return v[sec_.var];
    }

    SectionPoint<N> locate(double ta, const State<N>& xa, double ga) {
        // z = (x, t), independent variable s = g
        auto rhs = [&](double, const State<N + 1>& z, State<N + 1>& dz) {
            State<N> x, v;
            for (std::size_t i = 0; i < N; ++i) x[i] = z[i];
            double g, rate;
            detail::g_and_rate<N>(f_, sec_, autonomous_, z[N], x, g, rate, v, res_.extra_f_evals);
            for (std::size_t i = 0; i < N; ++i) dz[i] = v[i] / rate;
            dz[N] = 1.0 / rate;
        };
        State<N + 1> z, zn, k1, k7, err;
        for (std::size_t i = 0; i < N; ++i) z[i] = xa[i];
        z[N] = ta;
        double g = ga;
        const double tol = 1e-13 * (1.0 + std::abs(sec_.offset));
        const DormandPrince45 dp;
        SolverStats dummy;
        for (int it = 0; it < 3 && std::abs(g) > tol; ++it) {
            rhs(0.0, z, k1);
            if (!std::isfinite(k1[N])) break;   // tangential crossing: dg/dt = 0
            dp.step(rhs, 0.0, z, k1, -g, zn, k7, err, dummy);
            z = zn;
            State<N> x;
            for (std::size_t i = 0; i < N; ++i) x[i] = z[i];
            g = g_value(z[N], x);
        }
        res_.max_residual = std::max(res_.max_residual, std::abs(g));
        SectionPoint<N> p;
        p.t = z[N];
        for (std::size_t i = 0; i < N; ++i) p.x[i] = z[i];
        return p;
    }

    const F& f_;
    Section<N> sec_;
    SectionOptions opt_;
    double t_rec_;
    bool autonomous_;
    SectionResult<N> res_;
    bool has_prev_ = false, done_ = false;
    double tp_ = 0.0, gp_ = 0.0;
    State<N> xp_{};
};

/// Hyperplane or extremum section. `run(t0, t1, x, obs)` integrates with any solver and calls
/// obs(t, x) after accepted steps (all drivers in this library do). When the run stops because
/// enough points were collected, `stats` holds only the number of accepted steps. Set `autonomous = false`
/// for extremum sections of non-autonomous systems (adds a finite-difference d f_i / dt).
template <std::size_t N, class F, class Run>
SectionResult<N> section_with(const F& f, Run&& run, double t0, const State<N>& x0, const Section<N>& sec,
                              const SectionOptions& o = {}, bool autonomous = true) {
    SectionDetector<N, F> det(f, sec, o, t0, autonomous);
    State<N> x = x0;
    SolverStats s;
    std::size_t calls = 0;
    try {
        s = run(t0, t0 + o.t_max, x, [&](double t, const State<N>& xs) {
            ++calls;
            if (det(t, xs)) throw detail::SectionStop{};
        });
    } catch (const detail::SectionStop&) {
        // the driver did not return its counters: only accepted steps are known
        s = SolverStats{};
        s.accepted = s.steps = calls > 0 ? calls - 1 : 0;
    }
    SectionResult<N> r = std::move(det.result());
    r.stats = s;
    r.success = s.success;
    return r;
}

/// Stroboscopic section: the state at t0 + m T for m = 1, 2, ..., recorded once t >= t0 + t_transient.
/// `run(ta, tb, x)` integrates one period and must land exactly on tb (all drivers here do).
template <std::size_t N, class Run>
SectionResult<N> stroboscopic_with(Run&& run, double t0, const State<N>& x0, double period, const SectionOptions& o = {},
                                   const std::function<bool(double)>& progress = {}) {
    if (!(period > 0.0)) throw std::invalid_argument("stroboscopic section: period must be positive");
    SectionResult<N> r;
    State<N> x = x0;
    const auto skip = static_cast<std::size_t>(std::ceil(o.t_transient / period - 1e-9));
    const auto m_max = static_cast<std::size_t>(std::floor(o.t_max / period + 1e-9));
    for (std::size_t m = 0; m < m_max && r.points.size() < o.max_points; ++m) {
        const double ta = t0 + static_cast<double>(m) * period;
        const double tb = t0 + static_cast<double>(m + 1) * period;
        const SolverStats s = run(ta, tb, x);
        r.stats.steps += s.steps;
        r.stats.accepted += s.accepted;
        r.stats.rejected += s.rejected;
        r.stats.f_evals += s.f_evals;
        r.stats.jac_evals += s.jac_evals;
        r.stats.newton_iters += s.newton_iters;
        if (!s.success) { r.success = false; break; }
        if (m + 1 >= skip) r.points.push_back({tb, x});
        if (progress && !progress(static_cast<double>(r.points.size()) / static_cast<double>(o.max_points))) {
            r.cancelled = true;
            break;
        }
    }
    return r;
}

/// Convenience: hyperplane / extremum section with Dormand-Prince 5(4).
template <std::size_t N, OdeRhs<N> F>
SectionResult<N> poincare_section(const F& f, double t0, const State<N>& x0, const Section<N>& sec,
                                  const SectionOptions& o = {}, SolverOptions ode = {}, bool autonomous = true) {
    if (sec.kind == SectionKind::Stroboscopic) {
        double h = ode.h0;
        return stroboscopic_with<N>(
            [&](double ta, double tb, State<N>& x) {
                SolverOptions so = ode;
                so.h0 = h;
                double tp = ta, tl = ta, hl = 0.0;
                auto obs = [&](double t, const State<N>&) { if (t != tl) { hl = tl - tp; tp = tl; tl = t; } };
                const SolverStats s = DormandPrince45(so).integrate(f, ta, tb, x, obs);
                if (hl > 0.0) h = hl;
                return s;
            },
            t0, x0, sec.period, o);
    }
    const DormandPrince45 dp(ode);
    return section_with<N>(
        f, [&](double ta, double tb, State<N>& x, auto&& obs) { return dp.integrate(f, ta, tb, x, obs); }, t0, x0, sec, o,
        autonomous);
}

} // namespace nds::chaos
