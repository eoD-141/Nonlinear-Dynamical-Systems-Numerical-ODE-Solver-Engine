// SPDX-License-Identifier: MIT
#pragma once
/// \file chaos/bifurcation.hpp
/// Brute-force bifurcation sweeps over one parameter (v0.4).
///
/// `sweep(values, point, opt)` evaluates `point(i, p, x0)` for every parameter value p_i and
/// collects the results in order. In Restart mode every value starts from the same x0, so the
/// values are independent: the loop runs OpenMP-parallel (when built with NDS_USE_OPENMP) and
/// the output does not depend on the number of threads, because iteration i writes only to
/// slot i. In Follow mode value i+1 starts from the final state of value i (tracks one attractor
/// through hysteresis), which is inherently serial.
///
/// The parallel loop uses only OpenMP 2.0 features (signed loop index, schedule(dynamic),
/// num_threads), because MSVC's /openmp implements OpenMP 2.0 (Microsoft Learn,
/// "/openmp (Enable OpenMP Support)"). OpenMP 2.0 has no cancel construct, so cancellation is
/// an atomic flag that makes the remaining iterations return immediately. Each iteration catches
/// its own exceptions and stores the message in its slot.

#include <atomic>
#include <cstddef>
#include <exception>
#include <functional>
#include <string>
#include <vector>

#if defined(NDS_HAS_OPENMP)
#include <omp.h>
#endif

#include "../types.hpp"

namespace nds::chaos {

enum class SweepMode { Restart, Follow };

struct SweepOptions {
    SweepMode mode = SweepMode::Restart;
    int threads = 0;                               ///< 0 = OpenMP default; ignored without OpenMP
    std::atomic<bool>* cancel = nullptr;           ///< set to true to stop early
    std::atomic<std::size_t>* progress = nullptr;  ///< incremented after each finished value
};

/// Result of one parameter value.
struct SweepPoint {
    double p = 0.0;
    std::vector<std::vector<double>> samples;   ///< sampled states (section points etc.)
    double lambda1 = 0.0;                       ///< largest Lyapunov exponent, if computed
    bool has_lambda1 = false;
    std::vector<double> x_end;                  ///< final state (Follow mode passes it on)
    SolverStats stats;
    std::string error;                          ///< empty on success
    bool done = false;                          ///< false if skipped by cancel
};

struct SweepResult {
    std::vector<SweepPoint> points;
    int threads_used = 1;
    bool cancelled = false;
};

/// `point(p, x0) -> SweepPoint` computes one value (it should fill samples, lambda1, x_end, stats).
using SweepPointFn = std::function<SweepPoint(double, const std::vector<double>&)>;

/// Number of threads an OpenMP parallel region would use with `requested` (0 = default).
inline int sweep_thread_count(int requested) {
#if defined(NDS_HAS_OPENMP)
    return requested > 0 ? requested : omp_get_max_threads();
#else
    (void)requested;
    return 1;
#endif
}

inline SweepResult sweep(const std::vector<double>& values, const std::vector<double>& x0, const SweepPointFn& point,
                         const SweepOptions& o = {}) {
    SweepResult r;
    r.points.resize(values.size());
    auto one = [&](std::size_t i, const std::vector<double>& start) {
        SweepPoint& out = r.points[i];
        out.p = values[i];
        if (o.cancel && o.cancel->load(std::memory_order_relaxed)) return;
        try {
            SweepPoint res = point(values[i], start);
            res.p = values[i];
            res.done = true;
            out = std::move(res);
        } catch (const std::exception& e) {
            out.error = e.what();
            out.done = true;
        } catch (...) {
            out.error = "unknown error";
            out.done = true;
        }
        if (o.progress) o.progress->fetch_add(1, std::memory_order_relaxed);
    };

    if (o.mode == SweepMode::Follow) {
        std::vector<double> start = x0;
        for (std::size_t i = 0; i < values.size(); ++i) {
            one(i, start);
            if (r.points[i].done && r.points[i].error.empty() && r.points[i].x_end.size() == x0.size())
                start = r.points[i].x_end;
        }
    } else {
        const long n = static_cast<long>(values.size());
        r.threads_used = sweep_thread_count(o.threads);
#if defined(NDS_HAS_OPENMP)
        const int nt = r.threads_used;
#pragma omp parallel for schedule(dynamic) num_threads(nt)
#endif
        for (long i = 0; i < n; ++i) one(static_cast<std::size_t>(i), x0);
    }
    r.cancelled = o.cancel && o.cancel->load();
    return r;
}

/// n evenly spaced values from lo to hi inclusive (n >= 2), or {lo} for n = 1.
inline std::vector<double> linspace(double lo, double hi, std::size_t n) {
    std::vector<double> v(n);
    if (n == 1) { v[0] = lo; return v; }
    for (std::size_t i = 0; i < n; ++i) v[i] = lo + (hi - lo) * static_cast<double>(i) / static_cast<double>(n - 1);
    return v;
}

} // namespace nds::chaos
