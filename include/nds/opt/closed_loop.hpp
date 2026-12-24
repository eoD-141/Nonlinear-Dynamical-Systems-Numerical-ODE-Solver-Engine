// SPDX-License-Identifier: MIT
#pragma once
/// \file opt/closed_loop.hpp
/// Closed-loop simulation of a sampled-data controller (v0.6).
///
/// Every h seconds the controller sees the exact state and returns a control, which is held
/// constant until the next sample. The plant is a controlled system of its own: it may have other
/// parameters than the controller's model, and it can be kicked (a sudden change of state).
/// It is integrated by DP45 at tight tolerances by default, so the controller's RK4 model is not
/// assumed to be exact. Computation time is treated as zero.
///
/// NoisySensor (v0.7) adds reproducible measurement noise; call it on the state inside the controller.

#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <random>
#include <vector>

#include "../integrators.hpp"
#include "../types.hpp"
#include "discretize.hpp"
#include "ilqr.hpp"

namespace nds::opt {

/// Adds dx to the state at the sample nearest to time t, before the controller sees it.
template <std::size_t N>
struct Kick {
    double t = 0.0;
    State<N> dx{};
};

/// Independent Gaussian noise on every state, from a seed. The C++ standard leaves the algorithm of
/// std::normal_distribution to the implementation ([rand.dist]), so the Box-Muller transform is
/// written out here: the same seed gives the same noise with every compiler, up to rounding in
/// the maths library.
template <std::size_t N>
class NoisySensor {
public:
    explicit NoisySensor(const State<N>& sd, std::uint64_t seed = 1) : sd_(sd), rng_(seed) {}

    State<N> operator()(const State<N>& x) {
        State<N> y;
        for (std::size_t i = 0; i < N; ++i) y[i] = x[i] + sd_[i] * normal();
        return y;
    }

private:
    double uniform() { return (static_cast<double>(rng_() >> 11) + 0.5) * 0x1.0p-53; }   // in (0, 1)
    double normal() {
        const double r = std::sqrt(-2.0 * std::log(uniform()));
        return r * std::cos(6.283185307179586 * uniform());
    }

    State<N> sd_;
    std::mt19937_64 rng_;
};

enum class PlantMethod {
    DP45,   ///< Dormand-Prince 5(4) between samples (default)
    RK4,    ///< one RK4 step per sample: the same map as the controller's model (for tests)
};

struct ClosedLoopOptions {
    PlantMethod method = PlantMethod::DP45;
    double rtol = 1e-10;
    double atol = 1e-12;
    const std::atomic<bool>* cancel = nullptr;   ///< checked before every sample
};

template <std::size_t N, std::size_t M>
struct ClosedLoopResult {
    std::vector<double> t;                ///< steps + 1 sample times
    std::vector<State<N>> x;              ///< plant state at the samples (after a kick, if any)
    std::vector<Vec<double, M>> u;        ///< applied controls
    bool ok = true;                       ///< false if the plant integration failed or left the finite range
    bool cancelled = false;               ///< stopped by ClosedLoopOptions::cancel
};

/// Simulate `steps` samples of length h. `controller(k, t, x)` returns the control of step k;
/// `observer(k)` is called after it (e.g. to log controller statistics).
template <std::size_t N, std::size_t M, class Plant, class Controller, class Observer>
ClosedLoopResult<N, M> simulate_closed_loop(const Plant& plant, Controller&& controller, const State<N>& x0, double t0,
                                            double h, std::size_t steps, const std::vector<Kick<N>>& kicks,
                                            const ClosedLoopOptions& opt, Observer&& observer) {
    ClosedLoopResult<N, M> r;
    r.t.reserve(steps + 1);
    r.x.reserve(steps + 1);
    r.u.reserve(steps);
    SolverOptions so;
    so.rtol = opt.rtol;
    so.atol = opt.atol;
    const DormandPrince45 dp(so);
    State<N> x = x0;
    for (std::size_t k = 0; k <= steps; ++k) {
        const double t = t0 + static_cast<double>(k) * h;
        for (const auto& kick : kicks)
            if (std::llround((kick.t - t0) / h) == static_cast<long long>(k))
                for (std::size_t i = 0; i < N; ++i) x[i] += kick.dx[i];
        r.t.push_back(t);
        r.x.push_back(x);
        if (k == steps) break;
        if (opt.cancel && opt.cancel->load()) { r.cancelled = true; break; }
        const Vec<double, M> u = controller(k, t, x);
        observer(k);
        r.u.push_back(u);
        if (opt.method == PlantMethod::RK4) {
            x = rk4_zoh<N, M>(plant, t, x, u, h);
        } else {
            auto f = [&](double s, const State<N>& y, State<N>& dy) { plant(s, y, u, dy); };
            if (!dp.integrate(f, t, t + h, x).success) r.ok = false;
        }
        if (!detail::all_finite(x)) r.ok = false;
        if (!r.ok) break;
    }
    return r;
}

template <std::size_t N, std::size_t M, class Plant, class Controller>
ClosedLoopResult<N, M> simulate_closed_loop(const Plant& plant, Controller&& controller, const State<N>& x0, double t0,
                                            double h, std::size_t steps, const std::vector<Kick<N>>& kicks = {},
                                            const ClosedLoopOptions& opt = {}) {
    return simulate_closed_loop<N, M>(plant, controller, x0, t0, h, steps, kicks, opt, [](std::size_t) {});
}

} // namespace nds::opt
