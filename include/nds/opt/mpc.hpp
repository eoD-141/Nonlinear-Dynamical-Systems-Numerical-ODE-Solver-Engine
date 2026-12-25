// SPDX-License-Identifier: MIT
#pragma once
/// \file opt/mpc.hpp
/// Model-predictive control with iLQR (v0.6).
///
/// At every control step the trajectory is re-optimised from the measured state, the first
/// control is applied, and the solver is warm-started with the previous plan (Tassa, Erez &
/// Todorov, IROS 2012, Sec. I). By default one iLQR iteration is done per step.
///
/// Warm start: the previous plan shifted by the steps since it was made, rolled out on the model
/// WITH its feedback gains, u_i = clamp(u_bar_i + K_i (x_i - x_bar_i)). Replaying only the old
/// controls would let a small state error grow like exp(lambda t) along the horizon of an unstable
/// system. The plain shifted controls are evaluated too, and the cheaper of the two is used. In
/// receding mode the missing last controls come from the LQR law at the target, as in the
/// terminal control law of Rawlings, Mayne & Diehl (2nd ed., Eq. 2.29).
///
/// A cost whose terminal part depends on time can provide `set_end_time(t)`: it is called with the
/// end of the horizon before every solve, since that end moves in receding mode.
///
/// iLQR accepts only steps that lower the cost, so on the model a plan is never worse than its
/// warm start. No stability guarantee follows from that: no terminal constraint is imposed and
/// the conditions of the MPC stability theorems are not checked.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <limits>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "../types.hpp"
#include "dare.hpp"
#include "ilqr.hpp"

namespace nds::opt {

enum class HorizonMode {
    Receding,    ///< constant length: the end of the horizon moves with the current time
    Shrinking,   ///< fixed end time: one step fewer at every control step
};

struct MpcOptions {
    std::size_t horizon = 300;          ///< steps (in Shrinking mode: of the first solve)
    HorizonMode mode = HorizonMode::Receding;
    std::size_t iters_per_step = 1;     ///< iLQR iterations per re-solve
    std::size_t first_iters = 1000;     ///< iterations of the first solve and of a cold start
    std::size_t replan_every = 1;       ///< control steps between solves; the gains are followed in between
    bool warm_start_gains = true;       ///< false: only the plain shifted controls (for comparison)
    bool carry_mu = true;               ///< continue the regularisation schedule across solves
    double settled_k = 1e-6;            ///< a rejected step with max|k| below this counts as converged
    IlqrOptions ilqr{};                 ///< max_iter, mu_init and delta_init are set by the controller
};

/// What happened in one control step.
struct MpcStepInfo {
    bool replanned = false;
    bool cold_start = false;
    bool fallback = false;              ///< no usable plan: LQR law or zero control applied
    bool warm_from_gains = false;       ///< the feedback rollout was the cheaper warm start
    std::size_t iterations = 0;         ///< accepted iLQR iterations
    double cost = 0.0;                  ///< cost of the plan on the model
    double warm_cost = 0.0;             ///< cost of its warm start
    double mu = 0.0;                    ///< regularisation carried to the next solve
    double solve_ms = 0.0;              ///< wall time of warm start + solve
    double warm_ms = 0.0;               ///< of which: the warm-start rollouts (v0.8)
    double derivs_ms = 0.0;             ///< of which: derivatives, over all iterations
    double backward_ms = 0.0;           ///< of which: backward passes
    double search_ms = 0.0;             ///< of which: line searches
    std::string stop_reason;
};

/// MPC controller for the model `f` with cost `cost`, step h and box limits.
/// Usage: reset(t0, x0), then u = step(t, x) once per control step, with t advancing by h.
template <std::size_t N, std::size_t M, class F, class Cost>
    requires ControlledRhs<F, N, M>
class MpcController {
public:
    using Control = Vec<double, M>;

    MpcController(F f, Cost cost, double h, ControlLimits<M> limits = {}, MpcOptions opt = {},
                  std::optional<LocalLqr<N, M>> lqr = std::nullopt)
        : f_(std::move(f)), cost_(std::move(cost)), h_(h), limits_(limits), opt_(std::move(opt)), lqr_(std::move(lqr)) {
        opt_.horizon = std::max<std::size_t>(opt_.horizon, 1);
        opt_.replan_every = std::max<std::size_t>(opt_.replan_every, 1);
        opt_.iters_per_step = std::max<std::size_t>(opt_.iters_per_step, 1);
        if (lqr_ && !lqr_->valid) lqr_.reset();
    }

    /// Forget the old plan and solve from x0 to convergence. `guess` is the initial control
    /// sequence (empty: zeros; missing entries are zeros). Returns false if no plan was found.
    bool reset(double t0, const State<N>& x0, std::vector<Control> guess = {}) {
        steps_ = 0;
        since_plan_ = 0;
        mu_ = opt_.ilqr.mu_init;
        delta_ = opt_.ilqr.delta_init;
        fallbacks_ = 0;
        info_ = {};
        const auto start = Clock::now();
        const bool ok = cold_start(t0, x0, std::move(guess));
        info_.solve_ms = ms_since(start);
        fresh_ = ok;
        return ok;
    }

    /// The control for the current step. Always finite and inside the limits.
    Control step(double t, const State<N>& x) {
        Control u = compute(t, x);
        bool finite = true;
        for (double v : u) finite = finite && std::isfinite(v);
        if (!finite) u = fallback_control(x);
        ++steps_;
        ++since_plan_;
        return u;
    }

    /// Plan with another model, cost and local LQR law from the next solve on (v0.7), for example
    /// after a parameter estimate has changed. The old plan stays and is the next warm start.
    void set_problem(F f, Cost cost, std::optional<LocalLqr<N, M>> lqr = std::nullopt) {
        f_ = std::move(f);
        cost_ = std::move(cost);
        lqr_ = std::move(lqr);
        if (lqr_ && !lqr_->valid) lqr_.reset();
    }

    const MpcStepInfo& last() const { return info_; }       ///< about the latest reset() or step()
    const IlqrResult<N, M>& plan() const { return plan_; }  ///< latest plan (x, u, K)
    std::size_t fallbacks() const { return fallbacks_; }    ///< fallback steps since reset()
    bool finished() const { return opt_.mode == HorizonMode::Shrinking && steps_ >= opt_.horizon; }
    const MpcOptions& options() const { return opt_; }

private:
    using Clock = std::chrono::steady_clock;
    static double ms_since(Clock::time_point s) {
        return std::chrono::duration<double, std::milli>(Clock::now() - s).count();
    }

    std::size_t remaining() const {
        if (opt_.mode == HorizonMode::Receding) return opt_.horizon;
        return steps_ < opt_.horizon ? opt_.horizon - steps_ : 0;
    }

    /// Tell a time-dependent terminal cost where the horizon of K steps from t ends.
    void set_horizon_end(double t, std::size_t K) {
        if constexpr (requires { cost_.set_end_time(t); }) cost_.set_end_time(t + static_cast<double>(K) * h_);
    }

    Control fallback_control(const State<N>& x) {
        info_.fallback = true;
        ++fallbacks_;
        have_plan_ = false;   // cold start at the next step
        Control u{};
        if (lqr_) u = lqr_->control(x);
        for (double& v : u)
            if (!std::isfinite(v)) v = 0.0;
        return limits_.clamp(u);
    }

    /// Control i of the current plan at state x, with feedback.
    Control planned(std::size_t i, const State<N>& x) const {
        Control u = plan_.u[i];
        for (std::size_t r = 0; r < M; ++r)
            for (std::size_t c = 0; c < N; ++c) u[r] += plan_.K[i][r][c] * (x[c] - plan_.x[i][c]);
        return limits_.clamp(u);
    }

    /// Roll out the old plan, shifted by `shift` steps, from (t, x); returns its cost and, in xs, the
    /// states. The controls are inside the limits, so the solver can start from this rollout.
    double warm_rollout(double t, const State<N>& x0, std::size_t shift, std::size_t K, bool feedback,
                        std::vector<Control>& u, std::vector<State<N>>& xs) const {
        u.resize(K);
        xs.resize(K + 1);
        xs[0] = x0;
        State<N> x = x0;
        double J = 0.0;
        for (std::size_t i = 0; i < K; ++i) {
            const double ti = t + static_cast<double>(i) * h_;
            const std::size_t k = i + shift;
            if (k < plan_.u.size()) u[i] = feedback ? planned(k, x) : plan_.u[k];
            else if (lqr_) u[i] = limits_.clamp(lqr_->control(x));
            else u[i] = plan_.u.back();
            J += cost_.running(i, ti, x, u[i]);
            x = zoh_step<N, M>(opt_.ilqr.discretization, f_, ti, x, u[i], h_);
            xs[i + 1] = x;
            if (!detail::all_finite(x)) return std::numeric_limits<double>::infinity();
        }
        J += cost_.terminal(x);
        return std::isfinite(J) ? J : std::numeric_limits<double>::infinity();
    }

    /// Solve from the initial controls u; true if the result is a usable plan.
    bool solve(double t, const State<N>& x, std::vector<Control> u, std::size_t iters, bool keep_old_gains,
               std::size_t shift, std::optional<InitialRollout<N>> initial = std::nullopt) {
        IlqrOptions o = opt_.ilqr;
        o.max_iter = iters;
        o.mu_init = mu_;
        o.delta_init = delta_;
        IlqrResult<N, M> r = ilqr<N, M>(f_, cost_, x, std::move(u), h_, limits_, o, t, std::move(initial));
        for (const auto& it : r.history) {
            info_.derivs_ms += it.derivs_ms;
            info_.backward_ms += it.backward_ms;
            info_.search_ms += it.search_ms;
        }
        info_.iterations = r.iterations;
        info_.stop_reason = r.stop_reason;
        info_.warm_cost = r.initial_cost;
        info_.cost = r.cost;
        if (!std::isfinite(r.cost)) return false;
        if (opt_.carry_mu) {
            // A schedule that ran into mu_max would block every later solve: start it afresh.
            // So would mu raised by a line search that failed only because the plan is already
            // optimal to rounding (steps below settled_k): there is nothing to regularise.
            const bool settled = r.iterations == 0 && !r.history.empty() && r.history.back().k_max < opt_.settled_k;
            const bool stuck = settled || r.mu_final > opt_.ilqr.mu_max;
            mu_ = stuck ? opt_.ilqr.mu_init : r.mu_final;
            delta_ = stuck ? opt_.ilqr.delta_init : r.delta_final;
        }
        info_.mu = mu_;
        if (!r.gains_valid) {   // interrupted backward pass: keep the old gains, or none
            r.K.assign(r.u.size(), Mat<M, N>{});
            if (keep_old_gains)
                for (std::size_t i = 0; i < r.K.size() && i + shift < plan_.K.size(); ++i) r.K[i] = plan_.K[i + shift];
        }
        plan_ = std::move(r);
        have_plan_ = true;
        since_plan_ = 0;
        info_.replanned = true;
        return true;
    }

    bool cold_start(double t, const State<N>& x, std::vector<Control> guess) {
        info_.cold_start = true;
        const std::size_t K = remaining();
        if (K == 0) return false;
        set_horizon_end(t, K);
        guess.resize(K, Control{});
        mu_ = opt_.ilqr.mu_init;
        delta_ = opt_.ilqr.delta_init;
        have_plan_ = false;
        return solve(t, x, std::move(guess), opt_.first_iters, false, 0);
    }

    Control compute(double t, const State<N>& x) {
        if (fresh_) {   // first step after reset(): the plan was made for this state
            fresh_ = false;
            return planned(0, x);
        }
        info_ = {};
        info_.mu = mu_;
        if (!detail::all_finite(x) || remaining() == 0) return fallback_control(x);
        const auto start = Clock::now();
        if (!have_plan_) {
            const bool ok = cold_start(t, x, {});
            info_.solve_ms = ms_since(start);
            return ok ? planned(0, x) : fallback_control(x);
        }
        if (since_plan_ < opt_.replan_every && since_plan_ < plan_.u.size()) {
            info_.cost = plan_.cost;
            return planned(since_plan_, x);
        }
        const std::size_t K = remaining(), shift = since_plan_;
        set_horizon_end(t, K);
        std::vector<Control> plain, with_gains;
        std::vector<State<N>> x_plain, x_gains;
        const double j_plain = warm_rollout(t, x, shift, K, false, plain, x_plain);
        const double j_gains = opt_.warm_start_gains ? warm_rollout(t, x, shift, K, true, with_gains, x_gains)
                                                     : std::numeric_limits<double>::infinity();
        info_.warm_ms = ms_since(start);
        bool ok = std::isfinite(std::min(j_plain, j_gains));
        if (ok) {
            const bool gains = j_gains <= j_plain;
            info_.warm_from_gains = gains;
            InitialRollout<N> first{gains ? std::move(x_gains) : std::move(x_plain), gains ? j_gains : j_plain};
            ok = solve(t, x, gains ? std::move(with_gains) : std::move(plain), opt_.iters_per_step, true, shift,
                       std::move(first));
        }
        info_.solve_ms = ms_since(start);
        return ok ? planned(0, x) : fallback_control(x);
    }

    F f_;
    Cost cost_;
    double h_;
    ControlLimits<M> limits_;
    MpcOptions opt_;
    std::optional<LocalLqr<N, M>> lqr_;
    IlqrResult<N, M> plan_;
    MpcStepInfo info_;
    bool have_plan_ = false, fresh_ = false;
    std::size_t steps_ = 0, since_plan_ = 0, fallbacks_ = 0;
    double mu_ = 0.0, delta_ = 1.0;
};

} // namespace nds::opt
