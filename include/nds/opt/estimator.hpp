// SPDX-License-Identifier: MIT
#pragma once
/// \file opt/estimator.hpp
/// Online estimation of the state and of unknown model parameters from noisy sensors (v0.7).
///
/// Extended Kalman filter on the augmented state z = (x, p) with p_{k+1} = p_k + noise, the
/// integrating-disturbance model of Rawlings, Mayne & Diehl ("Model Predictive Control", 2nd ed.,
/// Eq. 1.42-1.43); the recursion is the one of their Sec. 4.4.2. A constant disturbance is a
/// parameter like any other. The prediction is the RK4 zero-order-hold map that the controller
/// plans with, and its Jacobian is exact (dual numbers).
///
/// Sensors read single states with independent noise and are processed one at a time, which
/// equals the joint update and needs no matrix inverse. The covariance is updated in Joseph form.
///
/// A parameter is only learned while it influences the motion: the mass of a pendulum that
/// balances with zero net torque is invisible. Its variance is therefore capped, so that it does
/// not grow without bound in the meantime.
///
/// No convergence guarantee: an EKF used for parameters can be biased or diverge (L. Ljung, IEEE
/// Trans. Automatic Control 24(1), 1979).

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <utility>

#include "../linalg.hpp"
#include "../types.hpp"
#include "discretize.hpp"

namespace nds::opt {

/// A model f(t, x, u, p, dx) with its parameters fixed: usable wherever f(t, x, u, dx) is expected.
template <std::size_t N, std::size_t M, std::size_t P, class F>
struct FixedParameters {
    F f{};
    Vec<double, P> p{};
    template <class T>
    void operator()(double t, const Vec<T, N>& x, const Vec<T, M>& u, Vec<T, N>& dx) const {
        Vec<T, P> pt;
        for (std::size_t i = 0; i < P; ++i) pt[i] = T(p[i]);
        f(t, x, u, pt, dx);
    }
};

template <std::size_t N>
constexpr Vec<double, N> filled(double v) {
    Vec<double, N> r{};
    for (double& e : r) e = v;
    return r;
}

/// All `sd` values are standard deviations; `rate` values are standard deviations per sqrt(second).
template <std::size_t N, std::size_t P>
struct EstimatorOptions {
    Vec<double, P> p0{};                         ///< first guess
    Vec<double, P> p_sd{};                       ///< its uncertainty, also the cap; 0 keeps p fixed at p0
    Vec<double, P> p_rate{};                     ///< random walk: how fast p may change
    Vec<double, P> p_min = filled<P>(-std::numeric_limits<double>::infinity());
    Vec<double, P> p_max = filled<P>(std::numeric_limits<double>::infinity());
    State<N> x_sd{};                             ///< uncertainty of the initial state
    State<N> x_rate{};                           ///< model error of the states
    std::array<bool, N> measured = [] { std::array<bool, N> m{}; m.fill(true); return m; }();
    State<N> y_sd{};                             ///< sensor noise
    /// A normalised innovation squared above this is taken for a sudden jump of the state (a kick):
    /// the state uncertainty is reset to `jump_sd` and the parameters are left alone for that step.
    /// For a consistent filter it is chi-square distributed with one degree of freedom per sensor:
    /// 30 is exceeded with probability 3.1e-7 per step for 2 sensors and 4.9e-6 for 4.
    double gate = 30.0;                          ///< infinity switches the gate off
    State<N> jump_sd = filled<N>(1.0);
};

/// F is called as f(t, x, u, p, dx) with double and Dual<double>.
/// Usage: reset(x0), then update(t, y, u_prev) once per control step, u_prev being the control
/// that was really applied during the step that ends at t (ignored in the first call).
template <std::size_t N, std::size_t M, std::size_t P, class F>
class Estimator {
public:
    static constexpr std::size_t NA = N + P;

    Estimator(F f, double h, EstimatorOptions<N, P> opt) : aug_{std::move(f)}, h_(h), opt_(std::move(opt)) { reset({}); }

    void reset(const State<N>& x0) {
        z_ = {};
        C_ = {};
        for (std::size_t i = 0; i < N; ++i) { z_[i] = x0[i]; C_[i][i] = sq(opt_.x_sd[i]); }
        for (std::size_t i = 0; i < P; ++i) { z_[N + i] = opt_.p0[i]; C_[N + i][N + i] = sq(opt_.p_sd[i]); }
        clamp_parameters();
        first_ = true;
        jumps_ = 0;
        nis_ = 0.0;
        jumped_ = false;
    }

    /// Predict with u_prev from t - h to t (not in the first call), then correct with y.
    /// Entries of y that are not measured are ignored.
    void update(double t, const State<N>& y, const Vec<double, M>& u_prev) {
        if (!first_) predict(t - h_, u_prev);
        first_ = false;
        const Vec<double, NA> z = z_;
        const Matrix<NA> C = C_;
        nis_ = correct(y);
        jumped_ = !(nis_ <= opt_.gate);
        if (jumped_) {
            ++jumps_;
            z_ = z;
            C_ = C;
            for (std::size_t i = 0; i < N; ++i) {
                for (std::size_t j = 0; j < NA; ++j) C_[i][j] = C_[j][i] = 0.0;
                C_[i][i] = sq(opt_.jump_sd[i]);
            }
            correct(y);   // state and parameters are uncorrelated now: p does not move
        }
        clamp_parameters();
    }

    State<N> x() const {
        State<N> r;
        for (std::size_t i = 0; i < N; ++i) r[i] = z_[i];
        return r;
    }
    Vec<double, P> p() const {
        Vec<double, P> r;
        for (std::size_t i = 0; i < P; ++i) r[i] = z_[N + i];
        return r;
    }
    double x_sd(std::size_t i) const { return std::sqrt(C_[i][i]); }
    double p_sd(std::size_t i) const { return std::sqrt(C_[N + i][N + i]); }
    const Matrix<NA>& covariance() const { return C_; }   ///< of (x, p)
    double nis() const { return nis_; }                   ///< normalised innovation squared of the last update
    bool jumped() const { return jumped_; }               ///< the last update tripped the gate
    std::size_t jumps() const { return jumps_; }          ///< how often it did since reset()

private:
    static double sq(double v) { return v * v; }

    struct Augmented {
        F f;
        template <class T>
        void operator()(double t, const Vec<T, NA>& z, const Vec<T, M>& u, Vec<T, NA>& dz) const {
            Vec<T, N> x, dx;
            Vec<T, P> p;
            for (std::size_t i = 0; i < N; ++i) x[i] = z[i];
            for (std::size_t i = 0; i < P; ++i) p[i] = z[N + i];
            f(t, x, u, p, dx);
            for (std::size_t i = 0; i < N; ++i) dz[i] = dx[i];
            for (std::size_t i = 0; i < P; ++i) dz[N + i] = T(0.0);
        }
    };

    void predict(double t, const Vec<double, M>& u) {
        Mat<NA, NA> A{};
        Mat<NA, M> B{};
        z_ = rk4_zoh_jacobian<NA, M>(aug_, t, z_, u, h_, A, B);
        // A C A^T, formed as (A (A C)^T) with C symmetric
        const Matrix<NA> AC = linalg::matmul(A, C_);
        for (std::size_t i = 0; i < NA; ++i)
            for (std::size_t j = 0; j < NA; ++j) {
                double s = 0.0;
                for (std::size_t k = 0; k < NA; ++k) s += AC[i][k] * A[j][k];
                C_[i][j] = s;
            }
        for (std::size_t i = 0; i < N; ++i) C_[i][i] += h_ * sq(opt_.x_rate[i]);
        for (std::size_t i = 0; i < P; ++i) C_[N + i][N + i] += h_ * sq(opt_.p_rate[i]);
        linalg::symmetrize(C_);
        // Cap the parameter variances. Scaling row and column together keeps C positive semidefinite.
        for (std::size_t i = N; i < NA; ++i) {
            const double cap = sq(opt_.p_sd[i - N]);
            if (C_[i][i] <= cap) continue;
            const double s = std::sqrt(cap / C_[i][i]);
            for (std::size_t j = 0; j < NA; ++j) { C_[i][j] *= s; C_[j][i] *= s; }
        }
    }

    /// Kalman update, one sensor at a time; returns the normalised innovation squared.
    double correct(const State<N>& y) {
        double nis = 0.0;
        for (std::size_t s = 0; s < N; ++s) {
            if (!opt_.measured[s]) continue;
            const double r = sq(opt_.y_sd[s]), S = C_[s][s] + r;
            if (!(S > 0.0)) continue;   // exact sensor of an exactly known state
            const double e = y[s] - z_[s];
            nis += e * e / S;
            Vec<double, NA> L;
            for (std::size_t i = 0; i < NA; ++i) L[i] = C_[i][s] / S;
            for (std::size_t i = 0; i < NA; ++i) z_[i] += L[i] * e;
            // Joseph form (I - L c) C (I - L c)^T + r L L^T with c = unit row s
            const Vec<double, NA> row = C_[s];
            for (std::size_t i = 0; i < NA; ++i)
                for (std::size_t j = 0; j < NA; ++j) C_[i][j] -= L[i] * row[j];
            Vec<double, NA> col;
            for (std::size_t i = 0; i < NA; ++i) col[i] = C_[i][s];
            for (std::size_t i = 0; i < NA; ++i)
                for (std::size_t j = 0; j < NA; ++j) C_[i][j] += (r * L[i] - col[i]) * L[j];
            linalg::symmetrize(C_);
        }
        return nis;
    }

    void clamp_parameters() {
        for (std::size_t i = 0; i < P; ++i) z_[N + i] = std::clamp(z_[N + i], opt_.p_min[i], opt_.p_max[i]);
    }

    Augmented aug_;
    double h_;
    EstimatorOptions<N, P> opt_;
    Vec<double, NA> z_{};
    Matrix<NA> C_{};
    bool first_ = true, jumped_ = false;
    std::size_t jumps_ = 0;
    double nis_ = 0.0;
};

} // namespace nds::opt
