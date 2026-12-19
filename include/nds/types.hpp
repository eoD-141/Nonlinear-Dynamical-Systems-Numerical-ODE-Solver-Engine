// SPDX-License-Identifier: MIT
#pragma once
/// \file types.hpp
/// Core state types, solver options and statistics shared by all integrators.

#include <array>
#include <cstddef>
#include <limits>

namespace nds {

/// Fixed-size state vector x in R^N.
template <class T, std::size_t N>
using Vec = std::array<T, N>;

template <std::size_t N>
using State = Vec<double, N>;

/// Dense R x C matrix stored row-major as an array of rows (v0.5).
template <std::size_t R, std::size_t C>
using Mat = std::array<std::array<double, C>, R>;

/// Dense N x N matrix stored row-major as an array of rows (the same type as Mat<N, N>).
template <std::size_t N>
using Matrix = Mat<N, N>;

/// Options common to adaptive integrators.
struct SolverOptions {
    double rtol = 1e-6;                 ///< relative tolerance
    double atol = 1e-9;                 ///< absolute tolerance
    double h0 = 0.0;                    ///< initial step; 0 => automatic (Hairer HINIT)
    double h_min = 1e-14;               ///< abort if |h| falls below this
    double h_max = std::numeric_limits<double>::infinity();
    std::size_t max_steps = 50'000'000; ///< hard cap on attempted steps
};

/// Work counters reported by every integrator.
struct SolverStats {
    std::size_t steps = 0;              ///< attempted steps
    std::size_t accepted = 0;
    std::size_t rejected = 0;
    std::size_t f_evals = 0;            ///< right-hand-side evaluations (double)
    std::size_t jac_evals = 0;          ///< Jacobian evaluations (each = N dual sweeps)
    std::size_t newton_iters = 0;
    std::size_t lu_factorizations = 0;
    std::size_t newton_failures = 0;
    double h_min_used = std::numeric_limits<double>::infinity();
    double h_max_used = 0.0;
    bool success = true;

    void record_step(double h) noexcept {
        const double a = h < 0 ? -h : h;
        if (a < h_min_used) h_min_used = a;
        if (a > h_max_used) h_max_used = a;
    }
};

} // namespace nds
