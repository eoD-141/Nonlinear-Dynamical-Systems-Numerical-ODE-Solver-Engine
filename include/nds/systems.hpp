// SPDX-License-Identifier: MIT
#pragma once
/// \file systems.hpp
/// Benchmark dynamical systems, written as templates on the scalar type so the same
/// code is integrated with double and differentiated with Dual<double>.

#include <array>

#include "types.hpp"

namespace nds::systems {

/// Lorenz (1963): x' = sigma (y - x), y' = x (rho - z) - y, z' = x y - beta z.
struct Lorenz {
    double sigma = 10.0, rho = 28.0, beta = 8.0 / 3.0;
    template <class T>
    void operator()(double, const Vec<T, 3>& s, Vec<T, 3>& ds) const {
        ds[0] = sigma * (s[1] - s[0]);
        ds[1] = s[0] * (rho - s[2]) - s[1];
        ds[2] = s[0] * s[1] - beta * s[2];
    }
    /// Divergence of the vector field (constant): -(sigma + 1 + beta).
    double divergence() const { return -(sigma + 1.0 + beta); }
};

/// Van der Pol oscillator x'' - mu (1 - x^2) x' + x = 0 as a first-order system
/// (x0 = x, x1 = x'). Stiff for large mu.
struct VanDerPol {
    double mu = 1.0;
    template <class T>
    void operator()(double, const Vec<T, 2>& s, Vec<T, 2>& ds) const {
        ds[0] = s[1];
        ds[1] = mu * (1.0 - s[0] * s[0]) * s[1] - s[0];
    }
};

} // namespace nds::systems
