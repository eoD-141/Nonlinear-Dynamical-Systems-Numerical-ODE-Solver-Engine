// SPDX-License-Identifier: MIT
#pragma once
/// \file nds.hpp
/// Umbrella header for the Nonlinear Dynamical Systems engine.

#define NDS_VERSION_MAJOR 0
#define NDS_VERSION_MINOR 6
#define NDS_VERSION_PATCH 0

#include "types.hpp"
#include "autodiff.hpp"
#include "linalg.hpp"
#include "integrators.hpp"
#include "io.hpp"
#include "systems.hpp"
#include "symplectic.hpp"
#include "eigen.hpp"
#include "stability.hpp"
#include "chaos.hpp"
#include "trajectory_opt.hpp"
#include "expr/parser.hpp"
#include "expr/model.hpp"
#include "expr/presets.hpp"
#include "runtime.hpp"
#include "runtime_chaos.hpp"
