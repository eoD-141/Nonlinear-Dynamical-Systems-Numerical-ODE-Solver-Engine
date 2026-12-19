// SPDX-License-Identifier: MIT
#pragma once
/// \file trajectory_opt.hpp
/// Trajectory optimisation (v0.5): iLQR with box control limits, RK4 zero-order-hold
/// discretisation with exact Dual-number Jacobians, quadratic and general costs.

#include "opt/discretize.hpp"
#include "opt/cost.hpp"
#include "opt/box_qp.hpp"
#include "opt/ilqr.hpp"
