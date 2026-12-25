// SPDX-License-Identifier: MIT
#pragma once
/// \file trajectory_opt.hpp
/// Trajectory optimisation (v0.5): iLQR with box control limits, RK4 zero-order-hold
/// discretisation with exact Dual-number Jacobians, quadratic and general costs.
/// Model-predictive control (v0.6): iLQR re-solved at every control step, Riccati terminal cost,
/// closed-loop simulation on a plant that may differ from the model.
/// Online estimation (v0.7): extended Kalman filter for the state and unknown parameters.

#include "opt/discretize.hpp"
#include "opt/cost.hpp"
#include "opt/box_qp.hpp"
#include "opt/ilqr.hpp"
#include "opt/dare.hpp"
#include "opt/mpc.hpp"
#include "opt/closed_loop.hpp"
#include "opt/estimator.hpp"
