// SPDX-License-Identifier: MIT
#pragma once
/// \file io.hpp
/// CSV output for trajectories and run summaries.

#include <cstddef>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <limits>
#include <stdexcept>
#include <string>

#include "types.hpp"

namespace nds::io {

/// Streams (t, x0..x_{N-1}, h) rows to a CSV file. Usable directly as an integrator observer.
/// Values are written with 17 significant digits so doubles round-trip exactly.
template <std::size_t N>
class TrajectoryWriter {
public:
    TrajectoryWriter(const std::filesystem::path& path, const std::string& header_comment,
                     std::size_t stride = 1)
        : out_(path), stride_(stride == 0 ? 1 : stride) {
        if (!out_) throw std::runtime_error("cannot open " + path.string());
        out_ << std::setprecision(std::numeric_limits<double>::max_digits10);
        if (!header_comment.empty()) out_ << "# " << header_comment << '\n';
        out_ << 't';
        for (std::size_t i = 0; i < N; ++i) out_ << ",x" << i;
        out_ << ",h\n";
    }

    void operator()(double t, const State<N>& x) {
        const double h = has_prev_ ? t - t_prev_ : 0.0;
        t_prev_ = t;
        has_prev_ = true;
        if (count_++ % stride_ != 0) return;
        out_ << t;
        for (double v : x) out_ << ',' << v;
        out_ << ',' << h << '\n';
    }

private:
    std::ofstream out_;
    std::size_t stride_;
    std::size_t count_ = 0;
    double t_prev_ = 0.0;
    bool has_prev_ = false;
};

/// Appends one row per solver run to a summary CSV.
class SummaryWriter {
public:
    explicit SummaryWriter(const std::filesystem::path& path) : out_(path) {
        if (!out_) throw std::runtime_error("cannot open " + path.string());
        out_ << std::setprecision(std::numeric_limits<double>::max_digits10);
        out_ << "system,solver,success,steps,accepted,rejected,f_evals,jac_evals,newton_iters,"
                "lu_factorizations,newton_failures,h_min,h_max,wall_ms\n";
    }
    void add(const std::string& system, const std::string& solver, const SolverStats& s, double wall_ms) {
        out_ << system << ',' << solver << ',' << (s.success ? 1 : 0) << ',' << s.steps << ',' << s.accepted << ','
             << s.rejected << ',' << s.f_evals << ',' << s.jac_evals << ',' << s.newton_iters << ','
             << s.lu_factorizations << ',' << s.newton_failures << ',' << s.h_min_used << ',' << s.h_max_used
             << ',' << wall_ms << '\n';
    }

private:
    std::ofstream out_;
};

} // namespace nds::io
