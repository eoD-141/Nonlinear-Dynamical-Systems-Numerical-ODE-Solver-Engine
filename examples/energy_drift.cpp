// SPDX-License-Identifier: MIT
// Benchmark (v0.2): long-time energy behaviour of symplectic vs non-symplectic integrators.
//
//  * Kepler problem, e = 0.6, 1000 orbits          (separable: Verlet, Forest-Ruth 4 apply)
//  * Simple pendulum, amplitude 2 rad, t in [0, 5e4] (separable)
//  * Double pendulum, theta0 = (pi/2, pi/2), t in [0, 1000] (NOT separable: implicit midpoint,
//    Gauss-Legendre 4; Verlet / Forest-Ruth do not apply)
//
// For every run: relative energy error |H - H0| / |H0| (max, final; for the double pendulum,
// whose H0 is 0, relative to the potential-well depth E_ref instead) and the least-squares slope
// of |H - H0| / |H0| against t ("drift"). Writes out/energy_<system>_<solver>.csv (t, E, dE_rel;
// thinned to about 4000 rows) and out/energy_summary.csv.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <limits>
#include <numbers>
#include <string>

#include "nds/nds.hpp"

namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;

namespace {

/// Observer: energy statistics + thinned CSV.
template <std::size_t N, class EnergyFn>
class EnergyMonitor {
public:
    /// Errors are reported relative to max(|H0|, e_scale); pass e_scale > 0 when H0 can be ~0.
    EnergyMonitor(const fs::path& csv, const std::string& header, EnergyFn E, double T, double e_scale,
                  std::size_t rows = 4000)
        : out_(csv), E_(E), dt_out_(T / static_cast<double>(rows)), e_scale_(e_scale) {
        out_ << std::setprecision(std::numeric_limits<double>::max_digits10);
        out_ << "# " << header << "\nt,E,dE_rel\n";
    }
    void operator()(double t, const nds::State<N>& x) {
        const double e = E_(x);
        if (!init_) { H0_ = e; ref_ = std::max(std::abs(e), e_scale_); init_ = true; }
        const double d = std::abs(e - H0_) / ref_;
        if (!std::isfinite(d)) { blown_ = true; }
        max_ = std::max(max_, d);
        final_ = d;
        // least squares d = a + b t, accumulated online
        ++n_; st_ += t; sd_ += d; stt_ += t * t; std_ += t * d;
        if (t >= next_out_) { out_ << t << ',' << e << ',' << d << '\n'; next_out_ = t + dt_out_; }
    }
    double max_rel() const { return blown_ ? std::numeric_limits<double>::infinity() : max_; }
    double final_rel() const { return final_; }
    double slope() const {
        const double n = static_cast<double>(n_);
        const double den = n * stt_ - st_ * st_;
        return den != 0.0 ? (n * std_ - st_ * sd_) / den : 0.0;
    }

private:
    std::ofstream out_;
    EnergyFn E_;
    double dt_out_, next_out_ = -1.0, e_scale_, ref_ = 1.0;
    double H0_ = 0.0, max_ = 0.0, final_ = 0.0;
    double st_ = 0, sd_ = 0, stt_ = 0, std_ = 0;
    std::size_t n_ = 0;
    bool init_ = false, blown_ = false;
};

struct Summary {
    std::ofstream out;
    explicit Summary(const fs::path& p) : out(p) {
        out << std::setprecision(6);
        out << "system,solver,param,success,steps,f_evals,jac_evals,newton_iters,max_rel_dE,final_rel_dE,"
               "drift_per_time,wall_ms\n";
        std::printf("%-16s %-18s %-10s %9s %11s %9s %12s %12s %12s %9s\n", "system", "solver", "param", "steps",
                    "f_evals", "newton", "max|dE|/E0", "final", "drift/t", "wall_ms");
    }
    template <class Mon>
    void add(const char* sys, const char* solver, const char* param, const nds::SolverStats& s, const Mon& m,
             double ms) {
        out << sys << ',' << solver << ',' << param << ',' << (s.success ? 1 : 0) << ',' << s.steps << ','
            << s.f_evals << ',' << s.jac_evals << ',' << s.newton_iters << ',' << m.max_rel() << ','
            << m.final_rel() << ',' << m.slope() << ',' << ms << '\n';
        std::printf("%-16s %-18s %-10s %9zu %11zu %9zu %12.3e %12.3e %12.3e %9.1f%s\n", sys, solver, param, s.steps,
                    s.f_evals, s.newton_iters, m.max_rel(), m.final_rel(), m.slope(), ms, s.success ? "" : "  FAIL");
    }
};

template <std::size_t N, class Sys, class Solver, class EFn>
void run(Summary& sum, const fs::path& out, const char* sys_name, const char* solver_name, const char* param,
         const Sys& sys, const Solver& solver, nds::State<N> x0, double T, EFn E, double e_scale = 0.0) {
    EnergyMonitor<N, EFn> mon(out / ("energy_" + std::string(sys_name) + "_" + solver_name + ".csv"),
                              std::string("system=") + sys_name + " solver=" + solver_name + " " + param, E, T,
                              e_scale);
    nds::SolverStats s;
    const auto t0 = Clock::now();
    s = solver.integrate(sys, 0.0, T, x0, mon);
    const double ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    sum.add(sys_name, solver_name, param, s, mon, ms);
}

} // namespace

int main(int argc, char** argv) {
    const fs::path out = argc > 1 ? fs::path(argv[1]) : fs::path("out");
    fs::create_directories(out);
    Summary sum(out / "energy_summary.csv");
    const double pi = std::numbers::pi;

    auto tol = [](double r) { nds::SolverOptions o; o.rtol = r; o.atol = r; return o; };

    // ---------------------------------------------------------------- Kepler
    {
        const nds::systems::Kepler k;
        const auto x0 = nds::systems::Kepler::initial(0.6);   // H0 = -1/2, period 2 pi
        const double T = 2.0 * pi * 1000.0;
        auto E = [&](const nds::State<4>& x) { return k.energy(x); };
        const double h = 0.01;
        run<4>(sum, out, "kepler", "verlet", "h=1e-2", k, nds::VelocityVerlet(h), x0, T, E);
        run<4>(sum, out, "kepler", "forest_ruth4", "h=1e-2", k, nds::ForestRuth4(h), x0, T, E);
        run<4>(sum, out, "kepler", "implicit_midpoint", "h=1e-2", k, nds::ImplicitMidpoint(h), x0, T, E);
        run<4>(sum, out, "kepler", "gauss_legendre4", "h=1e-2", k, nds::GaussLegendre4(h), x0, T, E);
        run<4>(sum, out, "kepler", "rk4", "h=1e-2", k, nds::RK4(h), x0, T, E);
        run<4>(sum, out, "kepler", "dp45_1e-6", "rtol=1e-6", k, nds::DormandPrince45(tol(1e-6)), x0, T, E);
        run<4>(sum, out, "kepler", "dp45_1e-10", "rtol=1e-10", k, nds::DormandPrince45(tol(1e-10)), x0, T, E);
    }
    // --------------------------------------------------------- simple pendulum
    {
        const nds::systems::SimplePendulum p;
        const nds::State<2> x0{2.0, 0.0};
        const double T = 5.0e4;
        auto E = [&](const nds::State<2>& x) { return p.energy(x); };
        const double h = 0.05;
        run<2>(sum, out, "pendulum", "verlet", "h=5e-2", p, nds::VelocityVerlet(h), x0, T, E);
        run<2>(sum, out, "pendulum", "forest_ruth4", "h=5e-2", p, nds::ForestRuth4(h), x0, T, E);
        run<2>(sum, out, "pendulum", "rk4", "h=5e-2", p, nds::RK4(h), x0, T, E);
        run<2>(sum, out, "pendulum", "dp45_1e-6", "rtol=1e-6", p, nds::DormandPrince45(tol(1e-6)), x0, T, E);
        run<2>(sum, out, "pendulum", "dp45_1e-10", "rtol=1e-10", p, nds::DormandPrince45(tol(1e-10)), x0, T, E);
    }
    // --------------------------------------------------------- double pendulum
    {
        const nds::systems::DoublePendulum dp;                 // m = l = 1, g = 9.81
        const nds::State<4> x0{pi / 2, pi / 2, 0.0, 0.0};      // canonical (theta, p)
        const double T = 1000.0;
        auto E = [&](const nds::State<4>& x) { return dp.energy(x); };
        // H0 = 0 for this start (both rods horizontal, at rest), so errors are reported relative to
        // E_ref = (m1 + m2) g l1 + m2 g l2, the depth of the potential well below the pivot.
        const double Eref = (dp.m1 + dp.m2) * dp.g * dp.l1 + dp.m2 * dp.g * dp.l2;
        const double h = 1e-3;
        nds::GaussNewtonParams loose;
        loose.tol = 1e-8;
        run<4>(sum, out, "double_pendulum", "implicit_midpoint", "h=1e-3", dp, nds::ImplicitMidpoint(h), x0, T, E, Eref);
        run<4>(sum, out, "double_pendulum", "implicit_mid_loose", "h=1e-3,tol=1e-8", dp,
               nds::ImplicitMidpoint(h, loose), x0, T, E, Eref);
        run<4>(sum, out, "double_pendulum", "gauss_legendre4", "h=1e-3", dp, nds::GaussLegendre4(h), x0, T, E, Eref);
        run<4>(sum, out, "double_pendulum", "rk4", "h=1e-3", dp, nds::RK4(h), x0, T, E, Eref);
        run<4>(sum, out, "double_pendulum", "dp45_1e-6", "rtol=1e-6", dp, nds::DormandPrince45(tol(1e-6)), x0, T, E, Eref);
        run<4>(sum, out, "double_pendulum", "dp45_1e-10", "rtol=1e-10", dp, nds::DormandPrince45(tol(1e-10)), x0, T, E, Eref);
        run<4>(sum, out, "double_pendulum", "crank_nicolson", "rtol=1e-6", dp, nds::CrankNicolsonNewton(tol(1e-6)), x0,
               T, E, Eref);
    }
    std::printf("\nWrote %s\n", (out / "energy_summary.csv").string().c_str());
    return 0;
}
