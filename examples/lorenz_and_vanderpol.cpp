// SPDX-License-Identifier: MIT
// Benchmark: chaotic Lorenz attractor + stiff Van der Pol oscillator (mu = 500).
// Writes CSV trajectories and a run summary to ./out (or the directory given as argv[1]).

#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <string>

#include "nds/nds.hpp"

namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;

template <class Fn>
static double time_ms(Fn&& fn) {
    const auto t0 = Clock::now();
    fn();
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

static void print_row(const char* sys, const char* solver, const nds::SolverStats& s, double ms) {
    std::printf("%-10s %-16s %4s %10zu %9zu %12zu %9zu %11.3e %11.3e %10.1f\n", sys, solver, s.success ? "ok" : "FAIL",
                s.accepted, s.rejected, s.f_evals, s.newton_iters, s.h_min_used, s.h_max_used, ms);
}

int main(int argc, char** argv) {
    const fs::path out = argc > 1 ? fs::path(argv[1]) : fs::path("out");
    fs::create_directories(out);
    nds::io::SummaryWriter summary(out / "summary.csv");

    std::printf("%-10s %-16s %4s %10s %9s %12s %9s %11s %11s %10s\n", "system", "solver", "", "accepted",
                "rejected", "f_evals", "newton", "h_min", "h_max", "wall_ms");

    // ------------------------------------------------------------------ Lorenz
    const nds::systems::Lorenz lorenz;            // sigma=10, rho=28, beta=8/3
    const nds::State<3> l0{1.0, 1.0, 1.0};
    const double TL = 50.0;
    {
        nds::State<3> x = l0;
        nds::io::TrajectoryWriter<3> w(out / "lorenz_rk4.csv", "system=lorenz solver=rk4 h=0.01");
        nds::SolverStats s;
        const double ms = time_ms([&] { s = nds::RK4(0.01).integrate(lorenz, 0.0, TL, x, w); });
        print_row("lorenz", "rk4 h=1e-2", s, ms);
        summary.add("lorenz", "rk4_h1e-2", s, ms);
    }
    {
        nds::SolverOptions o; o.rtol = 1e-8; o.atol = 1e-10;
        nds::State<3> x = l0;
        nds::io::TrajectoryWriter<3> w(out / "lorenz_dp45.csv", "system=lorenz solver=dp45 rtol=1e-8 atol=1e-10");
        nds::SolverStats s;
        const double ms = time_ms([&] { s = nds::DormandPrince45(o).integrate(lorenz, 0.0, TL, x, w); });
        print_row("lorenz", "dp45 rtol=1e-8", s, ms);
        summary.add("lorenz", "dp45_rtol1e-8", s, ms);

        // Phase-space contraction: trace of the exact Jacobian equals -(sigma+1+beta) everywhere.
        const auto J = nds::jacobian<3>(lorenz, TL, x);
        std::printf("  Lorenz: trace J(x(T)) = %.12f, analytic -(sigma+1+beta) = %.12f\n",
                    J[0][0] + J[1][1] + J[2][2], lorenz.divergence());
    }
    {
        // Sensitive dependence: RK4 (h = 0.01) vs DP45 (rtol 1e-8), compared on a 0.01 grid.
        nds::SolverOptions o; o.rtol = 1e-8; o.atol = 1e-10;
        nds::State<3> a = l0, b = l0;
        const nds::RK4 rk(0.01);
        const nds::DormandPrince45 dp(o);
        double t = 0.0, t_div = -1.0;
        for (int k = 0; k < 5000; ++k) {
            rk.integrate(lorenz, t, t + 0.01, a);
            dp.integrate(lorenz, t, t + 0.01, b);
            t += 0.01;
            const double d = std::sqrt((a[0] - b[0]) * (a[0] - b[0]) + (a[1] - b[1]) * (a[1] - b[1]) +
                                       (a[2] - b[2]) * (a[2] - b[2]));
            if (d > 1.0) { t_div = t; break; }
        }
        if (t_div > 0)
            std::printf("  Lorenz: RK4 and DP45 trajectories separate by > 1 at t = %.2f (chaos amplifies truncation error)\n", t_div);
        else
            std::printf("  Lorenz: RK4 and DP45 stayed within distance 1 up to t = %.0f\n", TL);
    }

    // ------------------------------------------------------------- Van der Pol
    const nds::systems::VanDerPol vdp{500.0};
    const nds::State<2> v0{2.0, 0.0};
    const double TV = 3000.0;
    nds::SolverOptions ov; ov.rtol = 1e-6; ov.atol = 1e-6;
    {
        nds::State<2> x = v0;
        nds::io::TrajectoryWriter<2> w(out / "vdp_cn.csv", "system=vanderpol mu=500 solver=crank_nicolson rtol=1e-6 atol=1e-6");
        nds::SolverStats s;
        const double ms = time_ms([&] { s = nds::CrankNicolsonNewton(ov).integrate(vdp, 0.0, TV, x, w); });
        print_row("vdp500", "crank-nicolson", s, ms);
        summary.add("vdp_mu500", "crank_nicolson", s, ms);
    }
    {
        nds::State<2> x = v0;
        nds::io::TrajectoryWriter<2> w(out / "vdp_be.csv", "system=vanderpol mu=500 solver=backward_euler rtol=1e-6 atol=1e-6");
        nds::SolverStats s;
        const double ms = time_ms([&] { s = nds::BackwardEulerNewton(ov).integrate(vdp, 0.0, TV, x, w); });
        print_row("vdp500", "backward-euler", s, ms);
        summary.add("vdp_mu500", "backward_euler", s, ms);
    }
    {
        nds::State<2> x = v0;
        // DP45 takes ~10^6 steps here; keep every 100th row to bound the file size.
        nds::io::TrajectoryWriter<2> w(out / "vdp_dp45.csv", "system=vanderpol mu=500 solver=dp45 rtol=1e-6 atol=1e-6 stride=100", 100);
        nds::SolverStats s;
        const double ms = time_ms([&] { s = nds::DormandPrince45(ov).integrate(vdp, 0.0, TV, x, w); });
        print_row("vdp500", "dp45", s, ms);
        summary.add("vdp_mu500", "dp45", s, ms);
    }

    std::printf("\nCSV written to %s\n", fs::absolute(out).string().c_str());
    return 0;
}
