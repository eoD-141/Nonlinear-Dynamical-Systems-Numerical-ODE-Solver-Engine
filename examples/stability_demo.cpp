// SPDX-License-Identifier: MIT
// Demo (v0.2): equilibria and their linear stability for Lorenz, Van der Pol and the double
// pendulum. Prints each equilibrium, the eigenvalues of the exact Jacobian there, and the
// classification; writes out/stability.csv.

#include <cmath>
#include <complex>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <numbers>
#include <string>
#include <vector>

#include "nds/nds.hpp"

namespace fs = std::filesystem;

namespace {

template <std::size_t N>
void report(std::ofstream& csv, const char* sys, const nds::EquilibriumAnalysis<N>& a) {
    std::printf("%-16s x* = (", sys);
    for (std::size_t i = 0; i < N; ++i) std::printf("%s% .10f", i ? ", " : "", a.point.x[i]);
    std::printf(")  |f| = %.1e  %s\n", a.point.residual, std::string(nds::to_string(a.stability.type)).c_str());
    std::printf("%-16s eigenvalues:", "");
    for (const auto& l : a.stability.eig.values) std::printf("  % .8f%+.8fi", l.real(), l.imag());
    std::printf("\n");
    csv << sys << ",\"";
    for (std::size_t i = 0; i < N; ++i) csv << (i ? " " : "") << a.point.x[i];
    csv << "\"," << a.point.residual << ',' << nds::to_string(a.stability.type) << ',' << a.stability.n_stable << ','
        << a.stability.n_center << ',' << a.stability.n_unstable << ",\"";
    for (std::size_t i = 0; i < N; ++i)
        csv << (i ? " " : "") << a.stability.eig.values[i].real() << (a.stability.eig.values[i].imag() >= 0 ? "+" : "")
            << a.stability.eig.values[i].imag() << 'i';
    csv << "\"\n";
}

} // namespace

int main(int argc, char** argv) {
    const fs::path out = argc > 1 ? fs::path(argv[1]) : fs::path("out");
    fs::create_directories(out);
    std::ofstream csv(out / "stability.csv");
    csv << std::setprecision(12);
    csv << "system,x_star,residual,type,n_stable,n_center,n_unstable,eigenvalues\n";
    const double pi = std::numbers::pi;

    // Lorenz: multi-start over a grid of guesses finds the origin and C+-.
    {
        const nds::systems::Lorenz lz;
        std::vector<nds::State<3>> guesses;
        for (double a : {-12.0, -6.0, -1.0, 0.3, 1.0, 6.0, 12.0})
            for (double z : {0.5, 15.0, 30.0}) guesses.push_back({a, a, z});
        for (const auto& e : nds::analyze_all<3>(lz, guesses)) report(csv, "lorenz", e);
        std::printf("%-16s Hopf value rho_H = sigma(sigma+beta+3)/(sigma-beta-1) = %.6f (rho = %.1f)\n\n", "",
                    lz.sigma * (lz.sigma + lz.beta + 3.0) / (lz.sigma - lz.beta - 1.0), lz.rho);
    }
    // Van der Pol, mu = 500 and mu = 1.
    {
        report(csv, "vanderpol_mu500", nds::analyze<2>(nds::systems::VanDerPol{500.0}, nds::State<2>{0.1, 0.1}));
        report(csv, "vanderpol_mu1", nds::analyze<2>(nds::systems::VanDerPol{1.0}, nds::State<2>{0.1, 0.1}));
        std::printf("\n");
    }
    // Double pendulum: the four equilibria (0,0), (0,pi), (pi,0), (pi,pi) with zero momenta.
    {
        const nds::systems::DoublePendulum dp;
        for (double a : {0.0, pi})
            for (double b : {0.0, pi})
                report(csv, "double_pendulum", nds::analyze<4>(dp, nds::State<4>{a + 0.03, b - 0.02, 0.0, 0.0}));
    }
    std::printf("\nWrote %s\n", (out / "stability.csv").string().c_str());
    return 0;
}
