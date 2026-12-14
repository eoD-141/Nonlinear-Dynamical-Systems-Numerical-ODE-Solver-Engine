# Nonlinear Dynamical Systems & Numerical ODE Solver Engine

A header-only **C++20** library for integrating nonlinear ODEs x' = f(t, x), x ∈ ℝᴺ, written from scratch: no SciPy, SUNDIALS or Boost.Odeint. A small Python script plots the CSV output.

**Version 0.1.0** includes forward-mode automatic differentiation, three integrators (one explicit fixed-step, one explicit adaptive and one implicit), and a Lorenz / stiff Van der Pol benchmark.

For why the solvers, tolerances and step controllers are built this way, see the [design rationale](docs/DESIGN_RATIONALE.md).

| Module | Status |
|---|---|
| `autodiff.hpp`: `Dual<T>` numbers and an exact Jacobian | v0.1.0 |
| `integrators.hpp`: RK4, Dormand–Prince 5(4) with FSAL and PI control, implicit θ-method (Crank–Nicolson / Backward Euler) with damped Newton | v0.1.0 |
| `linalg.hpp`: dense LU with partial pivoting, weighted RMS norm | v0.1.0 |
| `io.hpp`: CSV trajectory and summary writers | v0.1.0 |
| Symplectic Velocity-Verlet / Ruth-4, double pendulum energy drift | planned v0.2 |
| `stability.hpp`: Newton fixed-point finder and eigenvalue classification | planned v0.2 |
| `chaos.hpp`: Benettin Lyapunov exponent, Poincaré sections, OpenMP bifurcation sweeps | planned v0.3 |
| `trajectory_opt.hpp`: iLQR | planned v0.4 |

---

## Building

You need CMake ≥ 3.20 and a C++20 compiler. Tests download Catch2 v3.7.1 through `FetchContent`, so the first configure needs an internet connection. To build without tests, pass `-DNDS_BUILD_TESTS=OFF`.

### Windows: VS Code with the MSVC compiler from Visual Studio 2022
1. In the Visual Studio Installer, make sure the **Desktop development with C++** workload is installed.
2. In VS Code, install Microsoft's **C/C++** and **CMake Tools** extensions.
3. Open the repository folder and pick the configure preset **MSVC (VS 2022) Release** (`CMakePresets.json`). You can also choose the kit *Visual Studio Community 2022 Release - amd64*.
4. Build, then run the tests from the CMake Tools status bar. From a *Developer PowerShell for VS 2022* you can instead run:
   ```powershell
   cmake --preset msvc-release
   cmake --build --preset msvc-release
   ctest --preset msvc-release
   .\build\msvc\Release\lorenz_and_vanderpol.exe out
   ```

### Linux / macOS (GCC or Clang)
```bash
cmake --preset gcc-release
cmake --build --preset gcc-release -j
ctest --preset gcc-release
./build/gcc-release/lorenz_and_vanderpol out
python3 python/plot_v010.py out      # needs numpy + matplotlib
```

### Options
| Option | Default | Effect |
|---|---|---|
| `NDS_BUILD_TESTS` | ON | Catch2 unit tests (`nds_tests`) |
| `NDS_BUILD_EXAMPLES` | ON | `lorenz_and_vanderpol` benchmark |
| `NDS_USE_OPENMP` | ON | Links `OpenMP::OpenMP_CXX` when it is found. MSVC's `/openmp` implements OpenMP 2.0 ([Microsoft Learn](https://learn.microsoft.com/en-us/cpp/build/reference/openmp-enable-openmp-2-0-support)), so parallel loops are written to fit that version. v0.1.0 has no parallel loops yet. They arrive with the bifurcation sweeps. |
| `NDS_NATIVE` | OFF | GCC/Clang only: `-march=native` |

Optimisation flags are `-O3` on GCC/Clang and `/O2 /fp:precise` on MSVC (`cmake/CompilerWarnings.cmake`).

---

## Usage

Write the right-hand side as a template on the scalar type `T`. The same code then runs with `double` for integration and with `Dual<double>` for exact Jacobians.

```cpp
#include "nds/nds.hpp"

struct Duffing {                       // x'' + d x' + a x + b x^3 = g cos(w t)
    double d = 0.3, a = -1.0, b = 1.0, g = 0.5, w = 1.2;
    template <class T>
    void operator()(double t, const nds::Vec<T, 2>& s, nds::Vec<T, 2>& ds) const {
        using std::cos;
        ds[0] = s[1];
        ds[1] = -d * s[1] - a * s[0] - b * s[0] * s[0] * s[0] + g * cos(w * t);
    }
};

int main() {
    nds::SolverOptions opt;  opt.rtol = 1e-8;  opt.atol = 1e-10;
    nds::State<2> x{1.0, 0.0};

    nds::io::TrajectoryWriter<2> csv("duffing.csv", "system=duffing solver=dp45");
    nds::SolverStats st = nds::DormandPrince45(opt).integrate(Duffing{}, 0.0, 100.0, x, csv);

    auto J = nds::jacobian<2>(Duffing{}, 100.0, x);       // exact 2x2 Jacobian at x(100)
    auto st2 = nds::CrankNicolsonNewton(opt).integrate(nds::systems::VanDerPol{500.0}, 0.0, 3000.0, x);
}
```

Every integrator has the same driver: `SolverStats integrate(f, t0, t1, x, observer)`. Here `x` is updated in place, and `observer(t, x)` is called at `t0` and after each accepted step.

---

## Mathematical formulation

### Forward-mode automatic differentiation
A dual number is a + b·ε, with ε² = 0. For any differentiable φ,

```
φ(a + b ε) = φ(a) + φ'(a) b ε
```

The library overloads `+ − × ÷`, `sin cos tan exp log sqrt tanh sinh cosh atan abs`, `pow(u, p)`, `pow(u, w)` and `pow(c, u)` using this rule. Column j of the Jacobian J = ∂f/∂x comes from one evaluation of f at x + e_j ε, so N evaluations give all of J. The result is exact up to floating-point rounding and has no finite-difference truncation error (A. Griewank & A. Walther, *Evaluating Derivatives*, 2nd ed., SIAM 2008).

### Classical RK4
```
k1 = f(t, x)
k2 = f(t + h/2, x + h/2 k1)
k3 = f(t + h/2, x + h/2 k2)
k4 = f(t + h,   x + h k3)
x_{n+1} = x_n + h/6 (k1 + 2 k2 + 2 k3 + k4)            global error O(h⁴)
```

### Dormand–Prince 5(4) with FSAL and PI control
This is the 7-stage embedded pair of Dormand & Prince (1980). The coefficients are in `integrators.hpp` and were checked against the `dopri5.f` reference code by Hairer and Wanner. The 5th-order solution is propagated (local extrapolation). Stage 7 is f(t+h, x_{n+1}), and it is reused as stage 1 of the next step (FSAL, "first same as last"). An accepted step therefore costs 6 evaluations of f.

The error estimate is err_i = h Σ e_j k_j, with e = b − b̂. Its scaled norm is

```
‖err‖ = sqrt( (1/N) Σ_i ( err_i / (atol + rtol·max(|x_n,i|, |x_{n+1},i|)) )² )
```

A step is accepted when ‖err‖ ≤ 1. The next step size comes from the PI ("Lund-stabilised") controller of Gustafsson, Lundh & Söderlind (1988), in the form used in DOPRI5:

```
fac   = ‖err_n‖^(0.2 − 0.75 β) / ‖err_{n−1}‖^β ,   β = 0.04
h_new = h / clamp(fac / 0.9, 1/10, 1/0.2)          (h may grow at most ×10 and shrink at most ×5)
```

After a rejected step, h is not allowed to grow on the next accepted step. The first step size uses the DOPRI5 `HINIT` heuristic (Hairer, Nørsett & Wanner, *Solving ODEs I*, §II.4).

### Implicit θ-method with damped Newton–Raphson
```
x_{n+1} = x_n + h [ (1−θ) f(t_n, x_n) + θ f(t_{n+1}, x_{n+1}) ]
θ = 1/2 : trapezoidal rule / Crank–Nicolson   (order 2, A-stable, not L-stable)
θ = 1   : Backward Euler                       (order 1, L-stable)
```
For the stability properties, see Hairer & Wanner, *Solving ODEs II*, ch. IV. Each step solves G(y) = y − x_n − h(1−θ)f_n − hθ f(t_{n+1}, y) = 0 by Newton's method:

```
(I − hθ J(y_k)) Δ = −G(y_k),     y_{k+1} = y_k + λ Δ
```

J is the exact dual-number Jacobian, and the linear system is solved by LU with partial pivoting. λ ∈ {1, ½, ¼, …} is chosen by backtracking until the Armijo condition ‖G(y_k + λΔ)‖ ≤ (1 − 10⁻⁴ λ)‖G(y_k)‖ holds. Newton stops when the scaled correction is ≤ 10⁻². If Newton fails, the step is cut to h/4.

**Step-size control (step doubling).** Each step takes one step of size h (y_h) and two steps of size h/2 (y_{h/2}). The local error estimate is (y_{h/2} − y_h)/(2^p − 1). The solver keeps y_{h/2} and sets h_new = h·clamp(0.9·‖err‖^(−1/(p+1)), 0.2, 5).

---

## Numerical verification (`nds_tests`)

Built with GCC 13.3, `-O3`, on a cloud Linux container. The observed order is p = log₂(e(h)/e(h/2)).

**RK4**, harmonic oscillator x'' = −x, T = 10, error ‖x(T) − (cos T, −sin T)‖:

| h | global error | observed order |
|---|---|---|
| 0.2 | 1.333e-04 | – |
| 0.1 | 8.333e-06 | 3.999 |
| 0.05 | 5.208e-07 | 3.999 |
| 0.025 | 3.255e-08 | 3.999 |
| 0.0125 | 2.035e-09 | 3.999 |

**Dormand–Prince, 5th-order solution at fixed h**, y' = y cos t, T = 2, exact solution e^{sin t}:

| h | global error | observed order |
|---|---|---|
| 0.1 | 2.901e-09 | – |
| 0.05 | 8.112e-11 | 5.160 |
| 0.025 | 2.386e-12 | 5.087 |
| 0.0125 | 7.860e-14 | 4.923 |

The last ratio is affected by rounding (the error is about 8e-14).

**Dormand–Prince, adaptive**, harmonic oscillator, T = 20, rtol = atol:

| tol | attempted steps | f evaluations | global error |
|---|---|---|---|
| 1e-4 | 33 | 200 | 7.65e-04 |
| 1e-6 | 80 | 482 | 6.48e-06 |
| 1e-8 | 198 | 1190 | 6.21e-08 |
| 1e-10 | 496 | 2978 | 6.15e-10 |

The f-evaluation count is exactly 2 + 6 × (attempted steps): one initial f, one in `HINIT`, and 6 per step thanks to FSAL. The test asserts this.

**θ-method at fixed h** (Newton tolerance 1e-13), y' = y cos t, T = 2:

| h | Crank–Nicolson error | order | Backward Euler error | order |
|---|---|---|---|---|
| 0.1 | 3.086e-03 | – | 7.554e-02 | – |
| 0.05 | 7.712e-04 | 2.000 | 3.767e-02 | 1.003 |
| 0.025 | 1.928e-04 | 2.000 | 1.881e-02 | 1.001 |
| 0.0125 | 4.819e-05 | 2.000 | 9.399e-03 | 1.000 |
| 0.00625 | 1.205e-05 | 2.000 | 4.698e-03 | 1.000 |

**Jacobians.** The dual-number Jacobians of Lorenz, Van der Pol and a sin/exp/pow test map agree with the hand-derived matrices to ≤ 1e-14 (relative). For Lorenz, trace J = −(σ + 1 + β) holds exactly.

**Stiffness.** For y' = −1000(y − cos t) − sin t with h = 0.05 (so hλ = −50), both implicit methods stay within 5e-3 of cos t at t = 5.

---

## Benchmark: `lorenz_and_vanderpol`

Command: `./lorenz_and_vanderpol out`. Wall times come from a single run on a cloud Linux container (GCC 13.3, `-O3`). They are indicative only and will differ on your machine.

| system | solver | accepted | rejected | f evals | Newton iters | h_min | h_max | wall (ms) |
|---|---|---|---|---|---|---|---|---|
| Lorenz, T = 50 | RK4, h = 0.01 | 5 000 | 0 | 20 000 | – | 1.0e-02 | 1.0e-02 | 6.2 |
| Lorenz, T = 50 | DP45, rtol 1e-8, atol 1e-10 | 5 483 | 35 | 33 110 | – | 2.9e-03 | 1.8e-02 | 7.5 |
| Van der Pol μ = 500, T = 3000 | Crank–Nicolson, rtol = atol = 1e-6 | 4 527 | 261 | 59 335 | 29 871 | 2.6e-05 | 30.0 | 6.1 |
| Van der Pol μ = 500, T = 3000 | Backward Euler, rtol = atol = 1e-6 | 60 540 | 1 | 1 003 771 | 363 226 | 1.5e-06 | 3.0 | 76.3 |
| Van der Pol μ = 500, T = 3000 | DP45, rtol = atol = 1e-6 | 830 932 | 141 | 4 986 452 | – | 1.6e-04 | 6.6e-02 | 82.3 |

What the run shows:
- **Stiffness.** On Van der Pol, the explicit DP45 needs about 180× more accepted steps than Crank–Nicolson. Its step size is capped near 0.066 by stability, not accuracy, while the implicit solver takes steps up to h ≈ 30 on the slow manifold. Backward Euler is only 1st order, so at the same tolerance it needs about 13× more steps than Crank–Nicolson.
- **Period.** Downward zero crossings of x in the Crank–Nicolson output are 807.63 apart. The leading-order relaxation-oscillation estimate (3 − 2 ln 2)μ gives 806.85 (S. H. Strogatz, *Nonlinear Dynamics and Chaos*, §7.5).
- **Chaos.** The RK4 and DP45 Lorenz trajectories agree at first, then separate by more than 1 at t ≈ 18.4. Their tiny truncation-error differences are amplified exponentially. The trace of the exact Jacobian at x(T) is −13.666666666667 = −(σ + 1 + β), which confirms the constant phase-space contraction rate.

Lorenz and Van der Pol are dissipative and have no conserved energy. Energy-drift benchmarks will arrive with the double pendulum and the symplectic integrators in v0.2.

### CSV format
`out/<system>_<solver>.csv` starts with one `#` comment line that records the run parameters, followed by:
```
t,x0,x1,...,x{N-1},h
```
Values are written with 17 significant digits so doubles round-trip exactly. `h` is the time since the previous written row. The DP45 Van der Pol file keeps only every 100th step (`stride=100`). `out/summary.csv` has one row per run with the columns `system, solver, success, steps, accepted, rejected, f_evals, jac_evals, newton_iters, lu_factorizations, newton_failures, h_min, h_max, wall_ms`.

`python/plot_v010.py out` writes `lorenz_attractor.png` and `vanderpol.png` (time series, phase portrait, accepted step size).

---

## Repository layout
```
include/nds/   autodiff.hpp integrators.hpp linalg.hpp io.hpp systems.hpp types.hpp nds.hpp
examples/      lorenz_and_vanderpol.cpp
tests/         test_autodiff.cpp test_convergence.cpp test_stiff.cpp
python/        plot_v010.py
docs/          DESIGN_RATIONALE.md
cmake/         CompilerWarnings.cmake
```

## References
- J. R. Dormand, P. J. Prince, "A family of embedded Runge-Kutta formulae," *J. Comput. Appl. Math.* 6(1), 19–26, 1980.
- E. Hairer, S. P. Nørsett, G. Wanner, *Solving Ordinary Differential Equations I: Nonstiff Problems*, 2nd ed., Springer, 1993.
- E. Hairer, G. Wanner, *Solving Ordinary Differential Equations II: Stiff and Differential-Algebraic Problems*, 2nd ed., Springer, 1996.
- K. Gustafsson, M. Lundh, G. Söderlind, "A PI stepsize control for the numerical solution of ordinary differential equations," *BIT* 28, 1988. doi:10.1007/BF01934091
- J. Crank, P. Nicolson, "A practical method for numerical evaluation of solutions of partial differential equations of the heat-conduction type," *Proc. Camb. Phil. Soc.* 43, 1947.
- A. Griewank, A. Walther, *Evaluating Derivatives*, 2nd ed., SIAM, 2008.
- E. N. Lorenz, "Deterministic nonperiodic flow," *J. Atmos. Sci.* 20, 130–141, 1963.
- S. H. Strogatz, *Nonlinear Dynamics and Chaos*, 2nd ed., Westview Press, 2015.

## License
MIT. See `LICENSE`.
