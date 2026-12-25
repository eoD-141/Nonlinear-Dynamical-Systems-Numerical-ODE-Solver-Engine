# Nonlinear Dynamical Systems & Numerical ODE Solver Engine

A header-only **C++20** library for integrating nonlinear ODEs x' = f(t, x), x ∈ ℝᴺ, written from scratch: no SciPy, SUNDIALS or Boost.Odeint. Small Python scripts plot the CSV output.

**Version 0.8.0** makes **typed-in models faster** under iLQR and MPC, with bit-identical results: re-planning the typed-in double pendulum took at most 4.7 ms instead of 10.0 ms in five runs on an i7-12700H ([benchmark](#benchmark-typed_in_speed-v08)). Version 0.7.0 added **online estimation** (`opt/estimator.hpp`): an extended Kalman filter learns an unknown mass or torque bias from noisy sensors while the controller runs, and MPC plans with the current estimate. With 10 % more mass than it was told, the pendulum is now upright after 6.6 s instead of 11.1 s, as fast as if the mass had been known. It also works on models typed into NDS Studio and `nds_run`. Version 0.6.0 added **model-predictive control** (`opt/mpc.hpp`): iLQR is re-solved from the measured state at every 10 ms control step, warm-started with the previous plan and its feedback gains, with a fixed end time or a moving horizon and a terminal cost from the discrete Riccati equation. A closed-loop simulator runs the controller against a plant that may differ from its model. A pendulum 10 % heavier than the controller's model, on which the v0.5 plan failed, now swings up and stays up when it is given enough time. Version 0.5.0 added **trajectory optimisation** (`trajectory_opt.hpp`): the iterative linear-quadratic regulator (**iLQR**) of Li & Todorov (2004), with the regularisation, improved value update and line search of Tassa, Erez & Todorov (2012) and **box limits on the controls** by the projected-Newton QP of Tassa, Mansard & Todorov (2014). The dynamics are discretised as one RK4 step per interval, and the dual numbers give the exact Jacobians of that discrete map. The benchmark swings up a torque-limited pendulum, a double pendulum and an acrobot, and the feedback gains that iLQR returns are tested on a perturbed plant. Version 0.4.0 added chaos tools: the full **Lyapunov spectrum** by the discrete-QR method of Benettin et al. (1980) (exact Jacobian–vector products from dual numbers), the **Kaplan–Yorke dimension**, **Poincaré sections** located with Hénon's 1982 method (planes, maxima/minima of a state, stroboscopic sampling of forced systems), and **bifurcation diagrams** as deterministic OpenMP sweeps over a parameter. All of it runs on compiled systems, on models typed into NDS Studio (three new tabs) and from `nds_run`. A Duffing period-doubling benchmark checks the sections against the Lyapunov signs. Version 0.3.0 added **NDS Studio**, a desktop GUI where you type in your own ODE system, pick a solver and see the trajectory, phase portrait, step sizes and equilibrium stability. Behind it is a small model language (parser plus a compiled tape that also gives exact Jacobians), a runtime-dimension dispatcher for 1 to 12 states, and a command-line runner, `nds_run`. Version 0.2.0 added symplectic integrators (Velocity Verlet, Forest–Ruth 4, implicit midpoint, Gauss–Legendre 4), an eigenvalue solver, equilibrium and stability analysis, and an energy-drift benchmark on the Kepler problem, the pendulum and the double pendulum. Version 0.1.0 brought forward-mode automatic differentiation, RK4, Dormand–Prince 5(4), the implicit θ-method, and a Lorenz / stiff Van der Pol benchmark.

For why the solvers, tolerances and step controllers are built this way, see the [design rationale](docs/DESIGN_RATIONALE.md).

| Module | Status |
|---|---|
| `autodiff.hpp`: `Dual<T>` numbers and an exact Jacobian | v0.1.0 |
| `integrators.hpp`: RK4, Dormand–Prince 5(4) with FSAL and PI control, implicit θ-method (Crank–Nicolson / Backward Euler) with damped Newton | v0.1.0 |
| `linalg.hpp`: dense LU with partial pivoting, weighted RMS norm; Cholesky and rectangular products (v0.5) | v0.1.0 / v0.5.0 |
| `io.hpp`: CSV trajectory and summary writers | v0.1.0 |
| `symplectic.hpp`: Velocity Verlet, Forest–Ruth 4 (separable H), Gauss–Legendre 2 and 4 (implicit midpoint, order-4 Gauss; any H) | v0.2.0 |
| `eigen.hpp`: Hessenberg reduction + Francis double-shift QR eigenvalues | v0.2.0 |
| `stability.hpp`: Newton equilibrium finder, eigenvalue classification, OpenMP multi-start | v0.2.0 |
| `systems.hpp`: Lorenz, Van der Pol, Kepler, simple pendulum, double pendulum (canonical and Lagrangian), forced Duffing; torque-driven pendulum, double pendulum and acrobot | v0.1.0 / v0.2.0 / v0.4.0 / v0.5.0 |
| `expr/parser.hpp`, `expr/model.hpp`, `expr/presets.hpp`: model language, compiled tape evaluated with `double` or `Dual`, 13 example models; `control`, `cost` and `horizon` statements (v0.5) | v0.3.0 / v0.4.0 / v0.5.0 / v0.6.0 / v0.7.0 |
| `runtime.hpp`: run any solver on a compiled model of 1 to 12 states, with progress and cancel | v0.3.0 |
| `apps/nds_run`: command-line runner; `apps/studio`: NDS Studio GUI (Dear ImGui + ImPlot); `--ilqr` and the Optimise tab (v0.5), `--mpc` and the closed-loop view (v0.6), estimation in both (v0.7) | v0.3.0 / v0.5.0 / v0.6.0 / v0.7.0 |
| `chaos/lyapunov.hpp`: Lyapunov spectrum (discrete QR, Gram–Schmidt twice), batch-means standard error, Kaplan–Yorke dimension | v0.4.0 |
| `chaos/poincare.hpp`: Poincaré sections (plane, maxima, minima, stroboscopic) with Hénon's crossing step | v0.4.0 |
| `chaos/bifurcation.hpp`: OpenMP parameter sweeps, deterministic for any thread count | v0.4.0 |
| `runtime_chaos.hpp`: the three tools on typed-in models, with progress and cancel | v0.4.0 |
| `runtime_opt.hpp`: iLQR on typed-in models with 1 to 12 states and 1 to 4 controls, with progress and cancel (include it explicitly; `nds.hpp` does not) | v0.5.0 |
| `runtime_mpc.hpp`: closed-loop MPC on typed-in models, with a separate plant model, kicks, progress and cancel (include it explicitly) | v0.6.0 |
| `opt/ilqr.hpp`: iLQR with regularisation, line search, box-limited controls and feedback gains; closed-loop tracking | v0.5.0 |
| `opt/box_qp.hpp`: box-constrained QP by projected Newton | v0.5.0 |
| `opt/mpc.hpp`: model-predictive control with iLQR, receding or shrinking horizon | v0.6.0 |
| `opt/dare.hpp`: discrete algebraic Riccati equation, LQR law and terminal cost at an equilibrium | v0.6.0 |
| `opt/closed_loop.hpp`: controller + plant simulation with model mismatch and kicks; reproducible sensor noise (v0.7) | v0.6.0 / v0.7.0 |
| `opt/estimator.hpp`: extended Kalman filter for the state and unknown parameters | v0.7.0 |
| `opt/discretize.hpp`, `opt/cost.hpp`: RK4 zero-order-hold map with exact Jacobians; quadratic costs and general costs differentiated with nested dual numbers | v0.5.0 |

---

## My role

I directed this project: its code, its documentation and its decisions. I set the requirements and constraints, had the final say on the design, and am responsible for the result. My brief required a from-scratch C++20 engine and set its solvers, exact dual-number Jacobians, chaos tools and iLQR. I later added the GUI for typed-in equations. I approved the plan for each milestone before it was built, and I merged every pull request.

Claude wrote the code and documentation under my direction and proposed some of the design choices. I made the final call on what went in. [AI_USE.md](AI_USE.md) has the details.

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
   .\build\msvc\Release\duffing_chaos.exe out_v040 --quick   # v0.4 benchmark, reduced sizes; drop --quick for the full run
   .\build\msvc\Release\swing_up.exe out_v050                # v0.5 iLQR swing-up benchmark (about 1 s)
   .\build\msvc\Release\mpc_swing_up.exe out_v060            # v0.6 MPC benchmark (about 30 s); --quick runs R1 to R3 only
   .\build\msvc\Release\mpc_adaptive.exe out_v070            # v0.7 estimation benchmark (several minutes); --quick uses 4 noise seeds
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
| `NDS_BUILD_EXAMPLES` | ON | `lorenz_and_vanderpol`, `energy_drift`, `stability_demo`, `duffing_chaos`, `swing_up`, `mpc_swing_up` and `mpc_adaptive` |
| `NDS_USE_OPENMP` | ON | Links `OpenMP::OpenMP_CXX` when it is found. MSVC's `/openmp` implements OpenMP 2.0 ([Microsoft Learn](https://learn.microsoft.com/en-us/cpp/build/reference/openmp-enable-openmp-2-0-support)), so parallel loops are written to fit that version. Two loops are parallel: the multi-start equilibrium search in `stability.hpp` (`analyze_all`) and the parameter sweeps in `chaos/bifurcation.hpp`. Without OpenMP both run serially with the same results. |
| `NDS_NATIVE` | OFF | GCC/Clang only: `-march=native` |
| `NDS_BUILD_APPS` | ON | `nds_run` command-line runner (no extra dependencies) |
| `NDS_BUILD_STUDIO` | OFF | NDS Studio GUI. Fetches Dear ImGui v1.93.1, ImPlot v1.1 and GLFW 3.4. Presets `msvc-studio` / `gcc-studio` turn it on. On Linux, GLFW needs the X11 development packages (on Ubuntu: `libxrandr-dev libxinerama-dev libxcursor-dev libxi-dev libgl-dev libxkbcommon-dev`). |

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

### Hamiltonian systems and stability (v0.2)

A separable system H(q, p) = T(p) + V(q) provides `dT_dp`/`dV_dq`, or just `kinetic(p)`/`potential(q)` templated on the scalar type (the gradients then come from dual numbers). The state is `x = (q, p)`.

```cpp
struct Spring {                                        // H = p^2/2 + q^4/4
    template <class T> T kinetic(const nds::Vec<T, 1>& p) const { return 0.5 * p[0] * p[0]; }
    template <class T> T potential(const nds::Vec<T, 1>& q) const { return 0.25 * q[0] * q[0] * q[0] * q[0]; }
};
nds::State<2> x{1.0, 0.0};                             // (q, p)
nds::ForestRuth4(0.01).integrate(Spring{}, 0.0, 1000.0, x);

// Non-separable H (e.g. the double pendulum): use a Gauss-Legendre method on the ODE form.
nds::State<4> y{1.57, 1.57, 0.0, 0.0};                 // (theta1, theta2, p1, p2)
nds::GaussLegendre4(1e-3).integrate(nds::systems::DoublePendulum{}, 0.0, 100.0, y);

// Equilibria and their type
auto a = nds::analyze<3>(nds::systems::Lorenz{}, nds::State<3>{8.0, 8.0, 27.0});
// a.point.x = (8.485.., 8.485.., 27), a.stability.type == EquilibriumType::SaddleFocus
auto lambdas = nds::eigenvalues<3>(nds::jacobian<3>(nds::systems::Lorenz{}, 0.0, a.point.x)).values;
```

### Chaos tools (v0.4)

```cpp
using namespace nds::chaos;
// Full Lyapunov spectrum (defaults: transient 100, averaging 1e4, tau = 1, DP45 at rtol 1e-10)
LyapunovResult<3> L = lyapunov_spectrum<3>(nds::systems::Lorenz{}, 0.0, nds::State<3>{1.0, 1.0, 1.0});
// L.exponents = (0.905778, -0.000151, -14.572294), L.std_error, L.sum, L.kaplan_yorke = 2.06215, L.history

// Successive maxima of z (the Lorenz map) and a stroboscopic section of the forced Duffing oscillator
SectionOptions so;  so.t_transient = 100.0;  so.max_points = 2000;
auto zmax = poincare_section<3>(nds::systems::Lorenz{}, 0.0, nds::State<3>{1.0, 1.0, 1.0}, Section<3>::maxima(2), so);
nds::systems::Duffing d;  d.gamma = 0.338;
so.t_transient = 3000.0 * d.period();
auto strobe = poincare_section<2>(d, 0.0, nds::State<2>{1.0, 0.0}, Section<2>::strobe(d.period()), so);

// Bifurcation sweep: one independent job per value, bit-identical for any thread count
SweepOptions opt;  opt.threads = 4;
SweepResult r = sweep(linspace(0.30, 0.35, 200), {1.0, 0.0},
    [](double gam, const std::vector<double>& x0) {
        nds::systems::Duffing f;  f.gamma = gam;
        SectionOptions s;  s.t_transient = 1000.0 * f.period();  s.max_points = 64;
        SweepPoint p;
        for (const auto& q : poincare_section<2>(f, 0.0, nds::State<2>{x0[0], x0[1]}, Section<2>::strobe(f.period()), s).points)
            p.samples.push_back({q.x[0], q.x[1]});
        return p;
    }, opt);
```
`max_lyapunov<N>` computes λ₁ only, with one dual sweep per evaluation instead of N. `Section<N>::plane(var, value, direction)` and `Section<N>::minima(var)` give the other section types. For typed-in models, `runtime_chaos.hpp` has `nds::lyapunov` and `nds::poincare`, which take a compiled model, and `nds::bifurcation`, which takes the model source and recompiles it for each parameter value. This snippet compiles with GCC 13.3 (`-Wall -Wextra -Wshadow`, no warnings), and the values in the comment are the ones it printed.

### Trajectory optimisation (v0.5)

```cpp
using namespace nds::opt;
nds::systems::ControlledPendulum pend;            // Li & Todorov (2004) parameters, theta = 0 hanging
const double h = 0.01;                            // 600 steps = 6 s
QuadraticCost<2, 1> cost;
cost.h = h;
cost.R[0][0] = 1e-5;                              // running cost 1/2 r u^2 dt
cost.Qf = {{{1.0, 0.0}, {0.0, 1.0}}};             // terminal cost 1/2 |x_K - x*|^2
cost.x_target = {3.14159265358979323846, 0.0};    // upright
ControlLimits<1> limits({-2.0}, {2.0});           // |u| <= 2 N m
auto r = ilqr<2, 1>(pend, cost, nds::State<2>{0.0, 0.0},
                    std::vector<nds::Vec<double, 1>>(600, {0.0}), h, limits);
// r.u: optimal torques, r.x: states, r.K: feedback gains, r.history: one line per iteration
// r.iterations = 67, r.cost = 8.70265e-05, r.x.back() = (3.14149, 2.93e-05), r.stop_reason = "rel tol"

// Track the plan on a heavier pendulum with u = u_bar + K (x - x_bar), clamped to the limits
nds::systems::ControlledPendulum heavier = pend;
heavier.m = 1.02;
auto x_closed = track<2, 1>(heavier, r, nds::State<2>{0.0, 0.0}, limits, true);
```
A controlled system is any functor `f(t, x, u, dx)` templated on the scalar type, like the uncontrolled systems. For costs other than quadratic, `make_general_cost<N, M>(l, phi, h)` takes two generic lambdas, `l(t, x, u)` and `phi(x)`, and differentiates them exactly to second order with `Dual<Dual<double>>`. `IlqrOptions` holds the tolerances, the regularisation schedule, `limit_method` (`BoxQP` or `Clamp`) and `discretization` (`RK4` or `Euler`). The numbers in the comment are the ones this code printed with GCC 13.3 (the `P2` case of the benchmark below).

The same problem can be typed into the model language (see [the Optimise tab](#optimise-tab-v05)) and solved without recompiling:
```cpp
#include "nds/runtime_opt.hpp"
#include "nds/expr/presets.hpp"
const auto model = nds::expr::Model::compile(nds::expr::find_preset("pendulum_swingup")->source);
nds::RuntimeOptConfig cfg;                        // horizon from the model; box-QP limits; u = 0 start
auto r = nds::optimize(model, cfg);               // r.u, r.x (row-major), r.K, r.history, r.cost
// 67 iterations, J = 8.702650091e-05: the same iterations as the compiled run, cost equal to 1e-10 (tested)
```

### Model-predictive control (v0.6)

```cpp
using namespace nds::opt;
const nds::systems::ControlledPendulum model;     // what the controller believes
nds::systems::ControlledPendulum plant = model;
plant.m = 1.1;                                    // the real pendulum is 10 % heavier
const double h = 0.01;
QuadraticCost<2, 1> cost;
cost.h = h;
cost.Q = {{{1.0, 0.0}, {0.0, 0.1}}};
cost.R[0][0] = 0.5;
cost.x_target = {3.14159265358979323846, 0.0};
const auto lqr = local_lqr<2, 1>(model, cost.x_target, {0.0}, cost.Q, cost.R, h);
cost.Qf = lqr.dare.P;                             // terminal cost from the Riccati equation
MpcOptions opt;
opt.horizon = 500;                                // 5 s; 1 iLQR iteration per step by default
MpcController<2, 1, nds::systems::ControlledPendulum, QuadraticCost<2, 1>> mpc(
    model, cost, h, ControlLimits<1>({-2.0}, {2.0}), opt, lqr);
mpc.reset(0.0, {0.0, 0.0});                       // first solve, to convergence
auto run = simulate_closed_loop<2, 1>(plant,
    [&](std::size_t, double t, const nds::State<2>& x) { return mpc.step(t, x); },
    {0.0, 0.0}, 0.0, h, 2000);                    // run.t, run.x, run.u
```
In your own control loop, call `mpc.step(t, x)` once per step with the measured state. `mpc.last()` reports the iterations, plan cost, solve time and whether a fallback was used; `mpc.plan()` is the current plan. `HorizonMode::Shrinking` keeps the end time fixed, and `replan_every` follows the gains between solves.

### Learning the mass while it runs (v0.7)

Write the model with its unknown parameters as an argument, `f(t, x, u, p, dx)`. `PendulumMassBias` has p = (mass, torque bias).

```cpp
using namespace nds::opt;
using Param = nds::systems::PendulumMassBias;
using Model = FixedParameters<2, 1, 2, Param>;    // the same model with p filled in, for MPC
EstimatorOptions<2, 2> eo;
eo.p0 = {1.0, 0.0};    eo.p_sd = {0.2, 0.0};      // guess 1 kg +- 0.2; an uncertainty of 0 keeps the bias fixed
eo.p_rate = {0.01, 0.0};                          // how fast the mass may change, kg per sqrt(s)
eo.p_min = {0.5, -1.0};  eo.p_max = {2.0, 1.0};
eo.y_sd = eo.x_sd = {0.002, 0.02};                // sensor noise: rad, rad/s
eo.x_rate = {1e-4, 1e-3};                         // model error
Estimator<2, 1, 2, Param> est(Param{}, h, eo);
NoisySensor<2> sensor({0.002, 0.02}, 1);          // for the simulation; seed 1

// mpc is an MpcController<2, 1, Model, QuadraticCost<2, 1>> made with Model{{}, {1.0, 0.0}}, cost and lqr as above
nds::Vec<double, 1> u{0.0};
auto run = simulate_closed_loop<2, 1>(Model{{}, {1.1, 0.0}},     // the real pendulum
    [&](std::size_t, double t, const nds::State<2>& x) {
        est.update(t, sensor(x), u);              // measurement now, control applied during the last step
        mpc.set_problem(Model{{}, est.p()}, cost, lqr);
        return u = mpc.step(t, est.x());
    }, {0.0, 0.0}, 0.0, h, 1000);
// est.p()[0] is the mass, est.p_sd(0) its standard deviation
```
The benchmark also recomputes the terminal cost and the LQR law when the mass estimate has moved by more than 0.01 kg. To cancel an estimated bias d, set `cost.u_target` and `lqr.u_target` to −d as well: holding still then needs u = −d, and a cost that asks for u = 0 leaves an error.

---

## NDS Studio (v0.3, chaos tabs v0.4, Optimise tab v0.5, closed loop v0.6, estimation v0.7)

![NDS Studio: Lorenz phase portrait](docs/images/studio-lorenz-phase.png)

Type a model in the left-hand editor, or pick one of the 12 examples (Lorenz, stiff Van der Pol, double pendulum, Kepler, pendulum, forced Duffing, Rössler, since v0.4 the Duffing period-doubling set and Hénon–Heiles, since v0.5 two swing-up problems, and since v0.6 a pendulum set up for MPC). The model is recompiled on every edit, and errors show the line and column. Then set parameters and initial values, pick a solver and press **Run**. The integration runs on a worker thread, so the window stays responsive and **Cancel** stops it. The first four right-hand tabs show (the three chaos tabs and the Optimise tab are described below):
- **Time series** of every state;
- **Phase portrait** of any two states;
- **Step size** h(t) on a log scale, which shows how the adaptive solvers react to stiffness;
- **Stability**: Newton's method finds an equilibrium near a guess, and the eigenvalues of the exact Jacobian classify it (same code as `stability.hpp`).

![NDS Studio: stability tab](docs/images/studio-lorenz-stability.png)

Models can be saved and loaded as `.ode` text files, and trajectories exported as CSV. The screenshots in this README were taken by the app itself (`--screenshot`) in a headless X server.

```powershell
cmake --preset msvc-studio
cmake --build --preset msvc-studio
.\build\msvc-studio\Release\nds_studio.exe
```
On Linux / macOS, use the `gcc-studio` preset and run `./build/gcc-studio/nds_studio`. Options: `--preset NAME`, `--param NAME=VALUE`, `--rtol`, `--atol`, `--run`, `--tab 0..7`, `--equilibrium`, `--lyapunov`, `--lyap1`, `--section`, `--sweep`, `--sweep-n N`, `--optimise`, `--mpc`, `--plant NAME=VALUE`, `--cursor F`, `--size WxH`, `--screenshot FILE.ppm`.

### Chaos tabs (v0.4)

Three more tabs work on whatever model is in the editor. Each job runs on the worker thread with a progress bar and **Cancel**.
- **Lyapunov**: the full spectrum (or only λ₁) with batch-means standard errors, their sum, the Kaplan–Yorke dimension, the orthogonality error of the vectors, and the running estimate of each exponent against averaging time.
- **Poincaré**: pick a plane (a state = value, with direction), the maxima or minima of a state, or stroboscopic sampling every period (an expression such as `2*pi/w`). Points are plotted for any two states and can be exported as CSV.
- **Bifurcation**: sweep one parameter between min and max. Each value restarts from the initial state, discards a transient, and records section points, optionally with λ₁ under the diagram. Clicking a column opens that parameter value in the other tabs.

![NDS Studio: Duffing bifurcation diagram with λ₁](docs/images/studio-duffing-bifurcation.png)

![NDS Studio: Hénon–Heiles section](docs/images/studio-henon-heiles-section.png)

![NDS Studio: Lorenz Lyapunov spectrum](docs/images/studio-lorenz-lyapunov.png)

The two new examples are `duffing_pd`, the Duffing benchmark set (δ = 0.1, α = −1, β = 1, ω = 1.4, from the Brown APMA 0340 notes), and `henon_heiles` (E = 1/8; Hénon & Heiles 1964). In the screenshot, y0 = −0.1 gives a chaotic orbit (λ₁ ≈ 0.057 measured over T = 10⁴), while the default y0 = 0.1 gives a regular one (λ₁ ≈ 0.0014 over the same T, still decaying).

### Optimise tab (v0.5)

![NDS Studio: Optimise tab, torque-limited pendulum swing-up](docs/images/studio-pendulum-optimise.png)

A model that declares controls and a cost can be optimised with iLQR (the same `opt/ilqr.hpp` code as above). Pick `pendulum_swingup` or `double_pendulum_swingup`, or add the statements below to your own model, and press **Optimise**. The horizon T and step dt come from the model and can be changed in the tab; the other settings are the iteration limit, whether the control limits apply, box QP or naive clamping, and a zero or random initial control sequence. The cost per iteration is drawn while the solver runs, and **Cancel** stops it. The result shows the phase portrait, the states, and the controls as a staircase (zero-order hold) with their limits. **play** animates a marker along the trajectory, and **Export CSV** writes t, the states, the controls and the gains K. The dynamics are one RK4 step per dt with exact dual-number Jacobians of that step, as in the library.

The screenshot is the torque-limited pendulum (|u| ≤ 2 N·m, T = 6 s): 67 iterations to J = 8.70265e-05, the same as benchmark case P2. The controls sit on their limits most of the time.

The other tabs simulate the model with every control set to 0.

### Closed loop: the MPC view of the Optimise tab (v0.6)

![NDS Studio: closed-loop MPC of a pendulum 10 % heavier than the model](docs/images/studio-pendulum-mpc.png)

The Optimise tab has two views, **Plan (iLQR)** and **Closed loop (MPC)**. The second one simulates a controller that re-optimises at every step dt. Pick `pendulum_mpc` and press **Simulate**. You can set the horizon, the simulated time, the iterations per solve, the steps between solves, and a moving or a shrinking horizon. **Plant differs in** gives the simulated plant other parameter values than the controller believes, and **kick the plant** changes one state at a chosen time.

The plots show the motion with the plan that was in force at the cursor (grey), the phase portrait, the controls, and the solve time of every step against the control step. **play** moves the cursor, and **Export CSV** writes the motion with the controller's statistics. The simulation runs first and is played back afterwards: it is not a live controller, and computing time is not simulated.

A moving horizon needs a running cost on the states (see the [MPC section](#model-predictive-control-v06-1)). The two swing-up examples have none, so use them with a shrinking horizon. The library adds no terminal cost to typed-in models: `pendulum_mpc` has the Riccati solution for its default parameters written into `cost final`, and it does not follow if you change them.

### Sensors and online estimation in Studio (v0.7)

![NDS Studio: the controller learns the mass and a torque bias](docs/images/studio-pendulum-adaptive.png)

The closed-loop view also has **Sensors** (which states are measured, and with how much noise) and **Estimate** (up to 4 parameters that the controller learns while it runs). Pick `pendulum_adaptive` and press **Simulate**: the plant is 10 % heavier than the model and has a constant extra torque of 0.2 N·m, and neither is known to the controller. Each estimated parameter gets a plot with the estimate, its ±2 standard deviation band and the plant's value. The last plot is the normalised innovation squared: values that stay large mean that the model does not explain the measurements.

The band of the mass widens again once the pendulum balances, because the mass is then invisible (see [Online estimation](#online-estimation-v07)).

### The model language
```
# Lorenz (1963)
param sigma = 10, rho = 28, beta = 8/3
let   s = sigma*(y - x)          # helper expression, can use states, params, t and earlier lets
x' = s
y' = x*(rho - z) - y
z' = x*y - beta*z
init x = 1, y = 1, z = 1         # a state without init starts at 0 (with a warning)
```
- One `x' = ...` line per state. The states are the names on the left-hand sides, in the order the equations are written.
- Operators `+ - * / ^` (with `^` right-associative, and `-x^2` = `-(x^2)`), parentheses, numbers like `1.5e-3`, the time `t` and the constant `pi`.
- Functions: `sin cos tan asin acos atan atan2 sinh cosh tanh exp log sqrt abs sign min max pow`.
- Comments start with `#` or `//`. A `;` separates statements on one line.
- Optimal control (v0.5), used only by the Optimise tab, `nds_run --ilqr` and `nds_run --mpc`:
  - `control u in [lo, hi], v` declares controls (at most 4), usable in equations, `let`s and the running cost. The limits are expressions of the parameters; a control without `in [..]` is unlimited.
  - `cost running = expr` is ℓ(t, x, u), integrated over the horizon (multiplied by dt at each step); `cost final = expr` is φ(x(T)) and may not use a control. Each may be given once; at least one is needed.
  - `horizon T = 6, dt = 0.01` sets the default horizon (without it: T = 5, dt = 0.01). For MPC it is the planning horizon and the control step. If the horizon moves, `t` in `cost final` is the current end of the horizon.
  - Costs can use `let` helpers. Their first and second derivatives come from the same tape evaluated with `Dual<Dual<double>>`.

The source is parsed by a Pratt parser into a syntax tree. That tree is constant-folded and compiled into a flat stack-machine tape. The same tape is evaluated with `double` for f(t, x) and with `Dual<double>` for the exact Jacobian, so the implicit solvers and the stability analysis need no finite differences. Models with up to 12 states are dispatched at run time to the compile-time-sized solvers, and for iLQR to one of 12 × 4 compiled (states, controls) instantiations.

A model is detected as **partitioned** when it has an even number of states, does not use `t`, and the first half of the equations (positions q) depend only on the second half of the states (momenta p) and vice versa, i.e. q' = g(p), p' = F(q). The `kepler` and `pendulum` examples are written that way. Only then are **Velocity Verlet** and **Forest–Ruth 4** enabled. These two need a separable Hamiltonian (ADR-6). All 8 solvers are rk4, dp45, cn, be, midpoint, gl4, verlet and fr4.

### `nds_run`: the same models from the command line
```bash
nds_run --list-presets
nds_run --preset kepler --solver fr4 --h 0.01 --t1 100
nds_run model.ode --solver dp45 --rtol 1e-8 --atol 1e-10 --param rho=99.96 --out traj.csv
nds_run --preset lorenz --equilibrium 8,8,27
nds_run model.ode --check            # compile only: states, parameters, warnings
# v0.4 chaos tools
nds_run --preset lorenz --lyapunov full --transient 100 --average 10000
nds_run --preset lorenz --maxima z --points 2000 --out zmax.csv
nds_run --preset henon_heiles --param y0=-0.1 --section x=0:up --points 5000 --out hh.csv
nds_run --preset duffing_pd --strobe "2*pi/w" --transient 4488 --points 64 \
        --sweep gam=0.30:0.35:200 --lyap1 --threads 4 --out sweep.csv
# v0.5 trajectory optimisation (model needs control + cost)
nds_run --preset pendulum_swingup --ilqr --out swing.csv          # CSV: t, states, controls
nds_run --preset pendulum_swingup --ilqr --horizon 4 --iterations # override T; print every iteration
nds_run --preset double_pendulum_swingup --ilqr --clamp           # naive clamping instead of the box QP
# v0.6 model-predictive control (the horizon in the model is the planning horizon)
nds_run --preset pendulum_mpc --mpc --out mpc.csv                 # model and plant agree
nds_run --preset pendulum_mpc --mpc --plant m=1.1 --t1 30 --kick 15:w=0.3   # heavier plant, kicked at t = 15
nds_run --preset double_pendulum_swingup --mpc --shrinking --plant m2=1.1   # fixed end time
# v0.7 noisy sensors and online estimation: the mass and a torque bias are unknown to the controller
nds_run --preset pendulum_adaptive --mpc --plant m=1.1 --plant d=0.2 --noise th=0.002 --noise w=0.02 \
        --estimate m=0.2:0.5:2 --estimate d=0.3:-1:1 --out adaptive.csv
```
Other iLQR flags: `--dt H`, `--max-iter N` (default 1000), `--no-limits`, `--random-init SEED` (initial controls uniform within the limits). `--check` also lists the controls, costs and horizon.

After an MPC run, `nds_run` prints how many control steps computed for longer than dt (v0.8). The simulation itself still assumes zero computation time.

MPC flags: `--plant NAME=VALUE` and `--kick T:STATE=DELTA` (both repeatable), `--mpc-iters N` (iLQR iterations per solve, default 1), `--replan N` (steps between solves, default 1) and `--shrinking`; `--horizon`, `--dt`, `--no-limits` and `--max-iter` (first solve) work as for `--ilqr`. The run ends at `--t1` (20 s for `pendulum_mpc`), or at the end of the horizon with `--shrinking`. If the plant's own control limits differ, its actuators saturate at those. The CSV has the plan cost, iterations, solve time and a fallback flag for every step.

Estimation flags, with `--mpc`:
- `--noise STATE=SD` adds Gaussian sensor noise, and `--seed N` picks the random sequence.
- `--estimate NAME=SD:MIN:MAX[:RATE]` learns a parameter, starting from the model's value: SD is the uncertainty of that value, MIN and MAX bound the estimate, and RATE says how fast the parameter may change per √s (default SD/20). At most 4.
- `--measure STATE` names a measured state (repeatable) and turns on the Kalman filter, which supplies the others.

Without `--estimate` and `--measure` there is no filter, and the controller uses the raw measurements. The filter is told the sensor noise. It assumes a model error of 5 % of the noise per √s, at least 10⁻⁴ (this project's choice, equal to the benchmark's settings for the pendulum). The CSV then also has the filtered states, the estimates with their standard deviations, and the normalised innovation squared (`nis`).

A torque bias needs no new syntax: `param d = 0`, `u + d` in the equation and `(u + d)^2` in the cost. A parameter cannot be estimated if other `param` lines, control limits, the horizon or initial values depend on it; the error message says so.

`pendulum_adaptive` with the options above, 20 noise seeds, GCC 13.3 (median [range]; the angle error is the mean of the last 5 s):

| controller | upright at (s) | angle error (rad) | estimates at 5 s |
|---|---|---|---|
| nothing estimated, raw sensors | 8.36 [8.28, 12.86] | 0.0228 | |
| mass and bias estimated | **6.66** [6.51, 11.29] | −0.0002 | m 1.101 [1.098, 1.103], d 0.201 [0.187, 0.207] |
| the same, only the angle measured | 8.23 [6.51, 8.80] | 0.0001 | m 1.101 [1.095, 1.104], d 0.198 [0.187, 0.208] |
| true values known, with the filter | 6.46 [6.45, 6.48] | 0.0000 | |
| true values known, raw sensors | 10.66 [6.45, 11.18] | −0.0003 | |

All 100 runs end upright. The first two rows and the fourth agree with R3 of the [compiled benchmark](#benchmark-mpc_adaptive-v07) (8.36, 6.67 and 6.46 s). Filter update and recompilation of the model take about 0.03 ms per step together, against 1.4 to 1.6 ms for the solve.

MSVC 19.44 on an i7-12700H gives the same values for the first two rows (20 seeds each). In the run with seed 1, filter and recompilation take 0.026 ms per step there, against 1.5 ms for the solve (medians).

With `pendulum_mpc` the typed-in controller gets upright at the same times as the compiled benchmark: 6.20 s, 11.10 s with 10 % more mass, and 0.15 s after a 0.3 rad/s kick. Its solves were slower in v0.6: median 0.98 to 1.44 ms and at most 2.9 ms in three runs with 10 % more mass (GCC 13.3 on this container; compiled: 0.19 and 0.51 ms), against a control step of 10 ms. The typed-in double pendulum with a shrinking 5 s horizon had a median of 4.8 ms and a maximum of 11.2 ms, so on this container it would miss some 10 ms deadlines.

MSVC 19.44 on an i7-12700H gives the same times to upright with the heavier plant (11.10 s) and after the kick (0.15 s). Solve times there: median 1.6 to 1.7 ms and at most 4.8 ms in three runs with 10 % more mass, and a median of 5.3 ms, 99th percentile of 17.8 ms and maximum of 23.5 ms for the double pendulum.

The figures in the last two paragraphs are from v0.6; for current ones see [`typed_in_speed`](#benchmark-typed_in_speed-v08).

Typed-in models are slower than compiled ones because every f, cost and Jacobian evaluation interprets the tape. In v0.5, with GCC 13.3 on this container (3 runs each of `nds_run --ilqr`, against `swing_up`): the pendulum (P2) takes 58–75 ms against 12.7 ms compiled, and the double pendulum (D1) 1.88–1.90 s against 230 ms. Iterations and costs are the same (67 and 8.70265e-05; 341 and 0.0143748).
Other run flags: `--init NAME=VALUE` overrides an initial value, and `--stride K` writes only every K-th row to the CSV.

Other chaos flags: `--lyapunov max`, `--tau` (time between re-orthonormalizations), `--minima VAR`, `--t-max`, and `--follow`, which starts each sweep value from the previous value's final state instead of restarting (not deterministic across thread counts, so it runs serially).

`nds_run --preset lorenz --lyapunov full --transient 100 --average 10000` prints λ = 0.905778 ± 1.4e-3, −0.000151 ± 2.0e-4, −14.572294 ± 1.4e-3, a sum of −13.6666666216 (the trace is −(σ + 1 + β) = −13.6667) and D_KY = 2.06215, in 4.45 s with GCC 13.3. Sprott's published values are 0.90563, 0, −14.57219 and D_KY = 2.06215.
`nds_run --preset lorenz --rtol 1e-8 --atol 1e-10` takes 5483 accepted and 35 rejected steps with 33110 f evaluations, the same counts as the compiled `nds::systems::Lorenz` in v0.1.0. The test `test_expr.cpp` checks that the two trajectories are identical.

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

### Symplectic integrators (v0.2)
**Which method fits which system.** The explicit Störmer–Verlet scheme needs a separable Hamiltonian H = T(p) + V(q); for a general H it becomes implicit (Hairer, Lubich & Wanner 2003, §1 and §3.2). Forest–Ruth 4 is built from Verlet steps, so it has the same requirement. The double pendulum is **not** separable: with Δ = θ₁ − θ₂ its mass matrix M(θ) = [[(m₁+m₂)ℓ₁², m₂ℓ₁ℓ₂cos Δ], [m₂ℓ₁ℓ₂cos Δ, m₂ℓ₂²]] depends on the angles, so T = ½pᵀM(θ)⁻¹p depends on q too. For it the engine uses Gauss–Legendre methods, which are symplectic for any Hamiltonian.

**Velocity Verlet** (kick–drift–kick), order 2, symmetric and symplectic (Hairer, Lubich & Wanner 2003, Thm 2.1, Thm 3.2):
```
p_{n+1/2} = p_n − (h/2) ∇V(q_n),   q_{n+1} = q_n + h ∇T(p_{n+1/2}),   p_{n+1} = p_{n+1/2} − (h/2) ∇V(q_{n+1})
```
∇V(q_{n+1}) is reused in the next step, so each step costs one force evaluation.

**Forest–Ruth 4**: Φ_h = V(x₁h) ∘ V(x₀h) ∘ V(x₁h) with x₁ = 1/(2 − 2^{1/3}) ≈ 1.3512, x₀ = −2^{1/3}/(2 − 2^{1/3}) ≈ −1.7024 (Yoshida 1990, eq. 4.6, which agrees with Forest & Ruth 1990). The middle sub-step runs backwards in time. 3 force evaluations per step.

**Gauss–Legendre s = 1, 2** (order 2s). s = 1 is the implicit midpoint rule y₁ = y₀ + h f(t + h/2, (y₀ + y₁)/2). s = 2 has c = ½ ∓ √3/6, A = [[¼, ¼ − √3/6], [¼ + √3/6, ¼]], b = (½, ½). The stage equations Zᵢ = h Σⱼ aᵢⱼ f(t + cⱼh, x + Zⱼ) are solved by full Newton with the exact dual-number Jacobian and a dense LU on the sN × sN system, to round-off level by default (`GaussNewtonParams::tol = 1e-14`). They satisfy the symplecticity condition bᵢaᵢⱼ + bⱼaⱼᵢ = bᵢbⱼ, which the tests check.

**Fixed step only.** The bounded long-time energy error of symplectic methods, |H(yₙ) − H(y₀)| ≤ Ch² + C_N h^N t for t ≲ h^{−N}, is a constant-step result from backward error analysis (Hairer, Lubich & Wanner 2003, §4–5). Simple variable time steps destroy it (Calvo & Sanz-Serna 1993; Lee, Duncan & Levison 1997). So these integrators take a fixed `h`.

### Eigenvalues and stability (v0.2)
`eigenvalues<N>(A)` reduces A to Hessenberg form with Householder reflections, then runs the Francis implicit double-shift QR iteration until the matrix is in real Schur form. Exceptional shifts are applied every 10 sweeps without deflation. It returns all N eigenvalues sorted by real part, about 10N³ operations (Golub & Van Loan, *Matrix Computations*, 4th ed., ch. 7).

`find_equilibrium` solves f(x*) = 0 by damped Newton with the exact Jacobian. `classify` counts eigenvalues of J(x*) with Re < 0, Re ≈ 0 and Re > 0, using |Re λ| ≤ 10⁻¹⁰·max(1, ‖J‖_F) as "zero". It then labels the point as a stable/unstable node or focus, a saddle or saddle-focus, or **non-hyperbolic**. A non-hyperbolic point has some Re λ = 0. If it also has an eigenvalue with Re λ > 0 it is reported as **unstable, non-hyperbolic**, because one such eigenvalue already makes the point unstable (the linearized instability theorem; e.g. [Kincl, Charles University lecture notes](https://www.karlin.mff.cuni.cz/~prazak/uceni/Odr1/Prednaska/LinNestabilita.pdf)). Otherwise the linearization cannot decide its stability (Hartman–Grobman; Strogatz 2015, ch. 6). Centres of Hamiltonian systems fall into that class.

### Lyapunov exponents, Poincaré sections and sweeps (v0.4)

**Lyapunov spectrum.** The orbit is integrated together with K deviation vectors, w_j' = J(t, x) w_j (K = N for the full spectrum, K = 1 for λ₁). Every τ time units the vectors are orthonormalized by Gram–Schmidt, W = QR, and after m renormalizations

```
λ_j ≈ (1 / (m τ)) Σ_{i=1..m} ln r_jj^(i)
```

(Benettin et al. 1980; Skokos 2010, §6, eqs. 76 and 79). J w_j is one forward-mode dual-number sweep seeded with w_j, so the Jacobian is never formed. The augmented system of N(K+1) states is integrated with DP45 (or RK4 at fixed h), the step size is carried over from one renormalization interval to the next, and an initial transient is discarded before averaging. Gram–Schmidt is the modified form applied twice; Geist, Parlitz & Lauterborn (1990, §6) found the choice among discrete-QR variants not critical for flows. The standard error is from batch means: the averaging run is split into 10 blocks, and the spread of the block estimates is divided by √10. The Kaplan–Yorke dimension is D_KY = k + (λ₁ + … + λ_k)/|λ_{k+1}|, where k is the largest index with λ₁ + … + λ_k ≥ 0 (Skokos 2010).

**Poincaré sections.** A crossing of the section g(x) = 0 is detected as a sign change of g between two accepted steps. It is then located with Hénon's (1982) trick: with s = g as the independent variable,

```
dx/ds = f / (dg/dt),     dt/ds = 1 / (dg/dt),
```

so one Runge–Kutta step of size −g(x_a) from the start of the step lands on g = 0. The engine takes one Dormand–Prince 5th-order step in s, repeated at most 3 times while |g| > 10⁻¹³(1 + |c|). This is done on the side, so the main integration keeps its own step sequence. For a hyperplane g = n·x − c and dg/dt = n·f. For the maxima or minima of state i, g = f_i and dg/dt = (J f)_i + ∂f_i/∂t, the first term from one dual sweep and the second by a central difference when the model uses t; maxima are the downward crossings of g, as in Lorenz's (1963, §7) map of successive maxima of z. A stroboscopic section integrates period by period and lands exactly on t₀ + mT.

**Bifurcation sweeps.** Each parameter value is an independent job: the model is compiled with that value, integrated from the same initial state through the transient, and its section points (and optionally λ₁) are stored in the slot for that index. The loop is `#pragma omp parallel for schedule(dynamic)` over a signed index, which MSVC's OpenMP 2.0 accepts. Because no job reads another's result, the output is bit-identical for any number of threads.

### Trajectory optimisation with iLQR (v0.5)

**Problem.** Minimise J = φ(x_K) + Σ_k ℓ(x_k, u_k) over u_0 … u_{K−1}, subject to x_{k+1} = F(x_k, u_k), a given x_0 and lo ≤ u_k ≤ hi (Li & Todorov 2004, Eqs. 1–2; box form from Tassa, Mansard & Todorov 2014, Eq. 8). F is one classical RK4 step of size h with u held constant over the step. A = ∂F/∂x and B = ∂F/∂u come from N + M dual-number sweeps through the whole RK4 step, so they are the exact derivatives of the discrete map, not of the ODE. The quadratic cost is ℓ = h[½(x − x*)ᵀQ(x − x*) + ½(u − u*)ᵀR(u − u*)] and φ = ½(x_K − x*)ᵀQ_f(x_K − x*). The factor h makes Σℓ a Riemann sum of the continuous running cost.

**Backward pass** (Tassa, Erez & Todorov 2012, Eqs. 5 and 10, without the second derivatives of F, which is what makes it iLQR rather than DDP). From V_x = φ_x, V_xx = φ_xx at k = K, with V′ the value at k + 1:

```
Q_x  = ℓ_x + Aᵀ V′_x                 Q_u  = ℓ_u + Bᵀ V′_x
Q_xx = ℓ_xx + Aᵀ V′_xx A
Q̃_uu = ℓ_uu + Bᵀ (V′_xx + μI) B      Q̃_ux = ℓ_ux + Bᵀ (V′_xx + μI) A
k = −Q̃_uu⁻¹ Q_u                      K = −Q̃_uu⁻¹ Q̃_ux
V_x  = Q_x + Kᵀ Q_uu k + Kᵀ Q_u + Q_uxᵀ k
V_xx = Q_xx + Kᵀ Q_uu K + Kᵀ Q_ux + Q_uxᵀ K
```

The last two lines are the "improved" value update (their Eqs. 11), which stays correct when μ > 0. If the Cholesky factorisation of Q̃_uu fails, μ is raised and the pass restarts. μ follows their quadratic schedule with μ_min = 10⁻⁶ and Δ₀ = 2.

**Control limits.** With limits, k is the solution of the box QP min ½δuᵀQ̃_uu δu + δuᵀQ_u subject to lo − u_k ≤ δu ≤ hi − u_k, found by projected Newton: indices at a bound whose gradient points outward are clamped, a Newton step is taken on the free ones, and a projected backtracking search with the Armijo condition (γ = 0.1) keeps the step feasible (Tassa, Mansard & Todorov 2014, Eqs. 15–19). The rows of K for clamped controls are zero, as in their paper and in Todorov & Li (2005).

**Forward pass.** û_k = u_k + αk_k + K_k(x̂_k − x_k), x̂_{k+1} = F(x̂_k, û_k), for α = 1, ½, ¼, … The step is accepted when the actual reduction divided by the expected reduction −(αΣkᵀQ_u + ½α²ΣkᵀQ_uu k) exceeds c₁ = 10⁻⁴ (Tassa 2012, Eq. 13; the paper gives no value for c₁, so 10⁻⁴ and the halving are this library's choices). The iteration stops when an accepted step lowers J by less than 10⁻⁸|J|, or when max‖k‖∞ < 10⁻⁸ with μ = 0.

### Model-predictive control (v0.6)

At each control step the problem above is solved again from the measured state x_j and the first control is applied (Tassa, Erez & Todorov 2012, §I). By default the solver does **one iteration** per step.

**Warm start.** The previous plan (x̄, ū, K) is shifted by one step and rolled out on the model with its gains, u_i = clamp(ū_{i+1} + K_{i+1}(x_i − x̄_{i+1})). Replaying ū alone lets a state error grow like e^{λt}, with λ = √(g/l) = 3.13 s⁻¹ for the upright pendulum. Both versions are evaluated and the cheaper one is used. In receding mode the last control comes from the LQR law at the target, as in the terminal control law of Rawlings, Mayne & Diehl (2022, Eq. 2.29).

**Terminal cost.** With a moving horizon, φ = ½(x − x\*)ᵀP(x − x\*), where P solves the discrete Riccati equation at the target (their Eq. 1.18):

```
P = Q + AᵀPA − AᵀPB (BᵀPB + R)⁻¹ BᵀPA ,   K = −(BᵀPB + R)⁻¹ BᵀPA
```

A and B are the exact Jacobians of the RK4 map, Q and R include the factor h, and P is found by repeating the backward Riccati iteration (Eq. 1.10). For a linear system without limits, MPC with this terminal cost is exactly the LQR law for any horizon (§2.5.1), which the tests check.

**No stability guarantee is claimed.** The MPC stability theorems need a terminal set and a local controller valid on it, or further conditions when the terminal constraint is dropped (Mayne et al. 2000, §3.3; Rawlings, Mayne & Diehl 2022, Theorems 2.19 and 2.41). These are not checked here. What follows is measured behaviour.

### Online estimation (v0.7)

The state is extended by the unknown parameters, z = (x, p), with p_{k+1} = p_k + noise. This is the integrating-disturbance model of offset-free MPC (Rawlings, Mayne & Diehl 2022, Eqs. 1.42–1.43). An extended Kalman filter (their §4.4.2) follows z:

```
predict:   z⁻ = F(z, u) ,              P⁻ = A P Aᵀ + Q          F: the RK4 map, A = ∂F/∂z from dual numbers
correct:   L = P⁻cᵀ / (c P⁻ cᵀ + r) ,  z = z⁻ + L (y − c z⁻) ,  P = (I − Lc) P⁻ (I − Lc)ᵀ + r L Lᵀ
```

The correction is done one sensor at a time, which equals the joint one because the sensor noises are independent. MPC then plans with x̂ and p̂ as if they were true.

**What can be learned, and when.** For the pendulum, ω' = −(g/l) sin θ + (u + d − μω)/(m l²). The mass cancels out of the gravity term, so it shows only while u + d − μω ≠ 0. Balancing, that net torque is zero and the mass is invisible; the augmented model then fails the detectability condition of Rawlings, Mayne & Diehl (Lemma 1.8). A torque bias d stays visible.

**Safeguards.** (1) The variance of a parameter never exceeds its initial value; otherwise it would grow for as long as the parameter is invisible. Anderson (1985) studies the bursts that a lack of excitation can cause in adaptive systems. (2) Estimates are clamped to bounds. (3) If the normalised innovation squared exceeds 30, the filter assumes a kick: it resets the state uncertainty and leaves the parameters alone for that step.

**No convergence guarantee is claimed.** An EKF used for parameters may in general be biased or diverge (Ljung 1979), and the known error bounds need small initial errors and small noise (Reif et al. 1999, as described by Rawlings, Mayne & Diehl, p. 303).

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


**Symplectic methods (v0.2)**, harmonic oscillator, T = 10, same error measure:

| h | Verlet | order | Forest–Ruth 4 | order | implicit midpoint | order |
|---|---|---|---|---|---|---|
| 0.2 | 1.449e-02 | – | 1.037e-03 | – | 3.313e-02 | – |
| 0.1 | 3.617e-03 | 2.002 | 6.451e-05 | 4.006 | 8.321e-03 | 1.993 |
| 0.05 | 9.039e-04 | 2.000 | 4.028e-06 | 4.001 | 2.083e-03 | 1.998 |
| 0.025 | 2.259e-04 | 2.000 | 2.517e-07 | 4.000 | 5.208e-04 | 1.999 |
| 0.0125 | 5.649e-05 | 2.000 | 1.573e-08 | 4.000 | 1.302e-04 | 1.999 |

Gauss–Legendre 4 from h = 0.4: 3.522e-04, 2.217e-05, 1.388e-06, 8.679e-08, 5.425e-09 (observed orders 3.989, 3.997, 3.999, 3.999).

Other v0.2 checks:
- **Symmetry.** One step of +h followed by one of −h on the Kepler problem returns to the start within 1e-14 (Verlet, Forest–Ruth) and 1e-13 (Gauss methods).
- **Bounded energy.** Over 10⁶ Verlet steps (h = 0.05) on the harmonic oscillator, the largest |ΔH| is 3.125e-04 in both the first and the last 10% of the run, so it does not grow.
- **Quadratic invariants.** Implicit midpoint and Gauss–Legendre 4 keep the harmonic-oscillator energy within 1e-12 over 10⁴ steps.
- **Double pendulum equations.** The hand-written Hamilton's equations match a dual-number gradient of H to 1e-12. The canonical and Lagrangian forms, integrated with DP45 at rtol 1e-12, agree to 1e-8 at t = 5.
- **Eigenvalues.** Lorenz at the origin gives (−11 ± √1201)/2 and −8/3 to 1e-13 (relative). Companion matrices with known real and complex roots are recovered, as is a 5 × 5 cyclic permutation (all |λ| = 1). Random N × N matrices (N = 2, 3, 5, 8, 10; 50 each) satisfy Σλ = trace and Πλ = det.
- **Equilibria.** Multi-start Newton finds exactly the three Lorenz equilibria. The labels are checked on Lorenz, Van der Pol, a damped oscillator, a saddle and the double pendulum. For the hanging double pendulum (m = ℓ = 1), the eigenvalues are ±i√(g(2 ∓ √2)), which matches a hand derivation to 1e-12.

Chaos checks (v0.4), in `test_lyapunov.cpp`, `test_poincare.cpp` and `test_bifurcation.cpp`:
- **Lorenz spectrum.** Over T = 10⁴ after a transient of 100: λ = 0.905778, −0.000151, −14.572294 (standard errors 1.4e-3, 2.0e-4, 1.4e-3) against Sprott's 0.90563, 0, −14.57219. The sum is −13.6666666216, the trace −(σ + 1 + β) = −13.6667, and D_KY = 2.06215 equals Sprott's. The same model typed into the model language gives bit-identical exponents.
- **Sum rule.** The exponents of a flow add up to the time average of the divergence of f (Skokos 2010). For the Duffing oscillator that is −δ: at γ = 0.338 the spectrum is −0.050100, −0.049900 with sum −0.1000000000, and over the 1000-value sweep below max |λ₁ + λ₂ + δ| = 1.22e-11.
- **Known zeros and decay.** The harmonic oscillator (a rotation) gives |λ| < 1e-9. On the pendulum's regular orbit λ₁ decays like 1/T: 0.0320, 0.00607, 0.000825 at T = 10², 10³, 10⁴. After every renormalization max |QᵀQ − I| is about 5e-16.
- **Sections.** On the harmonic oscillator, 20 crossings of x = 0 land at t = 3π/2 + 2πm within 1e-11 with |v| − 1 ≈ 1.1e-11, and maxima and minima of x = sin t are found at π/2 + 2πm and 3π/2 with |x| = 1 within 1e-11. Strobe points of a forced linear oscillator match the analytic steady state to 1e-9. Lorenz maxima of z satisfy z' = xy − βz = 0 to 1e-9. Hénon–Heiles crossings with fixed-step Forest–Ruth keep H = 1/8 within 1e-7. Hénon's step is at least 100× more accurate than linear interpolation.
- **Determinism.** A sweep gives bit-identical output on 1 and 4 threads (GCC) and on 1 to 20 threads (MSVC).

Trajectory-optimisation checks (v0.5), in `test_controlled_systems.cpp`, `test_box_qp.cpp` and `test_ilqr.cpp`:
- **Controlled models.** With zero torque, the controlled pendulum and double pendulum give bit-identical derivatives to `SimplePendulum` and `DoublePendulumLagrangian`. Along arbitrary states and torques, the energy rate (a dual-number derivative of E along f) equals the input power: −μθ̇² + uθ̇ for the pendulum to 1e-13, τ₁ω₁ + τ₂(ω₂ − ω₁) for the double pendulum to 1e-11. This checks the generalised forces Q₁ = τ₁ − τ₂, Q₂ = τ₂.
- **Discrete Jacobians.** A and B of the RK4 step agree with central differences (step 1e-6) to 1e-8 for both pendulums, and the dual sweep returns exactly the same F as the double-precision step.
- **Gradient.** The adjoint gradient dJ/du_k agrees with central differences of J to 1.0e-9 (largest entry 2.8e-2) on a 60-step pendulum problem.
- **Linear-quadratic problem.** For linear dynamics and a quadratic cost the local model is exact, so one step with α = 1 and μ = 0 must reach the optimum. On a double integrator with K = 50, the first iteration is accepted with α = 1 and actual/expected reduction = 1 (to 1e-8), the second finds max‖k‖ = 1.8e-14 and stops, and the controls agree with the independent batch solution (the dense quadratic in all 50 controls solved by LU) to 1e-10.
- **Box QP.** 400 random problems (M = 2 and 4) give the same minimiser as brute-force enumeration of all 3^M active sets, to 1e-9. Started on the right clamped set, the solver needs one factorisation and one Newton step (the lemma in Tassa et al. 2014). Clamped rows get zero gain.
- **Cost derivatives.** Gradients and Hessians from `Dual<Dual<double>>` match the analytic ones of a quadratic cost and of x₀u² + sin x₁ and 1 − cos(x₀ − π) to 1e-14.
- **Regularisation.** A cost with ℓ_uu < 0 at the start (ℓ = −cos u at u ≈ π) makes the first backward pass fail; μ is raised 7 times (to 134), the pass succeeds, and the cost then decreases monotonically.
- **Swing-ups.** Unlimited pendulum (T = 4 s) and limited pendulum (|u| ≤ 2, T = 6 s) end within 1e-2 and 2e-2 of upright; the double pendulum (|τ| ≤ 20, T = 5 s) within 5e-2 rad. No control exceeds its limit.

Model-predictive control checks (v0.6), in `test_dare.cpp` and `test_mpc.cpp`:
- **Riccati equation.** The scalar case matches its closed form to 1e-11. At upright, for the pendulum and the acrobot, the residual is below 1e-10, P is positive definite and A + BK is stable. A target that is not an equilibrium, or an unstable mode the control cannot reach, is reported as a failure.
- **MPC equals LQR.** On an unstable linear system without limits, the MPC control equals Kx to 1e-8 for horizons of 1, 5 and 50 steps.
- **Principle of optimality.** Without mismatch, shrinking-horizon MPC follows the offline P2 plan within 1e-2 in every state for all 600 steps, at no higher cost (1e-6 relative).
- **Warm start and schedule.** The warm start never costs more than the plain shifted controls, and a solve never costs more than its warm start. Two one-iteration solves that carry μ over end at the same μ as one two-iteration solve.
- **Fallback.** A NaN or infinite state gives a finite control inside the limits, is flagged, and the next step recovers with a cold start.
- **Swing-ups.** The nominal pendulum is upright by 9 s and recovers from a 0.3 rad/s kick, with identical results in two runs. The 10 % heavier one is upright by 14 s. No control exceeds its limit.

Online estimation checks (v0.7), in `test_estimator.cpp`:
- **Equals the Kalman filter.** On a linear system the steady covariance matches the solution of the dual Riccati equation from `dare.hpp` (relative 1e-9). The sensor-by-sensor correction matches the joint one, normalised innovation included.
- **Healthy covariance.** Symmetric and positive semidefinite over 10⁵ steps.
- **Learns.** From noise-free motion, mass 1.1 and bias 0.2 N·m are recovered to 1e-3 from the guess (1, 0).
- **Invisible mass.** After 1000 s of perfect balancing the estimate has not moved and its standard deviation is at the cap.
- **Consistent.** On a nominal plant the mean normalised innovation squared is 2, the number of sensors, within 5 standard deviations.
- **Safeguards.** A 1.5 rad/s kick trips the gate and leaves the parameters unchanged in that step; estimates never leave their bounds; an unmeasured state may be NaN.
- **Closed loop.** A 0.2 N·m bias leaves the nominal controller 0.0208 rad off upright, as calculated by hand, and the adaptive one less than 1e-4 rad (exact sensors). A pendulum 10 % heavier is upright by 7.5 s.
- **Unchanged v0.6.** Handing MPC the same problem again at every step gives identical results.

Estimation on typed-in models (v0.7), in `test_runtime_mpc.cpp`:
- **Free parameters.** A model compiled with parameters kept as variables gives the same f (relative 1e-15) and the hand-derived ∂f/∂m (1e-14). Parameters that limits, initial values or other parameters depend on are refused.
- **Same filter.** Mass and bias estimates of the typed-in pendulum agree with those of the compiled filter on the same data to 1e-9.
- **Sensors.** Zero noise gives exactly the run without sensors; the same seed gives the same run; with the angle alone the filter supplies the angular velocity.
- **Validation** of all settings.

Closed-loop checks on typed-in models (v0.6), in `test_runtime_mpc.cpp`:
- **Preset.** The running cost of `pendulum_mpc` equals the benchmark's to 1e-12 (relative) and its final cost equals the computed Riccati terminal cost to 1e-5 (it is written with 6 digits).
- **Closed loop.** It swings up, takes a 0.3 rad/s kick at 9 s and is upright again within 0.5 s, with no fallback and no control beyond its limit. With 10 % more mass in the plant only, it is upright by 14 s.
- **Moving horizon.** With a `cost final` that depends on `t`, the closed loop follows a target that moves with the end of the horizon.
- **Settings.** A shrinking horizon ends at T, solves happen exactly every N steps, two runs are identical, a plant with a lower limit saturates at its own, invalid settings give an error, and cancelling keeps the steps done so far.

Model-language optimisation checks (v0.5), in `test_runtime_opt.cpp`:
- **Parsing.** `control`, `cost` and `horizon` statements, defaults without a horizon, evaluation with and without controls, and 13 error cases: lower limit not below upper, a limit that depends on a state, a control in the final cost (directly or through a `let`), a cost given twice, a cost that is neither `running` nor `final`, an unknown horizon key, dt > T, T ≤ 0, a duplicate or state-clashing control name, more than 4 controls, and `cost` used as a parameter name.
- **Presets equal the compiled systems.** At 10 random states and torques, `pendulum_swingup` gives the same derivatives as `ControlledPendulum` to 1e-14 (relative) and `double_pendulum_swingup` as `ControlledDoublePendulum` to 1e-12.
- **Cost derivatives.** ℓ, ℓ_u, ℓ_uu, φ, φ_x and φ_xx from the tape with nested duals equal the analytic `QuadraticCost` values (to 1e-18 for ℓ terms, 1e-14 for φ terms).
- **Same answer as the compiled solver.** `optimize()` on the typed-in P2 takes the same number of iterations as `ilqr<2,1>` on `ControlledPendulum`, with cost equal to 1e-10 (relative) and end state to 1e-10; the progress callback runs once per iteration.
- **Run-time options.** Missing control or cost and a wrong x0 length give errors; a cancel flag set beforehand stops before the first iteration; a horizon override, random start without limits, and a 4-state model with 4 limited controls all converge with every control inside its limits.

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

Lorenz and Van der Pol are dissipative and have no conserved energy. The energy benchmarks are in `energy_drift` below.

### CSV format
`out/<system>_<solver>.csv` starts with one `#` comment line that records the run parameters, followed by:
```
t,x0,x1,...,x{N-1},h
```
Values are written with 17 significant digits so doubles round-trip exactly. `h` is the time since the previous written row. The DP45 Van der Pol file keeps only every 100th step (`stride=100`). `out/summary.csv` has one row per run with the columns `system, solver, success, steps, accepted, rejected, f_evals, jac_evals, newton_iters, lu_factorizations, newton_failures, h_min, h_max, wall_ms`.

`python/plot_v010.py out` writes `lorenz_attractor.png` and `vanderpol.png` (time series, phase portrait, accepted step size).

---

## Benchmark: `energy_drift` (v0.2)

Command: `./energy_drift out`, then `python python/plot_v020.py out` for `energy_drift.png`. Same machine and caveat as above. The columns are the largest and the final relative energy error over the run, and the least-squares slope of that error against t ("drift per unit time"). Double pendulum: H₀ = 0 for this start, so errors are relative to E_ref = (m₁+m₂)gℓ₁ + m₂gℓ₂ = 29.43 instead.

**Kepler**, e = 0.6, q₀ = (0.4, 0), p₀ = (0, 2), H₀ = −½, 1000 orbits (t = 2000π). These initial values follow the example in Hairer, Lubich & Wanner 2003, §1. The value e = 0.6 is this project's choice, because the paper's value was not readable in the copy used.

| solver | steps | force/f evals | max dE | final dE | drift / t | wall (ms) |
|---|---|---|---|---|---|---|
| Verlet, h = 0.01 | 628 319 | 628 320 | 7.41e-04 | 7.35e-04 | 1.5e-11 | 24 |
| Forest–Ruth 4, h = 0.01 | 628 319 | 1 884 958 | 1.00e-06 | 4.82e-10 | −1.2e-15 | 54 |
| implicit midpoint, h = 0.01 | 628 319 | 3 141 595 | 8.45e-04 | 8.44e-04 | −1.3e-11 | 239 |
| Gauss–Legendre 4, h = 0.01 | 628 319 | 5 654 871 | 1.29e-08 | 8.44e-14 | 2.1e-17 | 766 |
| RK4, h = 0.01 | 628 319 | 2 513 276 | 2.18e-05 | 2.18e-05 | 3.5e-09 | 36 |
| DP45, rtol 1e-6 | 41 764 | 250 586 | 2.41e-02 | 2.41e-02 | 3.8e-06 | 11 |
| DP45, rtol 1e-10 | 195 944 | 1 175 666 | 2.33e-07 | 2.33e-07 | 3.7e-11 | 40 |

**Simple pendulum**, q₀ = 2 rad, p₀ = 0, t ∈ [0, 5·10⁴]:

| solver | steps | f evals | max dE | final dE | drift / t | wall (ms) |
|---|---|---|---|---|---|---|
| Verlet, h = 0.05 | 1 000 000 | 1 000 001 | 1.63e-03 | 3.00e-07 | −3.6e-14 | 41 |
| Forest–Ruth 4, h = 0.05 | 1 000 000 | 3 000 001 | 1.72e-06 | 1.35e-06 | −8.3e-16 | 90 |
| RK4, h = 0.05 | 1 000 000 | 4 000 000 | 3.86e-04 | 3.86e-04 | 7.7e-09 | 89 |
| DP45, rtol 1e-6 | 180 302 | 1 081 814 | 4.02e-02 | 4.02e-02 | 8.0e-07 | 45 |
| DP45, rtol 1e-10 | 1 023 407 | 6 140 444 | 4.11e-06 | 4.11e-06 | 8.2e-11 | 210 |

**Double pendulum**, m = ℓ = 1, g = 9.81, θ₀ = (π/2, π/2), p₀ = 0 (chaotic), t ∈ [0, 1000]:

| solver | steps | f evals | Newton iters | max dE | final dE | drift / t | wall (ms) |
|---|---|---|---|---|---|---|---|
| implicit midpoint, h = 1e-3 | 1 000 000 | 4 197 704 | 2 197 704 | 2.70e-05 | 4.26e-07 | 2.0e-10 | 988 |
| implicit midpoint, h = 1e-3, Newton tol 1e-8 | 1 000 000 | 4 000 000 | 2 000 000 | 2.70e-05 | 3.13e-07 | 9.7e-13 | 976 |
| Gauss–Legendre 4, h = 1e-3 | 1 000 000 | 7 316 646 | 2 158 323 | 2.58e-10 | 1.14e-12 | 2.3e-15 | 2 235 |
| RK4, h = 1e-3 | 1 000 000 | 4 000 000 | – | 2.12e-08 | 2.12e-08 | 2.1e-11 | 255 |
| DP45, rtol 1e-6 | 27 261 | 163 568 | – | 1.62e-04 | 1.58e-04 | 1.5e-07 | 16 |
| DP45, rtol 1e-10 | 139 391 | 836 348 | – | 1.92e-07 | 1.92e-07 | 1.9e-10 | 61 |
| Crank–Nicolson (adaptive), rtol 1e-6 | 166 341 | 2 071 710 | 1 012 872 | 3.97e-03 | 3.96e-03 | 3.9e-06 | 438 |

What the runs show:
- **No secular drift for the symplectic methods.** Their energy error oscillates and the final value is at or below the maximum. On the pendulum, Verlet's error ends at 3.0e-07 after peaking at 1.6e-03, and its fitted drift is 5 orders of magnitude smaller than RK4's. For every non-symplectic run, the final error is essentially the maximum: the error only grows.
- **Order still matters over these horizons.** At the same step, a 4th-order non-symplectic method can beat a 2nd-order symplectic one on absolute error. On the double pendulum over t = 1000, RK4 (2.1e-08) is ahead of implicit midpoint (2.7e-05). The symplectic advantage is that the error does not accumulate. RK4's error grows with t, so the comparison should eventually flip on long enough runs, but no run here was long enough to observe the crossover. At equal order, Gauss–Legendre 4 beats RK4 by about 80× on the double pendulum and about 1700× on Kepler. It costs about 9× (double pendulum) to 21× (Kepler) the wall time of RK4.
- **Kepler, implicit midpoint.** The final error equals the maximum (8.4e-04), but the fitted drift is −1.3e-11 per unit time. The error stays on a plateau set by the pericentre passages and does not grow.
- **Loose Newton tolerance.** Stopping Newton at 1e-8 instead of round-off made no visible difference to the double pendulum energy over t = 1000. The error is dominated by the h² term at this step. Longer runs and larger tolerances have not been tested.
- **Adaptive non-symplectic methods.** DP45 and adaptive Crank–Nicolson show the steady growth expected of methods without structure preservation.

## Benchmark: `duffing_chaos` (v0.4)

The forced Duffing oscillator x'' + δx' + αx + βx³ = γ cos ωt with δ = 0.1, α = −1, β = 1, ω = 1.4 (the parameter set of the Brown APMA 0340 Duffing notes) goes through period doubling into chaos as γ rises from 0.30 to 0.35. `./duffing_chaos out` (add `--quick` for a shorter run) does five things.

**1. Bifurcation diagram with λ₁.** 1000 values of γ in [0.30, 0.35]. Each value discards 1000 forcing periods T = 2π/ω, then records 200 stroboscopic points and, from the same state, the full spectrum over 2000 periods (DP45, rtol 1e-10, atol 1e-12). A value is called periodic when its 200 points, rounded to 1e-6, take at most 50 distinct values.

| | GCC 13.3, 4 threads (cloud) | MSVC 19.44, 20 threads (i7-12700H) |
|---|---|---|
| sweep wall time | 25.3 s | 14.5 s |
| periodic / aperiodic values | 789 / 211 | 792 / 208 |
| values with λ₁ > 0 | 196 | 196 |
| max \|λ₁ + λ₂ + δ\| | 1.22e-11 | 1.22e-11 |
| sign disagreements (periodic with λ₁ > 3 se, or aperiodic with λ₁ < −3 se) | 11 | 9 |

All disagreements on both compilers are aperiodic-looking values with λ₁ < 0: none has a positive exponent on a periodic orbit. On GCC, 9 of the 11 have |λ₁| < 0.007, which points to slow convergence near a bifurcation. The other two, γ = 0.33413 (103 distinct points, λ₁ = −0.0465) and γ = 0.33874 (200 distinct points, λ₁ = −0.0437), look like long transients onto a periodic window; that has not been checked with longer runs. On MSVC, 8 of the 9 have |λ₁| < 0.006, and the other is γ = 0.33629 (83 distinct points, λ₁ = −0.0265). At γ = 0.338 the sweep finds a period-4 orbit (4 points, λ₁ = −0.04999), and at γ = 0.35 a chaotic one (200 distinct points, λ₁ = 0.12393 on GCC and 0.12462 on MSVC).

**2–3. Sections.** 10 000 strobe points each at γ = 0.338 (4 distinct points, 276 ms) and γ = 0.35 (10 000 distinct points, 280 ms) on GCC. MSVC finds the same numbers of distinct points, in 413 ms and 339 ms.

**4. Crossing accuracy.** Upward crossings of x = 1 at the periodic γ = 0.30, starting on the attractor after 500 periods, compared over 20 crossings with an rtol 1e-13 reference. Hénon's step against plain linear interpolation between the two steps:

| rtol | Hénon \|Δv\| | linear \|Δv\| | Hénon \|Δt\| | linear \|Δt\| |
|---|---|---|---|---|
| 1e-6 | 5.91e-7 | 6.66e-3 | 9.10e-7 | 8.78e-4 |
| 1e-8 | 3.23e-9 | 8.68e-4 | 6.59e-9 | 1.07e-4 |
| 1e-10 | 2.25e-11 | 1.23e-4 | 1.11e-10 | 1.50e-05 |

The Hénon error follows the integrator's tolerance; the linear one is limited by the step length. The table is from GCC. MSVC gives the same linear errors, and Hénon errors that differ by at most about 10 % (at rtol 1e-10: 2.21e-11 and 1.00e-10).

**5. OpenMP scaling**, 200 γ values (transient 1000 periods, λ₁ over 500 periods). Every run was compared with the serial output and was identical.

| threads | GCC 13.3 (4-core cloud VM) | MSVC 19.44 (i7-12700H, 20 logical) |
|---|---|---|
| 1 | 8.76 s, 1.00× | 11.54 s, 1.00× |
| 2 | 1.99× | 1.88× |
| 4 | 3.98× | 3.05× |
| 8 | – | 5.68× |
| 16 | – | 10.05× |
| 20 | – | 9.77× |

On the laptop the speedup flattens between 16 and 20 threads. Compiling the model once per value takes about 0.03 ms per value (`nds_run`: 6.3 ms for 200 values), negligible next to the integration.

`python python/plot_v040.py out` draws the diagram with λ₁, the two sections and the accuracy plot.

## Benchmark: `swing_up` (v0.5)

`./swing_up out` (about 1 s with GCC 13.3) solves seven swing-up problems from rest, hanging down, with all controls starting at zero and h = 0.01 s. The pendulum uses the parameters and cost of Li & Todorov (2004, Eqs. 33–35): m = l = 1, g = 9.8, damping μ = 0.01, r = 10⁻⁵, terminal cost ½(θ − π)² + ½θ̇². They do not state the horizon, the time step or the start states, so the horizons below are this project's choices and their Table 1 (5 iterations, 0.26 s for the pendulum) is not a target. The double pendulum and acrobot have unit masses and lengths, g = 9.81, R = 10⁻³I, Q_f = diag(100, 100, 10, 10).

| case | problem | iterations | stop | cost J | end error | time | max \|u\| | on limit | DP45 gap |
|---|---|---|---|---|---|---|---|---|---|
| P1 | pendulum, no limit, T = 4 s | 51 | rel tol | 1.276e-4 | 6.6e-5 | 5.2 ms | 4.00 | – | 9.6e-7 |
| P1e | P1 with an explicit-Euler model | 49 | rel tol | 1.150e-4 | 6.3e-5 | 1.6 ms | 3.87 | – | 5.43 |
| P2s | \|u\| ≤ 2, T = 4 s | 10 | rel tol | 0.839 | 1.29 | 1.0 ms | 2.00 | 99.8 % | 8.7e-8 |
| P2 | \|u\| ≤ 2, T = 6 s, box QP | 67 | rel tol | 8.703e-5 | 9.9e-5 | 12.6 ms | 2.00 | 59.5 % | 8.8e-7 |
| P2c | P2 with naive clamping | 6 | μ > μ_max | 0.185 | 0.56 | 4.8 ms | 2.00 | 48.3 % | 1.4e-7 |
| D1 | double pendulum, 2 torques, \|τ\| ≤ 20, T = 5 s | 341 | rel tol | 1.437e-2 | 7.2e-4 | 354 ms | 6.48 | 0 % | 8.2e-2 |
| A1 | acrobot, elbow torque only, \|τ\| ≤ 20, T = 5 s | 536 | rel tol | 2.274e-2 | 6.5e-3 | 355 ms | 10.14 | 0 % | 1.0e-1 |

End error is the largest of |angle − π| (mod 2π) and |rate| at t = T. DP45 gap is the largest difference between the optimised RK4 trajectory and a DP45 re-simulation (rtol 10⁻¹⁰) of the same piecewise-constant controls. The table is from GCC 13.3 (`-O3`); wall times are single runs on a cloud container.

**MSVC 19.44 on an i7-12700H** (`/O2 /fp:precise`, single run) gives the same iteration counts, costs and end errors for every pendulum case, and the same restart and tracking tables digit for digit. The double pendulum and acrobot differ slightly: D1 takes 344 iterations (GCC 341) and reaches the same cost 0.0143748 and end error 7.212e-4 (DP45 gap 8.25e-2 vs 8.22e-2). A1 takes 590 iterations (GCC 536) and reaches cost 0.0227378 (GCC 0.022738) with end error 6.487e-3 (GCC 6.505e-3). These two runs need hundreds of iterations, and the differences are attributed to rounding differences between the two compilers' builds growing over the iterations; they have not been traced further. Times on MSVC: P1 6.6 ms, P2 17.6 ms, D1 380 ms, A1 465 ms.

What the table shows:
- **Discretisation matters.** P1e optimises the Euler model just as well (lower J, small end error), but the real dynamics driven by those controls end 5.4 rad away. The RK4 plans stay within 10⁻⁶ of DP45 for the pendulum. For the double pendulum and acrobot the gap is 0.08 to 0.1 rad: near the upright position the system is unstable, so the RK4 error at h = 0.01 is amplified. In practice the feedback gains, not the open-loop plan, have to absorb this.
- **Limits.** With |u| ≤ 2 N·m against mgl = 9.8 N·m the pendulum has to pump. In 4 s (P2s) iLQR from u = 0 stops in a local minimum short of upright, with the torque on its limit 99.8 % of the time; it has not been established whether a 4 s swing-up is possible at all with this limit. With 6 s (P2) it swings up in three pumps. Naive clamping (P2c) on the same problem fails: the line search finds no acceptable step after 6 iterations and μ passes 10¹⁰, at J = 0.185. This agrees with Tassa et al. (2014), who report that clamping "barely converges".
- **The acrobot was swung up** with the elbow torque alone, which the plan did not count on.

**Random restarts** (P2, 10 runs, initial u_k uniform in [−2, 2], seed 2026): all 10 reach the same cost 8.70265e-5 with end errors 9.85e-5 to 9.91e-5, in 42 to 114 iterations. On this problem the result did not depend on the initial controls.

**Feedback gains under model error.** The P2 plan applied to a perturbed pendulum, open loop (ū_k) and closed loop (ū_k + K_k(x − x̄_k), clamped to ±2):

| perturbation | open-loop end error | closed-loop end error |
|---|---|---|
| none | 9.9e-5 | 9.9e-5 |
| mass +2 % | 2.21 | 2.1e-2 |
| mass +10 % | 6.00 | 3.70 |
| θ₀ + 0.05 rad | 1.92 | 2.3e-4 |
| mass +10 % and θ₀ + 0.05 rad | 5.95 | 4.52 |

The gains recover from an initial offset and a small mass error. With 10 % more mass they do not: the plan already uses the full ±2 N·m for 60 % of the time, and the gains of clamped controls are zero by construction, so there is no torque left to correct with. Re-planning from the current state (model-predictive control) is the usual fix; the [v0.6 benchmark](#benchmark-mpc_swing_up-v06) tests it on this case.

`python python/plot_v050.py out` draws the convergence of every case, θ(t) and u(t) for the pendulum cases and the double-pendulum angles and torques, and writes the animations shown here.

![iLQR convergence](docs/images/swingup_convergence.png)

| Pendulum, \|u\| ≤ 2 N·m (P2) | Double pendulum (D1) | Acrobot (A1) |
|---|---|---|
| ![P2 swing-up](docs/images/swingup_P2.gif) | ![D1 swing-up](docs/images/swingup_D1.gif) | ![A1 swing-up](docs/images/swingup_A1.gif) |

## Benchmark: `mpc_swing_up` (v0.6)

`./mpc_swing_up out` (about 20 s with GCC 13.3, `--quick` for R1 to R3) runs the controller at h = 10 ms with one iLQR iteration per step. It always plans with the nominal model. The plant is integrated with DP45 (rtol 1e-10) and may be heavier, start elsewhere or be kicked. The state is measured exactly and computation time is not simulated. "Upright" means within 0.05 rad and 0.1 rad/s until the end of the run.

**Is the +10 % case solvable at all?** Before judging MPC, the P2 problem was solved with a model that knows the true mass (1000 iterations at most, from zero controls and from 10 random starts; this was a separate check and is not part of the program). End errors:

| horizon | m = 1.0 | m = 1.1 |
|---|---|---|
| 5.5 s | 0.177 | 0.557 |
| 6.0 s | 9.9e-5 | 0.166 |
| 6.5 s | 3.4e-5 | 1.8e-4 |
| 8.0 s | 5.6e-5 | 6.9e-5 |

At 6 s none of the 11 runs reached upright with m = 1.1, even with the right mass. That is not a proof that no 6 s solution exists, but it means the v0.5 failure is at least partly a lack of time.

**R1: fixed end time, cost of P2.** End error, compared with the v0.5 plan applied open loop and with its gains:

| perturbation | open loop, 6 s | gains, 6 s | **MPC, 6 s** | open loop, 8 s | gains, 8 s | **MPC, 8 s** |
|---|---|---|---|---|---|---|
| none | 9.9e-5 | 9.9e-5 | 9.9e-5 | 5.6e-5 | 5.6e-5 | 5.6e-5 |
| mass +2 % | 2.21 | 2.1e-2 | 7.5e-3 | 3.05 | 3.4e-4 | 3.4e-4 |
| mass +10 % | 6.00 | 3.70 | **2.23** | 5.70 | 4.4e-2 | **1.6e-3** |
| θ₀ + 0.05 rad | 1.92 | 2.3e-4 | 9.5e-5 | 0.473 | 5.5e-5 | 3.9e-5 |
| mass +10 % and θ₀ + 0.05 rad | 5.95 | 4.52 | **3.31** | 5.70 | 4.0e-2 | **1.1e-3** |

The first two columns use an RK4 plant, as in v0.5; the MPC columns use the DP45 plant. MPC does not rescue the 6 s swing-up of the heavier pendulum. With 8 s it ends 27 times closer than the gains (4.4e-2 / 1.6e-3), but the gains alone already come close: most of the improvement over v0.5 is the extra time.

**R2: receding horizon of 5 s**, Q = diag(1, 0.1), R = 0.5, Riccati terminal cost, 20 s. **R3:** the same controller, kicked at t = 15 s while balancing, 30 s:

| run | upright from | ∫u² dt | median / max solve time |
|---|---|---|---|
| nominal | 6.20 s | 19.1 | 0.18 / 0.66 ms |
| mass +2 % | 6.56 s | 21.7 | 0.18 / 0.51 ms |
| mass +10 % | 11.10 s | 29.7 | 0.19 / 0.51 ms |
| θ₀ + 0.05 rad | 6.20 s | 19.7 | 0.18 / 0.51 ms |
| mass +10 % and θ₀ + 0.05 rad | 11.01 s | 29.5 | 0.19 / 0.52 ms |
| kick 0.3 rad/s, nominal / +10 % | 0.15 / 0.17 s after the kick | – | – |
| kick 1.5 rad/s, nominal / +10 % | 3.76 / 3.79 s after the kick | – | – |

Every run ends upright and no run used the fallback. The heavier pendulum falls short on its first attempt (it peaks at 2.5 rad near t = 7.3 s), swings back and gets up on the next one. After the large kick the torque cannot hold the pendulum: it falls through the bottom and is brought back up.

![Receding-horizon MPC](docs/images/mpc_receding.png)

| 10 % heavier than the model | Kick of 1.5 rad/s |
|---|---|
| ![MPC, +10 % mass](docs/images/mpc_m110.gif) | ![MPC, kick](docs/images/mpc_kick.gif) |

**R4 to R6: what the settings do** (receding mode, time to upright in s, "never" = not within 20 s):

| setting | nominal | mass +10 % |
|---|---|---|
| horizon 0.5, 1 or 2 s | never | never |
| horizon 3 / 4 / 5 / 6 s | 9.54 / 7.23 / 6.20 / 6.20 | 12.15 / 12.07 / 11.10 / 11.12 |
| 1 / 2 / 5 iterations per step | 6.20 / 6.20 / 6.20 | 11.10 / 11.13 / 11.25 |
| up to 200 iterations, until converged | 6.20 | 13.98 |
| solve every 5 / 10 / 20 steps | 6.20 / 6.20 / 6.19 | 11.31 / 11.53 / 12.50 |
| warm start without the gains | 6.20 | **never** |
| regularisation not carried over | 6.20 | 11.10 |

- **The horizon must cover the swing-up.** Up to 2 s the controller pushes at full torque for the whole run and never pumps.
- **More iterations per step did not help.** With the wrong mass, solving to convergence was slower to get upright than one iteration. The reason has not been traced.
- **The gains in the warm start are essential** under model error. Carrying the regularisation over made no difference in these runs.

![Horizon sweep](docs/images/mpc_sweeps.png)

**R7, R8: double pendulum and acrobot** (|τ| ≤ 20 N·m, R = 0.1, horizons 3 s and 5 s, 20 s): the double pendulum is upright from 2.35 s, and from 2.43 s with m₂ + 10 % (median solve 0.41 ms, maximum 0.97 ms). The acrobot is upright from 4.79 s, and from 6.49 s with m₂ + 10 % (median 0.57 and 0.63 ms, maximum 1.36 ms).

**Tuning.** The planned starting weights (R = 0.01) failed: the first solve settled in a local minimum that leans on the motor instead of pumping. The pendulum weights were then chosen from a sweep on the **nominal** pendulum only and fixed before any perturbed run. Q = diag(1, 0.1) with R from 0.1 to 2 and a horizon of 5 or 6 s all swung up in that sweep. The double-pendulum and acrobot weights are first guesses, not tuned.

**Timing.** Solve times are wall times of single runs on a cloud container (GCC 13.3, `-O3`). With one iteration per step the largest value in any run was 2.3 ms, against the 10 ms control step. The first solve, done before the motion starts, takes 4 ms (receding pendulum) to 136 ms (acrobot). This is not a hard real-time guarantee.

**MSVC 19.44 on an i7-12700H** (`/O2 /fp:precise`, single run, 33 s) gives the same time to upright for all 57 runs, and the same end errors in the R1 tables to the digits shown. The remaining differences are in end errors of 2e-8 or less, and in the run that never gets up (warm start without the gains, +10 % mass: end error 4.59, GCC 4.72). With one iteration per step the largest solve time was also 2.3 ms; the median in the R2 runs was 0.28 to 0.50 ms.

`python python/plot_v060.py out` draws the figures and animations.

## Benchmark: `mpc_adaptive` (v0.7)

`./mpc_adaptive out` (4 min 20 s with GCC 13.3 on 4 cores, `--quick` for 4 noise seeds) uses the v0.6 receding-horizon controller, unchanged, and adds sensor noise: 0.002 rad and 0.02 rad/s (standard deviations, this project's choice, not from a datasheet). Four controllers get the same noise:

| | state from | parameters |
|---|---|---|
| **A** (v0.6) | raw sensors | nominal |
| **B** | filter | nominal |
| **C** (v0.7) | filter | estimated |
| **D** (oracle) | filter | true values from the start |

Every case runs with 20 noise seeds. Times are medians [range] of the runs that end upright, with the v0.6 definition of upright; "n/20" marks cases where some do not within 20 s. The filter settings are first guesses. They were checked on the nominal pendulum, where the mean normalised innovation squared is 1.99 for 2 sensors, and not adjusted afterwards.

**R1: wrong mass** (C estimates the mass). Time to upright in s:

| true mass | A | B | **C** | D | mass estimate at 5 s |
|---|---|---|---|---|---|
| 0.80 | 5.83 [5.80, 5.86] | 5.75 [5.72, 5.81] | **5.52** [5.47, 5.58] | 5.17 [5.15, 5.18] | 0.800 [0.794, 0.806] |
| 0.90 | 5.94 [5.91, 5.97] | 5.90 [5.88, 5.93] | **5.84** [5.81, 5.88] | 5.80 [5.79, 5.83] | 0.900 [0.896, 0.905] |
| 1.00 | 8.89 [6.18, 10.85] | 6.20 [6.19, 6.21] | **6.20** [6.18, 6.24] | 6.20 [6.19, 6.21] | 1.000 [0.997, 1.005] |
| 1.02 | 8.99 [8.62, 11.10] | 9.41 [6.69, 11.28] | **6.27** [6.25, 6.30] | 6.27 [6.25, 6.28] | 1.020 [1.017, 1.025] |
| 1.10 | 11.05 [10.96, 15.97] | 11.16 [11.00, 16.61] | **6.62** [6.59, 6.67] | 6.63 [6.61, 6.66] | 1.101 [1.096, 1.106] |
| 1.20 | 16.33 (12/20) | 16.11 (14/20) | **10.59** [10.55, 10.60] | 10.58 [10.57, 10.60] | 1.201 [1.192, 1.208] |

With 10 % more mass the adaptive controller gets up at the first attempt, as fast as the oracle. The noise alone also matters: with the right mass, raw sensors (A) delay the median from 6.20 s to 8.89 s, and the filter removes that.

![Adaptive MPC, +10 % mass](docs/images/adaptive_mass.png)

![Time to upright](docs/images/adaptive_summary.png)

**R2: unknown torque bias** (C estimates the bias). Mean angle error over the last 5 s, in rad, median over the seeds:

| bias (N·m) | A | B | **C** | D |
|---|---|---|---|---|
| −0.2 | −0.0212 | −0.0438 | **−0.0002** | 0.0000 |
| 0.1 | 0.0101 | 0.0314 | **−0.0002** | 0.0000 |
| 0.2 | 0.0205 | 0.0435 | **−0.0002** | 0.0000 |
| 0.3 | 0.0309 | 0.0556 (0/20 upright) | **−0.0002** | 0.0000 |

For A the error agrees with d/(|K₁| − mgl) = d/(19.40 − 9.8), i.e. 0.0208 rad at 0.2 N·m. **A filter with a wrong model is worse than no filter**: B trusts its model too much, so its state estimate is off as well.

![Adaptive MPC, torque bias](docs/images/adaptive_bias.png)

**R3 to R9:**

| run | result |
|---|---|
| R3: +10 % mass and 0.2 N·m bias, both estimated | C 6.67 s [6.51, 11.27], D 6.46 s, A 8.36 s, B 19.63 s (14/20). At 5 s: mass 1.101 [1.097, 1.105], bias 0.202 [0.18, 0.21]. In 9 of 20 seeds C takes more than 8 s |
| R4: 0.2 N·m bias, but only the mass is estimated | **Goes wrong, as expected.** The mass estimate runs to its upper bound of 2.0, and an error of 0.015 rad remains |
| R5: only the angle is measured | As good as with both sensors: 6.63 s with +10 % mass and no steady error with a 0.2 N·m bias |
| R6: kick at 15 s, both estimated, gate on | Upright again after 0.15 s (0.3 rad/s) and 3.77 s (1.5 rad/s); the mass estimate moves by up to 0.024 and 0.026 kg (medians) |
| R6: the same without the gate | 0.88 s and 3.83 s; the mass estimate is thrown off by 0.38 and 0.90 kg |
| R7: mass jumps from 1.0 to 1.1 while balancing | Not noticed until the kick 5 s later; the estimate is then right within about 1 s |
| R8: noise × 0.1 / 1 / 5, +10 % mass | C 6.63 / 6.62 / 6.70 s, always 20/20, but up to 10.80 s at × 5. There A never ends upright and B in 11/20 |
| R9: double pendulum, m₂ + 10 % | C 2.34 s, A and B 2.42 s, D 2.38 s. Estimate at 5 s: 1.099 [1.094, 1.104]. Little to gain here |

![Mass jump while balancing](docs/images/adaptive_payload.png)

- **The mass estimate drifts down while balancing.** From 5 s to 20 s its median falls by 0.003 to 0.009 kg in R1 (in 12 to 16 of 20 seeds per case) and by 0.014 to 0.016 kg in R3 (in all 20). With a tenth of the noise it is clearly systematic: 1.100 becomes 1.089 [1.086, 1.094]. The mass is invisible in this phase, so nothing corrects it. The cause has not been traced.
- **Choose what to estimate with care.** R4 shows that the filter explains any mismatch with whatever parameter it was given.
- **Cost.** One filter update takes 0.2 µs, and recomputing the Riccati equation and LQR law 18 µs (GCC 13.3, one run), against a control step of 10 ms.
- Computation time is still not simulated.

**MSVC 19.44 on an i7-12700H** (`/O2 /fp:precise`, single run, 149 s) gives the same number of upright runs and the same median, minimum and maximum time to upright in all 78 rows of `adaptive_summary.csv`. There a filter update takes 0.44 µs, and the Riccati equation with the LQR law 24 µs.

`python python/plot_v070.py out` draws the figures.

## Benchmark: `typed_in_speed` (v0.8)

`./typed_in_speed` (about 1 min with GCC 13.3) measures how long typed-in models take under MPC and iLQR, beside compiled models with the same cost. Each case runs 5 times, one after another. A figure below is the median over the runs at each re-solve, then the median, 99th percentile and maximum over the re-solves of one simulation.

v0.8 removes work whose result was never used:

- Dynamics, running cost and final cost each evaluate only the `let` lines they need. Before, every cost evaluation also ran the dynamics' helpers.
- Second derivatives of the cost that are always zero are found when the model is compiled, and skipped. For the double pendulum 2 of 21 entries remain.
- The solver starts from the warm-start rollout the controller has already done, instead of repeating it.
- The evaluator's work memory is no longer cleared before every evaluation.

**GCC 13.3, cloud container** (3 runs per case; v0.7 is the same benchmark file built against the v0.7.0 headers):

| typed-in case | v0.7: median / 99 % / max | **v0.8** | compiled, v0.8 |
|---|---|---|---|
| S1 double pendulum, shrinking 5 s | 4.08 / 9.47 / 9.69 ms | **1.73 / 4.36 / 4.46 ms** | 0.49 / 1.19 / 1.23 ms |
| S2 `pendulum_mpc`, nominal | 1.42 / 3.14 / 4.37 ms | **0.65 / 1.73 / 1.75 ms** | |
| S2 `pendulum_mpc`, mass +10 % | 1.32 / 1.49 / 2.49 ms | **0.70 / 0.84 / 1.71 ms** | 0.21 / 0.28 / 0.62 ms |
| S3 `pendulum_adaptive`, with filter and recompilation | 1.62 / 2.44 / 2.62 ms | **0.91 / 0.94 / 1.03 ms** | |
| S4 double pendulum, cost uses the `let` a12 | 6.19 / 15.97 / 17.42 ms | **1.85 / 4.33 / 4.73 ms** | |
| S5 whole iLQR optimisation, pendulum | 84 ms | **46 ms** | 16 ms |
| S5 whole iLQR optimisation, double pendulum | 3231 ms | **1240 ms** | 343 ms |

**The results are bit-identical.** The benchmark prints a hash over the bits of all states, controls, costs and iteration counts, and v0.7 and v0.8 give the same one in every case. The one intended difference is a cost with an infinite derivative, such as `sqrt(x)` at 0, which no longer puts NaN into the entries of other variables.

What each change contributes to S1 (5 runs, changes added one after another):

| | median | 99 % | max |
|---|---|---|---|
| v0.7 | 4.09 ms | 9.37 ms | 9.48 ms |
| + separate `let` lines | 2.70 ms | 6.70 ms | 6.78 ms |
| + skipped zero entries | 2.20 ms | 5.62 ms | 5.74 ms |
| + reused rollout | 2.02 ms | 5.14 ms | 5.26 ms |
| + memory not cleared | 1.73 ms | 4.37 ms | 4.44 ms |

About 70 % of what remains in S1 is computing derivatives (1.32 of 1.89 ms per re-solve on average).

**MSVC 19.44 on an i7-12700H** (`/O2 /fp:precise`): all 11 fingerprints are equal between v0.7 and v0.8. They differ from the GCC ones, as expected from different maths libraries and compilers. Five runs of `nds_run --preset double_pendulum_swingup --mpc --shrinking`, 499 re-solves each, range over the runs:

| | median | 99 % | max | over 10 ms |
|---|---|---|---|---|
| v0.7 | 3.80–4.06 ms | 8.50–9.46 ms | 8.70–10.05 ms | 1 of 2495 |
| **v0.8** | **1.45–2.10 ms** | **3.76–4.04 ms** | **3.98–4.66 ms** | **0 of 2495** |

`typed_in_speed` ran twice there while the PC was not fully idle, so its times scatter more. Typed-in MPC cases were 1.3 to 2.7 times faster by their medians. In the second round v0.8 had one re-solve over 10 ms in S1 (10.9 ms) and one in S4 (10.3 ms), against 231 and 18 for v0.7. The compiled double pendulum looked slower in v0.8 in both rounds (0.40 → 0.49 and 0.38 → 0.78 ms). With GCC it did not (0.54 → 0.49 ms), so it is taken for noise, but that has not been confirmed.

These are measured times, not a real-time guarantee: single runs on the shared container had isolated re-solves up to twice as long.

## Demo: `stability_demo` (v0.2)

`./stability_demo out` prints each equilibrium, its eigenvalues and its type, and writes `out/stability.csv`:

| system | equilibrium | eigenvalues | type |
|---|---|---|---|
| Lorenz (σ=10, ρ=28, β=8/3) | origin | 11.8277, −2.6667, −22.8277 | saddle |
| Lorenz | (±8.4853, ±8.4853, 27) | 0.0940 ± 10.1945i, −13.8546 | saddle-focus (ρ = 28 > ρ_H = 24.7368) |
| Van der Pol μ = 500 | origin | 499.998, 0.0020 | unstable node |
| Van der Pol μ = 1 | origin | 0.5 ± 0.8660i | unstable focus |
| double pendulum | (0, 0) | ±2.3972i, ±5.7874i | non-hyperbolic (centre) |
| double pendulum | (0, π), (π, 0) | ±3.7247, ±3.7247i | unstable, non-hyperbolic (λ = +3.7247 > 0) |
| double pendulum | (π, π) | ±5.7874, ±2.3972 | saddle |

The Hopf value ρ_H = σ(σ + β + 3)/(σ − β − 1) is from Strogatz 2015, ch. 9.

---

## Repository layout
```
include/nds/   autodiff.hpp integrators.hpp symplectic.hpp linalg.hpp eigen.hpp stability.hpp
               io.hpp systems.hpp types.hpp nds.hpp chaos.hpp runtime.hpp runtime_chaos.hpp runtime_opt.hpp
               trajectory_opt.hpp
               chaos/{lyapunov.hpp, poincare.hpp, bifurcation.hpp}
               opt/{discretize.hpp, cost.hpp, box_qp.hpp, ilqr.hpp, dare.hpp, mpc.hpp, closed_loop.hpp, estimator.hpp}
               expr/{parser.hpp, model.hpp, presets.hpp}
examples/      lorenz_and_vanderpol.cpp energy_drift.cpp stability_demo.cpp duffing_chaos.cpp swing_up.cpp
               mpc_swing_up.cpp mpc_adaptive.cpp typed_in_speed.cpp
apps/          nds_run/main.cpp  studio/{main.cpp, studio.hpp, studio.cpp, smoke_test.cpp}
tests/         test_autodiff.cpp test_convergence.cpp test_stiff.cpp
               test_symplectic.cpp test_eigen.cpp test_stability.cpp test_expr.cpp
               test_lyapunov.cpp test_poincare.cpp test_bifurcation.cpp
               test_controlled_systems.cpp test_box_qp.cpp test_ilqr.cpp test_runtime_opt.cpp
               test_dare.cpp test_mpc.cpp test_runtime_mpc.cpp test_estimator.cpp
python/        plot_v010.py plot_v020.py plot_v040.py plot_v050.py plot_v060.py plot_v070.py
docs/          DESIGN_RATIONALE.md  images/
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
- E. Hairer, C. Lubich, G. Wanner, "Geometric numerical integration illustrated by the Störmer–Verlet method," *Acta Numerica* 12, 399–450, 2003. doi:10.1017/S0962492902000144
- E. Hairer, C. Lubich, G. Wanner, *Geometric Numerical Integration*, 2nd ed., Springer, 2006.
- H. Yoshida, "Construction of higher order symplectic integrators," *Phys. Lett. A* 150, 262–268, 1990.
- E. Forest, R. D. Ruth, "Fourth-order symplectic integration," *Physica D* 43, 105, 1990.
- M. P. Calvo, J. M. Sanz-Serna, "The development of variable-step symplectic integrators, with application to the two-body problem," *SIAM J. Sci. Comput.* 14, 936, 1993.
- M. H. Lee, M. J. Duncan, H. F. Levison, "Variable timestep integrators for long-term orbital integrations," 1997. arXiv:astro-ph/9703117
- V. R. Pratt, "Top down operator precedence," *Proc. 1st ACM SIGACT-SIGPLAN POPL*, 41–51, 1973. doi:10.1145/512927.512931
- O. Rössler, "An equation for continuous chaos," *Phys. Lett. A* 57(5), 397–398, 1976. doi:10.1016/0375-9601(76)90101-8
- G. H. Golub, C. F. Van Loan, *Matrix Computations*, 4th ed., Johns Hopkins, 2013.
- G. Benettin, L. Galgani, A. Giorgilli, J.-M. Strelcyn, "Lyapunov characteristic exponents for smooth dynamical systems and for Hamiltonian systems; a method for computing all of them. Part 1: Theory," *Meccanica* 15, 9–20, 1980. doi:10.1007/BF02128236. "Part 2: Numerical application," *Meccanica* 15, 21–30, 1980. doi:10.1007/BF02128237
- Ch. Skokos, "The Lyapunov characteristic exponents and their computation," *Lect. Notes Phys.* 790, 63–135, 2010. doi:10.1007/978-3-642-04458-8_2, arXiv:0811.0882
- Ch. Skokos, E. Gerlach, "Numerical integration of variational equations." arXiv:1006.0154
- K. Geist, U. Parlitz, W. Lauterborn, "Comparison of different methods for computing Lyapunov exponents," *Prog. Theor. Phys.* 83(5), 875–893, 1990.
- M. Hénon, "On the numerical computation of Poincaré maps," *Physica D* 5, 412–414, 1982. doi:10.1016/0167-2789(82)90034-3
- M. Hénon, C. Heiles, "The applicability of the third integral of motion: some numerical experiments," *Astron. J.* 69, 73–79, 1964. doi:10.1086/109234
- J. C. Sprott, Lyapunov exponent spectrum software page (Lorenz values). https://sprott.physics.wisc.edu/chaos/lespec.htm
- Brown University APMA 0340, Duffing equation notes (benchmark parameters). https://www.cfm.brown.edu/people/dobrush/am34/Mathematica/ch3/duffing.html
- Microsoft Learn, "/openmp (Enable OpenMP Support)" (MSVC implements OpenMP 2.0). https://learn.microsoft.com/en-us/cpp/build/reference/openmp-enable-openmp-2-0-support
- W. Li, E. Todorov, "Iterative linear quadratic regulator design for nonlinear biological movement systems," *Proc. ICINCO 2004*, 222–229. doi:10.5220/0001143902220229
- Y. Tassa, T. Erez, E. Todorov, "Synthesis and stabilization of complex behaviors through online trajectory optimization," *Proc. IEEE/RSJ IROS 2012*, 4906–4913.
- Y. Tassa, N. Mansard, E. Todorov, "Control-limited differential dynamic programming," *Proc. IEEE ICRA 2014*, 1168–1175. doi:10.1109/ICRA.2014.6907001
- E. Todorov, W. Li, "A generalized iterative LQG method for locally-optimal feedback control of constrained nonlinear stochastic systems," *Proc. American Control Conference 2005*, 300–306.
- D. Q. Mayne, "A second-order gradient method of optimizing non-linear discrete time systems," *Int. J. Control* 3, 85–95, 1966; D. H. Jacobson, D. Q. Mayne, *Differential Dynamic Programming*, American Elsevier, 1970 (background on DDP; not read).
- M. W. Spong, "The swing up control problem for the Acrobot," *IEEE Control Systems* 15(1), 49–55, 1995. doi:10.1109/37.341864 (not read; the acrobot here uses unit parameters)
- J. B. Rawlings, D. Q. Mayne, M. M. Diehl, *Model Predictive Control: Theory, Computation, and Design*, 2nd ed., Nob Hill Publishing, 2022 printing. https://engineering.ucsb.edu/~jbraw/mpc/MPC-book-2nd-edition-4th-printing.pdf
- D. Q. Mayne, J. B. Rawlings, C. V. Rao, P. O. M. Scokaert, "Constrained model predictive control: Stability and optimality," *Automatica* 36(6), 789–814, 2000. doi:10.1016/S0005-1098(99)00214-9 (read through an extracted summary, not page by page)
- L. Ljung, "Asymptotic behavior of the extended Kalman filter as a parameter estimator for linear systems," *IEEE Trans. Automatic Control* 24(1), 36–50, 1979. doi:10.1109/TAC.1979.1101943 (summary of the abstract only)
- B. D. O. Anderson, "Adaptive systems, lack of persistency of excitation and bursting phenomena," *Automatica* 21(3), 247–258, 1985. doi:10.1016/0005-1098(85)90058-5 (summary of the abstract only)
- K. Reif, S. Günther, E. Yaz, R. Unbehauen, "Stochastic stability of the discrete-time extended Kalman filter," *IEEE Trans. Automatic Control* 44(4), 714–728, 1999. doi:10.1109/9.754809 (not read; as described by Rawlings, Mayne & Diehl)
- B. M. Bell, K. Kristensen, "Computing sparse Jacobians and Hessians using algorithmic differentiation," 2021. arXiv:2111.05207 (Algorithm 5 read)
- A. Walther, "Computing sparse Hessians with automatic differentiation," *ACM Trans. Math. Software* 34(1), 1–15, 2008. doi:10.1145/1322436.1322439 (not read; as described by Bell & Kristensen)

## License
MIT. See `LICENSE`.
