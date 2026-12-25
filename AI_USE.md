# How AI was used in this project

I directed this project: its code, its documentation and its decisions. I set the requirements and constraints, had the final say on the design, and am responsible for the result.

Claude wrote the code and documentation under my direction and proposed some of the design choices. I made the final call on what went in.

## What I required

My opening brief, given before any code existed, set the scope, the architecture and the main methods:

- **From scratch in C++20.** No external ODE solver libraries such as SciPy, SUNDIALS or Boost.Odeint.
- **Solvers.** Classical RK4, Dormand–Prince 5(4) with FSAL and PI step control, Backward Euler / Crank–Nicolson with damped Newton for stiff systems, and Velocity Verlet / Ruth-4 for Hamiltonian systems.
- **Exact derivatives.** I chose forward-mode dual numbers for the Jacobians, to avoid the truncation error of finite differences.
- **Analysis tools.** Equilibria by Newton with a backtracking line search, classification by eigenvalues, Lyapunov exponents by Benettin's method, Poincaré sections, and bifurcation sweeps parallelised with OpenMP.
- **Trajectory optimisation.** iLQR using the same exact Jacobians, with a swing-up as an example problem.
- **Proof that it works.** Unit tests for convergence order, Jacobian accuracy and equilibrium stability, and the Lorenz, Duffing, Van der Pol and double pendulum systems as benchmarks.

After v0.1.0 I added a requirement that was not in the brief: a desktop GUI where users type in their own equations. That became NDS Studio (v0.3.0).

## How I directed the work

**Code.** I ruled out any code until the planning and architecture were complete, and I approved a written plan before each milestone was built. Every change after the initial commit reached `main` through a pull request that I merged. I had the project built and tested with MSVC on my own PC as well as with GCC, and the README reports where the two differ.

**Documentation.** My brief asked for an engineering README with the mathematical formulations, measured convergence tables and usage examples. I then commissioned the [design rationale](docs/DESIGN_RATIONALE.md) and set its structure: the governing equations, the algorithms with the reasons for their parameters, decision records with the alternatives considered, and the failure cases with the tests that cover them. I required every equation and parameter in it to map to the code, with no generic textbook summaries.

**Decisions.** I decided what was built, in what order, and when to go further:

- **A change to my own brief.** I had asked for Verlet and Ruth-4, with the double pendulum as the energy benchmark. Its kinetic energy depends on the angles, so the explicit forms of those methods do not apply to it. I approved implicit Gauss–Legendre methods for the double pendulum, and Verlet and Forest–Ruth 4 for the Kepler problem and the simple pendulum (ADR-6).
- **Going beyond the brief.** With the original roadmap finished at v0.5.0, I chose to continue with model-predictive control (v0.6.0). I then chose to keep building instead of stopping at a release, which led to online estimation (v0.7.0) and faster typed-in models (v0.8.0).

## Why the design looks the way it does

The design rationale gives the engineering reasons. Three examples:

- The design uses one θ-method for stiff problems because a single Newton core then covers both Crank–Nicolson and Backward Euler (ADR-1).
- The model language has its own parser because typed-in equations must also run on dual numbers to get exact Jacobians (ADR-11).
- Control limits use a box-constrained QP because simply clamping the controls stalled at a cost about 2000 times higher on the torque-limited pendulum (ADR-26).

## How to check the results

The README lists the tests and benchmarks, with the commands to run them and the values they gave. The README and the design rationale also say what has not been tested or explained.
