# Design Rationale — NDS Engine v0.1.0 to v0.8.0

This document explains why the engine is built the way it is. Sections 1–4 cover v0.1.0; section 5 covers the v0.2.0 additions (symplectic integrators, eigenvalues, stability); section 6 the v0.3.0 model language, runtime dispatch and NDS Studio; and section 7 the v0.4.0 chaos tools (Lyapunov exponents, Poincaré sections, bifurcation sweeps); section 8 the v0.5.0 trajectory optimisation; section 9 the v0.6.0 model-predictive control; section 10 the v0.7.0 online estimation; and section 11 the v0.8.0 speed-up of typed-in models. Sections 5–11 say where their measured values come from. Every equation, constant and number below is taken from a file in this repository or from a run of its own executables. Where a section of the usual design-rationale template has nothing to map to in this codebase, the document says so instead of filling it.

**Scope.** This repository is a header-only C++20 library for integrating $\dot{x} = f(t, x)$, $x \in \mathbb{R}^N$. It has no plant with control inputs, no controller, no observer, no RTL and no fixed-point arithmetic. Those parts of the template are marked *not applicable*.

**How the numbers were produced.** Unless a row says otherwise, measured values come from `nds_tests -s` and `lorenz_and_vanderpol out`, built with the `gcc-release` preset (GCC 13.3, `-O3`) on a cloud Linux container, at v0.1.0 (PR #1). The step-count and f-evaluation numbers are deterministic. Wall times are not, so they are not used here. A few derived values (eigenvalues, stability-region boundaries, step-size statistics read from the CSV output) were computed for this document with NumPy from the repo's own constants and CSV files. Each one is labelled *derived* and shows how it was computed.

---

## 1. System models and governing equations

### 1.1 What the "plant" is here

The benchmark systems live in `include/nds/systems.hpp`. Both are autonomous and unforced:

| Item | Lorenz (`nds::systems::Lorenz`) | Van der Pol (`nds::systems::VanDerPol`) |
|---|---|---|
| State $x$ | $(x, y, z) \in \mathbb{R}^3$, `Vec<T, 3>` | $(x_0, x_1) = (x, \dot{x}) \in \mathbb{R}^2$, `Vec<T, 2>` |
| Input $u$ | none | none |
| Constants | `sigma = 10.0`, `rho = 28.0`, `beta = 8.0 / 3.0` | `mu = 1.0` by default; the benchmark and stiff test use `VanDerPol{500.0}` |
| Initial state (example) | `l0{1.0, 1.0, 1.0}`, $T = 50$ | `v0{2.0, 0.0}`, $T = 3000$ |
| Source | Lorenz (1963) | Van der Pol equation, Strogatz §7.5 |

Governing equations, exactly as written in `operator()`:

$$
\text{Lorenz:}\quad
\dot{x} = \sigma (y - x), \qquad
\dot{y} = x(\rho - z) - y, \qquad
\dot{z} = x y - \beta z
$$

$$
\text{Van der Pol:}\quad
\dot{x}_0 = x_1, \qquad
\dot{x}_1 = \mu (1 - x_0^2)\, x_1 - x_0
$$

Both functors are templates on the scalar type `T`. The same source is evaluated with `double` for integration and with `Dual<double>` for Jacobians (Section 3, ADR-2).

**Not applicable.** There is no input vector $u$ and no output map, so the $B$, $C$, $D$ matrices of a state-space model do not exist in this code. There is no sampling period $T_s$ and no zero-order-hold discretisation ($A_d$, $B_d$).

### 1.2 Linearisation: the Jacobian

The only linearisation the code performs is the Jacobian $J(t, x) = \partial f / \partial x$, computed by `nds::jacobian<N>(f, t, x)` in `autodiff.hpp`. It plays the role of the matrix $A$ in $\dot{\delta x} = J\,\delta x$. The code uses it in one place: the Newton matrix of the implicit solver (Section 2.3). The tests check it against these hand-derived forms (`tests/test_autodiff.cpp`):

$$
J_{\text{Lorenz}} =
\begin{pmatrix}
-\sigma & \sigma & 0 \\
\rho - z & -1 & -x \\
y & x & -\beta
\end{pmatrix},
\qquad
\operatorname{tr} J_{\text{Lorenz}} = -(\sigma + 1 + \beta) = -13.\overline{6}
$$

$$
J_{\text{VdP}} =
\begin{pmatrix}
0 & 1 \\
-2\mu x_0 x_1 - 1 & \mu (1 - x_0^2)
\end{pmatrix}
$$

The Lorenz trace is constant, so phase-space volume contracts at the rate $e^{-13.\overline{6}\,t}$ everywhere. `Lorenz::divergence()` returns this value, and the example prints `trace J(x(T)) = -13.666666666667` at $T = 50$ as a check on the Jacobian.

**Spectra that set the step size** (*derived*, NumPy `eigvals` on the matrices above):

| Point | Eigenvalues of $J$ | Comment |
|---|---|---|
| Lorenz, origin | $-22.83,\ 11.83,\ -2.667$ | saddle |
| Lorenz, $C_\pm = (\pm\sqrt{\beta(\rho-1)}, \pm\sqrt{\beta(\rho-1)}, \rho - 1) = (\pm 8.485, \pm 8.485, 27)$ | $-13.85,\ 0.094 \pm 10.19\,i$ | unstable spiral (complex pair with positive real part) |
| Lorenz, along the DP45 trajectory (`lorenz_dp45.csv`, 5 485 points) | spectral radius: max 24.1, median 15.8 | |
| VdP $\mu = 500$, initial state $(2, 0)$ | $-1499.999,\ -6.667 \times 10^{-4}$ | stiffness ratio $\approx 2.25 \times 10^{6}$ |
| VdP $\mu = 500$, along the Crank–Nicolson trajectory (`vdp_cn.csv`, 4 528 points) | $\max_k \lvert\lambda\rvert$: max 1500.4, median 522 | |

For Van der Pol the fast eigenvalue on the slow branch is roughly $\mu(1 - x_0^2)$, which is $-1500$ at $x_0 = 2$. The slow one is $O(1/\mu)$. That gap is what makes $\mu = 500$ stiff, and it is the reason the explicit solver loses (Section 1.4).

### 1.3 "Discretisation": the one-step maps

The code discretises time with numerical integrators, not with a ZOH model. Applied to the linear test equation $\dot{x} = \lambda x$, each one-step method becomes $x_{n+1} = R(h\lambda)\,x_n$. Applied to $\dot{x} = Jx$ it becomes $x_{n+1} = R(hJ)\,x_n$, so $R(hJ)$ plays the role of $A_d$ (stability functions: Hairer & Wanner II, ch. IV).

| Integrator (`integrators.hpp`) | Stability function $R(z)$ | Real-axis stability interval |
|---|---|---|
| `RK4` | $1 + z + \tfrac{z^2}{2} + \tfrac{z^3}{6} + \tfrac{z^4}{24}$ | $[-2.785, 0]$ (*derived*) |
| `DormandPrince45` (5th-order solution) | $1 + z + \tfrac{z^2}{2} + \tfrac{z^3}{6} + \tfrac{z^4}{24} + \tfrac{z^5}{120} + \tfrac{z^6}{600}$ | $[-3.307, 0]$ (*derived*) |
| `ThetaMethod`, $\theta = 1/2$ (Crank–Nicolson) | $\dfrac{1 + z/2}{1 - z/2}$ | whole left half-plane (A-stable), $R(-\infty) = -1$ |
| `ThetaMethod`, $\theta = 1$ (Backward Euler) | $\dfrac{1}{1 - z}$ | whole left half-plane, $R(-\infty) = 0$ (L-stable) |

*How the DP45 row was derived:* $R(z) = 1 + z\,b^\top (I - zA)^{-1}\mathbf{1}$ was computed from the tableau constants `a21 … a76` in `DormandPrince45`. The polynomial coefficients $b^\top A^{k-1}\mathbf{1}$ come out as $1, 1, \tfrac12, \tfrac16, \tfrac1{24}, \tfrac1{120}, 0.0016667 = \tfrac1{600}, 0$. The interval end points come from scanning $\lvert R(x) \rvert \le 1$ for $x \in [-6, 0]$ in steps of $10^{-4}$.

The general θ-method has $R(z) = \dfrac{1 + (1 - \theta) z}{1 - \theta z}$, so $R(-\infty) = -(1-\theta)/\theta$. Only $\theta = 1$ damps infinitely stiff modes completely. That is the reason `ThetaMethod` exposes both endpoints (ADR-1).

### 1.4 Step-size justification against the spectra

**Lorenz, `RK4(0.01)`.** Along the attractor $h\,\rho(J) \le 0.01 \times 24.1 = 0.24$ (*derived*). That is far inside RK4's stability region (real interval $[-2.785, 0]$; the imaginary-axis bound is about $\lvert y \rvert \le 2.83$, *derived* by evaluating $\lvert R(iy) \rvert$). So $h = 0.01$ is chosen for accuracy, not stability. A cross-check: with `rtol = 1e-8`, `atol = 1e-10`, the adaptive DP45 picks steps between $2.93 \times 10^{-3}$ and $1.83 \times 10^{-2}$ with a mean of $9.1 \times 10^{-3}$ (*derived* from the `h` column of `lorenz_dp45.csv`). The error controller arrives at the same order of magnitude as the fixed step.

The two Lorenz trajectories still separate by more than 1 at $t = 18.37$ (printed by the example). The system is chaotic: the positive eigenvalue at the origin and the unstable spiral at $C_\pm$ amplify the $O(h^4)$ versus $O(\text{tol})$ truncation-error difference. Comparing individual trajectories beyond that time says nothing about solver quality, so the example checks an invariant instead (the constant trace of $J$).

**Van der Pol $\mu = 500$, DP45.** On the slow branch the error per step is small, so step size is set by stability: $h\lvert\lambda_{\text{fast}}\rvert \lesssim 3.3$. With $\lvert\lambda_{\text{fast}}\rvert = 1500$ at $x_0 = 2$, that gives $h \lesssim 2.2 \times 10^{-3}$. The measured mean step is $3000 / 830\,932 = 3.61 \times 10^{-3}$, and $h_{\max} = 6.62 \times 10^{-2}$. These are consistent with the bound, because $\lvert\lambda_{\text{fast}}\rvert \approx \mu(x_0^2 - 1)$ shrinks as $x_0$ moves toward 1. This is a consistency check, not a proof that every step sat on the stability boundary.

**Van der Pol $\mu = 500$, Crank–Nicolson.** No stability limit applies, so the step-doubling controller grows $h$ to $h_{\max} = 29.98$ on the slow manifold and shrinks it to $h_{\min} = 2.61 \times 10^{-5}$ in the relaxation jumps. The median accepted step is $9.1 \times 10^{-5}$ (*derived* from `vdp_cn.csv`). Most steps are spent in the short fast jumps: 3 521 of the 4 527 accepted steps are shorter than $10^{-3}$, while the 187 largest steps cover 90 % of the interval $[0, 3000]$ (*derived*, sorting the `h` column).

---

## 2. Algorithms and parameter choices

**Not applicable:** LQR $Q/R$, PID $K_p, K_i, K_d, N$, observer gains, ADMM $\rho$. The tunable parameters in this code are solver tolerances and step-controller constants, listed below with their identifiers.

### 2.1 Shared options (`types.hpp`, `SolverOptions`)

| Identifier | Default | Role |
|---|---|---|
| `rtol` | `1e-6` | relative tolerance |
| `atol` | `1e-9` | absolute tolerance |
| `h0` | `0.0` | initial step; `0` means automatic (`initial_step`, DOPRI5 `HINIT`) for DP45, and `1e-4` for `ThetaMethod` |
| `h_min` | `1e-14` | abort if $\lvert h \rvert$ falls below it (`success = false`) |
| `h_max` | `+inf` | step cap |
| `max_steps` | `50'000'000` | cap on attempted steps |

Both adaptive solvers use the same weighted RMS norm (`linalg::wrms_norm`), identical to DOPRI5 (`dopri5.f`, lines 451–461, SciPy 1.11.4 source distribution):

$$
\lVert e \rVert = \sqrt{\frac{1}{N} \sum_{i=1}^{N} \left( \frac{e_i}{\texttt{atol} + \texttt{rtol} \cdot \max(\lvert x_{n,i} \rvert, \lvert x_{n+1,i} \rvert)} \right)^2 }
$$

A step is accepted when $\lVert e \rVert \le 1$. The weight per component is $\texttt{atol} + \texttt{rtol}\,\lvert x_i \rvert$: relative control where $\lvert x_i \rvert \gg \texttt{atol}/\texttt{rtol}$, absolute control near zero crossings.

**Tolerances used in the repo, and what they mean:**

| Where | `rtol` / `atol` | Reasoning |
|---|---|---|
| `lorenz_and_vanderpol.cpp`, Lorenz DP45 | `1e-8` / `1e-10` | On the attractor the median magnitudes are $\lvert x \rvert = 7.0$, $\lvert y \rvert = 5.7$, $\lvert z \rvert = 25$ (*derived* from `lorenz_dp45.csv`), so the weight is $O(10^{-7})$ and set almost entirely by `rtol`. `atol` only matters as $x$ or $y$ cross zero, where it holds the weight at $10^{-10}$ instead of letting it go to 0. |
| Example and `test_stiff.cpp`, Van der Pol | `1e-6` / `1e-6` | The weight is $10^{-6}(1 + \lvert x_i \rvert)$. Mixed control: with $\lvert x_0 \rvert \le 2$, the weight never falls below $10^{-6}$ as $x_0$ and $x_1$ pass through zero, which keeps the step-doubling controller from chasing pure relative accuracy on a crossing. |
| `test_convergence.cpp`, θ-method order test | `1e-13` / `1e-13` | Only used by the Newton stopping test (fixed-step run). This makes the Newton iteration error negligible so the measured error is the method's truncation error (code comment: "tight Newton so solver error dominates"). |
| `test_convergence.cpp`, DP45 tolerance sweep | `rtol = atol =` `1e-4 … 1e-10` | Checks tolerance proportionality (Section 4.4). |

### 2.2 Dormand–Prince 5(4) (`DormandPrince45`)

7-stage explicit pair of Dormand & Prince (1980), propagating the 5th-order solution (local extrapolation):

$$
k_1 = f(t_n, x_n),\quad
k_i = f\Big(t_n + c_i h,\; x_n + h \sum_{j<i} a_{ij} k_j\Big),\ i = 2..6,\quad
x_{n+1} = x_n + h \sum_{j} a_{7j} k_j,\quad
k_7 = f(t_n + h, x_{n+1})
$$

$$
\text{err} = h \left( e_1 k_1 + e_3 k_3 + e_4 k_4 + e_5 k_5 + e_6 k_6 + e_7 k_7 \right),\qquad e = b - \hat{b}
$$

with `e1 = 71/57600`, `e3 = -71/16695`, `e4 = 71/1920`, `e5 = -17253/339200`, `e6 = 22/525`, `e7 = -1/40`. Row 7 of $A$ equals $b$ (*derived*: $\sum b = \sum \hat{b} = 1$), so $k_7$ is the derivative at the new point and becomes $k_1$ of the next step (FSAL). An attempted step therefore costs 6 evaluations of $f$.

**PI step-size controller.** This is the Lund-stabilised controller of Gustafsson, Lundh & Söderlind (1988), in the form used by DOPRI5:

$$
\text{fac} = \frac{\lVert \text{err}_n \rVert^{\,0.2 - 0.75\beta}}{\lVert \text{err}_{n-1} \rVert^{\,\beta}},\qquad
h_{\text{new}} = \frac{h}{\operatorname{clamp}\!\big(\text{fac} / \texttt{safe},\; 1/\texttt{fac2},\; 1/\texttt{fac1}\big)}
$$

| Identifier (`DP45Params`) | Value | Matching line in `dopri5.f` (SciPy 1.11.4 sdist) | Meaning |
|---|---|---|---|
| `safe` | `0.9` | `SAFE=0.9D0` (l. 265) | safety factor: the new step is predicted somewhat below the optimum, which lowers the rejection rate |
| `beta` | `0.04` | `BETA=0.04D0` (l. 287) | PI term. The code comment says "DOPRI5 needs a larger BETA than Higham & Hall", and values up to 0.1 make control "more stable" (l. 124–130) |
| `expo1` | `0.2 - 0.75*beta` = 0.17 | `EXPO1=0.2D0-BETA*0.75D0` (l. 381) | integral exponent: $1/5$ for an error estimate that is $O(h^5)$, reduced by $0.75\beta$ to make room for the $\beta$ term |
| `fac1` | `0.2` | `FAC1=0.2D0` (l. 276) | $h_{\text{new}}/h \ge 0.2$ (shrink at most ×5) |
| `fac2` | `10.0` | `FAC2=10.D0` (l. 281) | $h_{\text{new}}/h \le 10$ |
| `facold` initial | `1e-4` | `FACOLD=1.D-4` (l. 380) | stored $\max(\lVert e \rVert, 10^{-4})$ after each accepted step (l. 471) |

Rejection rule: $h_{\text{new}} = h / \min(1/\texttt{fac1},\ \lVert e \rVert^{\text{expo1}}/\texttt{safe})$ (l. 529). After a rejection, the next accepted step may not grow $h$ (l. 525, `if (reject) hnew = dir * min(|hnew|, |h|)`). Rejections before the first accepted step are not counted (l. 531, `if (s.accepted >= 1) ++s.rejected`). The last step uses DOPRI5's look-ahead `t + 1.01*h > t1` (l. 412, `detail::clamp_last`), which avoids leaving a sliver of a step at the end.

**Why PI, not plain I control.** The README cites the Gustafsson–Lundh–Söderlind result. The measurable effect in this repo: at `rtol = 1e-8` on Lorenz, DP45 rejects 35 of 5 518 attempted steps (0.63 %). On Van der Pol $\mu = 500$, where the explicit solver runs at its stability limit, it rejects 141 of 831 075 (0.017 %). The same problems have not been run with `beta = 0` for comparison, so this repo does not show how much of that is due to the PI term.

**Initial step** (`initial_step`) follows DOPRI5's `HINIT` with order 5 line by line (`dopri5.f`, l. 560–620): $h_0 = 0.01\,\lVert x_0 \rVert / \lVert f_0 \rVert$, one explicit Euler step to estimate $\lVert x'' \rVert$, then $h_1 = (0.01 / \max(\lVert f_0 \rVert, \lVert x'' \rVert))^{1/5}$ and $h = \min(100 h_0, h_1, h_{\max})$.

### 2.3 Implicit θ-method with damped Newton (`ThetaMethod`)

$$
x_{n+1} = x_n + h\left[(1 - \theta)\, f(t_n, x_n) + \theta\, f(t_{n+1}, x_{n+1})\right],\qquad \theta \in [\tfrac12, 1]
$$

`check()` rejects $\theta$ outside $[1/2, 1]$. For $\theta < 1/2$ the method is not A-stable, since $\lvert R(-\infty) \rvert = (1-\theta)/\theta > 1$ (Section 1.3). `order()` returns 2 for $\theta = 1/2$ and 1 otherwise.

Each step solves $G(y) = y - x_n - h(1-\theta) f_n - h\theta f(t_{n+1}, y) = 0$:

$$
\big(I - h\theta\, J(t_{n+1}, y_k)\big)\, \Delta_k = -G(y_k),\qquad
y_{k+1} = y_k + \lambda_k \Delta_k
$$

- Predictor: explicit Euler, $y_0 = x_n + h f_n$.
- $J$ is the exact dual-number Jacobian, recomputed at every iteration (full Newton, ADR-3). $M$ is factored by `linalg::lu_factor` (partial pivoting, Golub & Van Loan ch. 3).
- Line search: $\lambda \in \{1, \tfrac12, \tfrac14, \dots\}$ until $\lVert G(y_k + \lambda\Delta_k) \rVert_2 \le (1 - \alpha\lambda)\lVert G(y_k) \rVert_2$ and the norm is finite. This is the Armijo rule for nonlinear equations (Kelley 2003, §1.6 "Global convergence and the Armijo rule").
- Stop when the tolerance-scaled correction $\lVert \lambda\Delta_k \rVert_{\text{wrms}} \le \kappa$, or when $\lVert \lambda\Delta_k \rVert_2 \le 64\,\varepsilon_{\text{mach}}(1 + \lVert y \rVert_2)$ (rounding floor).

| Identifier (`NewtonParams`) | Value | Reasoning |
|---|---|---|
| `kappa` | `1e-2` | The Newton correction is measured in the same weighted norm as the local error, so $\kappa = 10^{-2}$ means the iteration error is at most 1 % of the error the step controller allows. For comparison, SciPy's `Radau` uses `newton_tol = max(10*EPS/rtol, min(0.03, rtol**0.5))` (`scipy/integrate/_ivp/radau.py`, l. 315, SciPy 1.11.4), which is $10^{-3}$ at `rtol = 1e-6`. The value 0.01 is this project's choice, not copied from a reference. |
| `armijo` | `1e-4` | The sufficient-decrease constant. Nocedal & Wright (2006, §3.1) recommend $c_1 = 10^{-4}$ for the Armijo condition. |
| `max_iter` | `12` | With an exact Jacobian, Newton converges quadratically near the root. The measured mean is 2.08 iterations per solve for Crank–Nicolson and 2.00 for Backward Euler on Van der Pol (*derived*: `newton_iters / (3 × steps)` = 29 871 / 14 364 and 363 226 / 181 623, valid because `newton_failures = 0` in both runs). 12 is a generous ceiling. |
| `max_backtrack` | `10` | The smallest damping is $\lambda = 2^{-9} \approx 1.95 \times 10^{-3}$. |

**Step-doubling controller** (adaptive constructor, `ThetaStepParams`). One step of $h$ and two of $h/2$ give $y_h$ and $y_{h/2}$. By Richardson extrapolation the local error of $y_{h/2}$ is $\approx (y_{h/2} - y_h)/(2^p - 1)$ (Hairer, Nørsett & Wanner I, ch. II). The solver keeps $y_{h/2}$ and sets

$$
h_{\text{new}} = h \cdot \operatorname{clamp}\!\left(0.9\,\lVert e \rVert^{-1/(p+1)},\ 0.2,\ 5\right)
$$

| Identifier | Value | Reasoning |
|---|---|---|
| `safe` | `0.9` | same role as in DP45 |
| `fac1` | `0.2` | shrink at most ×5 |
| `fac2` | `5.0` | grow at most ×5. This is a conservative project choice, not taken from a reference. The benchmark shows it does not limit throughput on the slow manifold: $h$ still reaches 29.98. |
| Newton failure | `h *= 0.25` | the step is retried at a quarter of its size and counted as rejected |
| exponent | $-1/(p+1)$ | local error is $O(h^{p+1})$ with $p$ = `order()` |

---

## 3. Architectural Decision Records

### ADR-1: θ-method (Crank–Nicolson + Backward Euler) for stiff problems

**Context.** Van der Pol at $\mu = 500$ has a stiffness ratio of about $2.25 \times 10^6$ (Section 1.2). DP45's real stability interval is $[-3.307, 0]$, so on the slow branch it is capped by stability, not accuracy.

**Alternatives considered.**
1. Explicit only (RK4 / DP45). This is simple, but the benchmark shows DP45 needs 830 932 accepted steps and 4 986 452 f-evaluations.
2. Crank–Nicolson only: order 2 and A-stable, but $R(-\infty) = -1$, so infinitely stiff modes are not damped. They flip sign each step.
3. Higher-order stiff solvers (Radau IIA, BDF, Rosenbrock; Hairer & Wanner II). They are stronger, but each needs much more code (stage systems, order-variable control). That is beyond a v0.1.0.
4. **Chosen:** one θ-method with a shared Newton core. $\theta = 1/2$ gives Crank–Nicolson, $\theta = 1$ gives Backward Euler (L-stable). The cost is one constructor argument.

**Decision and trade-off.** At `rtol = atol = 1e-6`, $T = 3000$ (`lorenz_and_vanderpol`):

| Solver | Accepted | Rejected | f evals | Newton iters | $h_{\min}$ | $h_{\max}$ |
|---|---|---|---|---|---|---|
| Crank–Nicolson | 4 527 | 261 | 59 335 | 29 871 | 2.61e-05 | 29.98 |
| Backward Euler | 60 540 | 1 | 1 003 771 | 363 226 | 1.51e-06 | 3.04 |
| DP45 | 830 932 | 141 | 4 986 452 | – | 1.62e-04 | 6.62e-02 |

Crank–Nicolson takes 184× fewer accepted steps than DP45 (830 932 / 4 527). Backward Euler is L-stable but only first order, so it needs 13.4× more steps than Crank–Nicolson at the same tolerance. The price of Crank–Nicolson's non-L-stability is visible in the linear stiff test: with $h\lambda = -50$, $R_{\text{CN}}(-50) = -24/26 = -0.923$, so local errors in the stiff mode decay by only 7.7 % per step while alternating sign. Backward Euler gives $R_{\text{BE}}(-50) = 1/51 = 0.0196$ (*derived* from the formulas in Section 1.3). Both stay within the test's `5e-3` bound, and both are available so the user can pick.

Step doubling costs 3 implicit solves per attempted step (one of size $h$, two of $h/2$). The design uses it instead of an embedded error estimator because it needs no second set of weights and works unchanged for any $\theta$.

### ADR-2: Dual-number forward-mode AD instead of finite differences

**Context.** Newton needs $J = \partial f/\partial x$ at every iteration. Van der Pol entries reach $\mu(1 - x_0^2) = -1500$ while others are $O(1)$.

**Alternatives considered.**
1. Hand-written Jacobians per system. Exact, but every new system needs a second function that has to be kept consistent with the first.
2. Central differences. The error is $O(\delta^2)$ truncation plus $O(\varepsilon/\delta)$ rounding; the best compromise is $\delta \approx \varepsilon^{1/3}$.
3. **Chosen:** `Dual<T>` with $\varepsilon^2 = 0$, so $\varphi(a + b\varepsilon) = \varphi(a) + \varphi'(a)\, b\,\varepsilon$. Column $j$ of $J$ is one evaluation of `f` at $x + e_j\varepsilon$ (Griewank & Walther 2008, forward mode).

**Decision and trade-off.** Exact to rounding. `test_autodiff.cpp` checks the Lorenz, Van der Pol and a sin/exp/pow map to within `1e-14` (relative or absolute). For the same sin/exp/pow map at $(0.9, 0.4)$, central differences give a best maximum relative error of $2.0 \times 10^{-11}$ at $\delta = \varepsilon^{1/3} = 6.06 \times 10^{-6}$, and $2.0 \times 10^{-7}$ at $\delta = 10^{-9}$ (*derived*, NumPy, same function). There is no step size to tune.

The costs:
- `jacobian<N>` does $N$ sweeps of `f` with `Dual<double>`, each carrying a value and one tangent, so every operation also updates the tangent. The cost ratio against a `double` call has not been benchmarked.
- Systems must be templates on `T`. The `DifferentiableOdeRhs` concept enforces this at compile time, so a non-template right-hand side fails to compile rather than silently falling back to something else.
- `operator<` and `operator>` compare value parts only, and `abs` returns derivative $+d$ at 0, where the true derivative is undefined. Branches inside `f` therefore take the branch of the value, which gives the derivative of the active branch.

For larger $N$, reverse mode or vector-mode duals would be cheaper. With $N \le 3$ in v0.1.0, $N$ forward sweeps cost almost nothing.

### ADR-3: Full Newton with Armijo backtracking instead of simplified Newton

**Context.** The architecture plan listed a simplified-Newton option (reuse $J$ and its LU across iterations). Van der Pol's relaxation jumps change $J$ by orders of magnitude within a few steps.

**Alternatives considered.**
1. Simplified Newton (one $J$ and LU per step or per several steps). This is cheaper per iteration for large $N$, but converges only linearly, and needs convergence-rate monitoring to decide when to refactor (Hairer & Wanner II, ch. IV).
2. Undamped full Newton. Quadratic convergence near the root, but it can diverge from the explicit Euler predictor when $h$ is large.
3. **Chosen:** full Newton (new $J$ and LU every iteration) with Armijo step halving on $\lVert G \rVert_2$, plus non-finite and singular-matrix checks.

**Decision and trade-off.** For $N = 2, 3$, a dense LU is $O(N^3/3)$ flops, a handful of operations, so refactoring every iteration is cheap, and the iteration count stays at about 2 per solve (Section 2.3). Simplified Newton is the better choice once $N$ grows. It is not implemented in v0.1.0.

Failure handling: a singular LU or a non-finite residual exits the loop, `step()` returns `false`, `newton_failures` is incremented, and the adaptive driver retries with $h/4$. In the benchmark runs `newton_failures = 0`, so this path was not exercised there.

### ADR-4: DP45 with FSAL, local extrapolation and the DOPRI5 controller

**Context.** The explicit adaptive solver is the default for non-stiff problems such as Lorenz.

**Alternatives considered.**
1. RK4 with step doubling: 11 f-evaluations per step (4 + 2 × 4 − 1 shared) and only a 4th-order solution.
2. Fehlberg 4(5): propagates the 4th-order result.
3. **Chosen:** Dormand–Prince 5(4) with the constants checked line by line against `dopri5.f` (Section 2.2).

**Decision and trade-off.** FSAL makes an attempted step cost 6 evaluations, not 7. The test `Dormand-Prince adaptive error tracks the tolerance` asserts `f_evals == 2 + 6 * steps` exactly. The benchmark output satisfies it too: $2 + 6 \times 5518 = 33\,110$ for Lorenz and $2 + 6 \times 831\,075 = 4\,986\,452$ for Van der Pol (`summary.csv`, `steps` column). Propagating the 5th-order solution gives measured order 5.16 / 5.09 / 4.92 at fixed $h$ (Section 4.3). The error estimate is then strictly for the embedded 4th-order solution, so it is pessimistic for the solution actually kept. This is the standard trade-off of local extrapolation (Hairer, Nørsett & Wanner I, ch. II).

Not included: dense output (`CONTD5` in `dopri5.f`) and DOPRI5's stiffness detection (`NSTIFF`). Because of the missing dense output, the Lorenz divergence check in the example calls `integrate` once per 0.01 interval instead of interpolating.

### ADR-5: Compile-time state size, header-only templates, no heap in the step loops

**Context.** Every v0.1.0 system has small, fixed $N$, and the inner loop is the per-stage `f` call.

**Alternatives considered.**
1. `std::vector<double>` state with a virtual `ODESolver` base. Runtime $N$ and runtime solver choice, at the cost of a heap allocation per temporary and a virtual call per step.
2. **Chosen:** `State<N> = std::array<double, N>`, `Matrix<N> = std::array<std::array<double, N>, N>`. Solvers are plain classes constrained by the concepts `OdeRhs<F, N>` and `DifferentiableOdeRhs<F, N>`, so `f` can be inlined. The library is an `INTERFACE` CMake target (`add_library(nds INTERFACE)`).

**Decision and trade-off.** All stage vectors (`k1 … k7`, `y`, `err`, `G`, `M`, the LU) are stack arrays, so `step()` and `integrate()` allocate nothing on the heap. The only heap and I/O is the `std::ofstream` in `io::TrajectoryWriter` and `io::SummaryWriter`, outside the solver.

Cost per step:

| Solver | f evals / step | Extra work / step |
|---|---|---|
| `RK4` | 4 | – |
| `DormandPrince45` | 6 (FSAL) | – |
| `ThetaMethod` (adaptive) | 3 solves × (1 + per iteration: 1 + backtracks) | 3 solves × iterations × ($N$ dual sweeps + $O(N^3)$ LU) |

The cost of this choice: $N$ must be a compile-time constant, each new $N$ instantiates new code, and a large $N$ would put large arrays on the stack. A type-erased wrapper is the planned route for runtime selection (for Python bindings later).

---

## 4. Edge cases and verification

All tests are in `tests/` and run with `ctest` (Catch2 v3.7.1 via `FetchContent`). Result at v0.1.0 (PR #1): *All tests passed (83 assertions in 12 test cases)*.

### 4.1 Stiffness instability (explicit solver blow-up or crawl)

- **Failure mode:** an explicit method with $h\lvert\lambda\rvert$ outside its stability interval diverges, or the controller has to shrink $h$ to the stability limit.
- **Resolution:** implicit `ThetaMethod` (ADR-1).
- **Verified by:** `test_stiff.cpp`
  - `Linear stiff problem: implicit methods are stable at large h`: $\dot{y} = -1000(y - \cos t) - \sin t$ with fixed $h = 0.05$ ($h\lambda = -50$, 15× outside DP45's interval). Both $\theta = 1/2$ and $\theta = 1$ stay within `5e-3` of $\cos 5$.
  - `Van der Pol mu = 500: implicit solvers vs DP45` ($T = 1000$): Crank–Nicolson 1 311 accepted, Backward Euler 17 385, DP45 290 332. The test asserts `s_dp.accepted > 10 * s_cn.accepted` (measured ratio 221) and agreement of $x_0(T)$ within 0.05 (1.70691 vs 1.70711).

### 4.2 Non-L-stability of Crank–Nicolson

- **Failure mode:** $R(-\infty) = -1$, so stiff error components alternate in sign and decay slowly ($R(-50) = -0.923$).
- **Resolution:** Backward Euler ($\theta = 1$) is exposed through `BackwardEulerNewton` for problems where that matters.
- **Verified by:** the linear stiff test above passes for both. No test isolates the oscillation itself. That would be a useful addition.

### 4.3 Order of accuracy, and the rounding floor

`test_convergence.cpp` measures $p = \log_2(e(h)/e(h/2))$:

| Test | Problem | Measured orders | Bound asserted |
|---|---|---|---|
| `RK4 is 4th order` | $\ddot{x} = -x$, $T = 10$, $h = 0.2 \dots 0.0125$ | 3.9996, 3.9999, 4.0000, 4.0000 | $4 \pm 0.1$ |
| `Dormand-Prince 5th-order solution is 5th order at fixed step` | $\dot{y} = y\cos t$, $T = 2$, $h = 0.1 \dots 0.0125$ | 5.160, 5.087, 4.924 | $5 \pm 0.2$ |
| `Crank-Nicolson is 2nd order and Backward Euler 1st order` | same, $h = 0.1 \dots 0.00625$ | CN: 2.000 ×4; BE: 1.003, 1.001, 1.000, 1.000 | $2 \pm 0.1$, $1 \pm 0.1$ |

Two edge cases are handled in the test design:
- **Pre-asymptotic range.** The DP45 test starts at $h_0 = 0.1$ because at $h = 0.2$ the observed order is still about 5.3 (code comment).
- **Rounding floor.** The last DP45 ratio (4.924) is measured at an error of $7.86 \times 10^{-14}$, where rounding starts to contribute, which is why the bound is $\pm 0.2$ rather than $\pm 0.1$.

### 4.4 Tolerance proportionality and work accounting

`Dormand-Prince adaptive error tracks the tolerance` ($\ddot{x} = -x$, $T = 20$):

| tol | steps (accepted = attempted here) | f evals | global error |
|---|---|---|---|
| 1e-4 | 33 | 200 | 7.65e-04 |
| 1e-6 | 80 | 482 | 6.48e-06 |
| 1e-8 | 198 | 1190 | 6.21e-08 |
| 1e-10 | 496 | 2978 | 6.15e-10 |

The global error falls by about 100× per 100× in tolerance. The test asserts that the error decreases monotonically, that it stays below `1000 * tol`, and the exact FSAL count `f_evals == 2 + 6 * steps`. Steps grow by about $100^{1/5} = 2.51$ per 100× tighter tolerance, consistent with a 5th-order method (33 → 80 → 198 → 496, ratios 2.42, 2.48, 2.51).

### 4.5 Newton divergence and non-finite values

- **Failure modes:** an overshooting Newton step from a poor predictor; `NaN`/`Inf` from evaluating `f` far from the solution; a singular Newton matrix.
- **Resolution:** Armijo backtracking (`armijo`, `max_backtrack`); `std::isfinite` checks on the trial residual and after each update; `lu.singular` check (exact zero pivot after partial pivoting); a step that fails Newton is retried at $h/4$ and counted in `rejected` and `newton_failures`.
- **Verified by:** `LU solves a pivoting-required system` (zero leading pivot, `test_autodiff.cpp`). The Van der Pol runs complete with `newton_failures = 0`. No test yet forces a Newton failure, so the $h/4$ retry path is covered by code review only.

### 4.6 Landing exactly on $t_1$, and time accumulation

- Fixed-step drivers compute $n = \lceil \lvert t_1 - t_0 \rvert / h - 10^{-12} \rceil$ and use $h = (t_1 - t_0)/n$. The $-10^{-12}$ prevents an extra tiny step when $(t_1 - t_0)/h$ is an integer up to rounding.
- Time is computed as `t0 + (k+1)*h`, and set exactly to `t1` on the last step, so it does not accumulate $n$ rounding errors.
- Adaptive drivers use the 1.01 look-ahead (`detail::clamp_last`) and set `t = t1` on the last step.

### 4.7 Known unguarded case

`wrms_norm` divides by `atol + rtol * max(|y_i|, |z_i|)`. With `atol = 0` and a component that is exactly 0 at both ends, that denominator is 0. The default `atol = 1e-9` and all uses in the repo are positive. This is not guarded in v0.1.0.

### 4.8 Floating-point reproducibility

`cmake/CompilerWarnings.cmake` builds with `/fp:precise` on MSVC. The comment there gives the reason: "/fp:precise keeps convergence-order tests reproducible (no /fp:fast)". On GCC and Clang the flags are `-O3` without `-ffast-math`. The order tests compare errors down to about $10^{-13}$ (Section 4.3), so they depend on floating-point operations not being reordered by the compiler.

### 4.9 Physical sanity checks in the example

`examples/lorenz_and_vanderpol.cpp` prints:
- `trace J(x(T)) = -13.666666666667` against $-(\sigma + 1 + \beta)$ (Jacobian and model consistency).
- The RK4/DP45 Lorenz separation time, 18.37 (expected chaotic divergence, not a defect).

From the CSV output (*derived*, same NumPy script): downward zero crossings of $x_0$ in `vdp_cn.csv` are at $t = 403.67, 1211.30, 2018.93, 2826.57$, so the period is 807.63 (three consecutive differences agree to $6 \times 10^{-4}$). The leading-order relaxation-oscillation estimate $(3 - 2\ln 2)\mu$ gives 806.85 (Strogatz §7.5). The 0.1 % gap is consistent with the estimate being leading-order only.

`python/plot_v010.py out` produces `lorenz_attractor.png` (both Lorenz runs) and `vanderpol.png` (time series, phase portrait, accepted step size $h$ over time for Crank–Nicolson and Backward Euler). The PNGs are not committed (`.gitignore` has `*.png`). Regenerate them with the commands in the README.

---

## 5. v0.2.0 additions

Measured values in this section come from `nds_tests` and `energy_drift out`, built with the same `gcc-release` preset on the same kind of container, at the v0.2 branch head. The approved plan is in the project files (`plans/v0.2.0-plan.md`, decisions V1–V9).

### ADR-6: Gauss–Legendre (implicit) for the double pendulum, Verlet/Forest–Ruth for separable systems
- **Context.** The roadmap asked for Verlet and Ruth-4 on the double pendulum. Explicit Störmer–Verlet needs $H = T(p) + V(q)$ (Hairer, Lubich & Wanner, *Acta Numerica* 2003, §1, §3.2). For the double pendulum $T = \tfrac12 p^\top M(\theta)^{-1} p$ with $M_{12} = m_2\ell_1\ell_2\cos(\theta_1-\theta_2)$, so $H$ is not separable.
- **Decision.** Verlet and Forest–Ruth 4 are benchmarked on Kepler and the simple pendulum. The double pendulum uses `GaussLegendre<1>` (implicit midpoint) and `GaussLegendre<2>`. Both are symplectic for any $H$, since they satisfy $b_i a_{ij} + b_j a_{ji} = b_i b_j$ (checked in `test_symplectic.cpp`).
- **Rejected.** Tao's explicit extended-phase-space method (*Phys. Rev. E* 94, 2016): its error bound is proved for integrable systems only, and the double pendulum is chaotic. A constrained Cartesian formulation would need a constraint solver.
- **Consequence.** One implementation covers both Gauss methods. It reuses the dual-number Jacobian and `linalg::lu_factor` on the $sN \times sN$ stage system. The cost is about 4× RK4 (implicit midpoint) and about 9× RK4 (GL4) in wall time on the double pendulum.

### ADR-7: Fixed step for all symplectic methods
The bounded energy error is a constant-step result (*Acta Numerica* 2003, §4–5). Calvo & Sanz-Serna (1993) and Lee, Duncan & Levison (1997) report that naive variable steps destroy it. So the symplectic integrators take a fixed `h` and use the same grid rule as `RK4`: $n = \lceil |t_1-t_0|/h \rceil$ equal steps that land exactly on $t_1$.

### ADR-8: Newton to round-off in the Gauss methods
`GaussNewtonParams::tol = 1e-14`, relative to $1 + \|x\|_\infty$. Iteration also stops when the update stops shrinking while it is already below $10^{-10}$ (round-off stagnation). The design uses this tolerance because a symplectic method's properties hold for the exact solution of its stage equations. In the double pendulum benchmark, a looser tolerance (1e-8) gave the same maximum energy error, 2.70e-05, over $t \le 1000$. So the tight default costs about 10% more Newton iterations (2 197 704 vs 2 000 000) with no measured gain at this horizon. The tight default stays because longer horizons have not been measured.

### ADR-9: Own Hessenberg + Francis QR instead of a dependency
The library already owns its LU. Eigenvalues of $N \le 10$ Jacobians are cheap, about $10N^3$ operations, and the code is about 240 lines. Eigenvectors are not computed (decision V6). The plan allowed Eigen as a test-only oracle (V7). It was not added: the tests use analytic spectra, companion matrices with known roots and trace/determinant identities, so `nds_tests` keeps Catch2 as its only download.

### ADR-10: Classification tolerance
An eigenvalue counts as having zero real part when $|\mathrm{Re}\,\lambda| \le 10^{-10}\max(1, \|J\|_F)$. On the hanging double pendulum, the computed real parts are at most $5.8\times10^{-15}$ in magnitude against $\|J\|_F \approx 22.1$, so the point is correctly reported as non-hyperbolic. Any truly hyperbolic eigenvalue in the tests is at least $2\times10^{-3}$ (Van der Pol, $\mu = 500$: 0.0020000), which is far above the bound.

A non-hyperbolic point that also has an eigenvalue with $\mathrm{Re}\,\lambda > 0$ is labelled `NonHyperbolicUnstable` ("unstable, non-hyperbolic"), not "inconclusive". One eigenvalue with positive real part already makes the equilibrium unstable, whatever the others are (the linearized instability theorem; e.g. O. Kincl, [lecture notes, Charles University](https://www.karlin.mff.cuni.cz/~prazak/uceni/Odr1/Prednaska/LinNestabilita.pdf)). The double pendulum's $(0,\pi)$ and $(\pi,0)$ equilibria are this case ($\pm 3.7247$, $\pm 3.7247i$). The label "inconclusive" is kept only when no eigenvalue has $\mathrm{Re} > 0$, as at the hanging position. This was found during the MSVC verification run of v0.2.

### 5.1 Edge cases (v0.2)
- **$H_0 = 0$.** The double pendulum start $\theta = (\pi/2, \pi/2)$, $p = 0$ has $H_0 = 0$, so $|H - H_0|/|H_0|$ is undefined. `energy_drift` divides by $E_{\mathrm{ref}} = (m_1+m_2)g\ell_1 + m_2 g \ell_2$ for that system.
- **$N = 1, 2$ in `eigenvalues`.** These are handled without the Francis sweep (`if constexpr`), so no out-of-range indices are instantiated.
- **QR non-convergence.** After 60 sweeps without deflation, `converged = false` and the missing values are NaN, so they cannot be mistaken for eigenvalues. Exceptional shifts every 10 sweeps handle the classic cycling case. The 5 × 5 cyclic permutation test converges.
- **Newton failure in Gauss steps.** `step` returns false, `x` is left untouched, and `integrate` stops with `success = false`. There is no step-size retry, because the step is fixed (ADR-7).
- **Equilibrium search from a bad guess.** Backtracking halves λ up to 30 times. If $\|f\|$ still does not decrease, the result is marked `converged` only if $\|f\|$ is already within $10^3\,$ftol. `analyze_all` drops non-converged starts and merges duplicates closer than 1e-6.


---

## 6. v0.3.0 additions: model language, runtime dispatch and NDS Studio

These follow decisions G1–G8 of the approved plan `plans/gui-equation-studio-plan.md`.

### ADR-11: Own parser and tape instead of ExprTk / muParser / TinyExpr
The implicit solvers and the stability analysis need an exact Jacobian, which this library gets by running the right-hand side with `Dual<double>`. A typed-in model therefore has to be evaluated with both `double` and `Dual<double>`. The model is parsed by a Pratt parser (Pratt, POPL 1973, pp. 41–51, doi:10.1145/512927.512931) and compiled to a flat stack-machine tape, and the evaluator is `template <class T> eval(t, x, dx)`. Forward-mode AD works on any program built from elementary operations, so the tape gives Jacobians exact to rounding with no symbolic algebra. The tape is constant-folded at compile time, and integer powers become repeated multiplication (`PowInt`).

The libraries considered are double-only (muParser, TinyExpr, as far as the plan could check) or not confirmed to work with a custom number type (ExprTk), so they would have forced finite-difference Jacobians.

**Safety.** A model cannot reach files, the system or `eval`. Parser nesting is limited to 200 levels, each expression's evaluation stack to 64 entries, and the number of `let` definitions to 64, so a malformed or hostile model can only produce an error message.

### ADR-12: Runtime dimension by dispatch over N = 1…12
The core stays templated on a compile-time N (ADR D1). `nds::run(model, config)` switches on `model.dim()` and calls the solver instantiated for that N (`RuntimeSystem<N>` wraps the tape). No v0.1/v0.2 header or test changed for this.

The cost is compile time and binary size: 12 dimensions × 8 solvers are instantiated. Models with more than 12 states are rejected with a message. A dynamic-extent core (plan option R2) stays on the list for when it is needed.

### ADR-13: Cost of interpreting the model
Measured on Lorenz, `t ∈ [0, 50]`, rtol 1e-8, atol 1e-10. The figures are the best of 7 runs, with GCC 13.3 `-O3` on the cloud machine (Intel Xeon @ 2.10 GHz). Both versions take the same number of steps:

| Solver | Compiled `systems::Lorenz` | Typed-in model (tape) | Ratio |
|---|---|---|---|
| DP45 (5483 steps) | 0.67 ms | 1.58 ms | 2.4× |
| Crank–Nicolson (74 803 steps) | 41.9 ms | 146.5 ms | 3.5× |

The ratio is larger for Crank–Nicolson because each Newton iteration evaluates the Jacobian through the tape with `Dual` numbers. For interactive use these times are well below a screen refresh. Generating C++ from the model and compiling it would remove this cost, but it needs a compiler at run time and is out of scope.

### ADR-14: Dear ImGui + ImPlot on GLFW / OpenGL 3, off by default
All three libraries are MIT or zlib licensed. They are fetched with `FetchContent` and pinned to Dear ImGui v1.93.1, ImPlot v1.1 and GLFW 3.4. They build with the same compiler and CMake as the library, and the result is a single executable.

`NDS_BUILD_STUDIO` defaults to OFF, so the header-only library and its tests never need GUI dependencies. The `msvc-studio` and `gcc-studio` presets turn it on.

The UI code (`studio.cpp`) is kept separate from the window code (`main.cpp`). That lets `nds_studio_smoke` drive it with no window, using Dear ImGui's null backend.

### ADR-15: Worker thread, cancellation and plot decimation
**Worker thread.** A run executes on a `std::jthread`. Its observer appends every accepted point to a buffer guarded by a mutex, and the GUI thread copies the new points each frame.

**Cancel.** Cancel requests a stop through the thread's `std::stop_token`. The observer then returns false, and `nds::run` unwinds the solver with an internal exception, so the solver loops did not change.

**Decimation.** All points are kept for CSV export. The plots show every k-th point, with k chosen so that at most 100 000 points are drawn per series (G5). ImPlot's README says it handles tens to hundreds of thousands of points without issue.

### ADR-16: When Verlet and Forest–Ruth are offered
Velocity Verlet and Forest–Ruth 4 need a separable system q' = g(p), p' = F(q) (ADR-6). The compiler records which states each equation depends on, following `let` definitions. A model counts as **partitioned** only when all of the following hold:
- it has an even number of states;
- it does not use `t`;
- every equation in the first half depends only on states in the second half, and vice versa.

Only then does the solver list enable those two methods. For a partitioned model that is not Hamiltonian, Verlet is still second order but not symplectic, and the code comment says so.

### 6.1 Edge cases (v0.3)
- **A state with no `init`** starts at 0, and the editor shows a warning.
- **Unknown names, duplicate equations, a parameter that shadows a state, and the reserved names `t` and `pi`** are reported with their line and column. Several errors are reported at once.
- **Non-smooth functions** (`abs`, `sign`, `min`, `max`) take their derivative from the active branch, as in `autodiff.hpp`.
- **Stiff problem on DP45.** After more than 100 000 accepted DP45 steps, the Studio suggests Crank–Nicolson. The threshold comes from the v0.1 Van der Pol measurement (~290 k DP45 steps at μ = 500, §4.1).
- **Solver failure** (step below h_min, step limit, Newton failure) is shown as a message, not a crash.

---

## 7. v0.4.0 additions: Lyapunov exponents, Poincaré sections, bifurcation sweeps

These follow decisions C1–C10 of the approved plan `plans/v0.4.0-plan.md`. Measured values come from `nds_tests`, `nds_run` and `duffing_chaos`, built with the `gcc-release` preset (GCC 13.3, 4-thread cloud container) and, where stated, with MSVC 19.44 on my i7-12700H laptop.

### ADR-17: Discrete QR with modified Gram–Schmidt applied twice
- **Context.** The spectrum needs the growth rates of K deviation vectors, which all collapse onto the most unstable direction unless they are re-orthonormalized (Benettin et al. 1980; Skokos 2010, §6).
- **Decision.** Integrate $w_j' = J(t,x)\,w_j$ alongside the orbit with the existing DP45 (rtol 1e-10, atol 1e-12) or RK4, and every $\tau = 1$ apply modified Gram–Schmidt twice, accumulating $\ln r_{jj}$ (C2, C3, C5). $J w_j$ is one forward-mode `Dual` sweep seeded with $w_j$, so the $N\times N$ Jacobian is never formed and the cost is K extra sweeps per evaluation.
- **Why twice.** One pass of modified Gram–Schmidt loses orthogonality in proportion to the condition number of $W$, and the Lorenz vectors are stretched by $e^{0.9\tau}$ and shrunk by $e^{-14.6\tau}$ between renormalizations. Geist, Parlitz & Lauterborn (1990, §6) found the choice among discrete QR methods not critical for flows and recommend repeated Gram–Schmidt or Householder for strong contraction. Measured: max $|Q^\top Q - I| = 4.4\times10^{-16}$ on Lorenz over $10^4$ renormalizations, so Householder was not needed (the C2 fallback).
- **Rejected.** Continuous QR methods (not recommended for this use by Geist et al. 1990) and finite-difference Jacobians (the library already has exact ones).
- **Error bars.** Batch means over 10 blocks. On Lorenz the result is 0.905778 ± 0.0014 against Sprott's 0.90563, a difference of about 0.1 standard error.

### ADR-18: Hénon's step to locate section crossings
- **Context.** Linear interpolation between two accepted steps is only first-order in the step length, and DP45's dense output would need the quartic interpolant (Shampine 1986) wired through every solver, including the fixed-step symplectic ones.
- **Decision.** Use Hénon's (1982) change of variable $s = g(x)$ and take one Dormand–Prince 5th-order step of size $-g(x_a)$, repeated at most 3 times (C4). It works the same after any solver, because it starts from an accepted state and does not touch the main step sequence.
- **Measured.** On Duffing at $\gamma = 0.30$ against an rtol 1e-13 reference, the velocity error at the crossing is $5.91\times10^{-7}$, $3.23\times10^{-9}$, $2.25\times10^{-11}$ at rtol 1e-6, 1e-8, 1e-10, against $6.66\times10^{-3}$, $8.68\times10^{-4}$, $1.23\times10^{-4}$ for linear interpolation. The Hénon error tracks the tolerance; the linear one is bounded by the step length.
- **Maxima and minima.** $g = f_i$, so $dg/dt = (Jf)_i + \partial f_i/\partial t$. The first term is one dual sweep seeded with $f$; the second is a central difference, used only when the model depends on $t$.

### ADR-19: Deterministic OpenMP sweeps
- **Decision.** "Restart" mode by default (C6): every parameter value starts from the same initial state and writes only to its own output slot, in a `#pragma omp parallel for schedule(dynamic)` loop over a signed `long` index. MSVC supports only OpenMP 2.0 (Microsoft Learn, `/openmp`), which needs a signed loop variable and has no `collapse` or tasks; this loop uses neither. Cancellation and progress are `std::atomic`, and each iteration catches its own exceptions so one failing value cannot terminate the program.
- **Measured.** The output is bit-identical to the serial run on 2 and 4 threads (GCC) and on 2, 4, 8, 16 and 20 threads (MSVC). Speedup on 200 values: 1.99× and 3.98× on GCC; 1.88×, 3.05×, 5.68×, 10.05×, 9.77× on MSVC.
- **"Follow" mode** starts each value from the previous final state, which tracks one attractor through hysteresis but is inherently serial, so it runs on one thread.

### ADR-20: Recompile the typed-in model for every parameter value
The tape folds parameters into constants at compile time (ADR-11), so changing one means recompiling. The plan's threshold for adding parameter slots to the tape was compile cost above about 1 % of the sweep (C7). Measured with `nds_run` on the Duffing model: 6.3 ms of compiling for 200 values against a 14.1 s sweep, about 0.04 %. Recompiling stays.

### ADR-21: Duffing benchmark parameters and the regime check
- **Parameters.** δ = 0.1, α = −1, β = 1, ω = 1.4, γ ∈ [0.30, 0.35], from the Brown APMA 0340 Duffing notes (C8). The values in the older `duffing` preset have no source that could be found, so they are kept as a demo and not used as a benchmark. The regimes on the Brown page have not been cross-checked against a peer-reviewed source; the benchmark checks them internally instead, by comparing two independent indicators.
- **Shared transient.** The strobe samples and the spectrum are computed from the same post-transient state. An earlier version ran them from separate integrations, and the two could land on different coexisting attractors, which showed up as false disagreements. With a transient of 300 periods, $\gamma = 0.338$ had not settled; 1000 periods gives 4 points there, and the dedicated 10 000-point section runs use 3000 periods.
- **Regime check.** A value is periodic when its 200 strobe points, rounded to $10^{-6}$, take at most 50 distinct values. It disagrees with λ₁ when it is periodic with λ₁ > 3 se, or aperiodic with λ₁ < −3 se. GCC: 11 of 1000 disagree; MSVC: 9. In every case on both compilers the value looks aperiodic but has λ₁ < 0, and none has a positive exponent on a periodic orbit. The sum rule $\lambda_1 + \lambda_2 = -\delta$ holds to $1.22\times10^{-11}$ across the sweep.

### ADR-22: Hénon–Heiles preset
Added as a Poincaré demo (C10): $H = \tfrac12(p_x^2+p_y^2) + \tfrac12(x^2+y^2) + x^2y - \tfrac13 y^3$ (Hénon & Heiles 1964), written in partitioned form so Forest–Ruth 4 is available. The initial $p_x$ is computed from $E = 1/8$ in the `init` line. Measured λ₁ over $T = 10^4$: $y_0 = 0.1$ (the default) gives 0.0014 and still decaying (regular); $y_0 = -0.1$ gives 0.0569 and $y_0 = -0.25$ gives 0.063 (chaotic). The Studio screenshot uses $y_0 = -0.1$.

### 7.1 Edge cases (v0.4)
- **Section never crossed.** The run stops at `t_max` (default $10^6$ time units from the start, transient included) and returns the points found so far, possibly none.
- **Grazing crossings.** If $dg/dt = 0$, Hénon's right-hand side is not finite. The iteration then stops and returns the best point so far, and its $|g|$ goes into `max_residual`, which `nds_run` prints, so a poorly located point is visible.
- **Stopped early** (point limit, cancel). The statistics count only the accepted steps up to that point.
- **Strobe period from an expression.** `2*pi/w` is evaluated by compiling a one-line helper model with the same parameters, so any expression the language accepts works.
- **Verlet / Forest–Ruth on an odd dimension** throws in `integrate_n` instead of producing garbage.
- **Kaplan–Yorke dimension** is 0 when λ₁ < 0 and N when every partial sum is non-negative; it is computed only for the full spectrum.

---

## 8. v0.5.0 additions: trajectory optimisation with iLQR

The plan, with sources and the decisions T1–T11, is `plans/v0.5.0-plan.md`. This section records what was built and what was measured.

### ADR-23: iLQR in Tassa's Q-function form, not DDP
Li & Todorov (ICINCO 2004) introduced iLQR with a Riccati-like recursion written for a quadratic cost and no regularisation or line search. The engine uses the Q-function form of Tassa, Erez & Todorov (IROS 2012, Eqs. 5, 10, 11) instead, because it covers general costs, regularisation and control limits in one recursion (T2). The second derivatives of the dynamics are left out (their Eqs. 5c–5e without the tensor terms), which is the Gauss–Newton approximation that defines iLQR; full DDP would need second derivatives of the RK4 map, i.e. nested duals through every step. Tassa's form with μ = 0 and α = 1 was expected to be algebraically equal to Li & Todorov's recursion for their cost, but this was not proved; the LQ test instead checks the implementation against an independent batch solution (one iteration, controls equal to 1e-10).

### ADR-24: Discretise, then differentiate
x_{k+1} = F(x_k, u_k) is one RK4 step with zero-order hold, and A, B are the exact Jacobians of that step from N + M dual sweeps (T3). The optimiser therefore sees a gradient that is exact for the problem it solves (the adjoint gradient matches central differences to 1e-9), and the tests can use tight tolerances. The price is that the plan is optimal for the RK4 model, not for the ODE. The benchmark measures the gap with a DP45 re-simulation: under 10⁻⁶ for the pendulum, 0.08–0.1 rad for the double pendulum and acrobot, whose upright target is unstable. An explicit-Euler model, offered only as `ZohMethod::Euler` for comparison, optimises just as easily but its plan misses by 5.4 rad on the real dynamics.

### ADR-25: Regularisation on V_xx and the line-search constants
μ is added to V′_xx (Tassa 2012, Eq. 10), so it penalises deviation from the current state trajectory rather than control changes, and the "improved" value update keeps the recursion consistent when μ > 0. The schedule constants μ_min = 10⁻⁶ and Δ₀ = 2 are from the paper. The paper gives no values for the acceptance constant or the α schedule; c₁ = 10⁻⁴ (the usual Armijo constant, as for the Newton solver, Nocedal & Wright §3.1) and α halving up to 10 times are this library's choices, as are the stopping tests (relative decrease below 10⁻⁸, or max‖k‖∞ below 10⁻⁸ with μ = 0) and μ_max = 10¹⁰. The initial μ is 0, so linear-quadratic problems take one plain Gauss–Newton step.

### ADR-26: Box-constrained QP for control limits
The step at each time is the box QP of Tassa, Mansard & Todorov (ICRA 2014), solved by projected Newton with an Armijo search (γ = 0.1, from the paper; the backtracking factor 0.6 and the other small tolerances are this project's choices) and warm-started from the previous iteration's step (T5). On the torque-limited pendulum (P2) it converges in 67 iterations; naive clamping in the forward pass stops after 6 accepted iterations at a cost about 2000 times higher (0.185 against 8.7e-5). Tassa et al. attribute this to the clamped step no longer being a descent direction. The rows of K for clamped controls are zero (Tassa 2014; Todorov & Li 2005). The measured consequence is in ADR-27.

### ADR-27: What the feedback gains can and cannot do
The gains K_k make the plan a local feedback law. On the P2 plan they bring an initial offset of 0.05 rad from an end error of 1.92 (open loop) down to 2.3e-4, and a 2 % mass error from 2.21 to 2.1e-2. With 10 % more mass they do not help (3.70 instead of 6.00): the plan uses the full ±2 N·m 60 % of the time and the gains of saturated controls are zero, so no correction is possible there. This is a property of the problem, not a bug, and the README says so. Re-planning from the measured state (MPC, Tassa 2012 §IV) is the fix and is left for a later milestone (T9).

### ADR-28: Swing-up settings
Li & Todorov give the pendulum's parameters and cost but not the horizon, time step or start states. The horizons are therefore this project's choice and were fixed after one exploratory run. With |u| ≤ 2 N·m, T = 4 s ends in a local minimum short of upright (the torque is on its limit 99.8 % of the time), so the limited case uses T = 6 s and the 4 s case is reported as P2s. Whether a 4 s swing-up exists under this limit has not been shown. Ten random initial control sequences for P2 all reached the same cost. The double pendulum and acrobot use unit parameters (Spong's acrobot parameters were not checked), |τ| ≤ 20 N·m and T = 5 s; both converge within 1000 iterations. The acrobot was meant as a best-effort case and it did swing up.

### ADR-29: Controls and costs in the model language (v0.5 PR 2)
The model language gained three statements (plan §7, decision T1): `control u in [lo, hi]`, `cost running = ...` / `cost final = ...`, and `horizon T = .., dt = ..`. Design choices:
- **One tape language for dynamics and costs.** A control is one more tape slot (`Op::Control`), so f(t, x, u), its Jacobians and the costs are all evaluated by the same interpreter with `double`, `Dual<double>` or `Dual<Dual<double>>`. The cost tapes run after the shared `let` block, so costs can reuse helpers. The tape-derived ℓ, ℓ_u, ℓ_uu, φ_x and φ_xx equal the analytic quadratic cost to 1e-14 or better (`test_runtime_opt.cpp`).
- **The final cost may not depend on a control,** directly or through a `let`; this is checked at compile time, since the terminal cost φ(x_K) is evaluated at the final state only and has no control argument.
- **Limits are constant expressions** of the parameters, evaluated once at compile time, and must satisfy lower < upper. A limit that depends on a state would make the box QP's bounds change along the trajectory, which the solver does not support.
- **Controls are zero elsewhere.** The other tabs and `nds_run` without `--ilqr` call `eval(t, x, dx)`, which evaluates with u = 0. A model with controls is never treated as partitioned, so Verlet and FR4 are not offered for it.
- **No time-varying reference in the language.** The cost can use `t`, which covers time-varying targets written as expressions; tabulated references are not supported.

### ADR-30: Run-time (N, M) dispatch, and what it costs to compile
`runtime_opt.hpp` instantiates `ilqr<N, M>` for every N = 1..12 and M = 1..4 (48 instantiations) behind a function-pointer table, the same pattern as `runtime.hpp` (plan §7.2). Compiling that is not free: a translation unit that calls only `optimize()` took 33.6 s with M ≤ 4 against 20.8 s with M ≤ 2 (GCC 13.3, `-O3`, this container), and the test executable grew from 0.71 MB to 1.28 MB. M ≤ 4 (the plan's proposed limit) was kept so that typed-in models with up to four inputs work, although both presets need at most two. Including the header in every translation unit added about 2 s even when unused, so `nds.hpp` does not include it; `nds_run` and the Studio include it explicitly. With everything included, `apps/nds_run/main.cpp` now takes 108 s and `apps/studio/studio.cpp` 115 s to compile here (4 cores). If that becomes a problem, reducing M to 2 is the fallback the plan names.

Typed-in models are interpreted, so the run-time path is slower than the compiled one with the same iterations: about 4.6× for the pendulum (58 ms vs 12.7 ms) and 8× for the double pendulum (1.89 s vs 230 ms), GCC 13.3 on this container. The README lists the runs.

### ADR-31: Default iteration limit of the run-time path
`IlqrOptions::max_iter` stays 200 in the library (decision T7), but `RuntimeOptConfig`, `nds_run --ilqr` and the Studio default to 1000. The typed-in double pendulum needs 341 iterations (as the compiled D1 does), and with 200 it would stop at "max iter" with a cost of 0.0143782 instead of 0.0143748. Problems that converge earlier stop earlier, so the higher limit costs nothing there. This is a change from T7 for the run-time path only.

### 8.1 Edge cases (v0.5)
- **Non-finite rollout.** A forward pass that produces a non-finite state or cost counts as a rejected line-search step. A non-finite *initial* rollout stops the solver at once with that reason.
- **μ above μ_max**, in the backward pass or after a failed line search, stops with `success = false` and the best trajectory so far.
- **Initial controls outside the limits** are projected onto the box before the first rollout.
- **Every control clamped at a time step**: the QP returns immediately and that step's gain is zero.
- **Time-varying systems and costs** get t_k = t₀ + kh; the cost functions also receive the step index k.
- **Symmetric matrices.** Q̃_uu and V_xx are symmetrised after each product to keep rounding asymmetry out of the Cholesky test.

---

## 9. v0.6.0 additions: model-predictive control

The plan, with sources and the decisions MP1–MP11, is `plans/v0.6.0-plan.md`. Measured values are from `mpc_swing_up` (GCC 13.3, `-O3`); the README has the full tables.

### ADR-32: Two horizon modes, and a different cost for the receding one
The v0.5 cost has no running state cost. With a horizon that moves forward every step, nothing in it rewards arriving sooner, and the usual stability conditions exclude it: they ask for ℓ(x, u) ≥ α₁(|x|) (Rawlings, Mayne & Diehl 2022, Assumption 2.14(b)). So `Shrinking` keeps the P2 cost and a fixed end time, for a like-for-like comparison with v0.5, and `Receding` is used with a running state cost and the Riccati terminal cost.

### ADR-33: Warm start with the feedback gains
The plan is unstable open loop near upright (errors grow by a factor of about 23 per second), so the shifted plan is rolled out with its gains, and compared with the plain shift. This turned out to be essential: without it the 10 % heavier pendulum never got up in 20 s, with it it did in 11.1 s. For the nominal plant both work.

### ADR-34: One iteration per step
Tassa et al. (2012, §I) report that a warm-started solve often converges in one step. On these problems 1, 2 and 5 iterations gave the same nominal result, and with a wrong mass more iterations did not help. The default is therefore 1.

### ADR-35: Carrying the regularisation over
With one iteration per solve, a rejected step raises μ and would then be forgotten. `IlqrResult` now returns μ and Δ, and `IlqrOptions::delta_init` accepts Δ. The defaults leave v0.5 unchanged: the `swing_up` output is the same apart from wall times. A step rejected only because the plan is already optimal to rounding (max‖k‖ < 1e-6) resets μ, or it would climb to μ_max while the pendulum stands still. In the benchmark runs that compare the two, switching the carry-over off changed nothing, so it is a safeguard and not a measured improvement.

### ADR-36: Riccati equation by plain iteration
`dare.hpp` repeats the backward Riccati iteration. It converges linearly, in 528 to 771 iterations here, once per controller. Doubling algorithms or the Schur method are faster but need more linear algebra than the library has.

### ADR-37: What the controller does when a solve fails
If iLQR improves nothing, the warm start is applied. If no finite plan exists, the clamped LQR law (or zero) is applied, the step is flagged and the next step starts cold. No benchmark run needed this; the tests force it.

### ADR-38: Plant separate from model
The plant is a different object, integrated with DP45, so parameter errors and the RK4 error of the model are both in the loop. Exact state measurement and zero computation delay are assumed.

### ADR-39: MPC for typed-in models (part 2)
`runtime_mpc.hpp` compiles the model twice: once for the controller and once, with the `--plant` values, for the plant. The planning horizon, step and costs come from the `horizon` and `cost` statements, so the language did not change. `cost final` may use `t`, and in receding mode the end of the horizon moves, so the controller calls `set_end_time` on a cost that has it before every solve. The first control of a plan is limited by the controller's model; the plant then clips it to its own limits, because a weaker real motor saturates whatever the controller believes.

There is no automatic Riccati terminal cost: finding the target equilibrium from an arbitrary cost expression would need extra syntax. The preset has the numbers written in, and a test compares them with `local_lqr`.

The controller reuses the 48 `ilqr<N, M>` instantiations of ADR-30. The controller and the plant simulation around them still took `apps/nds_run/main.cpp` from 135 s to 165 s to compile, and its object file from 5.8 MB to 7.9 MB (GCC 13.3, `-O3`, one run each on this container, so not comparable with the 108 s of ADR-30).

### ADR-40: Studio simulates, then plays back
The whole closed loop is computed on the worker thread and then replayed. Running it against the clock would mix solver speed, frame rate and control rate in one picture and give results that change from run to run. Up to 200 plans are stored per run, to show what the controller intended at the cursor; storing all of them would need 2000 × 501 states for the preset.

### Deviations from the plan
- R changed from 0.01 to 0.5 and the horizon is 5 s, after a sweep on the nominal plant (the plan's starting weights got stuck).
- An 8 s fixed-end-time case was added, because the +10 % case looks unsolvable in 6 s.
- Runs last 20 s instead of 12 s and kicks come at 15 s instead of 9 s, because the heavier pendulum is upright only from 11 s.
- Two runs with parts of the controller switched off were added.
- The closed loop is a second view inside the Optimise tab, not a section below the plan, because both need the space for their plots.

---

## 10. v0.7.0 additions: online estimation

The plan, with sources and the decisions E1–E11, is `plans/v0.7.0-plan.md`. Measured values are from `mpc_adaptive` (GCC 13.3, `-O3`, 20 noise seeds); the README has the full tables.

### ADR-41: Extended Kalman filter on state and parameters
Least squares on the parameters alone needs accelerations, which noise spoils. Moving-horizon estimation would add a second optimisation problem per step. The filter needs one Jacobian of the RK4 map per step, which the library already computes exactly, and gives an uncertainty. One update takes 0.2 µs. Its weakness is that no convergence is guaranteed (Ljung 1979), so the behaviour is measured, not claimed.

### ADR-42: A disturbance is just a parameter
A torque bias enters the model as u + d. There is then one mechanism for masses, biases and anything else the model contains, and the user decides what is unknown. The price is that a wrong choice gives a wrong answer: with a bias present and only the mass estimated (R4), the mass runs to its bound.

### ADR-43: The target control must follow the bias
Balancing against a bias d needs u = −d. If the cost still asks for u = 0, it pulls away from the target even with a perfect estimate. The benchmark therefore moves `u_target` with the estimate, which is the role of the target selector in offset-free MPC (Rawlings, Mayne & Diehl 2022, Eq. 1.45).

### ADR-44: Variance cap, bounds and gate
The mass is invisible while the pendulum balances. With random-walk noise its variance would then grow without limit, so it is capped at the initial value; row and column are scaled together, which keeps the covariance positive semidefinite. The gate on the normalised innovation squared (30) separates kicks from model errors. Without it a 1.5 rad/s kick moves the mass estimate by 0.90 kg, with it by 0.026 kg. The threshold suits up to about 4 sensors; with 12 it would be exceeded by chance in 0.3 % of steps.

### ADR-45: Sensors one at a time, Joseph form
Independent sensor noise allows scalar updates in sequence: no matrix inverse, and any subset of the states can be measured. The Joseph form keeps the covariance symmetric and positive semidefinite by construction.

### ADR-46: Own Gaussian noise
The C++ standard leaves the algorithms of its distributions to the implementation ([rand.dist]), so `std::normal_distribution` may give other numbers with MSVC than with GCC. `NoisySensor` uses `std::mt19937_64` and a written-out Box–Muller transform.

### ADR-47: `set_problem` instead of a new controller
`MpcController` got one function that replaces model, cost and LQR law between steps. The old plan is kept as the warm start and rolled out on the new model. If it is not called, nothing changes: all 57 trajectories of `mpc_swing_up` are identical to those of v0.6. The Riccati equation is solved again only when the mass estimate has moved by 0.01 kg; that takes 18 µs, so doing it every step would also be affordable.

### ADR-48: Typed-in models: a second copy with free parameters
Parameters are folded into constants when a model is compiled, which keeps the tape short but leaves nothing to differentiate. The filter therefore uses a second copy in which the estimated parameters stay variables. They are appended to the controls, so the tape needs no new instruction and models without estimation run the same code as before. The controller's own copy is compiled again with the new values at every step. Measured first, as planned: 12 µs for the pendulum and 21 µs for the double pendulum (medians of 5000), about 1 % of a solve, so no threshold for recompiling is needed.

### ADR-49: One number of parameters for all typed-in models
The filter is a template on the number of parameters. Compiling it for 1 to 4 parameters as well as 12 state and 4 control counts would mean 192 instances. Instead there is one instance per state and control count with 4 slots. Unused slots have zero variance and influence nothing.

### ADR-50: What the filter is told in `nds_run` and Studio
It gets the true sensor noise, because the user has just typed it in, and a model error of 5 % of that noise per √s with a floor of 10⁻⁴. For the pendulum these are the benchmark's values. They are a rule of thumb, not derived; the mean normalised innovation squared that `nds_run` prints shows whether they fit.

### Deviations from the plan
- `--estimate` takes an optional fourth value, the rate of change, and `--measure` also turns on the filter without any estimate, so that filtered control with known parameters can be compared.
- The Riccati equation is solved from scratch, not from the previous P. Its convergence is linear, so a start that is 1 % off saves little.
- Sensor noise is a separate class that the controller callback uses, not an option of `simulate_closed_loop`.
- The planned tuning on the nominal pendulum was not needed: the first settings gave a consistent filter there.
- R6 has 10 % more mass, so that the gate is tested together with a parameter that has something to learn.

---

## 11. v0.8.0 additions: faster typed-in models

The plan, with sources and the decisions F1–F9, is `plans/v0.8.0-plan.md`. This section covers its part 1, which removes unused work. Measured values are from `typed_in_speed` (GCC 13.3, `-O3`, cloud container); the README has the tables.

### ADR-51: One self-contained tape per expression group
Until v0.7 the `let` block was shared: every cost evaluation ran all of it and then the cost's own tape. For the double pendulum that meant six sin/cos calls per evaluation, none of which the cost uses. Now each `let` is compiled into its own piece, and the dynamics, the running cost and the final cost each get a tape made of the pieces they need, directly or through other `let` lines, in the original order. The values cannot change, because the same operations run in the same order. A model with a `let` that nothing uses no longer pays for it.

### ADR-52: Structural zeros of the cost Hessian
`value_grad_hess` needs one nested-dual sweep per pair of variables, (N+M)(N+M+1)/2 in all. `Model::compile` now walks once through the cost's tape with sets of variables in place of numbers and records which pairs an operation combines nonlinearly (Bell & Kristensen, arXiv:2111.05207, Algorithm 5). Pairs that are never combined have a zero second derivative and are skipped. `abs`, `min` and `max` count as linear, because the dual numbers differentiate the active branch.
- The pattern may contain entries that happen to be zero, but never misses one that is not. The tests compare it with the full Hessian for 22 cost expressions that cover every kind of operation.
- **Difference from v0.7.** A full sweep turns 0 · ∞ into NaN where a cost has an infinite derivative, such as `sqrt(x)` at x = 0, and spreads it to other variables' entries. Skipped entries stay 0. The infinite entry itself is unchanged.
- Sets are 64-bit masks, so a model with more than 64 states, controls and free parameters falls back to all pairs. The solvers stop at 12 states anyway.
- Finding the pattern raises the compile time from 12.8 to 14.9 µs for `pendulum_adaptive` and from 27.9 to 32.4 µs for the double pendulum (medians of 5000), far below the plan's limit of 100 µs.

### ADR-53: The solver accepts a finished rollout
The controller simulates two warm starts and keeps the cheaper one; `ilqr` then simulated it once more. It now takes an optional `InitialRollout` with the states and the cost. The caller must have used the same model, cost, step and time, and controls inside the limits; the controller does by construction. Without the argument nothing changes.

### ADR-54: Uninitialised work memory
`std::array<Dual, 64>` sets all its elements to zero, because `Dual` has default member values. The evaluator did that for the stack and the `let` slots on every call, however few are used. `detail::Slots` is raw aligned storage in which a slot is constructed when it is first written. The compiler emits every instruction that reads a slot after one that wrote it, so nothing uninitialised is read. It accepts only trivially copyable and destructible types.

### ADR-55: Bit-identical results as the acceptance test
Every change here only removes work, so any difference in the numbers would be a mistake. `typed_in_speed` prints a hash of all states, controls, costs and iteration counts, and the hashes equal those of v0.7. Speed itself is not an automated test, because it would fail at random on a busy machine.

---

## References

Primary sources checked for this document:
- E. Hairer, G. Wanner, `dopri5.f` (Fortran reference code), as shipped in the SciPy 1.11.4 source distribution, `scipy/integrate/dop/dopri5.f`. Line numbers above refer to that file.
- SciPy 1.11.4, `scipy/integrate/_ivp/radau.py`, line 315 (`newton_tol`).
- J. Nocedal, S. J. Wright, *Numerical Optimization*, 2nd ed., Springer, 2006, §3.1 ($c_1 = 10^{-4}$).

Cited as in the repository README. These were not re-opened for this document, so section numbers are as given there:
- J. R. Dormand, P. J. Prince, "A family of embedded Runge-Kutta formulae," *J. Comput. Appl. Math.* 6(1), 19–26, 1980.
- E. Hairer, S. P. Nørsett, G. Wanner, *Solving Ordinary Differential Equations I: Nonstiff Problems*, 2nd ed., Springer, 1993.
- E. Hairer, G. Wanner, *Solving Ordinary Differential Equations II: Stiff and Differential-Algebraic Problems*, 2nd ed., Springer, 1996.
- K. Gustafsson, M. Lundh, G. Söderlind, "A PI stepsize control for the numerical solution of ordinary differential equations," *BIT* 28, 1988. doi:10.1007/BF01934091
- A. Griewank, A. Walther, *Evaluating Derivatives*, 2nd ed., SIAM, 2008.
- G. H. Golub, C. F. Van Loan, *Matrix Computations*, ch. 3 (cited in `linalg.hpp`).
- E. N. Lorenz, "Deterministic nonperiodic flow," *J. Atmos. Sci.* 20, 130–141, 1963.
- S. H. Strogatz, *Nonlinear Dynamics and Chaos*, 2nd ed., Westview Press, 2015.

Added for v0.2 (checked online for the v0.2 plan; see `plans/v0.2.0-plan.md` for links):
- E. Hairer, C. Lubich, G. Wanner, "Geometric numerical integration illustrated by the Störmer–Verlet method," *Acta Numerica* 12, 399–450, 2003.
- H. Yoshida, "Construction of higher order symplectic integrators," *Phys. Lett. A* 150, 262–268, 1990 (eqs. 2.11, 4.6).
- M. Tao, "Explicit symplectic approximation of nonseparable Hamiltonians," *Phys. Rev. E* 94, 043303, 2016.
- M. P. Calvo, J. M. Sanz-Serna, *SIAM J. Sci. Comput.* 14, 936, 1993; M. H. Lee, M. J. Duncan, H. F. Levison, arXiv:astro-ph/9703117, 1997.
- Stanford CME 335, lecture 5 (QR algorithm cost).

Added here, title confirmed but text not re-read:
- C. T. Kelley, *Solving Nonlinear Equations with Newton's Method*, SIAM, 2003, §1.6 "Global convergence and the Armijo rule".

Added for v0.4 (checked online for the v0.4 plan; see `plans/v0.4.0-plan.md` for links):
- G. Benettin, L. Galgani, A. Giorgilli, J.-M. Strelcyn, *Meccanica* 15, 9–20 and 21–30, 1980. doi:10.1007/BF02128236, doi:10.1007/BF02128237
- Ch. Skokos, "The Lyapunov characteristic exponents and their computation," *Lect. Notes Phys.* 790, 63–135, 2010. arXiv:0811.0882
- K. Geist, U. Parlitz, W. Lauterborn, *Prog. Theor. Phys.* 83(5), 875–893, 1990.
- M. Hénon, "On the numerical computation of Poincaré maps," *Physica D* 5, 412–414, 1982.
- M. Hénon, C. Heiles, *Astron. J.* 69, 73–79, 1964.
- L. F. Shampine, "Some practical Runge–Kutta formulas," *Math. Comp.* 46(173), 135–150, 1986 (as cited in SciPy `rk.py`; not re-read).
- J. C. Sprott, Lyapunov exponent spectrum page; Brown APMA 0340 Duffing notes; Microsoft Learn `/openmp`.

Added for v0.5 (checked online for the v0.5 plan; see `plans/v0.5.0-plan.md` for links and the equations used):
- W. Li, E. Todorov, *Proc. ICINCO 2004*, 222–229. doi:10.5220/0001143902220229
- Y. Tassa, T. Erez, E. Todorov, *Proc. IEEE/RSJ IROS 2012*, 4906–4913.
- Y. Tassa, N. Mansard, E. Todorov, *Proc. IEEE ICRA 2014*, 1168–1175. doi:10.1109/ICRA.2014.6907001
- E. Todorov, W. Li, *Proc. American Control Conference 2005*, 300–306.

Added for v0.6 (checked online for the v0.6 plan; see `plans/v0.6.0-plan.md` for page numbers):
- J. B. Rawlings, D. Q. Mayne, M. M. Diehl, *Model Predictive Control: Theory, Computation, and Design*, 2nd ed., Nob Hill Publishing, 2022 printing.
- D. Q. Mayne, J. B. Rawlings, C. V. Rao, P. O. M. Scokaert, *Automatica* 36(6), 789–814, 2000. doi:10.1016/S0005-1098(99)00214-9 (extracted summary only).

Added for v0.7 (checked online for the v0.7 plan; see `plans/v0.7.0-plan.md` for page numbers and for what was read in full):
- J. B. Rawlings, D. Q. Mayne, M. M. Diehl, as above: Eqs. 1.42–1.45, Lemma 1.8, §4.4.2, Table 4.2.
- L. Ljung, *IEEE Trans. Automatic Control* 24(1), 36–50, 1979. doi:10.1109/TAC.1979.1101943 (summary of the abstract only).
- C++20 working draft, [rand.dist]. https://timsong-cpp.github.io/cppwp/std20/rand.dist

Added for v0.8 (checked online for the v0.8 plan; see `plans/v0.8.0-plan.md`):
- B. M. Bell, K. Kristensen, "Computing sparse Jacobians and Hessians using algorithmic differentiation," 2021. arXiv:2111.05207 (§3.1).
- A. Walther, *ACM Trans. Math. Software* 34(1), 1–15, 2008. doi:10.1145/1322436.1322439 (not read; as described by Bell & Kristensen).
