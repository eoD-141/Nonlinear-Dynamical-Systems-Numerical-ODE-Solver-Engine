// SPDX-License-Identifier: MIT
#pragma once
/// \file studio.hpp
/// NDS Studio: the GUI where a user types an ODE system, picks a solver and sees plots (v0.3;
/// Lyapunov, Poincare and bifurcation tabs v0.4).
/// The UI code here is independent of the window/renderer backend: main.cpp drives it with
/// GLFW + OpenGL 3, and the smoke test drives it with Dear ImGui's null backend.

#include <atomic>
#include <complex>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <vector>

#include "nds/nds.hpp"
#include "nds/runtime_mpc.hpp"
#include "nds/runtime_opt.hpp"

namespace studio {

/// Trajectory shared between the solver thread (writer) and the UI thread (reader).
struct SharedRun {
    std::mutex mtx;
    std::vector<double> t;          ///< appended by the solver thread
    std::vector<double> x;          ///< row-major, dim values per time
    std::atomic<bool> done{false};
    nds::RunResult result;          ///< valid once done
    double wall_ms = 0.0;
};

/// A chaos-tool job (Lyapunov, section or sweep), an iLQR optimisation (v0.5) or a closed-loop MPC
/// simulation (v0.6), on its own worker thread.
enum class ChaosKind { None, Lyapunov, Section, Sweep, Optimise, Mpc };

struct SharedChaos {
    ChaosKind kind = ChaosKind::None;
    std::atomic<bool> done{false};
    std::atomic<bool> cancel{false};
    std::atomic<int> permille{0};                ///< progress 0..1000 (Lyapunov, section, optimise, MPC)
    std::atomic<std::size_t> sweep_done{0};      ///< values finished (sweep)
    std::size_t sweep_total = 0;
    std::optional<nds::RuntimeLyapunov> lyap;    ///< valid once done
    std::optional<nds::RuntimeSectionResult> section;
    std::optional<nds::RuntimeSweepResult> sweep;
    std::optional<nds::RuntimeOptResult> optimise;
    std::optional<nds::RuntimeMpcResult> mpc;
    std::mutex opt_mtx;
    std::vector<double> opt_costs;               ///< J after each iteration, appended by the worker (v0.5)
    std::size_t opt_max_iter = 0;
    double wall_ms = 0.0;
};

struct App {
    // ---- model text and compilation
    std::string source;
    std::string compiled_source;                 ///< source of `model` (to detect edits)
    std::map<std::string, double> param_overrides;
    std::optional<nds::expr::Model> model;
    std::vector<nds::expr::Diagnostic> errors;   ///< from the last compile attempt
    std::vector<double> x0;                      ///< editable initial state
    bool x0_edited = false;
    std::string preset_name;

    // ---- run settings
    nds::RunConfig cfg;
    int solver_index = 1;                        ///< index into nds::solver_table

    // ---- run state
    std::shared_ptr<SharedRun> run;              ///< current or last run
    std::jthread worker;
    std::vector<std::string> run_states;         ///< state names of the model that produced the data
    std::size_t run_dim = 0;
    std::string run_message;                     ///< error / cancel / hint text

    // ---- local copy of the trajectory (UI thread only) and its decimated view
    std::vector<double> t, x;
    std::vector<double> vt, vh;                  ///< decimated t, step size
    std::vector<std::vector<double>> vx;         ///< decimated states
    std::size_t view_count = 0;
    std::vector<bool> show_state;
    int phase_x = 0, phase_y = 1;

    // ---- stability tab
    std::vector<double> eq_guess;
    std::optional<nds::RuntimeEquilibrium> eq;

    // ---- chaos tools (v0.4)
    std::shared_ptr<SharedChaos> chaos;          ///< current or last chaos job
    std::jthread chaos_worker;
    std::vector<std::string> chaos_states;       ///< state names of the model the job used
    std::string chaos_message;
    // Lyapunov settings / result
    bool lyap_full = true;
    nds::chaos::LyapunovOptions lyap_opt;
    std::optional<nds::RuntimeLyapunov> lyap_res;
    // section settings / result
    int sec_kind = 0;                            ///< 0 hyperplane, 1 maxima, 2 minima, 3 stroboscopic
    int sec_var = 0;
    double sec_value = 0.0;
    int sec_dir = 0;                             ///< 0 up, 1 down, 2 both
    std::string sec_period = "2*pi/w";
    nds::chaos::SectionOptions sec_opt = [] { nds::chaos::SectionOptions o; o.max_points = 2000; o.t_max = 1e5; return o; }();
    std::optional<nds::RuntimeSectionResult> sec_res;
    int sec_px = 0, sec_py = 1;
    // bifurcation settings / result
    int bif_param = 0;
    double bif_lo = 0.30, bif_hi = 0.35;
    int bif_n = 200;
    int bif_points = 100;
    double bif_transient = 500.0;
    bool bif_lyap1 = false, bif_follow = false;
    int bif_threads = 0;
    int bif_var = 0;
    std::string bif_param_name;
    std::optional<nds::RuntimeSweepResult> bif_res;
    std::vector<double> bif_px, bif_py, bif_lp, bif_l1;   ///< plotted (decimated) data
    int bif_view_var = -1;

    // ---- trajectory optimisation (v0.5)
    double opt_T = 5.0, opt_dt = 0.01;           ///< reset from the model's horizon on every compile
    int opt_max_iter = 1000;
    bool opt_limits = true, opt_clamp = false, opt_random = false;
    int opt_seed = 1;
    std::optional<nds::RuntimeOptResult> opt_res;
    std::vector<std::string> opt_states, opt_controls;   ///< names of the model the result belongs to
    std::vector<double> opt_lo, opt_hi;                  ///< its control limits
    int opt_px = 0, opt_py = 1;
    float opt_cursor = 1.0f;                     ///< animation position, fraction of the horizon
    bool opt_play = false;

    // ---- closed loop (v0.6): shares T, dt, the limits switch and the phase axes with the optimisation
    double mpc_t1 = 10.0;                        ///< simulated time, reset by load_preset
    int mpc_iters = 1, mpc_replan = 1;
    bool mpc_shrinking = false;
    std::map<std::string, double> mpc_plant;     ///< parameters that differ in the plant
    int mpc_plant_param = 0;                     ///< selection in the "add" list
    bool mpc_kick = false;
    double mpc_kick_t = 5.0, mpc_kick_dx = 0.3;
    int mpc_kick_state = 0;
    // sensors and online estimation (v0.7)
    std::vector<double> mpc_noise;               ///< sensor noise per state; resized to the model by recompile()
    std::vector<char> mpc_measured;              ///< per state
    int mpc_seed = 1;
    std::vector<nds::RuntimeEstimate> mpc_estimate;
    int mpc_est_param = 0;                       ///< selection in the "add" list
    std::optional<nds::RuntimeMpcResult> mpc_res;
    std::vector<double> mpc_true;                ///< the plant's values of the estimated parameters of the result
    std::vector<std::string> mpc_states, mpc_controls;   ///< names of the model the result belongs to
    std::vector<double> mpc_lo, mpc_hi;                  ///< its control limits (empty: none applied)
    float mpc_cursor = 1.0f;                     ///< playback position, fraction of the simulated time
    bool mpc_play = false;
    int select_opt_view = -1;                    ///< set to 0 (plan) or 1 (closed loop) to switch on the next frame

    int select_tab = -1;                         ///< set to 0..7 to switch the plot tab on the next frame

    // ---- files
    std::string model_path = "model.ode";
    std::string csv_path = "trajectory.csv";
    std::string file_message;

    App();
    ~App();

    void load_preset(const nds::expr::Preset& p);
    void recompile();                            ///< compile `source` with the current overrides
    bool start_run();                            ///< false if a run could not be started
    void cancel_run();
    bool running() const;
    void pull_data();                            ///< copy new points from the solver thread
    bool save_model(const std::string& path);
    bool load_model(const std::string& path);
    bool export_csv(const std::string& path);

    // chaos tools
    bool chaos_running() const;
    bool start_lyapunov();
    bool start_section();
    bool start_sweep();
    void cancel_chaos();
    void pull_chaos();                           ///< collect a finished job's result
    nds::RuntimeSection section_spec() const;    ///< from the section settings
    void rebuild_bifurcation_view();
    bool export_section_csv(const std::string& path);
    bool export_sweep_csv(const std::string& path);
    /// Load parameter value p of the last sweep into the editor's overrides and start a run.
    void open_sweep_value(double p);

    // trajectory optimisation (v0.5)
    bool start_optimise();
    bool export_optimise_csv(const std::string& path);   ///< t, states, controls, gains

    // closed loop (v0.6)
    bool start_mpc();
    bool export_mpc_csv(const std::string& path);        ///< t, states, controls, controller statistics
};

/// Draw one frame of the whole UI into the current ImGui context (call between NewFrame and Render).
void draw(App& app);

/// Maximum points per plotted series (full data is kept for CSV export).
inline constexpr std::size_t kMaxPlotPoints = 100'000;

} // namespace studio
