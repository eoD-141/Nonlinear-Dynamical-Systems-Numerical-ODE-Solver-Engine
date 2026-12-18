// SPDX-License-Identifier: MIT
#pragma once
/// \file studio.hpp
/// NDS Studio: the GUI where a user types an ODE system, picks a solver and sees plots (v0.3).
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

    int select_tab = -1;                         ///< set to 0..3 to switch the plot tab on the next frame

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
};

/// Draw one frame of the whole UI into the current ImGui context (call between NewFrame and Render).
void draw(App& app);

/// Maximum points per plotted series (full data is kept for CSV export).
inline constexpr std::size_t kMaxPlotPoints = 100'000;

} // namespace studio
