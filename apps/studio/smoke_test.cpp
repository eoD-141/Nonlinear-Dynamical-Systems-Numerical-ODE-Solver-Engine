// SPDX-License-Identifier: MIT
// Headless smoke test for NDS Studio: drives the real UI code with Dear ImGui's null backend
// (no window, no GPU). For every example model it runs the suggested solver, draws frames on
// every plot tab while the solve runs, and checks the run finished without errors. Also
// exercises the stability tab, CSV export and model save/load, and (v0.4) the Lyapunov,
// Poincare and bifurcation tabs including cancel and click-through, (v0.5) the Optimise tab, and (v0.6)
// its closed-loop MPC view.

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <thread>

#include "imgui.h"
#include "imgui_impl_null.h"
#include "implot.h"
#include "studio.hpp"

static int failures = 0;
#define CHECK(cond)                                                                 \
    do {                                                                            \
        if (!(cond)) { std::fprintf(stderr, "FAILED: %s (line %d)\n", #cond, __LINE__); ++failures; } \
    } while (0)

static void frame(studio::App& app) {
    ImGui_ImplNull_NewFrame();
    ImGui::NewFrame();
    studio::draw(app);
    ImGui::Render();
}

int main() {
    IMGUI_CHECKVERSION();
    ImGui::CreateContext();
    ImPlot::CreateContext();
    ImGui::GetIO().IniFilename = nullptr;
    ImGui_ImplNull_Init();
    ImGui::GetIO().DisplaySize = ImVec2(1440, 900);

    {
        studio::App app;
        for (const auto& p : nds::expr::presets) {
            app.load_preset(p);
            CHECK(app.model.has_value());
            if (p.name == "vanderpol") app.cfg.t1 = 600.0;   // keep the test quick
            CHECK(app.start_run());
            int n = 0;
            while (app.running() || n < 4) {
                app.select_tab = n % 4;
                frame(app);
                ++n;
                std::this_thread::sleep_for(std::chrono::milliseconds(2));
            }
            frame(app);
            CHECK(app.run && app.run->result.error.empty());
            CHECK(app.run && app.run->result.stats.success);
            CHECK(!app.t.empty());
            CHECK(app.vt.size() <= studio::kMaxPlotPoints);
            std::printf("%-16.*s %-8.*s points %8zu  plotted %6zu  frames %d  %s\n", static_cast<int>(p.name.size()), p.name.data(),
                        static_cast<int>(p.solver.size()), p.solver.data(), app.t.size(), app.vt.size(), n,
                        app.run_message.empty() ? "" : app.run_message.c_str());
        }

        // cancel a long run
        app.load_preset(*nds::expr::find_preset("lorenz"));
        app.cfg.t1 = 1e6;
        CHECK(app.start_run());
        frame(app);
        app.cancel_run();
        frame(app);
        CHECK(app.run->result.cancelled);

        // stability tab
        app.load_preset(*nds::expr::find_preset("lorenz"));
        app.eq_guess = {8.0, 8.0, 27.0};
        app.eq = nds::find_equilibrium(*app.model, app.eq_guess);
        app.select_tab = 3;
        frame(app);
        frame(app);
        CHECK(app.eq->converged && app.eq->type == nds::EquilibriumType::SaddleFocus);

        // a broken model shows errors and disables Run
        app.source = "x' = y +\n";
        frame(app);
        CHECK(!app.model.has_value());
        CHECK(!app.errors.empty());
        CHECK(!app.start_run());

        // ---- chaos tabs (v0.4)
        auto wait_chaos = [&](int tab) {
            int n = 0;
            while (app.chaos_running() || n < 3) {
                app.select_tab = tab;
                frame(app);
                ++n;
                std::this_thread::sleep_for(std::chrono::milliseconds(2));
            }
            frame(app);
            frame(app);
        };
        // Lyapunov: Lorenz full spectrum
        app.load_preset(*nds::expr::find_preset("lorenz"));
        app.lyap_opt.t_transient = 50.0;
        app.lyap_opt.t_total = 1000.0;
        CHECK(app.start_lyapunov());
        wait_chaos(4);
        CHECK(app.lyap_res && app.lyap_res->error.empty() && app.lyap_res->exponents.size() == 3);
        CHECK(app.lyap_res && std::abs(app.lyap_res->exponents[0] - 0.906) < 0.05);
        if (app.lyap_res) std::printf("lyapunov lorenz: %.4f %.4f %.4f  %s\n", app.lyap_res->exponents[0], app.lyap_res->exponents[1],
                                      app.lyap_res->exponents[2], app.chaos_message.c_str());
        // cancel a long Lyapunov run
        app.lyap_opt.t_total = 1e7;
        CHECK(app.start_lyapunov());
        frame(app);
        app.cancel_chaos();
        frame(app);
        CHECK(app.lyap_res && app.lyap_res->cancelled);
        app.lyap_opt.t_total = 1000.0;

        // Poincare: Lorenz maxima of z (preset default), Duffing stroboscopic, Henon-Heiles with FR4
        CHECK(app.start_section());
        wait_chaos(5);
        CHECK(app.sec_res && app.sec_res->error.empty() && app.sec_res->x.size() == app.sec_opt.max_points);
        app.load_preset(*nds::expr::find_preset("duffing_pd"));
        CHECK(app.sec_kind == 3);
        app.sec_opt.max_points = 300;
        CHECK(app.start_section());
        wait_chaos(5);
        CHECK(app.sec_res && app.sec_res->error.empty() && app.sec_res->x.size() == 300);
        app.load_preset(*nds::expr::find_preset("henon_heiles"));
        for (std::size_t i = 0; i < nds::solver_table.size(); ++i)
            if (nds::solver_table[i].kind == nds::SolverKind::ForestRuth4) app.solver_index = static_cast<int>(i);
        app.cfg.h = 0.01;
        CHECK(app.start_section());
        wait_chaos(5);
        CHECK(app.sec_res && app.sec_res->error.empty() && !app.sec_res->x.empty());
        CHECK(app.export_section_csv((std::filesystem::temp_directory_path() / "nds_section_test.csv").string()));
        if (app.sec_res) std::printf("section henon_heiles (fr4): %zu points  %s\n", app.sec_res->x.size(), app.chaos_message.c_str());

        // Bifurcation: Duffing gamma sweep with lambda_1, then click-through to the editor
        app.load_preset(*nds::expr::find_preset("duffing_pd"));
        app.bif_n = 24;
        app.bif_points = 32;
        app.bif_transient = 300.0;
        app.bif_lyap1 = true;
        app.lyap_opt.t_transient = 50.0;
        app.lyap_opt.t_total = 200.0;
        CHECK(app.start_sweep());
        wait_chaos(6);
        CHECK(app.bif_res && app.bif_res->error.empty() && app.bif_res->result.points.size() == 24);
        CHECK(!app.bif_px.empty() && app.bif_lp.size() == 24);
        CHECK(app.export_sweep_csv((std::filesystem::temp_directory_path() / "nds_sweep_test.csv").string()));
        if (app.bif_res) std::printf("sweep duffing_pd: %zu values, %zu plotted points, %s\n", app.bif_res->result.points.size(),
                                     app.bif_px.size(), app.chaos_message.c_str());
        app.bif_var = 1;
        frame(app);
        CHECK(app.bif_view_var == 1);
        app.open_sweep_value(app.bif_res->result.points[3].p);
        CHECK(app.param_overrides.count("gam") == 1 && app.param_overrides["gam"] == app.bif_res->result.points[3].p);
        while (app.running()) frame(app);
        frame(app);
        CHECK(app.run && app.run->result.error.empty());
        // cancel a sweep
        app.bif_n = 2000;
        app.bif_transient = 5000.0;
        CHECK(app.start_sweep());
        frame(app);
        app.cancel_chaos();
        frame(app);
        CHECK(app.bif_res && app.bif_res->result.cancelled);

        // ---- Optimise tab (v0.5): typed-in torque-limited pendulum, then cancel, export, no-control model
        app.load_preset(*nds::expr::find_preset("pendulum_swingup"));
        CHECK(app.model && app.model->num_controls() == 1);
        CHECK(std::abs(app.opt_T - 6.0) < 1e-12 && std::abs(app.opt_dt - 0.01) < 1e-12);
        CHECK(app.start_optimise());
        wait_chaos(7);
        CHECK(app.opt_res && app.opt_res->error.empty() && app.opt_res->success);
        CHECK(app.opt_res && std::abs(app.opt_res->cost - 8.70265e-05) < 1e-9);
        if (app.opt_res) {
            const auto& r = *app.opt_res;
            const double th = r.x[r.x.size() - 2], w = r.x.back();
            CHECK(std::abs(th - 3.14159265358979) < 0.05 && std::abs(w) < 0.05);
            double umax = 0.0;
            for (double u : r.u) umax = std::max(umax, std::abs(u));
            CHECK(umax <= 2.0 + 1e-12);
            std::printf("optimise pendulum_swingup: %zu iterations, J %.6e, theta(T) %.4f, |u|max %.3f  %s\n", r.iterations, r.cost, th,
                        umax, app.chaos_message.c_str());
        }
        for (int k = 0; k < 4; ++k) { app.opt_play = true; app.select_tab = 7; frame(app); }
        CHECK(app.export_optimise_csv((std::filesystem::temp_directory_path() / "nds_optimise_test.csv").string()));
        app.load_preset(*nds::expr::find_preset("double_pendulum_swingup"));
        app.opt_max_iter = 100000;
        CHECK(app.start_optimise());
        frame(app);
        app.cancel_chaos();
        wait_chaos(7);
        CHECK(app.opt_res && app.opt_res->cancelled);
        app.load_preset(*nds::expr::find_preset("lorenz"));
        CHECK(!app.start_optimise());
        app.select_tab = 7;
        frame(app);
        frame(app);

        // ---- closed loop (v0.6): plant differs from the model, kick, playback, export, bad plant, cancel
        app.load_preset(*nds::expr::find_preset("pendulum_mpc"));
        CHECK(app.select_opt_view == 1);
        CHECK(app.mpc_t1 == 20.0);
        app.mpc_plant["m"] = 1.02;
        app.mpc_kick = true;
        app.mpc_kick_t = 8.0;
        app.mpc_t1 = 10.0;
        CHECK(app.start_mpc());
        wait_chaos(7);
        CHECK(app.mpc_res && app.mpc_res->error.empty() && app.mpc_res->success);
        CHECK(app.mpc_res && app.mpc_res->u.size() == 1000 && !app.mpc_res->plans.empty());
        if (app.mpc_res) {
            const auto& r = *app.mpc_res;
            const double th = r.x[r.x.size() - 2], w = r.x.back();
            CHECK(std::abs(th - 3.14159265358979) < 0.05 && std::abs(w) < 0.1);
            std::printf("mpc pendulum_mpc: theta(T) %.4f  %s\n", th, app.chaos_message.c_str());
        }
        for (int k = 0; k < 4; ++k) { app.mpc_play = true; app.select_tab = 7; frame(app); }
        CHECK(app.export_mpc_csv((std::filesystem::temp_directory_path() / "nds_mpc_test.csv").string()));
        app.mpc_plant["umax"] = -1.0;   // limits the wrong way round
        CHECK(app.start_mpc());
        wait_chaos(7);
        CHECK(app.mpc_res && !app.mpc_res->error.empty());
        app.mpc_plant.erase("umax");
        app.mpc_kick = false;
        app.mpc_t1 = 5000.0;
        CHECK(app.start_mpc());
        frame(app);
        app.cancel_chaos();
        wait_chaos(7);
        CHECK(app.mpc_res && app.mpc_res->cancelled);

        // ---- sensors and estimation (v0.7): preset settings, plots, export, bad settings
        app.load_preset(*nds::expr::find_preset("pendulum_adaptive"));
        CHECK(app.mpc_estimate.size() == 2 && app.mpc_noise.size() == 2 && app.mpc_plant.size() == 2);
        app.mpc_t1 = 8.0;
        app.mpc_kick = true;
        app.mpc_kick_t = 7.0;
        CHECK(app.start_mpc());
        wait_chaos(7);
        CHECK(app.mpc_res && app.mpc_res->success && app.mpc_res->jumps == 1);
        CHECK((app.mpc_true == std::vector<double>{1.1, 0.2}));
        if (app.mpc_res && app.mpc_res->p_est.size() == 1600) {
            const auto& p = app.mpc_res->p_est;
            CHECK(std::abs(p[2 * 500] - 1.1) < 0.02 && std::abs(p[2 * 500 + 1] - 0.2) < 0.03);
        } else CHECK(false);
        std::printf("mpc pendulum_adaptive: %s\n", app.chaos_message.c_str());
        for (int k = 0; k < 3; ++k) { app.select_tab = 7; frame(app); }
        CHECK(app.export_mpc_csv((std::filesystem::temp_directory_path() / "nds_mpc_test.csv").string()));
        app.mpc_measured = {0, 0};
        CHECK(app.start_mpc());
        wait_chaos(7);
        CHECK(app.mpc_res && !app.mpc_res->error.empty());
        app.source = "control u\nx' = u\ncost running = x^2 + u^2\n";   // other states and parameters
        frame(app);
        app.recompile();
        CHECK(app.mpc_estimate.empty() && app.mpc_noise.size() == 1 && app.mpc_measured == std::vector<char>{1});
        frame(app);
        app.load_preset(*nds::expr::find_preset("lorenz"));
        CHECK(app.mpc_plant.empty());
        CHECK(!app.start_mpc());

        // files
        const auto dir = std::filesystem::temp_directory_path();
        app.load_preset(*nds::expr::find_preset("pendulum"));
        CHECK(app.start_run());
        while (app.running()) frame(app);
        frame(app);
        CHECK(app.export_csv((dir / "nds_studio_test.csv").string()));
        CHECK(app.save_model((dir / "nds_studio_test.ode").string()));
        app.source = "x' = 1\n";
        frame(app);
        CHECK(app.load_model((dir / "nds_studio_test.ode").string()));
        CHECK(app.model && app.model->dim() == 2);
    }

    ImGui_ImplNull_Shutdown();
    ImPlot::DestroyContext();
    ImGui::DestroyContext();
    std::printf(failures ? "%d check(s) FAILED\n" : "all studio checks passed\n", failures);
    return failures ? 1 : 0;
}
