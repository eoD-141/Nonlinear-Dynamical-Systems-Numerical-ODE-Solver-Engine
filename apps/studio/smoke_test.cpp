// SPDX-License-Identifier: MIT
// Headless smoke test for NDS Studio: drives the real UI code with Dear ImGui's null backend
// (no window, no GPU). For every example model it runs the suggested solver, draws frames on
// every plot tab while the solve runs, and checks the run finished without errors. Also
// exercises the stability tab, CSV export and model save/load.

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
