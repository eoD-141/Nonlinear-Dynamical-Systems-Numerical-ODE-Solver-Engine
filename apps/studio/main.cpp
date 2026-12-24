// SPDX-License-Identifier: MIT
// NDS Studio entry point: GLFW window + OpenGL 3 renderer around studio::draw().
//
// Options (mainly for automated checks):
//   --preset NAME        start with this example model
//   --run                start a run immediately
//   --tab N              show plot tab N (0 time series, 1 phase, 2 step size, 3 stability,
//                        4 Lyapunov, 5 Poincare, 6 bifurcation, 7 optimise)
//   --equilibrium        press "Find equilibrium" once at start
//   --lyapunov | --section | --sweep   start that chaos tool with the preset's settings (v0.4)
//   --optimise           run iLQR on the preset's control/cost/horizon (v0.5)
//   --mpc                simulate the closed loop of the Optimise tab (v0.6);  --plant NAME=VALUE  plant parameter;
//                        --cursor F  playback position 0..1 for --screenshot
//   --sweep-n N          number of parameter values for --sweep;  --lyap1  also lambda_1 per value
//   --rtol R --atol A    solver tolerances
//   --param NAME=VALUE   parameter override (repeatable)
//   --screenshot F.ppm   when the run has finished, save the window as a PPM image and exit
//   --size WxH           window size in pixels (default 1440x900)

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <utility>
#include <vector>

#include "imgui.h"
#include "imgui_impl_glfw.h"
#include "imgui_impl_opengl3.h"
#include "implot.h"
#define GL_SILENCE_DEPRECATION
#include <GLFW/glfw3.h>

#include "studio.hpp"

static void glfw_error(int code, const char* msg) { std::fprintf(stderr, "GLFW error %d: %s\n", code, msg); }

static bool save_ppm(const std::string& path, int w, int h) {
    std::vector<unsigned char> px(static_cast<std::size_t>(w) * static_cast<std::size_t>(h) * 3);
    glPixelStorei(GL_PACK_ALIGNMENT, 1);
    glReadPixels(0, 0, w, h, GL_RGB, GL_UNSIGNED_BYTE, px.data());
    std::ofstream f(path, std::ios::binary);
    if (!f) return false;
    f << "P6\n" << w << ' ' << h << "\n255\n";
    for (int y = h - 1; y >= 0; --y)   // OpenGL rows are bottom-up
        f.write(reinterpret_cast<const char*>(px.data() + static_cast<std::size_t>(y) * static_cast<std::size_t>(w) * 3),
                static_cast<std::streamsize>(w) * 3);
    return static_cast<bool>(f);
}

int main(int argc, char** argv) {
    std::string preset, shot;
    bool run_now = false, eq_now = false, lyap_now = false, sec_now = false, sweep_now = false, lyap1 = false, opt_now = false, mpc_now = false;
    int sweep_n = 0;
    double rtol = 0.0, atol = 0.0, cursor = -1.0;
    std::vector<std::pair<std::string, double>> params, plant;
    int tab = -1, win_w = 1440, win_h = 900;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> std::string { return i + 1 < argc ? argv[++i] : std::string(); };
        if (a == "--preset") preset = next();
        else if (a == "--run") run_now = true;
        else if (a == "--equilibrium") eq_now = true;
        else if (a == "--lyapunov") lyap_now = true;
        else if (a == "--section") sec_now = true;
        else if (a == "--sweep") sweep_now = true;
        else if (a == "--optimise" || a == "--optimize") opt_now = true;
        else if (a == "--mpc") mpc_now = true;
        else if (a == "--cursor") cursor = std::atof(next().c_str());
        else if (a == "--sweep-n") sweep_n = std::atoi(next().c_str());
        else if (a == "--lyap1") lyap1 = true;
        else if (a == "--rtol") rtol = std::atof(next().c_str());
        else if (a == "--atol") atol = std::atof(next().c_str());
        else if (a == "--param" || a == "--plant") {
            const std::string kv = next();
            const auto eq = kv.find('=');
            if (eq != std::string::npos) (a == "--param" ? params : plant).emplace_back(kv.substr(0, eq), std::atof(kv.c_str() + eq + 1));
        }
        else if (a == "--tab") tab = std::atoi(next().c_str());
        else if (a == "--screenshot") shot = next();
        else if (a == "--size") std::sscanf(next().c_str(), "%dx%d", &win_w, &win_h);
        else { std::fprintf(stderr, "unknown option %s\n", a.c_str()); return 2; }
    }

    glfwSetErrorCallback(glfw_error);
    if (!glfwInit()) return 1;
    glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR, 3);
    glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR, 0);
#if defined(__APPLE__)
    glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR, 2);
    glfwWindowHint(GLFW_OPENGL_PROFILE, GLFW_OPENGL_CORE_PROFILE);
    glfwWindowHint(GLFW_OPENGL_FORWARD_COMPAT, GL_TRUE);
    const char* glsl = "#version 150";
#else
    const char* glsl = "#version 130";
#endif
    const float scale = shot.empty() ? ImGui_ImplGlfw_GetContentScaleForMonitor(glfwGetPrimaryMonitor()) : 1.0f;
    GLFWwindow* window = glfwCreateWindow(static_cast<int>(static_cast<float>(win_w) * scale),
                                          static_cast<int>(static_cast<float>(win_h) * scale), "NDS Studio", nullptr, nullptr);
    if (!window) { glfwTerminate(); return 1; }
    glfwMakeContextCurrent(window);
    glfwSwapInterval(1);

    IMGUI_CHECKVERSION();
    ImGui::CreateContext();
    ImPlot::CreateContext();
    ImGuiIO& io = ImGui::GetIO();
    io.ConfigFlags |= ImGuiConfigFlags_NavEnableKeyboard;
    io.IniFilename = nullptr;   // the layout is fixed; nothing to persist
    ImGui::StyleColorsDark();
    ImGui::GetStyle().ScaleAllSizes(scale);
    ImGui::GetStyle().FontScaleDpi = scale;
    ImGui_ImplGlfw_InitForOpenGL(window, true);
    ImGui_ImplOpenGL3_Init(glsl);

    {
        studio::App app;
        if (!preset.empty()) {
            if (const auto* p = nds::expr::find_preset(preset)) app.load_preset(*p);
            else std::fprintf(stderr, "unknown preset %s\n", preset.c_str());
        }
        if (run_now) app.start_run();
        if (eq_now && app.model) app.eq = nds::find_equilibrium(*app.model, app.eq_guess, app.cfg.t0);
        if (!params.empty()) {
            for (const auto& [k, v] : params) app.param_overrides[k] = v;
            app.recompile();
        }
        if (rtol > 0.0) app.cfg.rtol = rtol;
        if (atol > 0.0) app.cfg.atol = atol;
        if (sweep_n > 0) app.bif_n = sweep_n;
        app.bif_lyap1 = lyap1;
        if (lyap_now) app.start_lyapunov();
        else if (sec_now) app.start_section();
        else if (sweep_now) app.start_sweep();
        else if (opt_now) app.start_optimise();
        else if (mpc_now) {
            for (const auto& [k, v] : plant) app.mpc_plant[k] = v;
            app.start_mpc();
            app.select_opt_view = 1;
        }
        app.select_tab = tab;
        int frames_after_done = 0;

        while (!glfwWindowShouldClose(window)) {
            glfwPollEvents();
            if (glfwGetWindowAttrib(window, GLFW_ICONIFIED) != 0) { ImGui_ImplGlfw_Sleep(10); continue; }
            ImGui_ImplOpenGL3_NewFrame();
            ImGui_ImplGlfw_NewFrame();
            ImGui::NewFrame();
            if (cursor >= 0.0 && !shot.empty() && !app.chaos_running()) app.mpc_cursor = static_cast<float>(cursor);
            studio::draw(app);
            ImGui::Render();
            int w = 0, h = 0;
            glfwGetFramebufferSize(window, &w, &h);
            glViewport(0, 0, w, h);
            glClearColor(0.1f, 0.1f, 0.12f, 1.0f);
            glClear(GL_COLOR_BUFFER_BIT);
            ImGui_ImplOpenGL3_RenderDrawData(ImGui::GetDrawData());
            if (!shot.empty() && !app.running() && !app.chaos_running() && ++frames_after_done > 5) {   // let plots auto-fit first
                const bool ok = save_ppm(shot, w, h);
                std::fprintf(stderr, "%s %s\n", ok ? "wrote" : "could not write", shot.c_str());
                break;
            }
            glfwSwapBuffers(window);
        }
    }

    ImGui_ImplOpenGL3_Shutdown();
    ImGui_ImplGlfw_Shutdown();
    ImPlot::DestroyContext();
    ImGui::DestroyContext();
    glfwDestroyWindow(window);
    glfwTerminate();
    return 0;
}
