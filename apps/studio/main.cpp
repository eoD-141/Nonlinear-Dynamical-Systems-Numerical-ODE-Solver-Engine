// SPDX-License-Identifier: MIT
// NDS Studio entry point: GLFW window + OpenGL 3 renderer around studio::draw().
//
// Options (mainly for automated checks):
//   --preset NAME        start with this example model
//   --run                start a run immediately
//   --tab N              show plot tab N (0 time series, 1 phase, 2 step size, 3 stability)
//   --equilibrium        press "Find equilibrium" once at start
//   --screenshot F.ppm   when the run has finished, save the window as a PPM image and exit
//   --size WxH           window size in pixels (default 1440x900)

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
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
    bool run_now = false, eq_now = false;
    int tab = -1, win_w = 1440, win_h = 900;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> std::string { return i + 1 < argc ? argv[++i] : std::string(); };
        if (a == "--preset") preset = next();
        else if (a == "--run") run_now = true;
        else if (a == "--equilibrium") eq_now = true;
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
        app.select_tab = tab;
        int frames_after_done = 0;

        while (!glfwWindowShouldClose(window)) {
            glfwPollEvents();
            if (glfwGetWindowAttrib(window, GLFW_ICONIFIED) != 0) { ImGui_ImplGlfw_Sleep(10); continue; }
            ImGui_ImplOpenGL3_NewFrame();
            ImGui_ImplGlfw_NewFrame();
            ImGui::NewFrame();
            studio::draw(app);
            ImGui::Render();
            int w = 0, h = 0;
            glfwGetFramebufferSize(window, &w, &h);
            glViewport(0, 0, w, h);
            glClearColor(0.1f, 0.1f, 0.12f, 1.0f);
            glClear(GL_COLOR_BUFFER_BIT);
            ImGui_ImplOpenGL3_RenderDrawData(ImGui::GetDrawData());
            if (!shot.empty() && !app.running() && ++frames_after_done > 5) {   // let plots auto-fit first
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
