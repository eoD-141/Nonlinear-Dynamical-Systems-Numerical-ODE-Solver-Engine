// SPDX-License-Identifier: MIT
#include "studio.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iomanip>
#include <limits>
#include <sstream>

#include "imgui.h"
#include "implot.h"
#include "misc/cpp/imgui_stdlib.h"

namespace studio {

// ---------------------------------------------------------------------------
// App logic (no drawing)
// ---------------------------------------------------------------------------

App::App() { load_preset(nds::expr::presets[0]); }

App::~App() { cancel_run(); }

void App::load_preset(const nds::expr::Preset& p) {
    source = std::string(p.source);
    preset_name = std::string(p.name);
    param_overrides.clear();
    x0_edited = false;
    if (const auto* s = nds::find_solver(p.solver))
        for (std::size_t i = 0; i < nds::solver_table.size(); ++i)
            if (nds::solver_table[i].kind == s->kind) solver_index = static_cast<int>(i);
    cfg.t0 = 0.0;
    cfg.t1 = p.t1;
    recompile();
}

void App::recompile() {
    compiled_source = source;
    try {
        // drop overrides for parameters that no longer exist
        auto m0 = nds::expr::Model::compile(source);
        for (auto it = param_overrides.begin(); it != param_overrides.end();) {
            const auto& names = m0.param_names();
            if (std::find(names.begin(), names.end(), it->first) == names.end()) it = param_overrides.erase(it);
            else ++it;
        }
        auto m = param_overrides.empty() ? std::move(m0) : nds::expr::Model::compile(source, param_overrides);
        errors = m.warnings();
        const bool same_states = model && model->state_names() == m.state_names();
        if (!x0_edited || !same_states) { x0 = m.initial_state(); x0_edited = false; }
        if (!same_states) { eq_guess = m.initial_state(); eq.reset(); }
        model = std::move(m);
    } catch (const nds::expr::CompileError& e) {
        errors = e.diagnostics;
        model.reset();
    }
}

bool App::running() const { return run && !run->done.load(); }

bool App::start_run() {
    if (running() || !model) return false;
    cfg.solver = nds::solver_table[static_cast<std::size_t>(solver_index)].kind;
    auto r = std::make_shared<SharedRun>();
    run = r;
    run_states = model->state_names();
    run_dim = model->dim();
    run_message.clear();
    t.clear(); x.clear(); vt.clear(); vh.clear(); vx.assign(run_dim, {}); view_count = 0;
    show_state.assign(run_dim, true);
    phase_x = 0;
    phase_y = run_dim > 1 ? 1 : 0;
    const nds::expr::Model m = *model;   // the thread owns its own copy
    const nds::RunConfig c = cfg;
    const std::vector<double> init = x0;
    worker = std::jthread([r, m, c, init](std::stop_token st) {
        const auto t0 = std::chrono::steady_clock::now();
        auto res = nds::run(m, c, init, [&](double tt, const double* xs, std::size_t n) {
            {
                std::lock_guard<std::mutex> lk(r->mtx);
                r->t.push_back(tt);
                r->x.insert(r->x.end(), xs, xs + n);
            }
            return !st.stop_requested();
        });
        r->wall_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        r->result = std::move(res);
        r->done.store(true);
    });
    return true;
}

void App::cancel_run() {
    if (worker.joinable()) {
        worker.request_stop();
        worker.join();
    }
}

void App::pull_data() {
    if (!run) return;
    {
        std::lock_guard<std::mutex> lk(run->mtx);
        if (run->t.size() > t.size()) {
            t.insert(t.end(), run->t.begin() + static_cast<std::ptrdiff_t>(t.size()), run->t.end());
            x.insert(x.end(), run->x.begin() + static_cast<std::ptrdiff_t>(x.size()), run->x.end());
        }
    }
    if (run->done.load() && worker.joinable()) {
        worker.join();
        const auto& res = run->result;
        if (!res.error.empty()) run_message = "Error: " + res.error;
        else if (res.cancelled) run_message = "Cancelled.";
        else if (!res.stats.success) run_message = "The solver stopped early (step size below h_min, step limit, or Newton failure).";
        else if (cfg.solver == nds::SolverKind::DP45 && res.stats.accepted > 100'000)
            run_message = "Hint: DP45 needed over 100 000 steps. If the step size stays tiny while the solution varies slowly, "
                          "the problem is probably stiff: try Crank-Nicolson.";
    }
    // rebuild the decimated view when new points arrived
    if (t.size() != view_count && run_dim > 0) {
        const std::size_t n = t.size();
        const std::size_t k = std::max<std::size_t>(1, (n + kMaxPlotPoints - 1) / kMaxPlotPoints);
        vt.clear(); vh.clear();
        for (auto& v : vx) v.clear();
        for (std::size_t i = 0; i < n; i += k) {
            vt.push_back(t[i]);
            vh.push_back(i > 0 ? std::abs(t[i] - t[i - 1]) : std::numeric_limits<double>::quiet_NaN());
            for (std::size_t j = 0; j < run_dim; ++j) vx[j].push_back(x[i * run_dim + j]);
        }
        view_count = n;
    }
}

bool App::save_model(const std::string& path) {
    std::ofstream f(path);
    if (!f) { file_message = "Cannot write " + path; return false; }
    f << source;
    file_message = "Saved " + path;
    return true;
}

bool App::load_model(const std::string& path) {
    std::ifstream f(path);
    if (!f) { file_message = "Cannot open " + path; return false; }
    std::stringstream ss;
    ss << f.rdbuf();
    source = ss.str();
    preset_name.clear();
    param_overrides.clear();
    x0_edited = false;
    recompile();
    file_message = "Loaded " + path;
    return true;
}

bool App::export_csv(const std::string& path) {
    if (t.empty()) { file_message = "Nothing to export yet"; return false; }
    std::ofstream f(path);
    if (!f) { file_message = "Cannot write " + path; return false; }
    f << std::setprecision(std::numeric_limits<double>::max_digits10);
    f << "# nds_studio solver=" << nds::solver_info(cfg.solver).key << '\n' << 't';
    for (const auto& s : run_states) f << ',' << s;
    f << ",h\n";
    for (std::size_t i = 0; i < t.size(); ++i) {
        f << t[i];
        for (std::size_t j = 0; j < run_dim; ++j) f << ',' << x[i * run_dim + j];
        f << ',' << (i ? t[i] - t[i - 1] : 0.0) << '\n';
    }
    file_message = "Wrote " + std::to_string(t.size()) + " rows to " + path;
    return true;
}

// ---------------------------------------------------------------------------
// Drawing
// ---------------------------------------------------------------------------

namespace {

void help_marker(const char* text) {
    ImGui::SameLine();
    ImGui::TextDisabled("(?)");
    if (ImGui::BeginItemTooltip()) {
        ImGui::PushTextWrapPos(ImGui::GetFontSize() * 30.0f);
        ImGui::TextUnformatted(text);
        ImGui::PopTextWrapPos();
        ImGui::EndTooltip();
    }
}

void draw_model_panel(App& a) {
    ImGui::SeparatorText("Model");
    ImGui::SetNextItemWidth(-FLT_MIN);
    const std::string current = a.preset_name.empty() ? std::string("(custom)") : a.preset_name;
    if (ImGui::BeginCombo("##preset", ("Example: " + current).c_str())) {
        for (const auto& p : nds::expr::presets)
            if (ImGui::Selectable(std::string(p.title).c_str(), a.preset_name == p.name)) a.load_preset(p);
        ImGui::EndCombo();
    }
    const float h = ImGui::GetTextLineHeight() * 14.0f;
    if (ImGui::InputTextMultiline("##source", &a.source, ImVec2(-FLT_MIN, h), ImGuiInputTextFlags_AllowTabInput)) {
        a.preset_name.clear();
    }
    if (a.source != a.compiled_source) a.recompile();
    help_marker("One statement per line:\n  param a = 1, b = 2\n  let r = x*y\n  x' = a*(y - x)\n  init x = 1\n"
                "Functions: sin cos tan exp log sqrt abs tanh sinh cosh asin acos atan sign atan2 min max pow.\n"
                "Use t for time and pi for 3.14159...; ^ or ** for powers.");

    if (a.model) {
        ImGui::TextColored(ImVec4(0.45f, 0.8f, 0.45f, 1), "OK: %zu states, %zu parameters%s%s", a.model->dim(),
                           a.model->param_names().size(), a.model->depends_on_time() ? ", time-dependent" : "",
                           a.model->partitioned() ? ", partitioned (Verlet/FR4 usable)" : "");
    }
    for (const auto& d : a.errors) {
        const ImVec4 col = d.warning ? ImVec4(0.95f, 0.75f, 0.3f, 1) : ImVec4(1.0f, 0.4f, 0.4f, 1);
        ImGui::PushStyleColor(ImGuiCol_Text, col);
        ImGui::TextWrapped("%s line %d, col %d: %s", d.warning ? "warning:" : "error:", d.pos.line, d.pos.col, d.message.c_str());
        ImGui::PopStyleColor();
    }

    if (a.model && !a.model->param_names().empty() && ImGui::TreeNodeEx("Parameters", ImGuiTreeNodeFlags_DefaultOpen)) {
        bool changed = false;
        for (std::size_t i = 0; i < a.model->param_names().size(); ++i) {
            const auto& name = a.model->param_names()[i];
            double v = a.model->param_values()[i];
            ImGui::SetNextItemWidth(140);
            if (ImGui::InputDouble(name.c_str(), &v, 0, 0, "%.6g", ImGuiInputTextFlags_EnterReturnsTrue)) {
                a.param_overrides[name] = v;
                changed = true;
            }
        }
        if (!a.param_overrides.empty() && ImGui::SmallButton("Reset parameters")) { a.param_overrides.clear(); changed = true; }
        if (changed) a.recompile();
        ImGui::TreePop();
    }
    if (a.model && ImGui::TreeNodeEx("Initial values", ImGuiTreeNodeFlags_DefaultOpen)) {
        for (std::size_t i = 0; i < a.x0.size(); ++i) {
            ImGui::SetNextItemWidth(140);
            if (ImGui::InputDouble(a.model->state_names()[i].c_str(), &a.x0[i], 0, 0, "%.6g")) a.x0_edited = true;
        }
        if (a.x0_edited && ImGui::SmallButton("Reset to model values")) { a.x0 = a.model->initial_state(); a.x0_edited = false; }
        ImGui::TreePop();
    }
}

void draw_run_panel(App& a) {
    ImGui::SeparatorText("Solver");
    const auto& cur = nds::solver_table[static_cast<std::size_t>(a.solver_index)];
    ImGui::SetNextItemWidth(-FLT_MIN);
    if (ImGui::BeginCombo("##solver", std::string(cur.label).c_str())) {
        for (std::size_t i = 0; i < nds::solver_table.size(); ++i) {
            const auto& s = nds::solver_table[i];
            const bool usable = !s.needs_partitioned || (a.model && a.model->partitioned());
            ImGui::BeginDisabled(!usable);
            if (ImGui::Selectable(std::string(s.label).c_str(), a.solver_index == static_cast<int>(i))) a.solver_index = static_cast<int>(i);
            ImGui::EndDisabled();
        }
        ImGui::EndCombo();
    }
    ImGui::SetNextItemWidth(120); ImGui::InputDouble("t0", &a.cfg.t0, 0, 0, "%.6g"); ImGui::SameLine();
    ImGui::SetNextItemWidth(120); ImGui::InputDouble("t1", &a.cfg.t1, 0, 0, "%.6g");
    if (cur.adaptive) {
        ImGui::SetNextItemWidth(120); ImGui::InputDouble("rtol", &a.cfg.rtol, 0, 0, "%.1e"); ImGui::SameLine();
        ImGui::SetNextItemWidth(120); ImGui::InputDouble("atol", &a.cfg.atol, 0, 0, "%.1e");
    } else {
        ImGui::SetNextItemWidth(120); ImGui::InputDouble("step h", &a.cfg.h, 0, 0, "%.3g");
    }

    const bool busy = a.running();
    ImGui::BeginDisabled(busy || !a.model);
    if (ImGui::Button("Run", ImVec2(120, 0))) a.start_run();
    ImGui::EndDisabled();
    ImGui::SameLine();
    ImGui::BeginDisabled(!busy);
    if (ImGui::Button("Cancel", ImVec2(120, 0))) a.cancel_run();
    ImGui::EndDisabled();
    if (busy) {
        const double tl = a.t.empty() ? a.cfg.t0 : a.t.back();
        const float frac = static_cast<float>(std::clamp((tl - a.cfg.t0) / (a.cfg.t1 - a.cfg.t0), 0.0, 1.0));
        ImGui::ProgressBar(frac, ImVec2(-FLT_MIN, 0), ("t = " + std::to_string(tl)).c_str());
    }
    if (!a.run_message.empty()) ImGui::TextWrapped("%s", a.run_message.c_str());

    if (a.run && a.run->done.load() && a.run->result.error.empty()) {
        const auto& s = a.run->result.stats;
        if (ImGui::BeginTable("stats", 2, ImGuiTableFlags_BordersInnerH | ImGuiTableFlags_SizingFixedFit)) {
            auto row = [](const char* k, const std::string& v) {
                ImGui::TableNextRow();
                ImGui::TableNextColumn(); ImGui::TextUnformatted(k);
                ImGui::TableNextColumn(); ImGui::TextUnformatted(v.c_str());
            };
            char buf[64];
            row("status", s.success ? "ok" : "stopped early");
            row("accepted / rejected", std::to_string(s.accepted) + " / " + std::to_string(s.rejected));
            row("f evaluations", std::to_string(s.f_evals));
            if (s.jac_evals) row("Jacobians / Newton", std::to_string(s.jac_evals) + " / " + std::to_string(s.newton_iters));
            std::snprintf(buf, sizeof buf, "%.3g ... %.3g", s.h_min_used, s.h_max_used);
            row("step size range", buf);
            std::snprintf(buf, sizeof buf, "%.1f ms", a.run->wall_ms);
            row("wall time", buf);
            row("points stored", std::to_string(a.t.size()));
            ImGui::EndTable();
        }
    }
}

void draw_files_panel(App& a) {
    ImGui::SeparatorText("Files");
    ImGui::SetNextItemWidth(200); ImGui::InputText("##modelpath", &a.model_path); ImGui::SameLine();
    if (ImGui::Button("Save model")) a.save_model(a.model_path);
    ImGui::SameLine();
    if (ImGui::Button("Load model")) a.load_model(a.model_path);
    ImGui::SetNextItemWidth(200); ImGui::InputText("##csvpath", &a.csv_path); ImGui::SameLine();
    ImGui::BeginDisabled(a.t.empty() || a.running());
    if (ImGui::Button("Export CSV")) a.export_csv(a.csv_path);
    ImGui::EndDisabled();
    if (!a.file_message.empty()) ImGui::TextWrapped("%s", a.file_message.c_str());
}

void plot_states_vs_t(App& a) {
    for (std::size_t j = 0; j < a.run_dim; ++j) {
        bool v = a.show_state[j];
        if (ImGui::Checkbox(a.run_states[j].c_str(), &v)) a.show_state[j] = v;
        ImGui::SameLine();
    }
    ImGui::NewLine();
    if (ImPlot::BeginPlot("##timeseries", ImVec2(-1, -1))) {
        ImPlot::SetupAxes("t", nullptr, ImPlotAxisFlags_AutoFit, ImPlotAxisFlags_AutoFit);
        for (std::size_t j = 0; j < a.run_dim; ++j)
            if (a.show_state[j]) ImPlot::PlotLine(a.run_states[j].c_str(), a.vt.data(), a.vx[j].data(), static_cast<int>(a.vt.size()));
        ImPlot::EndPlot();
    }
}

void plot_phase(App& a) {
    auto axis_combo = [&](const char* label, int& idx) {
        ImGui::SetNextItemWidth(120);
        if (ImGui::BeginCombo(label, a.run_states[static_cast<std::size_t>(idx)].c_str())) {
            for (std::size_t j = 0; j < a.run_dim; ++j)
                if (ImGui::Selectable(a.run_states[j].c_str(), idx == static_cast<int>(j))) idx = static_cast<int>(j);
            ImGui::EndCombo();
        }
    };
    axis_combo("horizontal", a.phase_x);
    ImGui::SameLine();
    axis_combo("vertical", a.phase_y);
    const auto& xs = a.vx[static_cast<std::size_t>(a.phase_x)];
    const auto& ys = a.vx[static_cast<std::size_t>(a.phase_y)];
    if (ImPlot::BeginPlot("##phase", ImVec2(-1, -1))) {
        ImPlot::SetupAxes(a.run_states[static_cast<std::size_t>(a.phase_x)].c_str(),
                          a.run_states[static_cast<std::size_t>(a.phase_y)].c_str(), ImPlotAxisFlags_AutoFit, ImPlotAxisFlags_AutoFit);
        ImPlot::PlotLine("trajectory", xs.data(), ys.data(), static_cast<int>(xs.size()));
        if (!xs.empty()) {
            ImPlot::PlotScatter("start", xs.data(), ys.data(), 1, {ImPlotProp_Marker, ImPlotMarker_Circle});
            ImPlot::PlotScatter("end", &xs.back(), &ys.back(), 1, {ImPlotProp_Marker, ImPlotMarker_Square});
        }
        ImPlot::EndPlot();
    }
}

void plot_step_size(App& a) {
    if (ImPlot::BeginPlot("##steps", ImVec2(-1, -1))) {
        ImPlot::SetupAxes("t", "accepted step size h", ImPlotAxisFlags_AutoFit, ImPlotAxisFlags_AutoFit);
        ImPlot::SetupAxisScale(ImAxis_Y1, ImPlotScale_Log10);
        ImPlot::PlotLine("h", a.vt.data(), a.vh.data(), static_cast<int>(a.vt.size()), {ImPlotProp_Flags, ImPlotLineFlags_SkipNaN});
        ImPlot::EndPlot();
    }
}

void draw_stability(App& a) {
    if (!a.model) { ImGui::TextUnformatted("Fix the model first."); return; }
    ImGui::TextWrapped("Newton's method looks for an equilibrium f(x*) = 0 near the guess, then classifies it from the "
                       "eigenvalues of the exact Jacobian there.");
    if (a.eq_guess.size() != a.model->dim()) a.eq_guess = a.x0;
    for (std::size_t i = 0; i < a.eq_guess.size(); ++i) {
        ImGui::SetNextItemWidth(140);
        ImGui::InputDouble((a.model->state_names()[i] + "##guess").c_str(), &a.eq_guess[i], 0, 0, "%.6g");
    }
    if (ImGui::Button("Find equilibrium")) a.eq = nds::find_equilibrium(*a.model, a.eq_guess, a.cfg.t0);
    ImGui::SameLine();
    if (ImGui::Button("Use initial values")) a.eq_guess = a.x0;
    ImGui::SameLine();
    ImGui::BeginDisabled(a.t.empty() || a.run_dim != a.model->dim());
    if (ImGui::Button("Use last state of run")) a.eq_guess.assign(a.x.end() - static_cast<std::ptrdiff_t>(a.run_dim), a.x.end());
    ImGui::EndDisabled();

    if (!a.eq) return;
    const auto& e = *a.eq;
    if (!e.error.empty()) { ImGui::TextWrapped("Error: %s", e.error.c_str()); return; }
    ImGui::Separator();
    if (!e.converged) ImGui::TextColored(ImVec4(1, 0.4f, 0.4f, 1), "Newton did not converge (|f| = %.3e). Try another guess.", e.residual);
    else ImGui::Text("Converged in %zu iterations, |f(x*)| = %.2e", e.iterations, e.residual);
    for (std::size_t i = 0; i < e.x.size() && i < a.model->dim(); ++i)
        ImGui::Text("  %s* = %.12g", a.model->state_names()[i].c_str(), e.x[i]);
    ImGui::Text("Type: %s", std::string(nds::to_string(e.type)).c_str());
    ImGui::Text("Eigenvalues (stable %zu, centre %zu, unstable %zu):", e.n_stable, e.n_center, e.n_unstable);
    std::vector<double> re, im;
    for (const auto& l : e.eigenvalues) {
        ImGui::Text("  % .8g %+.8gi", l.real(), l.imag());
        re.push_back(l.real());
        im.push_back(l.imag());
    }
    if (ImPlot::BeginPlot("Eigenvalues", ImVec2(-1, -1), ImPlotFlags_Equal)) {
        // Fixed limits with a margin so the extreme eigenvalues are not drawn on the frame edge.
        double lo = -1.0, hi = 1.0, span_im = 1.0;
        for (std::size_t k = 0; k < re.size(); ++k) {
            lo = std::min(lo, re[k]);
            hi = std::max(hi, re[k]);
            span_im = std::max(span_im, std::abs(im[k]));
        }
        const double pad = 0.15 * (hi - lo);
        ImPlot::SetupAxes("Re", "Im");
        ImPlot::SetupAxesLimits(lo - pad, hi + pad, -1.2 * span_im, 1.2 * span_im, ImPlotCond_Always);
        ImPlot::PlotScatter("lambda", re.data(), im.data(), static_cast<int>(re.size()), {ImPlotProp_Marker, ImPlotMarker_Cross, ImPlotProp_MarkerSize, 8.0f});
        ImPlot::EndPlot();
    }
}

ImGuiTabItemFlags tab_flags_for(int selected, int i) { return selected == i ? ImGuiTabItemFlags_SetSelected : ImGuiTabItemFlags_None; }

} // namespace

void draw(App& a) {
    a.pull_data();
    const ImGuiViewport* vp = ImGui::GetMainViewport();
    ImGui::SetNextWindowPos(vp->WorkPos);
    ImGui::SetNextWindowSize(vp->WorkSize);
    ImGui::Begin("NDS Studio", nullptr,
                 ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_NoMove | ImGuiWindowFlags_NoSavedSettings |
                     ImGuiWindowFlags_NoBringToFrontOnFocus);

    const float left_w = std::max(380.0f, vp->WorkSize.x * 0.34f);
    ImGui::BeginChild("left", ImVec2(left_w, 0), ImGuiChildFlags_ResizeX | ImGuiChildFlags_Borders);
    draw_model_panel(a);
    draw_run_panel(a);
    draw_files_panel(a);
    ImGui::EndChild();
    ImGui::SameLine();
    ImGui::BeginChild("right", ImVec2(0, 0));
    if (ImGui::BeginTabBar("views")) {
        const bool have = !a.vt.empty() && a.run_dim > 0;
        const int sel = a.select_tab;
        a.select_tab = -1;
        (void)sel;
        if (ImGui::BeginTabItem("Time series", nullptr, tab_flags_for(sel, 0))) {
            if (have) plot_states_vs_t(a); else ImGui::TextUnformatted("Press Run to integrate the model.");
            ImGui::EndTabItem();
        }
        if (ImGui::BeginTabItem("Phase portrait", nullptr, tab_flags_for(sel, 1))) {
            if (have) plot_phase(a); else ImGui::TextUnformatted("Press Run to integrate the model.");
            ImGui::EndTabItem();
        }
        if (ImGui::BeginTabItem("Step size", nullptr, tab_flags_for(sel, 2))) {
            if (have) plot_step_size(a); else ImGui::TextUnformatted("Press Run to integrate the model.");
            ImGui::EndTabItem();
        }
        if (ImGui::BeginTabItem("Stability", nullptr, tab_flags_for(sel, 3))) {
            draw_stability(a);
            ImGui::EndTabItem();
        }
        ImGui::EndTabBar();
    }
    ImGui::EndChild();
    ImGui::End();
}

} // namespace studio
