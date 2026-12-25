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

App::~App() {
    cancel_run();
    cancel_chaos();
}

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
    // sensible chaos-tool settings for the examples
    auto param_index = [&](const char* n) {
        if (!model) return 0;
        const auto& names = model->param_names();
        for (std::size_t i = 0; i < names.size(); ++i)
            if (names[i] == n) return static_cast<int>(i);
        return 0;
    };
    sec_kind = 0; sec_var = 0; sec_value = 0.0; sec_dir = 0;
    sec_opt.t_transient = 0.0;
    bif_var = 0;
    if (p.name == "lorenz") {
        sec_kind = 1; sec_var = 2; sec_opt.t_transient = 50.0;
        bif_param = param_index("rho"); bif_lo = 20.0; bif_hi = 200.0; bif_transient = 100.0; bif_var = 2;
    } else if (p.name == "duffing" || p.name == "duffing_pd") {
        sec_kind = 3; sec_period = "2*pi/w"; sec_opt.t_transient = 500.0;
        bif_param = param_index("gam"); bif_lo = p.name == "duffing_pd" ? 0.30 : 0.2; bif_hi = p.name == "duffing_pd" ? 0.35 : 0.65;
        bif_transient = 1500.0;
    } else if (p.name == "rossler") {
        sec_kind = 1; sec_var = 0; sec_opt.t_transient = 100.0;
        bif_param = param_index("c"); bif_lo = 2.0; bif_hi = 6.0; bif_transient = 200.0;
    } else if (p.name == "henon_heiles") {
        sec_kind = 0; sec_var = 0; sec_value = 0.0; sec_dir = 0;
        sec_px = 1; sec_py = 3;
        bif_param = param_index("E"); bif_lo = 0.02; bif_hi = 0.16; bif_transient = 0.0; bif_var = 1;
    } else {
        bif_param = 0; bif_lo = model && !model->param_values().empty() ? model->param_values()[0] * 0.5 : 0.0;
        bif_hi = model && !model->param_values().empty() ? model->param_values()[0] * 1.5 : 1.0;
        bif_transient = 100.0;
    }
    if (p.name != "henon_heiles") { sec_px = 0; sec_py = 1; }
    opt_px = 0; opt_py = 1;
    if (p.name == "double_pendulum_swingup") { opt_px = 0; opt_py = 1; }
    mpc_t1 = p.t1;
    mpc_plant.clear();
    mpc_kick = false;
    mpc_kick_state = 0;
    mpc_seed = 1;
    mpc_noise.assign(mpc_noise.size(), 0.0);
    mpc_measured.assign(mpc_measured.size(), 1);
    mpc_estimate.clear();
    if (p.name == "pendulum_adaptive" && model) {   // benchmark R3 of v0.7
        mpc_plant = {{"m", 1.1}, {"d", 0.2}};
        mpc_noise = {0.002, 0.02};
        mpc_estimate = {{"m", 0.2, 0.5, 2.0}, {"d", 0.3, -1.0, 1.0}};
        mpc_kick_t = 15.0; mpc_kick_dx = 0.3; mpc_kick_state = 1; select_opt_view = 1;
    } else if (p.name == "pendulum_mpc") { mpc_kick_t = 15.0; mpc_kick_dx = 0.3; mpc_kick_state = 1; select_opt_view = 1; }
    else if (model && model->num_controls() > 0) select_opt_view = 0;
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
        opt_T = model->horizon_T();
        opt_dt = model->horizon_dt();
        const auto unknown = [&](const std::string& name) {
            const auto& names = model->param_names();
            return std::find(names.begin(), names.end(), name) == names.end();
        };
        std::erase_if(mpc_plant, [&](const auto& kv) { return unknown(kv.first); });
        std::erase_if(mpc_estimate, [&](const auto& e) { return unknown(e.param); });
        if (!same_states) {
            mpc_noise.assign(model->dim(), 0.0);
            mpc_measured.assign(model->dim(), 1);
        }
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
// Chaos tools (v0.4)
// ---------------------------------------------------------------------------

bool App::chaos_running() const { return chaos && !chaos->done.load(); }

void App::cancel_chaos() {
    if (chaos) chaos->cancel.store(true);
    if (chaos_worker.joinable()) chaos_worker.join();
    pull_chaos();
}

nds::RuntimeSection App::section_spec() const {
    nds::RuntimeSection r;
    switch (sec_kind) {
        case 1: r.kind = nds::chaos::SectionKind::Maxima; break;
        case 2: r.kind = nds::chaos::SectionKind::Minima; break;
        case 3: r.kind = nds::chaos::SectionKind::Stroboscopic; break;
        default: r.kind = nds::chaos::SectionKind::Hyperplane; break;
    }
    r.var = static_cast<std::size_t>(std::max(0, sec_var));
    r.offset = sec_value;
    r.direction = sec_dir == 0 ? 1 : sec_dir == 1 ? -1 : 0;
    r.period_expr = sec_period;
    return r;
}

namespace {
std::shared_ptr<SharedChaos> new_job(ChaosKind k) {
    auto j = std::make_shared<SharedChaos>();
    j->kind = k;
    return j;
}
} // namespace

bool App::start_lyapunov() {
    if (chaos_running() || !model) return false;
    auto j = new_job(ChaosKind::Lyapunov);
    chaos = j;
    chaos_states = model->state_names();
    chaos_message.clear();
    const nds::expr::Model m = *model;
    const std::vector<double> init = x0;
    const double t0 = cfg.t0;
    const bool full = lyap_full;
    nds::chaos::LyapunovOptions o = lyap_opt;
    if (nds::solver_table[static_cast<std::size_t>(solver_index)].kind == nds::SolverKind::RK4) {
        o.solver = nds::chaos::LyapunovSolver::RK4;
        o.h = cfg.h;
    }
    else o.solver = nds::chaos::LyapunovSolver::DP45;
    chaos_worker = std::jthread([j, m, init, t0, full, o] {
        const auto c0 = std::chrono::steady_clock::now();
        j->lyap = nds::lyapunov(m, init, t0, full, o, [&](double f) {
            j->permille.store(static_cast<int>(f * 1000.0));
            return !j->cancel.load();
        });
        j->wall_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - c0).count();
        j->done.store(true);
    });
    return true;
}

bool App::start_section() {
    if (chaos_running() || !model) return false;
    auto j = new_job(ChaosKind::Section);
    chaos = j;
    chaos_states = model->state_names();
    chaos_message.clear();
    const nds::expr::Model m = *model;
    const std::vector<double> init = x0;
    nds::RunConfig c = cfg;
    c.solver = nds::solver_table[static_cast<std::size_t>(solver_index)].kind;
    const nds::RuntimeSection sec = section_spec();
    const nds::chaos::SectionOptions so = sec_opt;
    chaos_worker = std::jthread([j, m, init, c, sec, so] {
        const auto c0 = std::chrono::steady_clock::now();
        j->section = nds::poincare(m, c, init, sec, so, [&](double f) {
            j->permille.store(static_cast<int>(std::min(1.0, f) * 1000.0));
            return !j->cancel.load();
        });
        j->wall_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - c0).count();
        j->done.store(true);
    });
    return true;
}

bool App::start_sweep() {
    if (chaos_running() || !model || model->param_names().empty()) return false;
    if (bif_n < 1 || bif_points < 1) return false;
    auto j = new_job(ChaosKind::Sweep);
    chaos = j;
    chaos_states = model->state_names();
    chaos_message.clear();
    bif_param_name = model->param_names()[static_cast<std::size_t>(std::clamp(bif_param, 0, static_cast<int>(model->param_names().size()) - 1))];
    nds::RuntimeSweepConfig sc;
    sc.param = bif_param_name;
    sc.values = nds::chaos::linspace(bif_lo, bif_hi, static_cast<std::size_t>(bif_n));
    sc.overrides = param_overrides;
    sc.overrides.erase(bif_param_name);
    sc.x0 = x0;
    sc.run = cfg;
    sc.run.solver = nds::solver_table[static_cast<std::size_t>(solver_index)].kind;
    sc.section = section_spec();
    sc.samples = sec_opt;
    sc.samples.t_transient = bif_transient;
    sc.samples.max_points = static_cast<std::size_t>(bif_points);
    sc.lyapunov1 = bif_lyap1;
    sc.lyap = lyap_opt;
    sc.lyap.t_total = std::min(lyap_opt.t_total, 2000.0);   // keep per-value cost bounded
    sc.sweep.mode = bif_follow ? nds::chaos::SweepMode::Follow : nds::chaos::SweepMode::Restart;
    sc.sweep.threads = bif_threads;
    j->sweep_total = sc.values.size();
    const std::string src = compiled_source;
    chaos_worker = std::jthread([j, sc, src]() mutable {
        sc.sweep.cancel = &j->cancel;
        sc.sweep.progress = &j->sweep_done;
        const auto c0 = std::chrono::steady_clock::now();
        j->sweep = nds::bifurcation(src, sc);
        j->wall_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - c0).count();
        j->done.store(true);
    });
    return true;
}

bool App::start_optimise() {
    if (chaos_running() || !model || model->num_controls() == 0) return false;
    auto j = new_job(ChaosKind::Optimise);
    chaos = j;
    chaos_message.clear();
    const nds::expr::Model m = *model;
    nds::RuntimeOptConfig c;
    c.T = opt_T;
    c.dt = opt_dt;
    c.t0 = cfg.t0;
    c.x0 = x0;
    c.max_iter = static_cast<std::size_t>(std::max(1, opt_max_iter));
    c.use_limits = opt_limits;
    c.limit_method = opt_clamp ? nds::opt::LimitMethod::Clamp : nds::opt::LimitMethod::BoxQP;
    c.init = opt_random ? nds::RuntimeOptConfig::Init::Random : nds::RuntimeOptConfig::Init::Zero;
    c.seed = static_cast<unsigned>(std::max(0, opt_seed));
    j->opt_max_iter = c.max_iter;
    opt_states = m.state_names();
    opt_controls = m.control_names();
    opt_lo = m.control_lo();
    opt_hi = m.control_hi();
    chaos_worker = std::jthread([j, m, c] {
        j->optimise = nds::optimize(m, c, &j->cancel, [&](const nds::opt::IlqrIteration& l) {
            std::lock_guard<std::mutex> lk(j->opt_mtx);
            j->opt_costs.push_back(l.cost);
            j->permille.store(static_cast<int>(1000.0 * static_cast<double>(l.iter) / static_cast<double>(c.max_iter)));
        });
        j->wall_ms = j->optimise->wall_ms;
        j->done.store(true);
    });
    return true;
}

bool App::export_optimise_csv(const std::string& path) {
    if (!opt_res || !opt_res->error.empty() || opt_res->u.empty()) return false;
    const auto& r = *opt_res;
    std::ofstream f(path);
    if (!f) return false;
    f << std::setprecision(std::numeric_limits<double>::max_digits10) << 't';
    for (const auto& n : opt_states) f << ',' << n;
    for (const auto& n : opt_controls) f << ',' << n;
    for (const auto& c : opt_controls)
        for (const auto& n : opt_states) f << ",K_" << c << '_' << n;
    f << '\n';
    const std::size_t n = r.dim, m = r.controls, K = r.u.size() / m;
    for (std::size_t k = 0; k <= K; ++k) {
        const std::size_t ku = std::min(k, K - 1);
        f << r.t[k];
        for (std::size_t i = 0; i < n; ++i) f << ',' << r.x[k * n + i];
        for (std::size_t i = 0; i < m; ++i) f << ',' << r.u[ku * m + i];
        for (std::size_t i = 0; i < m * n; ++i) f << ',' << r.K[ku * m * n + i];
        f << '\n';
    }
    return static_cast<bool>(f);
}

bool App::start_mpc() {
    if (chaos_running() || !model || model->num_controls() == 0) return false;
    auto j = new_job(ChaosKind::Mpc);
    chaos = j;
    chaos_message.clear();
    const nds::expr::Model m = *model;
    nds::expr::Model plant = m;
    if (!mpc_plant.empty()) {
        auto over = param_overrides;
        for (const auto& [name, v] : mpc_plant) over[name] = v;
        try {
            plant = nds::expr::Model::compile(compiled_source, over);
        } catch (const nds::expr::CompileError& e) {
            j->mpc.emplace();
            j->mpc->error = std::string("the plant does not compile with these parameters: ") + e.what();
            j->done.store(true);
            return true;
        }
    }
    nds::RuntimeMpcConfig c;
    c.T = opt_T;
    c.dt = opt_dt;
    c.t0 = cfg.t0;
    c.t1 = cfg.t0 + mpc_t1;
    c.x0 = x0;
    c.use_limits = opt_limits;
    c.shrinking = mpc_shrinking;
    c.iters_per_step = static_cast<std::size_t>(std::max(1, mpc_iters));
    c.first_iters = static_cast<std::size_t>(std::max(1, opt_max_iter));
    c.replan_every = static_cast<std::size_t>(std::max(1, mpc_replan));
    c.max_plans = 200;
    if (mpc_kick) {
        nds::RuntimeKick k;
        k.t = cfg.t0 + mpc_kick_t;
        k.dx.assign(m.dim(), 0.0);
        k.dx[static_cast<std::size_t>(std::clamp(mpc_kick_state, 0, static_cast<int>(m.dim()) - 1))] = mpc_kick_dx;
        c.kicks.push_back(std::move(k));
    }
    if (std::any_of(mpc_noise.begin(), mpc_noise.end(), [](double v) { return v != 0.0; })) c.noise = mpc_noise;
    if (std::find(mpc_measured.begin(), mpc_measured.end(), 0) != mpc_measured.end())
        c.measured.assign(mpc_measured.begin(), mpc_measured.end());
    c.seed = static_cast<std::uint64_t>(std::max(0, mpc_seed));
    c.estimate = mpc_estimate;
    mpc_true.clear();
    for (const auto& e : c.estimate)
        for (std::size_t i = 0; i < plant.param_names().size(); ++i)
            if (plant.param_names()[i] == e.param) mpc_true.push_back(plant.param_values()[i]);
    mpc_states = m.state_names();
    mpc_controls = m.control_names();
    mpc_lo = opt_limits ? m.control_lo() : std::vector<double>{};
    mpc_hi = opt_limits ? m.control_hi() : std::vector<double>{};
    chaos_worker = std::jthread([j, m, plant, c] {
        j->mpc = nds::run_mpc(m, plant, c, &j->cancel, [&](double f) { j->permille.store(static_cast<int>(1000.0 * f)); });
        j->wall_ms = j->mpc->wall_ms;
        j->done.store(true);
    });
    return true;
}

bool App::export_mpc_csv(const std::string& path) {
    if (!mpc_res || mpc_res->u.empty()) return false;
    const auto& r = *mpc_res;
    std::ofstream f(path);
    if (!f) return false;
    f << std::setprecision(std::numeric_limits<double>::max_digits10) << 't';
    for (const auto& n : mpc_states) f << ',' << n;
    for (const auto& n : mpc_controls) f << ',' << n;
    f << ",plan_cost,iterations,solve_ms,fallback";
    if (!r.nis.empty()) {
        for (const auto& n : mpc_states) f << ',' << n << "_est";
        for (const auto& n : r.estimated) f << ',' << n << "_est," << n << "_sd";
        f << ",nis";
    }
    f << '\n';
    const std::size_t n = r.dim, m = r.controls, K = r.u.size() / m, np = r.estimated.size();
    for (std::size_t k = 0; k < r.t.size(); ++k) {
        const std::size_t ku = std::min(k, K - 1);
        f << r.t[k];
        for (std::size_t i = 0; i < n; ++i) f << ',' << r.x[k * n + i];
        for (std::size_t i = 0; i < m; ++i) f << ',' << r.u[ku * m + i];
        const auto& s = r.steps[ku];
        f << ',' << s.cost << ',' << s.iterations << ',' << s.solve_ms << ',' << (s.fallback ? 1 : 0);
        if (!r.nis.empty()) {
            for (std::size_t i = 0; i < n; ++i) f << ',' << r.x_est[ku * n + i];
            for (std::size_t i = 0; i < np; ++i) f << ',' << r.p_est[ku * np + i] << ',' << r.p_sd[ku * np + i];
            f << ',' << r.nis[ku];
        }
        f << '\n';
    }
    return static_cast<bool>(f);
}

void App::pull_chaos() {
    if (!chaos || !chaos->done.load()) return;
    if (chaos_worker.joinable()) chaos_worker.join();
    char buf[200];
    switch (chaos->kind) {
        case ChaosKind::Lyapunov:
            if (chaos->lyap) {
                lyap_res = std::move(chaos->lyap);
                chaos->lyap.reset();
                if (!lyap_res->error.empty()) chaos_message = "Error: " + lyap_res->error;
                else if (lyap_res->cancelled) chaos_message = "Cancelled: the values shown are averages up to the cancel.";
                else if (!lyap_res->success) chaos_message = "The integration failed (step size or step limit).";
                else { std::snprintf(buf, sizeof buf, "Done in %.1f s.", chaos->wall_ms / 1000.0); chaos_message = buf; }
            }
            break;
        case ChaosKind::Section:
            if (chaos->section) {
                sec_res = std::move(chaos->section);
                chaos->section.reset();
                if (!sec_res->error.empty()) chaos_message = "Error: " + sec_res->error;
                else {
                    std::snprintf(buf, sizeof buf, "%s%zu points in %.1f s.", sec_res->cancelled ? "Cancelled: " : "",
                                  sec_res->x.size(), chaos->wall_ms / 1000.0);
                    chaos_message = buf;
                    if (sec_res->x.empty())
                        chaos_message += " No crossings: check the section value and direction, the transient and t max.";
                }
            }
            break;
        case ChaosKind::Sweep:
            if (chaos->sweep) {
                bif_res = std::move(chaos->sweep);
                chaos->sweep.reset();
                if (!bif_res->error.empty()) chaos_message = "Error: " + bif_res->error;
                else {
                    std::size_t errs = 0;
                    std::string first;
                    for (const auto& p : bif_res->result.points)
                        if (!p.error.empty()) { if (first.empty()) first = p.error; ++errs; }
                    std::snprintf(buf, sizeof buf, "%s%zu values on %d thread(s) in %.1f s (model compiles %.0f ms).",
                                  bif_res->result.cancelled ? "Cancelled: " : "", bif_res->result.points.size(),
                                  bif_res->result.threads_used, bif_res->wall_ms / 1000.0, bif_res->compile_ms);
                    chaos_message = buf;
                    if (errs) chaos_message += " " + std::to_string(errs) + " value(s) failed, first: " + first;
                }
                bif_view_var = -1;
                rebuild_bifurcation_view();
            }
            break;
        case ChaosKind::Optimise:
            if (chaos->optimise) {
                opt_res = std::move(chaos->optimise);
                chaos->optimise.reset();
                const auto& r = *opt_res;
                if (!r.error.empty()) chaos_message = "Error: " + r.error;
                else {
                    std::snprintf(buf, sizeof buf, "%s%s after %zu iterations, J = %.6g (from %.6g), %.2f s.",
                                  r.cancelled ? "Cancelled: " : "", r.cancelled ? "stopped" : r.stop_reason.c_str(),
                                  r.iterations, r.cost, r.initial_cost, chaos->wall_ms / 1000.0);
                    chaos_message = buf;
                    if (!r.success && !r.cancelled)
                        chaos_message += " Not converged: try a longer horizon, other initial controls or more iterations.";
                }
                opt_cursor = 1.0f;
                opt_play = false;
            }
            break;
        case ChaosKind::Mpc:
            if (chaos->mpc) {
                mpc_res = std::move(chaos->mpc);
                chaos->mpc.reset();
                const auto& r = *mpc_res;
                if (!r.error.empty()) chaos_message = "Error: " + r.error;
                else if (r.steps.empty()) chaos_message = "Cancelled.";
                else {
                    const auto ms = r.sorted_solve_ms();
                    std::snprintf(buf, sizeof buf, "%s%zu control steps in %.1f s; first solve %.0f ms, then median %.2f, max %.2f ms.",
                                  r.cancelled ? "Cancelled: " : "", r.steps.size(), chaos->wall_ms / 1000.0,
                                  r.steps.front().solve_ms, ms.empty() ? 0.0 : ms[ms.size() / 2], ms.empty() ? 0.0 : ms.back());
                    chaos_message = buf;
                    if (r.fallbacks) chaos_message += " " + std::to_string(r.fallbacks) + " step(s) without a usable plan (zero control).";
                    for (std::size_t i = 0, np = r.estimated.size(); i < np && !r.p_est.empty(); ++i) {
                        const std::size_t e = r.p_est.size() - np + i;
                        std::snprintf(buf, sizeof buf, " %s = %.4g +- %.2g.", r.estimated[i].c_str(), r.p_est[e], r.p_sd[e]);
                        chaos_message += buf;
                    }
                    if (r.jumps) chaos_message += " The filter assumed " + std::to_string(r.jumps) + " kick(s).";
                    if (!r.first_converged && !r.cancelled) chaos_message += " The first solve did not converge.";
                }
                mpc_cursor = 1.0f;
                mpc_play = false;
            }
            break;
        case ChaosKind::None: break;
    }
}

void App::rebuild_bifurcation_view() {
    if (!bif_res || bif_view_var == bif_var) return;
    bif_px.clear(); bif_py.clear(); bif_lp.clear(); bif_l1.clear();
    std::size_t total = 0;
    for (const auto& p : bif_res->result.points) total += p.samples.size();
    const std::size_t nvals = std::max<std::size_t>(1, bif_res->result.points.size());
    // decimate per parameter value so that at most kMaxPlotPoints are drawn
    const std::size_t per_value = std::max<std::size_t>(1, kMaxPlotPoints / nvals);
    const auto v = static_cast<std::size_t>(std::max(0, bif_var));
    for (const auto& p : bif_res->result.points) {
        if (!p.done) continue;
        const std::size_t k = std::max<std::size_t>(1, (p.samples.size() + per_value - 1) / per_value);
        for (std::size_t i = 0; i < p.samples.size(); i += k)
            if (v < p.samples[i].size()) { bif_px.push_back(p.p); bif_py.push_back(p.samples[i][v]); }
        if (p.has_lambda1) { bif_lp.push_back(p.p); bif_l1.push_back(p.lambda1); }
    }
    (void)total;
    bif_view_var = bif_var;
}

bool App::export_section_csv(const std::string& path) {
    if (!sec_res || sec_res->x.empty()) { file_message = "No section points yet"; return false; }
    std::ofstream f(path);
    if (!f) { file_message = "Cannot write " + path; return false; }
    f << std::setprecision(std::numeric_limits<double>::max_digits10) << 't';
    for (const auto& n : chaos_states) f << ',' << n;
    f << '\n';
    for (std::size_t i = 0; i < sec_res->x.size(); ++i) {
        f << sec_res->t[i];
        for (double v : sec_res->x[i]) f << ',' << v;
        f << '\n';
    }
    file_message = "Wrote " + std::to_string(sec_res->x.size()) + " section points to " + path;
    return true;
}

bool App::export_sweep_csv(const std::string& path) {
    if (!bif_res) { file_message = "No sweep yet"; return false; }
    std::ofstream f(path);
    if (!f) { file_message = "Cannot write " + path; return false; }
    f << std::setprecision(std::numeric_limits<double>::max_digits10) << bif_param_name;
    for (const auto& n : chaos_states) f << ',' << n;
    f << ",lambda1\n";
    std::size_t rows = 0;
    for (const auto& p : bif_res->result.points)
        for (const auto& row : p.samples) {
            f << p.p;
            for (double v : row) f << ',' << v;
            f << ',' << (p.has_lambda1 ? p.lambda1 : std::numeric_limits<double>::quiet_NaN()) << '\n';
            ++rows;
        }
    file_message = "Wrote " + std::to_string(rows) + " rows to " + path;
    return true;
}

void App::open_sweep_value(double p) {
    if (bif_param_name.empty() || !model) return;
    const auto& names = model->param_names();
    if (std::find(names.begin(), names.end(), bif_param_name) == names.end()) return;
    param_overrides[bif_param_name] = p;
    recompile();
    if (!running()) start_run();
    select_tab = 0;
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
        const std::size_t nc = a.model->num_controls();
        const std::string ctl = nc == 0 ? std::string() : ", " + std::to_string(nc) + (nc == 1 ? " control" : " controls");
        ImGui::TextColored(ImVec4(0.45f, 0.8f, 0.45f, 1), "OK: %zu states, %zu parameters%s%s%s", a.model->dim(),
                           a.model->param_names().size(), ctl.c_str(), a.model->depends_on_time() ? ", time-dependent" : "",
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

// ---- chaos tabs (v0.4) ------------------------------------------------------

/// Progress bar + Cancel for the running chaos job of kind k; returns true if one is running.
bool chaos_status(App& a, ChaosKind k) {
    const bool busy = a.chaos_running();
    if (busy && a.chaos->kind == k) {
        float frac;
        std::string label;
        if (k == ChaosKind::Sweep) {
            const auto d = a.chaos->sweep_done.load();
            frac = a.chaos->sweep_total ? static_cast<float>(d) / static_cast<float>(a.chaos->sweep_total) : 0.0f;
            label = std::to_string(d) + " / " + std::to_string(a.chaos->sweep_total) + " values";
        } else if (k == ChaosKind::Optimise) {
            std::size_t it;
            double J = 0.0;
            {
                std::lock_guard<std::mutex> lk(a.chaos->opt_mtx);
                it = a.chaos->opt_costs.size();
                if (it) J = a.chaos->opt_costs.back();
            }
            frac = static_cast<float>(a.chaos->permille.load()) / 1000.0f;
            char b[96];
            std::snprintf(b, sizeof b, "iteration %zu / %zu, J = %.4g", it, a.chaos->opt_max_iter, J);
            label = b;
        } else {
            frac = static_cast<float>(a.chaos->permille.load()) / 1000.0f;
            label = std::to_string(static_cast<int>(frac * 100.0f)) + " %";
        }
        ImGui::ProgressBar(frac, ImVec2(300, 0), label.c_str());
        ImGui::SameLine();
        if (ImGui::Button("Cancel##chaos")) a.cancel_chaos();
    } else if (a.chaos && a.chaos->done.load() && a.chaos->kind == k && !a.chaos_message.empty()) {
        ImGui::TextWrapped("%s", a.chaos_message.c_str());
    }
    return busy;
}

void state_combo(const char* label, int& idx, const std::vector<std::string>& names, float width = 120.0f) {
    if (names.empty()) return;
    idx = std::clamp(idx, 0, static_cast<int>(names.size()) - 1);
    ImGui::SetNextItemWidth(width);
    if (ImGui::BeginCombo(label, names[static_cast<std::size_t>(idx)].c_str())) {
        for (std::size_t j = 0; j < names.size(); ++j)
            if (ImGui::Selectable(names[j].c_str(), idx == static_cast<int>(j))) idx = static_cast<int>(j);
        ImGui::EndCombo();
    }
}

void draw_lyapunov(App& a) {
    if (!a.model) { ImGui::TextUnformatted("Fix the model first."); return; }
    ImGui::TextWrapped("Integrates the orbit with its variational equations (exact Jacobian-vector products) and "
                       "re-orthonormalizes the deviation vectors every tau (Benettin et al. 1980). Starts from the "
                       "initial values on the left. Uses DP45 (rtol/atol below), or RK4 with step h if RK4 is the "
                       "selected solver.");
    ImGui::Checkbox("full spectrum", &a.lyap_full);
    help_marker("Off: only the largest exponent lambda_1 (one Jacobian-vector sweep per step instead of N).");
    ImGui::SetNextItemWidth(110); ImGui::InputDouble("transient", &a.lyap_opt.t_transient, 0, 0, "%.6g"); ImGui::SameLine();
    ImGui::SetNextItemWidth(110); ImGui::InputDouble("averaging time", &a.lyap_opt.t_total, 0, 0, "%.6g"); ImGui::SameLine();
    ImGui::SetNextItemWidth(90); ImGui::InputDouble("tau", &a.lyap_opt.tau, 0, 0, "%.4g");
    ImGui::SetNextItemWidth(110); ImGui::InputDouble("rtol##ly", &a.lyap_opt.ode.rtol, 0, 0, "%.1e"); ImGui::SameLine();
    ImGui::SetNextItemWidth(110); ImGui::InputDouble("atol##ly", &a.lyap_opt.ode.atol, 0, 0, "%.1e");
    ImGui::BeginDisabled(a.chaos_running());
    if (ImGui::Button("Compute exponents", ImVec2(180, 0))) a.start_lyapunov();
    ImGui::EndDisabled();
    ImGui::SameLine();
    chaos_status(a, ChaosKind::Lyapunov);

    if (!a.lyap_res || !a.lyap_res->error.empty() || a.lyap_res->exponents.empty()) return;
    const auto& r = *a.lyap_res;
    ImGui::Separator();
    const double l1 = r.exponents[0], se = r.std_error[0];
    if (l1 > 3.0 * se && l1 > 1e-3)
        ImGui::TextColored(ImVec4(1.0f, 0.6f, 0.3f, 1), "lambda_1 = %.4f +- %.1e > 0: chaotic (finite-time estimate)", l1, se);
    else if (l1 < -3.0 * se && l1 < -1e-3)
        ImGui::TextColored(ImVec4(0.45f, 0.8f, 0.45f, 1), "lambda_1 = %.4f +- %.1e < 0: converges to a stable equilibrium or cycle", l1, se);
    else
        ImGui::Text("lambda_1 = %.4f +- %.1e: inconclusive at this averaging time (zero within the error)", l1, se);
    if (ImGui::BeginTable("lyap", 3, ImGuiTableFlags_BordersInnerH | ImGuiTableFlags_SizingFixedFit)) {
        ImGui::TableSetupColumn("exponent");
        ImGui::TableSetupColumn("value");
        ImGui::TableSetupColumn("std. error (batch means)");
        ImGui::TableHeadersRow();
        char buf[64];
        for (std::size_t j = 0; j < r.exponents.size(); ++j) {
            ImGui::TableNextRow();
            ImGui::TableNextColumn(); ImGui::Text("lambda_%zu", j + 1);
            ImGui::TableNextColumn(); std::snprintf(buf, sizeof buf, "% .6f", r.exponents[j]); ImGui::TextUnformatted(buf);
            ImGui::TableNextColumn(); std::snprintf(buf, sizeof buf, "%.1e", r.std_error[j]); ImGui::TextUnformatted(buf);
        }
        ImGui::EndTable();
    }
    ImGui::Text("sum = %.8f", r.sum);
    if (std::isfinite(r.kaplan_yorke)) { ImGui::SameLine(); ImGui::Text("   Kaplan-Yorke dimension = %.4f", r.kaplan_yorke); }
    ImGui::Text("steps %zu, f evals %zu, J*w sweeps %zu, renormalizations %zu, max |QtQ - I| %.1e", r.stats.accepted,
                r.stats.f_evals, r.jvp_sweeps, r.renormalizations, r.orthogonality_error);
    if (r.t.size() >= 2 && ImPlot::BeginPlot("Running estimates", ImVec2(-1, -1))) {
        ImPlot::SetupAxes("averaging time", "lambda_j", ImPlotAxisFlags_AutoFit, ImPlotAxisFlags_AutoFit);
        ImPlot::SetupAxisScale(ImAxis_X1, ImPlotScale_Log10);
        const std::size_t k = r.exponents.size();
        std::vector<double> y(r.t.size());
        for (std::size_t j = 0; j < k; ++j) {
            for (std::size_t i = 0; i < r.t.size(); ++i) y[i] = r.history[i][j];
            const std::string name = "lambda_" + std::to_string(j + 1);
            ImPlot::PlotLine(name.c_str(), r.t.data(), y.data(), static_cast<int>(r.t.size()));
        }
        ImPlot::EndPlot();
    }
}

void section_settings(App& a, bool for_sweep) {
    const char* kinds[] = {"hyperplane  x_i = c", "maxima of x_i", "minima of x_i", "stroboscopic  t = t0 + m T"};
    ImGui::SetNextItemWidth(220);
    ImGui::Combo(for_sweep ? "sampler##bif" : "section", &a.sec_kind, kinds, 4);
    const auto& names = a.model->state_names();
    if (a.sec_kind <= 2) {
        ImGui::SameLine();
        state_combo(for_sweep ? "variable##bif" : "variable", a.sec_var, names);
    }
    if (a.sec_kind == 0) {
        ImGui::SameLine();
        ImGui::SetNextItemWidth(90); ImGui::InputDouble(for_sweep ? "c##bif" : "c", &a.sec_value, 0, 0, "%.6g");
        ImGui::SameLine();
        const char* dirs[] = {"upward", "downward", "both"};
        ImGui::SetNextItemWidth(110);
        ImGui::Combo(for_sweep ? "crossing##bif" : "crossing", &a.sec_dir, dirs, 3);
    } else if (a.sec_kind == 3) {
        ImGui::SameLine();
        ImGui::SetNextItemWidth(140);
        ImGui::InputText(for_sweep ? "period T##bif" : "period T", &a.sec_period);
        help_marker("An expression of the model's parameters, for example 2*pi/w.");
    }
}

void draw_section(App& a) {
    if (!a.model) { ImGui::TextUnformatted("Fix the model first."); return; }
    ImGui::TextWrapped("Records where the trajectory crosses a section, using the solver and settings on the left and "
                       "starting from the initial values. Crossings are located with Henon's method (one extra 5th-order "
                       "step that lands on the section).");
    section_settings(a, false);
    ImGui::SetNextItemWidth(110); ImGui::InputDouble("transient##sec", &a.sec_opt.t_transient, 0, 0, "%.6g"); ImGui::SameLine();
    int pts = static_cast<int>(a.sec_opt.max_points);
    ImGui::SetNextItemWidth(110);
    if (ImGui::InputInt("points", &pts, 0)) a.sec_opt.max_points = static_cast<std::size_t>(std::max(1, pts));
    ImGui::SameLine();
    ImGui::SetNextItemWidth(110); ImGui::InputDouble("t max", &a.sec_opt.t_max, 0, 0, "%.6g");
    ImGui::BeginDisabled(a.chaos_running());
    if (ImGui::Button("Compute section", ImVec2(180, 0))) a.start_section();
    ImGui::EndDisabled();
    ImGui::SameLine();
    ImGui::BeginDisabled(!a.sec_res || !a.sec_res->error.empty() || a.sec_res->x.empty());
    if (ImGui::Button("Export section CSV")) a.export_section_csv("section.csv");
    ImGui::EndDisabled();
    ImGui::SameLine();
    chaos_status(a, ChaosKind::Section);

    if (!a.sec_res || !a.sec_res->error.empty() || a.sec_res->x.empty() || a.chaos_states.empty()) return;
    const auto& r = *a.sec_res;
    ImGui::Separator();
    state_combo("horizontal##sec", a.sec_px, a.chaos_states);
    ImGui::SameLine();
    state_combo("vertical##sec", a.sec_py, a.chaos_states);
    ImGui::SameLine();
    ImGui::Text("%zu points", r.x.size());
    if (r.period > 0) { ImGui::SameLine(); ImGui::Text("(T = %.10g)", r.period); }
    std::vector<double> px, py;
    const std::size_t k = std::max<std::size_t>(1, (r.x.size() + kMaxPlotPoints - 1) / kMaxPlotPoints);
    for (std::size_t i = 0; i < r.x.size(); i += k) {
        px.push_back(r.x[i][static_cast<std::size_t>(a.sec_px)]);
        py.push_back(r.x[i][static_cast<std::size_t>(a.sec_py)]);
    }
    ImPlot::PushStyleVar(ImPlotStyleVar_FitPadding, ImVec2(0.04f, 0.04f));   // keep edge points inside the frame
    if (ImPlot::BeginPlot("##section", ImVec2(-1, -1))) {
        ImPlot::SetupAxes(a.chaos_states[static_cast<std::size_t>(a.sec_px)].c_str(),
                          a.chaos_states[static_cast<std::size_t>(a.sec_py)].c_str(), ImPlotAxisFlags_AutoFit, ImPlotAxisFlags_AutoFit);
        const float ms = px.size() > 2000 ? 1.5f : 3.5f;
        ImPlot::PlotScatter("section points", px.data(), py.data(), static_cast<int>(px.size()),
                            {ImPlotProp_Marker, ImPlotMarker_Circle, ImPlotProp_MarkerSize, ms});
        ImPlot::EndPlot();
    }
    ImPlot::PopStyleVar();
}

void draw_bifurcation(App& a) {
    if (!a.model) { ImGui::TextUnformatted("Fix the model first."); return; }
    const auto& pn = a.model->param_names();
    if (pn.empty()) { ImGui::TextUnformatted("The model has no parameters to sweep (declare one with param)."); return; }
    ImGui::TextWrapped("For each parameter value the model is recompiled, integrated past the transient with the solver "
                       "on the left, and sampled with the section below. Values run in parallel (OpenMP) unless "
                       "'follow' is on. Click the diagram to open that parameter value in the editor.");
    a.bif_param = std::clamp(a.bif_param, 0, static_cast<int>(pn.size()) - 1);
    ImGui::SetNextItemWidth(120);
    if (ImGui::BeginCombo("parameter", pn[static_cast<std::size_t>(a.bif_param)].c_str())) {
        for (std::size_t i = 0; i < pn.size(); ++i)
            if (ImGui::Selectable(pn[i].c_str(), a.bif_param == static_cast<int>(i))) a.bif_param = static_cast<int>(i);
        ImGui::EndCombo();
    }
    ImGui::SameLine(); ImGui::SetNextItemWidth(90); ImGui::InputDouble("min", &a.bif_lo, 0, 0, "%.6g");
    ImGui::SameLine(); ImGui::SetNextItemWidth(90); ImGui::InputDouble("max", &a.bif_hi, 0, 0, "%.6g");
    ImGui::SameLine(); ImGui::SetNextItemWidth(80); ImGui::InputInt("values", &a.bif_n, 0);
    section_settings(a, true);
    ImGui::SetNextItemWidth(110); ImGui::InputDouble("transient##bif", &a.bif_transient, 0, 0, "%.6g"); ImGui::SameLine();
    ImGui::SetNextItemWidth(80); ImGui::InputInt("samples per value", &a.bif_points, 0); ImGui::SameLine();
    ImGui::SetNextItemWidth(110); ImGui::InputDouble("t max##bif", &a.sec_opt.t_max, 0, 0, "%.6g");
    ImGui::Checkbox("also lambda_1", &a.bif_lyap1);
    help_marker("Largest Lyapunov exponent per value, continuing from where the sampling stopped (transient and "
                "averaging time from the Lyapunov tab; averaging capped at 2000).");
    ImGui::SameLine(); ImGui::Checkbox("follow", &a.bif_follow);
    help_marker("Start each value from the final state of the previous one (tracks one attractor; runs serially).");
    ImGui::SameLine(); ImGui::SetNextItemWidth(80); ImGui::InputInt("threads (0 = all)", &a.bif_threads, 0);
    a.bif_n = std::max(1, a.bif_n);
    a.bif_points = std::max(1, a.bif_points);
    a.bif_threads = std::max(0, a.bif_threads);
    ImGui::BeginDisabled(a.chaos_running());
    if (ImGui::Button("Run sweep", ImVec2(180, 0))) a.start_sweep();
    ImGui::EndDisabled();
    ImGui::SameLine();
    ImGui::BeginDisabled(!a.bif_res || !a.bif_res->error.empty());
    if (ImGui::Button("Export sweep CSV")) a.export_sweep_csv("bifurcation.csv");
    ImGui::EndDisabled();
    ImGui::SameLine();
    chaos_status(a, ChaosKind::Sweep);

    if (!a.bif_res || !a.bif_res->error.empty() || a.chaos_states.empty()) return;
    ImGui::Separator();
    state_combo("plotted variable", a.bif_var, a.chaos_states);
    a.rebuild_bifurcation_view();
    const bool with_l = !a.bif_l1.empty();
    const float h = ImGui::GetContentRegionAvail().y;
    ImPlot::PushStyleVar(ImPlotStyleVar_FitPadding, ImVec2(0.01f, 0.04f));
    if (ImPlot::BeginPlot("##bifurcation", ImVec2(-1, with_l ? h * 0.64f : -1))) {
        ImPlot::SetupAxes(a.bif_param_name.c_str(), a.chaos_states[static_cast<std::size_t>(a.bif_var)].c_str(),
                          ImPlotAxisFlags_AutoFit, ImPlotAxisFlags_AutoFit);
        ImPlot::PlotScatter("samples", a.bif_px.data(), a.bif_py.data(), static_cast<int>(a.bif_px.size()),
                            {ImPlotProp_Marker, ImPlotMarker_Circle, ImPlotProp_MarkerSize, 1.2f});
        if (ImPlot::IsPlotHovered() && ImGui::IsMouseClicked(ImGuiMouseButton_Left)) {
            const double px = ImPlot::GetPlotMousePos().x;
            // nearest swept value
            double best = px, bd = std::numeric_limits<double>::infinity();
            for (const auto& p : a.bif_res->result.points)
                if (std::abs(p.p - px) < bd) { bd = std::abs(p.p - px); best = p.p; }
            a.open_sweep_value(best);
        }
        ImPlot::EndPlot();
    }
    ImPlot::PopStyleVar();
    if (with_l && ImPlot::BeginPlot("##lambda1", ImVec2(-1, -1))) {
        ImPlot::SetupAxes(a.bif_param_name.c_str(), "lambda_1", ImPlotAxisFlags_AutoFit, ImPlotAxisFlags_AutoFit);
        ImPlot::PlotLine("lambda_1", a.bif_lp.data(), a.bif_l1.data(), static_cast<int>(a.bif_lp.size()));
        const double zx[2] = {a.bif_lp.front(), a.bif_lp.back()}, zy[2] = {0.0, 0.0};
        ImPlot::PlotLine("zero", zx, zy, 2);
        ImPlot::EndPlot();
    }
}

ImGuiTabItemFlags tab_flags_for(int selected, int i) { return selected == i ? ImGuiTabItemFlags_SetSelected : ImGuiTabItemFlags_None; }

} // namespace

namespace {

/// Axes of a control plot. With finite limits the y range is fixed to the widest ones plus 10%,
/// so that the limit lines stay visible. `lo` is empty when no limits apply.
void setup_control_axes(std::size_t m, const std::vector<double>& lo, const std::vector<double>& hi) {
    double ylo = std::numeric_limits<double>::infinity(), yhi = -ylo;
    for (std::size_t j = 0; j < m && j < lo.size(); ++j)
        if (std::isfinite(lo[j]) && std::isfinite(hi[j])) { ylo = std::min(ylo, lo[j]); yhi = std::max(yhi, hi[j]); }
    const bool fixed_y = ylo < yhi;
    ImPlot::SetupAxes("t", nullptr, ImPlotAxisFlags_AutoFit, fixed_y ? ImPlotAxisFlags_None : ImPlotAxisFlags_AutoFit);
    if (fixed_y) ImPlot::SetupAxisLimits(ImAxis_Y1, ylo - 0.1 * (yhi - ylo), yhi + 0.1 * (yhi - ylo), ImPlotCond_Always);
}

void draw_plan(App& a) {
    ImGui::TextWrapped("Finds the controls that minimise the cost over the horizon, starting from the initial values on "
                       "the left. The dynamics are one RK4 step per dt with the control held constant; their exact "
                       "Jacobians come from dual numbers. Other tabs simulate the model with the controls set to 0.");
    ImGui::SetNextItemWidth(90); ImGui::InputDouble("T##opt", &a.opt_T, 0, 0, "%.4g"); ImGui::SameLine();
    ImGui::SetNextItemWidth(90); ImGui::InputDouble("dt##opt", &a.opt_dt, 0, 0, "%.4g"); ImGui::SameLine();
    ImGui::SetNextItemWidth(90); ImGui::InputInt("max iterations", &a.opt_max_iter, 0);
    ImGui::Checkbox("control limits", &a.opt_limits); ImGui::SameLine();
    ImGui::BeginDisabled(!a.opt_limits);
    ImGui::Checkbox("naive clamping", &a.opt_clamp);
    help_marker("Off (recommended): limits are handled by a box-constrained QP at every step (Tassa et al. 2014). "
                "On: the controls are only clipped in the forward pass, for comparison; this often stalls.");
    ImGui::EndDisabled();
    ImGui::SameLine();
    ImGui::Checkbox("random initial controls", &a.opt_random);
    if (a.opt_random) { ImGui::SameLine(); ImGui::SetNextItemWidth(70); ImGui::InputInt("seed", &a.opt_seed, 0); }
    ImGui::BeginDisabled(a.chaos_running());
    if (ImGui::Button("Optimise", ImVec2(180, 0))) a.start_optimise();
    ImGui::EndDisabled();
    ImGui::SameLine();
    const bool busy = chaos_status(a, ChaosKind::Optimise);

    // live cost history while running, the final one afterwards
    std::vector<double> costs;
    if (busy && a.chaos) {
        std::lock_guard<std::mutex> lk(a.chaos->opt_mtx);
        costs = a.chaos->opt_costs;
    } else if (a.opt_res) {
        for (const auto& l : a.opt_res->history) costs.push_back(l.cost);
    }
    if (!a.opt_res || !a.opt_res->error.empty() || a.opt_res->u.empty()) {
        if (costs.size() >= 2 && ImPlot::BeginPlot("Cost per iteration", ImVec2(-1, 260))) {
            ImPlot::SetupAxes("iteration", "J", ImPlotAxisFlags_AutoFit, ImPlotAxisFlags_AutoFit);
            ImPlot::SetupAxisScale(ImAxis_Y1, ImPlotScale_Log10);
            ImPlot::PlotLine("J", costs.data(), static_cast<int>(costs.size()), 1.0, 1.0);
            ImPlot::EndPlot();
        }
        return;
    }
    const auto& r = *a.opt_res;
    const std::size_t n = r.dim, m = r.controls, K = r.u.size() / m;
    ImGui::Text("x(T) =");
    for (std::size_t i = 0; i < n && i < a.opt_states.size(); ++i) {
        ImGui::SameLine();
        ImGui::Text(" %s = %.6g", a.opt_states[i].c_str(), r.x[K * n + i]);
    }
    if (ImGui::Button("Export CSV##opt")) {
        a.chaos_message = a.export_optimise_csv("optimised.csv") ? "Wrote optimised.csv (t, states, controls, gains K)."
                                                                  : "Could not write optimised.csv.";
    }
    ImGui::SameLine();
    ImGui::Checkbox("play", &a.opt_play);
    ImGui::SameLine();
    ImGui::SetNextItemWidth(300);
    if (a.opt_play) {
        a.opt_cursor += ImGui::GetIO().DeltaTime / static_cast<float>(std::max(0.1, r.t.back() - r.t.front()));
        if (a.opt_cursor > 1.0f) a.opt_cursor = 0.0f;
    }
    ImGui::SliderFloat("time", &a.opt_cursor, 0.0f, 1.0f, "");
    const std::size_t kc = std::min(K, static_cast<std::size_t>(a.opt_cursor * static_cast<float>(K) + 0.5f));
    ImGui::SameLine();
    ImGui::Text("t = %.3f", r.t[kc]);

    const float h_avail = ImGui::GetContentRegionAvail().y;
    const float row_h = std::max(180.0f, h_avail * 0.5f - 6.0f);
    if (ImPlot::BeginSubplots("##optplots", 2, 2, ImVec2(-1, 2 * row_h))) {
        if (ImPlot::BeginPlot("Cost per iteration")) {
            ImPlot::SetupAxes("iteration", "J", ImPlotAxisFlags_AutoFit, ImPlotAxisFlags_AutoFit);
            ImPlot::SetupAxisScale(ImAxis_Y1, ImPlotScale_Log10);
            if (!costs.empty()) ImPlot::PlotLine("J", costs.data(), static_cast<int>(costs.size()), 1.0, 1.0);
            ImPlot::EndPlot();
        }
        if (ImPlot::BeginPlot("Phase")) {
            a.opt_px = std::clamp(a.opt_px, 0, static_cast<int>(n) - 1);
            a.opt_py = std::clamp(a.opt_py, 0, static_cast<int>(n) - 1);
            const auto px = static_cast<std::size_t>(a.opt_px), py = static_cast<std::size_t>(a.opt_py);
            ImPlot::SetupAxes(a.opt_states[px].c_str(), a.opt_states[py].c_str(), ImPlotAxisFlags_AutoFit, ImPlotAxisFlags_AutoFit);
            ImPlot::PlotLine("trajectory", &r.x[px], &r.x[py], static_cast<int>(K + 1),
                             {ImPlotProp_Stride, static_cast<int>(n * sizeof(double))});
            const double cx = r.x[kc * n + px], cy = r.x[kc * n + py];
            ImPlot::PlotScatter("now", &cx, &cy, 1);
            ImPlot::EndPlot();
        }
        if (ImPlot::BeginPlot("States")) {
            ImPlot::SetupAxes("t", nullptr, ImPlotAxisFlags_AutoFit, ImPlotAxisFlags_AutoFit);
            std::vector<double> col(K + 1);   // one state at a time: ImPlot applies one stride to both arrays
            for (std::size_t i = 0; i < n; ++i) {
                for (std::size_t k = 0; k <= K; ++k) col[k] = r.x[k * n + i];
                ImPlot::PlotLine(a.opt_states[i].c_str(), r.t.data(), col.data(), static_cast<int>(K + 1));
            }
            ImPlot::TagX(r.t[kc], ImVec4(1, 1, 1, 0.5f));
            ImPlot::EndPlot();
        }
        if (ImPlot::BeginPlot("Controls")) {
            setup_control_axes(m, a.opt_limits ? a.opt_lo : std::vector<double>{}, a.opt_hi);
            std::vector<double> col(K + 1);   // u_k held on [t_k, t_k+1); repeat the last value so the final step shows
            for (std::size_t j = 0; j < m; ++j) {
                for (std::size_t k = 0; k <= K; ++k) col[k] = r.u[std::min(k, K - 1) * m + j];
                ImPlot::PlotStairs(a.opt_controls[j].c_str(), r.t.data(), col.data(), static_cast<int>(K + 1));
                if (a.opt_limits && j < a.opt_lo.size() && std::isfinite(a.opt_lo[j])) {
                    const double lims[2] = {a.opt_lo[j], a.opt_hi[j]};
                    ImPlot::PlotInfLines(("limits " + a.opt_controls[j]).c_str(), lims, 2,
                                         {ImPlotProp_Flags, ImPlotInfLinesFlags_Horizontal});
                }
            }
            ImPlot::TagX(r.t[kc], ImVec4(1, 1, 1, 0.5f));
            ImPlot::EndPlot();
        }
        ImPlot::EndSubplots();
    }
    state_combo("phase x##opt", a.opt_px, a.opt_states); ImGui::SameLine();
    state_combo("phase y##opt", a.opt_py, a.opt_states);
    ImGui::Text("iterations %zu (%s), f evals %zu, dual sweeps %zu", r.iterations, r.stop_reason.c_str(), r.f_evals,
                r.dual_sweeps);
}

/// Sensor noise and the parameters to learn while the controller runs (v0.7).
void estimation_settings(App& a) {
    const auto& pn = a.model->param_names();
    const auto& sn = a.model->state_names();
    ImGui::AlignTextToFramePadding();
    ImGui::TextUnformatted("Sensors (measured, noise):");
    help_marker("Standard deviation of the Gaussian noise added to each measurement. The controller only sees the "
                "measurements. If a state is not measured or a parameter is estimated, a Kalman filter supplies the state.");
    for (std::size_t i = 0; i < sn.size(); ++i) {
        ImGui::PushID(static_cast<int>(i));
        ImGui::SameLine();
        bool on = a.mpc_measured[i] != 0;
        if (ImGui::Checkbox("##measured", &on)) a.mpc_measured[i] = on ? 1 : 0;
        ImGui::SameLine();
        ImGui::BeginDisabled(!on);
        ImGui::SetNextItemWidth(60); ImGui::InputDouble(sn[i].c_str(), &a.mpc_noise[i], 0, 0, "%.4g");
        ImGui::EndDisabled();
        ImGui::PopID();
        a.mpc_noise[i] = std::max(0.0, a.mpc_noise[i]);
        if (i % 4 == 3 && i + 1 < sn.size()) ImGui::NewLine();
    }
    ImGui::SameLine();
    ImGui::SetNextItemWidth(50); ImGui::InputInt("seed##mpc", &a.mpc_seed, 0);
    a.mpc_seed = std::max(0, a.mpc_seed);
    if (pn.empty()) return;

    a.mpc_est_param = std::clamp(a.mpc_est_param, 0, static_cast<int>(pn.size()) - 1);
    ImGui::AlignTextToFramePadding();
    ImGui::TextUnformatted("Estimate:");
    help_marker("The controller learns these parameters while it runs, starting from the model's values. Give the uncertainty "
                "of that first guess (standard deviation) and the range the estimate may take.");
    ImGui::SameLine();
    state_combo("##estparam", a.mpc_est_param, pn, 90.0f);
    ImGui::SameLine();
    const auto sel = static_cast<std::size_t>(a.mpc_est_param);
    const bool present = std::any_of(a.mpc_estimate.begin(), a.mpc_estimate.end(), [&](const auto& e) { return e.param == pn[sel]; });
    ImGui::BeginDisabled(present || a.mpc_estimate.size() >= nds::kMaxEstimated);
    if (ImGui::Button("Add##estimate")) {
        const double v = a.model->param_values()[sel], w = v != 0.0 ? std::abs(v) : 1.0;
        a.mpc_estimate.push_back({pn[sel], 0.2 * w, v - 0.5 * w, v + w});
    }
    ImGui::EndDisabled();
    for (std::size_t i = 0; i < a.mpc_estimate.size();) {
        auto& e = a.mpc_estimate[i];
        ImGui::PushID(e.param.c_str());
        ImGui::Indent();
        ImGui::AlignTextToFramePadding();
        ImGui::Text("%s  +-", e.param.c_str()); ImGui::SameLine();
        ImGui::SetNextItemWidth(70); ImGui::InputDouble("within", &e.sd, 0, 0, "%.4g"); ImGui::SameLine();
        ImGui::SetNextItemWidth(70); ImGui::InputDouble("to", &e.lo, 0, 0, "%.4g"); ImGui::SameLine();
        ImGui::SetNextItemWidth(70); ImGui::InputDouble("##hi", &e.hi, 0, 0, "%.4g"); ImGui::SameLine();
        const bool remove = ImGui::SmallButton("x");
        ImGui::Unindent();
        ImGui::PopID();
        if (remove) a.mpc_estimate.erase(a.mpc_estimate.begin() + static_cast<std::ptrdiff_t>(i));
        else ++i;
    }
}

/// One plot per estimated parameter (estimate, +-2 sd band, the plant's value), then the innovation.
void estimation_plots(App& a, const nds::RuntimeMpcResult& r, std::size_t kc) {
    const std::size_t np = r.estimated.size(), K = r.nis.size();
    std::vector<double> mid(K), lo(K), hi(K);
    for (std::size_t j = 0; j < np; ++j) {
        if (!ImPlot::BeginPlot(("Estimate of " + r.estimated[j]).c_str())) continue;
        ImPlot::SetupAxes("t", nullptr, ImPlotAxisFlags_AutoFit, ImPlotAxisFlags_AutoFit);
        ImPlot::SetupLegend(ImPlotLocation_NorthEast);   // the first seconds matter most
        for (std::size_t k = 0; k < K; ++k) {
            mid[k] = r.p_est[k * np + j];
            lo[k] = mid[k] - 2.0 * r.p_sd[k * np + j];
            hi[k] = mid[k] + 2.0 * r.p_sd[k * np + j];
        }
        const ImVec4 c = ImPlot::GetColormapColor(0);
        ImPlot::PlotShaded("+-2 sd", r.t.data(), lo.data(), hi.data(), static_cast<int>(K),
                           {ImPlotProp_FillColor, c, ImPlotProp_FillAlpha, 0.25f});
        ImPlot::PlotLine("estimate", r.t.data(), mid.data(), static_cast<int>(K), {ImPlotProp_LineColor, c});
        if (j < a.mpc_true.size())
            ImPlot::PlotInfLines("plant", &a.mpc_true[j], 1,
                                 {ImPlotProp_Flags, ImPlotInfLinesFlags_Horizontal, ImPlotProp_LineColor, ImPlot::GetColormapColor(1)});
        ImPlot::TagX(r.t[kc], ImVec4(1, 1, 1, 0.5f));
        ImPlot::EndPlot();
    }
    if (ImPlot::BeginPlot("Innovation (large: the model does not explain the sensors)")) {
        ImPlot::SetupAxes("t", nullptr, ImPlotAxisFlags_AutoFit, ImPlotAxisFlags_AutoFit);
        ImPlot::PlotLine("normalised, squared", r.t.data(), r.nis.data(), static_cast<int>(K));
        ImPlot::EndPlot();
    }
}

/// Settings of the closed-loop simulation.
void mpc_settings(App& a) {
    const auto& pn = a.model->param_names();
    ImGui::SetNextItemWidth(80); ImGui::InputDouble("horizon T##mpc", &a.opt_T, 0, 0, "%.4g"); ImGui::SameLine();
    ImGui::SetNextItemWidth(80); ImGui::InputDouble("dt##mpc", &a.opt_dt, 0, 0, "%.4g"); ImGui::SameLine();
    ImGui::BeginDisabled(a.mpc_shrinking);
    ImGui::SetNextItemWidth(80); ImGui::InputDouble("simulated time", &a.mpc_t1, 0, 0, "%.4g");
    ImGui::EndDisabled();
    ImGui::SameLine();
    ImGui::Checkbox("shrinking horizon", &a.mpc_shrinking);
    help_marker("Off: the horizon has a constant length and moves with the clock; this needs a running state cost. "
                "On: the end time is fixed at T and the simulation stops there.");
    ImGui::SetNextItemWidth(60); ImGui::InputInt("iterations per solve", &a.mpc_iters, 0); ImGui::SameLine();
    ImGui::SetNextItemWidth(60); ImGui::InputInt("steps between solves", &a.mpc_replan, 0); ImGui::SameLine();
    ImGui::Checkbox("control limits##mpc", &a.opt_limits);
    a.mpc_iters = std::max(1, a.mpc_iters);
    a.mpc_replan = std::max(1, a.mpc_replan);

    if (!pn.empty()) {
        a.mpc_plant_param = std::clamp(a.mpc_plant_param, 0, static_cast<int>(pn.size()) - 1);
        ImGui::AlignTextToFramePadding();
        ImGui::TextUnformatted("Plant differs in:");
        help_marker("The simulated plant gets these parameter values. The controller does not know: it keeps planning with "
                    "the model on the left.");
        ImGui::SameLine();
        state_combo("##plantparam", a.mpc_plant_param, pn, 90.0f);
        ImGui::SameLine();
        const auto sel = static_cast<std::size_t>(a.mpc_plant_param);
        if (ImGui::Button("Add##plant")) a.mpc_plant.emplace(pn[sel], a.model->param_values()[sel]);
        for (auto it = a.mpc_plant.begin(); it != a.mpc_plant.end();) {
            ImGui::PushID(it->first.c_str());
            ImGui::SameLine();
            ImGui::SetNextItemWidth(80); ImGui::InputDouble(it->first.c_str(), &it->second, 0, 0, "%.6g");
            ImGui::SameLine();
            const bool remove = ImGui::SmallButton("x");
            ImGui::PopID();
            if (remove) it = a.mpc_plant.erase(it);
            else ++it;
        }
    }
    ImGui::Checkbox("kick the plant", &a.mpc_kick);
    if (a.mpc_kick) {
        ImGui::SameLine(); ImGui::SetNextItemWidth(70); ImGui::InputDouble("at t0 +", &a.mpc_kick_t, 0, 0, "%.4g");
        ImGui::SameLine(); state_combo("##kickstate", a.mpc_kick_state, a.model->state_names(), 80.0f);
        ImGui::SameLine(); ImGui::SetNextItemWidth(70); ImGui::InputDouble("by", &a.mpc_kick_dx, 0, 0, "%.4g");
    }
    estimation_settings(a);
}

void draw_closed_loop(App& a) {
    ImGui::TextWrapped("Model-predictive control: at every step dt the controller re-optimises the plan from the current state "
                       "and applies its first control. The plant is integrated accurately (DP45) and may differ from the "
                       "model. This is a simulation that is played back afterwards; computing time is not simulated.");
    mpc_settings(a);
    ImGui::BeginDisabled(a.chaos_running());
    if (ImGui::Button("Simulate", ImVec2(180, 0))) a.start_mpc();
    ImGui::EndDisabled();
    ImGui::SameLine();
    chaos_status(a, ChaosKind::Mpc);
    if (!a.mpc_res || a.mpc_res->u.empty()) return;
    const auto& r = *a.mpc_res;
    const std::size_t n = r.dim, m = r.controls, K = r.u.size() / m, rows = r.t.size();

    if (ImGui::Button("Export CSV##mpc"))
        a.chaos_message = a.export_mpc_csv("mpc.csv") ? "Wrote mpc.csv (t, states, controls, controller statistics)."
                                                      : "Could not write mpc.csv.";
    ImGui::SameLine();
    ImGui::Checkbox("play##mpc", &a.mpc_play);
    ImGui::SameLine();
    ImGui::SetNextItemWidth(260);
    if (a.mpc_play) {
        a.mpc_cursor += ImGui::GetIO().DeltaTime / static_cast<float>(std::max(0.1, r.t.back() - r.t.front()));
        if (a.mpc_cursor > 1.0f) a.mpc_cursor = 0.0f;
    }
    ImGui::SliderFloat("time##mpc", &a.mpc_cursor, 0.0f, 1.0f, "");
    const std::size_t kc = std::min(rows - 1, static_cast<std::size_t>(a.mpc_cursor * static_cast<float>(rows - 1) + 0.5f));
    ImGui::SameLine();
    std::string now = "t = ";
    char b[64];
    std::snprintf(b, sizeof b, "%.3f", r.t[kc]);
    now += b;
    for (std::size_t i = 0; i < n; ++i) {
        std::snprintf(b, sizeof b, "  %s = %.4g", a.mpc_states[i].c_str(), r.x[kc * n + i]);
        now += b;
    }
    ImGui::TextUnformatted(now.c_str());

    // the stored plan in force at the cursor (the latest one made at or before it)
    const nds::RuntimeMpcPlan* plan = nullptr;
    for (const auto& p : r.plans) {
        if (p.step > kc) break;
        plan = &p;
    }
    const std::size_t plan_rows = plan ? plan->x.size() / n : 0;
    std::vector<double> plan_t(plan_rows), plan_col(plan_rows), col(rows);
    for (std::size_t i = 0; i < plan_rows; ++i) plan_t[i] = r.t.front() + static_cast<double>(plan->step + i) * r.h;
    const ImVec4 plan_color(0.75f, 0.75f, 0.75f, 0.8f);

    a.opt_px = std::clamp(a.opt_px, 0, static_cast<int>(n) - 1);
    a.opt_py = std::clamp(a.opt_py, 0, static_cast<int>(n) - 1);
    state_combo("phase x##mpc", a.opt_px, a.mpc_states); ImGui::SameLine();
    state_combo("phase y##mpc", a.opt_py, a.mpc_states);
    const auto px = static_cast<std::size_t>(a.opt_px), py = static_cast<std::size_t>(a.opt_py);

    const int plot_rows = r.nis.empty() ? 2 : 2 + static_cast<int>(r.estimated.size() + 2) / 2;
    const float row_h = std::max(180.0f, ImGui::GetContentRegionAvail().y / static_cast<float>(plot_rows) - 6.0f);
    if (!ImPlot::BeginSubplots("##mpcplots", plot_rows, 2, ImVec2(-1, static_cast<float>(plot_rows) * row_h))) return;
    if (ImPlot::BeginPlot("States: motion and current plan")) {
        ImPlot::SetupAxes("t", nullptr, ImPlotAxisFlags_AutoFit, ImPlotAxisFlags_AutoFit);
        for (std::size_t i = 0; i < n; ++i) {
            for (std::size_t k = 0; k < rows; ++k) col[k] = r.x[k * n + i];
            ImPlot::PlotLine(a.mpc_states[i].c_str(), r.t.data(), col.data(), static_cast<int>(rows));
        }
        for (std::size_t i = 0; i < n && plan; ++i) {   // one legend entry for all states of the plan
            for (std::size_t k = 0; k < plan_rows; ++k) plan_col[k] = plan->x[k * n + i];
            ImPlot::PlotLine("plan", plan_t.data(), plan_col.data(), static_cast<int>(plan_rows), {ImPlotProp_LineColor, plan_color});
        }
        ImPlot::TagX(r.t[kc], ImVec4(1, 1, 1, 0.5f));
        ImPlot::EndPlot();
    }
    if (ImPlot::BeginPlot("Phase")) {
        ImPlot::SetupAxes(a.mpc_states[px].c_str(), a.mpc_states[py].c_str(), ImPlotAxisFlags_AutoFit, ImPlotAxisFlags_AutoFit);
        const int stride = static_cast<int>(n * sizeof(double));
        ImPlot::PlotLine("motion", &r.x[px], &r.x[py], static_cast<int>(rows), {ImPlotProp_Stride, stride});
        if (plan)
            ImPlot::PlotLine("plan", &plan->x[px], &plan->x[py], static_cast<int>(plan_rows),
                             {ImPlotProp_Stride, stride, ImPlotProp_LineColor, plan_color});
        const double cx = r.x[kc * n + px], cy = r.x[kc * n + py];
        ImPlot::PlotScatter("now", &cx, &cy, 1);
        ImPlot::EndPlot();
    }
    if (ImPlot::BeginPlot("Controls")) {
        setup_control_axes(m, a.mpc_lo, a.mpc_hi);
        for (std::size_t j = 0; j < m; ++j) {
            for (std::size_t k = 0; k < rows; ++k) col[k] = r.u[std::min(k, K - 1) * m + j];
            ImPlot::PlotStairs(a.mpc_controls[j].c_str(), r.t.data(), col.data(), static_cast<int>(rows));
            if (j < a.mpc_lo.size() && std::isfinite(a.mpc_lo[j]) && std::isfinite(a.mpc_hi[j])) {
                const double lims[2] = {a.mpc_lo[j], a.mpc_hi[j]};
                ImPlot::PlotInfLines(("limits " + a.mpc_controls[j]).c_str(), lims, 2,
                                     {ImPlotProp_Flags, ImPlotInfLinesFlags_Horizontal});
            }
        }
        ImPlot::TagX(r.t[kc], ImVec4(1, 1, 1, 0.5f));
        ImPlot::EndPlot();
    }
    if (ImPlot::BeginPlot("Solve time per step")) {
        ImPlot::SetupAxes("t", "ms", ImPlotAxisFlags_AutoFit, ImPlotAxisFlags_AutoFit);
        ImPlot::SetupAxisScale(ImAxis_Y1, ImPlotScale_Log10);
        std::vector<double> ts, ms;
        for (std::size_t k = 0; k < r.steps.size(); ++k)
            if (r.steps[k].solve_ms > 0.0) { ts.push_back(r.t[k]); ms.push_back(r.steps[k].solve_ms); }
        ImPlot::PlotLine("solve", ts.data(), ms.data(), static_cast<int>(ts.size()));
        const double limit = 1000.0 * r.h;   // slower than this could not run in real time
        ImPlot::PlotInfLines("control step", &limit, 1, {ImPlotProp_Flags, ImPlotInfLinesFlags_Horizontal});
        ImPlot::EndPlot();
    }
    if (!r.nis.empty()) estimation_plots(a, r, kc);
    ImPlot::EndSubplots();
}

} // namespace

void draw_optimise(App& a) {
    if (!a.model) { ImGui::TextUnformatted("Fix the model first."); return; }
    if (a.model->num_controls() == 0) {
        ImGui::TextWrapped("This tab optimises control inputs with iLQR (Li & Todorov 2004; regularisation and line "
                           "search of Tassa, Erez & Todorov 2012; control limits by the box QP of Tassa, Mansard & "
                           "Todorov 2014). The model needs control inputs and a cost, for example:");
        ImGui::TextUnformatted("    control u in [-2, 2]\n    cost running = 1e-5*u^2\n    cost final = (th - pi)^2 + w^2\n"
                               "    horizon T = 6, dt = 0.01");
        ImGui::TextWrapped("The examples pendulum_swingup, double_pendulum_swingup, pendulum_mpc and pendulum_adaptive are set up this way.");
        return;
    }
    if (ImGui::BeginTabBar("optviews")) {
        const int sel = a.select_opt_view;
        a.select_opt_view = -1;
        if (ImGui::BeginTabItem("Plan (iLQR)", nullptr, tab_flags_for(sel, 0))) {
            draw_plan(a);
            ImGui::EndTabItem();
        }
        if (ImGui::BeginTabItem("Closed loop (MPC)", nullptr, tab_flags_for(sel, 1))) {
            draw_closed_loop(a);
            ImGui::EndTabItem();
        }
        ImGui::EndTabBar();
    }
}

void draw(App& a) {
    a.pull_data();
    a.pull_chaos();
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
        if (ImGui::BeginTabItem("Lyapunov", nullptr, tab_flags_for(sel, 4))) {
            draw_lyapunov(a);
            ImGui::EndTabItem();
        }
        if (ImGui::BeginTabItem("Poincar\xC3\xA9", nullptr, tab_flags_for(sel, 5))) {
            draw_section(a);
            ImGui::EndTabItem();
        }
        if (ImGui::BeginTabItem("Bifurcation", nullptr, tab_flags_for(sel, 6))) {
            draw_bifurcation(a);
            ImGui::EndTabItem();
        }
        if (ImGui::BeginTabItem("Optimise", nullptr, tab_flags_for(sel, 7))) {
            draw_optimise(a);
            ImGui::EndTabItem();
        }
        ImGui::EndTabBar();
    }
    ImGui::EndChild();
    ImGui::End();
}

} // namespace studio
