// SPDX-License-Identifier: MIT
#pragma once
/// \file expr/model.hpp
/// Compiles a parsed model into a flat stack-machine tape and evaluates it (v0.3).
///
/// The evaluator `Model::eval<T>` is a template on the scalar type, exactly like the
/// hand-written systems in systems.hpp. With T = double it gives f(t, x); with
/// T = Dual<double> it gives exact directional derivatives, so typed-in models get exact
/// Jacobians (implicit solvers, stability analysis) with no symbolic algebra. Forward-mode AD
/// applies to any program made of differentiable elementary operations (Baydin, Pearlmutter,
/// Radul & Siskind, "Automatic differentiation in machine learning: a survey", arXiv:1502.05767).

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <map>
#include <memory>
#include <numbers>
#include <set>
#include <string>
#include <string_view>
#include <type_traits>
#include <vector>

#include "../autodiff.hpp"
#include "parser.hpp"

namespace nds::expr {

inline constexpr std::size_t kMaxStack = 64;   ///< evaluation stack depth limit
inline constexpr std::size_t kMaxLets = 64;    ///< number of 'let' definitions
inline constexpr std::size_t kMaxControls = 4; ///< number of 'control' inputs (v0.5)

enum class Op : std::uint8_t { Const, State, Control, Time, Let, Neg, Add, Sub, Mul, Div, PowInt, PowConst, Pow, Fn1, Fn2,
                               StoreLet, StoreOut };

struct Instr {
    Op op;
    Fn fn = Fn::Sin;
    std::uint32_t idx = 0;   ///< state / control / let / output index, or the integer exponent (PowInt, as int32)
    double c = 0.0;          ///< constant (Const, PowConst)
};

namespace detail {
inline double value_of(double v) { return v; }
template <class T> double value_of(const Dual<T>& v) { return value_of(v.v); }

template <class T>
T fn1(Fn f, const T& a) {
    using std::sin; using std::cos; using std::tan; using std::exp; using std::log; using std::sqrt;
    using std::abs; using std::tanh; using std::sinh; using std::cosh; using std::asin; using std::acos; using std::atan;
    switch (f) {
        case Fn::Sin: return sin(a);
        case Fn::Cos: return cos(a);
        case Fn::Tan: return tan(a);
        case Fn::Exp: return exp(a);
        case Fn::Log: return log(a);
        case Fn::Sqrt: return sqrt(a);
        case Fn::Abs: return abs(a);
        case Fn::Tanh: return tanh(a);
        case Fn::Sinh: return sinh(a);
        case Fn::Cosh: return cosh(a);
        case Fn::Asin: return asin(a);
        case Fn::Acos: return acos(a);
        case Fn::Atan: return atan(a);
        case Fn::Sign: {   // derivative 0 (undefined at 0)
            const double v = value_of(a);
            return T(v > 0 ? 1.0 : (v < 0 ? -1.0 : 0.0));
        }
        default: return a;
    }
}

template <class T>
T fn2(Fn f, const T& a, const T& b) {
    using std::atan2; using std::pow;
    switch (f) {
        case Fn::Atan2: return atan2(a, b);
        case Fn::Min: return value_of(b) < value_of(a) ? b : a;   // derivative of the active branch
        case Fn::Max: return value_of(a) < value_of(b) ? b : a;
        case Fn::Pow: return pow(a, b);
        default: return a;
    }
}

template <class T>
T pow_int(T x, long n) {
    if (n < 0) return T(1.0) / pow_int(x, -n);
    T r(1.0);
    while (n) {
        if (n & 1) r *= x;
        n >>= 1;
        if (n) x *= x;
    }
    return r;
}
/// Fixed-size work memory that is not cleared (v0.8). std::array<Dual, n> would set all n slots to
/// zero before every evaluation, however few are used. A slot must be put() before it is read.
template <class T, std::size_t Size>
class Slots {
    static_assert(std::is_trivially_copyable_v<T> && std::is_trivially_destructible_v<T>);

public:
    Slots() {}   // NOLINT: raw_ is left uninitialised on purpose
    void put(std::size_t i, const T& v) { std::construct_at(data() + i, v); }
    T& operator[](std::size_t i) { return data()[i]; }

private:
    T* data() { return reinterpret_cast<T*>(raw_); }
    alignas(T) std::byte raw_[Size * sizeof(T)];
};
} // namespace detail

/// Which second derivatives of a cost can be non-zero (v0.8). Variables are the states, then the
/// controls. An entry may be reported although it is zero, but never the reverse.
struct HessianPattern {
    std::uint64_t vars = 0;                 ///< bit i: the cost depends on variable i
    std::array<std::uint64_t, 64> rows{};   ///< bit j of rows[i]: d2/dz_i dz_j can be non-zero
    bool dense = false;                     ///< more than 64 variables: nothing is known

    bool gradient(std::size_t i) const { return dense || ((vars >> i) & 1U) != 0; }
    bool hessian(std::size_t i, std::size_t j) const { return dense || ((rows[i] >> j) & 1U) != 0; }
};

/// A compiled model. Immutable after compile(); safe to evaluate from several threads.
class Model {
public:
    /// Compile model source. `param_overrides` replace the values given in the source
    /// (an override for an undeclared parameter is an error). Throws CompileError.
    ///
    /// Parameters named in `free` are not folded into constants but stay variables (v0.7, for
    /// parameter estimation): eval() reads them from u, after the controls, so u must then point to
    /// num_controls() + free.size() values. Other parameters, limits, the horizon and initial
    /// values must not depend on them.
    static Model compile(std::string_view src, const std::map<std::string, double>& param_overrides = {},
                         const std::vector<std::string>& free = {}) {
        Model m;
        m.source_ = std::string(src);
        m.free_ = free;
        const Program prog = parse(src);
        m.build(prog, param_overrides);
        return m;
    }

    std::size_t dim() const noexcept { return states_.size(); }
    const std::vector<std::string>& state_names() const noexcept { return states_; }
    const std::vector<std::string>& param_names() const noexcept { return param_names_; }
    const std::vector<double>& param_values() const noexcept { return param_values_; }
    const std::vector<double>& initial_state() const noexcept { return x0_; }
    const std::vector<Diagnostic>& warnings() const noexcept { return warnings_; }
    const std::string& source() const noexcept { return source_; }
    bool depends_on_time() const noexcept { return uses_time_; }
    std::size_t tape_size() const noexcept { return tape_.size(); }

    /// States that equation i depends on (directly or through lets).
    const std::set<std::size_t>& dependencies(std::size_t i) const { return deps_[i]; }

    /// Partitioned form q' = g(p), p' = F(q) with q = first half, p = second half of the
    /// states, and no explicit t: Verlet / Forest-Ruth can then be applied.
    bool partitioned() const noexcept { return partitioned_; }

    // ---- trajectory optimisation (v0.5) ------------------------------------------------
    std::size_t num_controls() const noexcept { return controls_.size(); }
    const std::vector<std::string>& control_names() const noexcept { return controls_; }
    const std::vector<double>& control_lo() const noexcept { return u_lo_; }   ///< -inf when unlimited
    const std::vector<double>& control_hi() const noexcept { return u_hi_; }   ///< +inf when unlimited
    bool has_running_cost() const noexcept { return !running_tape_.empty(); }
    bool has_final_cost() const noexcept { return !final_tape_.empty(); }
    bool has_horizon() const noexcept { return has_horizon_; }
    double horizon_T() const noexcept { return horizon_T_; }    ///< default 5 when not given
    double horizon_dt() const noexcept { return horizon_dt_; }  ///< default 0.01 when not given

    /// dx = f(t, x) with every control set to 0. x and dx point to dim() values.
    template <class T>
    void eval(double t, const T* x, T* dx) const { eval(t, x, static_cast<const T*>(nullptr), dx); }

    /// dx = f(t, x, u). u points to num_controls() values (nullptr = all zero).
    template <class T>
    void eval(double t, const T* x, const T* u, T* dx) const { exec(tape_, t, x, u, dx); }

    /// Running cost l(t, x, u) (0 when the model has none).
    template <class T>
    T eval_running_cost(double t, const T* x, const T* u) const {
        if (running_tape_.empty()) return T(0.0);
        T out[1] = {T(0.0)};
        exec(running_tape_, t, x, u, out);
        return out[0];
    }

    /// Terminal cost phi(t, x) (0 when the model has none). Controls are not available.
    template <class T>
    T eval_final_cost(double t, const T* x) const {
        if (final_tape_.empty()) return T(0.0);
        T out[1] = {T(0.0)};
        exec(final_tape_, t, x, static_cast<const T*>(nullptr), out);
        return out[0];
    }

    /// Structure of the costs' derivatives (v0.8), so that solvers can skip entries that are always 0.
    const HessianPattern& running_cost_pattern() const noexcept { return running_pattern_; }
    const HessianPattern& final_cost_pattern() const noexcept { return final_pattern_; }
    std::size_t running_tape_size() const noexcept { return running_tape_.size(); }
    std::size_t final_tape_size() const noexcept { return final_tape_.size(); }

private:
    template <class T>
    static void exec(const std::vector<Instr>& tape, double t, const T* x, const T* u, T* dx) {
        detail::Slots<T, kMaxLets> lets;
        detail::Slots<T, kMaxStack> st;
        std::size_t sp = 0;
        for (const Instr& in : tape) {
            switch (in.op) {
                case Op::Const: st.put(sp++, T(in.c)); break;
                case Op::State: st.put(sp++, x[in.idx]); break;
                case Op::Control: st.put(sp++, u ? u[in.idx] : T(0.0)); break;
                case Op::Time: st.put(sp++, T(t)); break;
                case Op::Let: st.put(sp++, lets[in.idx]); break;
                case Op::Neg: st[sp - 1] = -st[sp - 1]; break;
                case Op::Add: --sp; st[sp - 1] = st[sp - 1] + st[sp]; break;
                case Op::Sub: --sp; st[sp - 1] = st[sp - 1] - st[sp]; break;
                case Op::Mul: --sp; st[sp - 1] = st[sp - 1] * st[sp]; break;
                case Op::Div: --sp; st[sp - 1] = st[sp - 1] / st[sp]; break;
                case Op::PowInt: st[sp - 1] = detail::pow_int(st[sp - 1], static_cast<std::int32_t>(in.idx)); break;
                case Op::PowConst: { using std::pow; st[sp - 1] = pow(st[sp - 1], in.c); break; }
                case Op::Pow: --sp; st[sp - 1] = detail::fn2(Fn::Pow, st[sp - 1], st[sp]); break;
                case Op::Fn1: st[sp - 1] = detail::fn1(in.fn, st[sp - 1]); break;
                case Op::Fn2: --sp; st[sp - 1] = detail::fn2(in.fn, st[sp - 1], st[sp]); break;
                case Op::StoreLet: lets.put(in.idx, st[--sp]); break;
                case Op::StoreOut: dx[in.idx] = st[--sp]; break;
            }
        }
    }

    // ---- compilation ------------------------------------------------------------------
    enum class Sym { State, Param, Let, Time, Pi, Control, Free };

    struct Resolved {
        Sym kind;
        std::size_t idx = 0;
    };

    void build(const Program& p, const std::map<std::string, double>& overrides) {
        std::vector<Diagnostic> errs;
        auto err = [&](SourcePos pos, std::string msg) { errs.push_back({pos, std::move(msg), false}); };
        std::map<std::string, Resolved> sym;
        std::map<std::string, SourcePos> declared_at;
        sym["t"] = {Sym::Time};
        sym["pi"] = {Sym::Pi};

        auto declare = [&](const std::string& name, SourcePos pos, Resolved r, const char* what) {
            if (name == "t" || name == "pi") { err(pos, "'" + name + "' is reserved and cannot be used as a " + what); return false; }
            if (find_function(name)) { err(pos, "'" + name + "' is a function name and cannot be used as a " + what); return false; }
            if (is_keyword(name)) { err(pos, "'" + name + "' is a keyword"); return false; }
            auto it = sym.find(name);
            if (it != sym.end()) {
                const auto at = declared_at[name];
                err(pos, "'" + name + "' is already defined (line " + std::to_string(at.line) + ")");
                return false;
            }
            sym[name] = r;
            declared_at[name] = pos;
            return true;
        };

        // states: one per equation, in equation order
        for (const auto& e : p.equations)
            if (declare(e.name, e.pos, {Sym::State, states_.size()}, "state")) states_.push_back(e.name);
        if (p.equations.empty()) err({1, 1}, "the model has no equations (write e.g. x' = -x)");

        // controls (v0.5): in declaration order
        for (const auto& c : p.controls) {
            if (controls_.size() >= kMaxControls) {
                err(c.pos, "too many controls (limit " + std::to_string(kMaxControls) + ")");
                break;
            }
            if (declare(c.name, c.pos, {Sym::Control, controls_.size()}, "control")) controls_.push_back(c.name);
        }

        // params: evaluated in order; may use earlier params and pi
        for (const auto& a : p.params) {
            double v = 0.0;
            if (const_eval(p, a.expr, sym, v, errs, "a parameter value")) {
                const auto fr = std::find(free_.begin(), free_.end(), a.name);
                const Resolved res = fr == free_.end()
                                         ? Resolved{Sym::Param, param_values_.size()}
                                         : Resolved{Sym::Free, controls_.size() + static_cast<std::size_t>(fr - free_.begin())};
                if (declare(a.name, a.pos, res, "parameter")) {
                    param_names_.push_back(a.name);
                    param_values_.push_back(v);
                }
            } else {
                declare(a.name, a.pos, {Sym::Param, param_values_.size()}, "parameter");
                param_names_.push_back(a.name);
                param_values_.push_back(0.0);
            }
            // apply an override immediately so later params see it
            if (auto o = overrides.find(a.name); o != overrides.end() && !param_values_.empty() && param_names_.back() == a.name)
                param_values_.back() = o->second;
        }
        for (const auto& [name, v] : overrides) {
            (void)v;
            bool found = false;
            for (const auto& n : param_names_) found = found || n == name;
            if (!found) err({1, 1}, "override for unknown parameter '" + name + "'");
        }
        for (const auto& name : free_)
            if (std::find(param_names_.begin(), param_names_.end(), name) == param_names_.end())
                err({1, 1}, "unknown parameter '" + name + "'");

        // control limits: constant expressions (params, pi)
        u_lo_.assign(controls_.size(), -std::numeric_limits<double>::infinity());
        u_hi_.assign(controls_.size(), std::numeric_limits<double>::infinity());
        for (std::size_t i = 0, ci = 0; i < p.controls.size() && ci < controls_.size(); ++i) {
            const auto& c = p.controls[i];
            if (c.name != controls_[ci]) continue;   // a rejected duplicate
            if (c.lo >= 0) {
                double lo = 0.0, hi = 0.0;
                const bool ok = const_eval(p, c.lo, sym, lo, errs, "a control limit") &
                                const_eval(p, c.hi, sym, hi, errs, "a control limit");
                if (ok && !(lo < hi)) err(c.pos, "the limits of '" + c.name + "' must satisfy lower < upper");
                else if (ok) { u_lo_[ci] = lo; u_hi_[ci] = hi; }
            }
            ++ci;
        }

        // horizon: T = ..., dt = ... (constant expressions)
        for (const auto& a : p.horizon) {
            double v = 0.0;
            if (a.name != "T" && a.name != "dt") { err(a.pos, "horizon takes T = ... and dt = ..., not '" + a.name + "'"); continue; }
            if (!const_eval(p, a.expr, sym, v, errs, "a horizon value")) continue;
            if (!(v > 0.0)) { err(a.pos, "'" + a.name + "' must be positive"); continue; }
            (a.name == "T" ? horizon_T_ : horizon_dt_) = v;
            has_horizon_ = true;
        }
        if (horizon_dt_ > horizon_T_) err(p.horizon.empty() ? SourcePos{1, 1} : p.horizon.front().pos, "dt must not exceed T");
        if (horizon_T_ / horizon_dt_ > 1e6) err(p.horizon.empty() ? SourcePos{1, 1} : p.horizon.front().pos, "T / dt is above 10^6 steps");

        // lets: in order; may use states, controls, t, params, earlier lets
        std::vector<std::set<std::size_t>> let_deps;
        std::vector<bool> let_time;
        std::vector<std::vector<Instr>> let_code;             // one piece of tape per let
        std::vector<std::vector<bool>> let_needs;             // the lets it uses, directly or not
        for (const auto& a : p.lets) {
            if (let_deps.size() >= kMaxLets) { err(a.pos, "too many 'let' definitions (limit " + std::to_string(kMaxLets) + ")"); break; }
            std::set<std::size_t> d;
            bool tm = false;
            const std::size_t before = errs.size();
            check_names(p, a.expr, sym, errs, d, tm, let_deps, let_time);
            std::vector<bool> needs(let_deps.size(), false);
            if (errs.size() == before) {
                mark_lets(p, a.expr, sym, let_needs, needs);
                std::size_t depth = 0, maxd = 0;
                emit(p, a.expr, sym, depth, maxd);
                if (maxd > kMaxStack) err(a.pos, "expression too complex (stack depth)");
                tape_.push_back({Op::StoreLet, Fn::Sin, static_cast<std::uint32_t>(let_deps.size()), 0.0});
            }
            const std::size_t li = let_deps.size();
            let_deps.push_back(d);
            let_time.push_back(tm);
            let_ctrl_.push_back(uses_control(p, a.expr, sym));
            let_code.push_back(std::move(tape_));
            tape_.clear();
            let_needs.push_back(std::move(needs));
            declare(a.name, a.pos, {Sym::Let, li}, "let name");
        }
        // Every tape starts with the lets it needs and no others (v0.8), so a cost does not
        // evaluate the dynamics' helpers or the reverse.
        auto with_lets = [&](const std::vector<bool>& used, const std::vector<Instr>& body) {
            std::vector<Instr> out;
            for (std::size_t i = 0; i < used.size(); ++i)
                if (used[i]) out.insert(out.end(), let_code[i].begin(), let_code[i].end());
            out.insert(out.end(), body.begin(), body.end());
            return out;
        };

        // equations
        deps_.resize(states_.size());
        std::vector<bool> f_lets(let_code.size(), false);
        for (std::size_t i = 0; i < p.equations.size() && i < states_.size(); ++i) {
            const auto& e = p.equations[i];
            bool tm = false;
            const std::size_t before = errs.size();
            check_names(p, e.expr, sym, errs, deps_[i], tm, let_deps, let_time);
            uses_time_ = uses_time_ || tm;
            if (errs.size() == before) {
                std::size_t depth = 0, maxd = 0;
                emit(p, e.expr, sym, depth, maxd);
                mark_lets(p, e.expr, sym, let_needs, f_lets);
                if (maxd > kMaxStack) err(e.pos, "expression too complex (stack depth)");
                tape_.push_back({Op::StoreOut, Fn::Sin, static_cast<std::uint32_t>(i), 0.0});
            }
        }

        tape_ = with_lets(f_lets, tape_);

        for (const auto& e : p.equations) uses_controls_ = uses_controls_ || uses_control(p, e.expr, sym);

        // costs (v0.5): separate tapes
        auto compile_cost = [&](const CostDecl& c, std::vector<Instr>& into, bool allow_u, const char* what) {
            if (c.expr < 0) return;
            std::set<std::size_t> d;
            bool tm = false;
            const std::size_t before = errs.size();
            check_names(p, c.expr, sym, errs, d, tm, let_deps, let_time);
            if (errs.size() != before) return;
            if (!allow_u && uses_control(p, c.expr, sym)) {
                err(c.pos, std::string("the ") + what + " cannot depend on a control");
                return;
            }
            std::swap(tape_, into);
            std::size_t depth = 0, maxd = 0;
            emit(p, c.expr, sym, depth, maxd);
            if (maxd > kMaxStack) err(c.pos, "expression too complex (stack depth)");
            tape_.push_back({Op::StoreOut, Fn::Sin, 0, 0.0});
            std::swap(tape_, into);
            std::vector<bool> used(let_code.size(), false);
            mark_lets(p, c.expr, sym, let_needs, used);
            into = with_lets(used, into);
        };
        compile_cost(p.cost_running, running_tape_, true, "running cost");
        compile_cost(p.cost_final, final_tape_, false, "final cost");
        running_pattern_ = hessian_pattern(running_tape_);
        final_pattern_ = hessian_pattern(final_tape_);
        if ((p.cost_running.expr >= 0 || p.cost_final.expr >= 0) && controls_.empty())
            warnings_.push_back({p.cost_running.expr >= 0 ? p.cost_running.pos : p.cost_final.pos,
                                 "a cost is given but the model has no control", true});

        // initial values
        x0_.assign(states_.size(), 0.0);
        std::vector<bool> has_init(states_.size(), false);
        for (const auto& a : p.inits) {
            auto it = sym.find(a.name);
            if (it == sym.end() || it->second.kind != Sym::State) {
                err(a.pos, "init for '" + a.name + "', which is not a state (states are the names with an equation x' = ...)");
                continue;
            }
            const std::size_t si = it->second.idx;
            if (has_init[si]) { err(a.pos, "initial value of '" + a.name + "' given twice"); continue; }
            has_init[si] = true;
            double v = 0.0;
            if (const_eval(p, a.expr, sym, v, errs, "an initial value")) x0_[si] = v;
        }
        for (std::size_t i = 0; i < states_.size(); ++i)
            if (!has_init[i]) warnings_.push_back({p.equations[i].pos, "no initial value for '" + states_[i] + "'; using 0", true});

        if (!errs.empty()) throw CompileError(std::move(errs));

        // partitioned structure q' = g(p), p' = F(q)
        const std::size_t n = states_.size();
        partitioned_ = !uses_time_ && !uses_controls_ && n % 2 == 0 && n > 0;
        for (std::size_t i = 0; i < n && partitioned_; ++i)
            for (std::size_t d : deps_[i])
                if ((i < n / 2) == (d < n / 2)) { partitioned_ = false; break; }
    }

    /// Name check + dependency collection for an expression that may use states, t, lets.
    void check_names(const Program& p, int id, const std::map<std::string, Resolved>& sym, std::vector<Diagnostic>& errs,
                     std::set<std::size_t>& deps, bool& uses_t, const std::vector<std::set<std::size_t>>& let_deps,
                     const std::vector<bool>& let_time) const {
        const Node& n = p.nodes[static_cast<std::size_t>(id)];
        if (n.kind == Node::Var) {
            auto it = sym.find(n.name);
            if (it == sym.end()) {
                errs.push_back({n.pos, "unknown name '" + n.name + "' (declare it with param, let, or an equation " + n.name + "' = ...)", false});
                return;
            }
            switch (it->second.kind) {
                case Sym::State: deps.insert(it->second.idx); break;
                case Sym::Time: uses_t = true; break;
                case Sym::Let:
                    deps.insert(let_deps[it->second.idx].begin(), let_deps[it->second.idx].end());
                    uses_t = uses_t || let_time[it->second.idx];
                    break;
                default: break;
            }
            return;
        }
        if (n.a >= 0) check_names(p, n.a, sym, errs, deps, uses_t, let_deps, let_time);
        if (n.b >= 0) check_names(p, n.b, sym, errs, deps, uses_t, let_deps, let_time);
    }

    /// Does the expression use a control, directly or through a let?
    bool uses_control(const Program& p, int id, const std::map<std::string, Resolved>& sym) const {
        const Node& n = p.nodes[static_cast<std::size_t>(id)];
        if (n.kind == Node::Var) {
            auto it = sym.find(n.name);
            if (it == sym.end()) return false;
            if (it->second.kind == Sym::Control) return true;
            return it->second.kind == Sym::Let && it->second.idx < let_ctrl_.size() && let_ctrl_[it->second.idx];
        }
        return (n.a >= 0 && uses_control(p, n.a, sym)) || (n.b >= 0 && uses_control(p, n.b, sym));
    }

    /// Mark the lets an expression uses, with the ones those use.
    static void mark_lets(const Program& p, int id, const std::map<std::string, Resolved>& sym,
                          const std::vector<std::vector<bool>>& let_needs, std::vector<bool>& used) {
        const Node& n = p.nodes[static_cast<std::size_t>(id)];
        if (n.kind == Node::Var) {
            const Resolved& r = sym.at(n.name);
            if (r.kind != Sym::Let) return;
            used[r.idx] = true;
            for (std::size_t i = 0; i < let_needs[r.idx].size(); ++i)
                if (let_needs[r.idx][i]) used[i] = true;
            return;
        }
        if (n.a >= 0) mark_lets(p, n.a, sym, let_needs, used);
        if (n.b >= 0) mark_lets(p, n.b, sym, let_needs, used);
    }

    /// Walk through a cost tape with sets of variables instead of values and collect the pairs that
    /// an operation combines nonlinearly: the forward Hessian sparsity of Bell & Kristensen,
    /// arXiv:2111.05207, Algorithm 5 (after Walther, ACM TOMS 34(1), 2008).
    HessianPattern hessian_pattern(const std::vector<Instr>& tape) const {
        HessianPattern h;
        if (states_.size() + controls_.size() + free_.size() > 64) { h.dense = true; return h; }
        using Set = std::uint64_t;
        std::array<Set, kMaxLets> lets{};
        std::array<Set, kMaxStack> st{};
        std::size_t sp = 0;
        auto combine = [&](Set a, Set b) {   // every variable of a with every variable of b
            for (std::size_t i = 0; i < 64; ++i) {
                if ((a >> i) & 1U) h.rows[i] |= b;
                if ((b >> i) & 1U) h.rows[i] |= a;
            }
        };
        for (const Instr& in : tape) {
            switch (in.op) {
                case Op::Const: case Op::Time: st[sp++] = 0; break;
                case Op::State: st[sp++] = Set{1} << in.idx; break;
                case Op::Control: st[sp++] = Set{1} << (states_.size() + in.idx); break;
                case Op::Let: st[sp++] = lets[in.idx]; break;
                case Op::Neg: break;
                case Op::Add: case Op::Sub: --sp; st[sp - 1] |= st[sp]; break;
                case Op::Mul: --sp; combine(st[sp - 1], st[sp]); st[sp - 1] |= st[sp]; break;
                case Op::Div:
                    --sp;
                    combine(st[sp - 1], st[sp]);
                    combine(st[sp], st[sp]);
                    st[sp - 1] |= st[sp];
                    break;
                case Op::PowInt:
                    if (in.idx == 0) st[sp - 1] = 0;
                    else if (in.idx != 1) combine(st[sp - 1], st[sp - 1]);
                    break;
                case Op::PowConst: combine(st[sp - 1], st[sp - 1]); break;
                case Op::Fn1:
                    if (in.fn == Fn::Sign) st[sp - 1] = 0;                               // derivative 0
                    else if (in.fn != Fn::Abs) combine(st[sp - 1], st[sp - 1]);          // abs: linear on each side
                    break;
                case Op::Pow: case Op::Fn2:
                    --sp;
                    st[sp - 1] |= st[sp];
                    if (in.op == Op::Pow || (in.fn != Fn::Min && in.fn != Fn::Max)) combine(st[sp - 1], st[sp - 1]);
                    break;
                case Op::StoreLet: lets[in.idx] = st[--sp]; break;
                case Op::StoreOut: h.vars |= st[--sp]; break;
            }
        }
        return h;
    }

    /// Is the subtree constant (numbers, params, pi only)?
    bool is_const(const Program& p, int id, const std::map<std::string, Resolved>& sym) const {
        const Node& n = p.nodes[static_cast<std::size_t>(id)];
        if (n.kind == Node::Num) return true;
        if (n.kind == Node::Var) {
            auto it = sym.find(n.name);
            return it != sym.end() && (it->second.kind == Sym::Param || it->second.kind == Sym::Pi);
        }
        return (n.a < 0 || is_const(p, n.a, sym)) && (n.b < 0 || is_const(p, n.b, sym));
    }

    /// Evaluate a constant subtree with double arithmetic (same operations as the tape).
    double fold(const Program& p, int id, const std::map<std::string, Resolved>& sym) const {
        const Node& n = p.nodes[static_cast<std::size_t>(id)];
        switch (n.kind) {
            case Node::Num: return n.value;
            case Node::Var: {
                const auto& r = sym.at(n.name);
                return r.kind == Sym::Pi ? std::numbers::pi : param_values_[r.idx];
            }
            case Node::Neg: return -fold(p, n.a, sym);
            case Node::Add: return fold(p, n.a, sym) + fold(p, n.b, sym);
            case Node::Sub: return fold(p, n.a, sym) - fold(p, n.b, sym);
            case Node::Mul: return fold(p, n.a, sym) * fold(p, n.b, sym);
            case Node::Div: return fold(p, n.a, sym) / fold(p, n.b, sym);
            case Node::Pow: {
                const double e = fold(p, n.b, sym);
                const double base = fold(p, n.a, sym);
                if (e == std::round(e) && std::abs(e) <= 64.0) return detail::pow_int(base, static_cast<long>(e));
                return std::pow(base, e);
            }
            case Node::Call: {
                const FnInfo* f = find_function(n.name);
                if (f->arity == 1) return detail::fn1(f->fn, fold(p, n.a, sym));
                return detail::fn2(f->fn, fold(p, n.a, sym), fold(p, n.b, sym));
            }
        }
        return 0.0;
    }

    bool const_eval(const Program& p, int id, const std::map<std::string, Resolved>& sym, double& out,
                    std::vector<Diagnostic>& errs, const char* what) const {
        bool ok = true;
        check_const_names(p, id, sym, errs, what, ok);
        if (ok) out = fold(p, id, sym);
        if (ok && !std::isfinite(out)) {
            errs.push_back({p.nodes[static_cast<std::size_t>(id)].pos, std::string(what) + " is not a finite number", false});
            ok = false;
        }
        return ok;
    }

    void check_const_names(const Program& p, int id, const std::map<std::string, Resolved>& sym, std::vector<Diagnostic>& errs,
                           const char* what, bool& ok) const {
        const Node& n = p.nodes[static_cast<std::size_t>(id)];
        if (n.kind == Node::Var) {
            auto it = sym.find(n.name);
            if (it == sym.end()) {
                errs.push_back({n.pos, "unknown name '" + n.name + "' in " + what + " (parameters must be defined before use)", false});
                ok = false;
            } else if (it->second.kind == Sym::Free) {
                errs.push_back({n.pos, std::string(what) + " cannot depend on '" + n.name + "', which is estimated online", false});
                ok = false;
            } else if (it->second.kind != Sym::Param && it->second.kind != Sym::Pi) {   // states, controls, lets, t
                errs.push_back({n.pos, std::string(what) + " must be a constant; '" + n.name + "' is not a parameter", false});
                ok = false;
            }
            return;
        }
        if (n.a >= 0) check_const_names(p, n.a, sym, errs, what, ok);
        if (n.b >= 0) check_const_names(p, n.b, sym, errs, what, ok);
    }

    void push(Instr in, std::size_t& depth, std::size_t& maxd, int delta) {
        tape_.push_back(in);
        depth = static_cast<std::size_t>(static_cast<long>(depth) + delta);
        if (depth > maxd) maxd = depth;
    }

    void emit(const Program& p, int id, const std::map<std::string, Resolved>& sym, std::size_t& depth, std::size_t& maxd) {
        if (is_const(p, id, sym)) { push({Op::Const, Fn::Sin, 0, fold(p, id, sym)}, depth, maxd, +1); return; }
        const Node& n = p.nodes[static_cast<std::size_t>(id)];
        switch (n.kind) {
            case Node::Var: {
                const auto& r = sym.at(n.name);
                if (r.kind == Sym::State) push({Op::State, Fn::Sin, static_cast<std::uint32_t>(r.idx), 0.0}, depth, maxd, +1);
                else if (r.kind == Sym::Control || r.kind == Sym::Free) push({Op::Control, Fn::Sin, static_cast<std::uint32_t>(r.idx), 0.0}, depth, maxd, +1);
                else if (r.kind == Sym::Time) push({Op::Time}, depth, maxd, +1);
                else push({Op::Let, Fn::Sin, static_cast<std::uint32_t>(r.idx), 0.0}, depth, maxd, +1);
                return;
            }
            case Node::Neg: emit(p, n.a, sym, depth, maxd); push({Op::Neg}, depth, maxd, 0); return;
            case Node::Add: case Node::Sub: case Node::Mul: case Node::Div: {
                emit(p, n.a, sym, depth, maxd);
                emit(p, n.b, sym, depth, maxd);
                const Op op = n.kind == Node::Add ? Op::Add : n.kind == Node::Sub ? Op::Sub : n.kind == Node::Mul ? Op::Mul : Op::Div;
                push({op}, depth, maxd, -1);
                return;
            }
            case Node::Pow: {
                emit(p, n.a, sym, depth, maxd);
                if (is_const(p, n.b, sym)) {
                    const double e = fold(p, n.b, sym);
                    if (e == std::round(e) && std::abs(e) <= 64.0)
                        push({Op::PowInt, Fn::Sin, static_cast<std::uint32_t>(static_cast<std::int32_t>(e)), 0.0}, depth, maxd, 0);
                    else
                        push({Op::PowConst, Fn::Sin, 0, e}, depth, maxd, 0);
                } else {
                    emit(p, n.b, sym, depth, maxd);
                    push({Op::Pow}, depth, maxd, -1);
                }
                return;
            }
            case Node::Call: {
                const FnInfo* f = find_function(n.name);
                emit(p, n.a, sym, depth, maxd);
                if (f->arity == 2) {
                    emit(p, n.b, sym, depth, maxd);
                    push({Op::Fn2, f->fn}, depth, maxd, -1);
                } else {
                    push({Op::Fn1, f->fn}, depth, maxd, 0);
                }
                return;
            }
            default: return;
        }
    }

    std::string source_;
    std::vector<std::string> states_;
    std::vector<std::string> param_names_;
    std::vector<std::string> free_;           ///< parameters kept as variables (v0.7)
    std::vector<double> param_values_;
    std::vector<double> x0_;
    std::vector<Diagnostic> warnings_;
    std::vector<std::set<std::size_t>> deps_;
    std::vector<Instr> tape_;
    bool uses_time_ = false;
    bool partitioned_ = false;
    // v0.5
    std::vector<std::string> controls_;
    std::vector<double> u_lo_, u_hi_;
    std::vector<bool> let_ctrl_;
    std::vector<Instr> running_tape_, final_tape_;
    HessianPattern running_pattern_, final_pattern_;   ///< v0.8
    bool uses_controls_ = false;
    bool has_horizon_ = false;
    double horizon_T_ = 5.0, horizon_dt_ = 0.01;
};

} // namespace nds::expr
