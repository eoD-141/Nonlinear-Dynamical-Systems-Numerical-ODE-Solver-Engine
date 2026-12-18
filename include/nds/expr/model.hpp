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

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <numbers>
#include <set>
#include <string>
#include <string_view>
#include <vector>

#include "../autodiff.hpp"
#include "parser.hpp"

namespace nds::expr {

inline constexpr std::size_t kMaxStack = 64;   ///< evaluation stack depth limit
inline constexpr std::size_t kMaxLets = 64;    ///< number of 'let' definitions

enum class Op : std::uint8_t { Const, State, Time, Let, Neg, Add, Sub, Mul, Div, PowInt, PowConst, Pow, Fn1, Fn2,
                               StoreLet, StoreOut };

struct Instr {
    Op op;
    Fn fn = Fn::Sin;
    std::uint32_t idx = 0;   ///< state / let / output index, or the integer exponent (PowInt, as int32)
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
} // namespace detail

/// A compiled model. Immutable after compile(); safe to evaluate from several threads.
class Model {
public:
    /// Compile model source. `param_overrides` replace the values given in the source
    /// (an override for an undeclared parameter is an error). Throws CompileError.
    static Model compile(std::string_view src, const std::map<std::string, double>& param_overrides = {}) {
        Model m;
        m.source_ = std::string(src);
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

    /// dx = f(t, x). x and dx point to dim() values.
    template <class T>
    void eval(double t, const T* x, T* dx) const {
        std::array<T, kMaxStack> st;
        std::array<T, kMaxLets> lets;
        std::size_t sp = 0;
        for (const Instr& in : tape_) {
            switch (in.op) {
                case Op::Const: st[sp++] = T(in.c); break;
                case Op::State: st[sp++] = x[in.idx]; break;
                case Op::Time: st[sp++] = T(t); break;
                case Op::Let: st[sp++] = lets[in.idx]; break;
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
                case Op::StoreLet: lets[in.idx] = st[--sp]; break;
                case Op::StoreOut: dx[in.idx] = st[--sp]; break;
            }
        }
    }

private:
    // ---- compilation ------------------------------------------------------------------
    enum class Sym { State, Param, Let, Time, Pi };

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

        // params: evaluated in order; may use earlier params and pi
        for (const auto& a : p.params) {
            double v = 0.0;
            if (const_eval(p, a.expr, sym, v, errs, "a parameter value")) {
                if (declare(a.name, a.pos, {Sym::Param, param_values_.size()}, "parameter")) {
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

        // lets: in order; may use states, t, params, earlier lets
        std::vector<std::set<std::size_t>> let_deps;
        std::vector<bool> let_time;
        for (const auto& a : p.lets) {
            if (let_deps.size() >= kMaxLets) { err(a.pos, "too many 'let' definitions (limit " + std::to_string(kMaxLets) + ")"); break; }
            std::set<std::size_t> d;
            bool tm = false;
            const std::size_t before = errs.size();
            check_names(p, a.expr, sym, errs, d, tm, let_deps, let_time);
            if (errs.size() == before) {
                std::size_t depth = 0, maxd = 0;
                emit(p, a.expr, sym, depth, maxd);
                if (maxd > kMaxStack) err(a.pos, "expression too complex (stack depth)");
                tape_.push_back({Op::StoreLet, Fn::Sin, static_cast<std::uint32_t>(let_deps.size()), 0.0});
            }
            const std::size_t li = let_deps.size();
            let_deps.push_back(d);
            let_time.push_back(tm);
            declare(a.name, a.pos, {Sym::Let, li}, "let name");
        }

        // equations
        deps_.resize(states_.size());
        for (std::size_t i = 0; i < p.equations.size() && i < states_.size(); ++i) {
            const auto& e = p.equations[i];
            bool tm = false;
            const std::size_t before = errs.size();
            check_names(p, e.expr, sym, errs, deps_[i], tm, let_deps, let_time);
            uses_time_ = uses_time_ || tm;
            if (errs.size() == before) {
                std::size_t depth = 0, maxd = 0;
                emit(p, e.expr, sym, depth, maxd);
                if (maxd > kMaxStack) err(e.pos, "expression too complex (stack depth)");
                tape_.push_back({Op::StoreOut, Fn::Sin, static_cast<std::uint32_t>(i), 0.0});
            }
        }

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
        partitioned_ = !uses_time_ && n % 2 == 0 && n > 0;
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
            } else if (it->second.kind != Sym::Param && it->second.kind != Sym::Pi) {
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
    std::vector<double> param_values_;
    std::vector<double> x0_;
    std::vector<Diagnostic> warnings_;
    std::vector<std::set<std::size_t>> deps_;
    std::vector<Instr> tape_;
    bool uses_time_ = false;
    bool partitioned_ = false;
};

} // namespace nds::expr
