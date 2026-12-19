// SPDX-License-Identifier: MIT
#pragma once
/// \file expr/parser.hpp
/// Lexer and parser for the NDS model language (v0.3).
///
/// A model is a list of statements, one per line (or separated by ';'):
///
///     # Lorenz                                   comments start with '#' or '//'
///     param sigma = 10, rho = 28, beta = 8/3     constants (may use earlier params and pi)
///     let r = x*y                                 intermediate quantity (may use states, t, params, earlier lets)
///     x' = sigma*(y - x)                          one equation per state; the state order is the equation order
///     y' = x*(rho - z) - y
///     z' = r - beta*z
///     init x = 1, y = 1, z = 1                    initial values (constant expressions); missing ones default to 0
///
/// Trajectory optimisation (v0.5) adds three statements:
///
///     control u in [-2, 2], v                     control inputs, optionally with constant box limits
///     cost running = 1e-5*u^2                     running cost l(t, x, u), integrated over the horizon
///     cost final = (th - pi)^2 + w^2              terminal cost phi(x) at t = T (no controls)
///     horizon T = 4, dt = 0.01                    optimisation horizon and control interval
///
/// Expressions: numbers, names, t, pi, + - * / ^ (also **), unary minus, parentheses and the
/// functions in `function_table()`. '^' is right-associative and binds tighter than unary minus,
/// so -x^2 = -(x^2) and 2^3^2 = 2^9.
///
/// Parsing is top-down operator precedence (V. R. Pratt, "Top down operator precedence",
/// POPL 1973, pp. 41-51). Nothing is ever executed as code: the parser only builds a tree.

#include <algorithm>
#include <charconv>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <vector>

namespace nds::expr {

struct SourcePos {
    int line = 1;
    int col = 1;
};

struct Diagnostic {
    SourcePos pos;
    std::string message;
    bool warning = false;
};

/// Thrown by the lexer, parser and compiler. Carries every error found, with positions.
class CompileError : public std::runtime_error {
public:
    explicit CompileError(std::vector<Diagnostic> d)
        : std::runtime_error(format(d)), diagnostics(std::move(d)) {}
    std::vector<Diagnostic> diagnostics;

    static std::string format(const std::vector<Diagnostic>& d) {
        std::string s;
        for (const auto& e : d) {
            if (!s.empty()) s += '\n';
            s += "line " + std::to_string(e.pos.line) + ", col " + std::to_string(e.pos.col) + ": " + e.message;
        }
        return s;
    }
};

// ---------------------------------------------------------------------------
// Functions known to the language
// ---------------------------------------------------------------------------

enum class Fn : std::uint8_t {
    Sin, Cos, Tan, Exp, Log, Sqrt, Abs, Tanh, Sinh, Cosh, Asin, Acos, Atan, Sign,  // 1 argument
    Atan2, Min, Max, Pow                                                             // 2 arguments
};

struct FnInfo {
    std::string_view name;
    Fn fn;
    int arity;
};

inline const std::vector<FnInfo>& function_table() {
    static const std::vector<FnInfo> t = {
        {"sin", Fn::Sin, 1},   {"cos", Fn::Cos, 1},   {"tan", Fn::Tan, 1},     {"exp", Fn::Exp, 1},
        {"log", Fn::Log, 1},   {"sqrt", Fn::Sqrt, 1}, {"abs", Fn::Abs, 1},     {"tanh", Fn::Tanh, 1},
        {"sinh", Fn::Sinh, 1}, {"cosh", Fn::Cosh, 1}, {"asin", Fn::Asin, 1},   {"acos", Fn::Acos, 1},
        {"atan", Fn::Atan, 1}, {"sign", Fn::Sign, 1}, {"atan2", Fn::Atan2, 2}, {"min", Fn::Min, 2},
        {"max", Fn::Max, 2},   {"pow", Fn::Pow, 2},
    };
    return t;
}

inline const FnInfo* find_function(std::string_view name) {
    for (const auto& f : function_table())
        if (f.name == name) return &f;
    return nullptr;
}

inline bool is_keyword(std::string_view s) {
    return s == "param" || s == "init" || s == "let" || s == "control" || s == "cost" || s == "horizon";
}

// ---------------------------------------------------------------------------
// Lexer
// ---------------------------------------------------------------------------

enum class Tok { Number, Ident, Prime, Assign, Comma, Plus, Minus, Star, Slash, Caret, LParen, RParen, LBracket, RBracket,
                 Newline, End };

struct Token {
    Tok kind;
    std::string text;
    double value = 0.0;
    SourcePos pos;
};

inline std::vector<Token> lex(std::string_view src) {
    std::vector<Token> out;
    std::vector<Diagnostic> errs;
    int line = 1, col = 1;
    std::size_t i = 0;
    auto adv = [&](std::size_t n = 1) {
        for (std::size_t k = 0; k < n && i < src.size(); ++k, ++i) {
            if (src[i] == '\n') { ++line; col = 1; } else ++col;
        }
    };
    auto is_alpha = [](char c) { return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c == '_'; };
    auto is_digit = [](char c) { return c >= '0' && c <= '9'; };

    while (i < src.size()) {
        const char c = src[i];
        const SourcePos pos{line, col};
        if (c == ' ' || c == '\t' || c == '\r') { adv(); continue; }
        if (c == '#' || (c == '/' && i + 1 < src.size() && src[i + 1] == '/')) {
            while (i < src.size() && src[i] != '\n') adv();
            continue;
        }
        if (c == '\n' || c == ';') { out.push_back({Tok::Newline, std::string(1, c), 0.0, pos}); adv(); continue; }
        if (is_digit(c) || (c == '.' && i + 1 < src.size() && is_digit(src[i + 1]))) {
            std::size_t j = i;
            while (j < src.size() && (is_digit(src[j]) || src[j] == '.')) ++j;
            if (j < src.size() && (src[j] == 'e' || src[j] == 'E')) {
                std::size_t k = j + 1;
                if (k < src.size() && (src[k] == '+' || src[k] == '-')) ++k;
                if (k < src.size() && is_digit(src[k])) {
                    while (k < src.size() && is_digit(src[k])) ++k;
                    j = k;
                }
            }
            const std::string_view txt = src.substr(i, j - i);
            double v = 0.0;
            const auto r = std::from_chars(txt.data(), txt.data() + txt.size(), v);
            if (r.ec != std::errc() || r.ptr != txt.data() + txt.size())
                errs.push_back({pos, "invalid number '" + std::string(txt) + "'"});
            out.push_back({Tok::Number, std::string(txt), v, pos});
            adv(j - i);
            continue;
        }
        if (is_alpha(c)) {
            std::size_t j = i;
            while (j < src.size() && (is_alpha(src[j]) || is_digit(src[j]))) ++j;
            out.push_back({Tok::Ident, std::string(src.substr(i, j - i)), 0.0, pos});
            adv(j - i);
            continue;
        }
        Tok k;
        std::size_t len = 1;
        switch (c) {
            case '\'': k = Tok::Prime; break;
            case '=': k = Tok::Assign; break;
            case ',': k = Tok::Comma; break;
            case '+': k = Tok::Plus; break;
            case '-': k = Tok::Minus; break;
            case '*':
                if (i + 1 < src.size() && src[i + 1] == '*') { k = Tok::Caret; len = 2; }
                else k = Tok::Star;
                break;
            case '/': k = Tok::Slash; break;
            case '^': k = Tok::Caret; break;
            case '(': k = Tok::LParen; break;
            case ')': k = Tok::RParen; break;
            case '[': k = Tok::LBracket; break;
            case ']': k = Tok::RBracket; break;
            default:
                errs.push_back({pos, std::string("unexpected character '") + c + "'"});
                adv();
                continue;
        }
        out.push_back({k, std::string(src.substr(i, len)), 0.0, pos});
        adv(len);
    }
    out.push_back({Tok::Newline, "", 0.0, {line, col}});
    out.push_back({Tok::End, "", 0.0, {line, col}});
    if (!errs.empty()) throw CompileError(std::move(errs));
    return out;
}

// ---------------------------------------------------------------------------
// AST
// ---------------------------------------------------------------------------

struct Node {
    enum Kind : std::uint8_t { Num, Var, Neg, Add, Sub, Mul, Div, Pow, Call } kind;
    double value = 0.0;          ///< Num
    std::string name;            ///< Var, Call
    int a = -1, b = -1;          ///< children (indices into Program::nodes)
    SourcePos pos;
};

struct Assignment {
    std::string name;
    int expr;
    SourcePos pos;
};

/// `control name [in [lo, hi]]` (v0.5); lo/hi are -1 when no limits are given.
struct ControlDecl {
    std::string name;
    int lo = -1, hi = -1;
    SourcePos pos;
};

/// `cost running = ...` or `cost final = ...` (v0.5); expr is -1 when absent.
struct CostDecl {
    int expr = -1;
    SourcePos pos;
};

struct Program {
    std::vector<Node> nodes;
    std::vector<ControlDecl> controls;  ///< in source order (defines the control order)
    CostDecl cost_running, cost_final;
    std::vector<Assignment> horizon;    ///< T = ..., dt = ...
    std::vector<Assignment> params;     ///< in source order
    std::vector<Assignment> inits;
    std::vector<Assignment> lets;       ///< in source order
    std::vector<Assignment> equations;  ///< name = state; in source order (defines the state order)
};

// ---------------------------------------------------------------------------
// Parser
// ---------------------------------------------------------------------------

class Parser {
public:
    explicit Parser(std::vector<Token> toks) : t_(std::move(toks)) {}

    Program parse() {
        while (peek().kind != Tok::End) {
            if (peek().kind == Tok::Newline) { ++p_; continue; }
            try {
                statement();
            } catch (const CompileError& e) {
                for (const auto& d : e.diagnostics) errs_.push_back(d);
                depth_ = 0;
                while (peek().kind != Tok::Newline && peek().kind != Tok::End) ++p_;  // resync at end of line
            }
        }
        if (!errs_.empty()) throw CompileError(errs_);
        return std::move(prog_);
    }

private:
    const Token& peek(std::size_t k = 0) const { return t_[std::min(p_ + k, t_.size() - 1)]; }
    const Token& next() { const Token& x = t_[p_]; if (p_ + 1 < t_.size()) ++p_; return x; }

    [[noreturn]] static void fail(SourcePos pos, std::string msg) { throw CompileError({{pos, std::move(msg)}}); }

    static std::string describe(const Token& t) {
        switch (t.kind) {
            case Tok::Newline: return t.text.empty() ? "end of input" : "end of line";
            case Tok::End: return "end of input";
            default: return "'" + t.text + "'";
        }
    }

    const Token& expect(Tok k, const char* what) {
        if (peek().kind != k) fail(peek().pos, std::string("expected ") + what + ", found " + describe(peek()));
        return next();
    }

    void end_of_statement() {
        if (peek().kind != Tok::Newline && peek().kind != Tok::End)
            fail(peek().pos, "unexpected " + describe(peek()) + " after the end of the statement");
    }

    void assignment_list(std::vector<Assignment>& into) {
        for (;;) {
            const Token& id = expect(Tok::Ident, "a name");
            expect(Tok::Assign, "'='");
            into.push_back({id.text, expression(0), id.pos});
            if (peek().kind != Tok::Comma) break;
            next();
        }
        end_of_statement();
    }

    void statement() {
        const Token& first = peek();
        if (first.kind != Tok::Ident)
            fail(first.pos, "expected a statement (param, init, let, control, cost, horizon or x' = ...), found " + describe(first));
        if (first.text == "param") { next(); assignment_list(prog_.params); return; }
        if (first.text == "init") { next(); assignment_list(prog_.inits); return; }
        if (first.text == "horizon") { next(); assignment_list(prog_.horizon); return; }
        if (first.text == "control") {
            next();
            for (;;) {
                const Token& id = expect(Tok::Ident, "a control name");
                ControlDecl c{id.text, -1, -1, id.pos};
                if (peek().kind == Tok::Ident && peek().text == "in") {
                    next();
                    expect(Tok::LBracket, "'[' after 'in'");
                    c.lo = expression(0);
                    expect(Tok::Comma, "',' between the lower and upper limit");
                    c.hi = expression(0);
                    expect(Tok::RBracket, "']'");
                }
                prog_.controls.push_back(c);
                if (peek().kind != Tok::Comma) break;
                next();
            }
            end_of_statement();
            return;
        }
        if (first.text == "cost") {
            next();
            const Token& which = expect(Tok::Ident, "'running' or 'final' after 'cost'");
            if (which.text != "running" && which.text != "final")
                fail(which.pos, "expected 'running' or 'final' after 'cost', found '" + which.text + "'");
            CostDecl& c = which.text == "running" ? prog_.cost_running : prog_.cost_final;
            if (c.expr >= 0) fail(which.pos, "'cost " + which.text + "' is given twice");
            expect(Tok::Assign, "'='");
            c.expr = expression(0);
            c.pos = which.pos;
            end_of_statement();
            return;
        }
        if (first.text == "let") {
            next();
            const Token& id = expect(Tok::Ident, "a name after 'let'");
            expect(Tok::Assign, "'='");
            prog_.lets.push_back({id.text, expression(0), id.pos});
            end_of_statement();
            return;
        }
        // x' = expr
        next();
        if (peek().kind != Tok::Prime) {
            if (peek().kind == Tok::Assign)
                fail(first.pos, "'" + first.text + " = ...' is not a statement: write " + first.text +
                                    "' = ... for an equation, or use param / let / init");
            fail(peek().pos, "expected ' after '" + first.text + "' (equations are written " + first.text + "' = ...)");
        }
        next();
        if (peek().kind == Tok::Prime) fail(peek().pos, "second-order equations (x'' = ...) are not supported yet; rewrite as two first-order equations");
        expect(Tok::Assign, "'='");
        prog_.equations.push_back({first.text, expression(0), first.pos});
        end_of_statement();
    }

    int add(Node n) {
        prog_.nodes.push_back(std::move(n));
        return static_cast<int>(prog_.nodes.size()) - 1;
    }

    static int lbp(Tok k) {
        switch (k) {
            case Tok::Plus: case Tok::Minus: return 10;
            case Tok::Star: case Tok::Slash: return 20;
            case Tok::Caret: return 30;
            default: return 0;
        }
    }

    int expression(int rbp) {
        if (++depth_ > 200) fail(peek().pos, "expression is nested too deeply");
        int left = prefix();
        while (lbp(peek().kind) > rbp) {
            const Token& op = next();
            switch (op.kind) {
                case Tok::Plus: left = add({Node::Add, 0, {}, left, expression(10), op.pos}); break;
                case Tok::Minus: left = add({Node::Sub, 0, {}, left, expression(10), op.pos}); break;
                case Tok::Star: left = add({Node::Mul, 0, {}, left, expression(20), op.pos}); break;
                case Tok::Slash: left = add({Node::Div, 0, {}, left, expression(20), op.pos}); break;
                case Tok::Caret: left = add({Node::Pow, 0, {}, left, expression(29), op.pos}); break;  // right-assoc
                default: break;
            }
        }
        --depth_;
        return left;
    }

    int prefix() {
        const Token& tk = next();
        switch (tk.kind) {
            case Tok::Number: return add({Node::Num, tk.value, {}, -1, -1, tk.pos});
            case Tok::Minus: return add({Node::Neg, 0, {}, expression(25), -1, tk.pos});   // below '^' (30)
            case Tok::Plus: return expression(25);
            case Tok::LParen: {
                const int e = expression(0);
                expect(Tok::RParen, "')'");
                return e;
            }
            case Tok::Ident: {
                if (peek().kind == Tok::LParen) {
                    next();
                    Node call{Node::Call, 0, tk.text, -1, -1, tk.pos};
                    int nargs = 0;
                    if (peek().kind != Tok::RParen) {
                        call.a = expression(0);
                        ++nargs;
                        while (peek().kind == Tok::Comma) {
                            next();
                            const int arg = expression(0);
                            if (nargs == 1) call.b = arg;
                            ++nargs;
                        }
                    }
                    expect(Tok::RParen, "')'");
                    const FnInfo* f = find_function(tk.text);
                    if (!f) fail(tk.pos, "unknown function '" + tk.text + "'");
                    if (nargs != f->arity)
                        fail(tk.pos, "function '" + tk.text + "' takes " + std::to_string(f->arity) + " argument" +
                                         (f->arity == 1 ? "" : "s") + ", got " + std::to_string(nargs));
                    return add(std::move(call));
                }
                if (peek().kind == Tok::Prime) fail(peek().pos, "derivatives (') may only appear on the left of '='");
                return add({Node::Var, 0, tk.text, -1, -1, tk.pos});
            }
            default: fail(tk.pos, "expected a number, name or '(', found " + describe(tk));
        }
    }

    std::vector<Token> t_;
    std::size_t p_ = 0;
    int depth_ = 0;
    Program prog_;
    std::vector<Diagnostic> errs_;
};

inline Program parse(std::string_view src) { return Parser(lex(src)).parse(); }

} // namespace nds::expr
