"""Opt-in, offline SDK experiment. Never writes to an Arena or a live actor directory.

Generate the include with python agent/sdk_experiment.py. From an x64 VS shell:
    cd runtime/sdk-experiment
    cl /nologo /std:c++20 /O2 /EHsc /utf-8 /permissive- /W4 /I. ../../agent/main_v2.cpp /Fe:ice-probe.exe
Use test_sdk_experiment.py --bench for a side-by-side parser test and timings.
"""

import hashlib
from pathlib import Path

if __package__:
    from .sdk_v2 import instrument
else:
    from sdk_v2 import instrument

ROOT = Path(__file__).resolve().parents[1]
SDK = ROOT.parent / "ra-arena/examples/cpp-sdk/ra_arena_bot.hpp"
OUT = ROOT / "runtime/sdk-experiment"
PARSER_SHA = "9d9d0ee857b2133cbd0a03fc58d9522c00640cf54fd082ab9269614abb6ba86e"

# The same stream usually has a long prefix of similarly shaped terrain cells,
# candidate orders, etc. Reparse all fields, reusing destination storage only.
# An absent element/key is destroyed before the callback; a type change releases
# the previous subtree. No string views into a buffer that can be overwritten.
READ_VALUE = r"""
    void read_string(std::string& out) {
        const char* first = cur_ + 1;
        const char* p = first;
        while (p != end_ && static_cast<unsigned char>(*p) >= 32 && *p != '"' && *p != '\\') ++p;
        if (p == end_ || *p != '"') {
            out = string_raw();   // SDK control-byte checks, escapes and surrogate handling
            return;
        }
        const auto len = static_cast<std::size_t>(p - first);
        if (out.capacity() > 32 && out.capacity() > len * 2) out = std::string(first, len);
        else out.assign(first, len);
        cur_ = p + 1;
    }

    template<class Container>
    static void finish(Container& slots, std::size_t n) {
        if (slots.size() != n) slots.resize(n);
        if (slots.capacity() > n * 2) slots.shrink_to_fit();
    }

    template<bool Object>
    void container(Value& v, int depth) {
        const auto kind = Object ? Value::Kind::Object : Value::Kind::Array;
        if (v.kind_ != kind) {
            v = Value{};
            v.kind_ = kind;
        }
        ++cur_;
        skip_ws();
        const char close = Object ? '}' : ']';
        std::size_t n = 0;
        if (cur_ == end_) throw parse_error{};
        if (*cur_ != close) {
            for (;;) {
                if constexpr (Object) {
                    if (cur_ == end_ || *cur_ != '"') throw parse_error{};
                    if (v.obj_.size() == n) v.obj_.emplace_back();
                    auto& slot = v.obj_[n];
                    read_string(slot.first);
                    skip_ws();
                    if (cur_ == end_ || *cur_ != ':') throw parse_error{};
                    ++cur_;
                    skip_ws();
                    fill(slot.second, depth + 1);
                } else {
                    if (v.arr_.size() == n) v.arr_.emplace_back();
                    fill(v.arr_[n], depth + 1);
                }
                ++n;
                skip_ws();
                if (cur_ == end_) throw parse_error{};
                if (*cur_ == close) break;
                if (*cur_ != ',') throw parse_error{};
                ++cur_;
                skip_ws();
            }
        }
        ++cur_;
        if constexpr (Object) finish(v.obj_, n);
        else finish(v.arr_, n);
    }

    void fill(Value& v, int depth) {
        if (depth > kMaxJsonDepth || cur_ == end_) throw parse_error{};
        using Kind = Value::Kind;
        switch (*cur_) {
            case '{': container<true>(v, depth); return;
            case '[': container<false>(v, depth); return;
            case '"':
                if (v.kind_ != Kind::String) { v = Value{}; v.kind_ = Kind::String; }
                read_string(v.str_);
                return;
        }
        if (v.is_array() || v.is_object() || v.is_string()) v = Value{};
        switch (*cur_) {
            case 't': expect("true"); v.kind_ = Kind::Bool; v.bool_ = true; return;
            case 'f': expect("false"); v.kind_ = Kind::Bool; v.bool_ = false; return;
            case 'n': expect("null"); v.kind_ = Kind::Null; return;
        }
        const bool minus = *cur_ == '-';
        const char* p = cur_ + minus;
        if (p == end_ || *p < '0' || *p > '9') throw parse_error{};
        std::int64_t n = 0;
        // 18 digits are always in range. Fall back to the original SDK for
        // int64 limits, overflow conversion, fractional and exponent syntax.
        do {
            n = n * 10 + (*p++ - '0');
        } while (p != end_ && p - cur_ < 18 && *p >= '0' && *p <= '9');
        if (p != end_ && ((*p >= '0' && *p <= '9') || *p == '.' || *p == 'e' || *p == 'E')) {
            v = number_value();
            return;
        }
        cur_ = p;
        v.kind_ = Kind::Int;
        v.int_ = minus ? -n : n;
    }

"""


def experimental(source):
    parser = source[source.index("class parser {"):source.index("enum class line_status")]
    if hashlib.sha256(parser.encode()).hexdigest() != PARSER_SHA:
        raise ValueError("SDK parser changed. Recheck parser adaptations.")
    source = instrument(source, True)

    def replace(before, after):
        nonlocal source
        if source.count(before) != 1:
            raise ValueError(f"Review SDK change at {before}")
        source = source.replace(before, after)

    start = source.index("    Value value(int depth) {")
    end = source.index("    char32_t hex4()", start)
    source = source[:start] + READ_VALUE + source[end:]
    start = source.index("    Value run() {")
    end = source.index("private:", start)
    source = source[:start] + """
    Value run() {
        Value v;
        run_into(v);
        return v;
    }
    void run_into(Value& v) {
        skip_ws();
        fill(v, 0);
        skip_ws();
        if (cur_ != end_) throw parse_error{};
    }

""" + source[end:]
    # All framing, MatchCache handling, metadata validation and reply limits
    # remain exactly as in sdk_v2's fast mode. Ownership is local to each run.
    replace("    // END generated ready message", "    // END generated ready message\n    Value view;")
    replace("        Value view;\n        TerrainGrid grid;", "        TerrainGrid grid;")
    replace("view = detail::parser(line).run();", "detail::parser(line).run_into(view);")
    return "#define ICE_REUSE_VIEW\n" + source


def generate():
    OUT.mkdir(parents=True, exist_ok=True)
    source = SDK.read_text(encoding="utf-8")
    (OUT / "ra_arena_bot.hpp").write_text(experimental(source), encoding="utf-8")
    (OUT / "fast.hpp").write_text(instrument(source, True), encoding="utf-8")


if __name__ == "__main__":
    generate()
