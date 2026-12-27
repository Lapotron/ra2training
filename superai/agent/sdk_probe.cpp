// Isolated test driver for test_sdk_experiment.py. Never linked into a player.
#include "probe_header.hpp"
#include <algorithm>
#include <fstream>
#include <iomanip>

using namespace ra_arena;

namespace ra_arena {
struct TreeProbe {
    static void dump(const Value& v) {
        std::cout << static_cast<int>(v.kind_) << ':';
        switch (v.kind_) {
            case Value::Kind::Null: break;
            case Value::Kind::Bool: std::cout << v.bool_; break;
            case Value::Kind::Int: std::cout << v.int_; break;
            case Value::Kind::Real: std::cout << std::bit_cast<std::uint64_t>(v.real_); break;
            case Value::Kind::String: text(v.str_); break;
            case Value::Kind::Array:
                for (auto& item : v.arr_) dump(item);
                break;
            case Value::Kind::Object:
                for (auto& [key, item] : v.obj_) { text(key); dump(item); }
                break;
        }
        std::cout << ';';
    }
    static void text(std::string_view s) {
        std::cout << s.size() << ':' << s;
    }
};
}

int main(int argc, char** argv) {
    if (argc == 1) {
        MatchCache cache;
        return run([&](const Value& v) {
            // Touch copies kept by MatchCache across updates and missing fields.
            std::cerr << cache.revision() << ':';
            auto found = cache.type("HTNK");
            std::cerr << (found ? (*found)["price"].integer() : -1) << ':'
                      << cache.info()["map"]["name"].string() << ':' << v["terrain"].size() << '\n';
            return std::vector<std::string>{};
        }, {.cache = &cache, .match_chunks = true});
    }
    std::ifstream f(argv[1], std::ios::binary);
    std::vector<std::string> lines;
    std::string s;
    while (detail::read_line(f, s, kMaxObservationBytes) == detail::line_status::ok)
        lines.push_back(s);
    if (!f || lines.empty()) return 3;
    Value view;
    std::uint64_t check = 0;
    auto parse = [&](const std::string& line) {
#ifdef ICE_REUSE_VIEW
        detail::parser(line).run_into(view);
#else
        view = detail::parser(line).run();
#endif
        check += view["tick"].integer() + view["terrain"].size()
            + view["terrain"][std::size_t(123)]["x"].integer();
    };
    if (argc == 2) {
        for (const auto& line : lines) {
            try {
                parse(line);
                TreeProbe::dump(view);
            } catch (const detail::parse_error&) {
                std::cout << "!invalid";
            }
            std::cout << '\n';
        }
        return 0;
    }
    using Clock = std::chrono::steady_clock;
    std::vector<double> samples;
    for (int i = 0; i < 11; ++i) {
        const auto start = Clock::now();
        for (const auto& line : lines) parse(line);
        const auto ms = std::chrono::duration<double, std::milli>(Clock::now()-start).count();
        if (i >= 2) samples.push_back(ms / lines.size());
    }
    std::sort(samples.begin(),samples.end());
    std::cout << check << ' ' << std::setprecision(9) << samples[4] << '\n';
}
