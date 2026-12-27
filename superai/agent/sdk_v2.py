"""Generate a local SDK include with the same JSON interface and timing counters."""

import sys
from pathlib import Path


def instrument(source, fast):
    def replace(old, new):
        nonlocal source
        if source.count(old) != 1:
            raise ValueError(f"Review SDK version before adapting {old}")
        source = source.replace(old, new)

    replace(
        "view = detail::parser(line).run();",
        """
                auto started=std::chrono::steady_clock::now();
                view = detail::parser(line).run();
                ice_parse_ms += std::chrono::duration<double,std::milli>(
                    std::chrono::steady_clock::now()-started).count();""",
    )
    if fast:
        # Preserve line cap, EOF, CRLF and chunk checks. Avoid stream sentry per byte.
        replace("const int ch = in.get();", "const int ch = in.rdbuf()->sbumpc();")
        replace(
            "v.kind_ = Value::Kind::Object;",
            "v.kind_ = Value::Kind::Object; v.obj_.reserve(6);",
        )
        replace(
            "std::string string_raw() {",
            r"""
    std::string string_raw() {
        const char* start=cur_+1;
        const char* p=start;
        while (p!=end_ && static_cast<unsigned char>(*p)>=32 && *p!='"' && *p!='\\') ++p;
        if (p!=end_ && *p=='"') { cur_=p+1; return std::string(start,p); }
        """,
        )
    return (
        "#pragma once\n#include <chrono>\n#define ICE_PROFILE\ninline double ice_parse_ms=0;\n"
        + source
    )


if __name__ == "__main__":
    sdk = (
        Path(__file__).resolve().parents[2]
        / "ra-arena/examples/cpp-sdk/ra_arena_bot.hpp"
    )
    Path(sys.argv[1]).write_text(
        instrument(sdk.read_text(encoding="utf8"), sys.argv[2] == "fast"),
        encoding="utf8",
    )
