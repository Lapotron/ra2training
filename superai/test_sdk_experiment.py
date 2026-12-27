"""Offline equivalence tests. Run directly with --bench to compile and time both variants."""

import hashlib
import json
import random
import statistics
import subprocess
import sys
import unittest

from agent.sdk_experiment import OUT, SDK, experimental, generate


def build():
    generate()
    for tag, header in (("fast", "fast.hpp"), ("reuse", "ra_arena_bot.hpp")):
        target = OUT / tag
        target.mkdir(exist_ok=True)
        text = (OUT / header).read_text(encoding="utf-8")
        if tag == "fast":
            (target / "ra_arena_bot.hpp").write_text(text, encoding="utf-8")
        hook = "friend class detail::parser;"
        if text.count(hook) != 1:
            raise RuntimeError("Unexpected SDK")
        (target / "probe_header.hpp").write_text(
            text.replace(hook, hook + "\n    friend struct TreeProbe;"), encoding="utf-8"
        )
    script = r"""
$ErrorActionPreference = 'Stop'
if (!(Get-Command cl.exe -ErrorAction SilentlyContinue)) {
  $vs = & "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe" -latest -products '*' -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
  & "$vs\Common7\Tools\Launch-VsDevShell.ps1" -Arch amd64 -HostArch amd64 -SkipAutomaticLocation
}
foreach($tag in 'fast','reuse') {
  cl.exe /nologo /std:c++20 /O2 /EHsc /utf-8 /permissive- /W4 "/I$tag" ../../agent/sdk_probe.cpp "/Fe:$tag/probe.exe" "/Fo:$tag/probe.obj"
  if ($LASTEXITCODE -ne 0) { throw 'Probe build failed' }
}
foreach ($folder in 'fast','.') {
  cl.exe /nologo /std:c++20 /O2 /EHsc /utf-8 /permissive- /W4 "/I$folder" ../../agent/main_v2.cpp "/Fe:$folder/ice-probe.exe" "/Fo:$folder/ice-probe.obj"
  if ($LASTEXITCODE -ne 0) { throw 'Actor build failed' }
}
"""
    subprocess.run(["powershell.exe", "-NoProfile", "-Command", script], cwd=OUT, check=True)


def encode(obj):
    return json.dumps(obj, separators=(",", ":")).encode()


def observation(tick, cells=0, actions=0):
    """Deterministic mixture of public fields, with moving and changing object counts."""
    obj = dict(
        tick=tick, frame=16 * tick, maxOrdersPerStep=128, rally=[100, 100], buildings=[],
        economy=dict(credits=1000 + tick, powerOutput=500, powerDrain=400),
        units=[dict(id=f"u{i}", type="HTNK", category="unit", x=i, y=tick,
                    health=100-i, capabilities=["march", "attack_march"]) for i in range(40)],
        terrain=[dict(x=i % 150, y=i // 150, kind=i % 6, height=0,
                      passable=2, zones=[1, 1, 3], gems=bool(i % 2)) for i in range(cells)],
        actions=[dict(id=str(i), kind="attack", unit=f"u{i%40}", target=f"e{i%60}")
                 for i in range(actions)],
        enemies=[], production=[], neutralBuildings=[], orderResults=[],
    )
    if tick == 0:
        obj["matchInfo"] = dict(
            revision=1, effectiveFrame=0, map=dict(name="Ice", width=100, height=100),
            typeRules=[dict(code="HTNK", access="allowed", price=900)],
        )
    if tick == 2:
        obj["matchInfo"] = dict(
            revision=2, baseRevision=1, effectiveFrame=32, map=dict(name="Ice"),
            typeRules=[dict(code="E2", access="allowed", price=100)],
        )
    return obj


def parts(blob):
    chunks = [blob[i:i+2048] for i in range(0, len(blob), 2048)]
    head = f"OBS1 {len(blob)} {len(chunks)} {hashlib.sha256(blob).hexdigest()}\n".encode()
    return head + b"".join(f"PART1 {i} ".encode() + c + b"\n" for i, c in enumerate(chunks))


def call(tag, *args, data=b""):
    out = subprocess.run([OUT / tag / "probe.exe", *args], input=data, capture_output=True, timeout=45)
    return out.returncode, out.stdout, out.stderr


class SourceTests(unittest.TestCase):
    def test_guarded_sdk(self):
        text = SDK.read_text(encoding="utf-8")
        code = experimental(text)
        self.assertIn("detail::parser(line).run_into(view);", code)
        for first, last in [("inline bool read_parts(", "inline void write_line("),
                            ("class MatchCache {", "struct Options {"),
                            ("// BEGIN generated input message", "// END generated input message")]:
            self.assertIn(text[text.index(first):text.index(last)], code)
        with self.assertRaises(ValueError):
            experimental(text.replace("Value value(int depth)", "Value value(long depth)"))


@unittest.skipUnless(__name__ == "__main__" and "--bench" in sys.argv,
                     "Run test_sdk_experiment.py --bench to build C++ probes")
class Probes(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        build()

    def test_canonical_trees(self):
        rng = random.Random(742)
        items = [True, False, None, 0, -123, 2**63-1, 2**63, -2**63, 1.25, 1e-18,
                 "雪 🥶", 'a"b\\', "\n\t\u0000", "x"*12000, [], {}, ["gone"], {"key": []}]
        lines = [encode(observation(i, 5400 + i, 1100)) for i in range(4)]
        lines += [b' { "duplicate": 1, "duplicate": 2 } ', b'"\\uD800"', b'"\\uDC00"',
                  b"["*64 + b"0" + b"]"*64, b"["*65 + b"0" + b"]"*65,
                  b'{"bad":"\\q"}', b'{"bad":true', b"[]junk", b"null"]
        for _ in range(120):
            rng.shuffle(items)
            lines.append(encode({"k": items[:rng.randrange(len(items)+1)], "t": items[-1]}))
        path = OUT / "trees.jsonl"
        path.write_bytes(b"\n".join(lines) + b"\n")
        expected = call("fast", path)
        self.assertEqual(expected[0], 0)
        self.assertGreater(len(expected[1]), 1_000_000)
        self.assertTrue(expected == call("reuse", path), "parsed values differ")

    def test_identical_actor_actions_and_rollouts(self):
        # Exercise the players offline as line filters. There is no Arena or
        # game process attached. Include drastic changes in list sizes.
        book = OUT / "probe.book"
        book.write_text("RA2OPEN2 38 DDDEEE DDDEEE DDDEEE R341 R591 R595\n", encoding="ascii")
        wire = bytearray(b"BOOT\n")
        for i in range(34):
            view = observation(i, (5500, 0, 200, 5490)[i % 4], 40)
            view["enemies"] = [
                dict(id=f"e{j}", type="MTNK", category="unit", x=j+2, y=i, health=95)
                for j in range(40)
            ]
            if i % 3 == 0:
                view["enemies"].clear()
                view["actions"].clear()
            body = encode(view)
            wire += parts(body) if i in (0, 2) else body + b"\n"
        results = []
        for where in (OUT / "fast", OUT):
            rollout = where / "probe.dat"
            run = subprocess.run(
                [where / "ice-probe.exe", "--book", book, "--rollout", rollout],
                input=bytes(wire), capture_output=True, timeout=20, cwd=where,
            )
            self.assertEqual(run.returncode, 0, run.stderr)
            self.assertEqual(len(run.stdout.splitlines()), 35)
            self.assertIn(b"actionIds", run.stdout)
            self.assertGreater(rollout.stat().st_size, 8)
            results.append((run.stdout, rollout.read_bytes()))
        self.assertTrue(results[0] == results[1], "controller orders or rollout contents differ")

    def test_sdk_run(self):
        large = parts(encode(observation(0, 4800, 1900)))
        good = large + encode(observation(1)) + b"\r\n" + parts(encode(observation(2)))
        bad_meta = observation(2)
        bad_meta["matchInfo"]["baseRevision"] = 3
        cases = [
            (good, 0), (large[:-9], 2), (large.replace(b"PART1 1 ", b"PART1 3 ", 1), 2),
            (large + encode(bad_meta) + b"\n", 2), (b'{"tick":1,"maxOrdersPerStep":129}\n', 2),
            (b" " * 1048577 + b"\n", 2), (b"{} ", 2), (b"["*65 + b"0" + b"]"*65 + b"\n", 2),
            (b'{"tick":1,"maxOrdersPerStep":1,"text":"bad\\q"}\n', 2),
        ]
        for blob, code in cases:
            wire = b"BOOT\r\n" + blob
            expected = call("fast", data=wire)
            self.assertEqual(expected[0], code, expected[1][-200:])
            self.assertEqual(expected, call("reuse", data=wire))
            if not code:
                self.assertIn(b"2:900:Ice:0", expected[2])

    def test_benchmark(self):
        for cells, actions in [(200, 45), (5500, 1300), (0, 8500), (10000, 850)]:
            path = OUT / f"timing-{cells}.jsonl"
            lines = [encode(observation(i, cells + 7*i, actions-i)) for i in range(9)]
            self.assertLess(max(map(len, lines)), 1048576)
            path.write_bytes(b"\n".join(lines) + b"\n")
            times = {"fast": [], "reuse": []}
            checks = set()
            for tag in ("fast", "reuse", "reuse", "fast"):
                code, output, err = call(tag, path, "bench")
                self.assertEqual(code, 0, err)
                check, ms = output.split()
                checks.add(check)
                times[tag].append(float(ms))
            self.assertEqual(len(checks), 1)
            old, new = [statistics.median(t) for t in times.values()]
            print(f"\n{path.stat().st_size/len(lines)/1024:6.1f} KiB | {cells} cells, {actions} actions"
                  f" | v2 {old:.3f} ms | reuse {new:.3f} ms | {old/new:.2f}x", flush=True)


if __name__ == "__main__":
    unittest.main(argv=[arg for arg in sys.argv if arg != "--bench"])
