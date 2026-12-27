"""Paired speed and determinism gate on full, already committed Ice learner fixtures."""

import argparse
import json
import math
import time
import uuid
from pathlib import Path

import arena
import benchmark
import ice_runner
import sim_bench
import sim_host
from duel import RUNS, digest, write
from match_slots import WORKERS

SEEDS = (20000261, 20000197, 20000075, 20000133)


def identical(out, source, g):
    raw = arena._results(out)
    original = arena._results(source)
    lineup = ice_runner.load(out / "duel.json")["lineup"]
    return (
        raw["seed"] == g["seed"]
        and raw["stateHash"] == g["stateHash"]
        and raw["gameTimeFrames"] == g["frames_played"]
        and not raw.get("faults")
        and not raw.get("timingFault")
        and lineup == ice_runner.load(source / "duel.json")["lineup"]
        and all(
            raw.get(k) == original.get(k)
            for k in ("bots", "waypoints", "winner", "winners", "status", "reason")
        )
        and (not g["enemy"].startswith("brutal-") or raw.get("nativeBrutalVerified"))
        and (out / "verify.log").read_bytes() == (source / "verify.log").read_bytes()
        and digest(out / "steps.dat") == g["trajectory"]
        and (out / "choice.txt").read_bytes() == (source / "choice.txt").read_bytes()
        and digest(arena._replay(out)) == g["evidence"]["match/replays/round-1.json"]
    )


def runners(exe, mode, affinity, verify_mode, idx):
    cpus = sim_host.cache_groups()[idx % 2] if affinity else None
    return {
        "stock": arena,
        "test": sim_host.local_runner(exe, mode, verify_mode, cpus=cpus),
    }


def plan(exe, mode, affinity, verify_mode):
    groups = sim_host.cache_groups() if affinity else ()
    if affinity and len(groups) != 2:
        raise ValueError("Expected two L3 cache groups")
    pairs = []
    for i, seed in enumerate(SEEDS):
        source, _ = sim_bench.original(seed)
        arms = runners(exe, mode, affinity, verify_mode, i)
        pairs.append(
            dict(
                seed=seed,
                source=digest(source / "result.json"),
                **{label: sim_host.binding(module) for label, module in arms.items()},
            )
        )
    return {
        "schema": 2,
        "mode": mode,
        "sha256": digest(exe),
        "stock": digest(arena.HOST),
        "affinity": affinity,
        "groups": list(map(list, groups)),
        "verify_mode": verify_mode,
        "pairs": pairs,
    }


def timing_evidence(out):
    return {
        p: digest(out / p)
        for p in (
            "match/pipeline-1.json",
            "match/engine/round-1.stderr.log",
            "timing.txt",
            "steps.dat",
            "choice.txt",
        )
    }


def measurement(out, record):
    # Seconds outside the pipeline include bot startup and launcher teardown.
    # Verification is timed directly in its own interval, never by subtraction.
    profile = ice_runner.profile(out)
    start, verified_at, end = record["clock_ns"]
    if (
        not all(type(n) is int for n in (start, verified_at, end))
        or not 0 <= start < verified_at < end
    ):
        raise ValueError("Invalid duel clock")
    return {
        "slot": record["slot"],
        "wall_s": (end - start) / 1e9,
        "verify_s": (end - verified_at) / 1e9,
        "play_s": profile["wallMs"] / 1000,
        "advance_s": profile["advanceMs"] / 1000,
        "evidence": benchmark._evidence(out),
        "execution": digest(out / "execution.json"),
    }


def check_execution(out, arm, binding, plan_digest):
    record = ice_runner.load(out / "execution.json")
    if (
        record["binding"] != binding
        or record["plan"] != plan_digest
        or type(record["slot"]) is not int
        or not 0 <= record["slot"] < WORKERS
        or record["timing"] != timing_evidence(out)
        or arm != measurement(out, record)
    ):
        raise ValueError("Changed simulator launch or timing evidence")


def duel(folder, seed, exe, mode, affinity, verify_mode, idx, planned, plan_digest):
    source, g = sim_bench.original(seed)
    ice_runner.frozen(g["policy"])
    actor = arena.RUNTIME / "ice-reuse.exe" if g.get("decoder") else ice_runner.ACTOR
    if digest(actor) != (
        g["decoder"]["sha256"] if g.get("decoder") else g["policy"]["actor"]
    ):
        raise ValueError("Historical player changed")

    def trial(label, runner):
        out = folder / str(seed) / label
        args = [
            "--book",
            source / "sample.book",
            "--choice",
            out / "choice.txt",
            "--profile",
            out / "timing.txt",
            "--rollout",
            out / "steps.dat",
            "--model",
            g["policy"]["model"],
            "--sample",
            "--seed",
            str(seed),
        ]

        def run(ready, slot):
            binding = sim_host.binding(runner)
            if binding != planned[label]:
                ready.abort()
                raise ValueError("Benchmark inputs changed before launch")
            ready.wait()
            start = time.perf_counter_ns()
            r = runner.run(
                out,
                {"bot": "Iraq", "side": 6, "exe": actor, "args": args},
                ice_runner.opponent(g, g.get("historical")),
                g["map"],
                seed,
                g["swap"],
                frames=ice_runner.load(source / "duel.json")["maxFrames"],
                profile=True,
                verify=False,
                timeout=900,
            )
            verify_start = time.perf_counter_ns()
            verified = not r["fault"] and runner.verify_replay(
                out, timeout=max(0, 900 - (verify_start - start) / 1e9)
            )
            end = time.perf_counter_ns()
            if (
                not verified
                or r["score"] != g["score"]
                or not identical(out, source, g)
            ):
                raise RuntimeError(f"Parity failure at {out} {r.get('error', '')}")
            if sim_host.binding(runner) != binding:
                raise ValueError("Benchmark inputs changed during launch")
            record = {
                "binding": binding,
                "plan": plan_digest,
                "slot": slot,
                "clock_ns": [start, verify_start, end],
                "timing": timing_evidence(out),
            }
            write(out / "execution.json", record)
            return measurement(out, record)

        return run

    jobs = [
        trial(label, runner)
        for label, runner in runners(exe, mode, affinity, verify_mode, idx).items()
    ]
    a, b = sim_bench.pair(*jobs[::-1])[::-1] if idx % 2 else sim_bench.pair(*jobs)
    return {
        "seed": seed,
        "swap": g["swap"],
        "frames": g["frames_played"],
        "stateHash": g["stateHash"],
        "map": g["map"],
        "enemy": g["enemy"],
        "trajectory": g["trajectory"],
        "stock": a,
        "test": b,
        "speedup": a["wall_s"] / b["wall_s"],
    }


def summary(rows, *, legacy=False):
    if [r["seed"] for r in rows] != list(SEEDS):
        raise ValueError("Incomplete sample")
    keys = ("wall_s", "advance_s", "play_s", "verify_s")
    for row in rows:
        if type(row["frames"]) is not int or not 0 < row["frames"] <= 60000:
            raise ValueError("Invalid frame count")
        for label in ("stock", "test"):
            m = row[label]
            if any(
                type(m[k]) not in (int, float) or not math.isfinite(m[k]) or m[k] <= 0
                for k in keys
            ):
                raise ValueError("Invalid timing")
            if (
                m["advance_s"] > m["play_s"]
                or m["play_s"] + m["verify_s"] > m["wall_s"] + 1e-6
            ):
                raise ValueError("Inconsistent timing")
        if (
            "speedup" in row
            and row["speedup"] != row["stock"]["wall_s"] / row["test"]["wall_s"]
        ):
            raise ValueError("Inconsistent speedup")
    frames = sum(r["frames"] for r in rows)
    report = {"frames": frames}
    for key in keys:
        before, after = [sum(r[k][key] for r in rows) for k in ("stock", "test")]
        report[key] = {"before": before, "after": after, "speedup": before / after}
    report.update(
        before_fps=frames / report["wall_s"]["before"],
        after_fps=frames / report["wall_s"]["after"],
        accepted=report["wall_s"]["speedup"] >= 1.03
        and sum(r["test"]["wall_s"] for r in rows if r["map"] == "ice")
        < sum(r["stock"]["wall_s"] for r in rows if r["map"] == "ice"),
    )
    if not legacy:
        report["measure"] = "paired per-duel latency, including stock verification"
    return report


def assess(mode, host, affinity, verify_mode):
    if mode in sim_host.VARIANTS:
        exe = sim_host.host_for(digest(host))
    else:
        exe = arena.HOST
    folder = RUNS / "sim-checks" / uuid.uuid4().hex[:10]
    folder.mkdir(parents=True)
    print(folder, flush=True)
    frozen = plan(exe, mode, affinity, verify_mode)
    write(folder / "plan.json", frozen)
    plan_digest = digest(folder / "plan.json")
    rows = []
    for i, seed in enumerate(SEEDS):
        if (ice_runner.OUT / "STOP").exists():
            raise InterruptedError("Pause requested")
        row = duel(
            folder,
            seed,
            exe,
            mode,
            affinity,
            verify_mode,
            i,
            frozen["pairs"][i],
            plan_digest,
        )
        rows.append(row)
        print(
            seed,
            row["map"],
            row["enemy"],
            row["frames"],
            row["stateHash"],
            "verified",
            round(row["stock"]["wall_s"], 2),
            "->",
            round(row["test"]["wall_s"], 2),
            flush=True,
        )
        write(folder / "duels.json", rows)
    result = summary(rows)
    if (
        plan(exe, mode, affinity, verify_mode) != frozen
        or digest(folder / "plan.json") != plan_digest
    ):
        raise ValueError("Benchmark inputs changed")
    proof = dict(frozen, plan=plan_digest, rows=rows, summary=result)
    write(folder / "proof.json", proof)
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["stock", "stock4", *sim_host.VARIANTS])
    parser.add_argument("--host", type=Path)
    parser.add_argument("--affinity", action="store_true")
    parser.add_argument("--verify-mode", default="stock4", choices=["stock", "stock4"])
    assess(**vars(parser.parse_args()))
