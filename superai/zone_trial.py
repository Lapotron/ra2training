"""Paired observation-throughput check. Never change bindings of shared Arena modules."""

import argparse
import importlib.util
import re
import uuid
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path

import arena
import build_v1_runner as build
import campaign_io as io
import match_slots
import sim_bench
import sim_host
import terrain_pool
from duel import digest, write

SELECTED = arena.RUNTIME / "zone-choice.json"


@lru_cache(maxsize=32)
def projected(original, exe, host=None):
    if original.HOST != arena.HOST:
        raise ValueError("This transport is restricted to stock VERA")
    spec = importlib.util.spec_from_file_location("_learner_transport", arena.__file__)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod._env = original._env
    mod.subprocess = original.subprocess
    mod.MAPS = original.MAPS
    mod.RUNNER = exe
    mod.HOST = host or original.HOST
    mod.verifier = original
    mod.verify_replay = original.verify_replay
    return mod


def actor():
    exe = Path(io.load(io.SELECTED)["actor"])
    if digest(exe) != build.READER:
        raise ValueError("Unrecognized player")
    return exe


def measure(out, g, src, exe, use, view_trial=False):
    checked = io.evidence(g, src, out, exe)
    pipe = io.load(out / "match/pipeline-1.json")
    if (
        pipe.get("learnerViews", 0) != (pipe["decisions"] if use else 0)
        or not 0 < pipe["botObservationBytes"]
        or not pipe["decisions"]
        or io.load(out / "match/manifest.json")["bots"]["Learner"]["sha256"]
        != digest(exe)
    ):
        raise ValueError("Unexpected projection dispatch")
    if view_trial:
        log = (out / "match/engine/round-1.stderr.log").read_text()
        stamp = re.search(r"^veraPipeline .*?\bviewMs=([0-9.]+)", log, re.M)
        if not stamp or not 0 < float(stamp[1]) < checked["play_ms"]:
            raise ValueError("Missing observation profile")
        checked["view_ms"] = float(stamp[1])
    return checked


def summarize(data):
    pairs = data["pairs"]
    numbers = {}
    keys = (
        ("play_ms", "view_ms", "observations")
        if "host" in data
        else ("play_ms", "wait_ms", "observations")
    )
    for k in keys:
        a, b = [
            sum(row[arm]["data"][k] for row in pairs) for arm in ("base", "candidate")
        ]
        numbers[k] = dict(before=a, after=b, factor=a / b)
    return numbers


def view_host():
    import build_view_host

    return build_view_host.runner()


def trial(view_trial=False):
    exe = actor()
    runner = build.runner()
    host = view_host() if view_trial else None
    terrain_pool.register()
    cfg = sim_host.settings()
    root = (
        io.RUNS
        / ("view-trials" if view_trial else "zone-trials")
        / uuid.uuid4().hex[:10]
    )
    print(root, flush=True)

    def play(index):
        g, src = io.fixture(index)

        def job(use):
            def run(ready, slot):
                engine = sim_host.runner_for(cfg, slot, False)
                if use or view_trial:
                    engine = projected(engine, runner, host if use else None)
                label = "candidate" if use else "base"
                out = root / str(g["seed"]) / label
                binding = sim_host.binding(engine)
                ready.wait()
                r = engine.run(
                    out,
                    *io.players(g, src, out, exe),
                    g["map"],
                    g["seed"],
                    g["swap"],
                    frames=io.load(src / "duel.json")["maxFrames"],
                    profile=True,
                    verify=True,
                    timeout=1200,
                )
                if r["fault"] or not r["verified"] or r["score"] != g["score"]:
                    raise ValueError(f"Failed at {out}: {r.get('error')}")
                evidence = measure(out, g, src, exe, use or view_trial, view_trial)
                if sim_host.binding(engine) != binding:
                    raise ValueError("Launch parameters changed")
                return label, dict(slot=slot, binding=binding, data=evidence)

            return run

        first = io.FIXTURES.index(index) % 2 == 0
        pair = dict(sim_bench.pair(job(first), job(not first)))
        print(
            g["seed"],
            {a: round(v["data"]["play_ms"]) for a, v in pair.items()},
            flush=True,
        )
        return pair

    with ThreadPoolExecutor(3) as pool:
        pairs = list(pool.map(play, io.FIXTURES))
    data = dict(
        pairs=pairs,
        actor=digest(exe),
        path=str(runner),
        manifest=digest(runner.with_suffix(".dll")),
    )
    if host:
        data["host"] = digest(host)
    write(root / "proof.json", data)
    print(summarize(data), flush=True)


def approved(proof):
    """Reconstruct all ten bindings and validate against frozen public matches."""
    proof = proof.resolve(strict=True)
    view_trial = proof.parent.parent == io.RUNS / "view-trials"
    if (
        proof.name != "proof.json"
        or (not view_trial and proof.parent.parent != io.RUNS / "zone-trials")
        or not re.fullmatch("[0-9a-f]{10}", proof.parent.name)
    ):
        raise ValueError("Not a zone trial")
    before = digest(proof)
    data = io.load(proof)
    exe, runner = actor(), build.runner()
    host = view_host() if view_trial else None
    if ("host" in data) != view_trial or (host and data["host"] != digest(host)):
        raise ValueError("Unrecognized simulation host")
    if (
        data["actor"] != digest(exe)
        or data["path"] != str(runner)
        or data["manifest"] != digest(runner.with_suffix(".dll"))
    ):
        raise ValueError("Unrecognized observation build")
    cfg = sim_host.settings()
    for index, pair in zip(io.FIXTURES, data["pairs"], strict=True):
        g, src = io.fixture(index)
        used = set()
        for label in ("base", "candidate"):
            arm = pair[label]
            slot = arm["slot"]
            if (
                type(slot) is not int
                or slot not in range(match_slots.WORKERS)
                or slot in used
            ):
                raise ValueError("Invalid trial worker")
            used.add(slot)
            engine = sim_host.runner_for(cfg, slot, False)
            use = label == "candidate"
            if use or view_trial:
                engine = projected(engine, runner, host if use else None)
            out = proof.parent / str(g["seed"]) / label
            if (
                sim_host.binding(engine) != arm["binding"]
                or measure(out, g, src, exe, use or view_trial, view_trial)
                != arm["data"]
            ):
                raise ValueError("Changed launch or match evidence")
        if view_trial:

            def lengths(label):
                profile = io.load(
                    proof.parent / str(g["seed"]) / label / "match/pipeline-1.json"
                )
                return tuple(
                    profile[key]
                    for key in (
                        "viewBytes",
                        "parsedViews",
                        "decisions",
                        "learnerViews",
                        "botObservationBytes",
                    )
                )

            if lengths("base") != lengths("candidate"):
                raise ValueError(
                    "Simulation changed observation size or decision count"
                )
    totals = summarize(data)
    if view_trial:
        totals.pop("observations")
    if any(not row["factor"] > 1 for row in totals.values()) or digest(proof) != before:
        raise ValueError("No reproducible throughput improvement")
    result = dict(
        proof=str(proof),
        sha=before,
        actor=data["actor"],
        path=str(runner),
        assembly=data["manifest"],
        runner=digest(runner),
    )
    if host:
        result.update(host=str(host), host_sha=digest(host))
    return result


def active(reader):
    if not reader or reader["sha"] != build.READER or not SELECTED.exists():
        return None
    selection = io.load(SELECTED)
    if approved(Path(selection["proof"])) != selection:
        raise ValueError("Observation selection no longer matches its trial")
    return selection


def run(out, p, enemy, map_name, seed, swap, *, timeout, profile):
    selected = p["transport"]
    if (
        p["reader"]["sha"] != selected["actor"]
        or selected["actor"] != build.READER
        or p["side"] != 6
        or "--rollout" not in p["args"]
        or not profile
    ):
        raise ValueError("Unexpected player for training transport")
    runner = Path(selected["path"])
    host = Path(selected["host"]) if "host" in selected else None
    host_sha = selected.get("host_sha")
    if p.get("resignation"):
        cfg = p["resignation"]
        if (cfg["actor"] != selected["actor"] or cfg["transport"] != selected["sha"]
                or cfg["limit"] != arena.FRAME_LIMIT or p["bot"] != "Learner"
                or enemy["bot"] != "native-brutal" or "--short-game" not in p["args"]):
            raise ValueError("Endgame controller requires the approved local Iraq learner")
        host, host_sha = Path(cfg["host"]), cfg["sha"]
    setting = sim_host.settings()
    with match_slots.slot() as index:
        original = sim_host.runner_for(setting, index, False)
        engine = projected(original, runner, host)
        result = engine.run(
            out, p, enemy, map_name, seed, swap, profile=True, timeout=timeout
        )
    if not result["fault"]:
        pipe = io.load(out / "match/pipeline-1.json")
        if (
            pipe.get("learnerViews") != pipe["decisions"]
            or pipe["decisions"] <= 0
            or (host and digest(host) != host_sha)
            or digest(runner) != selected["runner"]
            or digest(runner.with_suffix(".dll")) != selected["assembly"]
        ):
            raise ValueError("Training observation transport changed")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--view-host",
        action="store_true",
        help="Pair both projections against the private Rust host",
    )
    parser.add_argument(
        "--select", type=Path, help="Verify and select a completed paired trial"
    )
    args = parser.parse_args()
    if args.select:
        choice = approved(args.select)
        write(SELECTED, choice)
        print(summarize(io.load(args.select)))
    else:
        trial(args.view_host)
