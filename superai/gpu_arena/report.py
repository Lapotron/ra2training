"""Recheck saved pairs offline. Writes only audit.json under the requested run."""
import argparse
import math
from pathlib import Path
import re
from statistics import median

import arena
import benchmark
import campaign_io as io
from duel import digest, write
from gpu_arena import duel
import short_game_trial as trial
import training_replays as tr


TIMES = ("wallMs", "loopMs", "advanceMs", "viewMs")


def require(test, message):
    if not test:
        raise ValueError(message)


def projection(profile, mode, views):
    calls = profile["calls"]
    if mode == "stock":
        require(not calls and not profile["diagnostics"], "Activity on projection control")
        return {}
    entry, = calls
    match = re.fullmatch(rf"arenaSight mode={mode} calls=(\d+) rebuilds=(\d+) cells=(\d+) elapsedNs=(\d+)", entry)
    require(match, "Missing projector counters or wrong mode")
    n, rebuilds, cells, ns = map(int, match.groups())
    require(n == views and 0 < rebuilds <= n and cells >= n and ns > 0, "Invalid projection counts")
    info = dict(calls=n, rebuilds=rebuilds, cells=cells, elapsedNs=ns)
    if mode in ("delta", "audit"):
        line, = profile["diagnostics"]
        delta = re.fullmatch(r"sightDelta visits=(\d+) unchanged=(\d+)", line)
        require(delta and 0 < int(delta[1]) <= cells and int(delta[2]) <= n, "Invalid delta trace")
        info.update(visits=int(delta[1]), unchanged=int(delta[2]))
    return info


def inspect(game, plan, case, actor, mode, repeat, core):
    row, model, source = trial.source(*case)
    expected, limit = tr._inspect(source, model, row, digest(model))
    raw = arena._results(game)
    cfg, seat = arena._config(*trial.setup(row, model, source, game, actor), row["map"],
                              row["seed"], row["swap"], limit)
    manifest = io.load(game/tr.MANIFEST)
    require(row["map"] == "ice" and limit == plan["frame_limit"] and seat == "p1"
            and cfg == io.load(game/"duel.json") and io.load(game/tr.CONFIG) == io.load(source/tr.CONFIG)
            and manifest["bots"]["Learner"]["sha256"] == plan["files"][str(actor)]
            and manifest["roundHashes"]["1"]["rulesHash"] == expected["rulesHash"]
            and manifest["mapSha256"] == expected["mapSha256"], f"Setup changed at {game}")
    old = arena._results(source)
    keys = ("seed", "winner", "status", "stateHash", "gameTimeFrames", "ordersSent",
            "ordersByKind", "decisions", "nativeAiProof", "waypoints")
    require(all(raw[k] == old[k] for k in keys) and not raw["faults"] and not raw["timingFault"]
            and raw["nativeBrutalVerified"] is True and raw["timingMode"] == "lockstep",
            f"Unverified or divergent game at {game}")
    evidence = benchmark._evidence(game)
    decisions = digest(game/"steps.dat")
    require(evidence[tr.REPLAY] == digest(source/tr.REPLAY) and decisions == digest(source/"steps.dat")
            and digest(game/"choice.txt") == digest(source/"choice.txt"), f"Trajectory changed at {game}")
    tr._log(game/"verify.log", row, expected)
    hashes = int(re.search(r"verified hashes=(\d+) ", (game/"verify.log").read_text())[1])
    ticks = io.load(game/tr.REPLAY)["ticks"]
    require(hashes == len(ticks) and all(t.get("state_hash") is not None for t in ticks),
            f"Partial stock verification at {game}")

    report = duel.profile(game)
    tokens = report["pipeline"].split()[1:]
    timing = {k: float(v) for k, v in (s.split("=") for s in tokens)}
    require(len(timing) == len(tokens) and timing["frames"] == row["frames_played"]
            and timing["views"] == raw["decisions"] and all(math.isfinite(timing[k]) and
                0 < timing[k] <= timing["wallMs"] for k in TIMES), f"Invalid timing at {game}")
    if core:
        activity = report["simulation"] = duel.core_execution(report, mode)
    else:
        activity = projection(report, mode, raw["decisions"])
    executed = bool(activity) and (bool(activity["bytes"]) if core else mode in ("cuda", "check"))
    receipt = game/"receipt.json"
    if receipt.is_file():
        data = io.load(receipt)
        if core and "gpu_work" in data["report"]:
            report["gpu_work"] = executed
        proof = dict(mode=mode, seed=row["seed"], repeat=repeat, frame_count=row["frames_played"],
                     wall_s=data["wall_s"], report=report, verified=True, stateHash=row["stateHash"],
                     decisions=decisions, evidence=evidence)
        require(data == proof and 0 < data["wall_s"] < math.inf, f"Receipt changed at {game}")
    else:
        # Historical zero-launch probes stopped before writing a receipt.
        # Recheck the evidence above. Never invent a wall_s or a prior receipt.
        require(core and mode != "stock" and not executed, f"Missing receipt at {game}")
        data = None
    row = dict(game=game.name, mode=mode, seed=row["seed"], repeat=repeat,
               frames=row["frames_played"], stateHash=row["stateHash"], hashes=hashes,
               receipt=digest(receipt) if data else None, evidence=evidence, decisions=decisions,
               stderr=digest(game/"match/engine/round-1.stderr.log"), activity=activity,
               gpu_work=executed, times={k: timing[k] for k in TIMES})
    return row, data


def ratios(pairs, mode, reference, active_only=False):
    selected = [p for p in pairs if not active_only or p[mode]["gpu_work"]]
    keys = list(TIMES)
    if selected and all("elapsedNs" in pair[m]["activity"] for pair in selected for m in (mode, reference)):
        keys.append("elapsedNs")
    summary = {"pairs": len(selected)}
    for key in keys if selected else ():
        source = "activity" if key == "elapsedNs" else "times"
        values = [(p[mode][source][key], p[reference][source][key]) for p in selected]
        relative = [a / b for a, b in values]
        summary[key] = dict(median=median(relative), minimum=min(relative), maximum=max(relative),
                            faster=sum(x < 1 for x in relative), aggregate=sum(a for a, b in values)
                            / sum(b for a, b in values), ratios=relative)
    return summary


def audit(run_id):
    require(re.fullmatch("[a-f0-9]{10}", run_id), "Invalid experiment ID")
    folder = duel.ROOT / run_id
    plan = io.load(folder/"plan.json")
    modes, cases, repeats = plan["modes"], plan["cases"], plan["repeats"]
    require("stock" in modes and set(modes) <= set(duel.MODES) and len(set(modes)) == len(modes)
            and len(cases) > 0 and cases == list(map(list, duel.FIXTURES[:len(cases)]))
            and 1 <= repeats <= 10, "Expected a complete paired plan")
    files = plan["files"]
    actor, = [Path(p) for p in files if Path(p).name == "frontier-io.exe"]
    core = any(Path(p).name == "vera_sight.dll" for p in files)
    require(str(arena.HOST) in files and len(files) == 7 and all(digest(Path(p)) == sha
            for p, sha in files.items()), "Experiment inputs changed")
    plan_digest = digest(folder/"plan.json")
    pairs, receipts = [], []
    for repeat in range(repeats):
        for i, case in enumerate(cases):
            seed = trial.source(*case)[0]["seed"]
            pair = {}
            for mode in modes if (i+repeat)%2 == 0 else reversed(modes):
                game = folder / f"{seed}-{repeat:02d}-{mode}"
                pair[mode], receipt = inspect(game, plan, case, actor, mode, repeat, core)
                receipts.append(receipt)
            counts = []
            for mode, row in pair.items():
                if mode == "stock":
                    continue
                counts.append({k: v for k, v in row["activity"].items()
                               if k not in ("pack_ns", "cuda_roundtrip_ns", "elapsedNs", "visits", "unchanged")})
            require(not counts or all(c == counts[0] for c in counts), "Mismatched paired work")
            pairs.append(pair)
    results = folder/"results.json"
    if results.is_file():
        require(None not in receipts and io.load(results) == dict(rows=receipts, plan=plan_digest),
                "Results differ from the recorded plan or receipts")
    else:
        require(None in receipts, "Missing aggregate results without an idle probe")
    totals = {}
    summaries = {}
    for mode in modes:
        rows = [p[mode] for p in pairs]
        totals[mode] = dict(games=len(rows), executed=sum(r["gpu_work"] for r in rows),
                            frames=sum(r["frames"] for r in rows),
                            counters={k: sum(r["activity"][k] for r in rows)
                                      for k in rows[0]["activity"] if k != "min"})
        if mode != "stock":
            summaries[mode+"/stock"] = ratios(pairs, mode, "stock")
    if core and "cuda" in modes:
        summaries["active_cuda/stock"] = ratios(pairs, "cuda", "stock", active_only=True)
    if "delta" in modes and "cuda" in modes:
        summaries["cuda/delta"] = ratios(pairs, "cuda", "delta")
    result = dict(plan=plan_digest, results=digest(results) if results.is_file() else None,
                  verified=len(receipts), prior_receipts=sum(r is not None for r in receipts),
                  totals=totals, elapsed_ratios=summaries,
                  method="Median paired elapsed time by seed and repeat. Lower is faster. "
                         "Host timing excludes separate stock verification. Concurrent load can vary.",
                  rows=[r for pair in pairs for r in pair.values()])
    write(folder/"audit.json", result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+")
    for run in parser.parse_args().runs:
        result = audit(run)
        print(run, result["verified"], "stock logs verified", result["totals"])
        for name, data in result["elapsed_ratios"].items():
            print(name, data["pairs"], {k: round(v["median"], 4) for k, v in data.items() if k != "pairs"})
