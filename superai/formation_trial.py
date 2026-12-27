"""Matched stock Ice games on committed training fixtures. No training or promotion."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import re
import uuid

import arena
import benchmark
import campaign_io as io
from duel import digest, write
import match_slots
import short_game_trial as original
import squad_report
import training_replays as tr


ROOT = io.RUNS / "squad-guard"
CASES = ((79, 17), (79, 15), (79, 7), (82, 0), (82, 13), (82, 19), (82, 30), (80, 21))
FLAGS = {
    "base": (),
    "formation": ("--squads",),
    "column": ("--squads", "--contact-guard"),
    "guard": ("--contact-guard",),
    "combined": ("--squads", "--contact-guard", "--tank-priority"),
}
DEFAULT = ("base", "combined")


def case(text):
    if not re.fullmatch(r"[1-9][0-9]{0,3}:[0-9]{1,2}", text):
        raise argparse.ArgumentTypeError("Use version:index, for example 79:17")
    return tuple(map(int, text.split(":")))


def fixture(v, i):
    if not (1 <= v <= 9999 and 0 <= i < 100):
        raise ValueError("Bad campaign fixture")
    row, model, src = original.source(v, i)
    _, committed = tr._round(io.CAMPAIGN, v)
    if (row not in committed or row["map"] != "ice" or row["enemy_side"] not in (0, 4, 6, 7, 8, 9)
            or src.name[:8] != f"{v:04}-{i:02}-"):
        raise ValueError(f"Expected committed standard Ice Brutal fixture at {v}:{i}")
    folder, pinned, _, _ = tr._paths(io.CAMPAIGN, v, row)
    _, limit = tr._inspect(folder, pinned, row, digest(model))
    info = dict(version=v, index=i, seed=row["seed"], side=row["enemy_side"], swap=row["swap"],
                source=folder.name, model=digest(model), book=digest(src/"sample.book"),
                opening=digest(src/"choice.txt"), trajectory=digest(src/"steps.dat"),
                hash=row["stateHash"], frames=row["frames_played"], score=row["score"], limit=limit,
                last_stand=bool(row.get("resignation_controller")), resignation=row.get("resignation"))
    return row, model, src, info


def baseline(info, record):
    """Compare with the older training host without treating it as the paired control."""
    differences = [key for key in ("hash", "frames", "score", "trajectory") if record[key] != info[key]]
    return dict(matches=not differences, differences=differences,
                limit_changed=info["limit"] != arena.FRAME_LIMIT,
                original_last_stand=info["last_stand"], original_resignation=info["resignation"])


def aggregate(rows, modes):
    totals = {}
    for mode in modes:
        games = [r for r in rows if r["mode"] == mode]
        forms = [r["report"]["formation"] for r in games]
        tanks = [r["report"]["tank_orders"] for r in games]
        totals[mode] = dict(
            games=len(games), wins=sum(r["score"] == 1 for r in games),
            draws=sum(r["score"] == .5 for r in games), losses=sum(r["score"] == 0 for r in games),
            frames=sum(r["frames"] for r in games),
            advanced=sum(f["first_away"] is not None for f in forms),
            advanced_three=sum(f["first_three_away"] is not None for f in forms),
            away={k: sum(f["away"][k] for f in forms) for k in ("observations", "alone", "split", "grouped_3plus")},
            issued={k: sum(t["issued"][k] for t in tanks)
                    for k in ("ticks", "multi_ticks", "shared_ticks", "orders", "shared_orders")},
            **({"original_mismatches": [r["seed"] for r in games if not r["baseline"]["matches"]]}
               if mode == "base" else {}))
    return totals


def run(actor, workers=8, cases=CASES, modes=DEFAULT):
    if (not 1 <= workers <= min(12, match_slots.WORKERS) or not cases or not modes
            or len(set(cases)) != len(cases) or len(set(modes)) != len(modes) or set(modes)-FLAGS.keys()):
        raise ValueError("Use distinct cases and modes and 1–12 workers")
    actor = Path(actor).resolve(strict=True)
    fixtures = [fixture(*key) for key in cases]
    if len({f[3]["seed"] for f in fixtures}) != len(fixtures):
        raise ValueError("Duplicate scenario seed")
    files = (actor, arena.HOST, arena.RUNNER, arena.RUNNER.with_suffix(".dll"), arena.RUNTIME/"archives.json")
    pins = {str(p): digest(p) for p in files}
    root = ROOT / uuid.uuid4().hex[:10]
    root.mkdir(parents=True)
    plan = dict(cases=[f[3] for f in fixtures], modes={m: FLAGS[m] for m in modes}, files=pins,
                limit=arena.FRAME_LIMIT, reporter=digest(squad_report.__file__), actor=str(actor))
    write(root/"plan.json", plan)
    plan_hash = digest(root/"plan.json")
    print("Stock Ice squad comparisons", root, flush=True)

    def play(item):
        (g, model, src, info), mode = item
        folder = root / f"{g['seed']}-{mode}"
        learner, enemy = original.setup(g, model, src, folder, actor)
        learner["args"].extend(["--squad-log", str(folder/"tanks.csv"), *FLAGS[mode]])
        cfg, seat = arena._config(learner, enemy, "ice", g["seed"], g["swap"], arena.FRAME_LIMIT)
        match = match_slots.run(folder, learner, enemy, "ice", g["seed"], g["swap"],
                                frames=arena.FRAME_LIMIT, profile=True, verify=True, timeout=1800)
        if match["fault"] or not match["verified"]:
            raise ValueError(f"Unverified fixture {folder}: {match.get('error')}")
        raw = arena._results(folder)
        engine = io.load(folder/tr.CONFIG)
        manifest = io.load(folder/tr.MANIFEST)
        if (match["p1_seat"] != seat or seat != "p1" or not match.get("nativeBrutalVerified")
                or match.get("timingFault") or match.get("faults") or match["seed"] != g["seed"]
                or raw["stateHash"] != match["stateHash"] or io.load(folder/"duel.json") != cfg
                or tr.recorded_limit(cfg, engine, raw) != arena.FRAME_LIMIT
                or manifest["bots"]["Learner"]["sha256"] != pins[str(actor)]
                or digest(folder/"choice.txt") != info["opening"]):
            raise ValueError(f"Unexpected paired setup or result at {folder}")
        tr._log(folder/"verify.log", match,
                dict(status=raw["status"], winners=[raw["winner"]] if raw["winner"] else [],
                     rulesHash=manifest["roundHashes"]["1"]["rulesHash"], mapSha256=manifest["mapSha256"]))
        report = squad_report.summarize(folder)
        if (report["seed"] != g["seed"] or report["start"] != (6 if g["swap"] else 0)
                or report["opponent"] != g["enemy_side"] or report["frames"] != match["frames_played"]
                or report["score"] != match["score"] or "tank_orders" not in report
                or report["formation"]["peak"] and not report["tank_orders"]["callbacks"]):
            raise ValueError(f"Campaign seat, outcome or tank trace mismatch at {folder}")
        rec = dict(mode=mode, seed=g["seed"], side=g["enemy_side"], swap=g["swap"],
                   score=report["score"], frames=report["frames"], hash=raw["stateHash"], verified=True,
                   trajectory=digest(folder/"steps.dat"), tanks=digest(folder/"tanks.csv"),
                   evidence=benchmark._evidence(folder), plan=plan_hash, report=report)
        if mode == "base":
            rec["baseline"] = baseline(info, rec)
            if not rec["baseline"]["matches"]:
                print("WARNING stock baseline differs from training", g["seed"], rec["baseline"], flush=True)
        write(folder/"receipt.json", rec)
        print(folder.name, rec["score"], rec["frames"], "away", report["formation"]["away"],
              "attack", report["tank_orders"]["issued"], flush=True)
        return rec

    jobs = [(f, mode) for f in fixtures for mode in modes]
    with ThreadPoolExecutor(workers) as pool:
        rows = list(pool.map(play, jobs))
    if (digest(root/"plan.json") != plan_hash or digest(squad_report.__file__) != plan["reporter"]
            or any(digest(p) != h for p, h in pins.items())
            or any(fixture(*key)[3] != f[3] for key,f in zip(cases,fixtures,strict=True))):
        raise ValueError("Trial plan or frozen inputs changed")
    summary = aggregate(rows, modes)
    write(root/"results.json", dict(rows=rows, plan=plan_hash, summary=summary))
    print("Verified training diagnostics", summary, flush=True)
    return root


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("actor", type=Path)
    parser.add_argument("--workers", type=int, choices=range(1,13), default=8)
    parser.add_argument("--cases", nargs="+", type=case, default=CASES)
    parser.add_argument("--modes", nargs="+", choices=tuple(FLAGS), default=DEFAULT)
    options = parser.parse_args()
    run(options.actor, options.workers, options.cases, options.modes)
