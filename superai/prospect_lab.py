"""Paired Ice diagnostics. Never feed opening timeouts or test games to the learner."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import re

import arena
from duel import RUNS, digest, player, write
import league_check
from league_pilot import load, model, plan_limit, verify
import match_slots
from miner_report import summarize
import terrain_pool

OPENING = 12288
MODES = {"base": [], "ore": ["--ore-policy"], "control": ["--policy-control"],
         "combined": ["--ore-policy", "--policy-control"]}


def run(actor, label, modes, *, version=66, workers=8, complete=False, transfer=False):
    if not re.fullmatch("[a-z0-9-]{1,48}", label) or not 1 <= workers <= match_slots.WORKERS:
        raise ValueError("Invalid name or worker count")
    if not modes or len(set(modes)) != len(modes) or set(modes) - MODES.keys():
        raise ValueError("Choose distinct modes")
    terrain_pool.register()
    root = RUNS / "prospect" / label
    root.mkdir(parents=True, exist_ok=True)
    checkpoint = model(version)
    book = checkpoint.with_suffix(".book")
    games = league_check.schedule()[:10 if transfer else 6]
    prior = load(root / "plan.json") if (root / "plan.json").exists() else None
    limit = plan_limit(prior) if complete else OPENING
    files = [checkpoint, book, actor, arena.HOST, arena.RUNNER, arena.RUNNER.with_suffix(".dll"),
             arena.RUNTIME / "archives.json"]
    plan = dict(version=version, experiments={m: MODES[m] for m in modes}, games=games,
                limit=limit, opening_only=not complete, files={str(f): digest(f) for f in files})
    if prior is not None:
        if plan != prior:
            raise ValueError("Different experiment at this path")
    else:
        write(root / "plan.json", plan)
    previous = load(root / "result.json") if (root / "result.json").exists() else None
    historical = {(r["index"], r["mode"]): r for r in previous["trials"]} if previous else {}

    def collect(job):
        index, mode = job
        game = games[index]
        folder = root / f"{mode}-{index:02d}"
        p = player(checkpoint, 6, name="Learner", rollout=folder / "steps.dat")
        p["exe"] = actor
        p["args"].extend(["--book", str(book), *MODES[mode], "--miner-log", str(folder / "miners.csv")])
        players = p, player("native-brutal", game["side"])
        receipt = folder / "receipt.json"
        if receipt.exists():
            row = load(receipt)
            expected = row
            if "miners" not in row:
                # Early prospect trials pinned miners.csv only in the signed-off
                # trial summary. Preserve their receipts when re-reading them.
                trial = historical.get((index, mode))
                if not trial or trial["receipt"] != row:
                    raise ValueError(f"Missing historical miner evidence at {folder}")
                expected = dict(row, miners=trial["miners"])
            if verify(folder, game, players, expected, limit=limit) != expected:
                raise ValueError(f"Changed evidence at {folder}")
        else:
            if folder.exists():
                raise ValueError(f"Incomplete fixture at {folder}")
            result = match_slots.run(folder, *players, game["map"], game["seed"], game["swap"],
                                     frames=limit, verify=True, profile=True, timeout=1500)
            if result["fault"] or not result["verified"]:
                raise RuntimeError(f"Match fault at {folder} {result.get('error')}")
            row = verify(folder, game, players, result, limit=limit)
            write(receipt, row)
        metrics = summarize(folder)
        early = metrics["by_12032"]
        print(mode, index, game["map"], "deliveries", early["deliveries"], "bales", early["bales"],
              "idle", early["idle_fraction"], "cash", early["credits"],
              ("outcome " + str(row["score"])) if complete else "opening only", flush=True)
        return dict(index=index, mode=mode, metrics=metrics, receipt=row, miners=digest(folder / "miners.csv"))

    jobs = [(i, m) for i in range(len(games)) for m in (modes if i % 2 == 0 else modes[::-1])]
    with ThreadPoolExecutor(workers) as pool:
        trials = list(pool.map(collect, jobs))
    if any(digest(Path(p)) != h for p, h in plan["files"].items()):
        raise ValueError("Experiment inputs changed")
    report = dict(opening_only=not complete, trials=trials, plan=digest(root / "plan.json"))
    if previous is not None:
        if report != previous:
            raise ValueError("Changed trial summary")
    else:
        write(root / "result.json", report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("actor", type=Path)
    parser.add_argument("label")
    parser.add_argument("--version", type=int, default=66)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--modes", choices=MODES, nargs="+", default=["base", "ore"])
    parser.add_argument("--complete", action="store_true")
    parser.add_argument("--transfer", action="store_true")
    a = parser.parse_args()
    run(a.actor.resolve(strict=True), a.label, a.modes, version=a.version, workers=a.workers,
        complete=a.complete, transfer=a.transfer)
