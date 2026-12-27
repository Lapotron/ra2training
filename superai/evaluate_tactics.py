"""Greedy, paired native Brutal matches outside training. No promotion or weight updates."""
import argparse
import csv
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import time

import arena
import duel
import fight_ice
import match_slots
import selfplay8
import tactical_player

SIDES = (0, 6, 9)  # America, Iraq, Yuri
LEAGUE = duel.RUNS / "ice-remote-tactics"


def models(maneuver_only):
    if maneuver_only:
        fight_ice.build.BASE.mkdir(exist_ok=True, parents=True)
        _, policy, book = fight_ice.player("v0047")
        return tactical_player.actor(), ((policy, book), (policy, book))
    import checkpoint_sync
    state = checkpoint_sync.read_state(LEAGUE)
    settings = state["settings"]
    actor = tactical_player.validate(Path(settings["battle_actor"]))
    v = state["version"]
    if v < 1 or duel.digest(actor) != settings["player"]:
        raise ValueError("Need a completed tactical round and its original player")
    pair = []
    for version, sha in ((0, settings["initial_policy"]), (v, state["sha256"])):
        model = LEAGUE / f"v{version:04d}.bin"
        book = model.with_suffix(".book")
        if duel.digest(model) != sha or duel.digest(book) != settings["book"]:
            raise ValueError("Changed checkpoint or opening book")
        pair.append((model, book))
    return actor, pair


def fixtures(seed, count, sides=SIDES):
    for n in range(count):
        for side in sides:
            for swap in (False, True):
                for variant in (0, 1):
                    yield seed + n, side, swap, variant


def report(rows):
    pairs = {}
    for row in rows:
        key = (row["seed"], row["side"], row["swap"])
        arm = row["variant"]
        pair = pairs.setdefault(key, {})
        if (row["verified"] is not True or arm not in (0, 1) or arm in pair
                or row["score"] not in (0., .5, 1.)):
            raise ValueError("Unverified, duplicate or invalid result")
        pair[arm] = row["score"]
    if not pairs or any(len(p) != 2 for p in pairs.values()):
        raise ValueError("Missing paired result")
    def summary(group):
        delta = [p[1]-p[0] for p in group]
        def wdl(i):
            return [sum(p[i] == score for p in group) for score in (1., .5, 0.)]
        return dict(baseline=wdl(0), candidate=wdl(1), improved=sum(d>0 for d in delta),
                    worse=sum(d<0 for d in delta), tied=delta.count(0))
    return dict(total=summary(list(pairs.values())), countries={
        fight_ice.COUNTRIES[s]:summary([p for (_, side, _), p in pairs.items() if side == s])
        for s in SIDES if any(k[1] == s for k in pairs)})


def run(args):
    actor, policies = models(args.maneuver_only)
    out = arena.RUNTIME / "crush-school" / f"comparison-{time.time_ns()}"
    return run_panel(args, actor, policies, out)


def run_panel(args, actor, policies, out):
    out.mkdir(exist_ok=False, parents=True)
    print(out, flush=True)
    duel.write(out/"inputs.json", dict(options=vars(args), actor=duel.digest(actor),
                                      models=[dict(name=p.name, sha=duel.digest(p), book=duel.digest(b))
                                              for p, b in policies]))
    def play(job):
        i, (seed, side, swap, variant) = job
        path = out / str(i)
        path.mkdir()
        model, book = policies[variant]
        p = duel.player(model, 6, name="Learner")
        p["exe"] = actor
        log = path / "roll.csv"
        p["args"].extend(["--book", str(book), *selfplay8.FLAGS, "--roll-log", str(log),
                          "--squad-log", str(path/"squad.csv")])
        if args.maneuver_only and not variant:
            p["args"].append("--no-roll")
        with match_slots.slot():
            row = arena.run(path, p, duel.player("native-brutal", side), "ice", seed, swap,
                            frames=60000, verify=True, timeout=1800)
        duel.write(path/"result.json", row)
        if (row["fault"] or not row["verified"] or not row["nativeBrutalVerified"]
                or row["seed"] != seed or row["waypoints"]["p1"] != (6 if swap else 0)):
            raise RuntimeError(f"Invalid game at {path}")
        with log.open(newline="") as f:
            orders = sum(1 for _ in csv.DictReader(f))
        print(i, seed, side, swap, variant, row["score"], orders, flush=True)
        return dict(seed=seed, side=side, swap=swap, variant=variant, verified=True,
                    frames=row["frames_played"], score=row["score"], orders=orders,
                    replay=duel.digest(arena._replay(path)))
    with ThreadPoolExecutor(args.workers) as pool:
        rows = list(pool.map(play, enumerate(fixtures(args.seed, args.seeds, args.sides))))
    results = report(rows)
    duel.write(out/"report.json", dict(matches=rows, results=results))
    print(json.dumps(results, indent=2))


def best_replay():
    # Compare within the newest complete panel only. Never substitute a
    # baseline game or a different checkpoint when the candidate loses.
    root = arena.RUNTIME / "crush-school"
    panels = sorted(root.glob("comparison-*/report.json"), reverse=True)
    if not panels:
        raise ValueError("Run evaluate_tactics.py first")
    panel = panels[0]
    data = json.loads(panel.read_bytes())
    rows = data["matches"]
    if report(rows) != data["results"]:
        raise ValueError("Changed evaluation report")
    i, row = max(((i, r) for i, r in enumerate(rows) if r["variant"] == 1),
                 key=lambda pair: (pair[1]["score"], pair[1]["orders"]))
    folder = panel.parent / str(i)
    if duel.digest(arena._replay(folder)) != row["replay"]:
        raise ValueError("The evaluation replay has changed")
    return folder, row


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--watch", action="store_true", help="Open best candidate from the latest panel")
    parser.add_argument("--maneuver-only", action="store_true", help="Published v0047, rolling off vs on")
    parser.add_argument("--workers", type=int, choices=range(1,33), default=8)
    parser.add_argument("--seed", type=int, default=70_645_000)
    parser.add_argument("--seeds", type=int, choices=range(1,17), default=1)
    parser.add_argument("--sides", type=int, nargs="+", choices=SIDES, default=SIDES)
    args = parser.parse_args()
    if not 1 <= args.seed <= 1_000_000_000 or len(set(args.sides)) != len(args.sides):
        parser.error("Check the starting seed and duplicate sides")
    if args.watch:
        folder, row = best_replay()
        print(folder, row, flush=True)
        arena.watch(folder)
    else:
        run(args)
