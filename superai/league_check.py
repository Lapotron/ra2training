"""Pair a frozen league candidate with its parent on fresh, mirrored Brutal fixtures."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import re

import arena
from duel import RUNS, digest, player, write
import match_slots
from league_pilot import COLUMN_ARGS, CONTROL_ARGS, SQUAD_ARGS, load, model, plan_limit, squad_players, verify
import terrain_pool

FIXTURES = (("ice", 0), ("ice", 6), ("ice", 9), ("ice-cross", 2), ("urban", 5))
ROLES = ("parent", "candidate")


def schedule():
    return [dict(map=room, side=side, swap=swap, kind="brutal", seed=441_300_000 + index)
            for index, (room, side) in enumerate(FIXTURES) for swap in (False, True)]


def compare(subset):
    scores = {}
    for role in ROLES:
        tally = Counter(row[role]["score"] for row in subset)
        scores[role] = dict(wins=tally[1], draws=tally[.5], losses=tally[0])
    diffs = [row["candidate"]["score"]-row["parent"]["score"] for row in subset]
    return dict(scores, improved=sum(d > 0 for d in diffs), worse=sum(d < 0 for d in diffs),
                unchanged=len(diffs)-sum(d != 0 for d in diffs))


def run(label, workers, watch=None, *, credit=None):
    if not re.fullmatch("[a-z0-9-]{1,48}", label) or not 1 <= workers <= match_slots.WORKERS:
        raise ValueError("Invalid experiment or workers")
    terrain_pool.register()
    root = RUNS / "league-pilot" / label
    source = load(root / "plan.json")
    if credit is not None and credit != source.get("credit", False):
        raise ValueError("Requested controller differs from the training plan")
    credit = source.get("credit", False)
    squads = "squad_args" in source
    if squads and (source["squad_args"] not in (list(SQUAD_ARGS), list(COLUMN_ARGS)) or credit):
        raise ValueError("Controller differs from the training plan")
    outcome = load(root / "result.json")
    if any(digest(root / name) != outcome["files"][name] for name in ("plan.json","candidate.bin","candidate.pt")):
        raise ValueError("Candidate changed")
    actor, = [Path(f) for f in source["files"] if Path(f).name == "frontier-io.exe"]
    parent = model(source["version"])
    book = parent.with_suffix(".book")
    if digest(root / "parent.bin") != digest(parent):
        raise ValueError("Parent disagrees with campaign")
    games = schedule()
    if {r["seed"] for r in games} & {r["seed"] for r in source["games"]}:
        raise ValueError("Reused training fixtures")
    folder = root / "check"
    folder.mkdir(exist_ok=True)
    inputs = (parent, book, actor, arena.HOST, arena.RUNNER, arena.RUNNER.with_suffix(".dll"),
              arena.RUNTIME / "archives.json")
    files = {str(f): digest(f) for f in inputs}
    if any(h != source["files"][p] for p,h in files.items()):
        raise ValueError("Inputs changed since training")
    files.update({str(root / (role+".bin")): digest(root / (role+".bin")) for role in ROLES})
    plan = dict(files=files, games=games)
    if credit:
        plan["credit"] = True
    if squads:
        plan["squad_args"] = source["squad_args"]
    # A new comparison gets the current cap even for a historical checkpoint.
    prior = load(folder / "plan.json") if (folder / "plan.json").exists() else None
    limit = plan_limit(prior)
    if prior is None or "limit" in prior:
        plan["limit"] = limit
    if prior is not None:
        if prior != plan:
            raise ValueError("Evaluation changed")
    elif not watch:
        write(folder / "plan.json", plan)

    def play(item):
        i, role = item
        game = games[i]
        out = folder / f"{role}-{i:02d}"
        file = out / "receipt.json"
        p = player(root / (role+".bin"), 6, name="Learner", rollout=out / "steps.dat")
        p["exe"] = actor
        p["args"].extend(["--book", str(book)])
        if credit:
            p["args"].extend(CONTROL_ARGS)
        players = p, player("native-brutal", game["side"])
        if squads:
            squad_players(game, out, players, source["squad_args"])
        if file.exists():
            row = load(file)
            if verify(out, game, players, row, limit=limit) != row:
                raise ValueError("Bad check receipt")
        else:
            if watch or out.exists():
                raise ValueError(f"No complete recording at {out}")
            result = match_slots.run(out, *players, game["map"], game["seed"], game["swap"],
                                     frames=limit, verify=True, profile=True, timeout=1500)
            if result["fault"] or not result["verified"]:
                raise RuntimeError(f"Match fault at {out} {result.get('error')}")
            row = verify(out, game, players, result, limit=limit)
            write(file, row)
        print(role, i, game["map"], game["side"], row["score"], row["frames_played"], flush=True)
        return row

    if watch:
        import replay_viewer
        if not re.fullmatch(r"(parent|candidate)-0[0-9]",watch):
            raise ValueError("Choose parent-00 to candidate-09")
        role, index = watch.split("-")
        play((int(index), role))
        return replay_viewer.watch(folder / watch).wait()

    jobs = [(i, role) for i in range(len(games)) for role in (ROLES if i % 2 == 0 else ROLES[::-1])]
    pairs = [{} for _ in games]
    with ThreadPoolExecutor(workers) as pool:
        for (i, role), row in zip(jobs, pool.map(play, jobs), strict=True):
            pairs[i][role] = row
    if any(digest(Path(p)) != h for p,h in files.items()):
        raise ValueError("Inputs changed while playing")
    summary = {name: compare([r for r in pairs if (r["parent"]["game"]["map"]=="ice") == standard])
               for name,standard in (("ice",True),("transfer",False))}
    report = dict(summary=summary, pairs=pairs)
    if (folder / "results.json").exists():
        if load(folder / "results.json") != report:
            raise ValueError("Evaluation evidence changed")
    else:
        write(folder / "results.json", report)
    print(summary)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("label")
    parser.add_argument("--workers",type=int,default=8)
    parser.add_argument("--watch")
    parser.add_argument("--credit", action="store_true", default=None, help="Require a credit-enabled pilot")
    args=parser.parse_args()
    run(args.label,args.workers,args.watch,credit=args.credit)
