"""Paired Ice defense diagnostics on frozen, previously played training cases."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import uuid

import numpy as np

import arena
import benchmark
import campaign_io as io
from duel import digest, write, read_steps
import match_slots
import short_game_trial
import terrain_pool

# Each prior loss had two long intervals of blackouts. Use for regression
# diagnosis only, separate from the development and qualification sets.
CASES = ((71,33), (78,16), (79,6))
ROOT = io.RUNS / "spy-guard"


def outages(x):
    """Persistent, otherwise unexplained power cuts. Never label these as confirmed spies."""
    events = []
    start = None
    for i, row in enumerate(x):
        if row[2] == 0:
            if i and start is None and x[i-1,2] > 0:
                start = i
        elif start is not None:
            if (i-start in (7,8) and row[2] == x[start-1,2]
                    and np.all(x[start:i+1,3] == x[start-1,3])
                    and np.all(x[start:i+1,9] == x[start-1,9])):
                events.append(dict(frame=start*128, samples=i-start))
            start = None
    return events


def run(actor, workers):
    terrain_pool.register()
    root = ROOT / uuid.uuid4().hex[:10]
    root.mkdir(parents=True)
    pins = {str(f): digest(f) for f in (actor,arena.HOST,arena.RUNNER,arena.RUNNER.with_suffix(".dll"))}
    write(root / "plan.json", dict(cases=CASES,files=pins,limit=arena.FRAME_LIMIT))
    print("Comparing guarded Ice defenses",root,flush=True)

    def play(item):
        case, armed = item
        g,model,src = short_game_trial.source(*case)
        if g["map"]!="ice" or g["enemy_side"] not in (0,4):
            raise ValueError("Expected held training fixture on standard Ice versus Allies")
        game = root / f"{g['seed']}-{'guard' if armed else 'base'}"
        p,enemy = short_game_trial.setup(g,model,src,game,actor)
        p["args"].extend(["--guard-log",str(game/"dogs.csv")])
        if armed:
            p["args"].append("--spy-guard")
        row = match_slots.run(game,p,enemy,g["map"],g["seed"],g["swap"],
                              frames=arena.FRAME_LIMIT,profile=True,verify=True,timeout=1500)
        if (row["fault"] or not row["verified"] or not row.get("nativeBrutalVerified")
                or row["seed"]!=g["seed"] or row["p1_seat"]!="p1" or row.get("timingFault") or row.get("faults")
                or io.load(game/"match/manifest.json")["bots"]["Learner"]["sha256"] != pins[str(actor)]):
            raise ValueError(f"Bad arena game at {game}")
        if not armed and (row["stateHash"]!=g["stateHash"] or digest(src/"steps.dat") != digest(game/"steps.dat")):
            raise ValueError(f"Changed baseline at {game}")
        counters = Counter()
        for tick in io.load(arena._replay(game))["ticks"]:
            for cmd in tick["commands"]:
                if cmd["owner"] != 0:
                    continue
                payload = cmd["payload"]
                if isinstance(payload,dict) and "Guard" in payload:
                    counters["guard_commands"] += 1
        # Type tokens in VERA replays are interned. Count observed dog policy
        # requests from this actor, never guess from a scenario-local integer.
        import csv
        with (game/"dogs.csv").open(newline="") as stream:
            samples = list(csv.DictReader(stream))
        for field in ("posts","hires","intercepts"):
            counters[field] = max((int(d[field]) for d in samples),default=0)
        rec = dict(guard=armed, seed=g["seed"], score=row["score"], frames=row["frames_played"],
                   blackouts=outages(read_steps(game/"steps.dat",row["score"])["x"]),
                   counters=dict(counters), orders=row["ordersByKind"][0],
                   decisions=digest(game/"steps.dat"), evidence=benchmark._evidence(game),
                   dog_trace=digest(game/"dogs.csv"),
                   hash=row["stateHash"], verified=True)
        write(game/"receipt.json",rec)
        print(game.name,rec["score"],rec["frames"],rec["counters"],rec["blackouts"],flush=True)
        return rec

    jobs = [(case,armed) for case in CASES for armed in (False,True)]
    with ThreadPoolExecutor(workers) as pool:
        rows = list(pool.map(play,jobs))
    if any(digest(Path(p))!=h for p,h in pins.items()):
        raise ValueError("Changed experiment inputs")
    write(root/"results.json",dict(rows=rows,plan=digest(root/"plan.json")))
    return root


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("actor",type=Path)
    p.add_argument("--workers",type=int,default=6,choices=range(1,7))
    args=p.parse_args()
    print(run(args.actor.resolve(strict=True),args.workers))
