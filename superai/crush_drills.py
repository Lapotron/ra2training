"""Collect paired counterfactuals from a clean VERA battle on Ice."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import json
import os
import random
import subprocess

import arena

ROOT = arena.RUNTIME / "crush-school"
LAB = ROOT / "crush_lab.exe"
TANKS = ("HTNK", "APOC")
FOOT = ("E1", "E2", "INIT", "FLAKT")
DIRS = ((1,0), (1,1), (0,1), (-1,1), (-1,0), (-1,-1), (0,-1), (1,-1))
SITES = ((100,100),(101,97),(98,102),(103,99),(96,98),(101,104),(99,95),(97,101))


def fixtures(block):
    rng = random.Random(7931220 + block)
    x, y = SITES[block]
    for t in TANKS:
        for e in FOOT:
            for n in (1,2,3,4):
                for depth, width in ((1,1),(1,2),(1,3),(2,1),(2,2),(3,1)):
                    if n + depth > 5:
                        continue
                    for diagonal in (0,1):
                        dx, dy = DIRS[rng.randrange(4)*2 + diagonal]
                        stance = rng.choice([0,1,2] if e=="E1" else [0,2])
                        yield f"{t} {e} {x} {y} {dx} {dy} {n} {depth} {width} {stance}\n"


def guard_fixtures(block):
    # Out-of-distribution safety tests. SCREEN puts a deployed Guardian GI
    # beside a regular GI. Never include these rows when fitting the model.
    x, y = SITES[block]
    for tank in TANKS:
        for foot, width in (("GGI", 1), ("SCREEN", 2)):
            for n in (1, 2, 3, 4):
                for dx, dy in DIRS:
                    yield f"{tank} {foot} {x} {y} {dx} {dy} {n} 1 {width} 1\n"


def collect(block, guards=False):
    folder = ROOT / str(block)
    folder.mkdir(parents=True,exist_ok=True)
    cfg = dict(map="XMP32S8.MAP", seed=7931220+block, rules="full", bases=True,
               shortGame=True, unitCount=0, startingCredits=10000, superweapons=True,
               tickMs=22, intervalFrames=16, maxOrdersPerStep=128, maxFrames=60000,
               seats=[dict(name="Armor",side=6,color=0,startWaypoint=0),
                      dict(name="Guard",side=0,color=1,startWaypoint=6)])
    launch = folder/"scenario.json"
    launch.write_text(json.dumps(cfg))
    requests = "".join(guard_fixtures(block) if guards else fixtures(block))
    cmd = [LAB, arena.GAME, launch]
    result = subprocess.run(cmd, input=requests, capture_output=True, text=True,
                            env=dict(os.environ, RAYON_NUM_THREADS="1"),timeout=900)
    if result.returncode:
        raise RuntimeError(result.stderr[-800:])
    path = folder / ("guards.csv" if guards else "paired.csv")
    path.write_text(result.stdout, newline="")
    print(block, "pairs", (len(result.stdout.splitlines())-1)//2, flush=True)


def guard_report():
    summary = {}
    for block in range(len(SITES)):
        with (ROOT / str(block) / "guards.csv").open(newline="") as f:
            rows = list(csv.DictReader(f))
        cases = {line.strip().replace(" ", ",") for line in guard_fixtures(block)}
        for fire, move in zip(rows[::2], rows[1::2], strict=True):
            case = ",".join(list(fire.values())[:10])
            if (case not in cases or case != ",".join(list(move.values())[:10])
                    or fire["method"] != "0" or move["method"] != "1"):
                raise ValueError("Invalid safety drill")
            cases.remove(case)
            stats = summary.setdefault(fire["foot"], dict(pairs=0, fire_kills=0, move_kills=0))
            stats["pairs"] += 1
            stats["fire_kills"] += int(fire["kills"])
            stats["move_kills"] += int(move["kills"])
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers", type=int, default=6, choices=range(1,9))
    p.add_argument("--guards", action="store_true", help="Separate Guardian GI stress tests")
    args = p.parse_args()
    with ThreadPoolExecutor(args.workers) as pool:
        list(pool.map(lambda i: collect(i, args.guards), range(len(SITES))))
    if args.guards:
        print(json.dumps(guard_report(), indent=2))
