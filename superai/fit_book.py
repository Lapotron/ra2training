"""Fit a two-leaf policy from opening trials. Censored games are not wins."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
from statistics import mean
import math
import re

import arena
from duel import write, digest
from terrain_pool import TRAIN_MAPS


def fit(inputs, output):
    branches = [defaultdict(list), defaultdict(list)]
    distances = [[], []]
    sources = {}
    for run in inputs:
        meta = json.loads((run / "inputs.json").read_text())
        rows = json.loads((run / "outcomes.json").read_text())
        if len(rows) != len(meta["jobs"]):
            raise ValueError("Finish all trials before fitting")
        sources[run.name] = digest(run / "outcomes.json")
        for r in rows:
            if r["map"] not in TRAIN_MAPS or r["seed"] >= 700_000_000:
                raise ValueError("Refusing held-out or evaluation data")
            folder = run / r["folder"]
            cfg = json.loads((folder / "duel.json").read_text())
            r["frame_limit"] = cfg["maxFrames"]
            if cfg["seed"] != r["seed"] or cfg["map"] != arena.MAPS[r["map"]][0]:
                raise ValueError("Match configuration differs")
            with (folder / "bot.log").open() as f:
                xy = re.search(r"SMCV@(\d+),(\d+)", f.readline())
            distance = math.dist(list(map(int, xy.groups())), cfg["rally"])
            token = r["opening"]
            which = int(token.startswith("R"))
            distances[which].append(distance)
            branches[which][token].append(r)
    if max(distances[0]) >= min(distances[1]):
        raise ValueError("Use separate short and long range trials for calibration")
    threshold = round((max(distances[0]) + min(distances[1])) / 2)

    def reward(r):
        frac = r["frames"] / r["frame_limit"]
        return 1 - 0.1 * frac if r["score"] == 1 else 0.15 * frac

    def grade(group):
        # Every opening must face the same mix of scenarios within its family.
        combinations = {
            tuple(sorted((r["map"], r["enemy"], r["swap"], r["seed"]) for r in trials))
            for trials in group.values()
        }
        if len(combinations) != 1:
            raise ValueError("Unbalanced comparison")
        return {token: mean(reward(r) for r in trials) for token, trials in group.items()}

    scores = [grade(group) for group in branches]
    choices = [max(sorted(g), key=g.get) for g in scores]
    output.parent.mkdir(exist_ok=True, parents=True)
    with output.open("x") as f:
        print("RA2OPEN1", threshold, *choices, file=f)
    write(
        output.with_suffix(".json"),
        dict(
            sources=sources, distance=threshold, selected=choices, grades=scores, sha256=digest(output)
        ),
    )
    print(output.read_text())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    p.add_argument("runs", type=Path, nargs="+")
    args = p.parse_args()
    fit(args.runs, args.output)
