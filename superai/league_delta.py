"""Evaluate both policies on identical, recorded parent observations. No fitting."""

import argparse
import json
import re

import numpy as np
import torch

from duel import RUNS, digest, read_steps, write
from learner import MODEL_MAGIC, Policy

NAMES = ("economy", "composition", "target", "posture")


def read_actor(path, expected):
    if digest(path) != expected:
        raise ValueError("Actor differs from the paired test")
    data = path.read_bytes()
    if not data.startswith(MODEL_MAGIC):
        raise ValueError("Invalid policy version")
    values = torch.from_numpy(np.frombuffer(data[len(MODEL_MAGIC):], "<f4").copy())
    policy = Policy().eval()
    offset = 0
    with torch.no_grad():
        for p in policy.actor_parameters():
            size = p.numel()
            p.copy_(values[offset:offset+size].view_as(p))
            offset += size
    if offset != len(values) or not values.isfinite().all():
        raise ValueError("Malformed weights")
    return policy


def stats(changed, n):
    return dict(games=n, decisions=len(changed), changed=int(changed.any(-1).sum()),
                per_head=dict(zip(NAMES, changed.sum(0).tolist(), strict=True)))


@torch.no_grad()
def compare(label):
    if not re.fullmatch("[a-z0-9-]{1,48}", label):
        raise ValueError("Invalid league name")
    root = RUNS / "league-pilot" / label
    folder = root / "check"
    plan = json.loads((folder / "plan.json").read_bytes())
    pairs = json.loads((folder / "results.json").read_bytes())["pairs"]
    policies = []
    for name in ("parent.bin", "candidate.bin"):
        path = root / name
        policies.append(read_actor(path, plan["files"][str(path)]))
    diffs, rows = [], []
    for i,(game,pair) in enumerate(zip(plan["games"],pairs,strict=True)):
        file = folder / f"parent-{i:02d}" / "steps.dat"
        if (any(not r["verified"] or r["game"] != game for r in pair.values())
                or digest(file) != pair["parent"]["trajectory"]):
            raise ValueError("Changed evaluation game")
        episode = read_steps(file, pair["parent"]["score"])
        x = torch.from_numpy(episode["x"])[None]
        mask = torch.from_numpy(episode["mask"])
        actions = [m(x)[0][0].masked_fill(~mask, -torch.inf).argmax(-1) for m in policies]
        if not torch.equal(actions[0], torch.from_numpy(episode["a"])):
            raise ValueError("Could not reproduce recorded decisions")
        changed = actions[0] != actions[1]
        diffs.append(changed)
        rows.append(dict(game=game, same_final_state=pair["parent"]["stateHash"]==pair["candidate"]["stateHash"],
                         **stats(changed, 1)))
    totals = stats(torch.cat(diffs), len(pairs))
    totals["same_final_state"] = sum(r["same_final_state"] for r in rows)
    write(folder / "changes.json", dict(totals=totals, pairs=rows))
    return totals


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("label")
    torch.set_num_threads(1)
    print(compare(ap.parse_args().label))
