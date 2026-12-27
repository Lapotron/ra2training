"""TStarBot-X inspired offline trial. Keep recurrent games whole and reweight the loss exactly.

Only fitting games set the frequencies. The reference assigns each real choice
a mass of 1 / choices_in_game. The trial multiplies that by the capped inverse
frequency of that action *within its own head*, then normalizes globally.
"""
import math
import random
import statistics
import time
from collections import defaultdict

import torch
from torch import nn

import arena
import gpu_replay
import learn_v2
import transformer_probe as study
import unit_policy as policy
from duel import digest, write

ROOT = arena.RUNTIME / "rare-actions"
HEADS = learn_v2.HEADS
SEEDS = (321, 912, 1543)


def choices(batch):
    return torch.stack([m.sum(-1) > 1 for m in batch.legal.split(HEADS, -1)], dim=-1)


def frequencies(train):
    if not train:
        raise ValueError("missing training games")
    counts = torch.zeros(sum(HEADS), dtype=torch.long, device=train[0].labels.device)
    games = 0
    for b in train:
        games += len(b.labels)
        valid = choices(b)
        for h, count in enumerate(counts.split(HEADS)):
            count.scatter_add_(0, b.labels[..., h].reshape(-1), valid[..., h].long().reshape(-1))
    weights = (games / counts.clamp_min(1).float()).clamp(min=1, max=10)
    # No observed label can train a missing action. Never promote those labels
    # to the rare-action test set.
    weights[counts == 0] = 1
    return counts, weights


def lookup(labels, table):
    return torch.stack([v[labels[..., h]] for h, v in enumerate(table.split(HEADS))], dim=-1)


def masses(train, table):
    result, games = [], 0
    for b in train:
        mask = choices(b)
        n = mask.sum((1, 2), keepdim=True)
        result.append(mask * lookup(b.labels, table) / n.clamp_min(1))
        games = games + (n > 0).sum()
    total = sum(w.sum() for w in result)
    if total <= 0:
        raise ValueError("no nontrivial decisions")
    return [w * (games / total) / (w.sum((1, 2)) > 0).sum().clamp_min(1) for w in result]


def nll(logits, labels):
    return torch.stack([-scores.float().log_softmax(-1).gather(-1, labels[..., h:h+1]).squeeze(-1)
                        for h, scores in enumerate(logits.split(HEADS, -1))], dim=-1)


@torch.no_grad()
def validation(model, batches, table):
    report = policy.evaluate(model, batches)
    loss, rare = [], []
    for b in batches:
        scores, _, _ = model(b.x, b.legal, b.labels)
        loss.append(nll(scores, b.labels).flatten())
        rare.append((choices(b) & (lookup(b.labels, table) > 1)).flatten())
    active = torch.cat(rare)
    report["rare_count"] = int(active.sum())
    report["rare_nll"] = float(torch.cat(loss)[active].mean()) if active.any() else None
    return report


def split():
    fit, hold, _, _ = study.data()
    _, _, records = gpu_replay.scan(study.ice_runner.OUT, window=1_000_000)
    later = [r for r in records if 10 <= r["round"] <= 11 and not r["demo"]]
    if (any(sum(r["round"] == i for r in later) != 14 for i in (10, 11))
            or len({r["seed"] for r in fit + hold + later}) != len(fit + hold + later)):
        raise ValueError("missing or overlapping comparison games")
    return fit, hold, later


def run(epochs=8):
    ROOT.mkdir(exist_ok=True)
    torch.set_num_threads(2)
    sets = split()
    train, hold, later = [policy.batches(group, "cuda") for group in sets]
    counts, table = frequencies(train)
    weights = {"uniform": masses(train, torch.ones_like(table)), "rare": masses(train, table)}
    report = dict(epochs=epochs, seeds=SEEDS, heads=study.NAMES, fitting_counts=counts.tolist(),
                  weights=table.tolist(), splits=[[r["sha"] for r in s] for s in sets], trials=[])
    averages = defaultdict(list)
    for name, params in (("gru", (False, False, False)), ("conditional", (True, True, True))):
        for seed in SEEDS:
            for mode, mass in weights.items():
                torch.manual_seed(seed)
                model = policy.Agent(*params).cuda()
                opt = torch.optim.AdamW(model.parameters(), lr=0.001, fused=True)
                order = list(range(len(train)))
                rng = random.Random(seed)
                torch.cuda.synchronize()
                t = time.perf_counter()
                for _ in range(epochs):
                    model.train()
                    rng.shuffle(order)
                    for i in order:
                        b = train[i]
                        opt.zero_grad(set_to_none=True)
                        with torch.autocast("cuda", dtype=torch.bfloat16):
                            logits, _, _ = model(b.x, b.legal, b.labels)
                            loss = (nll(logits, b.labels) * mass[i]).sum()
                        loss.backward()
                        nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
                        opt.step()
                torch.cuda.synchronize()
                elapsed = time.perf_counter() - t
                dest = ROOT / f"{name}-{mode}-{seed}.pt"
                torch.save(dict(params=params, model=model.state_dict(), mode=mode,
                                seed=seed, epochs=epochs, schema=1), dest)
                row = dict(name=name, mode=mode, seed=seed, train_s=elapsed, sha256=digest(dest))
                for label, group in (("validation", hold), ("later", later)):
                    v = validation(model, group, table)
                    row[label] = v
                    for key in ("nll", "ice_brutal", "rare_nll", *study.NAMES):
                        value = v[key] if key in v else v["heads"][key]["nll"]
                        if value is not None:
                            if not math.isfinite(value):
                                raise ValueError("nonfinite score")
                            averages[f"{name}/{mode}/{label}/{key}"].append(value)
                print(name, mode, seed, round(elapsed, 2), row["validation"]["nll"],
                      row["later"]["nll"], flush=True)
                report["trials"].append(row)
                report["means"] = {k: statistics.mean(a) for k, a in averages.items()}
                write(ROOT / "summary.json", report)


if __name__ == "__main__":
    run()
