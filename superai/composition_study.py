"""Offline test of sparse production advice on verified, player-visible Ice histories.

The teacher is a hypothesis to test, not ground truth. Never feed the order
influence flags to the actor. Never use future games to fit the residual.
"""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

import arena
import duel
import ice_start
import retention
import value_replay as lab


def advice(x):
    """Weak labels from features.hpp. Zero means abstain, not an armor target."""
    armor = x[:,13] >= .19
    air = x[:,19] >= .09
    infantry = x[:,20] >= .19
    return np.where(armor & air, 1, np.where(armor & infantry, 2, 0))


@torch.no_grad()
def examples(net, root, versions):
    blocks, counts, n = [], np.zeros(4, dtype=np.int64), 0
    for number in versions:
        _, seats = lab.verified(root, number)
        active = np.concatenate([ep["head_active"] for ep in seats])
        counts += active.sum(0)
        n += len(active)
        # Influence is used only for offline sampling and scoring. Each GRU
        # still sees full histories and no information from later steps.
        h, _, _ = lab.encode(net, seats)
        keep = active[:,1]
        if not keep.any():
            continue
        if not all(ep["mask"][:,1].all() for ep in seats):
            raise ValueError("Unexpected unit composition support")
        labels = np.concatenate([advice(ep["x"]) for ep in seats])
        blocks.append((h[keep],torch.as_tensor(labels[keep],device=h.device)))
    if not blocks:
        raise ValueError("No effective composition decisions")
    h, y = [torch.cat(column) for column in zip(*blocks)]
    logits = F.linear(h[:,:-1], net.model.out.weight[3:6], net.model.out.bias[3:6])
    return (h, logits, y), dict(windows=n, effective=dict(zip(retention.HEADS,counts.tolist())))


def divergence(original, delta):
    lp = original.log_softmax(-1)
    return (lp.exp()*(lp - (original+delta).log_softmax(-1))).sum(-1).mean().clamp_min(0)


@torch.no_grad()
def fit(data):
    h, logits, y = data
    counts = torch.bincount(y,minlength=3)
    if (counts==0).any():
        raise ValueError("Need examples of both threat classes and abstentions")
    # Balanced regularized least squares. The neutral class anchors the old
    # policy instead of rewarding extra production without evidence.
    w = (1./(3.*counts[y]))[:,None]
    target = F.one_hot(y,3).float()*3.-1.
    diff = target - logits
    diff = (diff - diff.mean(1,keepdim=True)) * (y>0)[:,None]
    gram = h.T @ (w*h)
    gram.diagonal().add_(.1)
    step = torch.linalg.solve(gram, h.T @ (w*diff))
    if not torch.isfinite(step).all():
        raise ValueError("Nonfinite teacher step")
    for scale in retention.SCALES:
        delta = h @ (step * scale)
        if all(divergence(logits[y==i],delta[y==i]) <= retention.BUDGET for i in range(3)):
            return step * scale, scale
    raise ValueError("Rejected all scales on the training split")


@torch.no_grad()
def measure(data, step):
    h, logits, y = data
    delta = h @ step
    before, after = logits.softmax(-1), (logits+delta).softmax(-1)
    classes = {}
    for i, name in enumerate(("abstain","air","infantry")):
        take = y==i
        if not take.any():
            raise ValueError("Missing evaluation class " + name)
        a,b = before[take],after[take]
        row = dict(n=int(take.sum()), kl=float(divergence(logits[take],delta[take])),
                   changed=int((a.argmax(-1)!=b.argmax(-1)).sum()))
        if i:
            row.update(before=float(a[:,i].mean()), after=float(b[:,i].mean()),
                       correct_before=int((a.argmax(-1)==i).sum()),
                       correct_after=int((b.argmax(-1)==i).sum()))
        classes[name] = row
    return classes


def study(root, first, last, start=None, end=None, *, games=None):
    if not 1<=first<=last:
        raise ValueError("Expected a chronological training split")
    if games is None and (start is None or end is None or not last<start<=end):
        raise ValueError("Expected two nonoverlapping chronological splits")
    train = range(first,last+1)
    used = set().union(*(lab.seeds(root,i) for i in train))
    if games is None:
        test = range(start,end+1)
        if used & set().union(*(lab.seeds(root,i) for i in test)):
            raise ValueError("Repeated seeds across splits")
    elif used.intersection(range(games.seed,games.seed+games.seeds)):
        raise ValueError("Repeated evaluation seed")
    torch.set_num_threads(2)
    net = ice_start.StarterLearner("cuda",1)
    checkpoint = root/f"v{last:04d}.pt"
    lab.load_checked(net, checkpoint)
    data, stats = examples(net,root,train)
    step, scale = fit(data)
    # This proposal is frozen before reading the held-out trajectories.
    result = dict(checkpoint=duel.digest(checkpoint), fit=[first,last], training=stats, scale=scale)
    if games is None:
        future, held = examples(net,root,test)
        result.update(test=[start,end], held_out=held, classes=measure(future,step))
    out = arena.RUNTIME/"composition-study"/str(time.time_ns())
    out.mkdir(parents=True)
    # Export only an isolated, inference-only candidate for paired games.
    # No optimizer state, opening book, or league pointer is changed.
    with torch.no_grad():
        net.model.out.weight[3:6].add_(step[:-1].T)
        net.model.out.bias[3:6].add_(step[-1])
    net.export(out/"student.bin")
    result["student"] = duel.digest(out/"student.bin")
    duel.write(out/"report.json",result)
    print(out,flush=True)
    print(json.dumps(result),flush=True)
    if games is not None:
        import evaluate_tactics
        import tactical_player
        book = checkpoint.with_suffix(".book")
        policies = ((checkpoint.with_suffix(".bin"),book),(out/"student.bin",book))
        evaluate_tactics.run_panel(games,tactical_player.actor(),policies,out/"arena")
    return out


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=duel.RUNS/"ice-pairs")
    p.add_argument("--fit",type=int,nargs=2,default=(25,32))
    mode=p.add_mutually_exclusive_group()
    mode.add_argument("--test",type=int,nargs=2,metavar=("START","END"))
    mode.add_argument("--arena",action="store_true",help="Play matched native Brutal games instead")
    p.add_argument("--workers",type=int,choices=range(1,33),default=8)
    p.add_argument("--seed",type=int,default=361508271)
    p.add_argument("--seeds",type=int,choices=range(1,17),default=1)
    args=p.parse_args()
    if args.arena:
        if not 1 <= args.seed <= 1_000_000_000:
            p.error("Choose a positive starting seed up to one billion")
        games=argparse.Namespace(seed=args.seed,seeds=args.seeds,workers=args.workers,
                                 sides=(0,6,9),maneuver_only=False)
        study(args.root.resolve(),*args.fit,games=games)
    else:
        study(args.root.resolve(),*args.fit,*(args.test or (34,47)))
