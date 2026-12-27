"""Offline, value-only auxiliary training on verified, chronological Ice games.

No actor export, optimizer step or update of a league. Each candidate starts
at the same committed network. Its fitting data ends before evaluation starts.
"""
import argparse
import json
import math
from pathlib import Path
import time
import tempfile

import numpy as np
import torch

import arena
import credit_study
import duel
import ice_start
import learner


@torch.no_grad()
def encode(net, episodes):
    """Reuse causal features, initializing the GRU independently for each seat."""
    features, targets, values = [], [], []
    for i in range(0, len(episodes), learner.BATCH_GAMES):
        batch = episodes[i:i+learner.BATCH_GAMES]
        lengths = [len(e["x"]) for e in batch]
        x = torch.as_tensor(np.concatenate([e["x"] for e in batch]), device=net.device)
        # Take exactly the rows presented to the shared 13-output readout.
        def collect(module, args):
            features.append(args[0].detach())
        handle = net.model.out.register_forward_pre_hook(collect)
        try:
            _, v = net.model.packed(x, lengths)
        finally:
            handle.remove()
        values.append(v)
        for e in batch:
            rewards = e["reward"]
            targets.append(learner.gae(rewards, np.zeros_like(rewards), lam=1.)[1])
    h = torch.cat(features)
    y = torch.as_tensor(np.concatenate(targets), device=net.device)
    v = torch.cat(values)
    if h.shape != (len(y),1536) or y.shape != v.shape or not all(
            torch.isfinite(a).all() for a in (h, y, v)):
        raise ValueError("Unexpected recurrent representation or return")
    return torch.nn.functional.pad(h,(0,1),value=1.), y, v


@torch.no_grad()
def correction(data, ridge, cap=.08):
    """Fit a small residual on the critic row using one regularized solve."""
    if not math.isfinite(ridge) or ridge<=0 or not math.isfinite(cap) or cap<=0:
        raise ValueError("Expected positive regularization and RMS cap")
    h, y, v = data
    gram = (h.T @ h) / len(h)
    gram.diagonal().add_(ridge)
    step = torch.linalg.solve(gram, (h.T @ (y-v)) / len(h))
    rms = torch.mean((h @ step).square()).sqrt()
    step = step * (cap / rms.clamp_min(cap))
    if not torch.isfinite(step).all():
        raise ValueError("Nonfinite critic correction")
    return step


@torch.no_grad()
def measure(data, step=None):
    h, y, v = data
    pred = v if step is None else v + h @ step
    return float(torch.mean((y-pred).square()))


def verified(root, version):
    source, a, b = credit_study.read_round(root, version)
    rows = a+b
    if not rows:
        raise ValueError("Missing training data")
    return source, rows


def load_checked(net, checkpoint):
    journal = json.loads((checkpoint.parent / "state.json").read_bytes())
    version = int(checkpoint.stem.removeprefix("v"))
    if not 1 <= version <= journal["version"]:
        raise ValueError("Missing committed round")
    metrics = journal["history"][version-1]
    if (duel.digest(checkpoint.with_suffix(".bin")) != metrics["sha256"]
            or duel.digest(checkpoint.with_suffix(".book")) != metrics["book_sha256"]
            or (version == journal["version"] and duel.digest(checkpoint) != journal["checkpoint_sha256"])):
        raise ValueError("Changed checkpoint or book")
    net.load(checkpoint)
    with tempfile.TemporaryDirectory(dir=arena.RUNTIME) as tmp:
        path = Path(tmp)/"policy.bin"
        net.export(path)
        if duel.digest(path) != duel.digest(checkpoint.with_suffix(".bin")):
            raise ValueError("Policy mismatch at " + checkpoint.name)


def seeds(root, version):
    data = json.loads((root/f"v{version:04d}.json").read_bytes())
    return {g["seed"] for g in data["games"]}


@torch.no_grad()
def compare(net, root, first, last, weights):
    _, train = verified(root, first)
    rows = []
    for v in range(first, last+1):
        # The (v+1) games used v weights for collection. No (v+1) outcomes
        # enter this fit. The same source serves as the no-auxiliary control.
        checkpoint = root / f"v{v:04d}.pt"
        load_checked(net, checkpoint)
        if seeds(root,v) & seeds(root,v+1):
            raise ValueError("Repeated seed across fit and evaluation rounds")
        start = time.perf_counter()
        data = encode(net, train)
        changes = [correction(data,w) for w in weights]
        elapsed = time.perf_counter()-start
        source, test = verified(root, v+1)
        if source != checkpoint:
            raise ValueError("Unexpected next-round behavior checkpoint")
        future = encode(net, test)
        # Confirm the model used for all value predictions really is the one
        # recorded on each held-out trajectory.
        recorded = np.concatenate([e["value"] for e in test])
        if not np.allclose(future[2].cpu().numpy(), recorded, atol=.002, rtol=.0005):
            raise ValueError("Recorded value mismatch")
        scores = [measure(future, d) for d in changes]
        row = dict(fit_round=v, test_round=v+1, trajectories=len(test), decisions=len(recorded),
                   before=measure(future), after=scores, fit_seconds=elapsed)
        rows.append(row)
        print(json.dumps(row), flush=True)
        del data, future, changes
        train = test
    return rows


def study(root, first, last, weights):
    torch.set_num_threads(2)
    net = ice_start.StarterLearner("cuda", 1)
    rows = compare(net, root.resolve(), first, last, weights)
    before = np.asarray([r["before"] for r in rows])
    after = np.asarray([r["after"] for r in rows])
    result = dict(rounds=len(rows), ridge=weights, before=float(before.mean()),
                  after=after.mean(0).tolist(), improvement=(1-after.mean(0)/before.mean()).tolist(),
                  better=(after<before[:,None]).sum(0).tolist(),
                  median_seconds=float(np.median([r["fit_seconds"] for r in rows])))
    print(json.dumps(result), flush=True)
    out = arena.RUNTIME / "value-replay"
    out.mkdir(exist_ok=True)
    duel.write(out/f"{time.time_ns()}.json",dict(summary=result, rounds=rows))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=duel.RUNS / "ice-pairs")
    p.add_argument("--first", required=True, type=int)
    p.add_argument("--last", required=True, type=int)
    p.add_argument("--ridge", type=float, nargs="+", default=[.1, 1., 10.])
    args=p.parse_args()
    if not 1<=args.first<=args.last:
        p.error("Choose consecutive committed rounds with a later round available")
    study(args.root,args.first,args.last,args.ridge)
