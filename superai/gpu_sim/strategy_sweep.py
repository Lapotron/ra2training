"""Fit attack timing and supply choices by paired rollouts, then freeze before testing.

A layout is the unit of resampling. Its two spawns, three opponents and all
candidate policies share the same initial state and random stream. All full
simulation state stays on the device. No Arena checkpoint is loaded or written.
"""
import argparse
import itertools
import json
import time

import torch

from . import aligned
from .bindings import HERE, ROOT, Simulator, digest
from .challenge import adversary
from .learn import script
from .scenarios import batch, provenance

# Row 0 exactly reproduces the existing economy teacher. Other rows vary
# the launch threshold, the priority target and whether to favor cheap armor.
ARMS = [(0, 2, 0), *itertools.product((3, 5, 7), (1, 2), (0, 1))]
HORIZON = 12288
DECISION = 128
CONTEXTS = 8


def context(row):
    if row.shape[-1] != 46:
        raise ValueError("Expected a single player's public observation and masks")
    return ((row[:, 3] >= 500).long() + 2 * (row[:, 2] >= 800).long()
            + 4 * (row[:, 27] > 0).long())


def control(row, arm):
    if row.shape[-1] != 46:
        raise ValueError("Expected a single player's public observation and masks")
    threshold, target, lean = arm.unbind(1)
    teacher = script(row, torch.full_like(threshold, 2))
    item, push, _, mine = teacher.unbind(1)
    # A group that has crossed the midpoint can finish its attack even after
    # taking losses. Commit a waiting group by the halfway point in time.
    launch = (row[:, 3] >= threshold * 125) | (row[:, 15] >= 400) | (row[:, 0] >= 500)
    push = push * launch
    target = target * (row[:, 20] == 0)
    target = target * row[:, 40:43].gather(1, target.long().unsqueeze(1)).squeeze(1)
    # Skip a third truck or an expensive tank until the budget recovers.
    economy = (lean > 0) & (row[:, 2] >= 400) & (row[:, 1] < 650)
    item = torch.where(economy, 2 * row[:, 34], item)
    mine = torch.where(economy & (row[:, 20] == 0), 0, mine)
    return torch.stack((item, push, target, mine), 1).int()


class Replay:
    """Capture four policy + simulation steps once per panel at fixed addresses."""
    stride = 4

    def __init__(self):
        self.graph = None

    def reset(self, sim, training, step, state, obs, arm):
        signature = (id(sim), training, state.device, len(state))
        if self.graph is None:
            self.signature = signature
            self.step = step  # Retain seat, index and style buffers used by the graph.
            self.state, self.obs, self.arm = state.clone(), obs.clone(), arm.clone()
            stream = torch.cuda.Stream(device=state.device)
            stream.wait_stream(torch.cuda.current_stream(state.device))
            with torch.cuda.stream(stream):
                for _ in range(2):
                    step(self.state, self.obs, self.arm)
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph, stream=stream):
                for _ in range(self.stride):
                    step(self.state, self.obs, self.arm)
        elif self.signature != signature:
            raise ValueError("Graph cannot change simulator, shape or opponent family")
        self.state.copy_(state)
        self.obs.copy_(obs)
        self.arm.copy_(arm)
        return self.state


@torch.no_grad()
def roll(sim, source, policy=None, replay=None):
    training = policy is None
    n = len(source)
    k = len(ARMS) if training else 3
    # Holdout compares teacher, best global arm and fitted contextual policy.
    # With a fitted selector the actual arm indices are supplied after reset.
    size = k * 6 * n
    if size > 65536:
        raise ValueError("Too many lanes")
    dev = sim.device
    state = sim.prepare(source).repeat(k * 6, 1)
    eye = torch.zeros((size, 2, 4), dtype=torch.int32, device=dev)
    obs = sim.step(state, eye, 0)
    style = torch.arange(3, dtype=torch.int32, device=dev).repeat_interleave(n).repeat(k * 2)
    seat = torch.arange(2, device=dev).repeat_interleave(3 * n).repeat(k)
    index = torch.arange(size, device=dev)
    ctx = context(obs[index, seat, :46]).view(k, -1)[0].clone()
    choices = torch.tensor(ARMS, device=dev, dtype=torch.int32)
    if training:
        arm = choices.repeat_interleave(6 * n, dim=0)
    else:
        fitted = torch.tensor(policy["by_context"], device=dev, dtype=torch.long)
        ids = torch.cat((torch.zeros_like(ctx), torch.full_like(ctx, policy["global_arm"]),
                         fitted[ctx]))
        arm = choices[ids]
    def advance(current, public, choices):
        our = control(public[index, seat, :46], choices)
        other = public[index, 1 - seat, :46]
        their = script(other, style) if training else adversary(other, style)
        actions = torch.stack((our, their), dim=1)
        paired = actions.view(k, 2, 3 * n, 2, 4)
        paired[:, 1] = paired[:, 1].flip(2)
        sim.step(current, actions, ticks=DECISION // 16, out=public)

    stride = 1
    if replay is not None:
        state = replay.reset(sim, training, advance, state, obs, arm)
        stride = replay.stride
    for step in range(0, HORIZON // DECISION, stride):
        if replay is None:
            advance(state, obs, arm)
        else:
            replay.graph.replay()
        if (step + stride) * DECISION == HORIZON // 2:
            unresolved = (state[:, 1] == 0).view(k, -1).sum(1)
    result = state[:, 1]
    score = ((result == (seat + 1)).float() + 0.5 * (result == 3)).view(k, -1)
    if not ((result >= 1) & (result <= 3)).all().item():
        raise RuntimeError("Invalid or unfinished game")
    return ctx, score, unresolved, int(state[:, 0].sum().item())


def fit(ctx, scores, prior=192):
    """Shrink low-support context values toward the global paired comparison."""
    if scores.ndim != 2 or scores.shape != (len(ARMS), len(ctx)) or not len(ctx):
        raise ValueError("Incomplete training grid")
    mean = scores.mean(1)
    membership = (torch.arange(CONTEXTS, device=ctx.device)[:, None] == ctx).float()
    counts = membership.sum(1)
    # The denominator is constant across arms. A missing context falls back
    # to the globally best arm. Context labels do not include layout identifiers.
    best = (membership @ scores.T + prior * mean).argmax(1)
    return dict(global_arm=int(mean.argmax()), by_context=best.tolist(),
                support=counts.int().tolist(), prior=prior, scores=mean.tolist())


def summarize(score, open_half):
    # [arm, seat, opponent, layout]. Do not treat related games as independent.
    rows = []
    baseline = score[0]
    for row, half in zip(score, open_half, strict=True):
        layout_diff = (row - baseline).view(2, 3, -1).mean((0, 1))
        by = row.view(2, 3, -1)
        rows.append(dict(games=len(row), wins=int((row == 1).sum()),
                         draws=int((row == 0.5).sum()), losses=int((row == 0).sum()),
                         unresolved_at_half=int(half), score=float(row.mean()),
                         delta=float(layout_diff.mean()),
                         layout_se=float(layout_diff.std() / len(layout_diff)**0.5),
                         by_seat=by.mean((1, 2)).tolist(), by_style=by.mean((0, 2)).tolist()))
    return rows


def panel(sim, split, seed, chunks, n, policy=None, widen=True, graphs=False):
    started = time.perf_counter()
    replay = Replay() if graphs else None
    contexts, scores, pending = [], [], []
    frames = 0
    for i in range(chunks):
        src = batch(n, seed + i, split, HORIZON)
        ctx, score, half, played = roll(sim, aligned.worlds(src) if widen else src, policy, replay)
        contexts.append(ctx)
        scores.append(score.view(len(score), 2, 3, n))
        pending.append(half)
        frames += played
    score = torch.cat(scores, 3).flatten(1)
    ctx = torch.cat([c.view(2, 3, n) for c in contexts], 2).flatten()
    out = dict(split=split, aligned=widen, seed=seed, chunks=chunks, layouts=n * chunks,
               lanes=n * 6 * len(score), frames=frames, games=score.numel(),
               results=summarize(score.cpu(), torch.stack(pending).sum(0).cpu()),
               provenance=provenance(split), seconds=time.perf_counter() - started)
    return out, (fit(ctx, score) if policy is None else None)


def receipt():
    files = ["strategy_sweep.py", "learn.py", "challenge.py", "aligned.py", "scenarios.py"]
    return {name: digest(HERE / name) for name in files}


def run(args):
    if not 1 <= args.chunk <= 840 or not 1 <= args.chunks <= 100 or args.chunk * args.chunks < 2:
        raise ValueError("Use 1..840 layouts per chunk, 1..100 chunks and at least two layouts")
    sim = Simulator(args.device)
    sim.check_rules()
    dst = ROOT / "runs" / "gpu-sim" / f"strategy-{time.time_ns()}"
    dst.mkdir(parents=True)
    print(dst, flush=True)
    config = dict(source=receipt(), build=sim.build, horizon=HORIZON, interval=DECISION,
                  device=str(sim.device), seed=args.seed, arms=ARMS, chunk=args.chunk,
                  chunks=args.chunks, labels=["teacher", "global", "contextual"])
    config["graphs"] = args.device == "cuda" and not args.eager
    train, policy = panel(sim, "train", args.seed, args.chunks, args.chunk, graphs=config["graphs"])
    frozen = dst / "selection.json"
    frozen.write_text(json.dumps(dict(config=config, train=train, policy=policy),
                                 indent=2, allow_nan=False), encoding="utf-8")
    key = digest(frozen)
    print("Train", train["games"], "best", policy["global_arm"], policy["by_context"], flush=True)
    tests = {}
    for i, (label, split, widen) in enumerate(
            [("ice", "ice", True), ("transfer", "test", True), ("short", "test", False)], 1):
        tests[label], _ = panel(sim, split, args.seed + i * 10000, args.chunks,
                                args.chunk, policy, widen, graphs=config["graphs"])
        print(label, [(r["wins"], r["draws"], round(r["score"], 4))
                      for r in tests[label]["results"]], flush=True)
    if digest(frozen) != key or config["source"] != receipt():
        raise RuntimeError("Selection or code changed during evaluation")
    (dst / "results.json").write_text(json.dumps(dict(selection=key, holdouts=tests),
                                     indent=2, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda", choices=("cpu", "cuda"))
    parser.add_argument("--seed", default=628311, type=int)
    parser.add_argument("--eager", action="store_true", help="Disable CUDA graph replay")
    parser.add_argument("--chunk", default=384, type=int)
    parser.add_argument("--chunks", default=8, type=int)
    run(parser.parse_args())
