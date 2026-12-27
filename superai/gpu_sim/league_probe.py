"""Benchmark resident cross-play on identical starts at several CUDA batch sizes.

Each pairing plays both seats against every other tactic. Timings include
the reset, decisions and simulation, excluding scenario creation, graph
capture and one final transfer of compact terminal outcomes. A repeated
layout for a timing comparison counts only once towards the strategy table.
"""
import argparse
import json
import time
from pathlib import Path

import torch

from . import aligned
from .bindings import ROOT, Simulator, digest
from .scenarios import batch, provenance
from .strategy_sweep import ARMS, DECISION, HORIZON, Replay, control, receipt

K = len(ARMS)


def crossplay(result):
    if result.ndim != 3 or result.shape[:2] != (K, K) or not len(result[0, 0]):
        raise ValueError("Expected a complete square of matchups")
    if not ((result >= 1) & (result <= 3)).all().item():
        raise ValueError("Incomplete result")
    first = ((result == 1).double() + (result == 3).double() * 0.5).mean(2)
    both = (first + 1 - first.T) * 0.5
    # Worst opponent excludes the mirror, which always scores 0.5 by design.
    worst = (both + torch.eye(K)).min(1).values
    return dict(matrix=both.tolist(), mean=both.mean(1).tolist(), worst=worst.tolist(),
                robust=int(worst.argmax()), leader=int(both.mean(1).argmax()),
                draws=int((result == 3).sum()))


@torch.no_grad()
def measure(sim, source, width):
    if not 1 <= width <= 65536 // (K*K) or len(source) % width:
        raise ValueError("Layout count must be divisible by legal group width")
    dev = sim.device
    lanes = K * K * width
    plans = torch.tensor(ARMS, dtype=torch.int32, device=dev)
    arms = torch.stack((plans.repeat_interleave(K * width, 0),
                        plans.repeat(K, 1).repeat_interleave(width, 0)))
    empty = torch.zeros((lanes, 2, 4), dtype=torch.int32, device=dev)
    output = torch.empty((K, K, len(source), 2), dtype=torch.int32, device=dev)

    def advance(state, obs, tactics):
        actions = torch.stack((control(obs[:, 0, :46], tactics[0]),
                               control(obs[:, 1, :46], tactics[1])), 1)
        sim.step(state, actions, ticks=DECISION // 16, out=obs)

    replay = Replay()
    initial = source[:width].repeat(K*K, 1)
    replay.reset(sim, True, advance, initial, sim.step(initial, empty, 0), arms)
    if HORIZON % (replay.stride * DECISION):
        raise ValueError("Replay stride does not cover the horizon")
    steps = HORIZON // (replay.stride * DECISION)

    def play(i):
        # Fill the captured buffers on the same stream. Transfer only the
        # compact (frame, result) table after all worlds have terminated.
        replay.state.view(K*K, width, -1).copy_(source[i:i+width])
        sim.step(replay.state, empty, 0, out=replay.obs)
        for _ in range(steps):
            replay.graph.replay()
        output[:, :, i:i+width].copy_(replay.state[:, :2].reshape(K, K, width, 2))

    play(0)
    torch.cuda.synchronize(dev)
    begin = time.time()
    start = time.perf_counter()
    for i in range(0, len(source), width):
        play(i)
    torch.cuda.synchronize(dev)
    seconds = time.perf_counter() - start
    end = time.time()
    host = output.cpu()
    frames = int(host[:, :, :, 0].sum())
    count = K*K*len(source)
    row = dict(lanes=lanes, layouts_per_batch=width, games=count, frames=frames,
               seconds=seconds, started=begin, ended=end, fps=frames/seconds,
               games_s=count/seconds, peak_bytes=torch.cuda.max_memory_allocated(dev))
    return host, row


def main(args):
    if not 1 <= args.layouts <= 65536 or any(
            not 1 <= w <= 65536 // (K*K) or args.layouts % w for w in args.widths):
        raise ValueError("Check group widths and layout count")
    torch.set_num_threads(1)
    sim = Simulator()
    sim.check_rules()
    dst = ROOT / "runs" / "gpu-sim" / f"league-{time.time_ns()}"
    dst.mkdir(parents=True)
    print(dst, flush=True)
    config = dict(arms=ARMS, seed=args.seed, layouts=args.layouts, device=str(sim.device),
                  split=provenance("train"), sources=receipt(), code=digest(Path(__file__)),
                  build=sim.build, horizon=HORIZON, decision=DECISION)
    initial = aligned.worlds(batch(args.layouts, args.seed, "train", HORIZON))
    source = sim.prepare(initial)
    if args.compact:
        from . import resident
        fast = resident.Resident(sim)
        config.update(compact=True, kernel=fast.record, driver=digest(Path(resident.__file__)),
                      checked=resident.validate(sim, fast, initial[:13]))
    reference = None
    rows = []
    for width in args.widths:
        torch.cuda.reset_peak_memory_stats(sim.device)
        if args.compact:
            outcome, row = resident.measure(fast, source, width, tile=8)
        else:
            outcome, row = measure(sim, source, width)
        if reference is None:
            reference = outcome
        elif not torch.equal(outcome, reference):
            raise RuntimeError("A different batch size changed frames or outcomes")
        rows.append(row)
        print(row["lanes"], round(row["games_s"]), "games/s", round(row["seconds"], 3), "s",
              flush=True)
    league = crossplay(reference[..., 1])
    if args.compact and (config["kernel"] != resident.resident_build.checked()[1] or
                         config["driver"] != digest(Path(resident.__file__))):
        raise RuntimeError("Resident engine inputs changed during comparison")
    if config["sources"] != receipt() or config["code"] != digest(Path(__file__)):
        raise RuntimeError("Probe changed during comparison")
    report = dict(config=config, timings=rows, crossplay=league)
    (dst / "results.json").write_text(json.dumps(report, indent=2, allow_nan=False),
                                      encoding="utf-8")
    print("highest mean", league["leader"], "highest minimum", league["robust"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=827133)
    parser.add_argument("--compact", action="store_true",
                        help="Group active battles on CUDA, eight decisions per launch")
    parser.add_argument("--layouts", type=int, default=5760)
    parser.add_argument("--widths", type=int, nargs="+", default=[45, 180, 360])
    main(parser.parse_args())
