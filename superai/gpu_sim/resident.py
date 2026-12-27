"""Compute complete scripted cross-play on CUDA without intermediate actor copies.

The selected control uses only the observation in arena.cuh. Before comparing
speeds, check every world word against commands issued by the Python policy.
"""
import argparse
import ctypes as c
import json
from pathlib import Path
import time

import torch

from . import aligned, league_probe, resident_build
from .bindings import ROOT, WORDS, Simulator, digest
from .scenarios import batch, provenance
from .strategy_sweep import ARMS, DECISION, HORIZON, control, receipt


class Resident:
    def __init__(self, sim):
        if sim.device.type != "cuda" or DECISION != 128:
            raise ValueError("Expected the 128-frame CUDA simulator")
        dll, self.record = resident_build.checked()
        if any(self.record["files"][k] != v for k, v in sim.build["files"].items()):
            raise ValueError("The reference simulator uses different inputs")
        self.device = sim.device
        self.library = c.CDLL(str(dll))
        self.fn = self.library.playRounds
        self.fn.argtypes = [c.c_void_p, c.c_void_p, c.c_int, c.c_int, c.c_void_p, c.c_void_p, c.c_void_p]
        self.fn.restype = c.c_char_p

    def step(self, state, plans, decisions, *, compact=False, reset=True):
        n = len(state)
        if type(decisions) != int or not 1 <= decisions <= 12 or not 1 <= n <= 65536:
            raise ValueError("Invalid resident simulation size")
        stream = torch.cuda.current_stream(self.device)
        for data, shape in ((state, (n, WORDS)), (plans, (2, n, 3))):
            if (data.shape != shape or data.device != self.device or data.dtype != torch.int32
                    or not data.is_contiguous() or data.is_neg()):
                raise ValueError("Expected contiguous int32 state and plans on the simulation device")
            data.record_stream(stream)
        if (state.data_ptr() < plans.data_ptr() + plans.nbytes
                and plans.data_ptr() < state.data_ptr() + state.nbytes):
            raise ValueError("Overlapping buffers")
        current = upcoming = None
        if compact:
            signature = (state.data_ptr(), plans.data_ptr(), n, stream.cuda_stream)
            if reset:
                if not hasattr(self, "queues") or self.queues.shape != (2, n + 1):
                    self.queues = torch.empty((2, n+1), device=self.device, dtype=torch.int32)
                self.active = signature
                self.slot = 0
            else:
                if getattr(self, "active", None) != signature:
                    raise ValueError("Active queue belongs to another simulation")
                current = self.queues[self.slot].data_ptr()
            self.slot ^= 1
            upcoming = self.queues[self.slot].data_ptr()
            self.queues.record_stream(stream)
        else:
            self.active = None
        error = self.fn(state.data_ptr(), plans.data_ptr(), n, decisions, stream.cuda_stream,
                        current, upcoming)
        if error:
            raise RuntimeError(error.decode())


def table(arms, width, device):
    plans = torch.tensor(arms, device=device, dtype=torch.int32)
    k = len(arms)
    return torch.stack((plans.repeat_interleave(k * width, 0),
                        plans.repeat(k, 1).repeat_interleave(width, 0)))


@torch.no_grad()
def validate(sim, fast, host, arms=ARMS):
    # Check initial actions, partial tiles, the end, and an extra terminal tile.
    n = len(host) * len(arms)**2
    if n > 65536:
        raise ValueError("Validation set too large")
    plans = table(arms, len(host), sim.device)
    slow = sim.prepare(host).repeat(len(arms)**2, 1)
    actual = slow.clone()
    empty = torch.zeros(n, 2, 4, dtype=torch.int32, device=sim.device)
    obs = sim.step(slow, empty, 0)
    checked = 0
    for count in (1, 3, 8, *([12] * 7), 2):
        for _ in range(count):
            commands = torch.stack([control(obs[:, seat, :46], plans[seat])
                                    for seat in range(2)], dim=1)
            sim.step(slow, commands, ticks=8, out=obs)
        fast.step(actual, plans, count, compact=True, reset=checked == 0)
        if not torch.equal(actual, slow):
            bad = (actual != slow).nonzero()[0].tolist()
            raise ValueError(f"World mismatch at {bad} after tile {count}")
        checked += actual.numel()
    return checked


@torch.no_grad()
def measure(fast, source, width, tile, arms=ARMS):
    k = len(arms)
    if (width < 1 or k*k*width > 65536 or len(source) % width or
            tile < 1 or tile > 12 or HORIZON % (tile * DECISION)):
        raise ValueError("Choose a complete grid of layouts and decisions")
    device = fast.device
    plans = table(arms, width, device)
    state = torch.empty((width*k*k, WORDS), device=device, dtype=torch.int32)
    result = torch.empty((k, k, len(source), 2), device=device, dtype=torch.int32)

    def play(i):
        state.view(k*k, width, WORDS).copy_(source[i:i+width])
        for i_step in range(HORIZON // (DECISION * tile)):
            fast.step(state, plans, tile, compact=True, reset=i_step == 0)
        result[:, :, i:i+width].copy_(state[:, :2].reshape(k, k, width, 2))

    play(0)
    torch.cuda.synchronize(device)
    started = time.perf_counter()
    for i in range(0, len(source), width):
        play(i)
    torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - started
    outcome = result.cpu()
    if (outcome[..., 1] < 1).any() or (outcome[..., 1] > 3).any():
        raise ValueError("Unfinished round")
    frames = int(outcome[..., 0].sum())
    return outcome, dict(lanes=k*k*width, tile=tile, compact=True, games=len(source)*k*k, frames=frames,
                         seconds=elapsed, fps=frames / elapsed, games_s=len(source)*k*k/elapsed)


def main(args):
    torch.set_num_threads(1)
    if not 1 <= args.width <= 65536 // len(ARMS)**2 or not 1 <= args.batches <= 64:
        raise ValueError("Invalid lane count or number of batches")
    sim = Simulator()
    sim.check_rules()
    fast = Resident(sim)
    sources = receipt()
    source = aligned.worlds(batch(args.width * args.batches, args.seed, "train", HORIZON))
    report = dict(build=fast.record, python=digest(Path(__file__)), sources=sources,
                  seed=args.seed, bank=provenance("train"), timings=[])
    report["checked"] = validate(sim, fast, source[:13])
    print("Matched", report["checked"], "int32 state values", flush=True)
    gpu = sim.prepare(source)
    reference = None
    for tile in args.tiles:
        if tile:
            out, row = measure(fast, gpu, args.width, tile)
        else:
            out, row = league_probe.measure(sim, gpu, args.width)
            row["tile"] = 0
        if reference is None:
            reference = out
        elif not torch.equal(reference, out):
            raise RuntimeError("Changed frames or outcomes")
        report["timings"].append(row)
        print("Tile", tile, round(row["games_s"]), "games/s", round(row["seconds"], 3), flush=True)
    report["league"] = league_probe.crossplay(reference[..., 1])
    if (sources != receipt() or fast.record != resident_build.checked()[1] or
            report["python"] != digest(Path(__file__))):
        raise RuntimeError("Changed code during test")
    dst = ROOT / "runs" / "gpu-sim" / f"resident-{time.time_ns()}.json"
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(json.dumps(report, indent=2, allow_nan=False))
    print(dst)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--width", type=int, default=360)
    parser.add_argument("--batches", type=int, default=4)
    parser.add_argument("--tiles", nargs="+", type=int, choices=(0, 1, 2, 4, 6, 8, 12),
                        default=[0, 8, 12, 4, 0], help="0 runs the original CUDA graph reference")
    parser.add_argument("--seed", type=int, default=827144)
    main(parser.parse_args())
