"""Optional fixed-size CUDA graphs for gpu_sim.learn. Synthetic parity and timings."""

import argparse
import json
from pathlib import Path
from statistics import median

import torch

from . import learn
from .bindings import WORDS, Simulator, digest, directory, sources
from .scenarios import batch


class Graphs:
    """Capture after an ordinary warmup step, without advancing training or RNG.

    The caller keeps one instance per phase. Returned buffers remain valid until
    the next replay. Pass only prepared, contiguous CUDA worlds.
    """

    def __init__(self, sim, model, optimizer, initial, bc, epochs, *, kernels=None):
        if (
            initial.device.type != "cuda"
            or initial.device != sim.device
            or initial.ndim != 2
            or initial.shape[1] != WORDS
            or initial.dtype != torch.int32
            or not initial.is_contiguous()
            or not 1 <= len(initial) <= 8192
        ):
            raise ValueError("Expected prepared CUDA worlds")
        if type(bc) is not bool or type(epochs) is not int or not 1 <= epochs <= 4:
            raise ValueError("Invalid training phase")
        if (
            not isinstance(optimizer, torch.optim.Adam)
            or not optimizer.state
            or any(not g["fused"] for g in optimizer.param_groups)
            or set(model.parameters()) != set(optimizer.state)
        ):
            raise ValueError("Warm up fused Adam on CUDA before capture")
        self.sim, self.model, self.optimizer = sim, model, optimizer
        self.kernels = kernels
        self.fused = kernels is not None
        self.bc, self.epochs = bc, epochs
        runner = kernels if self.fused else learn
        if self.fused:
            kernels.check_sources()
        self.dev = sim.device
        self.source = receipt(sim)
        self.caller = torch.cuda.current_stream(self.dev)
        saved = torch.cuda.get_rng_state(self.dev)
        self.state = initial.clone()
        self.stream = torch.cuda.Stream(device=self.dev)
        self.stream.wait_stream(torch.cuda.current_stream(self.dev))
        self.roll = torch.cuda.CUDAGraph()
        self.fit = torch.cuda.CUDAGraph()
        with torch.cuda.device(self.dev):
            with torch.cuda.graph(self.roll, stream=self.stream):
                self.data, self.result = runner.collect(sim, self.state, model, bc)
            flags = [g["capturable"] for g in optimizer.param_groups]
            try:
                for group in optimizer.param_groups:
                    group["capturable"] = True
                with torch.cuda.graph(self.fit, stream=self.stream):
                    self.metrics = runner.update(
                        model, optimizer, self.data, bc, epochs
                    )
            finally:
                for group, flag in zip(optimizer.param_groups, flags, strict=True):
                    group["capturable"] = flag
        torch.cuda.current_stream(self.dev).wait_stream(self.stream)
        if not torch.equal(saved, torch.cuda.get_rng_state(self.dev)):
            raise RuntimeError("Graph capture altered training RNG")
        self.signature = self._signature()
        self.ready = False

    def _signature(self):
        # Graph replay uses the original addresses, even after a checkpoint
        # load replaces optimizer tensors. Reject such changes before launch.
        buffers = [
            self.state,
            self.result,
            self.metrics,
            *self.data,
            *self.model.parameters(),
            *self.model.buffers(),
            *(v for state in self.optimizer.state.values() for v in state.values()),
        ]
        groups = tuple(
            (
                tuple((k, v) for k, v in group.items() if k != "params"),
                tuple(id(p) for p in group["params"]),
            )
            for group in self.optimizer.param_groups
        )
        return (
            self.fused,
            self.bc,
            self.epochs,
            self.kernels.signature() if self.kernels is not None else None,
            self.sim.mode,
            self.model.training,
            self.model.aligned,
            id(self.optimizer),
            groups,
            tuple(
                (v.data_ptr(), v.shape, v.stride(), v.dtype, v.device) for v in buffers
            ),
        )

    def _check(self):
        if (
            torch.cuda.current_stream(self.dev) != self.caller
            or self.signature != self._signature()
        ):
            raise RuntimeError("Captured stream, model or optimizer changed")

    def check_sources(self):
        if receipt(self.sim) != self.source:
            raise ValueError("Training sources changed during graph execution")
        if self.fused:
            self.kernels.check_sources()

    def collect(self, worlds):
        self._check()
        if self.ready:
            raise RuntimeError("Finish current update before reusing rollout buffers")
        if (
            worlds.device != self.dev
            or worlds.shape != self.state.shape
            or worlds.dtype != self.state.dtype
            or not worlds.is_contiguous()
            or worlds.data_ptr() == self.state.data_ptr()
        ):
            raise ValueError("World layout changed after capture")
        self.state.copy_(worlds)
        self.roll.replay()
        self.ready = True
        return self.data, self.result

    def update(self):
        self._check()
        if not self.ready:
            raise RuntimeError("Collect a fresh rollout before updating")
        self.fit.replay()
        self.ready = False
        return self.metrics


def receipt(sim):
    if sim.build != {"files": sources(), "dll": digest(directory() / "battles.dll")}:
        raise ValueError("Changed simulator code or binary")
    return {
        "source": learn.sources() | {"graphs.py": digest(Path(__file__))},
        "build": sim.build,
    }


def run(n, repeats, bc, epochs, seed):
    if not 1 <= repeats <= 32 or not 1 <= n <= 8192 or not 1 <= epochs <= 4:
        raise ValueError("Invalid benchmark size")
    sim = Simulator("cuda")
    dev = sim.device
    start = receipt(sim)
    sim.check_rules()
    torch.manual_seed(seed)
    model = learn.Player().to(dev)
    other = learn.Player().to(dev)
    other.load_state_dict(model.state_dict())
    optimizers = [
        torch.optim.Adam(m.parameters(), lr=0.00075, fused=True) for m in (model, other)
    ]
    times = [[], []]
    graph = None
    capture = None
    torch.cuda.reset_peak_memory_stats()
    for rep in range(repeats + 1):
        worlds = sim.prepare(batch(n, seed + rep * 13, "synthetic", learn.FRAMES))
        saved = torch.cuda.get_rng_state()
        arms = [None, None]
        for k in [1, 0] if rep % 2 else [0, 1]:
            torch.cuda.set_rng_state(saved)
            opt = optimizers[k]
            net = (model, other)[k]
            t0 = learn.synced(dev)
            if k and graph:
                data, result = graph.collect(worlds)
                state = graph.state
            else:
                state = worlds.clone()
                data, result = learn.collect(sim, state, net, bc)
            t1 = learn.synced(dev)
            metrics = (
                graph.update()
                if k and graph
                else learn.update(net, opt, data, bc, epochs)
            )
            t2 = learn.synced(dev)
            if rep:
                times[k].append((t1 - t0, t2 - t1))
            arms[k] = [
                state,
                *data,
                result,
                metrics,
                torch.cuda.get_rng_state(),
                *net.parameters(),
                *(v for state in opt.state.values() for v in state.values()),
            ]
        names = [
            "worlds",
            "rows",
            "actions",
            "logp",
            "advantages",
            "returns",
            "alive",
            "result",
            "metrics",
            "RNG",
        ]
        for i, (a, b) in enumerate(zip(*arms, strict=True)):
            if not torch.equal(a, b):
                raise ValueError(
                    f"Mismatch rep {rep}, {names[i] if i < len(names) else i}, {a.shape}, "
                    f"n={int((a != b).sum())}"
                )
        if not rep:
            saved = torch.cuda.get_rng_state()
            t0 = learn.synced(dev)
            graph = Graphs(sim, other, optimizers[1], worlds, bc, epochs)
            capture = learn.synced(dev) - t0
            if not torch.equal(saved, torch.cuda.get_rng_state()):
                raise ValueError("Capture consumed training RNG")
    graph.check_sources()
    if receipt(sim) != start:
        raise ValueError("Sources changed")
    total = [median(sum(row) for row in arm) for arm in times]
    return dict(
        worlds=n,
        repeats=repeats,
        bc=bc,
        epochs=epochs,
        times_s=times,
        seed=seed,
        preset="synthetic",
        gpu=torch.cuda.get_device_name(dev),
        backend=str(torch.__version__),
        receipt=start,
        collect_s=[median(row[0] for row in arm) for arm in times],
        train_s=[median(row[1] for row in arm) for arm in times],
        medians_s=total,
        speedup=total[0] / total[1],
        capture_s=capture,
        exact=True,
        peak_mib=torch.cuda.max_memory_allocated() / 2**20,
        payback=capture / (total[0] - total[1]) if total[0] > total[1] else None,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--worlds", type=int, default=512)
    p.add_argument("--repeats", type=int, default=4)
    p.add_argument("--bc", action="store_true")
    p.add_argument("--epochs", type=int, default=3)
    a = p.parse_args()
    torch.set_num_threads(2)
    print(json.dumps(run(a.worlds, a.repeats, a.bc, a.epochs, 90561), allow_nan=False))
