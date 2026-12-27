"""CPU guards and opt-in exact synthetic CUDA comparisons for gpu_sim.learn --fused.
Set WARP_GRAPH_TEST=1 for GPU tests. A direct invocation prints paired timings.
"""

import argparse
import json
import os
import unittest
from copy import deepcopy
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch

from gpu_sim import graphs, learn, learner_build
from gpu_sim.bindings import Simulator, digest
from gpu_sim.fused import Kernels, policy_layout


def equal(a, b, version):
    def bits(x):
        return x.detach().contiguous().reshape(-1).view(torch.uint8)

    if a.keys() != b.keys():
        raise ValueError("Different keys")
    for name in a:
        if (a[name].shape, a[name].dtype) != (b[name].shape, b[name].dtype):
            raise ValueError(f"Different schema {name}")
    for device in ("cpu", "cuda"):

        def content(tensors):
            return torch.cat(
                [bits(t) for t in tensors.values() if t.device.type == device]
            )

        if not torch.equal(content(a), content(b)):
            for k, v in a.items():
                w = b[k]
                if not torch.equal(bits(v), bits(w)):
                    diff = (v.float() - w.float()).abs()
                    raise ValueError(
                        f"Iteration {version}, {k} {v.dtype} {tuple(v.shape)} values "
                        f"differ in {int((v != w).sum())} elements by up to {diff.max().item()}"
                    )


def execute(n, repeats, epochs, bc, aligned, seed):
    if not 1 <= n <= 8192 or not 1 <= repeats <= 16 or not 1 <= epochs <= 4:
        raise ValueError("Benchmark dimensions")
    if torch.cuda.mem_get_info()[0] < 1800 * 2**20:
        raise ValueError("GPU in use")
    sim = Simulator()
    dev = sim.device
    torch.manual_seed(seed)
    sources = graphs.receipt(sim)
    model = learn.Player(aligned).to(dev)
    players = [model, deepcopy(model)]
    kernel = Kernels(sim, players[1])
    opt = [
        torch.optim.Adam(net.parameters(), lr=0.00075, fused=True) for net in players
    ]
    paths = [None, None]
    timing = [[], []]
    setup = []
    torch.cuda.reset_peak_memory_stats()
    for rep in range(-1, repeats + 1):
        worlds = sim.prepare(
            learn.start_batch(n, seed + 13 * (rep + 1), "synthetic", aligned)
        )
        cpu_seed = torch.get_rng_state()
        gpu_seed = torch.cuda.get_rng_state()
        arms = [None, None]
        for k in [1, 0] if rep % 2 else [0, 1]:
            net, adam, graph = players[k], opt[k], paths[k]
            torch.set_rng_state(cpu_seed)
            torch.cuda.set_rng_state(gpu_seed)
            t0 = learn.synced(dev)
            if graph is not None:
                data, outcome = graph.collect(worlds)
                state = graph.state
            else:
                state = worlds.clone()
                runner = kernel if k else learn
                data, outcome = runner.collect(sim, state, net, bc)
            t1 = learn.synced(dev)
            if graph is not None:
                metrics = graph.update()
            else:
                trainer = kernel if k else learn
                metrics = trainer.update(net, adam, data, bc, epochs)
            t2 = learn.synced(dev)
            if rep > 0:
                timing[k].append([t1 - t0, t2 - t1])
            record = {
                "final_state": state,
                "outcome": outcome,
                "metrics": metrics,
                "cpu_rng": torch.get_rng_state(),
                "gpu_rng": torch.cuda.get_rng_state(),
            }
            record.update(
                zip(
                    ["rows", "actions", "old", "advantages", "returns", "alive"],
                    data,
                    strict=True,
                )
            )
            record.update(net.state_dict())
            for name, p in net.named_parameters():
                record["grad/" + name] = p.grad
                for field, val in adam.state[p].items():
                    record[field + "/" + name] = val
            arms[k] = record
            if (outcome == 0).any() or not torch.isfinite(metrics).all():
                raise RuntimeError("Invalid synthetic world or training loss")
        equal(*arms, rep)
        if rep < 0:
            for k, m in enumerate(players):
                before = learn.synced(dev)
                args = (sim, m, opt[k], worlds, bc, epochs)
                paths[k] = graphs.Graphs(*args, kernels=kernel if k else None)
                setup.append(learn.synced(dev) - before)
                if not torch.equal(torch.get_rng_state(), cpu_seed):
                    raise ValueError("CPU RNG consumed during capture")
    for graph in paths:
        graph.check_sources()
    if sources != graphs.receipt(sim):
        raise ValueError("Changed build during comparison")
    totals = [median(sum(r) for r in t) for t in timing]
    return dict(
        n=n,
        variant="fused",
        repeats=repeats,
        epochs=epochs,
        bc=bc,
        aligned=aligned,
        setup_ms=[round(t * 1000, 3) for t in setup],
        collect_ms=[round(median(r[0] for r in t) * 1000, 3) for t in timing],
        train_ms=[round(median(r[1] for r in t) * 1000, 3) for t in timing],
        total_ms=[round(t * 1000, 3) for t in totals],
        speedup=totals[0] / totals[1],
        timings=timing,
        peak_mib=torch.cuda.max_memory_allocated() / 2**20,
        warmup="one eager pair + one captured pair, all orders alternating",
        exact=list(arms[0].keys()),
        seed=seed,
        preset="synthetic",
        gpu=torch.cuda.get_device_name(),
        torch=str(torch.__version__),
        cuda=torch.version.cuda,
        sources=learn.sources(True),
        simulator=sim.build,
        kernels=kernel.build,
        benchmark=digest(Path(__file__)),
    )


class Guards(unittest.TestCase):
    def test_layout_and_padded_mask(self):
        for aligned in (False, True):
            model = learn.Player(aligned)
            n = 30
            obs = torch.randint(2, (n, 48), dtype=torch.int32)
            lookup = policy_layout(model, "cpu")
            self.assertTrue(lookup[32:].max() <= 45)
            x = learn.features(obs) * lookup[:32]
            logits = model.output(model.body(x))[:, :20]
            bad = (lookup[32:] < 32) | (obs[:, lookup[32:].long()] == 0)
            self.assertTrue(
                torch.equal(
                    logits.masked_fill(bad, -1e8).reshape(-1, 4, 5), model(obs)[0]
                )
            )
            model.index[0] = 1
            with self.assertRaisesRegex(ValueError, "head layout"):
                policy_layout(model, "cpu")

    def test_seal_binds_dll_and_recipe(self):
        with (
            TemporaryDirectory() as tmp,
            patch.object(learner_build, "BASE", Path(tmp)),
        ):
            folder = learner_build.directory()
            folder.mkdir()
            dll = folder / "learner.dll"
            dll.write_bytes(b"fake for manifest only")
            with self.assertRaises(FileNotFoundError):
                learner_build.checked()
            learner_build.seal(str(folder))
            self.assertEqual(learner_build.checked()[0], dll)
            dll.write_bytes(b"changed")
            with self.assertRaises(ValueError):
                learner_build.checked()
            with self.assertRaises(FileExistsError):
                learner_build.seal(str(folder))
            with self.assertRaises(ValueError):
                learner_build.seal(str(folder.parent))

    def test_previous_pilot_sources(self):
        for name in ("pilot-1798289167562808500", "pilot-1798288258667398300"):
            path = learn.ROOT / "runs/gpu-sim" / name / "config.json"
            if path.exists():
                prior = json.loads(path.read_bytes())["source"]
                self.assertTrue(learn.compatible(prior))
                self.assertFalse(learn.compatible(prior | {"learn.py": "bad"}))
        self.assertTrue(learn.compatible(learn.sources()))
        self.assertTrue(learn.compatible(learn.sources(True)))
        self.assertFalse(learn.compatible(learn.sources(True) | {"learner.cu": "bad"}))


@unittest.skipUnless(
    os.environ.get("WARP_GRAPH_TEST") == "1" and torch.cuda.is_available(),
    "Needs WARP_GRAPH_TEST=1 and sealed learner and simulator DLLs",
)
class FusedTests(unittest.TestCase):
    def test_eager_and_graph_updates(self):
        for bc, aligned, n in (
            (True, True, 97),
            (False, False, 345),
            (False, True, 513),
        ):
            result = execute(n, 1, 1, bc, aligned, 7102)
            self.assertIn("grad/output.weight", result["exact"])

    def test_capture_guards(self):
        sim = Simulator("cuda")
        model = learn.Player(True).to(sim.device)
        optimizer = torch.optim.Adam(model.parameters(), lr=0.00075, fused=True)
        backend = Kernels(sim, model)
        init = sim.prepare(learn.start_batch(37, 721, "synthetic", True))
        data, _ = backend.collect(sim, init.clone(), model, False)
        backend.update(model, optimizer, data, False, 1)
        g = graphs.Graphs(sim, model, optimizer, init, False, 1, kernels=backend)
        g.fused = False
        with self.assertRaises(RuntimeError):
            g.collect(init)
        g.fused = True
        model.aligned = False
        with self.assertRaises(RuntimeError):
            g.collect(init)
        model.aligned = True
        with patch.object(learner_build, "checked", return_value=(Path("fake"), {})):
            with self.assertRaises(ValueError):
                g.check_sources()
        g.data[0] = g.data[0][:-1]
        with self.assertRaises(RuntimeError):
            g.collect(init)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worlds", type=int, default=4096)
    parser.add_argument("--repeats", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--bc", action="store_true")
    parser.add_argument("--unaligned", action="store_true")
    parser.add_argument("--seed", type=int, default=104777)
    args = parser.parse_args()
    torch.set_num_threads(1)
    result = execute(
        args.worlds, args.repeats, args.epochs, args.bc, not args.unaligned, args.seed
    )
    print(json.dumps(result, allow_nan=False))
