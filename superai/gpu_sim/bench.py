"""Same worlds, commands, kernel semantics and output checks on CPU and CUDA."""

import argparse
import json
import time
from statistics import median

import torch

from .bindings import HEADS, HERE, ROOT, Simulator, digest
from .scenarios import batch


def actions(n, steps, seed):
    rng = torch.Generator().manual_seed(seed)
    return torch.stack(
        [
            torch.randint(k, (steps, n, 2), dtype=torch.int32, generator=rng)
            for k in HEADS
        ],
        dim=-1,
    )


def run(sim, initial, plan, ticks, record=False):
    w = initial.clone()
    out = None
    tape = []
    for a in plan:
        out = sim.step(w, a, ticks, out)
        if record:
            tape.append(torch.cat((w, out.flatten(1)), dim=1))
    return torch.stack(tape) if record else (w, out)


def validate(simulators, seed=4811):
    n = 257
    vectors = batch(n, seed, "train", 4096)
    plans = actions(n, 34, seed + 1)
    reference = run(simulators[0], vectors, plans, 8, True)
    for sim in simulators[1:]:
        observed = run(sim, vectors.to(sim.device), plans.to(sim.device), 8, True).cpu()
        if not torch.equal(observed, reference):
            raise ValueError(
                f"Backend {sim.mode} diverged at {torch.nonzero(observed != reference)[0].tolist()}"
            )
    if (
        not torch.equal(reference[-1, :, :341], reference[-3, :, :341])
        or (reference[-3, :, 1] == 0).any()
    ):
        raise AssertionError("Terminal state advanced")
    return dict(
        worlds=n,
        steps=len(plans),
        int32_per_step=reference.shape[-1],
        total_int32=reference.numel(),
        terminals=torch.bincount(reference[-1, :, 1], minlength=4).tolist(),
    )


def compare(n, backends, seed, repeats, ticks=8, steps=16):
    src = batch(n, seed, "train", steps * ticks * 16)
    plan = actions(n, steps, seed + 101)
    # Upload once for resident tests. The separate copy test includes initial
    # state and the entire action sequence in, final state and both seats out.
    args = {"cpu": (src, plan), "cuda": (src.cuda(), plan.cuda())}
    results = {}
    times = {label: [] for label in backends}
    for j in range(repeats + 1):
        labels = list(backends)
        labels = labels[j % len(labels) :] + labels[: j % len(labels)]
        for name in labels:
            sim = backends[name]
            x, a = args[sim.device.type]
            torch.cuda.synchronize()
            start = time.perf_counter_ns()
            if name == "copies":
                x, a = src.cuda(), plan.cuda()
            state, obs = run(sim, x, a, ticks)
            if name == "copies":
                state, obs = state.cpu(), obs.cpu()
            torch.cuda.synchronize()
            elapsed = (time.perf_counter_ns() - start) / 1e6
            if j:
                times[name].append(elapsed)
            if name not in results:
                results[name] = (state.cpu(), obs.cpu())
            if not all(
                torch.equal(saved, now.cpu())
                for saved, now in zip(results[name], (state, obs), strict=True)
            ):
                raise ValueError("Non-reproducible simulation")
    if not all(
        torch.equal(before, after)
        for pair in results.values()
        for before, after in zip(results["cpu"], pair, strict=True)
    ):
        raise ValueError("Final output mismatch")
    ms = {key: median(samples) for key, samples in times.items()}
    frames = int(results["cpu"][0][:, 0].long().sum())
    return dict(
        batch=n,
        steps=steps,
        executed_frames=frames,
        median_ms=ms,
        raw_ms=times,
        fps={k: round(frames * 1000 / v) for k, v in ms.items()},
        resident_speedup=ms["cpu"] / ms["cuda"],
        transfer_speedup=ms["cpu"] / ms["copies"],
    )


def main(args):
    torch.set_num_threads(1)
    cpu = Simulator("cpu", args.workers)
    gpu = Simulator("cuda")
    direct = Simulator("cuda", local=False)
    data = dict(
        description="Reduced ground worlds. Eight 16-frame ticks per decision. No Arena IPC, learner, rendering, or replay.",
        seed=args.seed,
        workers=args.workers,
        device=torch.cuda.get_device_name(),
        torch=torch.__version__,
        build=gpu.build,
        source={
            k: digest(HERE / k) for k in ("bindings.py", "scenarios.py", "bench.py")
        },
        oracle={str(sim.device): sim.check_rules() for sim in (cpu, gpu)},
        parity=validate([cpu, gpu, direct]),
        rows=[],
    )
    print("Full-state verification", data["parity"], flush=True)
    for n in args.sizes:
        row = compare(
            n,
            dict(cpu=cpu, cuda=gpu, copies=gpu, direct=direct),
            args.seed,
            args.repeats,
        )
        print(
            n,
            {k: round(v, 3) for k, v in row["median_ms"].items()},
            "GPU vs CPU",
            round(row["resident_speedup"], 2),
            flush=True,
        )
        data["rows"].append(row)
    folder = ROOT / "runs/gpu-sim"
    folder.mkdir(exist_ok=True)
    path = folder / f"bench-{time.time_ns()}.json"
    path.write_text(json.dumps(data, indent=2, allow_nan=False))
    print(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=93173)
    parser.add_argument("--workers", type=int, choices=range(1, 9), default=8)
    parser.add_argument("--repeats", type=int, choices=range(1, 25), default=5)
    parser.add_argument(
        "--sizes", type=int, nargs="+", default=[8, 128, 512, 1024, 4096, 8192]
    )
    main(parser.parse_args())
