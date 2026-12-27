"""Isolated FP32 PPO benchmark. Never plays matches or writes a checkpoint."""

import argparse
import json
from statistics import median
from time import perf_counter

import torch

import decision_credit
import learner
import v1_credit_audit as audit
import v1_cuda
from duel import digest


def run(cls, path, episodes):
    net = cls("cuda").load(path)
    initial = net.updates
    if not net.accelerated or not net.optimizer.state:
        raise RuntimeError("Expected a warm CUDA optimizer")
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = perf_counter()
    metrics = net.ppo(episodes, verify=True)
    torch.cuda.synchronize()
    elapsed = perf_counter() - start
    if isinstance(net, v1_cuda.Learner) and (
        not net.parallel_batches or net.parallel_batches != net.updates - initial
    ):
        raise ValueError("Optimized CUDA dispatch did not cover all training steps")
    peak = torch.cuda.max_memory_allocated() / 2**20
    weights = torch.nn.utils.parameters_to_vector(net.model.parameters()).detach().cpu()
    moments = torch.cat(
        [
            v.flatten()
            for state in net.optimizer.state.values()
            for v in state.values()
            if torch.is_tensor(v)
        ]
    ).cpu()
    return elapsed, peak, metrics, weights, moments, net.rng.get_state()


def compare(results):
    old, new = results
    if not torch.equal(old[5], new[5]) or old[2].keys() != new[2].keys():
        raise ValueError("Training order or recorded keys changed")
    weight = (old[3] - new[3]).abs()
    moments = (old[4] - new[4]).abs()
    metric = max(abs(old[2][key] - new[2][key]) for key in old[2])
    return dict(
        max_weight=weight.max().item(),
        mean_weight=weight.mean().item(),
        max_moment=moments.max().item(),
        max_metric=metric,
    )


def measure(version, repeats):
    rows, episodes, _ = audit.batch(version)
    path = audit.ROOT / f"v{version - 1:04}.pt"
    sha = digest(path.with_suffix(".bin"))
    if any(row["policy"] != sha for row in rows):
        raise ValueError("Archived policy does not match")
    for row, ep in zip(rows, episodes, strict=True):
        decision_credit.apply(row, ep)
    times = [[], []]
    peaks = [0, 0]
    errors = []
    classes = (learner.Learner, v1_cuda.Learner)
    for rep in range(repeats + 1):
        results = [None, None]
        for arm in (0, 1) if rep % 2 == 0 else (1, 0):
            result = results[arm] = run(classes[arm], path, episodes)
            if rep:
                times[arm].append(result[0])
                peaks[arm] = max(peaks[arm], result[1])
        errors.append(compare(results))
    stats = results[0][2]
    before, after = map(median, times)
    return dict(
        version=version,
        steps=stats["steps"],
        scripted_steps=stats["scripted_steps"],
        games=len(episodes),
        times_s=times,
        peak_mib=peaks,
        stock_s=before,
        optimized_s=after,
        speedup=before / after,
        **{k: max(e[k] for e in errors) for k in errors[0]},
    )


def benchmark(versions, repeats):
    if repeats < 1 or not versions or len(set(versions)) != len(versions):
        raise ValueError("Need distinct rounds and positive repeats")
    torch.set_num_threads(2)
    trials = [measure(version, repeats) for version in versions]
    limits = dict(max_weight=1e-4, mean_weight=1e-6, max_moment=1e-5, max_metric=1e-4)
    before = sum(row["stock_s"] for row in trials)
    after = sum(row["optimized_s"] for row in trials)
    return dict(
        gpu=torch.cuda.get_device_name(),
        torch=str(torch.__version__),
        cuda=torch.version.cuda,
        cudnn=torch.backends.cudnn.version(),
        source={
            mod.__name__: digest(mod.__file__)
            for mod in (learner, v1_cuda, decision_credit, audit)
        },
        benchmark=digest(__file__),
        repeats=repeats,
        timing="Summed round medians. One paired warmup per round excluded. Includes validation, "
        "device transfer, behavior check, three PPO epochs and metrics. Excludes disk and restore.",
        stock_s=before,
        optimized_s=after,
        speedup=before / after,
        rounds=trials,
        limits=limits,
        parity=all(r[k] <= v for r in trials for k, v in limits.items()),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--versions", type=int, nargs="+", default=[14, 19, 25])
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    print(json.dumps(benchmark(args.versions, args.repeats), allow_nan=False, indent=2))
