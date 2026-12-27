"""Time complete updates on an archived on-policy batch without changing any saved weights."""

import argparse
import json
from pathlib import Path
from statistics import median
import time
import torch
from duel import digest, read_steps, write
from learner import Learner


def benchmark(run, v, repeats):
    torch.set_num_threads(2)
    source = run / f"v{v - 1:04}.pt"
    records = json.loads((run / f"v{v:04}.json").read_text("utf8"))
    old_sha = digest(source.with_suffix(".bin"))
    if records["metrics"]["stage"] != "ppo" or any(g["policy"] != old_sha for g in records["games"]):
        raise ValueError("Require the matching PPO behavior checkpoint")
    batch = [
        read_steps(run / "games" / Path(g["out"]).name / "steps.dat", g["score"])
        for g in records["games"]
    ]
    timers = {"streaming": [], "packed": []}
    peaks, outputs, weights = {}, {}, {}
    for i in range(repeats + 1):
        order = list(timers) if i % 2 == 0 else list(reversed(timers))
        for name in order:
            net = Learner("cuda", accelerated=name == "packed").load(source)
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            start = time.perf_counter()
            result = net.ppo(batch, epochs=records["metrics"]["epochs"], verify=True)
            torch.cuda.synchronize()
            duration = time.perf_counter() - start
            if i:
                timers[name].append(duration)
            outputs[name] = result
            peaks[name] = torch.cuda.max_memory_allocated() / 2**20
            weights[name] = torch.nn.utils.parameters_to_vector(net.model.parameters()).detach().cpu()
            del net
    for k in ["loss", "policy_loss", "value_loss", "entropy", "approx_kl", "clip_fraction"]:
        if abs(outputs["streaming"][k] - outputs["packed"][k]) > 1e-3:
            raise ValueError(f"Update differed in {k}, {outputs}")
    delta = (weights["packed"] - weights["streaming"]).abs()
    if not torch.isfinite(delta).all() or delta.max() > 0.001:
        raise ValueError(f"Weight drift {delta.max()}")
    times = {k: median(v) for k, v in timers.items()}
    return dict(
        gpu=torch.cuda.get_device_name(),
        batch=v,
        games=len(batch),
        decisions=result["steps"],
        epochs=result["epochs"],
        repeats=repeats,
        seconds=timers,
        median_s=times,
        speedup=times["streaming"] / times["packed"],
        peak_mib=peaks,
        max_weight_delta=delta.max().item(),
        mean_weight_delta=delta.mean().item(),
        metrics=outputs,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("run", type=Path)
    p.add_argument("--version", type=int, default=5)
    p.add_argument("--repeats", type=int, default=5)
    args = p.parse_args()
    if args.repeats < 1 or not torch.cuda.is_available():
        p.error("A positive repeat count and a CUDA device are required")
    result = benchmark(args.run, args.version, args.repeats)
    write(args.run / "gpu-bench.json", result)
    print(json.dumps(result, indent=2))
