"""Train and compare offline policy candidates from committed Ice games."""

import argparse
import json
import msvcrt
import time
from pathlib import Path

import psutil

import arena
from duel import RUNS, digest, write
from ice_runner import OUT, load

DEST = RUNS / "gpu-replay"


def optional(path):
    try:
        return load(path)
    except FileNotFoundError:
        return {}


def measurements(report, host, cpu, path):
    """Publish small, path-free metrics. Ignore profiles made with a different host."""
    best = report["candidates"][report["selected"]]
    if best["id"] != report["selected"]:
        raise ValueError("Candidate index mismatch")
    result = {
        k: report[k]
        for k in (
            "source_round",
            "device",
            "fit_games",
            "holdout_games",
            "fit_steps",
            "holdout_steps",
            "epochs",
            "candidates_count",
            "candidate_decisions",
            "train_s",
            "elapsed_s",
            "decisions_per_second",
            "peak_mib",
            "improves_proxy",
        )
    }
    result.update(
        run=Path(report["run_dir"]).name,
        timestamp=time.time(),
        loss=best["holdout"]["loss"],
        previous=report["pre_round_holdout"]["loss"],
        groups=best["holdout"]["groups"],
    )
    if cpu.get("host") == host:
        result["cpu"] = {k: cpu[k] for k in ("seed", "median_seconds", "preferred")}
    if (
        path.get("sources", {}).get("host") == host
        and path.get("hash_verified")
        and path["wall_ms"] > 0
    ):
        result["path"] = dict(
            seed=path["seed"],
            fraction=path["path_ms"] / path["wall_ms"],
            active_mean=path["active_mean_searches"],
            frames=path["frames"],
        )
    return result


def next_round(status, processed):
    if status.get("phase") not in {"training", "demonstrations", "learning", "setup"}:
        return None
    try:
        process = psutil.Process(status["pid"])
        if process.create_time() > status["updated"] + 2 or not process.is_running():
            return None
    except (KeyError, psutil.Error):
        return None
    n = status["round"]
    return n if n >= 2 and n > processed else 0


def experiment(options):
    import torch

    import gpu_replay

    torch.set_num_threads(1)
    report = gpu_replay.run(
        device=options.device,
        epochs=options.epochs,
        candidates=options.candidates,
        window=options.window,
        select=True,
    )
    result = measurements(
        report,
        digest(arena.HOST),
        optional(arena.RUNTIME / "ice-cpu.json"),
        optional(arena.RUNTIME / "path-profile.json"),
    )
    write(DEST / "latest.json", result)
    print(
        f"Round {result['source_round']} | {options.candidates} candidates | "
        f"{result['fit_games']} verified games | {result['fit_steps']:,} decisions"
    )
    print(
        f"{result['train_s']:.2f}s fitting | {result['elapsed_s']:.2f}s including data and validation | "
        f"{result['decisions_per_second']:,.0f} candidate decisions/s | {result['peak_mib']:.0f} MiB peak CUDA"
    )
    print(
        f"Held-out training loss on {result['holdout_games']} games, lower is better. "
        f"Starting policy {result['previous']:.4f}, best candidate {result['loss']:.4f}."
    )
    print("Offline comparison only. Live player unchanged.")
    print(report["run_dir"], flush=True)
    return result["source_round"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--candidates", type=int, default=8)
    parser.add_argument("--window", type=int, default=6)
    parser.add_argument(
        "--profile",
        action="store_true",
        help="repeat the Ice CPU verification timing test first",
    )
    parser.add_argument(
        "--watch",
        action="store_true",
        help="fit once per new round while the Ice trainer is active",
    )
    args = parser.parse_args()
    DEST.mkdir(parents=True, exist_ok=True)
    with (DEST / "train.lock").open("a+b") as lock:
        lock.seek(0)
        try:
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError:
            raise SystemExit("Fast training is already running") from None
        if args.profile:
            import cpu_tune

            print(json.dumps(cpu_tune.profile()))
        if not args.watch:
            experiment(args)
            return
        last = optional(DEST / "latest.json").get("source_round", -1)
        while not (OUT / "STOP").exists():
            ready = next_round(load(OUT / "progress.json"), last)
            if ready is None:
                return
            if ready:
                last = experiment(args)
            time.sleep(10)


if __name__ == "__main__":
    main()
