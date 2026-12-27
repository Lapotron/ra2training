"""Compare two engines or thread layouts side by side on copied, verified training replays."""

import argparse
import json
import shutil
import statistics
import tempfile
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import psutil

import arena
import ice_runner
import sim_host
import terrain_pool
from duel import RUNS, digest, write
from match_slots import spare_pair

ICE = (20000034, 20000197)


class _Paused:
    """Cancellation signal shared by slot backoff and both verification jobs."""

    @staticmethod
    def is_set():
        return (ice_runner.OUT / "STOP").exists()


def original(seed):
    terrain_pool.register()
    (receipt,) = (ice_runner.OUT / "receipts").glob(f"training-*-{seed}-*.json")
    link = ice_runner.load(receipt)
    base = (ice_runner.OUT / "games").resolve()
    source = (base / link["folder"]).resolve(strict=True)
    if source.parent != base or source.name != link["folder"]:
        raise ValueError("Invalid original folder")
    if digest(source / "result.json") != link["sha256"]:
        raise ValueError("Invalid original receipt")
    row = ice_runner.validate(
        source,
        ice_runner.load(source / "result.json"),
        {"role": "training", "seed": seed},
    )
    if (
        receipt.name != f"training-{row['round']}-{seed}-{int(row['swap'])}.json"
        or not row.get("trajectory")
        or (source / "sample.book").read_text(encoding="ascii") != row["sample_book"]
    ):
        raise ValueError("Original fixture metadata differs from receipt")
    return source, row


def pair(left, right):
    # Obtain both slots before the clock starts, releasing partial probes.
    ready = threading.Barrier(2, timeout=30)
    with spare_pair(_Paused) as acquired, ThreadPoolExecutor(2) as pool:
        futures = [
            pool.submit(fn, ready, index)
            for fn, index in zip((left, right), acquired, strict=True)
        ]
        return [f.result() for f in futures]


def verify_pair(exe, seed, mode, ccd=None, reverse=False):
    source, row = original(seed)
    with tempfile.TemporaryDirectory(dir=arena.RUNTIME) as tmp:

        def trial(name, engine, cores):
            mod = sim_host.local_runner(exe, engine, cpus=cores)
            verify = getattr(mod, "bench_verify", mod.verify_replay)
            dst = Path(tmp) / name
            for rel in row["evidence"]:
                if rel == "verify.log":
                    continue
                (dst / rel).parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(source / rel, dst / rel)

            def run(ready, index):
                ready.wait()
                if _Paused.is_set():
                    raise InterruptedError("Benchmark paused")
                start = time.perf_counter()
                if not verify(dst, timeout=300, cancel=_Paused):
                    if _Paused.is_set():
                        raise InterruptedError("Benchmark paused")
                    raise ValueError(
                        f"{engine} failed replay verification {seed} at {dst}"
                    )
                elapsed = time.perf_counter() - start
                if (dst / "verify.log").read_bytes() != (
                    source / "verify.log"
                ).read_bytes():
                    raise ValueError("Verification receipt changed")
                return elapsed, index

            return run

        cores = None if ccd is None else sim_host.cache_groups()[ccd]
        jobs = [trial("a", "stock", None), trial("b", mode, cores)]
        (a, slot_a), (b, slot_b) = pair(*jobs[::-1])[::-1] if reverse else pair(*jobs)
    return {
        "seed": seed,
        "mode": mode,
        "ccd": ccd,
        "frames": row["frames_played"],
        "hash": row["stateHash"],
        "stock_s": a,
        "test_s": b,
        "speedup": a / b,
        "slots": [slot_a, slot_b],
        "cpus": cores,
    }


def run(exe=None):
    if exe is None:
        checks = [("stock4", None)]
        if len(sim_host.cache_groups()) == 2:
            checks.extend([("stock", 0), ("stock4", 1)])
        exe = arena.HOST
    else:
        exe = sim_host.host_for(digest(exe))
        checks = [(name, None) for name in sim_host.VARIANTS]
    rows = []
    path = RUNS / "sim-checks" / uuid.uuid4().hex[:10]
    path.mkdir(parents=True)
    print("Waiting for spare match slots", path, flush=True)
    for i, seed in enumerate(ICE):
        for mode, ccd in checks if not i else reversed(checks):
            if _Paused.is_set():
                raise InterruptedError("Paused")
            if ccd is not None:
                ccd ^= i
            item = verify_pair(exe, seed, mode, ccd, bool(i))
            rows.append(item)
            print(json.dumps(item), flush=True)
            write(path / "pairs.json", rows)
    scores = {}
    for mode, ccd in checks:
        label = mode + ("-ccd" if ccd is not None else "")
        matched = [
            r for r in rows if r["mode"] == mode and (r["ccd"] is None) == (ccd is None)
        ]
        scores[label] = statistics.geometric_mean(r["speedup"] for r in matched)
    result = {
        "measure": "verification-only paired latency",
        "stock": digest(arena.HOST),
        "candidate": digest(exe),
        "rows": rows,
        "speedups": scores,
    }
    write(path / "report.json", result)
    print(path, scores, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--host", type=Path)
    args = p.parse_args()
    # Change only this offline command and the child processes it starts.
    psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    try:
        run(args.host)
    except InterruptedError:
        print("Benchmark paused", flush=True)
