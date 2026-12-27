"""Compare a native replay-only build with Arena, then use a measured winner on this PC."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import math
import msvcrt
import os
from pathlib import Path
import re
import shutil
from statistics import median
import subprocess
import tempfile
import threading
import time

import arena
import build_verifier as build
import duel
import match_slots

ACTIVE = build.BASE / "active.json"
RUNS = ("ice-remote-tactics", "ice-remote-v0047", "ice-remote-v0046", "ice-pairs")
MODES = ("stock", "parallel", "serial")
MIN_SPEEDUP = 1.05


def checked_build():
    meta = json.loads(build.BUILD.read_bytes())
    sha = meta["sha256"]
    if not isinstance(sha, str) or not re.fullmatch("[0-9a-f]{64}", sha):
        raise ValueError("Invalid verifier identifier")
    path = build.BASE / sha / "verify.exe"
    if (meta["stock"] != duel.digest(arena.HOST) or meta["cpu"] != os.environ.get("PROCESSOR_IDENTIFIER")
            or meta["revision"] != build.REV or meta["recipe"] != build.recipe()
            or path.resolve() != path or duel.digest(path) != sha):
        raise ValueError("Stale verifier. Run Optimize-Verification.cmd on this PC.")
    return path


def select_games(requested, count):
    for name in (requested,) if requested else RUNS:
        root = duel.RUNS / name
        path = root / "state.json"
        if not path.is_file():
            continue
        state = json.loads(path.read_bytes())
        v = state["version"]
        if v < 1:
            continue
        receipt = json.loads((root/f"v{v:04d}.json").read_bytes())
        if (receipt["metrics"] != state["history"][v-1] or receipt["metrics"]["verified_games"] != 32
                or len(receipt["games"]) != 32):
            raise ValueError("Expected a committed verified self-play batch")
        rows = sorted(receipt["games"], key=lambda g:g["frames_played"])
        # Include both extremes and span the whole length distribution.
        games = []
        for i in range(count):
            row = rows[round((len(rows)-1)*i/(count-1))]
            folder = Path(row["out"]).resolve()
            if (folder.parent != root/"games" or folder in games or row["verified"] is not True
                    or row["map"] != "ice" or row["kind"] != "selfplay"
                    or duel.digest(arena._replay(folder)) != row["replay"]
                    or duel.digest(folder/"verify.log") != row["verification"]
                    or arena._results(folder)["stateHash"] != row["stateHash"]):
                raise ValueError("Missing, duplicate, or changed training replay")
            games.append(folder)
        return games
    raise ValueError("Complete one local Ice self-play round before optimizing verification")


def receipt_ticks(lines):
    if not isinstance(lines,list) or len(lines)!=2 or not lines[0].startswith("verified stock "):
        raise ValueError("Missing stock adjudication")
    metadata = json.loads(lines[0].removeprefix("verified stock "))
    match = re.fullmatch(r"verified hashes=([1-9]\d*) final_tick=([1-9]\d*) hash=[0-9a-f]{16}",lines[1])
    if (not match or not isinstance(metadata,dict)
            or set(metadata) != {"status","winners","mapSha256","rulesHash"}):
        raise ValueError("Missing verification counts or adjudication")
    records, ticks = map(int,match.groups())
    if records not in (ticks,ticks+1):
        raise ValueError("Incomplete verification")
    return ticks


def run_one(mode, binary, folder, log):
    started = time.perf_counter()
    extra = {} if mode == "stock" else dict(binary=binary, serial=mode == "serial")
    if not arena.verify_replay(folder, log=log, **extra):
        raise ValueError(f"{mode} rejected {folder.name}. See {log}")
    seconds = time.perf_counter() - started
    lines = [s for s in log.read_text(encoding="utf-8").splitlines() if s.startswith("verified ")]
    receipt_ticks(lines)
    return dict(seconds=seconds, receipt=lines)


def negative_check(binary, source, temp):
    # Change one intermediate record in a private copy, never the original.
    folder = temp / "negative"
    replay = arena._replay(folder)
    replay.parent.mkdir(parents=True)
    (folder/"match/engine").mkdir()
    for name in ("engine/round-1.json", "manifest.json", "results.jsonl"):
        shutil.copyfile(source/"match"/name, folder/"match"/name)
    data = json.loads(arena._replay(source).read_bytes())
    entry = data["ticks"][min(256, len(data["ticks"])//2)]
    entry["state_hash"] ^= 1
    replay.write_text(json.dumps(data), encoding="utf-8")
    expected = f"replay state hash mismatch at tick {entry['tick']}:"
    for mode in MODES:
        log = folder / (mode+".log")
        extra = {} if mode == "stock" else dict(binary=binary, serial=mode == "serial")
        if arena.verify_replay(folder, log=log, **extra) or expected not in log.read_text(encoding="utf-8"):
            raise ValueError(f"{mode} did not reject the changed intermediate frame")
    return entry["tick"]


def choose(times):
    if set(times) != set(MODES) or len({len(ts) for ts in times.values()}) != 1 or len(times["stock"]) < 2:
        raise ValueError("Incomplete benchmark")
    if not all(t > 0 and math.isfinite(t) for ts in times.values() for t in ts):
        raise ValueError("Invalid benchmark duration")
    gains = {mode:median(times["stock"])/median(runs) for mode,runs in times.items()}
    # An outlier in a single run must not enable a slower verifier.
    candidates = [mode for mode in MODES[1:] if gains[mode] >= MIN_SPEEDUP and all(
        a < b for a,b in zip(times[mode], times["stock"], strict=True))]
    return max(candidates, key=gains.get, default="stock"), gains


def benchmark(binary, games, repeats):
    run = build.BASE / f"trial-{time.time_ns()}"
    run.mkdir()
    times = {m:[] for m in MODES}
    receipts = {}
    frames = sum(arena._results(g)["gameTimeFrames"] for g in games)
    print(f"{len(games)} complete Ice replays, {frames:,} frames per pass", flush=True)
    with tempfile.TemporaryDirectory(dir=run) as tmp:
        tick = negative_check(binary, games[0], Path(tmp))
    print(f"All verifiers rejected a changed state at tick {tick}", flush=True)
    def play(item):
        idx, game = item
        with match_slots.slot():
            return run_one(mode, binary, game, run/f"{cycle}-{mode}-{idx}.log")
    with ThreadPoolExecutor(max_workers=len(games)) as pool:
        for cycle in range(repeats):
            for mode in MODES if cycle%2 == 0 else reversed(MODES):
                start = time.perf_counter()
                row = list(pool.map(play, enumerate(games)))
                elapsed = time.perf_counter()-start
                for game, result in zip(games, row, strict=True):
                    info = receipts.setdefault(game.name, result["receipt"])
                    if result["receipt"] != info:
                        raise ValueError(f"Different per-frame counts or final result for {game.name}")
                times[mode].append(elapsed)
                print(f"Pass {cycle+1} {mode:8s} {elapsed:.2f}s | {frames/elapsed:,.0f} frames/s", flush=True)
    winner, gains = choose(times)
    report = dict(build=duel.digest(build.BUILD), version=1, negative_tick=tick, timings=times,
                  selected=winner, speedup=gains, frames=frames, games=len(games), receipts=receipts,
                  rayon=arena._env()["RAYON_NUM_THREADS"])
    duel.write(run/"report.json", report)
    return report


class VerifiedRunner:
    """Only verified self-play uses this path. Any failure retries stock within the same deadline."""
    def __init__(self, binary, mode):
        self.binary = binary
        self.serial = mode == "serial"
        self.mode = mode
        self.sha = duel.digest(binary)
        self.disabled = threading.Event()

    def __call__(self, folder, timeout, cancel):
        start = time.monotonic()
        if not self.disabled.is_set():
            try:
                if (duel.digest(self.binary) == self.sha
                        and arena.verify_replay(folder, timeout, cancel, binary=self.binary, serial=self.serial)):
                    return True, dict(mode=self.mode, sha256=self.sha)
            except InterruptedError:
                raise
            except (OSError, ValueError, subprocess.TimeoutExpired):
                pass
            self.disabled.set()
            print("Accelerated verification failed. Rechecking with Arena and switching to stock.", flush=True)
        remaining = timeout - (time.monotonic()-start)
        ok = remaining > 0 and arena.verify_replay(folder, remaining, cancel)
        return ok, dict(mode="stock", sha256=duel.digest(arena.HOST))


def approved():
    if not ACTIVE.is_file() or os.getenv("ICE_VERIFY_STOCK") == "1":
        return None
    try:
        report = json.loads(ACTIVE.read_bytes())
        winner, gains = choose(report["timings"])
        if winner == "stock":
            return None
        if (winner != report["selected"] or report["version"] != 1
                or report["games"] != len(report["receipts"]) or not 4 <= report["games"] <= 32
                or sum(map(receipt_ticks,report["receipts"].values())) != report["frames"]
                or report["negative_tick"] < 1 or report["build"] != duel.digest(build.BUILD)
                or report["rayon"] != arena._env()["RAYON_NUM_THREADS"]):
            raise ValueError("Stale verification timings")
        runner = VerifiedRunner(checked_build(), winner)
    except (TypeError, ValueError, KeyError, AttributeError, OverflowError, OSError) as exc:
        print(f"Using stock verification. {exc}", flush=True)
        return None
    print(f"Full replay verification | {winner} | {gains[winner]:.2f}x in local replay tests", flush=True)
    return runner


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--games", type=int, choices=range(4,33), default=8)
    p.add_argument("--run", choices=RUNS)
    p.add_argument("--repeats", type=int, choices=(2,3,4), default=2)
    p.add_argument("--rebuild", action="store_true")
    args = p.parse_args()
    with (arena.RUNTIME / "campaign.lock").open("a+b") as lock:
        lock.seek(0)
        try:
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError:
            p.error("Wait for the current trainer to exit before timing replays")
        games = select_games(args.run, args.games)
        try:
            binary = None if args.rebuild else checked_build()
        except (KeyError, OSError, ValueError):
            binary = None
        if binary is None:
            build.build()
            binary = checked_build()
        report = benchmark(binary, games, args.repeats)
        if checked_build() != binary:
            raise RuntimeError("Verifier changed during benchmark")
        duel.write(ACTIVE, report)
        print("Selected", report["selected"], "| relative throughput", report["speedup"])


if __name__ == "__main__":
    main()
