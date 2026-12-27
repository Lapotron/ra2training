"""Time stock Ice play + verification under the remote trainer's campaign lock."""
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from copy import copy
import ctypes as C
from dataclasses import asdict, dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import statistics
import struct
import tempfile
import time
import winreg

import psutil

import arena
import duel
import match_slots
import train


REPORT = arena.RUNTIME / "ice-intel.json"
# Vary the duration so a queued worker can take another game before the slowest
# one finishes. Use identical budgets for both orientations of a historical pair.
LENGTHS = (4096, 3072, 2048, 1536)
MARGIN = 1.05


@dataclass(frozen=True)
class Plan:
    workers: int
    threads: int


def core_counts(data, affinity):
    """Count distinct Windows core IDs, including SMT siblings only once."""
    cores, found = {}, set()
    offset = 0
    while offset < len(data):
        size, kind = struct.unpack_from("<II", data, offset)
        if size < 8 or offset + size > len(data):
            raise ValueError("Invalid CPU set record")
        if kind == 0 and size >= 32:
            group, logical, core, _, _, efficiency = struct.unpack_from("<H5B", data, offset + 12)
            if group == 0 and logical in affinity:
                found.add(logical)
                cores[core] = efficiency
        offset += size
    if found != set(affinity) or not cores:
        raise ValueError("Incomplete CPU set information")
    fastest = max(cores.values())
    return len(cores), sum(level == fastest for level in cores.values())


def topology(affinity):
    # Small hybrid CPUs fit in one processor group. Fall back to package counts
    # when Windows cannot describe all CPUs available to the process.
    try:
        query = C.WinDLL("kernel32").GetSystemCpuSetInformation
        query.argtypes = [C.c_void_p, C.c_ulong, C.POINTER(C.c_ulong), C.c_void_p, C.c_ulong]
        length = C.c_ulong()
        query(None, 0, C.byref(length), None, 0)
        buf = C.create_string_buffer(length.value)
        if length.value and query(buf, len(buf), C.byref(length), None, 0):
            return core_counts(buf.raw[:length.value], affinity)
    except (AttributeError, OSError, ValueError, struct.error):
        pass
    count = min(psutil.cpu_count(logical=False) or len(affinity), len(affinity))
    return count, count


def cpu():
    with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
        name = winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
    affinity = sorted(psutil.Process().cpu_affinity())
    cores, fast = topology(affinity)
    return dict(name=name, affinity=affinity, physical=cores, fast=fast,
                logical=psutil.cpu_count(), os=platform.version())


def candidates(machine, limit):
    # Windows may expose only part of the package. Leave placement to the OS
    # rather than guessing which logical indices are P-cores or SMT siblings.
    available = min(len(machine["affinity"]), limit)
    cores = min(machine["physical"], available)
    return list(dict.fromkeys([
        Plan(limit, 2), Plan(cores, 2), Plan(cores, 4),
        Plan(available, 2), Plan(limit, 4), Plan(limit, 1), Plan(min(machine["fast"], cores), 4),
    ]))


def load_estimates(out, state):
    """Predict job lengths only from committed games, never from their outcomes."""
    history = defaultdict(list)
    for meta in state["history"][-8:]:
        v = meta["version"]
        try:
            doc = json.loads((out / f"v{v:04d}.json").read_bytes())
            if doc["metrics"] != meta or len(doc["games"]) != 32:
                continue
            for g in doc["games"]:
                if g["verified"] is True and 0 < g["frames_played"] <= arena.FRAME_LIMIT:
                    history[g["enemy_side"], "mirror" in g].append(g["frames_played"])
        except (OSError, ValueError, KeyError, TypeError):
            continue
    return {k: statistics.mean(v) for k, v in history.items() if len(v) >= 4}


def by_duration(jobs, estimates):
    def duration(i):
        enemy = jobs[i][2]
        return estimates.get((enemy["side"], "--rollout" in enemy["args"]), 30000)
    return sorted(range(len(jobs)), key=duration, reverse=True)


class Stopping:
    def __init__(self, stop, deadline):
        self.stop, self.deadline = stop, deadline

    def is_set(self):
        return time.monotonic() >= self.deadline or self.stop.exists()


def timed_batch(jobs, plan, cancel):
    """Use the same stock runner, actors, slot locks and verifier as training."""
    os.environ["RAYON_NUM_THREADS"] = str(plan.threads)

    def play(item):
        i, job = item
        out, p, q, room, seed, swap = job[:6]
        frames = LENGTHS[(i // 2) % len(LENGTHS)]
        with match_slots.slot(cancel) as slot:
            if cancel.is_set():
                raise InterruptedError()
            row = arena.run(out, p, q, room, seed, swap, frames=frames, profile=True, verify=True,
                            timeout=max(1, cancel.deadline - time.monotonic()), cancel=cancel)
        if cancel.is_set():
            raise InterruptedError()
        if row["fault"] or not row["verified"]:
            raise RuntimeError(f"Calibration game {i} failed on slot {slot}: {row.get('reason')}")
        # Compare the full replay and both on-policy streams, not just the winner.
        files = [arena._replay(out), out / "steps.dat"]
        if "--rollout" in q["args"]:
            files.append(out / "mirror.dat")
        return (seed, swap, row["frames_played"], row["score"], row["stateHash"],
                *(duel.digest(f) for f in files))

    start = time.perf_counter()
    with ThreadPoolExecutor(plan.workers) as pool:
        rows = list(pool.map(play, enumerate(jobs)))
    elapsed = time.perf_counter() - start
    proof = hashlib.sha256(json.dumps(rows).encode()).hexdigest()
    return dict(**asdict(plan), games=len(rows), frames=sum(r[2] for r in rows), proof=proof, seconds=elapsed)


def measure(args, state, plan, cancel):
    if cancel.is_set():
        raise InterruptedError()
    print(f"Ice calibration | {plan.workers} games at once | Rayon {plan.threads}", flush=True)
    with tempfile.TemporaryDirectory(prefix="intel-ice-", dir=arena.RUNTIME) as tmp:
        # Planning touches the frozen-snapshot validation cache. Never let
        # temporary fixtures pre-approve a file for the real collection.
        args = copy(args)
        args.fixed = copy(args.fixed)
        args.fixed.models = {}
        jobs = train.plan_batch(args, state, state["version"], cancel.deadline, game_root=Path(tmp))
        if len(jobs) != 32:
            raise ValueError("Expected a full remote Ice batch")
        trial = timed_batch(jobs, plan, cancel)
    print(f"  {trial['games']} verified | {trial['seconds']:.1f}s | "
          f"{trial['frames']/trial['seconds']:.0f} verified frames/s", flush=True)
    return trial

def assess(grid, trials):
    """Validate measurements and replay equivalence, including on cache reads."""
    if len(trials) < len(grid):
        raise ValueError("Incomplete calibration")
    for row in trials:
        if (row["games"] != 32 or not 0 < row["frames"] <= sum(LENGTHS) * 8
                or not math.isfinite(row["seconds"]) or row["seconds"] <= 0
                or len(row["proof"]) != 64 or row["proof"] != trials[0]["proof"]
                or row["frames"] != trials[0]["frames"]):
            raise ValueError("Invalid timing or changed Ice simulation, replay or learner records")
    plans = [Plan(r["workers"], r["threads"]) for r in trials]
    if plans[:len(grid)] != grid:
        raise ValueError("Unexpected CPU profiles")
    best = min(range(len(grid)), key=lambda i: trials[i]["seconds"])
    base = trials[0]["seconds"]
    if base < MARGIN * trials[best]["seconds"]:
        if len(trials) != len(grid):
            raise ValueError("Unexpected extra samples")
        return grid[0], 1.0
    if len(trials) == len(grid):
        return grid[best], None  # Candidate needs an independent, reverse-order confirmation.
    if plans[len(grid):] != [grid[best], grid[0]]:
        raise ValueError("Missing confirmation or control")
    second, control = trials[-2]["seconds"], trials[-1]["seconds"]
    if control < MARGIN * second:
        return grid[0], 1.0
    return grid[best], (base + control) / (trials[best]["seconds"] + second)


def calibrate(grid, run):
    trials = [run(p) for p in grid]
    best, factor = assess(grid, trials)
    if factor is None:
        print("Confirming best candidate then repeating the original settings.", flush=True)
        trials.extend([run(best), run(grid[0])])
        best, factor = assess(grid, trials)
    return best, factor, trials


def cached(path, key, grid):
    try:
        data = json.loads(path.read_bytes())
        if data["key"] == key:
            plan, factor = assess(grid, data["trials"])
            if factor is not None:
                return plan, factor
    except (OSError, ValueError, KeyError, TypeError, OverflowError):
        pass
    return None


def configure(args, state, deadline, progress=None):
    machine = cpu()
    grid = candidates(machine, args.workers)
    print(f"{machine['name']} | {machine['physical']} physical cores ({machine['fast']} fastest class) | "
          f"{len(machine['affinity'])} logical CPUs available | cap {args.workers}", flush=True)
    key = dict(cpu=machine, cap=args.workers, tuner=duel.digest(__file__),
               planner=duel.digest(train.__file__), runner=duel.digest(arena.RUNNER.with_suffix(".dll")),
               settings=state["settings"])
    result = cached(REPORT, key, grid)
    if result is None:
        cancel = Stopping(args.out / "STOP", deadline)
        previous = os.environ.get("RAYON_NUM_THREADS")

        def run(p):
            if progress:
                progress(p)
            return measure(args, state, p, cancel)

        try:
            plan, factor, trials = calibrate(grid, run)
        except InterruptedError:
            if not cancel.is_set():
                raise
            print("Calibration interrupted. No timings saved.", flush=True)
            return grid[0]
        finally:
            if previous is None:
                os.environ.pop("RAYON_NUM_THREADS", None)
            else:
                os.environ["RAYON_NUM_THREADS"] = previous
        duel.write(REPORT, dict(key=key, version=state["version"], trials=trials,
                                selected=asdict(plan), speedup=factor))
    else:
        plan, factor = result
    print(f"Ice CPU {'cached' if result else 'measured'} | workers {plan.workers} | "
          f"Rayon {plan.threads} | {factor:.3f}x calibration throughput | {REPORT}", flush=True)
    os.environ["RAYON_NUM_THREADS"] = str(plan.threads)
    args.workers = plan.workers
    if plan != grid[0] and args.workers < args.batch:
        # train.new_batch checks this permutation and restores the original
        # order before any rollout is consumed. Do not change seeds or PPO.
        args.fixed.dispatch = lambda jobs: by_duration(jobs, load_estimates(args.out, state))
    return plan
