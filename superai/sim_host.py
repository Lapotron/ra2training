"""Isolated engine selection. Keep the original Arena module and all evaluation runs pinned."""

import ctypes
import importlib.util
import json
import os
import subprocess
from functools import lru_cache
from pathlib import Path

import psutil

import arena
from duel import digest

ROOT = arena.RUNTIME / "sim-host"
VARIANTS = ("serial", "native2", "native4")
# The one comparison installed before explicit launch and verification receipts.
# Never admit another unversioned result, even if its summary was recomputed.
LEGACY_PROOF = "ac15ae9a83edad3682e85055befa0caf16b6995fce49bd5cb3a618d765b4dd36"


@lru_cache(maxsize=1)
def cache_groups():
    """Return disjoint L3 processor sets on a single Windows processor group."""
    if (
        os.name != "nt"
        or ctypes.sizeof(ctypes.c_void_p) != 8
        or (os.cpu_count() or 0) > 64
    ):
        return ()
    query = ctypes.WinDLL("kernel32").GetLogicalProcessorInformationEx
    size = ctypes.c_ulong()
    query(2, None, ctypes.byref(size))
    buf = ctypes.create_string_buffer(size.value)
    if not query(2, buf, ctypes.byref(size)):
        return ()
    return parse_cache_groups(
        buf.raw[: size.value], tuple(psutil.Process().cpu_affinity())
    )


def parse_cache_groups(data, available):
    masks = []
    offset = 0
    while offset < len(data):
        size = int.from_bytes(data[offset + 4 : offset + 8], "little")
        if size < 56 or offset + size > len(data):
            return ()
        if data[offset + 8] == 3:
            if (
                int.from_bytes(data[offset + 38 : offset + 40], "little") > 1
                or int.from_bytes(data[offset + 48 : offset + 50], "little") != 0
            ):
                return ()
            mask = int.from_bytes(data[offset + 40 : offset + 48], "little")
            masks.append(tuple(cpu for cpu in available if mask & 1 << cpu))
        offset += size
    if len(masks) < 2 or len({len(m) for m in masks}) != 1 or min(map(len, masks)) < 4:
        return ()
    if sorted(i for group in masks for i in group) != sorted(available):
        return ()
    return tuple(sorted(masks))


class _LocalProcess:
    """Pin only the gated launcher before Arena starts any descendants."""

    def __init__(self, cpus):
        self.cpus = cpus

    def __getattr__(self, key):
        return getattr(subprocess, key)

    def Popen(self, *args, **kwargs):
        child = subprocess.Popen(*args, **kwargs)
        try:
            proc = psutil.Process(child.pid)
            proc.cpu_affinity(list(self.cpus))
            if sorted(proc.cpu_affinity()) != sorted(self.cpus):
                raise RuntimeError("Launcher did not adopt the requested affinity")
        except BaseException:
            child.stdin.close()
            child.wait(timeout=5)
            raise
        return child


def host_for(sha):
    if (
        not isinstance(sha, str)
        or len(sha) != 64
        or any(c not in "0123456789abcdef" for c in sha)
    ):
        raise ValueError("Invalid simulation build identifier")
    exe = ROOT / sha[:16] / arena.HOST.name
    build = json.loads((exe.parent / "build.json").read_bytes())
    if (
        digest(exe) != sha
        or build["sha256"] != sha
        or build["stock"] != digest(arena.HOST)
        or build["cpu"] != os.environ.get("PROCESSOR_IDENTIFIER")
    ):
        raise ValueError("CPU, engine or local build changed")
    return exe


@lru_cache(maxsize=32)
def local_runner(exe, mode, verify_mode="stock", cpus=None):
    """Each immutable module binding has its own host and per-child environment.

    Two simultaneous duels can pick different executables. Never mutate os.environ
    or the bindings of the authoritative module imported by other match workers.
    """
    if mode not in (*VARIANTS, "stock", "stock4") or verify_mode not in (
        "stock",
        "stock4",
    ):
        raise ValueError("Unknown simulator mode")
    if verify_mode == "stock" and mode == "stock" and cpus is None:
        return arena
    spec = importlib.util.spec_from_file_location(
        "_local_benchmark_arena", arena.__file__
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.MAPS = arena.MAPS
    module.HOST = Path(exe) if mode in VARIANTS else arena.HOST
    if cpus is not None:
        module.subprocess = _LocalProcess(cpus)

    def environment(profile=False):
        env = arena._env(profile)
        env["RAYON_NUM_THREADS"] = str(
            1 if mode == "serial" else 4 if mode.endswith("4") else 2
        )
        env["SUPERAI_SERIAL"] = "1" if mode == "serial" else "0"
        return env

    module._env = environment
    # In actual duels the verifier always runs the independently pinned stock
    # binary. Only the offline speed test is allowed to time local verification.
    module.bench_verify = module.verify_replay
    if mode != verify_mode:
        module.verifier = local_runner(arena.HOST, verify_mode, verify_mode, cpus)
        module.verify_replay = module.verifier.verify_replay
    return module


def binding(runner):
    """Capture the host and launch parameters for both Arena and the verifier."""

    def describe(module, profile):
        env = module._env(profile)
        return {
            "host": digest(module.HOST),
            "cpus": list(getattr(module.subprocess, "cpus", ())),
            "env": {
                k: env.get(k)
                for k in ("RAYON_NUM_THREADS", "SUPERAI_SERIAL", "RA_ARENA_PROFILE")
            },
        }

    verifier = getattr(runner, "verifier", runner)
    if (
        runner.verify_replay is not verifier.verify_replay
        or verifier.HOST != arena.HOST
    ):
        raise ValueError("Benchmark requires the pinned stock verifier")
    return {
        "play": describe(runner, True),
        "verify": describe(verifier, False),
        "runner": digest(runner.RUNNER),
        "assembly": digest(runner.RUNNER.with_suffix(".dll")),
    }


def runner_for(setting, index, training):
    if not setting:
        return arena
    mode = setting["mode"]
    engine = arena.HOST
    if mode in VARIANTS:
        # Evaluation and the v1 fallback keep the original game executable.
        if training:
            engine = host_for(setting["sha256"])
        else:
            mode = setting["verify_mode"]
    cpus = cache_groups()[index % 2] if setting["affinity"] else None
    return local_runner(engine, mode, setting["verify_mode"], cpus)


def approved(path):
    import benchmark
    import sim_bench
    from sim_duels import check_execution, identical, plan, summary

    path = Path(path).resolve(strict=True)
    proof_digest = digest(path)
    data = json.loads(path.read_bytes())
    legacy = proof_digest == LEGACY_PROOF
    if not legacy and data.get("schema") != 2:
        raise ValueError("Unrecognized simulator proof")
    mode = data["mode"]
    if mode not in (*VARIANTS, "stock", "stock4") or data["verify_mode"] not in (
        "stock",
        "stock4",
    ):
        raise ValueError("Unknown simulator settings")
    if data["stock"] != digest(arena.HOST):
        raise ValueError("Original simulator changed")
    if type(data["affinity"]) is not bool:
        raise ValueError("Invalid affinity setting")
    if data["affinity"] and (
        len(cache_groups()) != 2 or tuple(map(tuple, data["groups"])) != cache_groups()
    ):
        raise ValueError("CPU cache layout changed")
    exe = arena.HOST
    if mode in VARIANTS:
        exe = host_for(data["sha256"])
    elif data["sha256"] != data["stock"]:
        raise ValueError("Incorrect stock test")
    if not legacy:
        frozen = plan(exe, mode, data["affinity"], data["verify_mode"])
        plan_file = path.parent / "plan.json"
        if (
            data["plan"] != digest(plan_file)
            or frozen != json.loads(plan_file.read_bytes())
            or any(data[k] != v for k, v in frozen.items())
            or data["rows"] != json.loads((path.parent / "duels.json").read_bytes())
        ):
            raise ValueError("Simulator plan or duel records changed")
    checked = summary(data["rows"], legacy=legacy)
    if data["summary"] != checked or not checked["accepted"]:
        raise ValueError("Performance threshold not met")
    for index, row in enumerate(data["rows"]):
        seed = row["seed"]
        source, old = sim_bench.original(seed)
        if (
            any(
                row[k] != old[k]
                for k in ("enemy", "swap", "map", "trajectory", "stateHash")
            )
            or row["frames"] != old["frames_played"]
        ):
            raise ValueError("Pair does not match the recorded fixture")
        for label in ("stock", "test"):
            out = path.parent / str(seed) / label
            if row[label]["evidence"] != benchmark._evidence(out) or not identical(
                out, source, old
            ):
                raise ValueError("Changed A/B test evidence")
            if not legacy:
                check_execution(
                    out, row[label], frozen["pairs"][index][label], data["plan"]
                )
        if not legacy and row["stock"]["slot"] == row["test"]["slot"]:
            raise ValueError("Benchmark reused a concurrent match slot")
    if proof_digest != digest(path):
        raise ValueError("Simulator proof changed during validation")
    return {
        "mode": mode,
        "verify_mode": data["verify_mode"],
        "affinity": data["affinity"],
        "sha256": data["sha256"],
        "stock": data["stock"],
        "proof": str(path),
        "digest": proof_digest,
        "summary": checked,
    }


@lru_cache(maxsize=1)
def settings():
    path = arena.RUNTIME / "sim-speed.json"
    if not path.is_file():
        return None
    stored = json.loads(path.read_bytes())
    if stored != approved(stored["proof"]):
        raise ValueError("Simulator settings do not match the completed comparison")
    if stored["digest"] == LEGACY_PROOF:
        # Preserve historical evidence byte-for-byte. Only the in-memory
        # presentation uses the correct name for the old residual estimate.
        report = stored["summary"]
        report["non_play_s"] = report.pop("verify_s")
        report["measure"] = "paired per-duel latency, verification and startup combined"
    return stored


if __name__ == "__main__":
    import argparse

    from duel import write

    parser = argparse.ArgumentParser(
        description="Select a verified simulator configuration for the next session"
    )
    parser.add_argument("proof", type=Path)
    setting = approved(parser.parse_args().proof)
    write(arena.RUNTIME / "sim-speed.json", setting)
    print(json.dumps(setting, indent=2))
