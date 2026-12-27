"""Replay one verified Ice training game and record inclusive path pass costs."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import arena
from match_slots import slot


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def fingerprint():
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=arena.ARENA, text=True).strip()

    if git("status", "--porcelain"):
        raise RuntimeError("Arena sources changed or viewer build in progress")
    return dict(commit=git("rev-parse", "HEAD"), lock=digest(arena.ARENA / "Cargo.lock"),
                host=digest(arena.HOST), probe=digest(HERE / "ice_path_probe.rs"))


def build(before):
    source = HERE / "ice_path_probe.rs"
    example = arena.ARENA / "engines/vera/host/examples" / source.name
    # The campaign verifies its original release libraries before every round.
    # A separate feature set creates extra copies, so keep them in a private target.
    target = arena.RUNTIME / "path-probe-target"
    with example.open("xb") as f:
        f.write(source.read_bytes())
    try:
        subprocess.run(
            ["cargo", "build", "--release", "--locked", "--jobs", "2",
             "-p", "ra-arena-vera", "--features", "vera20k-core/unit-ai-split",
             "--example", source.stem],
            cwd=arena.ARENA, env=dict(os.environ, CARGO_TARGET_DIR=str(target)),
            check=True,
        )
    finally:
        if digest(example) != before["probe"]:
            raise RuntimeError(f"Temporary example changed externally, keeping {example}")
        example.unlink()
    if before != fingerprint():
        raise RuntimeError("Engine, lockfile or probe changed during example build")
    return target / "release/examples" / (source.stem + ".exe")


def measure(seed, phases=False):
    root = arena.ROOT / "runs/ice-v2/games"
    paths = list(root.glob(f"training-*-{seed}-*/result.json"))
    if len(paths) != 1:
        raise ValueError(f"Expected one completed training game for seed {seed}")
    row = json.loads(paths[0].read_text())
    if (row["seed"] != seed or row["map"] != "ice" or row["role"] != "training"
            or not row["verified"] or row["fault"] or not row["nativeBrutalVerified"]):
        raise ValueError("Expected a verified standard Ice training game against native Brutal")
    replay = paths[0].parent / "match/replays/round-1.json"
    expected = row["evidence"]["match/replays/round-1.json"]
    if digest(replay) != expected:
        raise ValueError("Training replay changed")
    before = fingerprint()
    exe = build(before)
    env = arena._env()
    if phases:
        env["RAYON_NUM_THREADS"] = "4"
    with slot():
        raw = subprocess.check_output(
            [exe, replay, arena.MAPS["ice"][0], arena.GAME] + (["--phases"] if phases else []),
            cwd=arena.ROOT, env=env, timeout=600,
        )
    stats = json.loads(raw)
    if (not stats["hash_verified"] or stats["state_hash"] != row["stateHash"]
            or stats["frames"] != row["frames_played"] or digest(replay) != expected
            or fingerprint() != before):
        raise RuntimeError("Replay or source fingerprint mismatch")
    stats.update(seed=seed, map=row["map"], enemy=row["enemy"], replay_sha256=expected,
                 sources=before, rayon_threads=int(env["RAYON_NUM_THREADS"]))
    keys = stats.pop("phase_keys")
    for category in ("state", "unit"):
        labels = stats.pop(category + "_keys")
        durations = stats.pop(category + "_ns")
        if phases:
            stats["native"][category + "_ms_per_frame"] = {
                k: v / (stats["frames"] * 1e6)
                for k, v in zip(labels, durations, strict=True)
            }
    if phases:
        profile = stats["native"]
        values = profile.pop("phases_ms")
        profile["ms_per_frame"] = dict(zip(keys, values, strict=True))
        if (profile["frames"] != stats["frames"] or len(set(keys)) != len(values)
                or any(not 0 <= v <= profile["mean_frame_ms"] + 1e-6 for v in values)):
            raise RuntimeError("Invalid frame timings")
    else:
        stats.pop("native")
    return stats


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=20000034)
    parser.add_argument("--phases", action="store_true", help="Record the native frame breakdown with four Rayon threads")
    args = parser.parse_args()
    report = json.dumps(measure(args.seed, args.phases), indent=2)
    with tempfile.NamedTemporaryFile(dir=arena.RUNTIME, mode="w", delete=False) as f:
        f.write(report + "\n")
    output = f"frame-detail-{args.seed}.json" if args.phases else "path-profile.json"
    os.replace(f.name, arena.RUNTIME / output)
    print(report)
