"""Public match runner, hardware measurement, and trajectory reader."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import time
import uuid

import numpy as np
import psutil

import arena
import replay_viewer

RUNS = arena.ROOT / "runs"
SIDES = (0, 6, 9)


def digest(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def write(path, data):
    path = Path(path)
    temp = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with temp.open("x", encoding="utf-8") as stream:
            json.dump(data, stream, indent=2, allow_nan=False)
            if path.name in ("state.json", "plan.json", "session8h.json", "session8h-backup.json") or "evidence" in data:
                stream.flush()
                os.fsync(stream.fileno())
        # A concurrent Windows telemetry reader may briefly deny replacement.
        # Keep the previous complete file visible while it closes its handle.
        until = time.monotonic() + 3.0
        delay = 0.005
        while True:
            try:
                temp.replace(path)
                return
            except PermissionError:
                if time.monotonic() >= until:
                    raise
                time.sleep(delay)
                delay = min(delay * 2, 0.15)
    finally:
        temp.unlink(missing_ok=True)


def read_steps(path, score):
    """Little-endian float32, one record per strategic decision."""
    if score not in (0, 0.5, 1):
        raise ValueError("invalid game outcome")
    with open(path, "rb") as f:
        if f.read(8) != b"RA2TRA01":
            raise ValueError("trajectory schema mismatch")
        buf = f.read()
    if not buf or len(buf) % (4658 * 4):
        raise ValueError("incomplete policy record")
    r = np.frombuffer(buf, "<f4").reshape(-1, 4658).copy()
    if not np.isfinite(r).all():
        raise ValueError("nonfinite data")
    mask = r[:, 4640:4652].reshape(-1, 4, 3)
    a = r[:, 4652:4656].astype(np.int64)
    if (
        not np.isin(mask, [0, 1]).all()
        or not np.isin(a, [0, 1, 2]).all()
        or not np.array_equal(a, r[:, 4652:4656])
        or not np.take_along_axis(mask, a[..., None], axis=2).all()
    ):
        raise ValueError("action outside legal support")
    reward = np.zeros(len(r), np.float32)
    reward[-1] = score * 2 - 1
    return dict(x=r[:, :4640], mask=mask.astype(bool), a=a, logp=r[:, -2], value=r[:, -1], reward=reward)


def player(policy, side=6, *, name="Iraq", seed=None, rollout=None, debug=None):
    if policy in arena.NATIVE:
        return dict(bot=policy, side=side)
    if str(policy) in ("0", "1", "2"):
        args = ["--style", str(policy)]
    else:
        args = ["--model", str(Path(policy).resolve(strict=True))]
        if seed is not None:
            args += ["--sample", "--seed", str(seed)]
    for flag, path in (("--rollout", rollout), ("--debug", debug)):
        if path:
            args += [flag, str(Path(path).resolve())]
    return dict(bot=name, side=side, args=args)


def brief(r):
    return {
        k: r.get(k)
        for k in (
            "status",
            "reason",
            "score",
            "frames_played",
            "wall_s",
            "verified",
            "stateHash",
            "out",
            "error",
            "faults",
        )
    }


def profile(out, frames=6000, scale=False):
    out = Path(out).resolve()
    out.mkdir(parents=True, exist_ok=False)
    rows = []
    for n in (1, 2, 4, 8, 12) if scale else (1, 2, 4):
        if n > 1 and psutil.virtual_memory().available < 2**30 * (n * 0.55 + 2):
            break

        def trial(i, n=n):
            return arena.run(
                out / f"n{n}-{i}",
                player(0),
                player(1, name="Eco"),
                "dune",
                21001,
                frames=frames,
                profile=True,
                timeout=300,
            )

        psutil.cpu_percent()
        start = time.monotonic()
        with ThreadPoolExecutor(n) as pool:
            batch = list(pool.map(trial, range(n)))
        secs = time.monotonic() - start
        if any(r["fault"] for r in batch):
            raise RuntimeError([brief(r) for r in batch if r["fault"]])
        if len({r["stateHash"] for r in batch} | {r["hash"] for r in rows}) != 1:
            raise RuntimeError("repeated deterministic match diverged")
        row = dict(
            workers=n,
            fps=sum(r["frames_played"] for r in batch) / secs,
            seconds=secs,
            cpu_pct=psutil.cpu_percent(),
            hash=batch[0]["stateHash"],
            ram_free_gb=psutil.virtual_memory().available / 2**30,
        )
        print(json.dumps(row), flush=True)
        rows.append(row)
    best = max(rows, key=lambda r: r["fps"])
    result = dict(workers=best["workers"], frames=frames, trials=rows, player=digest(arena.PLAYER))
    write(out / "profile.json", result)
    write(arena.RUNTIME / "profile.json", result)
    return result


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="command", required=True)
    for cmd in ["play", "profile", "watch", "snapshot", "verify"]:
        q = sub.add_parser(cmd)
        q.add_argument("out", type=Path, help="match directory")
        if cmd == "play":
            q.add_argument("--model", default="0", help="model.bin or script number 0,1,2")
            q.add_argument("--vs", default="native-brutal")
            q.add_argument("--side", type=int, default=6, choices=SIDES)
            q.add_argument("--enemy", type=int, default=0, choices=SIDES)
            q.add_argument("--map", choices=arena.MAPS, default="dune")
            q.add_argument("--seed", type=int, default=1969)
            q.add_argument("--swap", action="store_true")
            q.add_argument("--frames", type=int, default=arena.FRAME_LIMIT)
        if cmd == "profile":
            q.add_argument("--frames", type=int, default=6000)
            q.add_argument("--scale", action="store_true")
    a = p.parse_args()
    if a.command == "play":
        r = arena.run(
            a.out,
            player(a.model, a.side, name="Player", debug=a.out / "bot.log", rollout=a.out / "steps.dat"),
            player(a.vs, a.enemy, name="Rival"),
            a.map,
            a.seed,
            a.swap,
            a.frames,
            profile=True,
            verify=True,
        )
        print(json.dumps(brief(r), indent=2))
        if r["fault"]:
            raise SystemExit(1)
        print("Strategic steps", len(read_steps(a.out / "steps.dat", r["score"])["x"]))
    elif a.command == "verify":
        if not arena.verify_replay(a.out):
            raise SystemExit("Replay verification failed")
        print("Verified")
    elif a.command == "profile":
        profile(a.out, a.frames, a.scale)
    elif a.command == "snapshot":
        print(arena.snapshot(a.out))
    else:
        replay_viewer.watch(a.out)


if __name__ == "__main__":
    main()
