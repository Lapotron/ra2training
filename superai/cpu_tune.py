"""Measure the cost of replay verification under live load without writing into any original match."""

import json
import os
import shutil
import tempfile
import time
from pathlib import Path
from statistics import median

import arena
from duel import digest, write
from ice_runner import OUT, load, validate
from match_slots import slot


def recommend(rows):
    times = {
        n: median([r["elapsed"] for r in rows if r["threads"] == n]) for n in (1, 2, 4)
    }
    best = min(times, key=times.get)
    # Conservative recommendation only. Do not change live CPU settings under other simulations.
    return dict(
        median_seconds=times,
        preferred=best if times[best] < 0.95 * times[2] else 2,
        relative_gain=1 - times[best] / times[2],
    )


def profile():
    receipt = load(OUT / "receipts" / "training-1-20000034-0.json")
    source = OUT / "games" / receipt["folder"]
    game = validate(source, load(source / "result.json"), {})
    rows = []
    previous = os.getenv("RAYON_NUM_THREADS")
    try:
        with tempfile.TemporaryDirectory(dir=arena.RUNTIME) as name:
            folder = Path(name)
            for path in game["evidence"]:
                if path == "verify.log":
                    continue
                (folder / path).parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(source / path, folder / path)
            for n in (2, 1, 4, 4, 1, 2):
                os.environ["RAYON_NUM_THREADS"] = str(n)
                with slot():
                    start = time.monotonic()
                    if not arena.verify_replay(folder, timeout=300):
                        raise RuntimeError(
                            "Replay did not verify with worker count " + str(n)
                        )
                    secs = time.monotonic() - start
                rows.append(
                    dict(
                        threads=n,
                        elapsed=secs,
                        frames_per_second=game["frames_played"] / secs,
                    )
                )
                print(
                    "Verified",
                    n,
                    "Rayon threads",
                    round(secs, 3),
                    "seconds",
                    flush=True,
                )
    finally:
        if previous is not None:
            os.environ["RAYON_NUM_THREADS"] = previous
        else:
            os.environ.pop("RAYON_NUM_THREADS", None)
    validate(source, game, {})
    report = dict(
        seed=game["seed"],
        frames=game["frames_played"],
        stateHash=game["stateHash"],
        host=digest(arena.HOST),
        rows=rows,
        **recommend(rows),
    )
    write(arena.RUNTIME / "ice-cpu.json", report)
    return report


if __name__ == "__main__":
    print(json.dumps(profile()))
