"""Replay two full training fixtures with a candidate JSON decoder, from each Ice start."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import uuid
import arena
import match_slots
from duel import RUNS, digest, write
from ice_runner import OUT, ACTOR, load, profile, opponent, validate


def assess(exe):
    folder = RUNS / "observer-checks" / uuid.uuid4().hex[:10]

    def trial(seed):
        (source,) = (OUT / "games").glob(f"training-1-{seed}-*/result.json")
        g = validate(source.parent, load(source), {})
        if g["policy"]["actor"] != digest(ACTOR):
            raise ValueError("These results are not from the original actor")
        out = folder / str(seed)
        args = [
            "--book",
            source.parent / "sample.book",
            "--choice",
            out / "choice.txt",
            "--profile",
            out / "timing.txt",
            "--rollout",
            out / "steps.dat",
            "--model",
            g["policy"]["model"],
            "--sample",
            "--seed",
            str(seed),
        ]
        bot = dict(bot="Iraq", side=6, exe=exe, args=args)
        result = match_slots.run(
            out,
            bot,
            opponent(g, None),
            g["map"],
            seed,
            g["swap"],
            verify=True,
            profile=True,
            timeout=900,
        )
        if (
            result["fault"]
            or not result["verified"]
            or not result.get("nativeBrutalVerified")
            or any(
                result[k] != g[k]
                for k in ("stateHash", "score", "frames_played", "ordersSent")
                if k in g
            )
            or digest(out / "steps.dat") != g["trajectory"]
            or (source.parent / "choice.txt").read_bytes()
            != (out / "choice.txt").read_bytes()
        ):
            raise ValueError(f"Parity failed on seed {seed} at {out}")
        after = profile(out)
        return dict(
            seed=seed,
            swap=g["swap"],
            frames=g["frames_played"],
            verified=True,
            stateHash=result["stateHash"],
            trajectory=g["trajectory"],
            before=g["profile"]["jsonMs"],
            after=after["jsonMs"],
            old_wall=g["profile"]["wallMs"],
            new_wall=after["wallMs"],
        )

    with ThreadPoolExecutor(2) as pool:
        rows = list(pool.map(trial, [20000034, 20000035]))
    report = dict(
        rows=rows, before=digest(ACTOR), after=digest(exe), folder=str(folder)
    )
    write(folder / "proof.json", report)
    return report


def approved(path):
    path = path.resolve()
    report = load(path)
    exe = arena.RUNTIME / "ice-reuse.exe"
    if (
        report["before"] != digest(ACTOR)
        or report["after"] != digest(exe)
        or [r["seed"] for r in report["rows"]] != [20000034, 20000035]
    ):
        raise ValueError("Parser test or binaries do not match")
    for item in report["rows"]:
        seed = item["seed"]
        folder = path.parent / str(seed)
        (source,) = (OUT / "games").glob(f"training-1-{seed}-*/result.json")
        g = validate(source.parent, load(source), {})
        cfg = load(folder / "duel.json")
        raw = arena._results(folder)
        if not (
            item["verified"]
            and raw.get("nativeBrutalVerified")
            and cfg["seed"] == seed
            and Path(cfg["bots"]["Iraq"]["path"]) == exe
            and g["stateHash"] == raw["stateHash"] == item["stateHash"]
            and digest(folder / "steps.dat") == item["trajectory"] == g["trajectory"]
            and f" hash={g['stateHash']}" in (folder / "verify.log").read_text()
        ):
            raise ValueError(f"Invalid observer evidence for game {seed}")
    return dict(sha256=digest(exe), proof=str(path), proof_hash=digest(path))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("exe", type=Path)
    print(assess(p.parse_args().exe.resolve(strict=True)))
