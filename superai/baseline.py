"""Compare a frozen campaign checkpoint with the original pressure script."""

import argparse
from concurrent.futures import as_completed, ThreadPoolExecutor
import json
from pathlib import Path
import uuid

import arena
from benchmark import _stats, _evidence
import challenge
from duel import digest, write, player, RUNS
from terrain_pool import TEST_MAPS


def compare(version, workers, repeats):
    model = RUNS / "campaign" / f"v{version:04d}.bin"
    book = model.with_suffix(".book")
    exe = arena.RUNTIME / "frontier.exe"
    metrics = json.loads(model.with_suffix(".json").read_text())["metrics"]
    if digest(model) != metrics["sha256"] or digest(book) != metrics["book_sha256"]:
        raise ValueError("Frozen policy changed")
    pilot = json.loads((RUNS / "qualification" / "plan.json").read_text())
    if digest(arena.PLAYER) != pilot["sha256"][str(arena.PLAYER)]:
        raise ValueError("Script no longer matches the original baseline")
    out = RUNS / "baseline" / model.stem
    records = out / "records"
    records.mkdir(parents=True, exist_ok=True)
    games = []
    for repeat in range(repeats):
        for i, m in enumerate(TEST_MAPS):
            seed = 800_000_000 + 100 * version + repeat * 10 + i
            for swap in (False, True):
                games.append(
                    dict(id=f"{seed}-{int(swap)}", map=m, seed=seed, swap=swap, enemy="baseline")
                )
    files = [
        model,
        book,
        exe,
        arena.HOST,
        arena.PLAYER,
        arena.RUNNER,
        arena.RUNNER.with_suffix(".dll"),
        Path(__file__),
    ]
    plan = dict(games=games, model=str(model), sha256={str(f): digest(f) for f in files}, baseline=0)
    pin = out / "plan.json"
    if pin.exists() and json.loads(pin.read_text()) != plan:
        raise ValueError("Comparison inputs changed")
    write(pin, plan)

    def play(g):
        path = records / (g["id"] + ".json")
        if path.exists():
            row = json.loads(path.read_text())
            if (
                any(row[k] != v for k, v in g.items())
                or row["fault"]
                or not row["verified"]
                or _evidence(out / row["folder"]) != row["evidence"]
            ):
                raise ValueError("Invalid result")
            return row
        folder = Path("games") / g["id"] / uuid.uuid4().hex[:10]
        r = arena.run(
            out / folder,
            challenge.policy(exe, model, book),
            player(0, name="Pressure"),
            g["map"],
            g["seed"],
            g["swap"],
            verify=True,
            timeout=1800,
        )
        if r["fault"] or not r["verified"]:
            raise RuntimeError(f"Comparison failed in {folder}")
        row = dict(g, folder=str(folder), evidence=_evidence(out / folder))
        for key in ("fault", "verified", "score", "status", "stateHash", "frames_played"):
            row[key] = r[key]
        write(path, row)
        return row

    rows = {}
    with ThreadPoolExecutor(workers) as pool:
        for result in as_completed([pool.submit(play, g) for g in games]):
            row = result.result()
            rows[row["id"]] = row
            print(len(rows), row["id"], row["map"], row["score"], flush=True)
    if any(digest(f) != plan["sha256"][str(f)] for f in files):
        raise ValueError("Comparison input changed")
    scores = _stats(games, rows)
    write(out / "summary.json", scores)
    print(scores)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("version", type=int)
    p.add_argument("--workers", type=int, choices=range(1, 17), default=6)
    p.add_argument("--repeats", type=int, choices=range(1, 5), default=4)
    args = p.parse_args()
    compare(args.version, args.workers, args.repeats)
