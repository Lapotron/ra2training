"""Independent evaluation for a *frozen* player. No training on test data."""

import argparse
from concurrent.futures import as_completed, ThreadPoolExecutor
import json
from pathlib import Path
import uuid
import arena
import terrain_pool as terrain
from benchmark import _evidence, _stats
from duel import digest, player, write, SIDES

NAMES = {0: "america", 2: "france", 5: "libya", 6: "iraq", 9: "yuri"}


def schedule(event, full):
    """One pilot sweep or four matched seed pairs per primary opponent and map."""
    if not 0 <= event < 90000:
        raise ValueError("Event index out of range")
    base = 1_000_000_000 + event * 10000
    families = (
        ("primary", terrain.TEST_MAPS, SIDES, 4 if full else 1),
        ("transfer", terrain.TRANSFER_MAPS, terrain.TRANSFER_SIDES, 1),
    )
    for j, (split, maps, sides, repeats) in enumerate(families):
        for repeat in range(repeats):
            for i, m in enumerate(maps):
                for k, side in enumerate(sides):
                    seed = base + j * 5000 + repeat * 500 + i * 10 + k
                    for swap in (False, True):
                        yield dict(
                            id=f"{seed}-{int(swap)}",
                            seed=seed,
                            swap=swap,
                            map=m,
                            split=split,
                            enemy="brutal-" + NAMES[side],
                            enemy_side=side,
                        )


def summary(games, records, full):
    valid = [r for r in records.values() if not r["fault"] and r["verified"]]
    status = None
    if len(records) == len(games):
        status = full and len(games) == 96 and len(valid) == 96 and all(g["score"] == 1 for g in valid)

    def by(key):
        return {
            name: _stats([g for g in games if g[key] == name], records)
            for name in dict.fromkeys(g[key] for g in games)
        }

    return dict(
        full=full,
        scheduled=len(games),
        completed=len(records),
        perfect=status,
        overall=_stats(games, records),
        by_split=by("split"),
        by_map=by("map"),
        by_opponent=by("enemy"),
    )


def policy(exe, model, book):
    p = player(model, name="Iraq")
    p["exe"] = exe.resolve()
    p["args"] += ["--book", str(book.resolve())]
    return p


def assess(out, model, book, exe, workers, event, full):
    terrain.register()
    out = out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    games = list(schedule(event, full))
    inputs = [
        model,
        book,
        exe,
        arena.HOST,
        arena.RUNNER,
        arena.RUNNER.with_suffix(".dll"),
        Path(terrain.__file__),
        Path(arena.__file__),
        Path(__file__),
        *sorted(x for x in arena.GAME.iterdir() if x.is_file()),
    ]
    plan = dict(
        model=str(model),
        book=str(book),
        exe=str(exe),
        games=games,
        frames=arena.FRAME_LIMIT,
        full=full,
        event=event,
        sha256={str(p.resolve()): digest(p) for p in inputs},
    )
    planfile = out / "plan.json"
    if planfile.exists():
        if json.loads(planfile.read_text()) != plan:
            raise ValueError("Frozen challenge inputs changed")
    else:
        if (out / "records").exists():
            raise ValueError("Missing plan for existing records")
        write(planfile, plan)
    saved = out / "records"
    saved.mkdir(exist_ok=True)
    rows = {}
    for g in games:
        path = saved / (g["id"] + ".json")
        if not path.exists():
            continue
        r = json.loads(path.read_text())
        if (
            any(r[key] != v for key, v in g.items())
            or r["fault"]
            or not r["verified"]
            or _evidence(out / r["folder"]) != r["evidence"]
        ):
            raise ValueError(f"Invalid replay record {path.name}")
        rows[g["id"]] = r
    stat = lambda: [(p.stat().st_size, p.stat().st_mtime_ns) for p in inputs]
    baseline = stat()

    def play(g):
        folder = Path("games") / g["id"] / uuid.uuid4().hex[:10]
        if stat() != baseline:
            raise ValueError("Input changed")
        r = arena.run(
            out / folder,
            policy(exe, model, book),
            player("native-brutal", g["enemy_side"]),
            g["map"],
            g["seed"],
            g["swap"],
            frames=plan["frames"],
            verify=True,
            timeout=1800,
        )
        if stat() != baseline:
            raise ValueError("Input changed")
        if r["fault"] or not r["verified"] or not r.get("nativeBrutalVerified"):
            write(out / folder / "failed.json", r)
            raise RuntimeError(f"Failed referee checks at {folder}")
        row = dict(g, folder=str(folder), evidence=_evidence(out / folder))
        for key in (
            "score",
            "verified",
            "fault",
            "status",
            "reason",
            "winner",
            "stateHash",
            "p1_seat",
            "frames_played",
            "wall_s",
        ):
            row[key] = r.get(key)
        write(saved / (g["id"] + ".json"), row)
        return row

    def publish():
        result = summary(games, rows, full)
        write(out / "summary.json", result)
        return result

    publish()
    with ThreadPoolExecutor(workers) as pool:
        pending = [pool.submit(play, g) for g in games if g["id"] not in rows]
        for f in as_completed(pending):
            r = f.result()
            rows[r["id"]] = r
            print(
                f"{len(rows)}/{len(games)}", r["map"], r["enemy"], int(r["swap"]), r["score"], flush=True
            )
            publish()
    return publish()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("model", type=Path)
    p.add_argument("--book", type=Path, default=Path("runs/books/first.book"))
    p.add_argument("--exe", type=Path, default=Path("runtime/expedition.exe"))
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--event", type=int, required=True)
    p.add_argument("--full", action="store_true")
    a = p.parse_args()
    print(assess(a.out, a.model, a.book, a.exe, a.workers, a.event, a.full)["overall"])
