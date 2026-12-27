"""Frozen, mirrored skirmishes for local controller research only."""

import argparse
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import arena
import benchmark
import match_slots
import sim_host
import terrain_pool
from duel import RUNS, digest, player, read_steps, write

ROOT = RUNS / "field-trials"
MODEL = RUNS / "campaign/v0024.bin"
BOOK = MODEL.with_suffix(".book")
OPEN = "ice-diagonal"
NATIONS = {0: "america", 2: "france", 5: "libya", 6: "iraq", 9: "yuri"}


def load(path):
    return json.loads(path.read_bytes())


def _limit(plan):
    # Plans frozen before the shorter game limit had no explicit limit field.
    limit = plan.get("limit", arena.UNVERSIONED_LIMIT)
    if type(limit) is not int or limit not in (arena.FRAME_LIMIT, arena.LEGACY_LIMIT):
        raise ValueError("Unexpected field trial frame limit")
    return limit


def register():
    terrain_pool.register()
    arena.MAPS[OPEN] = ("XMP32S8.MAP", (1, 3), (100, 100))


def schedule(event, panel):
    if not 0 <= event <= 99 or panel not in ("screen", "confirm", "practice"):
        raise ValueError("Invalid field event")
    if panel == "practice":
        maps = [("ice", k) for k in (0, 6, 9)] + [("ice-north", 6)]
    elif panel == "screen":
        maps = [("ice", k) for k in (0, 6, 9)] + [
            (OPEN, 9),
            ("egypt", 5),
            ("urban", 2),
            ("dune", 6),
            ("hail-mary", 0),
        ]
    else:
        maps = [
            (m, k)
            for m, pool in (
                ("ice", (0, 6, 9)),
                (OPEN, (0, 6, 9)),
                ("egypt", (5,)),
                ("patrol", (2,)),
                ("urban", (9,)),
                ("hail-mary", (9,)),
                ("dune", (0,)),
            )
            for k in pool
        ]
    base = (
        830_000_000
        + ("practice", "screen", "confirm").index(panel) * 1_000_000
        + event * 100
    )
    return [
        dict(map=m, side=side, swap=swap, seed=base + i)
        for i, (m, side) in enumerate(maps)
        for swap in (False, True)
    ]


def label(g):
    return f"{g['seed']}-{int(g['swap'])}"


def metrics(folder, score, frames):
    import numpy as np

    x = read_steps(folder / "steps.dat", score)["x"]
    clock = np.rint(x[:, 0] * 30000).astype(int)
    if clock[-1] > frames or clock[0] or (np.diff(clock) != 128).any():
        raise ValueError("Unexpected decision timing")
    cash, mines = np.rint(x[:, 1] * 5000), np.rint(x[:, 8] * 10)
    armor = np.rint(x[:, 13] * 10)
    active = (clock >= 3600) & (clock <= frames - 2700)

    def frac(mask):
        return float(mask[active].mean()) if active.any() else None

    near = int(np.searchsorted(clock, 12000))
    return dict(
        steps=len(x),
        low_cash=frac(cash < 200),
        low_multi=frac((cash < 200) & (x[:, 4] >= 0.5)),
        floating=frac(cash > 3000),
        peak_armor=int(armor.max()),
        miners=int(mines[near]) if near < len(x) else None,
        armor=int(armor[near]) if near < len(x) else None,
        income_loss=bool(
            ((mines <= 1) & (np.maximum.accumulate(mines) >= 3) & active).any()
        ),
    )


def setup(g, folder, actor, book):
    p = player(MODEL, 6, name="Iraq", rollout=folder / "steps.dat")
    p["exe"] = actor
    p["args"] += ["--book", str(book), "--choice", str(folder / "choice.txt")]
    if (actor.parent / "field.json").exists():
        p["args"] += ["--field-log", str(folder / "economy.csv")]
    return p, player("native-brutal", g["side"])


def validate(folder, record, plan, g):
    register()
    exe = Path(plan["actor"])
    limit = _limit(plan)
    cfg, seat = arena._config(
        *setup(g, folder, exe, Path(plan["book"])),
        g["map"],
        g["seed"],
        g["swap"],
        limit,
    )
    raw = arena._results(folder)
    if (
        not record["verified"]
        or record["game"] != g
        or record["evidence"] != benchmark._evidence(folder)
        or record["trajectory"] != digest(folder / "steps.dat")
        or raw.get("faults")
        or raw.get("timingFault")
        or not raw["nativeBrutalVerified"]
        or raw["seed"] != g["seed"]
        or raw["stateHash"] != record["stateHash"]
        or raw["gameTimeFrames"] != record["frames"]
        or type(record["frames"]) is not int
        or not 0 < record["frames"] <= limit
        or load(folder / "match/engine/round-1.json")["maxFrames"] != limit
        or not (
            raw["status"] == "finished"
            or raw["status"] == "timeout"
            and raw["winner"] is None
            and raw["reason"] == "maxFrames reached"
            and record["frames"] == limit
        )
        or record["score"]
        != (0.5 if raw["winner"] is None else float(raw["winner"] == seat))
        or load(folder / "duel.json") != cfg
        or record["choice"] != (folder / "choice.txt").read_text().strip()
        or plan["files"][str(exe)]
        != load(folder / "match/manifest.json")["bots"]["Iraq"]["sha256"]
        or not (folder / "verify.log")
        .read_text()
        .strip()
        .endswith(f" final_tick={record['frames']} hash={record['stateHash']}")
    ):
        raise ValueError(f"Inconsistent match {folder}")
    return record


def run(actor, name, panel="screen", event=0, workers=8, book=BOOK):
    register()
    if not re.fullmatch("[a-z0-9-]{1,32}", name):
        raise ValueError("Invalid label")
    root = ROOT / f"{panel}-{event}-{name}"
    root.mkdir(parents=True, exist_ok=True)
    settings = sim_host.settings()
    games = schedule(event, panel)
    paths = [
        actor,
        book,
        MODEL,
        arena.HOST,
        arena.RUNNER,
        arena.RUNNER.with_suffix(".dll"),
        arena.RUNTIME / "archives.json",
    ]
    files = {str(path): digest(path) for path in paths}
    frozen = load(MODEL.with_suffix(".json"))["metrics"]
    if frozen["sha256"] != digest(MODEL) or (
        book == BOOK and frozen["book_sha256"] != digest(book)
    ):
        raise ValueError("Frozen model changed")
    plan = dict(
        actor=str(actor),
        book=str(book),
        event=event,
        panel=panel,
        games=games,
        files=files,
        limit=arena.FRAME_LIMIT,
    )
    if (root / "plan.json").exists():
        saved = load(root / "plan.json")
        limit = _limit(saved)
        if dict(saved, limit=limit) != dict(plan, limit=limit):
            raise ValueError("Different test already exists")
        plan = saved
    else:
        write(root / "plan.json", plan)
    limit = _limit(plan)

    def game(g):
        folder = root / label(g)
        result = folder / "receipt.json"
        if result.exists():
            return validate(folder, load(result), plan, g)
        if limit != arena.FRAME_LIMIT:
            raise ValueError("Use a new field trial label for the current frame limit")
        if folder.exists():
            raise ValueError(f"Incomplete match must be preserved {folder}")
        with match_slots.slot() as i:
            engine = sim_host.runner_for(settings, i, False)
            start = time.perf_counter()
            r = engine.run(
                folder,
                *setup(g, folder, actor, book),
                g["map"],
                g["seed"],
                g["swap"],
                frames=limit,
                profile=True,
                verify=True,
                timeout=1200,
            )
            wall = time.perf_counter() - start
        if r["fault"] or not r["verified"] or not r.get("nativeBrutalVerified"):
            raise ValueError(f"Match failed {folder} {r.get('error')}")
        pipeline = load(folder / "match/pipeline-1.json")
        row = dict(
            game=g,
            verified=True,
            score=r["score"],
            frames=r["frames_played"],
            stateHash=r["stateHash"],
            evidence=benchmark._evidence(folder),
            trajectory=digest(folder / "steps.dat"),
            wall_s=wall,
            choice=(folder / "choice.txt").read_text().strip(),
            play_s=pipeline["wallMs"] / 1000,
            stats=metrics(folder, r["score"], r["frames_played"]),
        )
        validate(folder, row, plan, g)
        write(result, row)
        print(
            label(g),
            g["map"],
            g["side"],
            row["score"],
            row["frames"],
            round(wall, 1),
            flush=True,
        )
        return row

    with ThreadPoolExecutor(workers) as pool:
        results = list(pool.map(game, games))
    if any(digest(p) != files[str(p)] for p in paths):
        raise ValueError("Changed test files")
    summary = dict(plan=digest(root / "plan.json"), games=results)
    if (root / "summary.json").exists():
        if load(root / "summary.json") != summary:
            raise ValueError("Published field trial results differ")
    else:
        write(root / "summary.json", summary)
    print(
        "verified",
        len(results),
        "wins",
        sum(r["score"] == 1 for r in results),
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("actor", type=Path)
    p.add_argument("name")
    p.add_argument(
        "--panel", default="screen", choices=["screen", "confirm", "practice"]
    )
    p.add_argument("--book", type=Path, default=BOOK)
    p.add_argument("--event", type=int, default=0)
    p.add_argument("--workers", type=int, default=8, choices=range(1, 9))
    args = p.parse_args()
    run(
        args.actor.resolve(strict=True),
        args.name,
        args.panel,
        args.event,
        args.workers,
        args.book.resolve(strict=True),
    )
