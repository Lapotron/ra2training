"""Mirrored, replay-verified 1v1 evaluation on reserved seeds.

python benchmark.py --model runs/best.bin --baseline 0 --workers 2 --out runs/eval
Repeat with the same settings and output directory to resume after interruption.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import random
import sys
import tempfile
from threading import Event
import uuid

if __package__:
    from . import arena
else:
    import arena


MAP_NAMES = ("dune", "ice", "hail-mary")
PRIMARY = {"brutal-america": 0, "brutal-iraq": 6, "brutal-yuri": 9, "baseline": 6}
SPARRING = {"ares": 6, "vanguard": 6}


def schedule(quick, sparring):
    # Different seed ranges keep smoke tests out of the final evaluation.
    base = 910_000_000 if quick else 900_000_000
    enemies = PRIMARY | (SPARRING if sparring else {})
    for repeat in range(1 if quick else 4):
        for map_id, name in enumerate(MAP_NAMES[:1] if quick else MAP_NAMES):
            for enemy_id, (enemy, side) in enumerate(enemies.items()):
                seed = base + 100 * map_id + 10 * enemy_id + repeat
                for swap in (False, True):
                    yield dict(
                        id=f"{seed}-{int(swap)}",
                        map=name,
                        seed=seed,
                        swap=swap,
                        enemy=enemy,
                        enemy_side=side,
                    )


def _sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _save(path, data):
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, allow_nan=False)
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(path)


def _load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _sparring_files(out, maps):
    """Use RA Arena's documented Rust bot command lines and retail maps."""
    ini = arena.RUNTIME / "ini"
    if not ini.is_dir():
        ini = arena.ARENA / "ini"
    files = {"rules": ini / "rulesmd.ini", "art": ini / "artmd.ini"}
    for name in SPARRING:
        target = arena.ARENA / "runtime" / name / "target"
        exe = f"{name}-bot.exe"
        folder = "release" if (target / "release" / exe).is_file() else "fast"
        files[name] = target / folder / exe
    for path in files.values():
        if not path.is_file():
            raise FileNotFoundError(
                f"--sparring requires {path}, see RA Arena docs/sparring-deployment.md"
            )
    folder = out / "maps"
    folder.mkdir(exist_ok=True)
    for name in sorted(maps):
        filename = arena.MAPS[name][0]
        path = folder / filename
        if not path.is_file():
            with tempfile.TemporaryDirectory(dir=folder) as staging:
                dest = Path(staging) / filename
                command = [
                    arena.HOST,
                    "retail-map",
                    "--name",
                    filename,
                    "--ra2-dir",
                    arena.GAME,
                    "--out",
                    dest,
                ]
                if arena._execute(command, folder / f"{name}.log", 120):
                    raise RuntimeError(f"Could not prepare Vanguard map {filename}")
                dest.replace(path)
        files[name] = path
    return files


def _opponent(game, baseline, files):
    name = game["enemy"]
    if name.startswith("brutal-"):
        return dict(bot="native-brutal", side=game["enemy_side"])
    if name == "baseline":
        return dict(bot="baseline", side=game["enemy_side"], args=["--style", str(baseline)])
    rules, art = files["rules"], files["art"]
    args = (
        ["--rules", rules, "--art", art, "--match-info"]
        if name == "ares"
        else [rules, art, files[game["map"]], "0", str(game["seed"])]
    )
    return dict(bot=name, side=game["enemy_side"], exe=files[name], args=args)


@lru_cache(maxsize=512)
def _bootstrap(pairs):
    """Resample whole two-start pairs, keeping both outcomes together."""
    if len(pairs) < 2:
        return None
    rng = random.Random(713533)
    n = len(pairs)
    sampled = sorted(sum(rng.choices(pairs, k=n)) / n for _ in range(5000))
    return [sampled[125], sampled[4874]]


def _stats(games, records):
    completed = [records[g["id"]] for g in games if g["id"] in records]
    valid = [r for r in completed if r["verified"] and not r["fault"]]
    scores = [r["score"] for r in valid]
    paired = {}
    for r in valid:
        paired.setdefault(r["seed"], {})[r["swap"]] = r["score"]
    means = sorted((v[True] + v[False]) / 2 for v in paired.values() if len(v) == 2)
    return dict(
        scheduled=len(games),
        completed=len(completed),
        verified=len(valid),
        faults=len(completed) - len(valid),
        wins=scores.count(1),
        draws=scores.count(0.5),
        losses=scores.count(0),
        frame_limits=sum(r["status"] == "timeout" for r in valid),
        win_rate=scores.count(1) / len(valid) if valid else None,
        score=sum(scores) / len(valid) if valid else None,
        pairs=len(means),
        paired_score=sum(means) / len(means) if means else None,
        paired_score_ci95=_bootstrap(tuple(means)),
    )


def summarize(games, records, quick):
    main = [g for g in games if g["enemy"] in PRIMARY]
    primary = _stats(main, records)
    groups = {
        name: _stats([g for g in games if g["enemy"] == name], records)
        for name in dict.fromkeys(g["enemy"] for g in games)
    }
    target = None
    if not quick and primary["verified"] == 96:
        target = (
            all(groups[name]["win_rate"] > 0.5 for name in PRIMARY if name.startswith("brutal-"))
            and groups["baseline"]["score"] > 0.5
        )
    return dict(
        quick=quick,
        scheduled=len(games),
        completed=len(records),
        primary=primary,
        by_opponent=groups,
        target_met=target,
        faults={k: v for k, v in records.items() if v["fault"]},
    )


def _evidence(folder):
    return {
        name: _sha(folder / name)
        for name in (
            "duel.json",
            "match/results.jsonl",
            "match/manifest.json",
            "match/engine/round-1.json",
            "match/replays/round-1.json",
            "verify.log",
        )
    }


def evaluate(args):
    out = args.out
    games = list(schedule(args.quick, args.sparring))
    support = _sparring_files(out, {g["map"] for g in games}) if args.sparring else {}
    candidate = dict(bot="candidate", side=args.side, args=["--style", str(args.baseline)])
    inputs = [
        arena.PLAYER,
        arena.HOST,
        arena.RUNNER,
        arena.RUNNER.with_suffix(".dll"),
        Path(arena.__file__),
        Path(__file__),
        *support.values(),
        *sorted(p for p in arena.GAME.iterdir() if p.is_file()),
    ]
    if args.model != "script":
        model = Path(args.model).resolve()
        inputs.append(model)
        candidate["args"] = ["--model", str(model)]

    def input_state():
        return [(s.st_size, s.st_mtime_ns) for s in map(Path.stat, inputs)]

    initial = input_state()
    plan = dict(
        version=1,
        candidate=candidate,
        baseline=args.baseline,
        quick=args.quick,
        sparring=args.sparring,
        frames=arena.FRAME_LIMIT,
        games=games,
        sha256={str(p.resolve()): _sha(p) for p in inputs},
    )
    pin = out / "plan.json"
    saved = out / "records"
    if pin.exists():
        if _load(pin) != plan:
            raise ValueError("Inputs or evaluation schedule changed. Choose a new --out.")
    else:
        if saved.exists() or (out / "games").exists():
            raise ValueError("Evaluation plan missing for existing games. Choose a new --out.")
        _save(pin, plan)
    saved.mkdir(exist_ok=True)
    records = {}
    for g in games:
        path = saved / (g["id"] + ".json")
        if not path.exists():
            continue
        row = _load(path)
        if any(row[k] != v for k, v in g.items()):
            raise ValueError(f"Wrong record for {g['id']}")
        if not row["fault"]:
            if not row["verified"] or row["evidence"] != _evidence(out / row["folder"]):
                raise ValueError(f"Unverified or changed replay evidence for {g['id']}")
        records[g["id"]] = row

    def publish():
        summary = summarize(games, records, args.quick)
        _save(out / "summary.json", summary)
        return summary

    cancel = Event()

    def play(game):
        if cancel.is_set():
            return
        if input_state() != initial:
            raise ValueError("Evaluation input changed during the run")
        # Interrupted attempts are left intact, never reused or counted.
        folder = Path("games") / game["id"] / uuid.uuid4().hex[:12]
        result = arena.run(
            out / folder,
            candidate,
            _opponent(game, args.baseline, support),
            game["map"],
            game["seed"],
            swap=game["swap"],
            verify=True,
            cancel=cancel,
        )
        if cancel.is_set():
            return
        if input_state() != initial:
            raise ValueError("Evaluation input changed during the run")
        row = {**game, "folder": str(folder)}
        for k in (
            "score",
            "verified",
            "fault",
            "status",
            "reason",
            "error",
            "faults",
            "winner",
            "stateHash",
            "p1_seat",
            "frames_played",
            "wall_s",
        ):
            row[k] = result.get(k)
        if not row["fault"]:
            row["evidence"] = _evidence(out / folder)
        _save(saved / (game["id"] + ".json"), row)
        return row

    summary = publish()
    pool = ThreadPoolExecutor(max_workers=args.workers)
    try:
        jobs = [pool.submit(play, g) for g in games if g["id"] not in records]
        for future in as_completed(jobs):
            row = future.result()
            records[row["id"]] = row
            summary = publish()
            verdict = (row["error"] or row["faults"] or row["reason"]) if row["fault"] else row["score"]
            print(
                f"{len(records)}/{len(games)} {row['map']} {row['enemy']} {row['id']} {verdict}",
                flush=True,
            )
    finally:
        cancel.set()
        pool.shutdown(wait=True, cancel_futures=True)
    return summary


def main():
    import msvcrt

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model", required=True, help="Model .bin or 'script' to run the frozen baseline"
    )
    parser.add_argument(
        "--baseline",
        type=int,
        required=True,
        choices=(0, 1, 2),
        help="Frozen script style (0 rush, 1 economy, 2 tech)",
    )
    parser.add_argument("--side", type=int, default=6, choices=(0, 6, 9), help="Candidate country")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--quick", action="store_true", help="One seed per opponent on Dune, both starts"
    )
    parser.add_argument("--sparring", action="store_true", help="Also test Ares and Vanguard separately")
    args = parser.parse_args()
    if args.workers <= 0:
        parser.error("--workers must be positive")
    args.out = args.out.resolve()
    args.out.mkdir(parents=True, exist_ok=True)
    # A Windows file lock is released automatically even after abnormal termination.
    with (args.out / "evaluation.lock").open("a+b") as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        summary = evaluate(args)
    print(json.dumps(summary, indent=2))
    return 2 if summary["faults"] else 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit("Interrupted. Repeat with the same arguments to resume.")
    except (ValueError, OSError) as exc:
        sys.exit(str(exc))
