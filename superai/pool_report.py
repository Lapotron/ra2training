"""Compare completed Ice campaign training batches using small local receipts only.

Usage: python pool_report.py [--through 56] [--json]
"""

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import re


CAMPAIGN = Path(__file__).resolve().parent / "runs" / "campaign"
NOTES = [
    "FPS uses all game frames divided by summed collection seconds. Learning and evaluation are excluded.",
    "Mean concurrency is summed Arena game wall time divided by collection seconds. Occupancy uses configured worker capacity.",
    "Game wall time includes launch and shutdown. Waiting, later verification and other workloads may also consume slots.",
    "The final quarter and drain use approximate game intervals from duel.json timestamps and recorded wall seconds.",
    "Drain starts when the last game starts and ends when the last game finishes. Completed frames are credited at game end.",
    "Legacy v52-54 used 8 workers. Later counts come from checkpoint metrics. Individual worker IDs and CPU usage are unavailable.",
    "Busy FPS divides frames by summed game wall time. Batch size, opponent mix, match length and unrelated load can affect rates.",
]


def load(path, limit=65536):
    if path.resolve(strict=True) != path or not path.is_file() or not 0 < path.stat().st_size <= limit:
        raise ValueError(f"Unexpected campaign artifact {path.name}")
    with path.open("rb") as stream:
        raw = stream.read(limit + 1)
    if len(raw) > limit:
        raise ValueError("Metadata exceeded the read limit")
    return json.loads(raw)


def seconds(value):
    if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
        raise ValueError("Invalid game or collection duration")
    return value


def game(root, version, index, row):
    folder = Path(row["out"])
    if (folder.parent != root / "games" or not re.fullmatch(f"{version:04d}-{index:02d}-[0-9a-f]{{6}}", folder.name)
            or folder.resolve(strict=True) != folder):
        raise ValueError("Unexpected training fixture")
    receipt = load(folder / "result.json")
    if receipt != {k: v for k, v in row.items() if k != "army_progress"}:
        raise ValueError(f"Changed training receipt {folder.name}")
    result = folder / "match/results.jsonl"
    raw = load(result)
    frames = row["frames_played"]
    if (type(frames) is not int or not 0 < frames <= 60000 or row.get("error") or row.get("faults")
            or row["status"] not in ("finished", "timeout") or raw["status"] != row["status"]
            or raw["seed"] != row["seed"] or raw["stateHash"] != row["stateHash"]
            or raw["gameTimeFrames"] != frames or raw.get("faults") or raw.get("timingFault")):
        raise ValueError(f"Inconsistent Arena result {folder.name}")
    wall = seconds(row["wall_s"])
    # arena.run closes duel.json immediately before starting its wall timer.
    # The training receipt may be much later because sales need verification.
    config = folder / "duel.json"
    if load(config)["seed"] != row["seed"]:
        raise ValueError("Mismatched launch seed")
    start = config.stat().st_mtime_ns / 1e9
    end = start + wall
    plausible = abs(end - result.stat().st_mtime_ns / 1e9) < 2
    return dict(index=index, map=row["map"], frames=frames, wall_s=wall, start=start, end=end,
                plausible=plausible, sale=bool(row.get("sale_attempts")))


def window(games, start, end, workers):
    busy = sum(max(0, min(g["end"], end) - max(g["start"], start)) for g in games)
    done = [g for g in games if start < g["end"] <= end]
    return dict(seconds=end - start, game_s=busy, completed=len(done),
                completed_frames=sum(g["frames"] for g in done), capacity_s=(end - start) * workers)


def timeline(games, collect, workers):
    start = min(g["start"] for g in games)
    end = max(g["end"] for g in games)
    if (not all(g["plausible"] for g in games) or end - start > collect + 0.25
            or end <= start or any(g["end"] <= g["start"] for g in games)):
        return None
    # Metadata copied onto a different clock can fabricate overlaps. Allow
    # sub-second write/timer skew but suppress an impossible campaign trace.
    events = [(g["start"], 1) for g in games] + [(g["end"], -1) for g in games]
    active, previous, excess = 0, start, 0
    for timestamp, delta in sorted(events):
        excess += max(0, active - workers) * (timestamp - previous)
        active += delta
        previous = timestamp
    if excess > 0.25:
        return None
    step = (end - start) / 4
    cuts = [start, start + step, start + 2 * step, start + 3 * step, end]
    return {**{f"q{i+1}": window(games, cuts[i], cuts[i+1], workers) for i in range(4)},
            "drain": window(games, max(g["start"] for g in games), end, workers)}


def read_batch(root, metrics):
    version = metrics["version"]
    # Before v55 the training settings held the batch size, not the pool size.
    workers = metrics.get("workers", 8 if 52 <= version <= 54 else None)
    if type(workers) is not int or not 1 <= workers <= 256:
        raise ValueError(f"Unknown worker count for v{version}")
    data = load(root / f"v{version:04d}.json", 4 << 20)
    if (data["metrics"] != metrics or not 0 < len(data["games"]) <= 256
            or len(data["games"]) != metrics["episodes"]):
        raise ValueError(f"Incomplete or uncommitted batch v{version}")
    games = [game(root, version, i, row) for i, row in enumerate(data["games"])]
    collect = seconds(metrics["collect_s"])
    busy = sum(g["wall_s"] for g in games)
    if busy > workers * collect + 0.25 or any(g["wall_s"] > collect + 0.25 for g in games):
        raise ValueError(f"Impossible collection interval for v{version}")
    return dict(version=version, workers=workers, collect_s=collect, game_s=busy,
                frames=sum(g["frames"] for g in games), games=games,
                windows=timeline(games, collect, workers))


def summarize(batches):
    workers, = {b["workers"] for b in batches}
    games = [g for b in batches for g in b["games"]]
    collect = sum(b["collect_s"] for b in batches)
    busy = sum(b["game_s"] for b in batches)
    frames = sum(b["frames"] for b in batches)
    windows = None
    if all(b["windows"] for b in batches):
        windows = {}
        for name, example in batches[0]["windows"].items():
            w = {k: sum(b["windows"][name][k] for b in batches) for k in example}
            windows[name] = dict(w, occupancy=w["game_s"] / w["capacity_s"])
    by_map = {}
    for name in sorted({g["map"] for g in games}):
        group = [g for g in games if g["map"] == name]
        total = sum(g["frames"] for g in group)
        wall = sum(g["wall_s"] for g in group)
        by_map[name] = dict(games=len(group), frames=total, game_s=wall, fps_per_busy_game=total / wall)
    return dict(versions=[b["version"] for b in batches], workers=workers, games=len(games),
                sale_games=sum(g["sale"] for g in games), frames=frames, collect_s=collect, game_s=busy,
                fps=frames / collect, fps_per_busy_game=frames / busy, mean_concurrency=busy / collect,
                occupancy=busy / (workers * collect), windows=windows, by_map=by_map)


def report(root=CAMPAIGN, through=None):
    root = root.resolve(strict=True)
    state = load(root / "state.json", 4 << 20)
    last = state["version"] if through is None else min(through, state["version"])
    if last < 52:
        raise ValueError("No committed v52 or later batch in range")
    history = {m["version"]: m for m in state["history"]}
    batches = []
    groups = defaultdict(list)
    for version in range(52, last + 1):
        batch = read_batch(root, history[version])
        batches.append(summarize([batch]))
        groups[(version >= 55, batch["workers"])].append(batch)
    totals = [summarize(group) for group in groups.values()]
    baseline = next((row for row in totals if row["versions"] == [52, 53, 54] and row["workers"] == 8), None)
    if baseline:
        for row in totals:
            if row["versions"][0] >= 55:
                row["fps_change_fraction"] = row["fps"] / baseline["fps"] - 1
    return dict(through=last, batches=batches, groups=totals, notes=NOTES)


def format_table(data):
    lines = ["Versions    Pool Games    Frames  Collect s     FPS   Busy FPS  Mean jobs   Occup.  Last 25%   Drain s  Drain use"]
    for group in (data["batches"], data["groups"]):
        for row in group:
            v, w = row["versions"], row["windows"]
            label = f"v{v[0]}" if len(v) == 1 else f"v{v[0]}-{v[-1]}" if len(v) == v[-1] - v[0] + 1 else f"{len(v)} batches"
            tail = (f"{w['q4']['occupancy']:8.1%} {w['drain']['seconds']:9.1f} {w['drain']['occupancy']:9.1%}"
                    if w else "  timing unavailable")
            lines.append(f"{label:<11} {row['workers']:4} {row['games']:5} {row['frames']:9,} {row['collect_s']:10.2f}"
                         f" {row['fps']:7,.0f} {row['fps_per_busy_game']:10,.1f} {row['mean_concurrency']:10.2f}"
                         f" {row['occupancy']:8.1%}  {tail}")
        lines.append("")
    for group in data["groups"]:
        if "fps_change_fraction" in group:
            lines.append(f"{group['workers']} workers vs v52-54, collection FPS {group['fps_change_fraction']:+.1%}")
    return "\n".join(lines + [""] + data["notes"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--through", type=int, help="Last committed training batch to include")
    parser.add_argument("--json", action="store_true", help="Include map totals and completion counts by quarter")
    args = parser.parse_args()
    result = report(through=args.through)
    print(json.dumps(result, indent=2, allow_nan=False) if args.json else format_table(result))
