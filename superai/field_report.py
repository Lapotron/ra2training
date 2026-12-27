"""Read-only comparison of stock-verified, matched controller experiments."""

import argparse
import json
import re
from collections import Counter
from statistics import mean

import arena
import field_replays
import field_trials as trial


def game_stats(folder, row):
    stats = trial.metrics(folder, row["score"], row["frames"])
    if stats != row["stats"]:
        raise ValueError(f"Changed game metrics {folder}")
    raw = arena._results(folder)
    buildings = raw["seenBuildingTypes"][0]
    moves = 0
    repeated = 0
    recent = {}
    for turn in trial.load(folder / field_replays.REPLAY)["ticks"]:
        for cmd in turn["commands"]:
            if cmd["owner"] != 0:
                continue
            move = cmd["payload"].get("Move")
            if not move:
                continue
            moves += 1
            step = turn["tick"]
            key = (move["entity_id"], move["target_rx"], move["target_ry"])
            repeated += recent.get(key, -100) == step - 16
            recent[key] = step
    return dict(
        stats,
        lab="NATECH" in buildings,
        moves=moves,
        repeats=repeated,
        captures=raw["ordersByKind"][0].get("capture", 0),
        score=row["score"],
        frames=row["frames"],
        game=row["game"],
    )


def records(run):
    key = re.fullmatch(field_replays.PANEL, run)
    if not key:
        raise ValueError("Bad trial name")
    panel, event, _ = key.groups()
    root = trial.ROOT / run
    plan, summary = field_replays._plan(root, panel, int(event))
    if not summary:
        raise ValueError("No complete comparison yet")
    for i, game in enumerate(plan["games"]):
        folder = root / trial.label(game)
        row = field_replays._admit(folder, plan, summary, i)
        yield game_stats(folder, row)


def summarize(rows):
    counts = Counter(x["score"] for x in rows)
    result = dict(games=len(rows), wins=counts[1], draws=counts[0.5], losses=counts[0])
    for key in ("lab", "moves", "repeats", "captures", "income_loss"):
        result[key] = sum(x[key] for x in rows)
    for key in ("low_cash", "low_multi", "floating", "peak_armor", "miners", "armor"):
        values = [x[key] for x in rows if x[key] is not None]
        result[key] = round(mean(values), 4) if values else None
        if len(values) < len(rows):
            result[key + "_n"] = len(values)
    return result


def compare(names):
    games = {key: list(records(key)) for key in names}
    matched = games[names[0]]
    report = {}
    for name, rows in games.items():
        if any(a["game"] != b["game"] for a, b in zip(matched, rows, strict=True)):
            raise ValueError("Mixed fixtures")
        results = dict(total=summarize(rows))
        for group in sorted({x["game"]["map"] for x in rows}):
            results[group] = summarize([x for x in rows if x["game"]["map"] == group])
        results["gained"] = sum(
            x["score"] > y["score"] for x, y in zip(rows, matched, strict=True)
        )
        results["lost"] = sum(
            x["score"] < y["score"] for x, y in zip(rows, matched, strict=True)
        )
        report[name] = results
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("names", nargs="+")
    parser.add_argument("--all-maps", action="store_true")
    args = parser.parse_args()
    results = compare(args.names)
    if not args.all_maps:
        results = {name: group["total"] for name, group in results.items()}
    print(json.dumps(results, indent=2))
