"""Read-only, own-seat production audit for committed Ice rounds or one trial directory."""

import argparse
import json
from pathlib import Path
from statistics import median

import numpy as np

import arena
import benchmark
from duel import digest
import gpu_replay
import ice_runner
import learn_v2
import terrain_pool

CHECKS = (4800, 8000, 12000)
TYPES = ("NARADR", "NATECH", "NANRCT", "NAIRON", "NAMISL", "NAINDP", "APOC", "ZEP", "V3", "DESO")
# Indices in the production action mask.
OPTIONS = {"refinery": 2, "factory": 4, "radar": 5, "lab": 6, "advanced": 7,
           "miner": 9, "tank": 10, "APOC": 12, "siege": 13}


def inspect(ep, end):
    """Use complete count fields, never the truncated entity list or opponent state."""
    x, frame = ep["x"], ep["frame"]
    if frame[-1] > end or not np.allclose(x[:, 0] * 30000, frame, atol=.01, rtol=0):
        raise ValueError("inconsistent observation clock")
    # The V2 observation extends the fixed V1 input.
    # Recover counts using each field's original normalization.
    extra = x[:, 4640:]
    series = dict(credits=np.rint(x[:, 1] * 5000), miners=np.rint(x[:, 8] * 10),
                  refineries=np.rint(extra[:, 12] * 3), radar=extra[:, 13],
                  lab=x[:, 15], armor=np.rint(x[:, 13] * 10))
    snapshots = {}
    for point in CHECKS:
        i = int(np.searchsorted(frame, point))
        if i < len(frame) and frame[i] < point + 128:
            snapshots[point] = {key: int(v[i]) for key, v in series.items()}
    peaks = {k: int(v.max()) for k, v in series.items() if k != "credits"}
    miners = series["miners"]
    # Exclude losses during the final minute.
    dropped = (np.maximum.accumulate(miners) >= 3) & (miners <= 1) & (frame < end - 2700)
    flags = dict(
        radar=peaks["radar"] > 0, lab=peaks["lab"] > 0,
        five_miners=peaks["miners"] >= 5, three_refineries=peaks["refineries"] >= 3,
        fell_to_one_or_zero=bool(dropped.any()), lost_all_miners=bool((dropped & (miners == 0)).any()),
        fell_with_refinery=bool((dropped & (series["refineries"] > 0)).any()),
    )
    first = {}
    for name in ("miners", "refineries", "radar", "lab"):
        indices = np.flatnonzero(series[name] > 0)
        if len(indices):
            first[name] = int(frame[indices[0]])
    mask, a = ep["mask"], ep["a"]
    choice = mask[:, :8].sum(1) > 1
    idle = mask[:, 0] & ~choice
    steps = dict(recorded=len(frame), building_choice=int(choice.sum()),
                 forced_no_build=int(idle.sum()), forced_build=int((~idle & ~choice).sum()),
                 queue_busy_no_build=int((idle & (extra[:, 32] > 0)).sum()),
                 free_lane_no_build=int((idle & (extra[:, 32] == 0)).sum()))
    options = {}
    for label, k in OPTIONS.items():
        h, action = divmod(k, 8)
        available = mask[:, k]
        multiple = mask[:, h*8:h*8+8].sum(1) > 1
        chosen = a[:, h] == action
        options[label] = dict(offered=int(available.sum()), optional=int((available & multiple).sum()),
                              selected=int(chosen.sum()), issued=int((chosen & ep["effective"][:, h]).sum()))
    return dict(snapshots=snapshots, peak=peaks, flag=flags, first=first, steps=steps,
                options=options, low_cash=float(np.mean(series["credits"] < 200)))


def read_game(folder, trial=False):
    row = ice_runner.load(folder / "result.json")
    if (row.get("verified") is not True or row.get("fault") or row.get("faults")
            or row.get("score") not in (0, .5, 1) or not isinstance(row.get("swap"), bool)
            or not isinstance(row.get("enemy"), str) or not isinstance(row.get("seed"), int)
            or not 20_000_000 <= row["seed"] < 52_000_000
            or row.get("split", "train") not in ("train", "trial", "demo")):
        raise ValueError(f"invalid training or trial record in {folder}")
    data = folder / "steps.dat"
    if row.get("trajectory") and digest(data) != row["trajectory"]:
        raise ValueError("changed trajectory")
    if not trial and (row.get("role") != "training" or row["split"] != "train"):
        raise ValueError("only completed training rounds are eligible")
    room = row.get("map")
    owned = None
    brutal = row["enemy"].startswith("brutal-") or row["enemy"] == "native-brutal"
    if row.get("evidence"):
        if row["evidence"] != benchmark._evidence(folder):
            raise ValueError("replay evidence changed")
        raw = arena._results(folder)
        seat, = [k for k, v in raw["bots"].items() if v == "Iraq"]
        own = int(seat[1:]) - 1
        if (row["seed"] != raw["seed"] or raw["stateHash"] != row["stateHash"]
                or (brutal and not raw.get("nativeBrutalVerified"))):
            raise ValueError("invalid trial match")
        name = ice_runner.load(folder / "duel.json")["map"]
        matches = [m for m in terrain_pool.TRAIN_MAPS if arena.MAPS[m][0] == name
                   and arena.MAPS[m][1][int(row["swap"])] == raw["waypoints"][seat]]
        if len(matches) != 1 or (room and room != matches[0]):
            raise ValueError("map or starting point mismatch")
        room = matches[0]
        owned = set(raw["seenBuildingTypes"][own]) | set(raw["seenUnitTypes"][own])
    if room not in terrain_pool.TRAIN_MAPS:
        raise ValueError("unknown or held-out map")
    ep = learn_v2.read(data, row["score"])
    stats = inspect(ep, row["frames_played"])
    return dict(stats, room=room, seat=int(row["swap"]), brutal=brutal, owned=owned,
                seed=row["seed"], score=row["score"])


def _med(values):
    data = list(values)
    return median(data) if data else None


def summary(games):
    ref = games[0]
    samples = {point: [g["snapshots"][point] for g in games if point in g["snapshots"]]
               for point in CHECKS}
    return dict(
        games=len(games), wins=sum(g["score"] == 1 for g in games),
        medians={point: dict(games=len(frames), **{
            k: _med(t[k] for t in frames) for k in ("miners", "refineries", "credits", "armor", "radar", "lab")
        }) for point, frames in samples.items()},
        median_peak={k: _med(g["peak"][k] for g in games) for k in ref["peak"]},
        median_first_frame={k: _med(g["first"][k] for g in games if k in g["first"])
                            for k in ("miners", "refineries", "radar", "lab")},
        games_observed={k: sum(g["flag"][k] for g in games) for k in ref["flag"]},
        arena_ownership_games=sum(g["owned"] is not None for g in games),
        owned={k: sum(k in g["owned"] for g in games if g["owned"] is not None) for k in TYPES},
        median_decision_fraction_under_200=_med(g["low_cash"] for g in games),
        steps={k: sum(g["steps"][k] for g in games) for k in ref["steps"]},
        actions={label: {k: sum(g["options"][label][k] for g in games)
                         for k in ref["options"][label]} for label in OPTIONS},
    )


def report(trial=None, through=None):
    terrain_pool.register()
    if trial:
        if through is not None:
            raise ValueError("round limits apply only to training")
        root = Path(trial)
        paths = [root] if (root / "result.json").exists() else sorted(p.parent for p in root.glob("*/result.json"))
    else:
        state, _, rows = gpu_replay.scan(ice_runner.OUT, 1_000_000)
        latest = state["progress"]["round"]
        through = latest if through is None else through
        if not 1 <= through <= latest:
            raise ValueError("requested round not committed")
        paths = [r["path"].parent for r in rows if 1 <= r["round"] <= through]
    if not paths:
        raise ValueError("no completed games")
    games = [read_game(p, bool(trial)) for p in paths]
    if len({(g["seed"], g["seat"]) for g in games}) != len(games):
        raise ValueError("duplicate game")
    groups = {}
    for g in games:
        if g["room"] == "ice":
            key = "ice_brutal" if g["brutal"] else "ice_other"
            groups.setdefault(key + "_start_" + ("6" if g["seat"] else "0"), []).append(g)
        else:
            key = "ice_north" if g["room"] == "ice-north" else "other_maps"
        groups.setdefault(key, []).append(g)
    return dict(
        source=str(trial) if trial else "committed v2 training", through=through, games=len(games),
        notes=[
            "Early snapshots use the first recorded observation at or within 127 frames after the requested frame.",
            "First frames and peaks are sampled. Arena ownership uses only own-seat seen types across all views.",
            "Masks are controller offers. Issued orders can fail. Forced actions between decisions can be absent.",
            "Miner declines start after reaching three miners and exclude the final 2700 frames.",
            "Miner counts do not reveal harvest activity. Low credits are measured per recorded decision.",
        ],
        groups={k: summary(v) for k, v in groups.items()},
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trial", type=Path)
    parser.add_argument("--through", type=int, help="last committed v2 round to include")
    print(json.dumps(report(**vars(parser.parse_args())), indent=2, allow_nan=False))
