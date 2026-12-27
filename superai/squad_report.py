"""Offline Ice squad audit. No game, bot, model, or verifier process is started.

Examples from superai:
    python squad_report.py --seeds 611890 611920 611779 611771 611781
    python squad_report.py runs/<experiment>/<fixture> [more folders...]

The only positions come from the player's own observation or optional tanks.csv.
One unit contributes one observation per sample. Rates are time-weighted, not
fractions of distinct tanks. Distances are Euclidean cell distances, not paths.
"""
import argparse
from collections import Counter
import csv
from itertools import groupby
import json
import math
from pathlib import Path
import struct


CAMPAIGN = Path(__file__).resolve().parent / "runs/campaign"
STRIDE = 4658 * 4
SUPPORT, CONTACT, AWAY = 6, 7, 16


def _read(path):
    return json.loads(path.read_bytes())


def _near(p, q, radius):
    return (p[0]-q[0])**2 + (p[1]-q[1])**2 <= radius**2


def _groups(tanks):
    """Return connected component sizes for each tank. Transitive links count."""
    sizes = [0] * len(tanks)
    unseen = set(range(len(tanks)))
    while unseen:
        group = [unseen.pop()]
        for i in group:
            joined = [j for j in unseen if _near(tanks[i], tanks[j], SUPPORT)]
            unseen.difference_update(joined)
            group.extend(joined)
        for i in group:
            sizes[i] = len(group)
    return sizes


def _observations(path, interval, frames, center):
    with path.open("rb") as stream:
        if stream.read(8) != b"RA2TRA01":
            raise ValueError("Expected a v1 player trajectory")
        expected = 0
        while raw := stream.read(STRIDE):
            if len(raw) != STRIDE:
                raise ValueError("Truncated player trajectory")
            x = struct.unpack_from("<544f", raw)
            frame = round(30000 * x[0])
            if frame != expected or frame > frames:
                raise ValueError("Nonconsecutive player observations")
            expected += interval

            def position(i):
                return tuple(round((1+x[i+1+k])*center[k]) for k in range(2))

            own = [i for i in range(32, 288, 8) if x[i] == 1]
            enemy = [i for i in range(288, 544, 8) if x[i] == -1]
            if frame == 0:
                if len(own) != 1 or any(x[36:40]):
                    raise ValueError("Expected one starting MCV")
                home = position(own[0])
            tanks = [position(i) for i in own if x[i+7] == 1]
            # Non-mining ground units and infantry, including unarmed support.
            ground = [position(i) for i in enemy if not any(x[i+4:i+7])]
            n = round(10*x[13])
            total = round(10*sum(x[17:22]))
            if n < len(tanks) or total < len(enemy):
                raise ValueError("Inconsistent observation counters")
            yield frame, home, n, tanks, ground, total == len(enemy)
        if not expected or expected < frames:
            raise ValueError("Missing final player observations")


def _count():
    return dict(observations=0, alone=0, split=0, grouped_3plus=0)


def _observe(result, group, roster):
    result["observations"] += 1
    result["alone"] += group == 1
    result["split"] += group == 1 and roster >= 2
    result["grouped_3plus"] += group >= 3


def formation(samples):
    """Group counts exclude samples with truncated tank positions."""
    result = dict(samples=0, with_tanks=0, complete_tanks=0, complete_foes=0, peak=0,
                  largest_group=0, first_tank=None, first_away=None, first_pair_away=None,
                  first_three_away=None, first_contact=None, farthest=None,
                  tanks=_count(), away=_count(), contact=_count())
    for frame, home, n, tanks, ground, complete in samples:
        result["samples"] += 1
        if not n:
            continue
        result["with_tanks"] += 1
        result["peak"] = max(n, result["peak"])
        if result["first_tank"] is None:
            result["first_tank"] = frame
        if len(tanks) != n:
            continue
        result["complete_tanks"] += 1
        result["complete_foes"] += complete
        sizes = _groups(tanks)
        result["largest_group"] = max(result["largest_group"], max(sizes))
        result["farthest"] = round(max(result["farthest"] or 0, *(math.dist(home, p) for p in tanks)), 2)
        forward = [p for p in tanks if math.dist(home, p) >= AWAY]
        size = max(_groups(forward), default=0)
        for threshold, key in enumerate(("first_away", "first_pair_away", "first_three_away"), 1):
            if size >= threshold and result[key] is None:
                result[key] = frame
        contacts = []
        for p, group in zip(tanks, sizes):
            _observe(result["tanks"], group, n)
            if math.dist(home, p) >= AWAY:
                _observe(result["away"], group, n)
            if any(_near(p, q, CONTACT) for q in ground):
                contacts.append(group)
                _observe(result["contact"], group, n)
        if contacts and result["first_contact"] is None:
            result["first_contact"] = dict(frame=frame, roster=n, near=len(contacts),
                                          largest_group=max(contacts), complete_foes=complete)
    return result


def _focus():
    return dict(first=None, ticks=0, orders=0, multi_ticks=0, shared_ticks=0,
                shared_orders=0, peak_same_target=0)


def _focus_tick(result, frame, targets):
    votes = Counter(targets)
    if not votes:
        return
    if result["first"] is None:
        result["first"] = frame
    total, largest = sum(votes.values()), max(votes.values())
    result["ticks"] += 1
    result["orders"] += total
    result["multi_ticks"] += total >= 2
    result["shared_ticks"] += largest >= 2
    result["shared_orders"] += sum(count for count in votes.values() if count >= 2)
    result["peak_same_target"] = max(result["peak_same_target"], largest)


def replay_orders(ticks):
    """Only own admitted Attack commands. No actor types can be inferred from IDs."""
    result = _focus()
    for tick in ticks:
        direct = {}
        for command in tick["commands"]:
            if command["owner"] != 0 or not isinstance(command["payload"], dict):
                continue
            attack = command["payload"].get("Attack")
            if attack:
                direct[attack["attacker_id"]] = attack["target_id"]
        _focus_tick(result, tick["tick"], direct.values())
    return result


def tank_orders(path):
    """Per-callback tank intents. Tick-local aliases are never linked across frames."""
    result = dict(callbacks=0, issued=_focus(), targeting=_focus(), directed=_count())
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        last = -1
        for frame, rows in groupby(csv.DictReader(stream), lambda r: int(r["frame"])):
            if frame <= last:
                raise ValueError("Out-of-order tank records")
            last = frame
            batch = list(rows)
            result["callbacks"] += 1
            tanks = [(int(row["x"]), int(row["y"])) for row in batch]
            direct, targeting = [], []
            for row, group in zip(batch, _groups(tanks)):
                target = row["target"].strip()
                if target in ("", "-1", "none", "null"):
                    continue
                if row["command"] == "attack":
                    direct.append(target)
                    targeting.append(target)
                    _observe(result["directed"], group, len(tanks))
                elif row["command"] == "continue" and row["current"] == target:
                    targeting.append(target)
            _focus_tick(result["issued"], frame, direct)
            _focus_tick(result["targeting"], frame, targeting)
    return result


def summarize(folder):
    """Read a completed native opponent fixture without starting a replay."""
    folder = Path(folder)
    duel = _read(folder / "duel.json")
    raw = _read(folder / "match/results.jsonl")
    cfg = _read(folder / "match/engine/round-1.json")
    seats = cfg["seats"]
    replay = _read(folder / "match/replays/round-1.json")
    frames = raw["gameTimeFrames"]
    starts = [s["startWaypoint"] for s in seats]
    if not (duel["map"] == cfg["map"] == replay["header"]["map_name"] == "XMP32S8.MAP"
            and duel["seed"] == cfg["seed"] == raw["seed"] == replay["header"]["seed"]
            and starts in ([0, 6], [6, 0]) and seats[0]["side"] == 6
            and raw["bots"] == {"p1":seats[0]["name"], "p2":"native-brutal"}
            and raw["nativeBrutalVerified"] and seats[1]["nativeAi"]
            and not raw["faults"] and not raw["timingFault"] and 0 < frames <= cfg["maxFrames"]
            and int(raw["stateHash"],16) == replay["ending"]["state_hash"]):
        raise ValueError("Expected a completed Iraq vs Brutal standard Ice recording")
    stride = 8 * cfg["intervalFrames"]
    summary = formation(_observations(folder / "steps.dat", stride, frames, duel["rally"]))
    result = dict(id=folder.name, seed=raw["seed"], opponent=seats[1]["side"], start=starts[0],
                  frames=frames, score={None:.5,"p1":1,"p2":0}[raw["winner"]], state_hash=raw["stateHash"],
                  interval_frames=stride, formation=summary, all_attackers=replay_orders(replay["ticks"]))
    if (folder / "tanks.csv").is_file():
        result["tank_orders"] = tank_orders(folder / "tanks.csv")
    return result


def committed(seeds, root=CAMPAIGN):
    """Select only finished campaign rounds and their recorded data folders."""
    found = {}
    for metric in reversed(_read(root / "state.json")["history"]):
        if metric["stage"] != "ppo":
            continue
        path = root / f"v{metric['version']:04}.json"
        if not path.exists():
            continue
        for row in _read(path)["games"]:
            if row["seed"] in seeds:
                folder = Path(row["out"]).resolve()
                if (folder.parent != root / "games" or row["stateHash"] != _read(folder/"result.json")["stateHash"]
                        or row["stateHash"] != _read(folder/"match/results.jsonl")["stateHash"]):
                    raise ValueError("Mismatch in committed fixture")
                found[row["seed"]] = folder
        if set(seeds) <= found.keys():
            return [found[seed] for seed in seeds]
    raise ValueError(f"No committed game for {sorted(set(seeds)-found.keys())}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folders", nargs="*", type=Path)
    parser.add_argument("--seeds", nargs="+", type=int)
    args = parser.parse_args()
    folders = args.folders + (committed(args.seeds) if args.seeds else [])
    if not folders:
        parser.error("Supply fixture directories or --seeds")
    print(json.dumps(dict(
        distances=dict(support=SUPPORT, contact=CONTACT, away=AWAY),
        notes=[
            "Support is a connected tank group. Alone means no adjacent tank. Split means alone with another tank elsewhere.",
            "Away is measured from the original MCV. Contact is proximity to a visible ground non-miner, not proof of firing.",
            "Missing tank positions exclude the sample. Contacts can be missed outside the 32 retained enemy rows.",
            "Replay attacks include all own attackers. Shared means at least two actors target the same object in one tick.",
            "Optional tank orders record actor intent. Continuing targets are not new orders. No replay was re-simulated.",
        ],
        games=[summarize(p) for p in folders]), indent=2, allow_nan=False))
