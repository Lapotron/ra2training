"""Offline timing and economic diagnostics. Only committed campaign receipts are used."""
import argparse
import json
import re
from collections import Counter
from pathlib import Path
from statistics import mean, median

import numpy as np

import arena
from duel import RUNS, read_steps

ROOT = RUNS / "campaign"
ORDER = re.compile(rb'\{"owner":0,"execute_tick":(\d+),"payload":\{"(QueueProduction|PlaceReadyBuilding)":\{"type_id":(\d+)(?:,"rx":(\d+),"ry":(\d+))?')
ICE = "1098b6556114e5a6"


def first(mask, clock):
    i = np.flatnonzero(mask)
    return int(clock[i[0]]) if i.size else None


def ice_orders(raw, units=None):
    """Stock Ice type numbers relative to the opening power plant."""
    if b'"map_sha256":"' + ICE.encode() not in raw[:65536]:
        raise ValueError("Unrecognized Ice replay layout")
    orders = [(int(frame), kind, int(code), a, b) for frame, kind, code, a, b in ORDER.findall(raw)]
    if not orders or orders[0][1] != b"QueueProduction":
        raise ValueError("Missing opening")
    plant = orders[0][2]
    queued = [(t, c - plant) for t, k, c, _, _ in orders if k == b"QueueProduction"]
    placed = [(t, c - plant, a, b) for t, k, c, a, b in orders if k == b"PlaceReadyBuilding"]
    refs = [(t, a, b) for t, c, a, b in placed if c == 6]
    if not refs or placed[0][1] != 0:
        raise ValueError("Unexpected Ice build identifiers")
    counts = {"refinery_attempts": len(refs)}
    if units is not None:
        # A placement request can be refused and retried. Look for a new
        # friendly building on that cell in the next player observation.
        own = (units[:, :, 0] > 0) & (units[:, :, 4] > 0)
        xy = np.rint((units[:, :, 1:3] + 1) * 100).astype(int)

        def visible(frame, a, b):
            if not a or not b:
                raise ValueError("Missing building coordinates")
            i = frame // 128
            if i + 1 >= len(units):
                return False
            at = own[i:i+2] & (xy[i:i+2] == [int(a), int(b)]).all(-1)
            return not at[0].any() and at[1].any()

        refs = [r for r in refs if visible(*r)]
        counts["refineries_seen"] = len(refs)
    second = refs[1][0] if len(refs) >= 2 else None
    paid = sum(c == -102 and t < second for t, c in queued) if second is not None else None
    same = len({t for t, c in queued if c == -102} & {t for t, c in queued if c == 6})
    return dict(**counts, before_ref2=paid, double_lane=int(same > 0), second_ref_order=second,
                first_tank_order=next((t for t, c in queued if c == -100), None))


def game(row):
    folder = Path(row["out"]).resolve(strict=True)
    if folder.parent != ROOT / "games" or row["enemy"] != "native-brutal":
        raise ValueError("Expected a campaign training episode")
    data = arena._results(folder)
    if (not data["nativeBrutalVerified"] or data["faults"] or data["timingFault"]
            or data["seed"] != row["seed"] or data["stateHash"] != row["stateHash"]
            or data["bots"] != {"p1": "Learner", "p2": "native-brutal"}
            or data["gameTimeFrames"] != row["frames_played"]):
        raise ValueError(f"Unmatched campaign game {folder}")
    x = read_steps(folder / "steps.dat", row["score"])["x"]
    clock = np.rint(x[:, 0] * 30000).astype(int)
    if not np.array_equal(clock, np.arange(len(x)) * 128):
        raise ValueError("Unexpected decision interval")
    cash, miners, tanks = (np.rint(x[:, k] * scale) for k, scale in ((1, 5000), (8, 10), (13, 10)))
    low_power = x[:, 2] < x[:, 3]
    early = (clock >= 3200) & (clock < 9600)
    had_income = np.maximum.accumulate(miners) >= 2
    units = x[:, 32:544].reshape(len(x), 64, 8)
    rally = np.array(json.loads((folder / "duel.json").read_bytes())["rally"])
    # Initial lone MCV gives the location. Work only with visible contacts.
    rel = (units[:, :, 1:3] - units[0, 0, 1:3]) * rally
    dist2 = (rel ** 2).sum(-1)
    vehicle = (units[:, :, 7] > 0) & (units[:, :, 0] > 0)
    hostile = (units[:, :, 7] > 0) & (units[:, :, 0] < 0)
    raid = (hostile & (dist2 < 24**2)).any(1)
    near = (vehicle & (dist2 < 24**2)).sum(1)
    index = np.flatnonzero(raid)
    threat = int(index[0]) if len(index) else None
    lab = np.flatnonzero(x[:, 15])
    built = int(lab[0]) if len(lab) else None
    raw = (folder / "match/replays/round-1.json").read_bytes()
    tail = raw.rfind(b'"ending":')
    if tail == -1:
        raise ValueError("No replay ending")
    end = json.loads(b"{" + raw[tail:])["ending"]
    if int(row["stateHash"], 16) != end["state_hash"]:
        raise ValueError("Replay and result disagree")
    score_rows = (end.get("terminal_score_snapshot") or {}).get("rows", [])
    economy = {}
    if len(score_rows) == 2 and score_rows[0]["owner"] == 0:
        us, them = score_rows
        economy = dict(our_built=us["built"], enemy_built=them["built"],
                       produced_less=int(us["built"] < them["built"]), kills=us["kills"])
    side = row["enemy_side"]
    stats = dict(seed=row["seed"], map=row["map"], seat=data["waypoints"]["p1"],
                 faction="Yuri" if side == 9 else "Soviet" if side >= 5 else "Allied",
                 opening=row["opening"], frames=row["frames_played"], score=row["score"],
                 verified=bool(row["verified"]), first_armor=first(tanks > 0, clock),
                 first_four=first(tanks >= 4, clock), max_armor=int(tanks.max()),
                 seven_by_12k=int(np.any((clock < 12000) & (tanks >= 7))),
                 max_miners=int(miners.max()), lost_miners=first(had_income & (miners == 0), clock),
                 early_broke=float(np.mean(cash[early] < 200)) if early.any() else None,
                 early_debt=float(np.mean((cash[early] < 200) & (x[early, 4] >= .5))) if early.any() else None,
                 first_lab=first(x[:, 15] > 0, clock), first_contact=first(x[:, 22] > 0, clock),
                 first_raid=first(raid, clock), **economy)
    if threat is not None:
        stats.update(home_at_raid=int(near[threat]), armor_at_raid=int(tanks[threat]),
                     underdefended=int(near[threat] < 3),
                     absent_column=int(tanks[threat] >= 3 and near[threat] < 3))
    if built is not None:
        stats["lab_low_power"] = int(low_power[built])
    for t in (4800, 8000, 12000):
        i = int(np.searchsorted(clock, t))
        if i < len(x):
            stats.update({f"miners_{t}": int(miners[i]), f"armor_{t}": int(tanks[i]),
                          f"cash_{t}": int(cash[i]), f"power_low_{t}": int(low_power[i])})
    if row["map"] == "ice":
        if tuple(rally) != (100, 100):
            raise ValueError("Unrecognized Ice coordinates")
        stats.update(ice_orders(raw, units))
    return stats


def summarize(rows):
    outcomes = Counter(r["score"] for r in rows)
    fields = {}
    for key in sorted(set().union(*(r.keys() for r in rows)) - {"seed", "seat", "score", "verified"}):
        values = [r[key] for r in rows if isinstance(r.get(key), (int, float))]
        if values:
            fields[key] = dict(n=len(values), mean=round(mean(values), 4), median=median(values),
                               positive=sum(v > 0 for v in values))
    return dict(games=len(rows), wins=outcomes[1], draws=outcomes[.5], losses=outcomes[0],
                replay_verified=sum(r["verified"] for r in rows), fields=fields)


def report(start, last):
    rows = []
    for v in range(start, last + 1):
        record = json.loads((ROOT / f"v{v:04d}.json").read_bytes())
        if record["metrics"]["version"] != v or len(record["games"]) != record["metrics"]["episodes"]:
            raise ValueError("Incomplete round")
        rows.extend(dict(game(g), version=v) for g in record["games"])
    if not rows or len({g["seed"] for g in rows}) != len(rows):
        raise ValueError("Empty or repeated fixtures")
    ice = [r for r in rows if r["map"] == "ice"]
    groups = {key: summarize([r for r in rows if r["map"] == key]) for key in sorted({r["map"] for r in rows})}
    groups["other"] = summarize([r for r in rows if r["map"] not in ("ice", "ice-north")])
    for key in ("seat", "faction", "opening", "double_lane"):
        for value in sorted({r[key] for r in ice}):
            groups[f"ice/{key}/{value}"] = summarize([r for r in ice if r[key] == value])
    return dict(first=start, last=last, groups=groups, rows=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--first", default=55, type=int)
    parser.add_argument("--last", default=62, type=int)
    args = parser.parse_args()
    results = report(args.first, args.last)
    dst = arena.RUNTIME / f"ice-diagnosis-{args.first}-{args.last}.json"
    dst.write_text(json.dumps(results, indent=2, allow_nan=False))
    print(dst)
