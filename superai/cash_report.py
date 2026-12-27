"""Read-only cash and construction audit. No replay playback or game launches.

Use python economy_report.py <game folder or cash.csv> [more paths].
Logs show public balances at callback times. A low-cash sample does not prove
that a specific queue caused the shortfall, or that no income was delivered.
Here "confirmed" denotes a recorded QueueProduction replay command, or a
corresponding production/count change on the next cash.csv callback. The
placement timestamp is the replay order or first observed count increase,
respectively. For steps.dat, credits and ownership can lag by 112 frames.
"""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import struct


REF, FACTORY = "NAREFN", "NAWEAP"
COUNTS = {REF: "refs", FACTORY: "factories"}
LOW = 250
HORIZON = 2048
STRIDE = 4658 * 4


def _read(p):
    return json.loads(p.read_bytes())


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _run(flags):
    best = length = 0
    for flag in flags:
        length = length + 1 if flag else 0
        best = max(length, best)
    return best


def _flat(a, b, lane, progress):
    return (a["credits"] < LOW and b["credits"] < LOW and bool(a[lane])
            and a[lane] == b[lane] and 0 <= a[progress] == b[progress] < 100)


def _event(rows, index, frame, building, ordinal, confirmed, placed):
    s = rows[index]
    count = s[COUNTS[building]]
    kind = ("additional" if count else "unknown" if count is None else
            "first" if ordinal == 1 else "replacement")
    # Each sample is taken BEFORE requests that execute on the next engine tick.
    after = []
    for item in rows[index + 1:]:
        if item["frame"] > frame + HORIZON:
            break
        after.append(item)
    flags = [v["credits"] < LOW for v in after]
    result = dict(frame=frame, item=building, ordinal=ordinal, kind=kind, existing=count,
                  sample_age=frame-s["frame"], credits=s["credits"], miners=s["miners"],
                  tanks=s["tanks"], power=s["power"], committed=s.get("committed"),
                  confirmed=confirmed, placed_at=placed,
                  placement_delay=placed-frame if placed is not None else None,
                  followup_samples=len(flags), low_samples=sum(flags),
                  longest_low_samples=_run(flags), low_busy_samples=sum(
                      v["credits"] < LOW and v["busy"] for v in after))
    if "construction" in s:
        own_flat = []
        for a,b in zip(after, after[1:]):
            if not confirmed or a["construction"] != building or (placed and b["frame"] >= placed):
                break
            own_flat.append(_flat(a,b,"construction","progress"))
        result.update(low_flat_frames=16*sum(own_flat), longest_low_flat_frames=16*_run(own_flat),
                      free=s["free"], forecast=s["forecast"], vehicle=s["vehicle"])
    return result


def _report(rows, interval, events, source):
    low = [s["credits"] < LOW for s in rows]
    report = dict(source=source, interval_frames=interval, samples=len(rows),
                  low_below=LOW, followup_frames=HORIZON, low_samples=sum(low),
                  low_busy_samples=sum(s["credits"] < LOW and s["busy"] for s in rows),
                  longest_low_samples=_run(low),
                  requests=dict(Counter(e["item"] for e in events)), events=events)
    if source == "cash.csv":
        # 100% ready buildings awaiting placement are not paused work.
        for lane, progress in (("construction", "progress"), ("vehicle", "vehicle_progress")):
            flags = [_flat(a,b,lane,progress) for a,b in zip(rows, rows[1:])]
            report[lane+"_low_flat_frames"] = interval * sum(flags)
            report[lane+"_longest_low_flat_frames"] = interval * _run(flags)
        report["confirmed_requests"] = dict(Counter(e["item"] for e in events if e["confirmed"]))
    return report


def cash(path):
    """Summarize standalone cash.csv. Confirmation uses next callback evidence."""
    rows = []
    with Path(path).open(encoding="utf-8-sig", newline="") as fh:
        for raw in csv.DictReader(fh):
            s = {k: int(raw[k]) for k in ("frame","credits","power","refs","factories","miners","tanks")}
            _require(s["frame"] == len(rows)*16, "Missing, reordered or repeated cash callback")
            for key in ("construction","vehicle","request"):
                s[key] = raw[key].strip()
            for key in ("progress","vehicle_progress","committed"):
                s[key] = int(raw[key] or -1)
            s["free"] = int(raw.get("free") or (s["credits"] - s["committed"]))
            s["forecast"] = int(raw.get("forecast") or 0)
            s["busy"] = bool(s["construction"] or s["vehicle"])
            rows.append(s)
    _require(rows, "Empty cash trace")
    events, ordinals, previous = [], Counter(), Counter()
    for i, s in enumerate(rows):
        for code,key in COUNTS.items():
            previous[code] = max(previous[code],s[key])
        item = s["request"]
        if item not in COUNTS:
            continue
        key = COUNTS[item]
        nxt = rows[i+1] if i+1 < len(rows) else None
        confirmed = bool(nxt and (nxt[key] > s[key] or
                         (nxt["construction"] == item and s["construction"] != item)))
        # A rejected first request must not make an eventual first start look
        # like a replacement. Existing count confirms a prior facility too.
        ordinal = max(ordinals[item], previous[item]) + 1
        placed = None
        if confirmed:
            ordinals[item] = ordinal
            for j in range(i+1,len(rows)):
                if rows[j][key] > rows[j-1][key]:
                    placed = rows[j]["frame"]
                    break
                if rows[j]["request"] == item:
                    break
        events.append(_event(rows, i, s["frame"], item, ordinal, confirmed, placed))
    return _report(rows, 16, events, "cash.csv")


def _observations(path, rally, frames):
    rows = []
    with path.open("rb") as fh:
        _require(fh.read(8) == b"RA2TRA01", "Expected a v1 trajectory")
        while block := fh.read(STRIDE):
            _require(len(block) == STRIDE, "Partial trajectory sample")
            x = struct.unpack_from("<544f", block)
            frame = round(30000*x[0])
            _require(frame==len(rows)*128 and frame<=frames, "Invalid sampling interval")
            tiles = {tuple(round((x[i+1+k]+1)*rally[k]) for k in range(2))
                     for i in range(32,288,8) if x[i]==1 and x[i+4]==1}
            rows.append(dict(frame=frame, credits=round(5000*x[1]), power=round(1000*(x[2]-x[3])),
                             miners=round(x[8]*10), factories=round(x[14]/.33), tanks=round(x[13]*10),
                             busy=x[4]>0, tiles=tiles, buildings=round(x[9]*10)))
    _require(len(rows)*128 >= frames and rows, "Missing observations")
    return rows


def recorded(folder):
    """Audit the saved Iraq standard Ice opening. Caller selects trusted receipts.

    Older raw replays omit type names. Identify the refinery by its unique
    early free miner and the factory by the first observed factory count.
    Reject unknown openings instead of assuming fixed game-internal IDs.
    """
    folder = Path(folder)
    raw = _read(folder/"match/results.jsonl")
    cfg = _read(folder/"match/engine/round-1.json")
    duel = _read(folder/"duel.json")
    log = _read(folder/"match/replays/round-1.json")
    frames = raw["gameTimeFrames"]
    _require(cfg["map"] == log["header"]["map_name"] == duel["map"] == "XMP32S8.MAP"
             and cfg["seed"] == log["header"]["seed"] == raw["seed"] == duel["seed"]
             and cfg["seats"][0]["side"] == 6 and cfg["intervalFrames"] == 16
             and raw["bots"]["p1"] == "Learner" and raw["nativeBrutalVerified"] is True
             and not raw.get("faults") and not raw.get("timingFault")
             and int(raw["stateHash"],16)==log["ending"]["state_hash"]
             and log["ticks"][-1]["tick"]==frames, "Expected completed Iraq vs Brutal Ice")
    rows = _observations(folder/"steps.dat", duel["rally"], frames)
    places, requests, mobiles = [], [], []
    for t in log["ticks"]:
        for c in t["commands"]:
            if c["owner"] != 0 or not isinstance(c["payload"], dict):
                continue
            payload = c["payload"]
            if "PlaceReadyBuilding" in payload:
                b = payload["PlaceReadyBuilding"]
                places.append((t["tick"], b["type_id"], (b["rx"],b["ry"])))
            if "QueueProduction" in payload:
                requests.append((t["tick"]-1,payload["QueueProduction"]["type_id"]))
            if "PlaceProducedMobile" in payload:
                mobiles.append(t["tick"])
    _require([p[0] for p in places[:4]] == [369,1633,1921,3185] and
             len({p[1] for p in places[:4]}) == 4 and len(rows)>25 and
             rows[12]["miners"]==0 and rows[15]["miners"]==1 and
             (not mobiles or mobiles[0]>1920) and rows[24]["factories"]==0 and
             rows[25]["factories"]==1 and places[1][2] in rows[15]["tiles"] and
             places[3][2] in rows[25]["tiles"], "Unrecognized opening or actor")
    codes = {places[1][1]: REF, places[3][1]: FACTORY}
    footprints, cursor = {}, 0
    for row in rows:
        while cursor < len(places) and places[cursor][0] <= row["frame"]:
            _, code, pos = places[cursor]
            footprints[pos] = code
            cursor += 1
        # A missing tile in a truncated observation does not establish loss.
        if len(row["tiles"]) == row["buildings"]:
            footprints = {p:c for p,c in footprints.items() if p in row["tiles"]}
        standing = sum(codes.get(footprints.get(p)) == REF for p in row["tiles"])
        row["refs"] = standing if len(row["tiles"])==row["buildings"] else None
    events = []
    for code, item in codes.items():
        starts = [frame for frame,k in requests if k==code]
        for ordinal,frame in enumerate(starts,1):
            end = starts[ordinal] if ordinal<len(starts) else frames
            placed = next((t for t,k,p in places if k==code and frame<t<=end),None)
            events.append(_event(rows, frame//128, frame, item, ordinal, True, placed))
    report = _report(rows,128,sorted(events,key=lambda e:e["frame"]),"steps.dat")
    report.update(seed=raw["seed"], frames=frames, state_hash=raw["stateHash"],
                  score={"p1":1,"p2":0,None:.5}[raw["winner"]])
    return report


def summarize(path):
    path = Path(path)
    csv_path = path if path.is_file() else path/"cash.csv"
    return cash(csv_path) if csv_path.is_file() else recorded(path)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("paths", type=Path, nargs="+")
    for path in cli.parse_args().paths:
        print(json.dumps(dict(path=str(path), **summarize(path))))
