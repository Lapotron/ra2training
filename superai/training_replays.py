"""Browse committed native Brutal and verified self-play rollouts."""

from functools import lru_cache
from contextlib import nullcontext
import json
import os
from pathlib import Path
import re
import shutil
import stat
from tempfile import TemporaryDirectory
from threading import Lock

import arena
import benchmark
import match_slots
import terrain_pool
from ice_highlights import COUNTRIES

KEY = r"[0-9]{4}-[0-9]{2}-[a-f0-9]{6}"
REPLAY = "match/replays/round-1.json"
CONFIG = "match/engine/round-1.json"
RESULT = "match/results.jsonl"
MANIFEST = "match/manifest.json"
PROOF = "training-verified.json"
FILES = (REPLAY, CONFIG, MANIFEST, RESULT, "duel.json", "result.json", "steps.dat")
PAIRED_RUNS = ("ice-pairs", "ice-map", "ice-remote", "ice-remote-v0036", "ice-remote-v0046", "ice-remote-v0047", "ice-remote-tactics")
SELFPLAY_RUNS = ("ice-selfplay", *PAIRED_RUNS)
STYLE_FLAGS = {"--human-tech": "tech", "--human-cover": "cover", "--human-bunker": "bunker"}
ROOMS = {k: v[:2] for k, v in arena.MAPS.items()}
ROOMS.update({m.label: (m.file, m.starts) for m in terrain_pool.EXTRA})
INVALID = (OSError, ValueError, TypeError, KeyError, IndexError, OverflowError)
_verify_lock = Lock()


def _check(ok, message):
    if not ok:
        raise ValueError(message)


def _stamp(path, limit=1 << 20, *, optional=False, directory=False):
    """Check each component before reading. Reject junctions as well as symlinks."""
    try:
        s = path.lstat()
    except FileNotFoundError:
        if optional:
            return None
        raise
    ok = stat.S_ISDIR(s.st_mode) if directory else stat.S_ISREG(s.st_mode) and 0 < s.st_size <= limit
    _check(ok and not getattr(s, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT,
           "Invalid training artifact")
    return s.st_mtime_ns, s.st_size, s.st_ino


def _read(path):
    return json.loads(path.read_bytes())


@lru_cache(maxsize=1)
def _original_root():
    marker = arena.RUNTIME / "windows-transfer.json"
    if marker.is_file():
        original = Path(_read(marker)["source_root"])
        _check(original.is_absolute() and original.name == "superai" and ".." not in original.parts,
               "Invalid transfer root")
        return original
    return None


def _local(value):
    """Resolve only the saved prefix for comparisons. Leave signed receipts untouched."""
    path = Path(value)
    source = _original_root()
    if source and path.is_relative_to(source):
        rel = path.relative_to(source)
        _check(".." not in rel.parts, "Invalid relative path in receipt")
        return arena.ROOT / rel
    return path


@lru_cache(maxsize=32)
def _journal(root, stamp):
    state = _read(root / "state.json")
    latest = state["version"]
    _check(type(latest) is int and -1 <= latest <= 9999, "Invalid campaign state")
    return {m["version"]: m for m in state["history"]
            if m.get("stage") == "ppo" and type(m["version"]) is int and 1 <= m["version"] <= latest}


def _round(root, number):
    _check(type(number) is int and 0 <= number <= 9999, "Invalid training round")
    _check(root.resolve() == root, "Invalid campaign root")
    state = _stamp(root / "state.json", 16 << 20, optional=True)
    history = _journal(root, state) if state else {}
    versions = sorted((n for n in history if (root / f"v{n:04}.json").is_file()), reverse=True)
    latest = versions[0] if versions else 0
    number = number or latest
    data = dict(round=number, latest=latest, versions=versions, rows=[], missing=0)
    if not number:
        return data, []
    _check(number in versions, "Unknown training round")
    path = root / f"v{number:04}.json"
    _stamp(path, 16 << 20)
    doc = _read(path)
    rows = doc["games"]
    _check(doc["metrics"] == history[number] and len(rows) == doc["metrics"]["episodes"],
           "Training round differs from committed history")
    if root.name in PAIRED_RUNS:
        # Only current-policy mirrors have a second on-policy trajectory.
        extra = sum(g.get("enemy_run") == root.name and g.get("enemy_version") == number-1 for g in rows)
        _check(doc["metrics"]["trajectories"] == len(rows) + extra, "Incorrect paired trajectory count")
    if root.name in SELFPLAY_RUNS:
        return data, rows
    return data, [r for r in rows if r.get("kind") == "brutal" and r.get("enemy") == "native-brutal"
                  and r.get("status") in ("finished", "timeout")]


def snapshot_label(run, version, learner, branch="ice-selfplay", side=6):
    _check(branch in SELFPLAY_RUNS and type(version) is int and type(side) is int, "Invalid snapshot version")
    country = ""
    if side != 6:
        _check(branch in PAIRED_RUNS and learner >= (0 if branch=="ice-map" else 1) and (run != branch or version != learner)
               and side in (0,2,3,4,5,7,8,9), "Invalid historical country")
        country = COUNTRIES[side].title() + " · "
    if run == "ice-rapid":
        _check(1 <= version <= 3, "Unknown Rapid snapshot")
        return country + f"Rapid v{version:04}"
    if branch in PAIRED_RUNS and run == "ice-selfplay":
        _check(1 <= version <= 3, "Unknown parent snapshot")
        return country + f"Self-play v{version:04}"
    _check(run == branch and 0 <= version <= learner, "Unknown self-play snapshot")
    return country + ("Current" if version == learner else "Earlier") + f" v{version:04}"


def _opponent(root, number, row):
    run, version = row["enemy_run"], row["enemy_version"]
    snapshot_label(run, version, number-1, root.name, row["enemy_side"])
    _check(row["verified"] is True and row["kind"] == "selfplay" and row["enemy"] == "Snapshot"
           and row["map"] == "ice", "Invalid self-play pairing")
    branch = root.parent / run
    _stamp(branch, directory=True)
    return branch / f"v{version:04}.bin"


def player_style(args):
    found = [STYLE_FLAGS[arg] for arg in args if arg in STYLE_FLAGS]
    _check(len(found) <= 1, "Ambiguous player style")
    return found[0] if found else "standard"


@lru_cache(maxsize=8)
def _paired_settings(root, stamp):
    return _read(root / "state.json")["settings"]


def _pair_receipt(folder, model, row, duel, opponent):
    root = model.parent
    settings = _paired_settings(root, _stamp(root / "state.json", 16 << 20))
    bots = duel["bots"]
    learner, rival = bots["Learner"]["args"], bots["Snapshot"]["args"]
    if root.name == "ice-map":
        for args in (learner,rival):
            _check(type(row.get("surveyed")) is bool and args.count("--map-policy")==1 and
                   args.count("--map-memory")==int(row["surveyed"]), "Map policy or memory mode changed")
            if row["surveyed"]:
                expected = root.parent / "map-memory" / (settings["map_memory"]+".survey")
                _check(_local(args[args.index("--map-memory")+1])==expected and
                       _model_digest(expected,_stamp(expected,32<<20))==settings["map_memory"],
                       "Unrecognized terrain survey")

    def own_file(args, option, filename):
        return args.count(option) == 1 and _local(args[args.index(option)+1]) == folder / filename

    _check(row["reader"]["sha"] == settings["player"]
           and all(_local(bot["path"]) == Path(settings["battle_actor"]) and own_file(bot["args"], "--book", "sample.book")
                   for bot in bots.values())
           and benchmark._sha(folder / "sample.book") == settings["book"]
           and row["style"] == player_style(learner) and row["enemy_style"] == player_style(rival)
           and (row["enemy_side"] in (5,6,7,8) or row["enemy_style"] == "standard")
           and own_file(learner, "--influence", "influence.csv")
           and row["telemetry"]["influence"] == benchmark._sha(folder / "influence.csv"),
           "Invalid paired player or strategy")
    if opponent != model:
        _check("mirror" not in row and "--rollout" not in rival and "--influence" not in rival,
               "Historical opponents cannot contribute a second trajectory")
        return
    mirror = row["mirror"]
    if "squad" in mirror or "--squad-log" in rival or settings.get("trace_sha"):
        _check(own_file(rival, "--squad-log", "mirror-squad.csv")
               and mirror["squad"] == benchmark._sha(folder / "mirror-squad.csv"), "Changed mirror squad trace")
    _check(own_file(rival, "--rollout", "mirror.dat") and own_file(rival, "--influence", "mirror-influence.csv")
           and mirror["seat"] == ("p1" if row["swap"] else "p2") and mirror["score"] == 1 - row["score"]
           and mirror["steps"] == benchmark._sha(folder / "mirror.dat")
           and mirror["influence"] == benchmark._sha(folder / "mirror-influence.csv"),
           "Invalid mirror trajectory")


def _paths(root, number, row):
    folder = _local(row["out"])
    _check(folder.parent == root / "games" and re.fullmatch(KEY, folder.name)
           and folder.name.startswith(f"{number:04}-"), "Unexpected training folder")
    _check(type(row["seed"]) is int and 0 <= row["seed"] < 10**9, "Invalid seed")
    for p in (folder.parent, folder, folder / "match", folder / "match/replays", folder / "match/engine"):
        _stamp(p, directory=True)
    stamps = tuple(_stamp(folder / f, 32 << 20 if f in (REPLAY, "steps.dat") else 1 << 20) for f in FILES)
    model = root / f"v{number-1:04}.bin"
    highlights = root / "highlights"
    pins = [folder / PROOF, folder / "verified-win.json"]
    if _stamp(highlights, directory=True, optional=True):
        pins.append(highlights / f"{row['seed']}.json")
    pins = tuple(p for p in pins if _stamp(p, optional=True))
    stamps += (_stamp(model, 32 << 20), _stamp(folder / "verify.log", optional=True))
    if root.name in SELFPLAY_RUNS:
        _check(stamps[-1], "Missing self-play verification")
        opponent = _opponent(root, number, row)
        stamps += (_stamp(opponent, 32 << 20),)
        if root.name in PAIRED_RUNS:
            stamps += (_stamp(root / "state.json", 16 << 20), _stamp(folder / "sample.book"),
                       _stamp(folder / "influence.csv"))
            if opponent == model:
                stamps += (_stamp(folder / "mirror.dat", 32 << 20), _stamp(folder / "mirror-influence.csv"))
                if "squad" in row["mirror"]:
                    stamps += (_stamp(folder / "mirror-squad.csv", 8 << 20),)
    stamps += tuple((p, _stamp(p)) for p in pins)
    return folder, model, pins, stamps


@lru_cache(maxsize=128)
def _model_digest(model, stamp):
    return benchmark._sha(model)


def recorded_limit(duel, cfg, raw):
    """Validate the original rules of a campaign replay, including legacy draws."""
    limit, frames = cfg["maxFrames"], raw["gameTimeFrames"]
    _check(type(limit) is int and limit in (arena.FRAME_LIMIT, arena.LEGACY_LIMIT)
           and type(duel["maxFrames"]) is int and duel["maxFrames"] == limit
           and type(frames) is int and 0 < frames <= limit, "Inconsistent match frame limit")
    if raw["status"] == "timeout":
        _check(frames == limit and raw["reason"] == "maxFrames reached" and raw["winner"] is None,
               "Invalid frame-limit draw")
    else:
        _check(raw["status"] == "finished" and raw["winner"] in ("p1", "p2"), "Invalid match result")
    return limit


def _inspect(folder, model, row, digest, opponent_stamp=None):
    _check(row["policy"] == digest and {k: v for k, v in row.items() if k != "army_progress"}
           == _read(folder / "result.json"), "Training result changed")
    raw = _read(folder / RESULT)
    cfg = _read(folder / CONFIG)
    duel = _read(folder / "duel.json")
    manifest = _read(folder / MANIFEST)
    name, starts = ROOMS[row["map"]]
    side = row["enemy_side"]
    _check(type(side) is int and 0 <= side < len(COUNTRIES) and type(row["swap"]) is bool,
           "Invalid enemy or seat")
    points = list(reversed(starts)) if row["swap"] else list(starts)
    players = ["Learner", "native-brutal"]
    seats = cfg["seats"]
    args = duel["bots"]["Learner"]["args"]
    seat = "p1"
    if model.parent.name in SELFPLAY_RUNS:
        # With two external actors, swapping changes the learner's physical
        # seat as well as the waypoint. Native opponents always occupy p2.
        players = ["Snapshot", "Learner"] if row["swap"] else ["Learner", "Snapshot"]
        points = list(starts)
        seat = "p2" if row["swap"] else "p1"
        opponent = _opponent(model.parent, int(folder.name[:4]), row)
        enemy_args = duel["bots"]["Snapshot"]["args"]
        enemy_digest = _model_digest(opponent, opponent_stamp) if opponent_stamp else benchmark._sha(opponent)
        reader = row["reader"]["sha"]
        _check(re.fullmatch("[a-f0-9]{64}", reader) and row["enemy_policy"] == enemy_digest
               and args.count("--model") == enemy_args.count("--model") == 1
               and _local(enemy_args[enemy_args.index("--model")+1]) == opponent
               and duel["shroud"] is True and duel["lineup"] == [
                   dict(bot=p, side=6 if p == "Learner" else side, waypoint=w) for p, w in zip(players, points)]
               and all(manifest["bots"][p]["sha256"] == reader for p in players)
               and not any(p.get("nativeAi") for p in seats)
               and not raw.get("nativeBrutalVerified") and not raw.get("nativeAiProof")
               and row["seat"] == seat, "Invalid self-play settings")
        if model.parent.name in PAIRED_RUNS:
            _pair_receipt(folder, model, row, duel, opponent)
    else:
        _check(seats[1]["nativeAi"] is True and seats[1].get("difficulty", "hard") == "hard"
               and raw["nativeBrutalVerified"] is True
               and raw["nativeAiProof"] == dict(nonPassiveHouses=2, human=False, commandDriven=False,
                                                difficulty="hard"), "Invalid native settings")
    _check(cfg["map"] == duel["map"] == name and cfg["mapSha256"] == manifest["mapSha256"]
           and cfg["seed"] == duel["seed"] == raw["seed"] == row["seed"]
           and [p["name"] for p in seats] == players
           and [p["side"] for p in seats] == ([6, side] if seat == "p1" else [side, 6])
           and [p["startWaypoint"] for p in seats] == points
           and raw["waypoints"] == dict(zip(("p1", "p2"), points))
           and raw["bots"] == dict(zip(("p1", "p2"), players))
           and _local(args[args.index("--model")+1]) == model
           and _local(args[args.index("--rollout")+1]) == folder / "steps.dat",
           "Mismatched training settings")
    winner = raw["winner"]
    limit = recorded_limit(duel, cfg, raw)
    _check(not any((raw.get("faults"), raw.get("timingFault"), raw.get("winners"), row.get("error"),
                    row.get("faults"))) and raw["timingMode"] == "lockstep"
           and raw["status"] == row["status"]
           and raw["stateHash"] == row["stateHash"] and re.fullmatch("[a-f0-9]{16}", row["stateHash"])
           and raw["gameTimeFrames"] == row["frames_played"]
           and row["score"] == (.5 if winner is None else int(winner == seat)), "Mismatched training result")
    # Read the two small envelopes, skipping the JSON command stream.
    with (folder / REPLAY).open("rb") as f:
        head = f.read(32 << 10)
        if b',"ticks":[' not in head:
            head += f.read(480 << 10)
        length = f.seek(0, os.SEEK_END)
        f.seek(max(0, length - (8 << 10)))
        tail = f.read()
        if b',"ending":' not in tail:
            f.seek(max(0, length - (64 << 10)))
            tail = f.read()
    start, end = head.find(b',"ticks":['), tail.rfind(b',"ending":')
    _check(start > 0 and end >= 0, "Incomplete replay")
    info = json.loads(head[:start] + tail[end:])
    rules = manifest["roundHashes"]["1"]["rulesHash"]
    _check(info["header"]["seed"] == row["seed"] and info["header"]["map_name"] == name
           and info["header"]["rules_hash"] == int(rules, 16)
           and info["startup"]["map_sha256"] == cfg["mapSha256"]
           and info["ending"]["state_hash"] == int(row["stateHash"], 16), "Replay differs from receipt")
    return dict(status=raw["status"], winners=[winner] if winner else [],
                rulesHash=rules, mapSha256=cfg["mapSha256"]), limit


def _log(path, row, expected):
    lines = [line for line in path.read_text(encoding="utf-8").splitlines() if line.startswith("verified ")]
    _check(len(lines) == 2 and lines[0].startswith("verified stock ")
           and json.loads(lines[0].removeprefix("verified stock ")) == expected
           and re.fullmatch(r"verified hashes=[0-9]+ final_tick=[0-9]+ hash=[a-f0-9]{16}", lines[1])
           and lines[1].endswith(f" final_tick={row['frames_played']} hash={row['stateHash']}"),
           "Invalid stock verification log")


def _proof(folder, row, pins, expected):
    _log(folder / "verify.log", row, expected)
    proof = dict(verified=True, seed=row["seed"], stateHash=row["stateHash"],
                 evidence=benchmark._evidence(folder), trajectory=benchmark._sha(folder / "steps.dat"),
                 record=row)
    if row.get("kind") == "selfplay":
        logs = row["telemetry"]
        _check(row["replay"] == logs["replay"] == proof["evidence"][REPLAY]
               and row["verification"] == logs["verification"] == proof["evidence"]["verify.log"]
               and logs["steps"] == proof["trajectory"], "Changed self-play evidence")
        proof["p1_seat"] = "p2" if row["swap"] else "p1"
    for path in pins:
        pin = _read(path)
        _check(pin.get("verified") is True and pin.get("record") == row
               and pin.get("evidence") == proof["evidence"]
               and (path.name == "verified-win.json" or pin.get("trajectory") == proof["trajectory"])
               and (path.name != PROOF or pin == proof), "Changed training proof")
    return proof


@lru_cache(maxsize=2048)
def _listing(folder, model, pins, stamps, serialized):
    row = json.loads(serialized)
    selfplay = model.parent.name in SELFPLAY_RUNS
    expected, limit = _inspect(folder, model, row, _model_digest(model, stamps[len(FILES)]),
                               stamps[len(FILES)+2] if selfplay else None)
    verified = bool(stamps[len(FILES)+1])
    if verified:
        _proof(folder, row, pins, expected)
    else:
        _check(not pins and row["verified"] is False, "Lost verification log")
    number = int(folder.name[:4])
    enemy = (snapshot_label(row["enemy_run"], row["enemy_version"], number-1, model.parent.name, row["enemy_side"]) if selfplay
             else "brutal-" + COUNTRIES[row["enemy_side"]])
    return dict(source="training", id=folder.name, round=number, version=number-1,
                seed=row["seed"], map=row["map"], swap=row["swap"], score=row["score"],
                frames_played=row["frames_played"], enemy=enemy,
                **(dict(style=row["style"], enemy_style=row["enemy_style"], mirror="mirror" in row)
                   if model.parent.name in PAIRED_RUNS else {}),
                **(dict(surveyed=row["surveyed"]) if model.parent.name=="ice-map" else {}),
                recorded_at=stamps[0][0] / 1e9, verified=verified, frame_limit=limit,
                waypoint=ROOMS[row["map"]][1][int(row["swap"])])


def games(root, number):
    """List one completed campaign update, with no verifier, process or file writes."""
    root = Path(root).absolute()
    data, rows = _round(root, number)
    for row in rows:
        try:
            data["rows"].append(_listing(*_paths(root, data["round"], row), json.dumps(row)).copy())
        except INVALID:
            data["missing"] += 1
    data["rows"].sort(key=lambda r: r["recorded_at"], reverse=True)
    return data


def recorded(root, key, verify=False):
    """Recheck the committed game at launch. Preserve the original PPO and verification records."""
    _check(isinstance(key, str) and re.fullmatch(KEY, key) and int(key[:4]) > 0, "Invalid training ID")
    root = Path(root).absolute()
    number = int(key[:4])
    with _verify_lock if verify is True else nullcontext():
        _, rows = _round(root, number)
        row, = [r for r in rows if Path(r["out"]).name == key]
        folder, model, pins, stamps = _paths(root, number, row)
        expected, _ = _inspect(folder, model, row, benchmark._sha(model))
        if not stamps[len(FILES)+1]:
            _check(verify is True and not pins and row["verified"] is False, "Unverified training replay")
            # The verifier truncates its output log. Isolate the attempt, then
            # publish only a successful result using exclusive, atomic links.
            with match_slots.slot(), TemporaryDirectory(dir=root) as scratch:
                stage = Path(scratch)
                for name in (REPLAY, CONFIG, MANIFEST, RESULT):
                    (stage / name).parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(folder / name, stage / name)
                _check(arena.verify_replay(stage, timeout=900), "Stock verification failed")
                _log(stage / "verify.log", row, expected)
                _check(_paths(root, number, row)[-1] == stamps and all(
                    benchmark._sha(folder / f) == benchmark._sha(stage / f)
                    for f in (REPLAY, CONFIG, MANIFEST, RESULT)), "Game changed during verification")
                os.link(stage / "verify.log", folder / "verify.log")
        proof = _proof(folder, row, pins, expected)
        if verify is True and root.name not in SELFPLAY_RUNS and folder / PROOF not in pins:
            with TemporaryDirectory(dir=root) as scratch:
                path = Path(scratch) / PROOF
                path.write_text(json.dumps(proof, indent=2, allow_nan=False), encoding="utf-8")
                os.link(path, folder / PROOF)
        return folder, proof
