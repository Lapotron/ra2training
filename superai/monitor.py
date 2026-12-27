"""Local telemetry and verified replay playback. Training runs in a separate process."""

import argparse
import errno
import hashlib
from html import escape
from http.client import HTTPConnection, HTTPException
import math
import re
from collections import Counter, deque
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
from statistics import median
import struct
import subprocess
import threading
import time
from urllib.parse import urlsplit
import webbrowser

import psutil

import arena
import catalog
import ice_team
import campaign_io
import short_game_trial
import field_replays
import gem_replays
import formation_replays
import pilot_replays
import training_replays
import ice_highlights
import pause_control

ROOT = Path(__file__).resolve().parent
RUNS = ROOT / "runs"
PUBLIC = {
    "/": ("index.html", "text/html"),
    "/app.js": ("app.js", "text/javascript"),
    "/guide.js": ("guide.js", "text/javascript"),
    "/style.css": ("style.css", "text/css"),
}
ACTIVE = pause_control.ACTIVE
for asset in ("bootstrap.min.css", "bootstrap.bundle.min.js", "chart.umd.min.js"):
    PUBLIC["/vendor/" + asset] = (
        "vendor/" + asset,
        "text/css" if asset.endswith(".css") else "text/javascript",
    )
MAPS = {
    "PCOFDUNE.MAP": "Dune",
    "XMP32S8.MAP": "Ice",
    "XHAILMARY.MAP": "Hail Mary",
    "BLDFEUD.MAP": "Blood Feud",
    "XMP29U2.MAP": "The Alamo",
    "XDEADMAN.MAP": "Deadman's Ridge",
    "TOUROFEGYPT.MAP": "Tour of Egypt",
    "DUNEPATR.MAP": "Dune Patrol",
    "XMP06T2.MAP": "Urban Rush",
}
COUNTRIES = ("America", "Korea", "France", "Germany", "Britain", "Libya", "Iraq", "Cuba", "Russia", "Yuri")
ICE_STARTS = {"ice": (0, 6), "ice-north": (1, 2), "ice-cross": (4, 7)}


def ice_room(config):
    name = MAPS.get(config["map"], config["map"])
    if name == "Ice":
        point = config["lineup"][0].get("waypoint")
        if point in ICE_STARTS["ice-north"]:
            return "Ice · north"
        if point in ICE_STARTS["ice-cross"]:
            return "Ice · alternate"
    return name


def bot_label(seat):
    name = seat["bot"]
    if name.startswith("native-") and seat.get("side") in range(len(COUNTRIES)):
        return name[7:].title() + " " + COUNTRIES[seat["side"]]
    return name


def read(path, default=None):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default


def machine():
    ram = psutil.virtual_memory()
    d = dict(
        time=time.time(),
        cpu=psutil.cpu_percent(),
        ram=ram.percent,
        ram_gib=ram.total / 2**30,
        free_gib=psutil.disk_usage(str(ROOT)).free / 2**30,
    )
    try:
        data = subprocess.check_output(
            [
                "nvidia-smi",
                "-i",
                "0",
                "--query-gpu=name,utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=3,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        name, *values = data.strip().split(", ")
        d["name"] = name
        for key, value in zip(("gpu", "used", "total", "temp", "power"), values, strict=False):
            try:
                reading = float(value)
                if math.isfinite(reading):
                    d[key] = reading
            except ValueError:
                pass
    except (OSError, subprocess.SubprocessError):
        pass
    return d


def observation(trajectory, count):
    """Read just the latest complete V1 player's own counters (agent/features.hpp)."""
    if count <= 0:
        return None
    try:
        with trajectory.open("rb") as f:
            if f.read(8) != b"RA2TRA01":
                return None
            f.seek(8 + (count - 1) * 4658 * 4)
            x = struct.unpack("<16f", f.read(64))
        if not all(math.isfinite(v) and abs(v) < 1e6 for v in x):
            return None
        return dict(frame=round(x[0]*30000), cash=round(x[1]*5000),
                    power=round(x[2]*1000)-round(x[3]*1000), queues=round(x[4]*4),
                    miners=round(x[8]*10), buildings=round(x[9]*10),
                    aircraft=round(x[10]*10), infantry=round(x[11]*10),
                    armor=round(x[13]*10), factories=round(x[14]/0.33),
                    lab=x[15]>0.5)
    except (OSError, struct.error):
        return None


def miner_events(path):
    """Read one complete callback from a live CSV without scanning the match."""
    try:
        with path.open("rb") as stream:
            end=stream.seek(0,2)
            stream.seek(max(0,end-512))
            lines=stream.read(512).split(b"\n")
        # Only newline-terminated rows count. An actor can be mid-write.
        if len(lines)<2:
            return None
        fields=lines[-2].rstrip(b"\r").split(b",")
        if len(fields)!=9 or any(not f.isdigit() or len(f)>8 for f in fields):
            return None
        frame,alerts,escapes,escorts,resumes,miners,loaded,moving,injured=map(int,fields)
        if frame%16 or frame>=arena.FRAME_LIMIT or max(loaded,moving,injured)>miners:
            return None
        return dict(frame=frame,alarms=alerts,escapes=escapes,escorts=escorts,resumes=resumes,
                    miners=miners,loaded=loaded,moving=moving,injured=injured)
    except OSError:
        return None


MICRO_FIELDS = ("infested", "repair", "isolate", "finish", "drone", "capture", "control")
MICRO_HEADER = ("frame," + ",".join(MICRO_FIELDS)).encode("ascii")
WIDE_RUNS = ("ice-8m", "ice-battle", "ice-rapid", "local-ice", *training_replays.SELFPLAY_RUNS)
LOCAL_OUT = None


def local_league():
    # Only the operator can select a different --out. HTTP requests use a fixed ID.
    return (LOCAL_OUT or RUNS / "local-ice") / "league"


def _parse_micro(data):
    # Sparse per-callback deltas. The last line can still be in flight.
    lines = data[:data.rfind(b"\n")+1].splitlines()
    if not lines or lines[0] != MICRO_HEADER:
        return None
    totals = dict.fromkeys(MICRO_FIELDS, 0)
    last = None
    for line in lines[1:]:
        fields = line.split(b",")
        if len(fields) != 8 or any(len(f) > 6 or not f.isdigit() for f in fields):
            return None
        frame, *values = map(int, fields)
        if not any(values) or frame >= arena.FRAME_LIMIT or frame % 16 or (last is not None and frame <= last):
            return None
        last = frame
        for key, value in zip(MICRO_FIELDS, values):
            totals[key] += value
    return dict(totals, frame=last, records=len(lines)-1)


@lru_cache(maxsize=256)
def _micro_totals(path, stamp, size):
    with path.open("rb") as stream:
        return _parse_micro(stream.read(size))


def micro_events(path):
    """Count reported observations and issued orders, without inferring their effects."""
    try:
        stat = path.stat()
        if stat.st_size > 256 << 10 or path.resolve() != path:
            return None
        return _micro_totals(path, stat.st_mtime_ns, stat.st_size)
    except (OSError, RuntimeError):
        return None


def _pending_snapshot(cfg, folder, learner):
    """Use the model name only. Never open a path supplied by a live game."""
    try:
        args = cfg["bots"]["Snapshot"]["args"]
        path = Path(args[args.index("--model")+1])
        if path.parent.parent == folder.parent and re.fullmatch(r"v[0-9]{4}\.bin", path.name):
            side = next((p["side"] for p in cfg.get("lineup", []) if p["bot"] == "Snapshot"), 6)
            return training_replays.snapshot_label(path.parent.name, int(path.stem[1:]), learner, folder.name, side)
    except (KeyError, TypeError, ValueError, IndexError):
        pass
    return "Snapshot"


def _pending_styles(cfg):
    try:
        bots = cfg["bots"]
        return dict(style=training_replays.player_style(bots["Learner"]["args"]),
                    enemy_style=training_replays.player_style(bots["Snapshot"]["args"]))
    except (KeyError, TypeError, ValueError):
        return {}


def _snapshot_scores(games, learner, branch="ice-selfplay"):
    """Aggregate verified training receipts, keeping each opponent checkpoint separate."""
    by_opponent = {}
    for g in games:
        if (g.get("kind") != "selfplay" or g.get("enemy") != "Snapshot"
                or (g.get("enemy_side") not in (5,6,7,8) and g.get("enemy_style") != "standard")
                or g.get("verified") is not True or g.get("map") != "ice" or g.get("score") not in (0,.5,1)):
            continue
        try:
            label = training_replays.snapshot_label(g["enemy_run"], g["enemy_version"], learner, branch, g["enemy_side"])
        except (ValueError, KeyError, TypeError):
            continue
        result = by_opponent.setdefault(label, dict(enemy=label, games=0, wins=0, draws=0, losses=0))
        result["games"] += 1
        result[{1: "wins", .5: "draws", 0: "losses"}[g["score"]]] += 1
    return list(by_opponent.values())


SESSION_PHASES = ("joining", "training", "evaluating")


def _latest_brutal(rows):
    """A paired comparison requires a result for both players on each fixture."""
    if isinstance(rows, list):
        keys = ("base_wdl", "candidate_wdl", "better_same_worse")
        for row in reversed(rows):
            if not isinstance(row, dict) or type(row.get("version")) is not int or not 0 <= row["version"] <= 9999:
                continue
            groups = [row.get(k) for k in keys]
            if (all(isinstance(g, list) and len(g) == 3 and all(type(n) is int and 0 <= n <= 10000 for n in g)
                    for g in groups) and 0 < sum(groups[0]) == sum(groups[1]) == sum(groups[2])):
                return {k: row[k] for k in ("version", *keys)}
    return None


def _paired_session(folder):
    """The wrapper owns the clock, including time between child training batches."""
    try:
        raw = json.loads(_unit_file(folder / "session8h.json"))
        phase, pid, version = raw["phase"], raw["pid"], raw["version"]
        start, end, updated = raw["started"], raw["end"], raw["updated"]
        created = raw.get("created", start)
        now = time.time()
        if (phase not in (*SESSION_PHASES, "stopped", "complete", "failed")
                or type(pid) is not int or not 0 < pid <= 2**32-1
                or type(version) is not int or not 0 <= version <= 9999
                or not all(type(x) in (float,int) and math.isfinite(x) for x in (start,end,updated,created))
                or not 0 < start < end <= start+86400 or not start <= updated <= now+5 or not 0 < created <= updated+2):
            return None
        if phase in SESSION_PHASES:
            if now >= end:
                phase = "expired"
            elif now-updated > 90:  # Allow the heartbeat to slip under CPU load.
                phase = "interrupted"
            else:
                try:
                    proc = psutil.Process(pid)
                    if not proc.is_running() or proc.create_time() > created+2:
                        phase = "interrupted"
                except psutil.Error:
                    phase = "interrupted"
        active = phase in SESSION_PHASES
        next_check = raw.get("next_check")
        if not active or type(next_check) not in (int,float) or not start <= next_check <= end:
            next_check = None
        return dict(started=start, end=end, updated=updated, phase=phase, active=active, version=version,
                    next_check=next_check, latest=_latest_brutal(raw.get("evaluations")))
    except (OSError, ValueError, TypeError, KeyError, OverflowError, RuntimeError):
        return None


def _pool_snapshot(folder, live):
    # Expose only round counters and validated public worker labels. The
    # coordinator identity, network addresses and lease tickets stay private.
    try:
        raw = json.loads(_unit_file(folder / "pool.json", limit=64 * 1024))
        updated = raw["updated"]
        now = time.time()
        if (type(raw["schema"]) is not int or raw["schema"] != 1 or raw["active"] is not True
                or type(raw["round"]) is not int or raw["round"] != live["current"] or raw["round"] < 1
                or type(raw["pid"]) is not int or raw["pid"] != live["pid"]
                or type(updated) not in (int, float) or not math.isfinite(updated)
                or not live["started"] <= updated <= now + 5 or now - updated > 600):
            return None
        total = raw["total"]
        if (type(total) is not int or not 1 <= total <= 256 or total != live["batch"]
                or not isinstance(raw["workers"], dict) or len(raw["workers"]) > total):
            return None
        keys = ("leased", "verifying", "done")
        counts = {key: raw[key] for key in ("pending", *keys)}
        if (not all(type(n) is int and 0 <= n <= total for n in counts.values())
                or sum(counts.values()) != total):
            return None
        workers = {}
        for name, row in raw["workers"].items():
            if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}", name):
                return None
            values = {key: row[key] for key in keys}
            if not all(type(n) is int and 0 <= n <= total for n in values.values()):
                return None
            workers[name] = values
        if any(sum(row[key] for row in workers.values()) != counts[key] for key in keys):
            return None
        return dict(round=raw["round"], updated=updated, stale=now - updated > 90,
                    total=total, workers=workers, **counts)
    except (OSError, KeyError, TypeError, ValueError, OverflowError, RuntimeError):
        return None


def _verification_status(game, result):
    if result:
        return dict(verifying=False, verify_s=result.get("verify_s"))
    try:
        stat = (game / "verify.log").stat()
    except FileNotFoundError:
        return dict(verifying=False)
    start = getattr(stat, "st_birthtime", stat.st_ctime)
    return dict(verifying=True, verify_s=max(0., time.time() - start))


def progress(folder):
    state = read(folder / "state.json", {})
    live = read(folder / "live.json", {})
    settings = state.get("settings", {})
    hidden = settings.get("hidden", live.get("hidden"))
    parameters = settings.get("parameters", live.get("parameters"))
    local = folder == local_league() and settings.get("experiment") == "local-ice-v1"
    name = "local-ice" if local else folder.name
    wide = name in WIDE_RUNS and (hidden, parameters) == (1536, 7847173)
    rapid = folder.name == "ice-rapid"
    selfplay = folder.name in training_replays.SELFPLAY_RUNS
    session = _paired_session(folder) if folder.name == "ice-pairs" else None
    history = state.get("history", [])
    version = state.get("version", -1)
    sessions = [s for p in sorted(folder.glob("session-*.json")) if (s := read(p))]
    if live.get("phase") in ACTIVE and not pause_control.running(live):
        live["phase"] = "interrupted"
    control = None
    if (wide or name == "campaign") and folder.is_relative_to(RUNS) and folder.resolve() == folder:
        control = pause_control.describe(folder, live)
        if control:
            control["source"] = TRAINING_PREFIXES.get(name, "training")
    phase = live.get("phase", "complete" if sessions else "idle")
    if session and session["active"] and (session["phase"] == "evaluating" or phase not in ACTIVE):
        # A checkpoint hook can be evaluating while the child file still says learning.
        phase = session["phase"]
    elif session and not session["active"] and phase not in ACTIVE and live.get("started", 0) <= session["updated"]:
        phase = session["phase"]
    pending = []
    index = live.get("current", version + 1)
    pool = _pool_snapshot(folder, live) if selfplay and phase == "collecting" else None
    if (phase in ACTIVE and phase != "paused") or not live and not sessions and not session:
        for game in (folder / "games").glob(f"{index:04d}-*"):
            cfg = read(game / "duel.json")
            if not cfg or game.stat().st_mtime < live.get("started", 0) - 2:
                continue
            result = read(game / "result.json", {})
            try:
                trajectory = game / "steps.dat"
                stat = trajectory.stat()
                count = max(0, (stat.st_size - 8) // (4658 * 4))
                if not live and time.time() - stat.st_mtime < 35:
                    phase = "collecting"
            except OSError:
                count = 0
            opponent = next((p for p in cfg["lineup"] if p["bot"] != "Learner"), {})
            enemy = bot_label(opponent) if opponent else "Self"
            if selfplay and enemy == "Snapshot":
                enemy = _pending_snapshot(cfg, folder, index-1)
            pending.append(
                dict(
                    slot=int(game.name.split("-")[1]) + 1,
                    map=ice_room(cfg),
                    enemy=enemy,
                    seed=cfg["seed"],
                    steps=count,
                    observed=observation(trajectory, count),
                    **({"miner_events":miner_events(game/"distress.csv")} if rapid or selfplay or folder.name=="ice-battle" else {}),
                    **({"micro_events":micro_events(game/"micro.csv")} if rapid else {}),
                    **(_verification_status(game, result) if selfplay else {}),
                    **(_pending_styles(cfg) if folder.name in training_replays.PAIRED_RUNS else {}),
                    sampled_at=stat.st_mtime if count else None,
                    done=bool(result),
                    score=result.get("score"),
                )
            )
    pending.sort(key=lambda r: r["slot"])
    frames = 0
    for h in history:
        stats = read(folder / f"v{h['version']:04}.json", {})
        games = stats.get("games", [])
        batch_frames = sum(r["frames_played"] for r in games)
        frames += batch_frames
        complete = bool(games) and len(games) == h.get("episodes") and h.get("stage") == "ppo"
        if wide:
            # Legacy Ice totals can also include north. Keep the new series
            # on standard Ice, with one result per saved training game.
            if selfplay:
                snapshots = _snapshot_scores(games, h["version"]-1, folder.name) if complete else []
                played = sum(s["games"] for s in snapshots)
                wins = sum(s["wins"] for s in snapshots)
                draws = sum(s["draws"] for s in snapshots)
                h.update(snapshots=snapshots, ice_games=played, ice_wins=wins, ice_draws=draws,
                         train_score=(wins+.5*draws)/played if played else None)
            elif complete:
                ice = [g for g in games if g.get("map") == "ice"]
                h.update(ice_games=len(ice), ice_wins=sum(g.get("score")==1 for g in ice),
                         ice_draws=sum(g.get("score")==.5 for g in ice))
            elif not state.get("ice_only"):
                h.update(ice_games=0, ice_wins=0, ice_draws=0)
            h.pop("fps", None)
        if ((folder.name == "campaign" or wide) and complete and h.get("collect_s", 0) > 0
                and not any(h.get(k) for k in ("speed_exclusion", "resumed", "mixed"))):
            h.update(frames=batch_frames, fps=batch_frames / h["collect_s"],
                     terrain_cache=all(bool((r.get("transport") or {}).get("host_sha")) for r in games))
            try:
                h["saved_at"] = (folder / f"v{h['version']:04}.json").stat().st_mtime
            except OSError:
                pass
    return dict(
        name=name,
        hidden=hidden,
        parameters=parameters,
        wide=wide,
        **({key: settings.get(key, live.get(key)) for key in
            ("inference", "view_cache", "source_run", "source_version")} if rapid or selfplay else {}),
        phase=phase,
        control=control,
        pending=pending,
        version=version,
        history=history,
        ice_only=state.get("ice_only") or live.get("ice_only"),
        side=live.get("side", settings.get("side", 6)),
        batch=live.get("demos" if index == 0 else "batch", settings.get("batch")),
        current=index,
        goal=live.get("goal"),
        workers=live.get("workers"),
        rayon_threads=live.get("rayon_threads"),
        started=live.get("started"),
        frames=frames,
        sessions=sessions,
        **({"session8h":session} if session else {}),
        **({"pool":pool} if pool else {}),
        device=live.get("device"),
        benchmark=read(folder / "gpu-bench.json"),
    )


REPLAY = "match/replays/round-1.json"
SEALED_FILES = (REPLAY, "match/results.jsonl", "match/manifest.json", "match/engine/round-1.json",
                "duel.json", "verify.log")


def _stamps(folder, files=SEALED_FILES):
    return tuple((s.st_mtime_ns, s.st_size) for s in ((folder / name).stat() for name in files))


@lru_cache(maxsize=4096)
def _sealed(folder, stamps):
    from benchmark import _evidence
    return _evidence(folder)


def _recording(folder, row):
    """The sealed replay file dates the game. Viewer logs and receipt rewrites do not."""
    stamps = _stamps(folder)
    if not stamps[0][1] or _sealed(folder, stamps) != row["evidence"]:
        raise ValueError("Changed recording")
    return stamps[0][0] / 1e9


def _catalog_time(folder, row):
    # Evaluation scores remain available even if a recording was removed.
    try:
        path = (folder / row["folder"]).resolve(strict=True)
        if (not path.is_relative_to(folder.resolve()) or catalog.folder(RUNS, row["id"]) != folder
                or row["id"] != f"{row['seed']}-{int(row['swap'])}"):
            raise ValueError("Unexpected replay folder")
        return dict(recorded_at=_recording(path, row), playable=True)
    except (OSError, KeyError, TypeError, ValueError):
        return dict(recorded_at=None, playable=False)


def evaluation(folder):
    summary = read(folder / "summary.json")
    plan = read(folder / "plan.json")
    if not summary or not plan:
        return None
    data = []
    for path in (folder / "records").glob("*.json"):
        row = read(path)
        if row and row["verified"] and not row["fault"]:
            data.append(
                {k: row[k] for k in ("id", "seed", "map", "swap", "enemy", "score", "frames_played")}
                | _catalog_time(folder, row)
            )
    if "candidate" in plan:
        args = plan["candidate"]["args"]
        label = "/".join(Path(args[1]).parts[-2:]) if args[0] == "--model" else "script " + args[1]
    else:
        label = "/".join(Path(plan["model"]).parts[-2:])
    return dict(summary=summary, records=sorted(data, key=lambda r: r["id"]), model=label)


def campaign_status():
    root = RUNS / "campaign"
    info = read(root / "progress.json")
    if not info:
        return None
    if info.get("phase") in ("training", "testing", "ready", "qualifying"):
        try:
            p = psutil.Process(info["pid"])
            if p.create_time() > info["started"] + 2:
                info["phase"] = "interrupted"
            elif (root / "STOP").exists():
                info["phase"] = "pausing"
        except psutil.Error:
            info["phase"] = "interrupted"
    info.pop("error", None)
    info["replays"] = []
    win = root / "games" / "0005-09-0c6661"
    highlight = read(win / "verified-win.json")
    try:
        stamp = _recording(win, highlight) if highlight else None
    except (OSError, KeyError, TypeError, ValueError):
        stamp = None
    if (
        highlight and stamp
        and highlight.get("verified")
        and highlight["record"].get("stateHash") == "f7fae7960e57a7ba"
    ):
        info["replays"].append(
            dict(
                id="610065-1",
                seed=610065,
                map="ice-north",
                swap=True,
                enemy="brutal-america",
                score=1,
                frames_played=42492,
                source="highlight",
                recorded_at=stamp,
                version=4,
            )
        )
    for receipt in (root / "highlights").glob("[0-9]*.json"):
        try:
            proof = read(receipt)
            seed = int(receipt.stem)
            row = proof["record"]
            folder = Path(row["out"]).resolve(strict=True)
            if (not proof["verified"] or folder.parent != root / "games" or row["seed"] != seed
                    or row["map"] != "ice" or row["score"] != 1 or row["enemy"] != "native-brutal"):
                continue
            stamp = _recording(folder, proof)
            tech = own_tech(folder, dict(row, p1_seat="p1", evidence=proof["evidence"]), "Learner")
            info["replays"].append(dict(
                id=f"{seed}-{int(row['swap'])}", seed=seed, map="ice", swap=row["swap"],
                enemy="brutal-" + ice_highlights.COUNTRIES[row["enemy_side"]], score=1,
                frames_played=row["frames_played"], source="highlight", role="training", tech=tech,
                recorded_at=stamp, version=proof["version"] - 1, round=proof["version"],
            ))
        except (OSError, KeyError, TypeError, ValueError, IndexError):
            continue
    fields = ("id", "seed", "map", "swap", "enemy", "score", "frames_played")
    for folder in (root / "development").glob("v[0-9][0-9][0-9][0-9]"):
        info["replays"].extend(
            {k: row[k] for k in fields} | {"source": "development", "version": int(folder.name[1:])}
            | _catalog_time(folder, row)
            for row in catalog.records(folder)
        )
    if info.get("event"):
        folder = root / "tests" / f"event-{info['event']}"
        info["challenge"] = read(folder / "summary.json")
        info["replays"].extend(
            {k: row[k] for k in fields} | {"source": "challenge", "version": info["event"] - 100}
            | _catalog_time(folder, row)
            for row in catalog.records(folder)
        )
    return info


V2_GAME_ID = r"[A-Za-z0-9_-]{1,100}"
TRIAL_ID = r"[0-9a-f]{10}-[0-9]{8}"
V2_RECORD_BYTES = (4704 + 24 + 4 + 3 + 4) * 4
TECH_TYPES = ("NATECH", "NANRCT", "NAIRON", "NAMISL", "NAINDP", "APOC", "ZEP", "V3",
              "DESO", "TESLA", "NARADR", "CAOILD", "NAPOWR", "NAWEAP")


def own_tech(folder, row, name="Iraq"):
    """Only the actor's own observed types, even if it played in the second seat."""
    try:
        buf = (folder / "match/results.jsonl").read_bytes()
        if hashlib.sha256(buf).hexdigest() != row["evidence"]["match/results.jsonl"]:
            return []
        raw = json.loads(buf)
        seat = row["p1_seat"]
        if (seat not in ("p1", "p2") or raw["bots"][seat] != name
                or raw["seed"] != row["seed"] or raw["stateHash"] != row["stateHash"]):
            return []
        index = int(seat[1]) - 1
        buildings, units = raw["seenBuildingTypes"][index], raw["seenUnitTypes"][index]
        if not isinstance(buildings, list) or not isinstance(units, list):
            return []
        owned = set(buildings) | set(units)
        return [code for code in TECH_TYPES if code in owned]
    except (ValueError, OSError, KeyError, IndexError, TypeError):
        return []


def _verified_v2(row):
    return (
        row
        and row.get("verified") is True
        and not row.get("fault")
        and row.get("score") in (0, 0.5, 1)
        and (row.get("evidence") or {}).get("match/replays/round-1.json")
        and all(k in row for k in ("seed", "swap", "enemy", "map", "frames_played"))
        and ("brutal" not in row["enemy"] or row.get("nativeBrutalVerified") is True)
    )


def ice_replay(runs, key):
    """The folder key distinguishes two players evaluated on the same seed and seat."""
    from benchmark import _evidence

    if not re.fullmatch(V2_GAME_ID, key):
        raise ValueError("Invalid Ice replay ID")
    games = (runs / "ice-v2" / "games").resolve()
    path = (games / key).resolve()
    if path.parent != games or path.name != key:
        raise ValueError("Invalid Ice replay path")
    row = read(path / "result.json")
    if not _verified_v2(row) or row["evidence"] != _evidence(path):
        raise ValueError("Missing or changed Ice replay evidence")
    return path


@lru_cache(maxsize=4096)
def _replay_info(path, mtime_ns, stamps):
    # Cache only the display fields. Opening the viewer always checks the files again.
    row = read(path)
    if (not _verified_v2(row) or not stamps[0][1] or path.parent.resolve() != path.parent
            or row["evidence"] != _sealed(path.parent, stamps)):
        return None
    return dict(
        id=path.parent.name,
        source="ice-v2",
        recorded_at=stamps[0][0] / 1e9,
        tech=own_tech(path.parent, row),
        waypoint=ICE_STARTS.get(row["map"], (None, None))[int(bool(row["swap"]))],
        role=row.get("role") or "training",
        round=row.get("round"),
        **{k: row[k] for k in ("seed", "swap", "enemy", "map", "frames_played", "score")},
    )


def ice_games(runs, pending=None, since=0):
    """Return newest verified games first and optionally report in-progress workers."""
    folder = runs / "ice-v2" / "games"
    games = []
    for path in folder.glob("*"):
        if not re.fullmatch(V2_GAME_ID, path.name):
            continue
        result = path / "result.json"
        try:
            stamp = result.stat().st_mtime_ns
        except FileNotFoundError:
            if pending is None or (path / "cancelled.json").exists() or (path / "failed.json").exists():
                continue
            try:
                started = (path / "duel.json").stat().st_mtime
                if started < since:
                    continue
                cfg = read(path / "duel.json")
                if not cfg:
                    continue
                steps = path / "steps.dat"
                count = max(0, (steps.stat().st_size - 8) // V2_RECORD_BYTES) if steps.exists() else None
                pending.append(dict(
                    map=ice_room(cfg),
                    lineup=" vs ".join(bot_label(p) for p in cfg["lineup"]),
                    seed=cfg["seed"], steps=count, started=started,
                    verifying=(path / "verify.log").exists(),
                ))
            except (OSError, KeyError):
                continue
        else:
            try:
                row = _replay_info(result, stamp, _stamps(path))
            except OSError:
                continue
            if row:
                games.append((row["recorded_at"], row))
    return [row for _, row in sorted(games, key=lambda pair: pair[0], reverse=True)]


def trial_replay(runs, key):
    """Resolve a trial by ID and verify both halves of the committed training pair."""
    if not re.fullmatch(TRIAL_ID, key):
        raise ValueError("Invalid experiment ID")
    group, number = key.split("-")
    root = (runs / "squad-trials").resolve()
    path = root / group / number
    if path.resolve() != path or root.parent != runs.resolve():
        raise ValueError("Invalid experiment path")
    import ice_runner
    import sim_bench
    from squad_trial import SEEDS

    seed = int(number)
    row = read(path / "result.json")
    if (seed not in SEEDS or not _verified_v2(row) or not row["enemy"].startswith("brutal-")
            or row.get("role") != "trial" or row.get("split") != "trial"
            or row["seed"] != seed or not row.get("trajectory")
            or row.get("out") != str(path) or (runs / "ice-v2").resolve() != ice_runner.OUT.resolve()):
        raise ValueError("Invalid experiment fixture")
    source, original = sim_bench.original(seed)
    checkpoint = ice_runner.load(ice_runner.OUT / f"ice-{original['round']:05d}.json")
    if (original["split"] != "train" or source.name not in checkpoint["receipts"]
            or original["round"] > ice_runner.load(ice_runner.OUT / "state.json")["progress"]["round"]
            or (source / "choice.txt").read_bytes() != (path / "choice.txt").read_bytes()):
        raise ValueError("Missing committed training counterpart")
    expected = {k: original[k] for k in ("seed", "swap", "map", "enemy", "enemy_side",
                                         "p1_seat", "policy", "opening")}
    ice_runner.validate(path, row, dict(expected, previous=original["score"], original=source.name))
    manifest = ice_runner.load(path / "match/manifest.json")
    if manifest["bots"]["Iraq"]["sha256"] != row["actor"]:
        raise ValueError("Wrong experiment player")
    return path


@lru_cache(maxsize=512)
def _trial_info(runs, key, stamps):
    path = trial_replay(runs, key)
    row = read(path / "result.json")
    return dict(id=key, source="squad-trials", role="experiment", tech=own_tech(path, row),
                recorded_at=(path / REPLAY).stat().st_mtime,
                waypoint=ICE_STARTS.get(row["map"], (None, None))[int(bool(row["swap"]))],
                **{k: row[k] for k in ("seed", "swap", "map", "enemy", "score", "frames_played")})


def experiment_games():
    games = [(row["recorded_at"], row) for row in gem_replays.games(RUNS)]
    for result in (RUNS / "squad-trials").glob("*/*/result.json"):
        folder = result.parent
        key = f"{folder.parent.name}-{folder.name}"
        if not re.fullmatch(TRIAL_ID, key):
            continue
        try:
            stamps = tuple((folder / rel).stat().st_mtime_ns for rel in (
                "result.json", "match/results.jsonl", "match/replays/round-1.json", "duel.json",
                "match/manifest.json", "match/engine/round-1.json", "verify.log", "steps.dat", "choice.txt",
            ))
            row = _trial_info(RUNS, key, stamps)
            games.append((row["recorded_at"], row))
        except (ValueError, OSError, KeyError, IndexError, TypeError, AttributeError):
            continue
    return [row for _, row in sorted(games, key=lambda p: p[0], reverse=True)]


@lru_cache(maxsize=256)
def _exhibition(path, mtime_ns, stamps):
    # Cache the list entry only. The viewer checks all evidence again on launch.
    key = path.parent.name
    row = read(path, {})
    if (row.get("verified") is not True or row.get("role") != "exhibition"
            or key.split("-")[1:3] != [str(row.get("waypoint")), str(row.get("seed"))]
            or ice_team.recorded(key) != path.parent.resolve()):
        return None
    return dict(id=key, source="ice-team", role="exhibition", map="ice", enemy="brutal-team",
                recorded_at=stamps[0][0] / 1e9,
                **{k: row[k] for k in ("waypoint", "seed", "score", "frames_played")})


def exhibition_games():
    games = []
    for path in (RUNS / "ice-team").glob("ice7-*/result.json"):
        if not re.fullmatch(ice_team.KEY, path.parent.name):
            continue
        try:
            stamp = path.stat().st_mtime_ns
            row = _exhibition(path, stamp, _stamps(path.parent))
            if row:
                games.append((row["recorded_at"], row))
        except (OSError, ValueError, TypeError, KeyError, IndexError):
            continue
    return [row for _, row in sorted(games, key=lambda p: p[0], reverse=True)]


SURRENDER_ID = r"[0-9a-f]{10}-[0-9]{6}"


def _approved_sales():
    cfg = short_game_trial.active(campaign_io.CAMPAIGN, campaign_io.BASE)
    if not cfg:
        return []
    proof = Path(cfg["proof"]).resolve(strict=True)
    if (proof.parent.parent != RUNS / "short-game" or proof.name != "proof.json"
            or not re.fullmatch("[0-9a-f]{10}", proof.parent.name)):
        raise ValueError("Unrecognized surrender panel")
    buf = proof.read_bytes()
    if hashlib.sha256(buf).hexdigest() != cfg["proof_hash"]:
        raise ValueError("Changed surrender proof")
    games = []
    for pair, row in zip(short_game_trial.PANEL, json.loads(buf)["games"], strict=True):
        if not row["sales"]:
            continue
        original = short_game_trial.source(*pair)[0]
        folder = proof.parent / str(row["seed"])
        key = f"{proof.parent.name}-{row['seed']}"
        if (not re.fullmatch(SURRENDER_ID, key) or folder.resolve(strict=True) != folder
                or row != read(folder / "receipt.json") or original["seed"] != row["seed"]
                or row["winner"] != "p2"):
            raise ValueError("Invalid surrender receipt")
        games.append(dict(id=key, source="short-game", role="surrender", seed=row["seed"],
                          map=original["map"], swap=original["swap"], score=0, frames_played=row["end"],
                          waypoint=ICE_STARTS.get(original["map"], (None, None))[int(original["swap"])],
                          enemy="brutal-" + COUNTRIES[original["enemy_side"]].lower(),
                          recorded_at=_recording(folder, row), sale_frame=int(row["sales"][0].split()[0])))
    return games


def surrender_replay(key):
    if not re.fullmatch(SURRENDER_ID, key) or not any(r["id"] == key for r in _approved_sales()):
        raise ValueError("Unverified surrender")
    return RUNS / "short-game" / key[:10] / key[11:]


@lru_cache(maxsize=2)
def _sales_info(proof, stamps):
    return _approved_sales()


def surrender_games():
    try:
        if RUNS != campaign_io.RUNS or not campaign_io.SELECTED.is_file():
            return []
        selected = read(campaign_io.SELECTED)
        proof = Path(selected["proof"]).resolve(strict=True)
        if proof.parent.parent != RUNS / "short-game" or proof.name != "proof.json":
            return []
        stamps = _stamps(proof.parent, (proof.name, campaign_io.SELECTED, campaign_io.BASE))
        for path in sorted(proof.parent.glob("[0-9][0-9][0-9][0-9][0-9][0-9]")):
            stamps += _stamps(path, SEALED_FILES + ("receipt.json", "steps.dat", "choice.txt"))
            stamps += _stamps(path, ("sales.txt",)) if (path / "sales.txt").exists() else (None,)
        return _sales_info(proof, stamps)
    except (OSError, ValueError, TypeError, KeyError, IndexError, RuntimeError):
        return []


@lru_cache(maxsize=4096)
def _round_speed(path, mtime_ns, seconds):
    """Some resumed rounds include games collected before the current timer."""
    snapshots = set()
    first = float("inf")
    last = 0.0
    for key in read(path, {}).get("receipts", []):
        if not re.fullmatch(V2_GAME_ID, key):
            continue
        folder = path.parent / "games" / key
        end = folder / "result.json"
        first = min(first, (folder / "duel.json").stat().st_mtime)
        last = max(last, end.stat().st_mtime)
        result = read(end, {})
        snapshots.add(((result.get("simulator") or {}).get("proof"),
                       (result.get("decoder") or {}).get("sha256")))
    if len(snapshots) > 1:
        return "Mixed configurations"
    if last - first > seconds + 1:
        return "Resumed collection"
    return None


def simulator_status(info):
    # The live process may predate a newly installed setting. Show its reported
    # configuration only and enrich it with a matching, digest-checked A/B proof.
    if not info:
        return None
    setting = read(ROOT / "runtime" / "sim-speed.json", {})
    if any(setting.get(k) != info.get(k) for k in ("mode", "verify_mode", "affinity")):
        return info
    try:
        proof = Path(setting["proof"]).resolve(strict=True)
        if proof.name != "proof.json" or proof.parent.parent != (RUNS / "sim-checks").resolve():
            return info
        raw = proof.read_bytes()
        if hashlib.sha256(raw).hexdigest() != setting["digest"]:
            return info
        result = json.loads(raw)
        summary = result["summary"]
        if not summary["accepted"] or any(
            summary[k] != info["summary"][k] for k in ("frames", "before_fps", "after_fps", "wall_s")
        ):
            return info
        return dict(info, pairs=len(result["rows"]), groups=len(result["groups"]),
                    ice_pairs=sum(row["map"] == "ice" for row in result["rows"]))
    except (OSError, ValueError, TypeError, KeyError):
        return info


def ice_status():
    root = RUNS / "ice-v2"
    raw = read(root / "progress.json")
    if not raw:
        return None
    info = {k: raw[k] for k in (
        "phase", "updated", "started", "deadline", "workers", "round", "incumbent",
        "champion", "promoted", "error", "history", "evaluation", "reason", "benchmark",
        "qualification", "batch", "intervals", "decoder", "prefetched", "simulator",
    ) if k in raw}
    info["fast"] = read(RUNS / "gpu-replay" / "latest.json")
    info["simulator"] = simulator_status(info.get("simulator"))
    for row in info.get("history", []):
        if row.get("round", 0) <= 0:
            continue
        path = root / f"ice-{row['round']:05d}.json"
        try:
            reason = _round_speed(path, path.stat().st_mtime_ns, row["collect_s"])
            if reason:
                row["speed_exclusion"] = reason
        except (OSError, KeyError, TypeError):
            continue
    live = info.get("phase") not in {
        "paused", "passed", "failed", "complete", "stopped", "interrupted", "low_disk", "retained",
    }
    since = info.get("started", 0)
    if live:
        try:
            proc = psutil.Process(raw["pid"])
            created = proc.create_time()
            if not proc.is_running() or created > info.get("updated", since) + 2:
                raise psutil.NoSuchProcess(proc.pid)
            since = max(since, created) - 2
            if (root / "STOP").exists():
                info["phase"] = "pausing"
        except (KeyError, psutil.Error):
            live = False
            info["phase"] = "interrupted"
    pending = []
    info["replays"] = ice_games(RUNS, pending if live else None, since)
    info["pending"] = sorted(pending, key=lambda row: row["started"], reverse=True)[:8]
    return info


def _sim_count(n, low, high):
    if type(n) is not int or not low <= n <= high:
        raise ValueError("Unexpected reduced simulator count")
    return n


def _sim_results(row, n):
    counts = {k: _sim_count(row[k], 0, n) for k in ("wins", "draws", "losses")}
    if sum(counts.values()) != n:
        raise ValueError("Incomplete skirmish results")
    return counts


@lru_cache(maxsize=12)
def _gpu_pilot(folder, stamps):
    cfg = (folder / "config.json").read_bytes()
    config = json.loads(cfg)
    bc = _sim_count(config["bc"], 1, 24)
    rounds = _sim_count(config["rounds"], 1, 400)
    batch = _sim_count(config["worlds"], 32, 8192)
    cases = _sim_count(config["evaluate"], 6, 4096)
    # The initial smoke run predates the explicit marker.
    if config.get("smoke") or (batch <= 256 and rounds <= 2 and cases <= 24):
        return None
    history = json.loads((folder / "history.json").read_bytes())
    result = json.loads((folder / "evaluation.json").read_bytes())
    if (result["scope"] != "reduced ground skirmishes only" or len(history) != bc + rounds
            or result["config"] != hashlib.sha256(cfg).hexdigest()
            or result["checkpoint"] != hashlib.sha256((folder / "current.pt").read_bytes()).hexdigest()):
        return None
    for i, row in enumerate(history, 1):
        if (row["update"] != i or row["worlds"] != batch
                or row["stage"] != ("imitation" if i <= bc else "ppo")):
            return None
        _sim_results(row, batch)
    scores = {split: {role: _sim_results(result["scores"][split][role], 2 * cases)
                      for role in ("ppo", "teacher")} for split in ("ice", "test")}
    info = dict(trials=len(history) * batch, imitation=bc, rounds=rounds, pairs=cases, scores=scores,
                batch=batch, aligned=config.get("aligned") is True, graphs=config.get("graphs") is True,
                fused=config.get("fused") is True,
                device="GPU" if str(config.get("device", "")).startswith("cuda") else "CPU",
                finished=(folder / "evaluation.json").stat().st_mtime)
    if all("steps" in r and "collect_s" in r and "learn_s" in r for r in history):
        times = [r.get(k, 0) for r in history for k in ("collect_s","learn_s","capture_s","setup_s")]
        if all(type(t) in (int, float) and 0 <= t < 86400 for t in times) and sum(times) > 0:
            info.update(seconds=sum(times), decisions=sum(_sim_count(r["steps"], 0, batch * 48) for r in history))
    if len(stamps) == 5:
        challenge = read(folder / "challenge.json", {})
        if (challenge.get("scope") == "Frozen reduced skirmish challenge only" and
                challenge.get("files", {}).get("current.pt") == result["checkpoint"] and
                challenge["files"].get("config.json") == result["config"]):
            n = _sim_count(challenge["independent_starts_per_split"], 1, 100000)
            info["challenge"] = {split: _sim_results(challenge["scores"][split]["ppo"]["total"], n * 6)
                                 for split in ("ice","test")}
    return info


@lru_cache(maxsize=12)
def _gpu_bench(path, stamps):
    data = json.loads(path.read_bytes())
    workers = _sim_count(data["workers"], 1, 8)
    samples = []
    for row in data["rows"]:
        batch = _sim_count(row["batch"], 1, 10_000_000)
        if batch not in (8, 128, 512, 1024, 4096, 8192):
            continue
        if row["steps"] != 16 or any(b["batch"] == batch for b in samples):
            return None
        times = {}
        for name in ("cpu", "cuda"):
            raw = row["raw_ms"][name]
            if not 1 <= len(raw) <= 25 or not all(type(x) in (int, float) and 0 < x <= 1e6 for x in raw):
                return None
            times[name] = median(raw)
            if not math.isclose(times[name], row["median_ms"][name], rel_tol=1e-6):
                return None
        speed = times["cpu"] / times["cuda"]
        if not math.isfinite(speed) or not math.isclose(speed, row["resident_speedup"], rel_tol=1e-6):
            return None
        samples.append(dict(batch=batch, cpu_ms=times["cpu"], gpu_ms=times["cuda"]))
    if samples:
        return dict(workers=workers, rows=sorted(samples, key=lambda b: b["batch"]))


@lru_cache(maxsize=8)
def _gpu_search(folder, stamps):
    raw = (folder / "selection.json").read_bytes()
    cfg = json.loads(raw)
    report = json.loads((folder / "results.json").read_bytes())
    if (report["selection"] != hashlib.sha256(raw).hexdigest()
            or cfg["config"]["labels"] != ["teacher", "global", "contextual"]
            or not str(cfg["config"]["device"]).startswith("cuda")):
        return None
    layouts = _sim_count(cfg["train"]["layouts"], 1, 84000)
    if layouts < 128:
        return None
    arms = _sim_count(len(cfg["config"]["arms"]), 2, 128)
    horizon = _sim_count(cfg["config"]["horizon"], 16, 1000000)
    counts = {}
    games = seconds = 0
    for key, split, wide in (("train", "train", True), ("ice", "ice", True),
                             ("transfer", "test", True), ("short", "test", False)):
        group = cfg["train"] if key == "train" else report["holdouts"][key]
        n = arms if key == "train" else 3
        trials = layouts * 6 * n
        duration = group["seconds"]
        if (group["split"] != split or group["layouts"] != layouts or group["games"] != trials
                or group["aligned"] is not wide or not isinstance(group["results"], list)
                or len(group["results"]) != n or type(duration) not in (float, int)
                or not 0 < duration < 86400):
            return None
        rows = [_sim_results(r, layouts * 6) for r in group["results"]]
        if key != "train":
            counts[key] = dict(teacher=rows[0], selected=rows[2])
        games += trials
        seconds += duration
    return dict(arms=arms, layouts=layouts, seconds=seconds, games=games, scores=counts,
                horizon=horizon, finished=(folder / "results.json").stat().st_mtime)


def gpu_research():
    """Only read fixed, bounded local artifacts. Never deserialize the checkpoint."""
    root = RUNS / "gpu-sim"
    info = {}
    try:
        if root.resolve(strict=True) != root:
            return None
        entries = sorted(root.iterdir(), reverse=True)
    except (OSError, RuntimeError):
        return None
    for path in entries:
        try:
            if "pilot" not in info and re.fullmatch(r"pilot-[0-9]{19}", path.name):
                key, reader = "pilot", _gpu_pilot
                files = [path / name for name in ("evaluation.json", "config.json", "history.json", "current.pt")]
                if (path / "challenge.json").is_file():
                    files.append(path / "challenge.json")
            elif "bench" not in info and re.fullmatch(r"bench-[0-9]{19}\.json", path.name):
                key, reader, files = "bench", _gpu_bench, [path]
            elif "search" not in info and re.fullmatch(r"strategy-[0-9]{19}", path.name):
                key, reader = "search", _gpu_search
                files = [path / name for name in ("selection.json", "results.json")]
            else:
                continue
            if any(p.resolve(strict=True) != p or not p.is_file() for p in files):
                continue
            stamps = _stamps(root, files)
            if any(not 0 < size <= 4 * 1024 * 1024 for _, size in stamps):
                continue
            result = reader(path, stamps)
            if result:
                info[key] = result
                if len(info) == 3:
                    break
        except (OSError, KeyError, ValueError, TypeError, OverflowError, RuntimeError, AttributeError):
            continue
    return info or None


def archive_status():
    """These catalogs can take tens of seconds on a cold Windows disk."""
    return dict(evaluation=evaluation(RUNS / "qualification"), transfer=evaluation(RUNS / "transfer"),
                campaign=campaign_status(), v2=ice_status(), exhibitions=exhibition_games(),
                experiments=experiment_games(), league=league_games(), surrenders=surrender_games(),
                gpu_research=gpu_research())


def live_page():
    """A script-free view that bypasses the telemetry cache and replay catalogs."""
    sections = []
    for name in (*reversed(training_replays.SELFPLAY_RUNS), "ice-rapid", "ice-battle", "ice-8m", "local-ice"):
        folder = local_league() if name == "local-ice" else RUNS / name
        if folder.resolve() != folder:
            continue
        state = read(folder / "state.json", {})
        live = read(folder / "live.json", {})
        if not isinstance(live, dict) or not isinstance(state, dict) or not (live or state):
            continue
        phase = str(live.get("phase", "idle"))
        if phase in ACTIVE:
            try:
                if psutil.Process(live["pid"]).create_time() > live["started"] + 2:
                    phase = "interrupted"
            except (psutil.Error, KeyError, ValueError, TypeError, OverflowError):
                phase = "interrupted"
        current = live.get("current")
        version = state.get("version")
        games = []
        if type(current) is int and phase in ACTIVE and phase != "paused":
            for game in sorted((folder / "games").glob(f"{current:04d}-*")):
                try:
                    if not (game / "duel.json").is_file() or game.stat().st_mtime < live.get("started", 0) - 2:
                        continue
                    finished = (game / "result.json").is_file()
                    work = "Finished" if finished else "Verifying" if (game / "verify.log").is_file() else "Playing"
                    steps = game / "steps.dat"
                    count = max(0, (steps.stat().st_size - 8) // (4658 * 4)) if steps.exists() else 0
                    games.append(f"<tr><td>{escape(game.name)}</td><td>{work}</td><td>{count}</td></tr>")
                except OSError:
                    continue
        checkpoint = f"v{version:04d}" if type(version) is int else "Pending"
        info = [phase, f"Checkpoint {checkpoint}", str(live.get("workers", "?")) + " workers",
                str(live.get("device", "Device pending"))]
        if games:
            info.append(f"{len(games)} matches started this round")
        table = ("<table><tr><th>Match</th><th>State</th><th>Decisions</th></tr>" +
                 "".join(games) + "</table>") if games else ""
        sections.append(f"<section><h2>{escape(name)}</h2><p>{escape(' · '.join(info))}</p>{table}</section>")
    content = "".join(sections) or "<p>No Ice league found in this installation. Check the trainer window and the runs folder.</p>"
    return ("""<!doctype html><html lang="en"><meta charset="utf-8"><meta http-equiv="refresh" content="5">
    <meta name="viewport" content="width=device-width,initial-scale=1"><title>SuperAI | Live Ice training</title>
    <style>body{background:#131712;color:#e3e9db;max-width:900px;margin:2rem auto;padding:0 16px;font:16px Segoe UI,sans-serif}
    h1,h2,a{color:#f4c54a}section{padding:8px 16px 16px;margin:20px 0;background:#20251e;border:1px solid #535b46}
    table{border-collapse:collapse;width:100%}td,th{text-align:left;padding:7px;border-bottom:1px solid #4b5543}</style>
    <h1>Ice training</h1><a href="/#training">Full dashboard</a> · Refreshes every 5 seconds · """ +
            time.strftime("%H:%M:%S") + content + "</html>").encode("utf-8")


def snapshot(archive=None):
    runs = []
    local = local_league()
    if (local / "state.json").is_file() and local.resolve() == local:
        standalone = progress(local)
        if standalone["name"] == "local-ice" and standalone["wide"]:
            runs.append(standalone)
    if RUNS.is_dir():
        for folder in sorted(RUNS.iterdir()):
            if folder.name in ("ice-v2", "local-ice") or folder == local:
                continue
            if (folder / "state.json").exists() or (folder / "live.json").exists():
                runs.append(progress(folder))
    runs.sort(
        key=lambda r: (
            r.get("wide", False),
            r["phase"] in ACTIVE or bool(r.get("session8h", {}).get("active")),
            r["name"] == "ice-pairs" and r.get("wide", False),
            r["name"] == "ice-selfplay" and r.get("wide", False),
            r["name"] == "ice-rapid" and r.get("wide", False),
            r["name"] == "ice-battle" and r.get("wide", False),
            r["name"] == "campaign",
            r["name"] == "general",
            r["name"] == "pilot",
            r["started"] or 0,
        ),
        reverse=True,
    )
    return dict(
        app="SuperAI",
        frame_limit=arena.FRAME_LIMIT,
        legacy_limit=arena.LEGACY_LIMIT,
        time=time.time(),
        runs=runs,
        **(archive_status() if archive is None else archive),
    )


class Stream:
    def __init__(self):
        self.lock = threading.Lock()
        self.machine = deque(maxlen=100)
        self.last_access = time.monotonic()
        self.body = None
        self.updated = 0
        self.archive = dict(evaluation=None, transfer=None, campaign=None, v2=None,
                            exhibitions=[], experiments=[], league=[], surrenders=[], gpu_research=None)
        self.archive_ready = False
        threading.Thread(target=self.sample, daemon=True).start()
        threading.Thread(target=self.refresh_archive, daemon=True).start()

    def refresh_archive(self):
        # Never hold the live status lock during replay integrity checks.
        while True:
            if time.monotonic() - self.last_access < 15:
                try:
                    records = archive_status()
                except (OSError, ValueError, KeyError, IndexError, TypeError, RuntimeError) as exc:
                    print("Archive refresh failed", exc, flush=True)
                else:
                    with self.lock:
                        self.archive = records
                        self.archive_ready = True
            time.sleep(5)

    def sample(self):
        psutil.cpu_percent()
        while True:
            if time.monotonic() - self.last_access < 15:
                sample = machine()
                with self.lock:
                    self.machine.append(sample)
            time.sleep(2.5)

    def get(self):
        self.last_access = time.monotonic()
        with self.lock:
            if not self.body or time.monotonic() - self.updated > 1:
                self.body = json.dumps(
                    dict(snapshot(self.archive), archive_ready=self.archive_ready, hardware=list(self.machine)),
                    allow_nan=False
                ).encode()
                self.updated = time.monotonic()
            return self.body


_UNIT_LOCK = threading.BoundedSemaphore(1)
_ELO_LOCK = threading.Lock()
_UNIT_LIMIT = 32 * 1024 * 1024
_UNIT_CODES = {
    "Miner": {"HARV": "War Miner", "CMIN": "Chrono Miner", "SMIN": "Slave Miner"},
    "Vehicle": {"SMCV": "Soviet MCV", "HTNK": "Rhino Tank", "APOC": "Apocalypse Tank",
                "HTK": "Flak Track", "V3": "V3 Launcher", "DRON": "Terror Drone",
                "MTNK": "Grizzly Tank", "LTNK": "Lasher Tank"},
    "Infantry": {"E2": "Conscript", "DOG": "Attack Dog", "SENGINEER": "Soviet Engineer",
                 "ENGINEER": "Allied Engineer", "DESO": "Desolator", "FLAKT": "Flak Trooper",
                 "SHK": "Tesla Trooper", "SLAV": "Slave", "BORIS": "Boris"},
    "Aircraft": {"ZEP": "Kirov Airship", "SPYP": "Spy Plane", "SCHP": "Siege Chopper"},
    "Other": {"V3ROCKET": "V3 Rocket"},
    "Building": {"NACNST": "Soviet Construction Yard", "NAHAND": "Soviet Barracks",
                 "NAPOWR": "Tesla Reactor", "NAREFN": "Soviet Ore Refinery", "NAWEAP": "Soviet War Factory",
                 "NARADR": "Radar Tower", "NATECH": "Soviet Battle Lab", "NANRCT": "Nuclear Reactor",
                 "NAINDP": "Industrial Plant", "NAIRON": "Iron Curtain", "NAMISL": "Nuclear Missile Silo",
                 "GACNST": "Allied Construction Yard", "GAPILE": "Allied Barracks", "GAREFN": "Allied Ore Refinery",
                 "GAWEAP": "Allied War Factory", "YACNST": "Yuri Construction Yard", "YABRCK": "Yuri Barracks",
                 "YAPOWR": "Bio Reactor", "YAREFN": "Deployed Slave Miner", "CAOILD": "Tech Oil Derrick"},
    "Defense": {"NAFLAK": "Flak Cannon", "NALASR": "Sentry Gun", "TESLA": "Tesla Coil"},
}
_UNIT_NAMES = {code: (name, kind) for kind, group in _UNIT_CODES.items() for code, name in group.items()}


def _unit_path(path, limit):
    if not path.is_relative_to(RUNS) or path.resolve(strict=True) != path or not path.is_file():
        raise ValueError("Unapproved replay artifact")
    if not 0 < path.stat().st_size <= limit:
        raise ValueError("Invalid artifact size")


def _unit_file(path, limit=256 * 1024, digest=None):
    _unit_path(path, limit)
    with path.open("rb") as f:
        buf = f.read(limit + 1)
    if len(buf) > limit or (digest is not None and hashlib.sha256(buf).hexdigest() != digest):
        raise ValueError("Replay artifact changed")
    return buf


def _unit_preflight(folder):
    # Guard all sealed inputs before invoking the regular replay verifiers.
    for name in SEALED_FILES:
        _unit_path(folder / name, _UNIT_LIMIT if name == REPLAY else 1 << 20)


TRAINING_RUNS = {"training": "campaign", "training-8m": "ice-8m", "training-battle": "ice-battle",
                 "training-rapid": "ice-rapid", "training-selfplay": "ice-selfplay",
                  "training-pairs": "ice-pairs", "training-map":"ice-map", "training-local":"local-ice",
                  "training-remote": "ice-remote", "training-remote36": "ice-remote-v0036",
                  "training-remote46": "ice-remote-v0046", "training-remote47": "ice-remote-v0047",
                  "training-tactics": "ice-remote-tactics"}
TRAINING_PREFIXES = {folder: source for source, folder in TRAINING_RUNS.items() if folder in WIDE_RUNS}


def training_root(source):
    """Resolve allowlisted replay collections only, never a request-supplied path."""
    if source not in TRAINING_RUNS:
        raise ValueError("Unknown training collection")
    root = local_league() if source == "training-local" else RUNS / TRAINING_RUNS[source]
    if root.resolve() != root:
        raise ValueError("Redirected training collection")
    if TRAINING_RUNS[source] in WIDE_RUNS:
        settings = json.loads(_unit_file(root/"state.json", 16 << 20))["settings"]
        if source == "training-local" and settings.get("experiment") != "local-ice-v1":
            raise ValueError("Unexpected local Ice experiment")
        if settings["hidden"] != 1536 or settings["parameters"] != 7847173:
            raise ValueError("Training architecture changed")
    return root


def _recorded_micro(root, row):
    """Optional annotations only. The normal training replay checks run first."""
    try:
        if not re.fullmatch(training_replays.KEY, row["id"]):
            return None
        folder = root / "games" / row["id"]
        result = json.loads(_unit_file(folder / "result.json", 1 << 20))
        digest = result["telemetry"]["micro"]
        if not re.fullmatch("[a-f0-9]{64}", digest) or result["seed"] != row["seed"]:
            return None
        data = _unit_file(folder / "micro.csv", digest=digest)
        totals = _parse_micro(data) if data.endswith(b"\n") else None
        if not totals or (totals["frame"] is not None and totals["frame"] >= row["frames_played"]):
            return None
        recorded = result["micro_events"]
        if all(type(recorded[k]) is int and recorded[k] == totals[k] for k in MICRO_FIELDS):
            return totals
    except (OSError, ValueError, KeyError, TypeError, RuntimeError):
        pass
    return None


def training_page(source, number):
    root = training_root(source)
    page = training_replays.games(root, number)
    for row in page["rows"]:
        row["source"] = source
        if source == "training-rapid":
            row["micro_events"] = _recorded_micro(root, row)
    return page


LEAGUE_ID = r"([a-z0-9-]{1,48})_(train|parent|candidate)-([0-9]{2})"


def _league_entry(label, role, index, plan, row):
    root = RUNS / "league-pilot" / label
    g = plan["games"][index]
    if role == "train":
        name = f"{g['index']:02d}-{g['seed']}"
        if not re.fullmatch("[0-9]{2}-[0-9]{1,10}", name):
            raise ValueError("Invalid training game")
        folder = root / name
    else:
        folder = root / "check" / f"{role}-{index:02d}"
    if row["verified"] is not True or row["game"] != g or row != json.loads(_unit_file(folder / "receipt.json")):
        raise ValueError("League result mismatch")
    _unit_preflight(folder)
    stamp = _recording(folder, row)
    seat = row["seat"]
    raw = json.loads(_unit_file(folder / "match/results.jsonl"))
    if (raw["seed"] != g["seed"] or raw["bots"][seat] != "Learner" or raw.get("faults") or raw["timingFault"]
            or raw["stateHash"] != row["stateHash"] or raw["gameTimeFrames"] != row["frames_played"]
            or row["score"] != (.5 if raw["winner"] is None else float(raw["winner"] == seat))
            or (g["kind"] == "brutal" and not raw["nativeBrutalVerified"])):
        raise ValueError("Mismatched league replay")
    country = ice_highlights.COUNTRIES[g["side"]]
    kind = g["kind"]
    enemy = (f"brutal-{country}" if kind == "brutal" else
             {"past": "Past policy", "self": "Self-play", "script": "Script",
              "easy": "Easy", "medium": "Medium"}[kind] + " · " + country.title())
    proof = dict(row, p1_seat=seat, seed=g["seed"])
    meta = dict(id=f"{label}_{role}-{index:02d}", source="league", role="league-" + role,
                recorded_at=stamp, map=g["map"], swap=g["swap"], seed=g["seed"], score=row["score"],
                waypoint=raw["waypoints"][seat], enemy=enemy, frames_played=row["frames_played"],
                tech=own_tech(folder, proof, "Learner"))
    return folder, proof, meta


def _league_records(root, training):
    folder = root if training else root / "check"
    plan = json.loads(_unit_file(folder / "plan.json"))
    report = json.loads(_unit_file(folder / ("result.json" if training else "results.json"), 1 << 20))
    entries = report["rows" if training else "pairs"]
    if len(plan["games"]) != len(entries) or not 1 <= len(entries) <= 99:
        raise ValueError("Incomplete league report")
    return plan, entries


def league_games():
    games = []
    for root in (RUNS / "league-pilot").glob("*"):
        if not re.fullmatch("[a-z0-9-]{1,48}", root.name):
            continue
        for training in (True, False):
            try:
                plan, entries = _league_records(root, training)
                for index, entry in enumerate(entries):
                    for role in (("train",) if training else ("parent", "candidate")):
                        row = entry if training else entry[role]
                        games.append(_league_entry(root.name, role, index, plan, row)[2])
            except (OSError, KeyError, ValueError, TypeError, IndexError, AttributeError):
                continue
    return games


def league_recorded(key):
    label, role, index = re.fullmatch(LEAGUE_ID, key).groups()
    idx = int(index)
    plan, entries = _league_records(RUNS / "league-pilot" / label, role == "train")
    row = entries[idx] if role == "train" else entries[idx][role]
    folder, proof, _ = _league_entry(label, role, idx, plan, row)
    _unit_file(folder / "steps.dat", _UNIT_LIMIT, proof["trajectory"])
    return folder, proof


def _unit_receipt(source, key):
    """Accept the same local fixtures as Watch. Never open a browser-supplied filename."""
    if source in ("qualification", "transfer", "development", "challenge") and catalog.source(key) == source:
        root = catalog.folder(RUNS, key)
        dev = source == "development"
        row = json.loads(_unit_file((root if dev else root / "records") / (key + ".json")))
        game = row["game"] if dev else row
        folder = root / row["folder"]
        if (folder.parent != (root if dev else root / "games") / key
                or not re.fullmatch("[a-f0-9]{10,12}", folder.name)
                or (dev and row["nativeBrutalVerified"] is not True)
                or (not dev and row["id"] != key)
                or f"{game['seed']}-{int(game['swap'])}" != key):
            raise ValueError("Invalid evaluation receipt")
        _unit_preflight(folder)
        row = dict(row, seed=game["seed"])
    elif source == "league" and re.fullmatch(LEAGUE_ID, key):
        folder, row = league_recorded(key)
    elif source == "squad-guard" and re.fullmatch(formation_replays.KEY, key):
        folder, row = formation_replays.recorded(key)
    elif source == "pilot-trials" and re.fullmatch(pilot_replays.KEY, key):
        folder, row = pilot_replays.recorded(key)
    elif source in TRAINING_RUNS and re.fullmatch(training_replays.KEY, key):
        root = training_root(source)
        _unit_preflight(root / "games" / key)
        folder, row = training_replays.recorded(root, key)
    elif source == "highlight" and re.fullmatch(r"[1-9][0-9]{5,8}-[01]", key):
        if key == "610065-1":
            folder = RUNS / "campaign/games/0005-09-0c6661"
            proof = json.loads(_unit_file(folder / "verified-win.json"))
            if proof["record"]["stateHash"] != "f7fae7960e57a7ba":
                raise ValueError("Unknown training highlight")
        else:
            proof = json.loads(_unit_file(RUNS / "campaign/highlights" / (key[:-2] + ".json")))
            folder = Path(proof["record"]["out"])
            if folder.parent != RUNS / "campaign/games" or not re.fullmatch("[0-9]{4}-[0-9]{2}-[a-f0-9]{6}", folder.name):
                raise ValueError("Unknown training highlight")
        _unit_preflight(folder)
        if key != "610065-1" and ice_highlights.recorded(int(key[:-2]), key[-1] == "1") != folder:
            raise ValueError("Unverified training highlight")
        row = dict(proof["record"], verified=proof["verified"], evidence=proof["evidence"],
                   trajectory=proof.get("trajectory"))
    else:
        if source == "ice-v2" and re.fullmatch(V2_GAME_ID, key):
            folder, verify = RUNS / "ice-v2/games" / key, lambda: ice_replay(RUNS, key)
        elif source == "ice-team" and re.fullmatch(ice_team.KEY, key):
            folder, verify = RUNS / "ice-team" / key, lambda: ice_team.recorded(key)
        elif source == "squad-trials" and re.fullmatch(TRIAL_ID, key):
            folder, verify = RUNS / source / key[:10] / key[11:], lambda: trial_replay(RUNS, key)
        elif source == "short-game" and re.fullmatch(SURRENDER_ID, key):
            folder, verify = RUNS / source / key[:10] / key[11:], lambda: surrender_replay(key)
        elif source == "field-trials" and re.fullmatch(field_replays.KEY, key):
            panel, fixture = key.split("_")
            folder, verify = RUNS / source / panel / fixture, lambda: field_replays.recorded(key)
        else:
            raise ValueError("Unknown replay source")
        receipt = "receipt.json" if source in ("field-trials", "short-game") else "result.json"
        row = json.loads(_unit_file(folder / receipt))
        _unit_preflight(folder)
        if row.get("trajectory") or row.get("steps"):
            _unit_path(folder / "steps.dat", _UNIT_LIMIT)
        if verify() != folder:
            raise ValueError("Replay does not match the selected receipt")
        if source == "field-trials":
            row["seed"] = row["game"]["seed"]
        if source == "short-game":  # Approved proof contains the complete original receipt.
            row.update(verified=True, trajectory=row["steps"])
    if row.get("verified") is not True or row.get("fault") or not folder.is_relative_to(RUNS):
        raise ValueError("Unverified replay")
    _recording(folder, row)
    return folder, row


def _unit_peaks(folder, row, frames, seen):
    """Read just the friendly aggregate features in agent/features.hpp, never the foe rows."""
    if not row.get("trajectory"):
        return None, {}
    buf = _unit_file(folder / "steps.dat", _UNIT_LIMIT, row["trajectory"])
    stride = {b"RA2TRA01": 4658 * 4, b"RA2TRA02": V2_RECORD_BYTES}[buf[:8]]
    count, tail = divmod(len(buf) - 8, stride)
    if tail or not 1 <= count <= 4096:
        raise ValueError("Incomplete observations")
    last, intervals = None, set()
    maxima = dict.fromkeys(("miners", "buildings", "infantry", "armor", "factories"), 0)
    for offset in range(8, len(buf), stride):
        x = struct.unpack_from("<15f", buf, offset)
        clock = round(x[0] * 30000)
        if clock > frames or (last is None and clock != 0):
            raise ValueError("Observation outside game")
        if last is not None:
            if clock - last not in range(16, 129, 16):
                raise ValueError("Invalid sample interval")
            intervals.add(clock - last)
        last = clock
        for key, index in zip(maxima, (8, 9, 11, 13, 14)):
            value = x[index] / (0.33 if index == 14 else 0.1)
            if not 0 <= value < 4096 or abs(value - round(value)) > 0.1:
                raise ValueError("Invalid unit feature")
            maxima[key] = max(maxima[key], round(value))
    # The features do not distinguish types within a group. Attribute a peak
    # to an individual type only if this was the sole member seen all game.
    peaks = {}
    for group, codes in (("miners", {"HARV", "CMIN", "SMIN", "YAREFN"}),
                         ("armor", {"HTNK", "MTNK", "LTNK", "APOC"}),
                         ("factories", {"GAWEAP", "NAWEAP", "YAWEAP"})):
        observed = seen & codes
        if len(observed) == 1 and maxima[group]:
            peaks[observed.pop()] = maxima[group]
    return dict(maxima, count=count, interval_frames=intervals.pop() if len(intervals) == 1 else None), peaks


# VERA interns the ordered infantry, vehicle and structure registries after map
# objects. The IDs are local to a match. Only decode known stock YR layouts,
# using the Tesla Reactor as origin and requiring independent, seen anchors.
# Each map hash identifies shifts for early infantry, late infantry, tanks,
# launchers, sentry guns and late structures, respectively. Unknowns stay null.
_STOCK_LAYOUTS = {
    "1098b6556114e5a6": (0, 0, 0, 0, 0, 0),  # Ice
    "47f9f309c1377930": (0, 0, 0, 0, 0, 0),  # Piece of Dune
    "c60aee4317c1fcea": (0, 0, 0, 0, 0, 0),
    "933a637e1030ad1b": (0, 0, 0, 0, 0, None),
    "fda257a6b0cdf0a9": (0, 0, 0, 0, 0, -2),
    "054179d2a6f783b1": (0, 0, 0, 0, 0, -2),
    "bf66f8ea4ca023cc": (1, 0, 0, 0, -1, -1),
    "29e0211b44f4172e": (16, 16, 6, 5, 0, -1),
    "f72fb392f0c7ffda": (8, 8, 8, 6, 0, -1),
}


def _unit_queues(replay, info, owner, seen, orders):
    """Count issued QueueProduction commands. A request can fail, be canceled or remain queued."""
    if not orders:
        return Counter()
    layout = _STOCK_LAYOUTS.get(info["startup"]["map_sha256"][:16])
    if not layout or info["header"]["version"] != 7:
        return None
    pattern = (rb'\{"owner":' + str(owner).encode() +
               rb',"execute_tick":[0-9]+,"payload":\{"QueueProduction":\{"type_id":([0-9]{1,8})\}\}\}')
    ids = Counter(int(m[1]) for m in re.finditer(pattern, replay))
    if (sum(ids.values()) != orders or not {"NAPOWR", "NAHAND", "NAREFN"} <= seen):
        return None
    origin = next(iter(ids))
    if not {origin + 2, origin + 6} <= ids.keys():
        return None
    early, late, tank, launcher, sentry, tech = layout
    offsets = {
        -167 + early: "E2", -160 + early: "DESO", -159 + early: "DOG",
        -143 + late: "FLAKT", -141 + late: "SENGINEER", -102 + tank: "HARV",
        -101 + tank: "APOC", -100 + tank: "HTNK", -89 + launcher: "V3",
        -86 + launcher: "HTK", 0: "NAPOWR", 1: "NATECH", 2: "NAHAND",
        4: "NARADR", 5: "NAWEAP", 6: "NAREFN", 11 + sentry: "NALASR", 15: "NAIRON",
    }
    if tech is not None:
        offsets.update({44 + tech: "TESLA", 45 + tech: "NAMISL", 56 + tech: "NANRCT", 58 + tech: "NAFLAK"})
    if any(code - origin not in offsets for code in ids):
        return None
    counts = Counter({offsets[code - origin]: n for code, n in ids.items()})
    # Conscripts may emerge from a destroyed building without a queue order.
    if not (seen & {"DOG", "DESO", "HTNK"}) <= counts.keys():
        return None
    return counts


def replay_units(source, key):
    folder, row = _unit_receipt(source, key)
    evidence = row["evidence"]
    raw = json.loads(_unit_file(folder / "match/results.jsonl", 1 << 20, evidence["match/results.jsonl"]))
    seat = row.get("p1_seat", "p1")
    if (seat not in ("p1", "p2") or raw["bots"][seat] not in ("Iraq", "Learner", "candidate")
            or raw["seed"] != row["seed"] or raw["stateHash"] != row.get("stateHash", raw["stateHash"])):
        raise ValueError("Unexpected replay seat")
    index = int(seat[1]) - 1
    units, buildings = raw["seenUnitTypes"][index], raw["seenBuildingTypes"][index]
    if (not isinstance(units, list) or not isinstance(buildings, list) or len(units) + len(buildings) > 512
            or any(not re.fullmatch(r"[A-Z0-9_]{1,32}", code) for code in units + buildings)):
        raise ValueError("Invalid own type list")
    units, buildings = set(units), set(buildings)
    seen = units | buildings
    replay = _unit_file(folder / REPLAY, _UNIT_LIMIT, evidence[REPLAY])
    # The sealed replay is compact JSON. Skip the very large tick array rather
    # than turning each unit command and hash into a separate Python object.
    start, end = replay.find(b',"ticks":['), replay.rfind(b',"ending":')
    if not 0 < start < 512 * 1024 or not start < end or len(replay) - end > 64 * 1024:
        raise ValueError("Unexpected replay format")
    info = json.loads(replay[:start] + replay[end:])
    blueprint = info["startup"]["blueprint"]
    waypoint = raw["waypoints"][seat]
    human, = [h for h in blueprint["humans"] if h["raw_slot_index"] == index]
    if (human["name"] != raw["bots"][seat] or human["slot"]["start_position"]["Position"] != waypoint
            or info["header"]["seed"] != raw["seed"] or f"{info['ending']['state_hash']:016x}" != raw["stateHash"]):
        raise ValueError("Replay identity changed")
    owner = blueprint["admitted"]["start_slot_houses"][str(waypoint)]
    if type(owner) is not int or not 0 <= owner < 65536:
        raise ValueError("Invalid house")
    terminal = info["ending"].get("terminal_score_snapshot") or {}
    stats = next((r for r in terminal.get("rows", []) if r["owner"] == owner), {})
    orders = raw["ordersByKind"][index]
    totals = {k: stats.get(k) for k in ("built", "kills", "losses")}
    totals.update(queued=orders.get("produce", 0), placed=orders.get("place", 0))
    if any(v is not None and (type(v) is not int or not 0 <= v <= 10**7) for v in totals.values()):
        raise ValueError("Invalid totals")
    queued = _unit_queues(replay, info, owner, seen, totals["queued"])
    totals["miners"] = None if queued is None else sum(queued[code] for code in _UNIT_CODES["Miner"])
    if queued:
        for code in queued:
            (buildings if _UNIT_NAMES[code][1] in ("Building", "Defense") else units).add(code)
    samples, peaks = _unit_peaks(folder, row, raw["gameTimeFrames"], seen)

    def rows(types):
        result = []
        for code in sorted(types):
            name, kind = _UNIT_NAMES.get(code, (code, "Building" if code in buildings else "Other"))
            result.append(dict(code=code, name=name, kind=kind, seen=code in seen,
                               queued=None if queued is None else queued[code], peak=peaks.get(code)))
        return result

    return dict(source=source, id=key, seat=seat, units=rows(units), buildings=rows(buildings),
                totals=totals, samples=samples)


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_POST(self):
        # Same-origin actions on a fixed set of runs. The browser never supplies a file path.
        control = re.fullmatch(
            rf"/api/training/([a-z0-9-]+)/({pause_control.TOKEN})/(pause|resume)", self.path)
        host = self.headers.get("Host")
        if (
            host not in (f"127.0.0.1:{self.server.server_port}", f"localhost:{self.server.server_port}")
            or self.headers.get("Origin") != "http://" + host
            or self.headers.get("X-SuperAI") != ("training" if control else "watch")
            or self.headers.get("Content-Length", "0") != "0"
            or "Transfer-Encoding" in self.headers
        ):
            return self.send_error(403)
        if control:
            try:
                with self.server.stream.lock:
                    folder = training_root(control[1])
                    live = json.loads(_unit_file(folder / "live.json", 65536))
                    pause_control.request(folder, live, control[2], control[3])
                    self.server.stream.updated = 0
            except (OSError, KeyError, ValueError, TypeError, AttributeError, RuntimeError):
                return self.send_error(409, "Training session changed or unavailable")
            self.send_response(204)
            self.end_headers()
            return
        match = re.fullmatch(
            r"/watch/(qualification|transfer|development|challenge)/([0-9]{9,10}-[01])", self.path
        )
        highlight = self.path == "/watch/highlight/610065-1"
        standard = re.fullmatch(r"/watch/highlight/([1-9][0-9]{5,8})-([01])", self.path)
        if standard and not (RUNS / "campaign/highlights" / (standard[1] + ".json")).is_file():
            standard = None
        ice = re.fullmatch(rf"/watch/ice-v2/({V2_GAME_ID})", self.path)
        exhibition = re.fullmatch(rf"/watch/ice-team/({ice_team.KEY})", self.path)
        trial = re.fullmatch(rf"/watch/squad-trials/({TRIAL_ID})", self.path)
        gem = re.fullmatch(rf"/watch/gem-play/({gem_replays.KEY})", self.path)
        surrender = re.fullmatch(rf"/watch/short-game/({SURRENDER_ID})", self.path)
        field = re.fullmatch(rf"/watch/field-trials/({field_replays.KEY})", self.path)
        squad = re.fullmatch(rf"/watch/squad-guard/({formation_replays.KEY})", self.path)
        pilot = re.fullmatch(rf"/watch/pilot-trials/({pilot_replays.KEY})", self.path)
        training = re.fullmatch(rf"/watch/({'|'.join(TRAINING_RUNS)})/({training_replays.KEY})", self.path)
        league = re.fullmatch(rf"/watch/league/({LEAGUE_ID})", self.path)
        if not any((match, highlight, standard, ice, exhibition, trial, gem, surrender, field, squad, pilot, training, league)):
            return self.send_error(404)
        from showcase import recorded, ice_win
        import replay_viewer

        with self.server.viewer_lock:
            current = self.server.viewer
            if current is not None and current.poll() is None:
                return self.send_error(409)
            try:
                if highlight:
                    out = ice_win()
                elif standard:
                    out = ice_highlights.recorded(int(standard[1]), standard[2] == "1")
                elif ice:
                    out = ice_replay(RUNS, ice[1])
                elif exhibition:
                    out = ice_team.recorded(exhibition[1])
                elif trial:
                    out = trial_replay(RUNS, trial[1])
                elif surrender:
                    out = surrender_replay(surrender[1])
                elif field:
                    out = field_replays.recorded(field[1])
                elif squad:
                    out, _ = formation_replays.recorded(squad[1])
                elif pilot:
                    out, _ = pilot_replays.recorded(pilot[1])
                elif training:
                    out, _ = training_replays.recorded(training_root(training[1]), training[2], verify=True)
                elif league:
                    out, _ = league_recorded(league[1])
                elif gem:
                    out = gem_replays.recorded(RUNS,gem[1])
                elif catalog.source(match[2]) != match[1]:
                    return self.send_error(404)
                else:
                    out = recorded(catalog.folder(RUNS, match[2]), match[2])
                self.server.viewer = replay_viewer.watch(out)
            except (OSError, KeyError, ValueError, TypeError, IndexError, AttributeError, RuntimeError):
                return self.send_error(422)
        self.send_response(204)
        self.end_headers()

    def do_GET(self):
        if self.headers.get("Host") not in (
            f"127.0.0.1:{self.server.server_port}",
            f"localhost:{self.server.server_port}",
        ):
            return self.send_error(403)
        path = urlsplit(self.path).path
        if path == "/api/status":
            try:
                body, kind = self.server.stream.get(), "application/json"
            except (OSError, ValueError, TypeError, KeyError, IndexError, AttributeError, RuntimeError, OverflowError) as exc:
                print("Status snapshot failed", repr(exc), flush=True)
                return self.send_error(503, "Status unavailable. Open /live for the direct training view.")
        elif path == "/live":
            body, kind = live_page(), "text/html"
        elif path in {f"/api/{name}/elo" for name in training_replays.PAIRED_RUNS}:
            # Rebuilding from new receipts should never block the live status stream.
            if not _ELO_LOCK.acquire(blocking=False):
                return self.send_error(429)
            try:
                import ice_elo
                stats = ice_elo.snapshot(training_root(TRAINING_PREFIXES[path.split("/")[2]]))
                if not isinstance(stats, dict) or not isinstance(stats.get("rows"), list):
                    raise ValueError("Invalid Elo report")
                body = json.dumps(stats, allow_nan=False, separators=(",", ":")).encode("utf-8")
                kind = "application/json"
            except (ImportError, OSError, KeyError, ValueError, TypeError, IndexError, RuntimeError,
                    AttributeError, OverflowError):
                return self.send_error(503)
            finally:
                _ELO_LOCK.release()
        elif path == "/api/field-replays":
            rows = field_replays.games(own_tech) + formation_replays.games(own_tech) + pilot_replays.games(own_tech)
            body = json.dumps(rows, allow_nan=False).encode("utf-8")
            kind = "application/json"
        elif match := re.fullmatch(rf"/api/training-replays/(?:({'|'.join(TRAINING_PREFIXES)})/)?([0-9]{{1,4}})", path):
            try:
                source = TRAINING_PREFIXES[match[1]] if match[1] else "training"
                page = training_page(source, int(match[2]))
                body = json.dumps(page, allow_nan=False).encode("utf-8")
                kind = "application/json"
            except (OSError, KeyError, ValueError, TypeError, IndexError, RuntimeError):
                return self.send_error(422)
        elif match := re.fullmatch(r"/api/units/([a-z0-9-]{1,20})/([A-Za-z0-9_-]{1,100})", path):
            if not _UNIT_LOCK.acquire(blocking=False):
                return self.send_error(429)
            try:
                body = json.dumps(replay_units(match[1], match[2]), allow_nan=False).encode("utf-8")
                kind = "application/json"
            except (OSError, KeyError, TypeError, IndexError, ValueError, OverflowError, RuntimeError, AttributeError):
                return self.send_error(422)
            finally:
                _UNIT_LOCK.release()
        elif path in PUBLIC:
            file, kind = PUBLIC[path]
            body = (ROOT / "web" / file).read_bytes()
        else:
            return self.send_error(404)
        self.send_response(200)
        self.send_header("Content-Type", kind + "; charset=utf-8")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header(
            "Content-Security-Policy",
            "default-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data:; frame-ancestors 'none'; base-uri 'none'; object-src 'none'",
        )
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        try:
            self.wfile.write(body)
        except (ConnectionError, TimeoutError):
            pass


class MonitorServer(ThreadingHTTPServer):
    # Windows allows duplicate listeners with SO_REUSEADDR. Reopening the
    # monitor should contact the existing process on this port.
    allow_reuse_address = False


def existing_monitor(port, live):
    # Only query loopback. Never follow redirects from another service.
    connection = HTTPConnection("127.0.0.1", port, timeout=2)
    try:
        connection.request("GET", "/live" if live else "/api/status")
        response = connection.getresponse()
        if response.status != 200:
            return False
        data = response.read(8 << 20)
        if live:
            return b"<title>SuperAI | Live Ice training</title>" in data
        status = json.loads(data)
        return isinstance(status, dict) and status.get("app") == "SuperAI"
    except (OSError, HTTPException, ValueError):
        return False
    finally:
        connection.close()


def bind_monitor(port, reopen=False, live=False):
    try:
        return MonitorServer(("127.0.0.1", port), Handler)
    except OSError as exc:
        if not port or (exc.errno not in (errno.EACCES, errno.EADDRINUSE, 10013, 10048)
                        and getattr(exc, "winerror", None) not in (10013, 10048)):
            raise
        if reopen and existing_monitor(port, live):
            return None
        print(f"Port {port} unavailable. Requesting a free local port.", flush=True)
        return MonitorServer(("127.0.0.1", 0), Handler)


def main():
    global LOCAL_OUT
    p = argparse.ArgumentParser()
    p.add_argument("--port", type=int, default=8766)
    p.add_argument("--open", action="store_true")
    p.add_argument("--live", action="store_true", help="Open the script-free training view")
    p.add_argument("--local-out", type=Path, help="Match the standalone ice_start.py --out directory")
    a = p.parse_args()
    LOCAL_OUT = a.local_out.resolve() if a.local_out else None
    if not 0 <= a.port <= 65535:
        p.error("Choose port 0 for automatic selection or a port between 1 and 65535.")
    try:
        server = bind_monitor(a.port, a.open, a.live)
    except OSError as exc:
        p.error(f"Could not start a local HTTP listener. {exc}")
    port = a.port if server is None else server.server_port
    url = f"http://127.0.0.1:{port}/"
    page = url + ("live" if a.live else "#training")
    if server is None:
        print("Opening existing monitor", page, flush=True)
        webbrowser.open(page)
        return
    with server:
        server.viewer = None
        server.viewer_lock = threading.Lock()
        server.stream = Stream()
        print("SuperAI monitor", page, "   Ctrl+C to stop", flush=True)
        print("Direct training view", url + "live", flush=True)
        if a.open:
            threading.Thread(target=webbrowser.open, args=(page,), daemon=True).start()
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
