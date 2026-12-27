"""Play on Heck Freezes Over against a released or locally synced Iraq policy."""
import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import re
import secrets
import subprocess
import sys
import threading
import tempfile

import arena
from checkpoint_sync import digest, read_state, SyncError
from fight import build


RELEASES = json.loads((arena.ROOT / "windows/checkpoints.json").read_bytes())
COUNTRIES = ("America", "Korea", "France", "Germany", "Britain", "Libya", "Iraq", "Cuba", "Russia", "Yuri")
MAP_SHA = "1098b6556114e5a6da206efc9090852cca4c96c2b683a399cd05aae75a416fa7"


def player(version):
    spec = RELEASES[version]
    paired = arena.ROOT / "runs/ice-pairs"
    if (paired / "state.json").is_file():
        journal = json.loads((paired / "state.json").read_bytes())
        policy = paired / (version + ".bin")
        book = policy.with_suffix(".book")
        actor = Path(journal["settings"]["battle_actor"])
        if (policy.is_file() and book.is_file() and actor.is_file()
                and digest(policy) == spec["policy"] and digest(book) == spec["ice-8m.book"]
                and digest(actor) == journal["settings"]["player"]):
            return actor, policy, book
    pointer = arena.RUNTIME / "ice-actor.txt"
    if not pointer.is_file():
        raise RuntimeError("Run setup.ps1 with -Ice to build the 8M player before starting a challenge.")
    actor = Path(pointer.read_text(encoding="utf-8-sig").strip()).resolve(strict=True)
    subprocess.run(["powershell.exe", "-NoProfile", "-ExecutionPolicy", "RemoteSigned", "-File",
                    str(arena.ROOT / "windows/ice-model.ps1"), "-Version", version], check=True)
    source = arena.ROOT / f"runs/hf-{version}/ice-8m.pt"
    book = source.with_suffix(".book")
    policy = build.BASE / (version + ".bin")
    if not policy.exists() or digest(policy) != spec["policy"]:
        from ice_start import StarterLearner
        import torch
        torch.set_num_threads(2)
        with tempfile.TemporaryDirectory(dir=build.BASE) as tmp:
            export = Path(tmp) / "actor.bin"
            StarterLearner("cpu", 1).load(source).export(export)
            if digest(export) != spec["policy"]:
                raise ValueError("Checkpoint does not reproduce the released player")
            export.replace(policy)
    return actor, policy, book


def pool_player():
    """Freeze a single contributor snapshot, even if the next round arrives mid-game."""
    root = arena.RUNTIME / "ice-contributor"
    pointer = root / "latest.json"
    if not pointer.is_file():
        raise ValueError("No synced player. Join the Ice training pool and sync a network first.")
    if pointer.resolve(strict=True) != pointer or pointer.stat().st_size > 4096:
        raise ValueError("Invalid contributor snapshot path or size")
    pin = json.loads(pointer.read_bytes())
    return _snapshot(pin, root / "networks")


def latest_player(league):
    """Use one committed local training round. Never read or load optimizer data."""
    root = arena.ROOT / "runs" / ("ice-remote-" + league)
    if not (root / "state.json").is_file():
        raise ValueError(f"No local training journal for {league}. Run Fight-Ice.cmd for the release.")
    state = read_state(root)
    version = state["version"]
    if version < 1:
        raise ValueError("Wait for the first complete training round or run Fight-Ice.cmd for the release.")
    row = state["history"][-1]
    if (row["version"] != version or row["stage"] != "ppo"
            or row["verified_games"] != 32 or row["episodes"] != 32 or row["ice_games"] != 32
            or row["sha256"] != state["sha256"] or row["book_sha256"] != state["book_sha256"]):
        raise ValueError("Incomplete or inconsistent local training round")
    pin = dict(schema=1, version=version, policy=state["sha256"], book=state["book_sha256"],
               actor=state["settings"]["player"])
    return _snapshot(pin, root, f"v{version:04d}")


def _snapshot(pin, root, stem=None):
    import tactical_player
    if (not isinstance(pin, dict) or set(pin) != {"schema", "version", "policy", "book", "actor"}
            or type(pin["schema"]) is not int or pin["schema"] != 1
            or type(pin["version"]) is not int or pin["version"] < 0
            or any(not isinstance(pin[key], str) or not re.fullmatch("[0-9a-f]{64}", pin[key])
                   for key in ("policy", "book", "actor"))):
        raise ValueError("Invalid training snapshot")
    policy = root / ((stem or pin["policy"]) + ".bin")
    book = root / ((stem or pin["book"]) + ".book")
    if (any(not p.is_file() or p.resolve(strict=True) != p for p in (policy, book))
            or policy.stat().st_size != 31_388_700 or book.stat().st_size > 4096
            or digest(policy) != pin["policy"] or digest(book) != pin["book"]):
        raise ValueError("Missing or changed snapshot network or opening book.")
    with policy.open("rb") as stream:
        if stream.read(8) != b"RA2G1536":
            raise ValueError("Expected a network with the 8M architecture")
    tokens = book.read_bytes().split()
    if (len(tokens) != 8 or tokens[0] != b"RA2OPEN2" or not tokens[1].isdigit()
            or not 1 <= int(tokens[1]) <= 512 or not all(t.isalnum() for t in tokens[2:])):
        raise ValueError("Invalid opening book")
    # An independently built local player may have a different MSVC timestamp.
    # The pool's reference digest is provenance only, never an executable path.
    actor = tactical_player.actor()
    metadata = dict(version=pin["version"], policy_sha256=pin["policy"], book_sha256=pin["book"],
                    local_actor_sha256=digest(actor), reference_actor_sha256=pin["actor"])
    return actor, policy, book, metadata


def scenario(side, reverse, seed, speed):
    return f"""[Settings]
Name=Player
Scenario=spawnmap.ini
PlayerCount=1
AIPlayers=1
Side={side}
Color=2
Seed={seed}
GameMode=1
GameSpeed={speed}
SpecialHouseIsAlly=No
OfflineCheats=No
Credits=10000
UnitCount=0
TechLevel=10
ShortGame=Yes
Superweapons=Yes
MCVRedeploy=Yes
Bases=Yes
Crates=No
FogOfWar=No
AlliesAllowed=No
Ares=Off
[HouseHandicaps]
Multi2=0
[HouseCountries]
Multi2=6
[HouseColors]
Multi2=1
[SpawnLocations]
Multi1={6 if reverse else 0}
Multi2={0 if reverse else 6}
"""


def recovery(match):
    """Read one finished challenge. All new files go to a fresh, separate folder."""
    base = arena.ROOT / "runs/challenges"
    if match == "last-draw":
        for candidate in sorted(base.glob("*/challenge.json"), key=lambda p: p.stat().st_mtime_ns, reverse=True):
            if candidate.resolve() != candidate:
                continue
            try:
                meta = json.loads(candidate.read_bytes())
            except (ValueError, OSError):
                continue
            if isinstance(meta, dict) and meta.get("result") == "draw" and meta.get("reason") == "maxFrames reached":
                match = candidate.parent
                break
        else:
            raise ValueError("No past timed Ice challenge draw found")
    folder = Path(match)
    if len(folder.parts) == 1:
        folder = base / folder
    folder = folder.resolve(strict=True)
    if folder.parent != base:
        raise ValueError("Choose a match folder under runs\\challenges")
    info = json.loads((folder / "challenge.json").read_bytes())
    result = json.loads((folder / "spawn_result.json").read_bytes())
    count = info["frames"]
    if (info["result"] != "draw" or info["reason"] != "maxFrames reached"
            or type(count) is not int or not 0 < count == info["frame_limit"] <= 60000
            or result["frames"] != count or result["mode"] != "single"
            or result["result"] != "draw" or result["exit_code"] != 12
            or type(info["reverse"]) is not bool or digest(folder / "spawnmap.ini") != MAP_SHA):
        raise ValueError("Recovery requires a timed Ice challenge draw")
    files = list((folder / "replays").glob(f"replay_tick{count}_*.json"))
    if len(files) != 1 or files[0].resolve(strict=True) != files[0] or files[0].stat().st_size > 128 << 20:
        raise ValueError("Expected a single original challenge replay")
    data = files[0].read_bytes()
    log = json.loads(data)
    seed = log["header"]["seed"]
    side = COUNTRIES.index(info["side"])
    spawn = (folder / "spawn.ini").read_text(encoding="ascii")
    speeds = [i for i in range(7) if spawn == scenario(side, info["reverse"], seed, i)]
    if (not speeds or type(seed) is not int or not 0 < seed < 2**31
            or log["header"]["version"] != 7 or log["header"]["map_name"] != "spawnmap.ini"
            or log["startup"]["map_sha256"] != MAP_SHA or log["ending"]["terminal_score_snapshot"] is not None
            or log.get("initial_scenario_services") or len(log["ticks"]) != count + 1
            or any(t["tick"] != min(i, count) or t.get("arena_score_tail") or t.get("scenario_services")
                   for i, t in enumerate(log["ticks"], 1))):
        raise ValueError("The replay does not match this offline challenge")
    last, tail = log["ticks"][-2:]
    if (len(tail["commands"]) != 1 or tail["commands"][0]["execute_tick"] != count
            or tail["commands"][0]["payload"]["SynchronizedRecord"]["record"][0] != 19
            or tail["state_hash"] != log["ending"]["state_hash"]
            or type(last.get("state_hash")) is not int or last["state_hash"] == tail["state_hash"]):
        raise ValueError("No verified pre-exit frame followed by a forced leave")
    return dict(data=data, info=info, parent=folder.name, frame=count, hash=last["state_hash"],
                side=side, seed=seed, reverse=info["reverse"], speed=speeds[0])


def recovered_player(info):
    """Pin the actual weights from the original challenge, even after more training."""
    key = info["checkpoint"]
    if key in RELEASES:
        return key, None
    kind = "pool" if "pool" in info else "local"
    meta = info[kind]
    pin = dict(schema=1, version=meta["version"], policy=meta["policy_sha256"],
               book=meta["book_sha256"], actor=meta["reference_actor_sha256"])
    if kind == "pool":
        saved = _snapshot(pin, arena.RUNTIME / "ice-contributor/networks")
    else:
        league = key.split()[1]
        if league not in ("tactics", "v0047"):
            raise ValueError("Unknown local league")
        saved = _snapshot(pin, arena.ROOT / "runs" / ("ice-remote-" + league), f"v{pin['version']:04d}")
    if saved[3] != meta:
        raise ValueError("The original tactical build has changed")
    return key, saved


def show_progress(folder, stop):
    current = ""
    while not stop.wait(.75):
        try:
            message = (folder / "restore-progress.txt").read_text(encoding="utf-8")
        except OSError:
            continue
        if message and message != current:
            current = message
            if message.startswith("ready "):
                print("Verified the battlefield. Resuming live play.", flush=True)
                return
            print("Recovering", message, flush=True)


def prepare(args, pool=None, restored=None):
    if pool is not None:
        actor, policy, book, _ = pool
    else:
        _, policy, book = player(args.version)
        import tactical_player
        actor = tactical_player.actor()
    seed = restored["seed"] if restored else secrets.randbelow(2**31-1) + 1
    base = build.BASE / "checks" if args.smoke else arena.ROOT / "runs/challenges"
    folder = base / (datetime.now().strftime("%Y%m%d-%H%M%S") + f"-{seed}")
    folder.mkdir(parents=True)
    game_map = folder / "spawnmap.ini"
    subprocess.run([arena.HOST, "retail-map", "--name", "XMP32S8.MAP", "--ra2-dir", arena.GAME,
                    "--out", game_map], check=True, stdout=subprocess.DEVNULL)
    if digest(game_map) != MAP_SHA:
        raise ValueError("Expected the standard Ice map")
    (folder / "VERA.INI").write_text(f"[Paths]\nGameDir={arena.GAME}\nImportSettings=no\n[INI]\nProfile=yr\n",
                                     encoding="utf8")
    (folder / "spawn.ini").write_text(scenario(args.side, args.reverse, seed, args.speed), encoding="ascii")
    env = dict(arena._env(), ICE_CHALLENGE="1", ICE_BRIDGE=str(build.ADAPTER), ICE_ACTOR=str(actor),
               ICE_POLICY=str(policy), ICE_BOOK=str(book), ICE_LOG=str(folder / "opponent.log"))
    # A training cutoff must never silently terminate a human game.
    env.pop("ICE_RESUME_SHA", None)
    env.pop("VERA20K_SPAWN_LEAVE_AT_FRAME", None)
    if getattr(args, "timed", False):
        env["VERA20K_SPAWN_LEAVE_AT_FRAME"] = str(arena.FRAME_LIMIT)
    env.pop("ICE_DISPLAY_PROBE", None)
    env.pop("ICE_TEST_MATCH", None)
    env.pop("VERA20K_SPAWN_HIDDEN_WINDOW", None)
    if restored:
        source = folder / "resume.json"
        source.write_bytes(restored["data"])
        # VERA allocates an offscreen render target for HIDDEN_WINDOW at startup.
        # Showing that HWND later cannot turn it into a presentable game.
        env["ICE_RESUME_SHA"] = digest(source)
    if args.smoke:
        env.update(ICE_TEST_MATCH="1", VERA20K_SPAWN_LEAVE_AT_FRAME=str(args.smoke))
        if args.display_test:
            env["ICE_DISPLAY_PROBE"] = "1"
        else:
            env["VERA20K_SPAWN_HIDDEN_WINDOW"] = "1"
    return folder, env


def verdict(raw, returncode, frame_limit=None):
    codes = {"quit": 0, "won": 10, "lost": 11, "draw": 12}
    frames = raw["frames"]
    outcome = raw["result"]
    if (type(frames) is not int or frames < 0 or raw["mode"] != "single"
            or returncode != raw["exit_code"] or codes.get(outcome) != returncode
            or (outcome == "draw" and (frame_limit is None or frames < frame_limit))
            or (outcome == "quit" and frame_limit is not None and frames >= frame_limit)):
        raise ValueError("Invalid offline result")
    return dict(result=outcome, frames=frames, frame_limit=frame_limit,
                reason="maxFrames reached" if outcome == "draw" else "native")


def check_game_frame(path):
    """Verify that VERA's own post-recovery PCX contains a nonblank game frame."""
    pixels = path.read_bytes()
    if len(pixels) < 128 or pixels[:4] != b"\x0a\x05\x01\x08" or pixels[65] != 3:
        raise ValueError("Expected an RGB game screenshot")
    width = 1 + int.from_bytes(pixels[8:10], "little")
    height = 1 + int.from_bytes(pixels[10:12], "little")
    stride = int.from_bytes(pixels[66:68], "little")
    if not 0 < width <= stride:
        raise ValueError("Invalid PCX dimensions")
    count = 0
    levels = set()
    stream = iter(memoryview(pixels)[128:])
    for code in stream:
        length, value = (code & 63, next(stream, None)) if code >= 192 else (1, code)
        if length == 0 or value is None:
            raise ValueError("Incomplete PCX data")
        count += length
        levels.add(value)
    if count != height * stride * 3 or len(levels) < 32 or max(levels) - min(levels) < 64:
        raise ValueError("Blank or incomplete game frame")
    return width, height


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--from", choices=sorted(RELEASES), dest="version",
                        help=f"Published checkpoint (default {max(RELEASES)})")
    source.add_argument("--pool", action="store_true", help="Use the latest locally synced pool network")
    source.add_argument("--latest", choices=("tactics", "v0047"), nargs="?", const="tactics",
                        help="Use this PC's last completed tactical round or specify v0047 for the older league")
    source.add_argument("--resume", metavar="MATCH", help="Continue a timed challenge draw by folder or match ID")
    parser.add_argument("--timed", action="store_true", help="Opt in to the training draw at 60,000 frames")
    parser.add_argument("--side", type=int, choices=range(10), default=6,
                        help=", ".join(f"{i} {name}" for i, name in enumerate(COUNTRIES)))
    parser.add_argument("--reverse", action="store_true", help="Swap the two starts")
    parser.add_argument("--speed", type=int, choices=range(7), default=2)
    parser.add_argument("--smoke", type=int, default=0, help="Test match for this many frames (normally hidden)")
    parser.add_argument("--display-test", action="store_true",
                        help="With --resume and --smoke, verify a real window and capture a game frame")
    args = parser.parse_args(argv)
    if args.display_test and (not args.resume or args.smoke < 256):
        parser.error("Use --display-test with --resume MATCH --smoke 512")
    if not 0 <= args.smoke < arena.FRAME_LIMIT:
        parser.error(f"--smoke must be between 0 and {arena.FRAME_LIMIT - 1}")
    if not arena.HOST.is_file() or not arena.GAME.is_dir():
        parser.error("Run setup.ps1 with -Ice first to configure Arena and your game data.")
    pool = restored = None
    if args.resume:
        if args.timed:
            parser.error("Recovery continues without a time limit. Omit --timed.")
        try:
            restored = recovery(args.resume)
            args.side, args.reverse, args.speed = (restored[k] for k in ("side", "reverse", "speed"))
            checkpoint, pool = recovered_player(restored["info"])
            args.version = checkpoint
            args.pool = "pool" in restored["info"]
            if args.smoke:
                args.smoke += restored["frame"]
        except (ValueError, OSError, KeyError, TypeError, IndexError) as exc:
            parser.error(f"Cannot resume this match. {exc}")
    elif args.pool or args.latest:
        try:
            pool = pool_player() if args.pool else latest_player(args.latest)
        except (ValueError, OSError, KeyError, TypeError, SyncError) as exc:
            parser.error(str(exc))
        pin = pool[3]
        source_name = "pool" if args.pool else "local " + args.latest
        checkpoint = f"{source_name} v{pin['version']:04d} {pin['policy_sha256'][:12]}"
        if pin["local_actor_sha256"] != pin["reference_actor_sha256"]:
            print(f"Using local tactical build {pin['local_actor_sha256'][:12]} | "
                  f"{source_name.capitalize()} reference build {pin['reference_actor_sha256'][:12]}", flush=True)
    else:
        args.version = args.version or max(RELEASES)
        checkpoint = args.version
    if not build.ready():
        print("Building the separate VERA20K client and Iraq opponent...", flush=True)
        subprocess.run(["powershell.exe", "-NoProfile", "-ExecutionPolicy", "RemoteSigned", "-File",
                        str(arena.ROOT / "fight/build.ps1")], check=True)
    folder, env = prepare(args, pool, restored)
    limit = arena.FRAME_LIMIT if args.timed else None
    duration = f"Draw at {limit:,} frames" if limit else "No frame limit"
    print(f"Heck Freezes Over | {COUNTRIES[args.side]} vs Iraq 8M {checkpoint} | "
          f"{duration} | {folder}", flush=True)
    command = [build.CLIENT, "-SPAWN", "-WIN"]
    stop = threading.Event()
    if restored:
        print(f"Rebuilding {restored['parent']}. Controls unlock when the recovery percentage disappears.", flush=True)
        threading.Thread(target=show_progress, args=(folder, stop), daemon=True).start()
    try:
        with (folder / "client.log").open("wb") as log:
            result = subprocess.run(command, cwd=folder, env=env, stdout=log, stderr=subprocess.STDOUT,
                                    timeout=420 if args.smoke else None)
    finally:
        stop.set()
    if restored:
        if "another VERA20k instance" in (folder / "client.log").read_text(encoding="utf-8", errors="replace"):
            parser.error("Close the running VERA20K window first. Your original challenge is unchanged.")
        progress = folder / "restore-progress.txt"
        status = progress.read_text(encoding="utf-8") if progress.exists() else "No recovery receipt"
        if status != f"ready {restored['frame']} {restored['hash']:016x}":
            raise RuntimeError(f"{status}. See {folder}")
    path = folder / "opponent.log"
    trace = path.read_text(encoding="utf-8", errors="replace") if path.exists() else ""
    if result.returncode not in (0, 10, 11, 12) or not trace or "ERROR" in trace:
        console = (folder / "client.log").read_text(encoding="utf-8", errors="replace")
        if "another VERA20k instance" in console:
            parser.error("Close the running VERA20K game or replay window, then run Fight-Ice.cmd again.")
        raise RuntimeError(f"Challenge ended with code {result.returncode}. See logs in {folder}\n{trace[-400:]}")
    raw = json.loads((folder / "spawn_result.json").read_bytes())
    if args.smoke:
        ticks = [int(x) for x in re.findall(r"^tick=(\d+)", trace, re.M)]
        target = raw["frames"] if raw["result"] in ("won", "lost") else args.smoke
        if (not ticks or max(ticks) < target - 256 or (target > 256 and "NACNST" not in trace)
                or raw["exit_code"] != result.returncode or raw["frames"] < target):
            raise RuntimeError(f"Missing opponent progress. See {path}")
        if args.display_test:
            present = folder / "window-presented.txt"
            if not present.is_file() or present.read_text() != "presented":
                raise RuntimeError("The resumed game never presented to a display surface")
            width, height = check_game_frame(folder / "SCRN0000.pcx")
            print(f"Verified window presentation and a nonblank {width} x {height} game frame")
        print("Verified a live opponent through frame", max(ticks), "with result", raw["result"])
    else:
        report = verdict(raw, result.returncode, limit)
        if restored:
            report.update(resumed_from=restored["parent"], resume_frame=restored["frame"],
                          resume_hash=f"{restored['hash']:016x}", replay_sha256=env["ICE_RESUME_SHA"])
        report.update(checkpoint=checkpoint, side=COUNTRIES[args.side], reverse=args.reverse)
        if pool is not None:
            report["pool" if args.pool else "local"] = pool[3]
        (folder / "challenge.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"Result: {report['result']} at frame {report['frames']:,}")
        if limit and report["result"] == "draw" and sys.stdin.isatty():
            input("Frame limit reached. Press Enter to close.")
    print("Match files", folder)


if __name__ == "__main__":
    main()
