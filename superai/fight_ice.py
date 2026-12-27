"""Play an offline game on Heck Freezes Over against the released Iraq policy."""
import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import re
import secrets
import subprocess
import sys
import tempfile

import arena
from checkpoint_sync import digest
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


def prepare(args):
    _, policy, book = player(args.version)
    import tactical_player
    actor = tactical_player.actor()
    seed = secrets.randbelow(2**31-1) + 1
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
    # The isolated client records a draw before using VERA's normal leave path.
    env["VERA20K_SPAWN_LEAVE_AT_FRAME"] = str(arena.FRAME_LIMIT)
    env.pop("ICE_TEST_MATCH", None)
    env.pop("VERA20K_SPAWN_HIDDEN_WINDOW", None)
    if args.smoke:
        env.update(ICE_TEST_MATCH="1", VERA20K_SPAWN_HIDDEN_WINDOW="1",
                   VERA20K_SPAWN_LEAVE_AT_FRAME=str(args.smoke))
    return folder, env


def verdict(raw, returncode):
    codes = {"quit": 0, "won": 10, "lost": 11, "draw": 12}
    frames = raw["frames"]
    outcome = raw["result"]
    if (type(frames) is not int or frames < 0 or raw["mode"] != "single"
            or returncode != raw["exit_code"] or codes.get(outcome) != returncode
            or (outcome == "draw" and frames < arena.FRAME_LIMIT)
            or (outcome == "quit" and frames >= arena.FRAME_LIMIT)):
        raise ValueError("Invalid offline result")
    return dict(result=outcome, frames=frames, frame_limit=arena.FRAME_LIMIT,
                reason="maxFrames reached" if outcome == "draw" else "native")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--from", choices=sorted(RELEASES), default=max(RELEASES), dest="version")
    parser.add_argument("--side", type=int, choices=range(10), default=6,
                        help=", ".join(f"{i} {name}" for i, name in enumerate(COUNTRIES)))
    parser.add_argument("--reverse", action="store_true", help="Swap the two starts")
    parser.add_argument("--speed", type=int, choices=range(7), default=2)
    parser.add_argument("--smoke", type=int, default=0, help="Invisible test match, leave at this frame")
    args = parser.parse_args()
    if not 0 <= args.smoke < arena.FRAME_LIMIT:
        parser.error(f"--smoke must be between 0 and {arena.FRAME_LIMIT - 1}")
    if not arena.HOST.is_file() or not arena.GAME.is_dir():
        parser.error("Run setup.ps1 with -Ice first to configure Arena and your game data.")
    if not build.ready():
        print("Building the separate VERA20K client and Iraq opponent...", flush=True)
        subprocess.run(["powershell.exe", "-NoProfile", "-ExecutionPolicy", "RemoteSigned", "-File",
                        str(arena.ROOT / "fight/build.ps1")], check=True)
    folder, env = prepare(args)
    print(f"Heck Freezes Over | {COUNTRIES[args.side]} vs Iraq 8M {args.version} | "
          f"Draw at {arena.FRAME_LIMIT:,} frames | {folder}", flush=True)
    command = [build.CLIENT, "-SPAWN", "-WIN"]
    with (folder / "client.log").open("wb") as log:
        result = subprocess.run(command, cwd=folder, env=env, stdout=log, stderr=subprocess.STDOUT,
                                timeout=210 if args.smoke else None)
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
        print("Verified a live opponent through frame", max(ticks), "with result", raw["result"])
    else:
        report = verdict(raw, result.returncode)
        report.update(checkpoint=args.version, side=COUNTRIES[args.side], reverse=args.reverse)
        (folder / "challenge.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"Result: {report['result']} at frame {report['frames']:,}")
        if report["result"] == "draw" and sys.stdin.isatty():
            input("Frame limit reached. Press Enter to close.")
    print("Match files", folder)


if __name__ == "__main__":
    main()
