"""Independently verify standard Ice training wins without editing the PPO records."""

import argparse
import json
from pathlib import Path
import re

import arena
import benchmark
from duel import RUNS, digest, write
import match_slots

ROOT = RUNS / "campaign"
INDEX = ROOT / "highlights"
COUNTRIES = ("america", "korea", "france", "germany", "britain", "libya", "iraq", "cuba", "russia", "yuri")


def load(path):
    return json.loads(path.read_bytes())


def locate(version, seed):
    if type(version) is not int or not 1 <= version <= 9999 or type(seed) is not int:
        raise ValueError("Invalid training reference")
    source = ROOT / f"v{version:04d}.json"
    row, = [r for r in load(source)["games"] if r["seed"] == seed]
    game = Path(row["out"]).resolve(strict=True)
    if (game.parent != ROOT / "games" or not re.fullmatch(f"{version:04d}-[0-9]{{2}}-[a-f0-9]{{6}}", game.name)
            or row["map"] != "ice" or row["score"] != 1 or row["enemy"] != "native-brutal"
            or row["policy"] != digest(ROOT / f"v{version-1:04d}.bin")
            or {k: v for k, v in row.items() if k != "army_progress"} != load(game / "result.json")):
        raise ValueError("Not a committed Ice training victory")
    raw = arena._results(game)
    cfg = load(game / "match/engine/round-1.json")
    starts = [6, 0] if row["swap"] else [0, 6]
    if (raw.get("faults") or raw.get("timingFault") or raw["status"] != "finished"
            or raw["winner"] != "p1" or raw["seed"] != seed or raw["stateHash"] != row["stateHash"]
            or raw["gameTimeFrames"] != row["frames_played"] or not raw["nativeBrutalVerified"]
            or cfg["map"] != "XMP32S8.MAP" or cfg["seed"] != seed
            or [p["startWaypoint"] for p in cfg["seats"]] != starts
            or [p["side"] for p in cfg["seats"]] != [6, row["enemy_side"]]
            or [p["name"] for p in cfg["seats"]] != ["Learner", "native-brutal"]):
        raise ValueError("Incorrect training result")
    return game, row


def receipt(game, row, version):
    raw = arena._results(game)
    manifest = load(game / "match/manifest.json")
    lines = [s for s in (game / "verify.log").read_text().splitlines() if s.startswith("verified ")]
    expected = dict(status="finished", winners=["p1"], mapSha256=manifest["mapSha256"],
                    rulesHash=manifest["roundHashes"]["1"]["rulesHash"])
    if (len(lines) != 2 or json.loads(lines[0].removeprefix("verified stock ")) != expected
            or not lines[1].endswith(f" final_tick={row['frames_played']} hash={raw['stateHash']}")):
        raise ValueError("Missing stock replay confirmation")
    return dict(verified=True, version=version, record=row, evidence=benchmark._evidence(game),
                verifier=digest(arena.HOST), trajectory=digest(game / "steps.dat"))


def verify(version, seed):
    game, row = locate(version, seed)
    dest = INDEX / f"{seed}.json"
    if dest.exists():
        return recorded(seed)
    if not (game / "verify.log").exists():
        with match_slots.slot():
            if not arena.verify_replay(game, timeout=900):
                raise ValueError("Could not verify training replay")
    data = receipt(game, row, version)
    INDEX.mkdir(parents=True, exist_ok=True)
    write(dest, data)
    return recorded(seed)


def recorded(seed, swap=None):
    if type(seed) is not int or not 0 <= seed < 10**9:
        raise ValueError("Invalid seed")
    data = load(INDEX / f"{seed}.json")
    game, row = locate(data["version"], seed)
    if (swap is not None and row["swap"] is not swap) or receipt(game, row, data["version"]) != data:
        raise ValueError("Training highlight evidence changed")
    return game


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("version", type=int)
    parser.add_argument("seed", type=int)
    parser.add_argument("--watch", action="store_true")
    args = parser.parse_args()
    path = verify(args.version, args.seed)
    print("Verified", path)
    if args.watch:
        import replay_viewer
        raise SystemExit(replay_viewer.watch(path).wait())
