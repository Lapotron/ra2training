"""Isolated exhibition on standard Ice against a single allied native Brutal team."""

import argparse
import json
import re
import uuid
from pathlib import Path

import arena
import benchmark
import ice_runner
from duel import RUNS, digest, write
from match_slots import slot

# One seed per repetition. Rotate all eight starts with the same opponent roster.
BASE = 910_700_000
SIDES = (0, 6, 9, 1, 8, 9, 4)
ROOT = RUNS / "ice-team"
KEY = r"ice7-[0-7]-[0-9]{9}-[a-f0-9]{8}"
ICE = arena.MAPS["ice"][0]
PROOF = {
    "nonPassiveHouses": 8,
    "human": False,
    "difficulty": "hard",
    "commandDriven": False,
}
STOCK = {
    "rules": "full",
    "startingCredits": 10000,
    "unitCount": 0,
    "shortGame": True,
    "superweapons": True,
    "intervalFrames": 16,
    "mcvRedeploy": True,
    "fogOfWar": False,
}


def _lineup(start):
    return [
        {
            "bot": "Iraq" if i == 0 else "native-brutal",
            "side": country,
            "waypoint": (start + i) % 8,
            "team": int(i != 0),
        }
        for i, country in enumerate((6, *SIDES))
    ]


def config(ref, start, repeat, frames=arena.FRAME_LIMIT):
    if (
        any(type(n) is not int for n in (start, repeat, frames))
        or start not in range(8)
        or repeat not in range(1000)
        or frames not in (arena.FRAME_LIMIT, arena.LEGACY_LIMIT, 128)
    ):
        raise ValueError("Invalid Ice exhibition")
    player = ice_runner.frozen(ref)
    cfg, _ = arena._config(
        player, {"bot": "native-brutal", "side": 0}, "ice", BASE + repeat, False, frames
    )
    cfg["lineup"] = _lineup(start)
    return cfg


def validate(cfg, engine, raw):
    lineup = cfg["lineup"]

    def seats(field):
        return {f"p{i}": s[field] for i, s in enumerate(lineup, 1)}

    if (
        len(lineup) != 8
        or len(engine["seats"]) != 8
        or engine["map"] != ICE
        or cfg["map"] != ICE
        or lineup != _lineup(lineup[0]["waypoint"])
        or cfg["seed"] != cfg["scenarioSeed"]
        or not BASE <= cfg["seed"] < BASE + 1000
        or cfg["gameMode"] != "yr:battle"
        or not cfg["shroud"]
        or cfg["crates"]
        or type(cfg["maxFrames"]) is not int
        or cfg["maxFrames"] not in (128, arena.FRAME_LIMIT, arena.LEGACY_LIMIT)
        or cfg["repeats"] != 1
        or engine["stockMode"] != 1
        or engine["maxOrdersPerStep"] != 128
        or not engine["bases"]
        or raw["ranked"]
        or raw["id"] != 1
        or raw["seed"] != cfg["scenarioSeed"]
        or engine["seed"] != raw["seed"]
        or raw["bots"] != seats("bot")
        or raw["teams"] != seats("team")
        or raw["waypoints"] != seats("waypoint")
        or set(raw["waypoints"].values()) != set(range(8))
        or raw["teams"] != {f"p{i + 1}": int(i > 0) for i in range(8)}
        or raw.get("faults")
        or raw.get("timingFault")
        or raw["nativeBrutalVerified"] is not True
        or raw["nativeAiProof"] != PROOF
        or raw["timingMode"] != "lockstep"
        or not re.fullmatch("[a-f0-9]{16}", raw["stateHash"])
        or not 0 < raw["gameTimeFrames"] <= cfg["maxFrames"]
        or engine["maxFrames"] != cfg["maxFrames"]
        or any(engine[k] != v or cfg[k] != v for k, v in STOCK.items())
    ):
        raise ValueError("Unverified Ice exhibition")
    for i, s in enumerate(engine["seats"]):
        if (
            s["name"] != (f"native-brutal-{i}" if i else "Iraq")
            or s["side"] != (6, *SIDES)[i]
            or s["startWaypoint"] != lineup[i]["waypoint"]
            or s["team"] != int(i > 0)
            or bool(s.get("nativeAi")) != (i > 0)
            or (i and s.get("difficulty", "hard") != "hard")
        ):
            raise ValueError(f"Invalid configuration for seat {i + 1}")
    # The stock host returns the surviving winners. A Brutal win can have
    # between one and seven winners, even though seven opponents allied.
    lone, team = raw.get("winner"), raw.get("winners")
    if team is not None and (
        lone is not None or not isinstance(team, list) or len(team) < 2
    ):
        raise ValueError("Ambiguous outcome")
    names = team if team is not None else [lone] if lone is not None else []
    if (
        not all(isinstance(n, str) for n in names)
        or len(set(names)) != len(names)
        or not set(names) <= set(raw["teams"])
        or len({raw["teams"][n] for n in names}) > 1
        or not (
            raw["status"] == "finished"
            or (
                raw["status"] == "timeout"
                and not names
                and raw["gameTimeFrames"] == cfg["maxFrames"]
                and raw["reason"] == "maxFrames reached"
            )
        )
    ):
        raise ValueError("Invalid team outcome")
    return names


def readback(out, cfg):
    raw = arena._results(out)
    engine = ice_runner.load(out / "match/engine/round-1.json")
    names = validate(cfg, engine, raw)
    manifest = ice_runner.load(out / "match/manifest.json")
    if (
        manifest["map"] != ICE
        or manifest["mapSha256"] != engine["mapSha256"]
        or manifest["mode"] != "headless"
        or manifest["timingMode"] != "lockstep"
        or manifest["settings"]["lineup"] != cfg["lineup"]
        or manifest["skirmishProofs"]["1"]
        != {"nativeBrutalVerified": True, "nativeAiProof": PROOF}
    ):
        raise ValueError("Inconsistent Ice exhibition manifest")
    verdict, trace = [
        line
        for line in (out / "verify.log").read_text(encoding="utf8").splitlines()
        if line.startswith("verified ")
    ]
    expected = {
        "status": raw["status"],
        "winners": names,
        "mapSha256": manifest["mapSha256"],
        "rulesHash": manifest["roundHashes"]["1"]["rulesHash"],
    }
    hashes = re.fullmatch(
        r"verified hashes=(\d+) final_tick=(\d+) hash=([a-f0-9]{16})", trace
    )
    if (
        not verdict.startswith("verified stock ")
        or json.loads(verdict.removeprefix("verified stock ")) != expected
        or not hashes
        or int(hashes[1]) not in (raw["gameTimeFrames"], raw["gameTimeFrames"] + 1)
        or int(hashes[2]) != raw["gameTimeFrames"]
        or hashes[3] != raw["stateHash"]
    ):
        raise ValueError("Stock replay verification mismatch")
    return {
        "winners": names,
        "score": 0.5 if not names else float("p1" in names),
        "frames_played": raw["gameTimeFrames"],
        "stateHash": raw["stateHash"],
    }


def _check_player(out, cfg, ref):
    # The viewer must be able to play archived evidence even if the trainer
    # has since promoted another model. Do not open paths from saved bot args.
    model = Path(ref["model"])
    expected = {
        "kind": "exe",
        "path": ref["exe"],
        "args": ["--model", str(model), "--book", str(model.with_suffix(".book"))],
    }
    bots = ice_runner.load(out / "match/manifest.json")["bots"]
    if (
        cfg["bots"] != {"Iraq": expected}
        or model.stem != ref["name"]
        or bots != {"Iraq": {"name": "Iraq", "kind": "exe", "sha256": ref["actor"]}}
    ):
        raise ValueError("Player differs from exhibition record")


def seal(out, ref, host):
    """Publish only a complete match whose independent verifier already ran."""
    cfg = ice_runner.load(out / "duel.json")
    start = cfg["lineup"][0]["waypoint"]
    frames = cfg["maxFrames"]
    if (
        cfg != config(ref, start, cfg["seed"] - BASE, frames)
        or digest(arena.HOST) != host
    ):
        raise ValueError("Exhibition inputs changed")
    result = readback(out, cfg)
    _check_player(out, cfg, ref)
    row = dict(
        **result,
        seed=cfg["seed"],
        waypoint=start,
        policy=ref,
        verified=True,
        host=host,
        evidence=benchmark._evidence(out),
        role="exhibition",
    )
    write(out / ("smoke.json" if frames == 128 else "result.json"), row)
    return row


def recorded(key):
    if not re.fullmatch(KEY, key):
        raise ValueError("Invalid exhibition ID")
    out = (ROOT / key).resolve(strict=True)
    if out.parent != ROOT.resolve() or out.name != key:
        raise ValueError("Invalid path")
    r = ice_runner.load(out / "result.json")
    cfg = ice_runner.load(out / "duel.json")
    if (
        cfg["maxFrames"] not in (arena.FRAME_LIMIT, arena.LEGACY_LIMIT)
        or r["role"] != "exhibition"
        or r["verified"] is not True
        or r["waypoint"] != cfg["lineup"][0]["waypoint"]
        or r["seed"] != cfg["seed"]
        or not key.startswith(f"ice7-{r['waypoint']}-{r['seed']}-")
        or r["evidence"] != benchmark._evidence(out)
        or any(r[k] != v for k, v in readback(out, cfg).items())
    ):
        raise ValueError("Exhibition evidence changed")
    _check_player(out, cfg, r["policy"])
    return out


def run(ref, start, repeat, smoke=False):
    cfg = config(ref, start, repeat, 128 if smoke else arena.FRAME_LIMIT)
    key = f"ice7-{start}-{cfg['seed']}-{uuid.uuid4().hex[:8]}"
    out = (ROOT / key).resolve()
    out.mkdir(parents=True)
    print(out, flush=True)
    write(out / "duel.json", cfg)
    match = out / "match"
    with slot(retry_s=0.01 if smoke else 0.04) as index:
        print("Running on shared slot", index, flush=True)
        ice_runner.frozen(ref)
        host = digest(arena.HOST)
        args = [
            arena.RUNNER,
            "run",
            "--config",
            out / "duel.json",
            "--out",
            match,
            "--game",
            arena.GAME,
            "--vera-host",
            arena.HOST,
            "--mode",
            "headless",
            "--timing",
            "lockstep",
            "--trace",
            "none",
        ]
        if arena._execute(args, out / "arena.log", 3600) not in (0, 2):
            raise RuntimeError((out / "arena.log").read_text(errors="replace")[-1000:])
        args = [
            arena.HOST,
            "verify",
            "--ra2-dir",
            arena.GAME,
            "--replay",
            arena._replay(out),
            "--config",
            match / "engine/round-1.json",
        ]
        if arena._execute(args, out / "verify.log", 3600) != 0:
            raise ValueError("Stock replay failed")
        row = seal(out, ref, host)
    print(
        "Verified", row["frames_played"], "frames, winners", row["winners"], flush=True
    )
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--start", type=int, choices=range(8), default=0)
    p.add_argument(
        "--rotate",
        action="store_true",
        help="Rotate through all eight starts in sequence",
    )
    p.add_argument("--repeat", type=int, default=0)
    p.add_argument(
        "--smoke", action="store_true", help="Verify 128 frames, excluded from results"
    )
    p.add_argument("--watch", help="Open one previously verified exhibition ID")
    args = p.parse_args()
    if args.watch:
        import replay_viewer

        replay_viewer.watch(recorded(args.watch))
    else:
        ref = ice_runner.load(ice_runner.OUT / "champion.json")
        for offset in range(8 if args.rotate else 1):
            run(ref, (args.start + offset) % 8, args.repeat, args.smoke)
