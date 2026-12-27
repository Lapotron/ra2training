"""Collect or re-extract a standalone, public Undertow seat in a training match.

From superai in an x64 MSVC developer shell, run python -B teacher_trace.py --build
once. Use --collect to launch a new match. Default mode reads an existing match.
Each action points at an exact step in the public trace via a byte offset.
"""

import argparse
import hashlib
import json
import re
import shutil
import subprocess
import sys
from collections import Counter

import arena
import match_slots

NAME = "Undertow"
STAGE = arena.RUNTIME / "teacher" / "Undertow-safe"
ROOT = arena.ROOT / "runs/teachers"
SEED = 881002001
TRACE = "trace/round-1/p1-Undertow.jsonl"
SOURCE = arena.ARENA / "bots/s2/gpt-6.3-astra at 2026-12-23/1st-half"
PATCHED = STAGE.parent / "Undertow-src"
ORIGINAL = "77e3685b4c6df596ed3e95042d317975b879647cd16372e03970ae19852d0cf7"
FIXED = "7605c53788701d631b7bfedb69aae69d90f1cbf7cd0ac353500b8f694f5261b2"


def build_teacher():
    # MSVC can hash borrowed keys on clear. Clear before their SDK storage dies.
    shutil.copytree(SOURCE, PATCHED)
    path = PATCHED / "main.cpp"
    data = path.read_bytes()
    end = b"\r\n" if b"\r\n" in data else b"\n"
    old = b"        return move(w.orders);"
    if data.count(old) != 1:
        raise ValueError("Unexpected Undertow source")
    path.write_bytes(
        data.replace(
            old,
            end.join(
                [
                    b"        // Clear string_view keys while the SDK observation still owns the backing strings.",
                    b"        w.actors.clear(); w.lanes.clear(); w.counts.clear(); w.hostiles.clear();",
                    b"        w.objects.clear(); w.offers.clear(); w.byActor.clear();",
                    old,
                ]
            ),
        )
    )
    subprocess.run(
        [
            sys.executable,
            "-B",
            arena.ARENA / "tools/build-cpp-bot.py",
            "--bot",
            PATCHED,
            "--out",
            STAGE,
        ],
        check=True,
    )


def load(path):
    return json.loads(path.read_text(encoding="utf8"))


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def config(seed, limit=arena.FRAME_LIMIT):
    if not 881002001 <= seed <= 881002999:
        raise ValueError("Use a reserved teacher training seed")
    if type(limit) is not int or limit not in (arena.FRAME_LIMIT, arena.LEGACY_LIMIT):
        raise ValueError("Unexpected teacher frame limit")
    cfg, _ = arena._config(
        {"bot": NAME, "side": 6},
        {"bot": "native-brutal", "side": 0},
        "ice",
        seed,
        False,
        limit,
    )
    cfg.pop("trustedBots")
    cfg.update(
        trace="own", traceBot=NAME, bots={NAME: {"kind": "cpp", "path": str(STAGE)}}
    )
    return cfg


def collect(seed=SEED):
    cfg = config(seed)
    build = load(STAGE / "build.json")
    if (
        build["sourceSha256"] != FIXED
        or digest(STAGE / "bot.exe") != build["binarySha256"].lower()
    ):
        raise ValueError("Staged teacher binary changed")
    out = ROOT / f"undertow-safe-ice-{seed}"
    out.mkdir(parents=True)
    path = out / "duel.json"
    path.write_text(json.dumps(cfg, indent=2), encoding="utf8")
    args = [
        arena.RUNNER,
        "run",
        "--config",
        path,
        "--out",
        out / "match",
        "--game",
        arena.GAME,
        "--vera-host",
        arena.HOST,
        "--mode",
        "headless",
        "--timing",
        "lockstep",
        "--trace",
        "own",
        "--trace-bot",
        NAME,
    ]
    with match_slots.slot(retry_s=0.02):
        print(f"Collecting {out}", flush=True)
        if arena._execute(args, out / "arena.log", 1800) not in (0, 2):
            raise RuntimeError(f"Arena failed, see {out / 'arena.log'}")
        if arena._results(out)["status"] not in (
            "finished",
            "timeout",
        ) or not arena.verify_replay(out):
            raise RuntimeError(f"Verification failed in {out}")
    return out


def orders(row):
    """Resolve only unique public candidates and explicitly supported requests."""
    view, tick = row["observation"], row["step"]
    if (
        view["tick"] != tick
        or view["frame"] != row["frame"]
        or row["frame"] != tick * 16
        or row.get("late")
        or row.get("fault")
        or row.get("incomplete")
    ):
        raise ValueError("Invalid teacher step")
    reply = row["reply"] if isinstance(row["reply"], list) else [row["reply"]]
    counts = Counter(reply)
    receipts = Counter(o["id"] for o in row["outcomes"])
    choices = {a["id"]: a for a in view["actions"]}
    if len(choices) != len(view["actions"]):
        raise ValueError("Ambiguous teacher candidates")
    own = {u["id"]: u for k in ("units", "buildings") for u in view[k]}
    visible = set(own) | {
        u["id"]
        for k in ("enemies", "neutralBuildings", "allies")
        for u in view.get(k, [])
    }
    for outcome in row["outcomes"]:
        token = outcome["id"]
        if (
            outcome["status"] != "admitted"
            or counts[token] != 1
            or receipts[token] != 1
        ):
            continue
        action = choices.get(token)
        if action is None:
            m = re.fullmatch(
                rf"r:{tick}:(march|attack_march|move|attack_move|harvest):(u\d+):(\d+):(\d+)",
                token,
            )
            if not m:
                continue
            kind, actor, x, y = m.groups()
            if (
                kind not in own.get(actor, {}).get("capabilities", [])
                or max(int(x), int(y)) > 511
            ):
                continue
            action = {
                "id": token,
                "kind": kind,
                "unit": actor,
                "x": int(x),
                "y": int(y),
            }
        elif not re.fullmatch(rf"a{tick}_\d+", token):
            continue
        if (
            action["kind"] != outcome.get("kind")
            or action.get("type") != outcome.get("type")
            or "unit" in action
            and action["unit"] not in own
            or "target" in action
            and action["target"] not in visible
        ):
            continue
        result = {
            k: action[k]
            for k in ("id", "kind", "unit", "target", "x", "y", "type", "category")
            if k in action
        }
        if action["kind"] == "produce":
            if not action.get("category") or not action.get("type"):
                continue
            result["offeredTypes"] = sorted(
                {
                    a["type"]
                    for a in choices.values()
                    if a["kind"] == "produce" and a["category"] == action["category"]
                }
            )
        yield result


def check_match(out, seed):
    row = arena._results(out)
    saved = load(out / "duel.json")
    limit = saved["maxFrames"]
    cfg = config(seed, limit)
    m = load(out / "match/manifest.json")
    room = load(out / "match/engine/round-1.json")
    build = load(STAGE / "build.json")
    bot = m["bots"][NAME]
    frames = row["gameTimeFrames"]
    if (
        saved != cfg
        or any(
            m["settings"].get(k) != v
            for k, v in cfg.items()
            if k not in ("bots", "lineup")
        )
        or m["settings"]["lineup"] != [dict(p, team=None) for p in cfg["lineup"]]
        or room["seed"] != seed
        or room["maxFrames"] != limit
        or room["mapSha256"] != m["mapSha256"]
        or room["map"] != cfg["map"]
        or room["seats"]
        != [
            {"name": NAME, "side": 6, "color": 0, "startWaypoint": 0},
            {
                "name": "native-brutal",
                "side": 0,
                "color": 1,
                "startWaypoint": 6,
                "nativeAi": True,
            },
        ]
        or row["seed"] != seed
        or row["bots"] != {"p1": NAME, "p2": "native-brutal"}
        or row["waypoints"] != {"p1": 0, "p2": 6}
        or row["winner"] not in (None, "p1", "p2")
        or row.get("winners")
        or row.get("faults")
        or row.get("timingFault")
        or not row["nativeBrutalVerified"]
        or row["nativeAiProof"]
        != {
            "nonPassiveHouses": 2,
            "human": False,
            "difficulty": "hard",
            "commandDriven": False,
        }
        or type(frames) is not int
        or not (
            row["status"] == "finished"
            and 0 < frames <= limit
            or row["status"] == "timeout"
            and not row["winner"]
            and frames == limit
            and row["reason"] == "maxFrames reached"
        )
        or row["ranked"]
        or row["timingMode"] != "lockstep"
        or row["traceFiles"] != [TRACE]
        or bot["kind"] != "cpp"
        or build["sourceSha256"] != FIXED
        or bot["sourceSha256"] != FIXED
        or bot["sha256"] != digest(STAGE / "bot.exe")
        or bot["sha256"] != build["binarySha256"]
        or bot["receiptSha256"] != digest(STAGE / "build.json")
    ):
        raise ValueError("Invalid teacher provenance")
    stock, hashes = [
        line
        for line in (out / "verify.log").read_text().splitlines()
        if line.startswith("verified ")
    ]
    expected = {
        "status": row["status"],
        "winners": [row["winner"]] if row["winner"] else [],
        "mapSha256": m["mapSha256"],
        "rulesHash": m["roundHashes"]["1"]["rulesHash"],
    }
    if json.loads(stock.removeprefix("verified stock ")) != expected or hashes not in [
        f"verified hashes={n} final_tick={frames} hash={row['stateHash']}"
        for n in (frames, frames + 1)
    ]:
        raise ValueError("Invalid stock replay proof")
    return row, bot


def extract(seed=SEED):
    out = ROOT / f"undertow-safe-ice-{seed}"
    row, bot = check_match(out, seed)
    src = out / "match" / TRACE
    counts, produced = Counter(), Counter()
    index = out / "actions.jsonl"
    tmp = out / "actions.tmp"
    n = 0
    sha = hashlib.sha256()
    with src.open("rb") as f, tmp.open("w", encoding="utf8", newline="\n") as target:
        header = f.readline()
        sha.update(header)
        h = json.loads(header)
        if (
            h["type"] != "header"
            or h["traceVersion"] != 1
            or h["seed"] != seed
            or h["seat"] != "p1"
            or h["round"] != 1
            or h["map"] != "XMP32S8.MAP"
            or h["bot"]["sha256"] != bot["sha256"]
            or h["bot"]["sourceSha256"] != FIXED
            or h["bot"]["name"] != NAME
            or h["bot"]["kind"] != "cpp"
        ):
            raise ValueError("Mismatched trace header")
        while True:
            offset = f.tell()
            line = f.readline()
            sha.update(line)
            record = json.loads(line)
            if record["type"] == "result":
                if (
                    f.read(1)
                    or n != row["decisions"]
                    or record["frame"] != row["gameTimeFrames"]
                    or record.get("winner") != row["winner"]
                    or record["status"] != row["status"]
                    or record["decisions"] != n
                    or record.get("timingFault")
                    or not produced
                ):
                    raise ValueError("Invalid trace footer")
                break
            if record["type"] != "step" or record["step"] != n:
                raise ValueError("Missing or duplicated step")
            for action in orders(record):
                counts[action["kind"]] += 1
                if action["kind"] == "produce":
                    produced[action["type"]] += 1
                print(
                    json.dumps(
                        {
                            "tick": n,
                            "frame": record["frame"],
                            "offset": offset,
                            "action": action,
                        }
                    ),
                    file=target,
                )
            n += 1
    keys = [
        "duel.json",
        "verify.log",
        "match/results.jsonl",
        "match/manifest.json",
        "match/replays/round-1.json",
        "match/engine/round-1.json",
    ]
    evidence = {k: digest(out / k) for k in keys}
    evidence["match/" + TRACE] = sha.hexdigest()
    evidence["actions.jsonl"] = digest(tmp)
    data = {
        "role": "teacher",
        "split": "training",
        "verified": True,
        "fault": False,
        "label": "admitted public orders only, execution not guaranteed",
        "seed": seed,
        "teacher": bot,
        "originalSourceSha256": ORIGINAL,
        "modification": "Clear borrowed string_view keys before leaving decide()",
        "trace": "match/" + TRACE,
        "map": "ice",
        "side": 6,
        "enemy": "native-brutal",
        "enemy_side": 0,
        "starts": [0, 6],
        "winner": row["winner"],
        "status": row["status"],
        "frames": row["gameTimeFrames"],
        "stateHash": row["stateHash"],
        "steps": n,
        "actions": counts,
        "productionOrders": produced,
        "sha256": evidence,
    }
    receipt = out / "teacher.json"
    if receipt.exists() and load(receipt) != data:
        raise ValueError("Sealed demonstration changed")
    tmp.replace(index)
    pending = receipt.with_suffix(".tmp")
    pending.write_text(json.dumps(data, indent=2), encoding="utf8")
    pending.replace(receipt)
    return receipt


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=SEED)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--collect", action="store_true")
    mode.add_argument("--build", action="store_true")
    args = parser.parse_args()
    if args.build:
        build_teacher()
    else:
        if args.collect:
            collect(args.seed)
        print(extract(args.seed))
