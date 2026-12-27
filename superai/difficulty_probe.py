"""Replay-verified Ice difficulty comparison for the frozen campaign v0063 player."""

import argparse
import concurrent.futures
import contextlib
import json
import msvcrt
import os
import re
import statistics
import time
import uuid
from pathlib import Path

import arena
import campaign
import challenge
import match_slots
import sim_host
from benchmark import _evidence
from duel import RUNS, digest, player, write

VERSION = 63
MODEL = campaign.OUT / "v0063.bin"
BOOK = MODEL.with_suffix(".book")
DEV = campaign.OUT / "development" / MODEL.stem
OUT = RUNS / "difficulty-probe" / MODEL.stem
WEIGHTS = dict(
    actor="3e961a5e750a83f771dacbb6c928e865aae69baa48f0e86f34f05a9c1b7988bc",
    model="dfe4643ad93debd0829c77d3397a06ee349d56bbc1def38642edad1f7264b206",
    book="61c73b1cecf380a53605bcf3e5e85edb779a711de5dc7e441112d33b0544a126",
)
HOST = "8c04c59ce596a0bd887dbf312a2f28138812854ebe5d3e85150358d1e50ff5e4"
DIFFICULTIES = {"easy": "easy", "medium": "normal", "brutal": "hard"}
NATIONS = {0: "America", 6: "Iraq", 9: "Yuri"}
ICE_HASH = "1098b6556114e5a6da206efc9090852cca4c96c2b683a399cd05aae75a416fa7"
RULES_HASH = "77cfab55410f7e53"
SPEED_PROOF = RUNS / "sim-checks" / "9474ffb399" / "proof.json"
SPEED_DIGEST = "ac15ae9a83edad3682e85055befa0caf16b6995fce49bd5cb3a618d765b4dd36"


def read(path):
    return json.loads(path.read_bytes())


def check(condition, context):
    if not condition:
        raise ValueError(context)


def policy():
    return challenge.policy(campaign.ACTOR, MODEL, BOOK)


def config(g, level, limit=arena.FRAME_LIMIT):
    check(limit in (arena.FRAME_LIMIT, arena.LEGACY_LIMIT), "Unknown fixture limit")
    return arena._config(
        policy(), player("native-" + level, g["side"]), "ice", g["seed"], g["swap"], limit
    )[0]


def fixture_id(g):
    return f"{g['seed']}-{int(g['swap'])}"


def fixtures():
    games = [g for g in campaign.development(VERSION) if g["map"] == "ice"]
    check(
        games
        == [
            dict(map="ice", side=side, seed=700006320 + i, swap=swap)
            for i, side in enumerate((0, 6, 9))
            for swap in (False, True)
        ],
        "Unexpected fixture list",
    )
    return games


def baseline(g):
    receipt = DEV / (fixture_id(g) + ".json")
    r = read(receipt)
    game = (DEV / r["folder"]).resolve(strict=True)
    check(game.parent == DEV / fixture_id(g), "Unexpected development folder")
    check(
        r["game"] == g and r["sha256"] == WEIGHTS and r["verified"] and r["nativeBrutalVerified"],
        "Development receipts do not match incumbent",
    )
    check(r["evidence"] == _evidence(game), "Development evidence changed")
    check(read(game / "duel.json") == config(g, "brutal", arena.UNVERSIONED_LIMIT), "Development settings mismatch")
    return game, r


def pin(for_launch=False):
    check(
        {k: digest(p) for k, p in [("model", MODEL), ("book", BOOK), ("actor", campaign.ACTOR)]}
        == WEIGHTS,
        "Changed v0063 player",
    )
    check(digest(arena.HOST) == HOST, "Changed stock host")
    # Auditing the panel should remain possible after a different host has
    # been selected for new games. Leave that global selection untouched.
    setting = sim_host.settings() if for_launch else sim_host.approved(SPEED_PROOF)
    check(
        setting
        and setting["mode"] == setting["verify_mode"] == "stock4"
        and setting["stock"] == HOST
        and setting["digest"] == SPEED_DIGEST
        and setting["summary"]["accepted"],
        "Expected approved stock4",
    )
    return setting


def play(g, level, setting):
    key = f"{level}/{fixture_id(g)}"
    parent = OUT / key
    saved = parent / "receipt.json"
    if saved.exists():
        validate(g, level, setting)
        return read(saved)
    path = parent / uuid.uuid4().hex[:10]
    path.mkdir(parents=True)
    queued = time.time()
    with match_slots.slot() as idx:
        runner = sim_host.runner_for(setting, idx, training=False)
        check(runner.HOST == arena.HOST and runner._env()["RAYON_NUM_THREADS"] == "4", "Expected stock4")
        started = time.time()
        print(f"START {key} in slot {idx}", flush=True)
        r = runner.run(
            path,
            policy(),
            player("native-" + level, g["side"]),
            "ice",
            g["seed"],
            g["swap"],
            verify=True,
            timeout=1800,
        )
        finished = time.time()
    write(path / "result.json", r)
    check(not r["fault"] and r["verified"], f"Invalid match: {path} {r.get('error')}")
    check(read(path / "duel.json") == config(g, level), "Incorrect settings")
    row = dict(
        game=g,
        level=level,
        attempt=path.name,
        limit=arena.FRAME_LIMIT,
        slot=idx,
        queued=queued,
        started=started,
        finished=finished,
        wall_s=r["wall_s"],
        verified=r["verified"],
        score=r["score"],
        stateHash=r["stateHash"],
        frames_played=r["frames_played"],
        sha256=WEIGHTS,
        host=HOST,
        stock4=setting["digest"],
        evidence=_evidence(path),
        result_sha256=digest(path / "result.json"),
    )
    write(saved, row)
    print(
        f"FINISH {key} score {r['score']} over {r['frames_played']} frames in {r['wall_s']:.1f}s",
        flush=True,
    )
    return row


def expected_plan(setting):
    games = fixtures()
    initial = {fixture_id(g): digest(DEV / (fixture_id(g) + ".json")) for g in games}
    return dict(
        version=VERSION,
        sha256=WEIGHTS,
        host=HOST,
        stock4=setting["digest"],
        baseline=initial,
        games=games,
        difficulties=DIFFICULTIES,
    )


def check_adjudication(result, level, frames):
    """Require the proof of the actual native level, including the hard-only flag."""
    expected = dict(nonPassiveHouses=2, human=False, commandDriven=False, difficulty=DIFFICULTIES[level])
    check(
        result.get("nativeAiProof") == expected
        and result.get("nativeBrutalVerified") is (level == "brutal"),
        "Invalid native AI identity",
    )
    check(
        result.get("timingMode") == "lockstep"
        and not result.get("faults")
        and not result.get("timingFault")
        and not result.get("error")
        and not result.get("winners"),
        "Fault, unexpected winners or timing",
    )
    check(
        re.fullmatch("[a-fA-F0-9]{16}", result["stateHash"]) and 0 < result["gameTimeFrames"] <= frames,
        "Bad game hash or frame count",
    )
    winner = result.get("winner")
    check(winner in (None, "p1", "p2"), "Unexpected winner")
    capped = (
        result["status"] == "timeout"
        and result["reason"] == "maxFrames reached"
        and result["gameTimeFrames"] == frames
        and winner is None
    )
    check(result["status"] == "finished" or capped, "Non-terminal match")
    return 0.5 if winner is None else float(winner == "p1")


def check_log(log, result):
    lines = [x for x in log.splitlines() if x.startswith("verified ")]
    check(len(lines) == 2 and lines[0].startswith("verified stock "), "Unrecognized replay verification")
    proof = json.loads(lines[0].removeprefix("verified stock "))
    check(
        proof
        == dict(
            status=result["status"],
            winners=[result["winner"]] if result.get("winner") else [],
            mapSha256=ICE_HASH,
            rulesHash=RULES_HASH,
        ),
        "Verification adjudication changed",
    )
    check(
        lines[1]
        == f"verified hashes={result['gameTimeFrames'] + 1} final_tick={result['gameTimeFrames']} hash={result['stateHash']}",
        "Replay length or state mismatch",
    )


def check_engine(engine, base, level):
    # The stock hard seat can omit its default difficulty. All other settings,
    # both resolved start waypoints and the selected countries must be identical.
    copied = json.loads(json.dumps(base))
    enemy = copied["seats"][1]
    check(
        enemy["name"] == "native-brutal"
        and enemy["nativeAi"]
        and enemy.get("difficulty", "hard") == "hard",
        "Not a stock hard reference",
    )
    if level != "brutal":
        enemy.update(name="native-" + level, difficulty=DIFFICULTIES[level])
    check(engine == copied, "Engine resolved non-matching settings")


def validate(g, level, setting):
    """Re-read every pinned receipt, original replay digest and stock verifier record."""
    key = fixture_id(g)
    old = DEV / (key + ".json")
    root = DEV / read(old)["folder"]
    if level == "brutal":
        path, row = baseline(g)
        receipt = old
    else:
        parent = OUT / level / key
        receipt = parent / "receipt.json"
        row = read(receipt)
        check(re.fullmatch("[0-9a-f]{10}", row["attempt"]), "Unexpected attempt ID")
        path = (parent / row["attempt"]).resolve(strict=True)
        check(
            path.parent == parent
            and row["game"] == g
            and row["level"] == level
            and row["sha256"] == WEIGHTS,
            "Cached result metadata changed",
        )
        check(
            row["evidence"] == _evidence(path) and row["result_sha256"] == digest(path / "result.json"),
            "Cached evidence changed",
        )
        check(
            row["host"] == HOST and row["stock4"] == setting["digest"], "Host or approved setting changed"
        )
        check(
            0 <= row["slot"] < match_slots.WORKERS
            and row["queued"] <= row["started"] <= row["finished"]
            and abs(row["finished"] - row["started"] - row["wall_s"]) < 5,
            "Inconsistent run timing",
        )
    cfg = config(g, level, row.get("limit", arena.UNVERSIONED_LIMIT))
    check(read(path / "duel.json") == cfg, "Mismatched actor command, seat, seed or settings")
    engine = read(path / "match/engine/round-1.json")
    base_engine = read(root / "match/engine/round-1.json")
    base_engine["maxFrames"] = cfg["maxFrames"]
    check_engine(engine, base_engine, level)
    check(
        engine["mapSha256"] == ICE_HASH and engine["seed"] == g["seed"], "Unexpected engine map or seed"
    )
    expected = list(cfg["lineup"])
    check(
        [(s["name"], s["side"], s["startWaypoint"]) for s in engine["seats"]]
        == [(s["bot"], s["side"], s["waypoint"]) for s in expected],
        "Unexpected country or position",
    )
    result = arena._results(path)
    score = check_adjudication(result, level, cfg["maxFrames"])
    check(
        result["seed"] == g["seed"]
        and result["bots"] == {"p1": "Iraq", "p2": "native-" + level}
        and result["waypoints"] == {"p1": expected[0]["waypoint"], "p2": expected[1]["waypoint"]},
        "Results do not match fixture",
    )
    check(
        row["verified"]
        and row["score"] == score
        and row["stateHash"] == result["stateHash"]
        and row["frames_played"] == result["gameTimeFrames"],
        "Receipt does not match arena result",
    )
    if level != "brutal":
        raw = read(path / "result.json")
        check(
            raw["out"] == str(path)
            and raw["verified"]
            and not raw["fault"]
            and raw["score"] == score
            and raw["wall_s"] == row["wall_s"]
            and raw["p1_seat"] == "p1"
            and all(raw[k] == v for k, v in result.items()),
            "Result receipt mismatch",
        )
    manifest = read(path / "match/manifest.json")
    original = read(root / "match/manifest.json")
    check(
        all(
            manifest[k] == original[k]
            for k in ("hostVersion", "map", "mapSha256", "stockLayer", "roundHashes")
        ),
        "Engine version or effective rules changed",
    )
    check(
        manifest["mapSha256"] == ICE_HASH
        and manifest["roundHashes"]["1"]["rulesHash"] == RULES_HASH
        and manifest["bots"]["Iraq"]["sha256"] == WEIGHTS["actor"],
        "Map, rules or actor hash mismatch",
    )
    check(
        manifest["skirmishProofs"]["1"]
        == {k: result[k] for k in ("nativeAiProof", "nativeBrutalVerified")},
        "Proof mismatch between manifest and results",
    )
    check_log((path / "verify.log").read_text(encoding="utf-8"), result)
    return dict(
        level=level,
        difficulty=result["nativeAiProof"]["difficulty"],
        country=NATIONS[g["side"]],
        seed=g["seed"],
        swap=g["swap"],
        our_start=expected[0]["waypoint"],
        their_start=expected[1]["waypoint"],
        score=score,
        outcome={1: "W", 0.5: "D", 0: "L"}[score],
        frames=result["gameTimeFrames"],
        status=result["status"],
        reason=result["reason"],
        stateHash=result["stateHash"],
        receipt=receipt.relative_to(RUNS).as_posix(),
        receipt_sha256=digest(receipt),
        replay=arena._replay(path).relative_to(RUNS).as_posix(),
        replay_sha256=row["evidence"]["match/replays/round-1.json"],
        verified=True,
        reused=level == "brutal",
        wall_s=row.get("wall_s"),
        started=row.get("started"),
        finished=row.get("finished"),
        queued=row.get("queued"),
    )


def wdl(rows):
    return {letter: sum(row["outcome"] == letter for row in rows) for letter in "WDL"}


def summary(rows):
    result = {}
    for level in DIFFICULTIES:
        group = [r for r in rows if r["level"] == level]
        result[level] = dict(
            matches=len(group),
            total=wdl(group),
            by_country={
                country: wdl([r for r in group if r["country"] == country])
                for country in NATIONS.values()
            },
            by_start={str(s): wdl([r for r in group if r["our_start"] == s]) for s in (0, 6)},
            frames=sum(r["frames"] for r in group),
            timeout_draws=sum(r["status"] == "timeout" for r in group),
        )
        measured = [r["wall_s"] for r in group if r["wall_s"] is not None]
        if measured:
            result[level].update(median_wall_s=statistics.median(measured), total_worker_s=sum(measured))
    return result


def markdown(data):
    """Human-readable paired results with links to local replays and receipts."""
    rows = data["rows"]
    lines = [
        "# Iraq v0063 against native opponents on Ice",
        "",
        "Each difficulty uses the same three seeds, one per opposing country, "
        "with both starts played for each seed. This panel describes six matched games "
        "per difficulty. It cannot establish a win rate on new seeds.",
        "",
        "| Native opponent | W | D | L | Frame-limit draws | Total frames | Median seconds per verified game |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for level, stats in data["summary"].items():
        score = stats["total"]
        median = f"{stats['median_wall_s']:.1f}" if "median_wall_s" in stats else "Reused"
        lines.append(
            f"| {level.title()} | {score['W']} | {score['D']} | {score['L']} | "
            f"{stats['timeout_draws']} | {stats['frames']:,} | {median} |"
        )
    lines += [
        "",
        "## Matched replays",
        "",
        "Select a result for the replay JSON or its frame count for the receipt. "
        "W, D and L represent wins, draws and losses for Iraq.",
        "",
        "| Opponent | Scenario seed | Iraq waypoint | Easy | Medium | Brutal |",
        "|---|---:|---:|---|---|---|",
    ]

    def relative(path):
        return Path(os.path.relpath(RUNS / path, OUT)).as_posix()

    for fixture in fixtures():
        matched = [r for r in rows if r["seed"] == fixture["seed"] and r["swap"] == fixture["swap"]]
        check([r["level"] for r in matched] == list(DIFFICULTIES), "Missing or unordered fixtures")
        first = matched[0]
        columns = [first["country"], str(first["seed"]), str(first["our_start"])]
        for r in matched:
            suffix = " (cap)" if r["status"] == "timeout" else ""
            columns.append(
                f"[{r['outcome']}]({relative(r['replay'])}) "
                f"[{r['frames']:,}]({relative(r['receipt'])}){suffix}"
            )
        lines.append("| " + " | ".join(columns) + " |")
    lines += [
        "",
        "## Evidence",
        "",
        f"The 12 Easy and Medium games took {data['span_s']:.1f} seconds from first launch "
        f"through final replay verification, or {data['span_including_queue_s']:.1f} seconds including slot waits. "
        "Wall times include contention with other work.",
        "",
        "Brutal results reuse the six verified v0063 development games. The comparison checks "
        "the actor, model, book, map, settings, two waypoints, replay file hash and stock verification "
        "record for every game. Native difficulty proofs use easy, normal and hard for Easy, Medium "
        "and Brutal, respectively. Only hard sets the nativeBrutalVerified flag.",
        "",
        "The [machine-readable report](report.json) contains the receipts, digests and timings. "
        "The [frozen plan](plan.json) pins the six original development receipts and player files. "
        "No games in this panel change training or promotion decisions.",
        "",
    ]
    return "\n".join(lines)


def report(setting, partial=False):
    plan = expected_plan(setting)
    check(read(OUT / "plan.json") == plan, "Plan or development receipts changed")
    rows = []
    for g in fixtures():
        for level in DIFFICULTIES:
            if (
                partial
                and level != "brutal"
                and not (OUT / level / fixture_id(g) / "receipt.json").exists()
            ):
                continue
            rows.append(validate(g, level, setting))
    totals = summary(rows)
    print(json.dumps(totals, indent=2))
    if partial:
        return
    new = [r for r in rows if not r["reused"]]
    check(len(new) == 12 and len(rows) == 18, "Incomplete panel")
    result = dict(
        plan_sha256=digest(OUT / "plan.json"),
        version=VERSION,
        policy=WEIGHTS,
        host=HOST,
        map_sha256=ICE_HASH,
        rules_hash=RULES_HASH,
        paired_matches=len(rows),
        span_s=max(r["finished"] for r in new) - min(r["started"] for r in new),
        span_including_queue_s=max(r["finished"] for r in new) - min(r["queued"] for r in new),
        summary=totals,
        rows=rows,
    )
    target = OUT / "report.json"
    if target.exists():
        check(read(target) == result, "Published report no longer matches the evidence")
    else:
        write(target, result)
    md = OUT / "report.md"
    rendered = markdown(result)
    if md.exists():
        check(md.read_text(encoding="utf-8") == rendered, "Published replay index changed")
    else:
        with md.open("x", encoding="utf-8") as stream:
            stream.write(rendered)
    return result


@contextlib.contextmanager
def exclusive():
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "probe.lock").open("a+b") as stream:
        stream.seek(0)
        msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
        try:
            yield
        finally:
            stream.seek(0)
            msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)


def run(workers):
    check(1 <= workers <= min(match_slots.WORKERS, 12), "Use at most 12 shared match slots")
    setting = pin(for_launch=True)
    plan = expected_plan(setting)
    games = plan["games"]
    for g in games:
        validate(g, "brutal", setting)
    print("Validated v0063 inputs and all six Brutal receipts", flush=True)
    planfile = OUT / "plan.json"
    if planfile.exists():
        check(read(planfile) == plan, "Plan mismatch")
    else:
        write(planfile, plan)
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        jobs = [pool.submit(play, g, level, setting) for g in games for level in ("easy", "medium")]
        for job in concurrent.futures.as_completed(jobs):
            job.result()
    check(setting["digest"] == pin()["digest"], "Pinned stock proof changed during run")
    return report(setting)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    modes = p.add_mutually_exclusive_group()
    modes.add_argument("--run", action="store_true", help="Play missing fixtures and verify all receipts")
    modes.add_argument("--partial", action="store_true", help="Read only the available verified records")
    p.add_argument("--workers", type=int, default=12, choices=range(1, 13))
    args = p.parse_args()
    if args.run:
        with exclusive():
            run(args.workers)
    else:
        report(pin(), args.partial)
