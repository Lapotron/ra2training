"""One isolated, on-policy Iraq PPO update in stock Arena. No campaign writes."""

import argparse
import csv
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import re
import time

import numpy as np

import arena
import benchmark
import difficulty_probe
import match_slots
import practice_league
import terrain_pool
from duel import digest, read_steps, RUNS, write

CAMPAIGN = RUNS / "campaign"
LIMIT = arena.FRAME_LIMIT
LEGACY_LIMIT = arena.LEGACY_LIMIT
CONTROL_ARGS = ("--ore-policy", "--policy-control")
SQUAD_ARGS = ("--squads", "--contact-guard", "--tank-priority")
COLUMN_ARGS = ("--squads", "--contact-guard")
TRACE_FILES = (("--miner-log", "miners", "miners.csv"), ("--influence", "influence", "influence.csv"))


def load(path):
    return json.loads(path.read_bytes())


def plan_limit(previous):
    """An absent plan starts a run. Existing unversioned plans used 60,000 frames."""
    if previous is None:
        return LIMIT
    value = previous.get("limit", arena.UNVERSIONED_LIMIT)
    if type(value) is not int or value not in (LIMIT, LEGACY_LIMIT):
        raise ValueError("Unsupported league frame limit")
    return value


def credit_players(g, folder, players):
    learner, enemy = players
    learner["args"].extend(CONTROL_ARGS)
    for flag, _, name in TRACE_FILES:
        learner["args"].extend([flag, str(folder / name)])
    if g["kind"] == "self":
        enemy["args"].extend(CONTROL_ARGS)
    return players


def squad_players(g, folder, players, flags=SQUAD_ARGS):
    if tuple(flags) not in (SQUAD_ARGS, COLUMN_ARGS):
        raise ValueError("Unknown tank controller")
    learner, enemy = players
    learner["args"].extend([*flags, "--short-game", str(folder / "sales.txt")])
    if g["kind"] == "self":
        enemy["args"].extend([*flags, "--short-game", str(folder / "mirror-sales.txt")])
    return players


def trace_digests(folder, args):
    hashes = {}
    for flag, key, name in TRACE_FILES:
        if flag not in args:
            continue
        index = args.index(flag) + 1
        path = folder / name
        if (args.count(flag) != 1 or index >= len(args) or Path(args[index]) != path
                or path.resolve(strict=True) != path.absolute() or not path.stat().st_size):
            raise ValueError(f"Invalid {key} log")
        hashes[key] = digest(path)
    return hashes


def read_influence(path, ep, frames):
    """Bind every callback to its original sampled intent and keep each window's last mask."""
    callbacks = (frames + 15) // 16
    n = (callbacks + 7) // 8
    if (frames <= 0 or ep["a"].shape != (n, 4) or ep["mask"].shape != (n, 4, 3)
            or not np.array_equal(np.rint(ep["x"][:, 0]*30000), np.arange(n)*128)):
        raise ValueError("Trace and rollout lengths or decision frames disagree")
    actions = ep["a"].astype(str).tolist()
    bits = np.zeros(n, dtype=np.uint8)
    with Path(path).open(encoding="utf-8", newline="") as stream:
        rows = csv.reader(stream, strict=True)
        if next(rows, None) != ["tick", "frame", "a0", "a1", "a2", "a3", "active"]:
            raise ValueError("Incorrect influence schema")
        for tick in range(callbacks):
            row = next(rows, None)
            step = tick // 8
            if (not row or len(row) != 7 or row[:2] != [str(tick), str(tick*16)]
                    or row[2:6] != actions[step] or not re.fullmatch(r"[0-9]|1[0-5]", row[6])):
                raise ValueError(f"Influence and sampled decision disagree at tick {tick}")
            active = int(row[6])
            if int(bits[step]) & ~active:
                raise ValueError(f"Influence bit cleared within decision {step}")
            bits[step] = active
        if next(rows, None) is not None:
            raise ValueError("Trailing influence records")
    heads = (bits[:, None] & (1 << np.arange(4))) != 0
    if np.any(heads & (ep["mask"].sum(axis=-1) < 2)):
        raise ValueError("Forced choice marked influential")
    return heads


def small_cohort(games):
    """Select by role and starting position only, before observing any outcomes."""
    chosen = []
    for kind in ("self", "past", "script", "easy", "medium", "brutal"):
        pool = [g for g in games if g["kind"] == kind]
        if not pool:
            raise ValueError("Smoke test requires the initial difficulty mix")
        if kind == "brutal":
            pools = [[g for g in pool if (0 if g["side"] < 5 else 1 if g["side"] < 9 else 2) == i]
                     for i in range(3)]
        else:
            pools = [pool]
        for rows in pools:
            if not rows:
                raise ValueError("Missing Brutal faction")
            chosen.append(min(rows, key=lambda g: (g["map"] != "ice", g["swap"] != bool(len(chosen) % 2),
                                                   g["index"])))
    return chosen


def model(version):
    path = CAMPAIGN / f"v{version:04}.bin"
    metrics = load(path.with_suffix(".json"))["metrics"]
    if (metrics["version"] != version or metrics["sha256"] != digest(path)
            or metrics["book_sha256"] != digest(path.with_suffix(".book"))):
        raise ValueError("Invalid source model")
    return path


def verify(folder, g, players, result, *, limit=LIMIT):
    cfg, seat = arena._config(*players, g["map"], g["seed"], g["swap"], limit)
    raw = arena._results(folder)
    winner = raw.get("winner")
    score = .5 if winner is None else float(winner == seat)
    frames = raw["gameTimeFrames"]
    if g["kind"] in ("easy", "medium", "brutal"):
        if difficulty_probe.check_adjudication(raw, g["kind"], limit) != score:
            raise ValueError("Native result mismatch")
    elif raw.get("nativeAiProof") and raw.get("nativeBrutalVerified"):
        raise ValueError("Unexpected native player")
    if (not result["verified"] or result["score"] != score or raw["stateHash"] != result["stateHash"]
            or raw["seed"] != g["seed"] or raw["bots"][seat] != "Learner"
            or raw["status"] not in ("finished", "timeout") or raw.get("timingFault") or raw.get("faults")
            or raw["timingMode"] != "lockstep" or not 0 < frames <= limit or frames != result["frames_played"]
            or load(folder / "duel.json") != cfg or raw["status"] == "timeout" and frames != limit
            or not (folder / "verify.log").read_text().strip().endswith(
                f" final_tick={frames} hash={result['stateHash']}")):
        raise ValueError(f"Unmatched game {folder}")
    bots = load(folder / "match/manifest.json")["bots"]
    for bot, config in cfg["bots"].items():
        if bots[bot]["sha256"] != digest(Path(config["path"])):
            raise ValueError("Unmatched actor")
    traces = trace_digests(folder, players[0]["args"])
    if any(key in result and result[key] != value for key, value in traces.items()):
        raise ValueError("Changed controller trace")
    return dict(game=g, verified=True, score=score, frames_played=frames, stateHash=raw["stateHash"],
                seat=seat, evidence=benchmark._evidence(folder), trajectory=digest(folder / "steps.dat"), **traces)


def training_schedule(seed_base, *, full, exclude_korea, archived=False):
    games = practice_league.schedule(0, exclude_korea=exclude_korea, seed_base=seed_base)
    if not full:
        games = small_cohort(games)
    # Archive plans retain their original fixtures for evidence checks.
    return games if archived else [dict(g, map="ice") for g in games]


def run(actor, label, *, version=66, workers=8, full=False, exclude_korea=False, credit=False,
        squads=False, column=False):
    if sum((squads, column, credit))>1:
        raise ValueError("Choose one controller for a pilot")
    tank_policy = COLUMN_ARGS if column else SQUAD_ARGS if squads else ()
    if not re.fullmatch("[a-z0-9-]{1,48}", label) or not 1 <= workers <= match_slots.WORKERS:
        raise ValueError("Invalid experiment name or worker count")
    terrain_pool.register()
    root = RUNS / "league-pilot" / label
    root.mkdir(parents=True, exist_ok=True)
    current = model(version)
    checkpoint = current.with_suffix(".pt")
    history = [model(n) for n in (24, 42) if n < version]
    if not history:
        raise ValueError("A previous policy is required")
    frozen = dict(model=current, history=history, actor=actor, book=current.with_suffix(".book"))
    files = [current, checkpoint, *history, actor, arena.HOST, arena.RUNNER, arena.RUNNER.with_suffix(".dll"),
             arena.RUNTIME / "archives.json", Path(practice_league.__file__),
             *(p.with_suffix(".book") for p in [current, *history])]
    seed_base = 440_100_000 if full else 440_200_000
    if credit:
        seed_base = 440_400_000 if full else 440_300_000
        files.append(Path(__file__).with_name("head_credit.py"))
    if squads:
        seed_base = 440_600_000 if full else 440_500_000
    if column:
        seed_base = 440_800_000 if full else 440_700_000
    prior = load(root / "plan.json") if (root / "plan.json").exists() else None
    archived = prior is not None and not prior.get("standard_ice")
    games = training_schedule(seed_base, full=full, exclude_korea=exclude_korea, archived=archived)
    plan = dict(version=version, exclude_korea=exclude_korea, games=games,
                files={str(p): digest(p) for p in files})
    if credit:
        plan["credit"] = True
    if tank_policy:
        plan["squad_args"] = list(tank_policy)
    if not archived:
        plan["standard_ice"] = True
    limit = plan_limit(prior)
    if prior is None or "limit" in prior:
        plan["limit"] = limit
    if prior is not None:
        if plan != prior:
            raise ValueError("Different experiment at this path")
    else:
        write(root / "plan.json", plan)

    def game(g):
        folder = root / f"{g['index']:02d}-{g['seed']}"
        receipt = folder / "receipt.json"
        players = practice_league.players(g, folder, **frozen)
        if credit:
            credit_players(g, folder, players)
        if tank_policy:
            squad_players(g, folder, players, tank_policy)
        if receipt.exists():
            result = load(receipt)
            if result != verify(folder, g, players, result, limit=limit):
                raise ValueError("Training evidence changed")
            return result
        if g["map"] != "ice":
            raise ValueError("Archived mixed-map plan is read-only. Choose a fresh Ice run name.")
        if folder.exists():
            raise ValueError(f"Incomplete match preserved at {folder}")
        r = match_slots.run(folder, *players, g["map"], g["seed"], g["swap"],
                            frames=limit, profile=True, verify=True, timeout=1500)
        if r["fault"] or not r["verified"]:
            raise RuntimeError(f"Match fault in {folder} {r.get('error')}")
        row = verify(folder, g, players, r, limit=limit)
        write(receipt, row)
        print(g["kind"], g["map"], g["side"], g["seed"], row["score"], row["frames_played"], flush=True)
        return row

    start = time.monotonic()
    print("Collecting", len(games), "verified league games in", root, flush=True)
    with ThreadPoolExecutor(workers) as pool:
        rows = list(pool.map(game, games))
    if [r["game"] for r in rows] != games or any(digest(Path(p)) != h for p, h in plan["files"].items()):
        raise ValueError("Incomplete cohort or modified input")
    episodes = []
    for g, r in zip(games, rows, strict=True):
        folder = root / f"{g['index']:02d}-{g['seed']}"
        path = folder / "steps.dat"
        if r["trajectory"] != digest(path):
            raise ValueError("Changed decisions")
        ep = read_steps(path, r["score"])
        if not np.array_equal(np.rint(ep["x"][:, 0]*30000), np.arange(len(ep["x"]))*128):
            raise ValueError("Broken decision history")
        if credit:
            if any(r[key] != digest(folder / name) for _, key, name in TRACE_FILES):
                raise ValueError("Changed training traces")
            ep["head_active"] = read_influence(folder / "influence.csv", ep, r["frames_played"])
        episodes.append(ep)
    print("All replays verified, checking behavior policy", flush=True)
    if (root / "result.json").exists():
        report = load(root / "result.json")
        if (rows != report["rows"] or report["files"] !=
                {k: digest(root / k) for k in ("plan.json", "candidate.pt", "candidate.bin")}):
            raise ValueError("Candidate changed")
        return report
    import torch
    from learner import Learner
    torch.set_num_threads(1)
    net = Learner().load(checkpoint)
    net.export(root / "parent.bin")
    if digest(root / "parent.bin") != plan["files"][str(current)]:
        raise ValueError("Checkpoint differs from deployed actor")
    # Intrinsic bonus and opening-book adaptation intentionally disabled. Use only
    # the game's actual win/draw/loss and never relabel Easy/Medium as Brutal.
    started = time.monotonic()
    if credit:
        import head_credit
        stats = head_credit.fit(net, episodes)
    else:
        stats = net.ppo(episodes, verify=True)
    seconds = time.monotonic() - started
    net.save(root / "candidate.pt")
    net.export(root / "candidate.bin")
    result = dict(rows=rows, device=str(net.device), metrics=stats, learn_s=seconds,
                  run_s=time.monotonic()-start, promoted=False,
                  files={k: digest(root / k) for k in ("plan.json", "candidate.pt", "candidate.bin")})
    write(root / "result.json", result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("actor", type=Path)
    parser.add_argument("label")
    parser.add_argument("--version", type=int, default=66)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--full", action="store_true")
    parser.add_argument("--exclude-korea", action="store_true")
    parser.add_argument("--credit", action="store_true", help="Train only controller-influential policy heads")
    parser.add_argument("--squads", action="store_true", help="Use squads with an early tank purchase override")
    parser.add_argument("--column", action="store_true", help="Coordinate tank attacks with normal production")
    a = parser.parse_args()
    report = run(a.actor.resolve(strict=True), a.label, version=a.version, workers=a.workers,
                 full=a.full, exclude_korea=a.exclude_korea, credit=a.credit, squads=a.squads, column=a.column)
    print(report["device"], report["metrics"], "saved separately")
