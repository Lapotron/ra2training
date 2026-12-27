"""Replay-verified Ice experiment. Never write the campaign or its checkpoints."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import re
import time
import uuid

import arena
from duel import RUNS, digest, player, write
import ice_only
import league_pilot as pilot
import match_slots

ROOT = RUNS / "decision"
PARENT = RUNS / "ice-8m/v0003.bin"
BOOK = PARENT.with_suffix(".book")
FLAGS = ("--squads", "--contact-guard", "--miner-guard", "--economy-policy")
LAMBDAS = {"gae95": .95, "gae98": .98}
TRACES = ("influence", "cash", "squad")


def fixtures(stage, block):
    if stage not in ("collect", "screen") or type(block) is not int or not 0 <= block < 100:
        raise ValueError("Unknown decision experiment")
    first = 463_100_000 + block * 1000 + (500 if stage == "screen" else 0)
    games = []
    for i in range(12 if stage == "collect" else 6):
        room, side, swap = ice_only.assignment(i)
        games.append(dict(map=room, side=side, swap=swap, kind="brutal", seed=first+i))
    return games


def variants(root, stage):
    models = dict(base=PARENT, control=PARENT)
    if stage == "screen":
        models.update({name:root/(name+".bin") for name in LAMBDAS})
    return models, {m:list(FLAGS) + ([] if m=="base" else ["--decision-policy"]) for m in models}


def inputs(root, stage, actor):
    files = [actor, actor.with_name("field.json"), PARENT, PARENT.with_suffix(".pt"),
             PARENT.with_suffix(".json"), BOOK, arena.HOST, arena.RUNNER,
             arena.RUNNER.with_suffix(".dll"), arena.RUNTIME/"archives.json"]
    if stage == "screen":
        files.extend([root/"learning.json", root/"collect/results.json", root/"collect/plan.json"])
        files.extend(root/(m+ext) for m in LAMBDAS for ext in (".pt", ".bin"))
    return files


def players(out, game, model, actor, flags, greedy):
    seed = None if greedy else game["seed"] ^ 0x39A40DB3
    seat = player(model, 6, name="Learner", seed=seed, rollout=out/"steps.dat")
    seat["exe"] = actor
    seat["args"] += ["--book", str(BOOK), "--short-game", str(out/"sales.txt"), *flags,
                     "--influence", str(out/"influence.csv"), "--cash-log", str(out/"cash.csv"),
                     "--squad-log", str(out/"squad.csv")]
    return seat, player("native-brutal", game["side"])


def pins(files):
    return {str(p):digest(p) for p in files}


def record(out, game, seats, raw, mode, stamp):
    checked = pilot.verify(out, game, seats, raw)
    return dict(mode=mode, seed=game["seed"], side=game["side"], swap=game["swap"],
                score=checked["score"], frames=checked["frames_played"], hash=checked["stateHash"],
                verified=True, plan=stamp, trajectory=checked["trajectory"], evidence=checked["evidence"],
                influence=checked["influence"], cash=digest(out/"cash.csv"), squad=digest(out/"squad.csv"))


def play_phase(root, stage, actor, block, workers):
    folder = root/stage
    folder.mkdir(parents=True, exist_ok=True)
    files = inputs(root, stage, actor)
    models, modes = variants(root, stage)
    games = fixtures(stage, block)
    plan = dict(version=3, stage=stage, block=block, actor=str(actor), files=pins(files),
                modes=modes, fixtures=games, seeds=[g["seed"] for g in games],
                greedy=stage=="screen", limit=arena.FRAME_LIMIT, lambdas=LAMBDAS)
    path = folder/"plan.json"
    if path.exists():
        if pilot.load(path) != plan:
            raise ValueError("Different trial at this path")
    else:
        write(path, plan)
    stamp = digest(path)

    def play(job):
        g, mode = job
        out = folder/f"{g['seed']}-{mode}"
        seats = players(out, g, models[mode], actor, modes[mode], plan["greedy"])
        receipt = out/"receipt.json"
        if receipt.exists():
            r = pilot.load(receipt)
            raw = dict(r, frames_played=r["frames"], stateHash=r["hash"])
            if record(out, g, seats, raw, mode, stamp) != r:
                raise ValueError(f"Changed match {out}")
            return r
        if out.exists():
            raise ValueError(f"Incomplete game preserved in {out}")
        raw = match_slots.run(out, *seats, "ice", g["seed"], g["swap"], frames=arena.FRAME_LIMIT,
                              verify=True, profile=True, timeout=1800)
        if raw["fault"] or not raw["verified"]:
            raise RuntimeError(f"Invalid match in {out} {raw.get('error')}")
        r = record(out, g, seats, raw, mode, stamp)
        write(receipt, r)
        print(stage, out.name, r["score"], r["frames"], flush=True)
        return r

    jobs = [(g, mode) for g in games for mode in models]
    print(stage, len(jobs), "games in", folder, flush=True)
    start = time.monotonic()
    with ThreadPoolExecutor(workers) as pool:
        rows = list(pool.map(play, jobs))
    if digest(path) != stamp or pins(files) != plan["files"]:
        raise ValueError("Trial inputs changed")
    result = folder/"results.json"
    if result.exists():
        previous = pilot.load(result)
        if previous["rows"] != rows or previous["plan"] != stamp:
            raise ValueError("Changed trial results")
    else:
        write(result, dict(rows=rows, plan=stamp, seconds=time.monotonic()-start))


def run(actor, workers, block, resume):
    if (not 1 <= workers <= match_slots.WORKERS or arena.MAPS["ice"] != ice_only.ROOM
            or arena.FRAME_LIMIT != 60_000 or actor.name != "frontier-io.exe"
            or actor.parent.parent != arena.RUNTIME/"campaign-io"
            or not re.fullmatch("[a-f0-9]{10}", actor.parent.name)):
        raise ValueError("Expected a local wide actor, standard Ice and 1-32 workers")
    manifest = pilot.load(actor.with_name("field.json"))
    meta = pilot.load(PARENT.with_suffix(".json"))["metrics"]
    if (manifest["flags"] != ["/DEXPERIMENTAL_GRU=1536"]
            or {Path(r["Path"]):r["Hash"].lower() for r in manifest["hashes"]}.get(actor) != digest(actor)
            or digest(PARENT) != meta["sha256"] or digest(BOOK) != meta["book_sha256"]
            or meta["version"] != 3 or meta["parameters"] != 7_847_173):
        raise ValueError("Unpinned actor or parent")
    if resume and not re.fullmatch("[a-f0-9]{10}", resume):
        raise ValueError("Invalid trial name")
    root = ROOT / (resume or uuid.uuid4().hex[:10])
    if resume and not (root/"collect/plan.json").is_file():
        raise ValueError("Missing original plan")
    root.mkdir(parents=True, exist_ok=bool(resume))
    print(root, flush=True)
    play_phase(root, "collect", actor, block, workers)
    import decision_study
    decision_study.learn(root)
    play_phase(root, "screen", actor, block, workers)
    decision_study.report(root)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("actor", type=Path)
    p.add_argument("--workers", type=int, default=match_slots.WORKERS)
    p.add_argument("--block", type=int, default=0, choices=range(100))
    p.add_argument("--resume")
    args = p.parse_args()
    run(args.actor.resolve(strict=True), args.workers, args.block, args.resume)
