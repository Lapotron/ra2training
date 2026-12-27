"""Continue local Iraq training, checking frozen exports on independent matches."""

import argparse
from concurrent.futures import as_completed, ThreadPoolExecutor
import json
import msvcrt
import os
import shutil
import subprocess
import sys
import time
import uuid

import psutil

import arena
import match_slots
import challenge
from benchmark import _evidence
import terrain_pool
import ice_only
from duel import digest, player, write, RUNS, SIDES

OUT = RUNS / "campaign"
ACTOR = arena.RUNTIME / "frontier.exe"
PARENT = RUNS / "books" / "first.book"
PROGRESS = OUT / "progress.json"
STOP = OUT / "STOP"
JOURNAL = OUT / "state.json"
ROUNDS = 3


def read(path):
    return json.loads(path.read_text()) if path.exists() else {}


def development(version):
    """All 18 fixtures use new seeds. Neither trainer nor selection sees challenge records."""
    for i, name in enumerate(terrain_pool.TEST_MAPS):
        for j, side in enumerate(SIDES):
            for swap in (False, True):
                yield dict(map=name, side=side, swap=swap, seed=700_000_000 + version * 100 + i * 10 + j)


def frozen(state):
    model = OUT / f"v{state['version']:04}.bin"
    book = model.with_suffix(".book")
    for path, expected in [
        (model, state["sha256"]),
        (book, state["book_sha256"]),
        (ACTOR, state["settings"]["player"]),
        (arena.HOST, state["settings"]["host"]),
    ]:
        if digest(path) != expected:
            raise ValueError(f"Frozen input changed {path.name}")
    return model, book


def screen(state, workers, publish):
    version = state["version"]
    model, book = frozen(state)
    folder = OUT / "development" / model.stem
    folder.mkdir(parents=True, exist_ok=True)
    games = sorted(development(version), key=lambda g: g["map"] != "ice")
    tag = {"model": state["sha256"], "book": state["book_sha256"], "actor": state["settings"]["player"]}

    def play(g):
        name = f"{g['seed']}-{int(g['swap'])}"
        receipt = folder / (name + ".json")
        if receipt.exists():
            r = read(receipt)
            if (
                r["game"] != g
                or r["sha256"] != tag
                or not r["verified"]
                or not r["nativeBrutalVerified"]
                or r["evidence"] != _evidence(folder / r["folder"])
            ):
                raise ValueError("Inconsistent development record")
            return r
        if STOP.exists():
            return None
        game = folder / name / uuid.uuid4().hex[:10]
        r = match_slots.run(
            game,
            challenge.policy(ACTOR, model, book),
            player("native-brutal", g["side"]),
            g["map"],
            g["seed"],
            g["swap"],
            verify=True,
            timeout=1800,
        )
        if r["fault"] or not r["verified"] or not r.get("nativeBrutalVerified"):
            write(game / "failed.json", r)
            raise RuntimeError(f"Development game failed in {game}")
        row = {
            k: r[k] for k in ("verified", "nativeBrutalVerified", "score", "stateHash", "frames_played")
        }
        row.update(game=g, sha256=tag, evidence=_evidence(game), folder=str(game.relative_to(folder)))
        write(receipt, row)
        return row

    rows = []

    def tally():
        return dict(
            version=version,
            scheduled=len(games),
            completed=len(rows),
            wins=sum(r["score"] == 1 for r in rows),
            draws=sum(r["score"] == 0.5 for r in rows),
            losses=sum(r["score"] == 0 for r in rows),
        )

    publish("testing", current=tally())
    with ThreadPoolExecutor(workers) as pool:
        for future in as_completed([pool.submit(play, g) for g in games]):
            r = future.result()
            if r is not None:
                rows.append(r)
                publish("testing", current=tally())
    frozen(state)
    if len(rows) != len(games):
        return None
    summary = tally()
    summary["map_wins"] = {
        m: sum(r["game"]["map"] == m and r["score"] == 1 for r in rows) for m in terrain_pool.TEST_MAPS
    }
    write(folder / "summary.json", summary)
    return summary


def trainer():
    live = read(OUT / "live.json")
    if live.get("phase") in ("starting", "collecting", "learning", "paused"):
        try:
            p = psutil.Process(live["pid"])
            if p.create_time() <= live["started"] + 2 and "train.py" in p.cmdline():
                return p
        except psutil.NoSuchProcess:
            pass
    return None


def paused():
    if STOP.exists():
        return "paused"
    if shutil.disk_usage(OUT).free < 20 * 2**30:
        return "low_disk"
    return None


def ranking(result):
    return result["map_wins"]["ice"], result["wins"], result["draws"]


def campaign(workers, resume_request):
    if not 1 <= workers <= match_slots.WORKERS:
        raise ValueError("Invalid campaign worker count")
    # Preserve complete 14-game schedule blocks. Use a single frozen policy per
    # update and enough independent jobs to occupy the configured worker pool.
    blocks = (workers + 13) // 14
    terrain_pool.register()
    progress = read(PROGRESS)
    if progress.get("phase") == "passed":
        print("Already passed the full test.", flush=True)
        return
    if resume_request and STOP.exists():
        STOP.unlink()
    progress.pop("error", None)
    progress.update(
        pid=os.getpid(), started=time.time(), target=96, focus="ice",
        ice_per_batch=14 * blocks, games_per_batch=14 * blocks, workers=workers,
        frame_limit=arena.FRAME_LIMIT
    )

    def publish(phase, **data):
        progress.update(phase=phase, updated=time.time(), **data)
        write(PROGRESS, progress)

    try:
        child = trainer()
        if child is not None:
            current = read(OUT / "live.json")
            progress.update(ice_only=current.get("ice_only"), games_per_batch=current["batch"],
                            ice_per_batch=current["batch"] if current.get("ice_only") else current["batch"] * 10 // 14)
            publish("training", next_check=read(OUT / "live.json")["goal"])
            print("Following existing trainer", child.pid, flush=True)
            child.wait()
            if read(OUT / "live.json")["phase"] not in ("complete", "stopped"):
                raise RuntimeError("Existing trainer failed")
        while True:
            reason = paused()
            if reason:
                publish(reason)
                break
            state = read(JOURNAL)
            progress.update(ice_only=ice_only.plan(state), games_per_batch=14 * blocks, ice_per_batch=14 * blocks)
            version = state.get("version", 0)
            if version and version % ROUNDS == 0 and progress.get("checked", 0) < version:
                dev = screen(state, workers, publish)
                if not dev or paused():
                    publish(paused() or "paused")
                    break
                print("Development", dev, flush=True)
                if dev["wins"] == 18:
                    event = 100 + version
                    folder = OUT / "tests" / f"event-{event}"
                    model, book = frozen(state)
                    publish("qualifying", last=dev, event=event)
                    result = challenge.assess(folder, model, book, ACTOR, workers, event, True)
                    progress["test"] = dict(event=event, version=version, **result["overall"])
                    if result["perfect"]:
                        publish("passed", checked=version, last=dev, current=None)
                        break
                best = progress.get("best")
                if not best or ranking(dev) > ranking(best):
                    best = dev
                publish("ready", checked=version, last=dev, best=best, current=None)
                continue
            rounds = ROUNDS - version % ROUNDS
            cmd = [
                sys.executable,
                "-u",
                "train.py",
                str(OUT),
                "--curriculum",
                "--evolve",
                "--ice-focus",
                "--ice-only",
                "--actor",
                str(ACTOR),
                "--book",
                str(PARENT),
                "--seed",
                "510000",
                "--batch",
                "14",
                "--ice-blocks",
                str(blocks),
                "--rounds",
                str(rounds),
                "--workers",
                str(workers),
                "--minutes",
                "120",
                "--device",
                "cuda",
            ]
            cmd.append("--resume")
            publish("training", next_check=version + rounds)
            subprocess.run(cmd, cwd=arena.ROOT, check=True)
            if read(JOURNAL).get("version", 0) == version and not paused():
                raise RuntimeError("No complete batch within session budget")
    except BaseException as e:
        publish("failed", error=str(e)[:240])
        raise


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers", type=int, default=match_slots.WORKERS, choices=range(1, match_slots.WORKERS + 1))
    p.add_argument("--resume", action="store_true", help="Clear a manual pause after acquiring the lock")
    args = p.parse_args()
    with (arena.RUNTIME / "campaign.lock").open("a+b") as lock:
        lock.seek(0)
        try:
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError:
            raise SystemExit("Campaign is already running.") from None
        if not JOURNAL.exists():
            raise SystemExit("Initialize the campaign with train.py before resuming.")
        campaign(args.workers, args.resume)


if __name__ == "__main__":
    main()
