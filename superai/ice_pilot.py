"""Checkpointed local Ice experiment, under the same exclusive lock as v1."""

import argparse
import msvcrt
import os
import shutil
import time
from pathlib import Path

import arena
import campaign
import league_v2 as league
import sim_host
import terrain_pool
from duel import digest, write
from ice_runner import ACTOR, OUT, WORKERS, collect, frozen, load, snapshot

STATE = OUT / "state.json"
STATUS = OUT / "progress.json"
STOP = OUT / "STOP"
CHAMPION = OUT / "champion.json"


def initialize():
    old = load(campaign.JOURNAL)
    model, book = campaign.frozen(old)
    latest = load(campaign.OUT / "development" / model.stem / "summary.json")
    best = load(campaign.PROGRESS)["best"]
    chosen = max((latest, best), key=campaign.ranking)
    base = campaign.OUT / f"v{chosen['version']:04}.bin"
    incumbent = snapshot(campaign.ACTOR, base)
    metrics = load(base.with_suffix(".json"))["metrics"]
    if (
        incumbent["sha256"] != metrics["sha256"]
        or incumbent["book"] != metrics["book_sha256"]
    ):
        raise ValueError("Incumbent hashes do not match")
    start = time.time()
    p = dict(
        started=start,
        deadline=start + 7200,
        workers=WORKERS,
        round=-1,
        history=[],
        incumbent=base.stem,
        champion=base.stem,
        promoted=False,
    )
    state = dict(
        progress=p,
        incumbent=incumbent,
        parent=base.with_suffix(".book").read_text(),
        stage="pilot",
        performance={},
        openings=[],
        seed_model=digest(base.with_suffix(".pt")),
        actor=digest(ACTOR),
        host=digest(arena.HOST),
        runner=digest(arena.RUNNER.with_suffix(".dll")),
    )
    write(CHAMPION, incumbent)
    write(STATE, state)
    return state


def publish(state, phase, **more):
    p = state["progress"]
    if p.get("phase") != phase:
        print(time.strftime("%H:%M:%S"), phase, "round", p["round"], flush=True)
    p.update(phase=phase, pid=os.getpid(), updated=time.time(), **more)
    write(STATUS, p)


def commit(state):
    write(STATE, state)
    write(STATUS, state["progress"])


def configure_parallel_ppo(state, requested=None):
    """Keep ordinary checkpoints on stock PPO until explicitly opted in."""
    previous = state.get("parallel_ppo", False)
    enabled = previous if requested is None else requested
    if enabled:
        hashes = {name: digest(Path(__file__).with_name(name))
                  for name in ("gpu_ppo_opt.py", "learn_v2.py")}
        if previous and state.get("ppo_hashes") != hashes:
            raise ValueError("Pinned PPO sources changed. Restore the pinned files or use --no-parallel-ppo.")
        state["ppo_hashes"] = hashes
    else:
        state.pop("ppo_hashes", None)
    state["parallel_ppo"] = state["progress"]["parallel_ppo"] = enabled
    return previous != enabled


def reason_to_pause():
    if STOP.exists():
        return "paused"
    if shutil.disk_usage(OUT).free < 20 * 2**30:
        return "low_disk"


def gather(state, number, end=None, spare=None):
    demo = number == 0
    tasks = []
    for g in league.fixtures(number, state["performance"]):
        task = dict(
            g,
            role="demo" if demo else "training",
            round=number,
            policy=None if demo else state["latest"],
            sample_book=league.opening_book(
                state["parent"], state["openings"], g["seed"]
            ),
        )
        if not demo and state.get("decoder"):
            task["decoder"] = state["decoder"]
        if g["enemy"] == "frozen":
            archive = state.get("archive", [])
            task["historical"] = ([state["incumbent"]] + archive)[
                g["seed"] % (1 + len(archive))
            ]
        tasks.append(task)
    phase = "demonstrations" if demo else "training"

    def show(rows):
        if spare:
            state["progress"]["prefetched"] = spare.fill(len(tasks) - len(rows))
        publish(state, phase, batch=league.tally(rows, len(tasks)))

    show([])
    start = time.monotonic()
    rows = collect(tasks, show, end)
    return rows, time.monotonic() - start


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--parallel-ppo", action=argparse.BooleanOptionalAction, default=None,
        help="Use parallel CUDA recurrent gradient segments for v2 PPO. The selection persists across resumes.",
    )
    parser.add_argument(
        "--observer-proof",
        type=Path,
        help="Verified parser equivalence receipt at a clean boundary",
    )
    parser.add_argument(
        "--prepare", action="store_true", help="collect demonstrations only"
    )
    args = parser.parse_args()
    terrain_pool.register()
    (OUT / "receipts").mkdir(parents=True, exist_ok=True)
    with (arena.RUNTIME / "campaign.lock").open("a+b") as lock:
        lock.seek(0)
        try:
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError:
            raise SystemExit("Campaign is already running") from None
        if campaign.trainer() is not None:
            raise SystemExit("Previous trainer has not paused yet")
        if args.resume:
            STOP.unlink(missing_ok=True)
        state = load(STATE) if STATE.exists() else initialize()
        try:
            speed = sim_host.settings()
            state["progress"]["simulator"] = (
                {k: speed[k] for k in ("mode", "verify_mode", "affinity", "summary")}
                if speed else None
            )
            if state["stage"] == "retained":
                publish(state, "retained")
                campaign.campaign(WORKERS, args.resume)
                return
            if (
                state["actor"] != digest(ACTOR)
                or state["host"] != digest(arena.HOST)
                or state["runner"] != digest(arena.RUNNER.with_suffix(".dll"))
            ):
                raise ValueError("Pilot binaries changed since the checkpoint")
            frozen(state["incumbent"])
            if configure_parallel_ppo(state, args.parallel_ppo):
                commit(state)
            if args.observer_proof:
                from check_observer import approved

                n = state["progress"]["round"] + 1
                if any((OUT / "receipts").glob(f"training-{n}-*.json")):
                    raise ValueError(
                        "Wait for a clean training checkpoint to switch decoder"
                    )
                state["decoder"] = approved(args.observer_proof)
                state["progress"]["decoder"] = "reuse"
                commit(state)
            if reason_to_pause():
                publish(state, reason_to_pause())
                return
            publish(state, "setup", error=None)
            if args.prepare:
                if state["progress"]["round"] >= 0:
                    raise ValueError("Demonstrations already completed")
                rows, seconds = gather(state, 0, state["progress"]["started"] + 900)
                state["demo_seconds"] = seconds
                commit(state)
                publish(
                    state,
                    "paused",
                    reason=f"{len(rows)} verified demonstrations prepared",
                )
                return
            from ice_training import run

            run(state)
        except BaseException as exc:
            publish(state, "failed", error=str(exc)[:320])
            raise


if __name__ == "__main__":
    main()
