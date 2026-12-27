"""Paired, stock-verified local Ice speed experiments. Never feeds PPO."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
import json
from pathlib import Path
import threading
import time
import uuid

import numpy as np
import torch

import arena
import battle8
import battle_host
import cuda_inference
import duel
import ice_only
import match_slots
import sim_host


BASE = arena.RUNTIME/"campaign-io/6f6b1b3edd/frontier-io.exe"
MODES = ("base", "shared", "cached", "cuda", "combined")
GPU = {"cuda", "combined"}
CACHE = {"cached", "combined"}


def compare(left, right):
    a, b = left["episode"], right["episode"]
    identical = ("seed", "state", "frames", "score", "observation_bytes", "replay", "verified",
                 "choice", "logs", "decisions")
    mismatch = [k for k in identical if left["row"][k] != right["row"][k]]
    for name in ("x", "a", "mask"):
        if not np.array_equal(a[name], b[name]):
            mismatch.append(name)
    errors = {}
    for name in ("logp", "value"):
        if a[name].shape != b[name].shape:
            mismatch.append(name)
            continue
        errors[name] = float(np.max(np.abs(a[name] - b[name])))
        if not np.allclose(a[name], b[name], atol=.002, rtol=.0005):
            mismatch.append(name)
    return dict(mismatch=mismatch, max_abs=errors)


def game(root, mode, job, slot, barrier, limit, micro):
    folder = root/mode
    folder.mkdir()
    seed, side, swap, model, actor, service = job
    actor = BASE if mode == "base" else actor
    seat = duel.player(model, 6, name="Learner", seed=seed, rollout=folder/"steps.dat")
    seat["exe"] = actor
    fixed = battle8.BattleIce(actor, battle8.PARENT)
    fixed.prepare(seat, folder/"sample.book", seed)
    seat["args"].extend(["--choice", str(folder/"choice.txt"), "--book", str(folder/"sample.book"),
                         "--short-game", str(folder/"sales.txt")])
    if micro:
        seat["args"].extend(["--drone-policy", "--intercept-policy", "--micro-log", str(folder/"micro.csv"),
                             "--micro-teach", str(folder/"micro.dat")])
    channel = service.attach(seat) if mode in GPU else None
    runner = (battle_host.runner(slot) if mode in CACHE else
              sim_host.runner_for(sim_host.settings(), slot, training=False))
    # Load and validate all bindings before the paired start.
    if mode in CACHE:
        battle_host.binding(slot)
    enemy = duel.player("native-brutal", side)
    barrier.wait(timeout=90)
    started = time.perf_counter()
    r = runner.run(folder, seat, enemy, "ice", seed, swap, frames=limit, profile=True,
                   verify=False, timeout=900)
    elapsed = time.perf_counter() - started
    if r["fault"] or not r["nativeBrutalVerified"]:
        raise RuntimeError((folder, r.get("error"), r.get("reason")))
    barrier.wait(timeout=900)
    if not runner.verify_replay(folder, timeout=900):
        raise ValueError(f"Stock replay verification failed at {folder}")
    ep = duel.read_steps(folder/"steps.dat", r["score"])
    if channel and len(ep["x"]) != channel.seq:
        raise RuntimeError("Dropped CUDA actor requests")
    battle8.league_pilot.read_influence(folder/"influence.csv", ep, r["frames_played"])
    cpu = json.loads((folder/"arena.cpu.json").read_bytes())
    pipeline = json.loads((folder/"match/pipeline-1.json").read_bytes())
    logs = {name:duel.digest(folder/name) for _,name in battle8.LOGS}
    if micro:
        logs["micro.csv"] = duel.digest(folder/"micro.csv")
        import micro_learning
        micro_learning.records(folder/"micro.dat",r["frames_played"])
        logs["micro.dat"] = duel.digest(folder/"micro.dat")
    row = dict(mode=mode, slot=slot, seed=seed, side=side, swap=swap, actor=duel.digest(actor),
               frames=r["frames_played"], state=r["stateHash"], score=r["score"],
               replay=duel.digest(arena._replay(folder)), verified=duel.digest(folder/"verify.log"),
               choice=duel.digest(folder/"choice.txt"), logs=logs,
               wall_s=elapsed, arena_s=r["wall_s"], job_cpu_s=cpu["user_s"] + cpu["kernel_s"],
               actor_steps=len(ep["x"]), decide_ms=pipeline["decideMs"],
               **battle_host._profile(folder,r["frames_played"]))
    duel.write(folder/"benchmark.json", row)
    return dict(row=row, episode=ep)


def run(args):
    if (not 1 <= args.pairs <= 31 or not 1 <= args.parallel <= 8 or
            not 1024 <= args.frames <= arena.FRAME_LIMIT or args.left == args.right or
            not 1 <= args.seed <= 699_999_900 or (args.micro and "base" in (args.left,args.right))):
        raise ValueError("Invalid speed comparison")
    torch.set_num_threads(1)
    model = args.model.resolve(strict=True)
    actor = args.actor.resolve(strict=True)
    net = battle8.BattleLearner("cuda")
    net.load(model.with_suffix(".pt"))
    count = args.pairs*sum(mode in GPU for mode in (args.left,args.right))
    root = duel.RUNS/"cuda-trials"/uuid.uuid4().hex[:10]
    root.mkdir(parents=True)
    duel.write(root/"plan.json", dict(vars(args), model=str(model), actor=str(actor),
                                    weights=duel.digest(model), executable=duel.digest(actor)))
    print(root, args.left, args.right, flush=True)
    guard = cuda_inference.Inference(net.model, model, count).serve() if count else nullcontext()
    stop = threading.Event()
    with guard as service:
        def pair(i):
            scenario = root/f"{i:02d}"
            scenario.mkdir()
            _, side, swap = ice_only.assignment(i + args.offset)
            job = (args.seed+i, side, swap, model, actor, service)
            barrier = threading.Barrier(2)
            def play(mode, slot):
                try:
                    return game(scenario, mode, job, slot, barrier, args.frames, args.micro)
                except BaseException:
                    barrier.abort()
                    stop.set()
                    raise
            with match_slots.spare_pair(stop) as slots, ThreadPoolExecutor(2) as pool:
                left = pool.submit(play, args.left, slots[i%2])
                right = pool.submit(play, args.right, slots[1-i%2])
                a, b = left.result(), right.result()
            row = dict(left=a["row"], right=b["row"], **compare(a,b))
            duel.write(scenario/"pair.json", row)
            print(i, side, swap, row["left"]["frames"], row["mismatch"],
                  "elapsed", round(a["row"]["wall_s"],2), round(b["row"]["wall_s"],2),
                  "CPU", round(a["row"]["job_cpu_s"],2), round(b["row"]["job_cpu_s"],2), flush=True)
            return row

        with ThreadPoolExecutor(args.parallel) as pool:
            results = list(pool.map(pair, range(args.pairs)))
    stats = service.stats() if service else {}
    def totals(arm):
        return {k:sum(r[arm][k] for r in results) for k in (
            "wall_s", "job_cpu_s", "frames", "actor_steps", "decide_ms", "advance_ms", "view_ms", "play_ms")}
    a, b = totals("left"), totals("right")
    report = dict(left=a, right=b, gpu=stats, speedup=a["wall_s"]/b["wall_s"],
                  matched=sum(not row["mismatch"] for row in results), pairs=args.pairs,
                  max_abs={k:max((r["max_abs"].get(k,0) for r in results)) for k in ("logp","value")})
    duel.write(root/"summary.json", report)
    print(json.dumps(report, indent=2))
    if report["matched"] != len(results):
        raise RuntimeError("Paired simulation differs. Do not promote this configuration.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--actor", required=True, type=Path)
    p.add_argument("--model", type=Path, default=battle8.PARENT)
    p.add_argument("--left", default="base", choices=MODES)
    p.add_argument("--right", default="combined", choices=MODES)
    p.add_argument("--pairs", type=int, default=6)
    p.add_argument("--frames", type=int, default=8192)
    p.add_argument("--parallel", type=int, default=2)
    p.add_argument("--seed", type=int, default=472100000)
    p.add_argument("--offset", type=int, default=0)
    p.add_argument("--micro", action="store_true")
    run(p.parse_args())
