"""Ice v2 PPO and qualification. All model updates consume complete training batches."""

import os
import time
from collections import Counter
from copy import deepcopy
from pathlib import Path

import torch

import campaign
import challenge
import league_v2 as league
import learn_v2 as learn
from duel import digest, write
from ice_pilot import CHAMPION, commit, configure_parallel_ppo, gather, publish, reason_to_pause
from ice_runner import ACTOR, OUT, WORKERS, collect, frozen, snapshot
from learner import _atomic_file
from ice_schedule import SpareSlots, benchmark_task


def adam(model):
    return torch.optim.Adam(model.parameters(), lr=3e-4, fused=True)


def _backend(state):
    if state.get("parallel_ppo", False):
        configure_parallel_ppo(state)
        import gpu_ppo_opt
        return gpu_ppo_opt
    return learn


def restore(state, device):
    torch.manual_seed(203723)
    model = _backend(state).Policy()
    if state["progress"]["round"] < 0:
        pt = Path(state["incumbent"]["model"]).with_suffix(".pt")
        if digest(pt) != state["seed_model"]:
            raise ValueError("Changed initialization")
        learn.warm_start(model, pt)
        model.to(device)
        return model, adam(model), None
    frozen(state["latest"])
    pt = Path(state["latest"]["model"]).with_suffix(".pt")
    if digest(pt) != state["checkpoint"]:
        raise ValueError("Changed training checkpoint")
    data = torch.load(pt, map_location="cpu", weights_only=True)
    if (
        data["round"] != state["progress"]["round"]
        or data["format"] != learn.MODEL_MAGIC
    ):
        raise ValueError("Mismatched player checkpoint")
    model.load_state_dict(data["model"])
    model.to(device)
    anchor = deepcopy(model).eval().requires_grad_(False)
    anchor.load_state_dict(data["anchor"])
    optimizer = adam(model)
    optimizer.load_state_dict(data["optimizer"])
    torch.set_rng_state(data["rng"])
    return model, optimizer, anchor


def summarize(number, rows, metrics, collect_s, learn_s):
    ice = [r for r in rows if r["map"] == "ice"]
    starts = {
        str(i): league.tally(
            [r for r in ice if r["swap"] == swap], sum(r["swap"] == swap for r in ice)
        )
        for i, swap in ((0, False), (6, True))
    }
    for item in starts.values():
        item["games"] = item["completed"]
    costs = Counter()
    for r in rows:
        costs.update(r["profile"])
    effective = [
        n / max(k, 1)
        for n, k in zip(metrics["effective"], metrics["opportunities"], strict=True)
    ]
    return dict(
        round=number,
        games=len(rows),
        wins=sum(r["score"] == 1 for r in rows),
        ice_games=len(ice),
        ice_wins=sum(r["score"] == 1 for r in ice),
        collect_s=collect_s,
        learn_s=learn_s,
        frames=sum(r["frames_played"] for r in rows),
        starts=starts,
        opponents=dict(Counter(r["enemy"] for r in rows)),
        profile=dict(costs),
        effective=effective,
        metrics=metrics,
    )


def update(state, player, rows, seconds, device):
    model, opt, anchor = player
    p = state["progress"]
    n = p["round"] + 1
    if len(rows) != (14 if n else 24) or any(
        r["role"] != ("training" if n else "demo")
        or r["round"] != n
        or not r["verified"]
        or r["fault"]
        or r["policy"] != state.get("latest")
        for r in rows
    ):
        raise ValueError("Incomplete or stale learning batch")
    episodes = [learn.read(Path(r["out"]) / "steps.dat", r["score"]) for r in rows]
    if n == 0:
        publish(state, "imitation")
        p["benchmark"] = learn.benchmark(model, episodes, device)
        print("CUDA comparison", p["benchmark"], flush=True)
    backend = _backend(state)
    use_parallel = bool(state.get("parallel_ppo") and n and opt.state)
    start = time.monotonic()
    metrics = backend.learn(
        model,
        opt,
        episodes,
        device,
        imitation=n == 0,
        anchor=anchor,
        round_no=n,
        amp=p["benchmark"]["amp"],
    )
    metrics["parallel_ppo"] = use_parallel
    if n == 0:
        anchor = deepcopy(model).eval().requires_grad_(False)
        opt = adam(model)
    torch.cuda.synchronize()
    learn_s = time.monotonic() - start
    for row in rows:
        track = state["performance"].setdefault(row["enemy"], [0, 0])
        track[0] += 1
        track[1] += row["score"]
        if row["enemy"].startswith("brutal-"):
            state["openings"].append(
                {
                    k: row[k]
                    for k in (
                        "enemy",
                        "split",
                        "context",
                        "opening",
                        "seed",
                        "swap",
                        "score",
                    )
                }
            )
    path = OUT / f"ice-{n:05}.bin"
    with _atomic_file(path.with_suffix(".pt")) as f:
        torch.save(
            dict(
                format=learn.MODEL_MAGIC,
                model=model.state_dict(),
                anchor=anchor.state_dict(),
                optimizer=opt.state_dict(),
                round=n,
                rng=torch.get_rng_state(),
            ),
            f,
        )
        f.flush()
        os.fsync(f.fileno())
    learn.export(model, path)
    with _atomic_file(path.with_suffix(".book")) as f:
        f.write(league.opening_book(state["parent"], state["openings"]).encode("ascii"))
    ref = snapshot(ACTOR, path)
    if not n or n % 3 == 0:
        state["archive"] = (state.get("archive", []) + [ref])[-16:]
    state.update(latest=ref, checkpoint=digest(path.with_suffix(".pt")))
    info = summarize(n, rows, metrics, seconds, learn_s)
    p.update(round=n, updated=time.time())
    p["history"].append(info)
    write(
        path.with_suffix(".json"),
        dict(policy=ref, summary=info, receipts=[Path(r["out"]).name for r in rows]),
    )
    commit(state)
    print(
        "Checkpoint",
        path.name,
        info["wins"],
        "wins,",
        info["ice_wins"],
        "standard Ice,",
        metrics,
        flush=True,
    )
    return model, opt, anchor


def split_rows(rows):
    return {role: [r for r in rows if r["role"] == role] for role in league.ROLES}


def compare(state):
    p = state["progress"]
    plan = list(league.comparison())
    tasks = [benchmark_task(g, state, role) for g in plan for role in league.ROLES]

    def show(rows):
        publish(state, "comparing", evaluation=league.report(plan, split_rows(rows)))

    show([])
    rows = collect(tasks, show, p["deadline"])
    if reason_to_pause():
        return
    results = split_rows(rows)
    promoted, reason, intervals = league.promotion(plan, results)
    write(
        OUT / "comparison.json",
        dict(
            plan=plan,
            results=results,
            promoted=promoted,
            reason=reason,
            paired_win_delta_ci95=intervals,
        ),
    )
    p.update(
        promoted=promoted,
        reason=reason,
        intervals=intervals,
        evaluation=league.report(plan, results),
    )
    print("Paired comparison", reason, p["evaluation"], intervals, flush=True)
    if promoted:
        state["stage"] = "screen"
        state["champion"] = state["latest"]
        p["champion"] = state["latest"]["name"]
    else:
        state["stage"] = "retained"
    commit(state)


def evaluate(state):
    p = state["progress"]
    version = p["round"]
    full = state["stage"] == "qualify"
    if full:
        plan = list(challenge.schedule(40000 + version, True))
    else:
        plan = [
            dict(
                map=g["map"],
                seed=g["seed"] + 50_000_000,
                swap=g["swap"],
                enemy_side=g["side"],
                enemy="brutal-" + challenge.NAMES[g["side"]],
                split="development",
            )
            for g in campaign.development(version)
        ]
    role = "qualification" if full else "development"
    tasks = [dict(g, round=version, role=role, policy=state["latest"]) for g in plan]

    def show(rows):
        publish(
            state,
            "qualifying" if full else "testing",
            qualification=league.tally(rows, len(plan)),
        )

    show([])
    rows = collect(tasks, show)
    if len(rows) != len(plan):
        return
    passed = all(
        r["score"] == 1
        and r["verified"]
        and not r["fault"]
        and r["nativeBrutalVerified"]
        for r in rows
    )
    write(OUT / f"{role}-{version}.json", dict(plan=plan, rows=rows, passed=passed))
    if passed and full and len(rows) == 96:
        state["stage"] = "passed"
        state["champion"] = state["latest"]
        p["champion"] = state["latest"]["name"]
    elif passed and not full and len(rows) == 18:
        state["stage"] = "qualify"
    else:
        state["stage"] = "continued"
    commit(state)


def run(state):
    spare = SpareSlots(state) if state["stage"] == "pilot" else None
    try:
        _loop(state, spare)
    finally:
        if spare:
            spare.close()


def _loop(state, spare):
    p = state["progress"]
    device = torch.device("cuda")
    torch.set_num_threads(2)
    player = None
    while True:
        if state.get("champion"):
            frozen(state["champion"])
            write(CHAMPION, state["champion"])
        pause = reason_to_pause()
        if pause:
            publish(state, pause)
            return
        stage = state["stage"]
        if stage == "passed":
            publish(state, "passed")
            return
        if spare and stage != "pilot":
            spare.close()
            spare = None
        if stage == "retained":
            publish(state, "retained")
            # Keep the exclusive lock while handing training back to the saved v1 run.
            campaign.campaign(WORKERS, True)
            return
        if stage == "comparison":
            compare(state)
            continue
        if stage in ("qualify", "screen"):
            evaluate(state)
            continue
        n = p["round"] + 1
        end = p["started"] + 4200 if stage == "pilot" else None
        # Leave the last 50 minutes for the paired evaluation. End collection
        # at the boundary even when a long match would delay the comparison.
        if end and n and time.time() + 90 >= end:
            state["stage"] = "comparison"
            commit(state)
            continue
        if end and not n and time.time() >= end:
            state["stage"] = "retained"
            p["reason"] = "No complete demonstration batch before cutoff"
            commit(state)
            continue
        if player is None:
            player = restore(state, device)
        rows, elapsed = gather(state, n, end, spare if n else None)
        if len(rows) != (14 if n else 24):
            if end and time.time() >= end - 1:
                state["stage"] = "comparison" if n else "retained"
                p["reason"] = "Training cutoff reached during collection"
                commit(state)
                continue
            raise ValueError("Incomplete collection")
        elapsed += state.pop("demo_seconds", 0)
        player = update(state, player, rows, elapsed, device)
        if stage == "continued" and n % 3 == 0:
            state["stage"] = "screen"
            commit(state)
