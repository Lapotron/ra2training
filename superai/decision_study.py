"""Training and analysis for the isolated decision trial."""

import csv
from pathlib import Path
import time

import numpy as np
import torch

import decision_trial as trial
from duel import digest, read_steps, write
import head_credit
import ice8
import ice_credit
import learner

load = trial.pilot.load
OUTPUTS = [m+ext for m in trial.LAMBDAS for ext in (".bin", ".pt")]


def read_phase(root, stage):
    folder = root / stage
    plan, result = load(folder/"plan.json"), load(folder/"results.json")
    modes = trial.variants(root, stage)[1]
    games = trial.fixtures(stage, plan["block"])
    if (plan["fixtures"] != games or plan["modes"] != modes or plan["stage"] != stage
            or plan["greedy"] is not (stage == "screen") or plan["lambdas"] != trial.LAMBDAS
            or plan["limit"] not in trial.arena.RECORDED_LIMITS or result["plan"] != digest(folder/"plan.json")
            or plan["files"] != trial.pins(trial.inputs(root, stage, Path(plan["actor"])))):
        raise ValueError("Stale decision experiment")
    expected = [(g, m) for g in games for m in modes]
    episodes = {mode:[] for mode in modes}
    for (g, mode), r in zip(expected, result["rows"], strict=True):
        out = folder/f"{g['seed']}-{mode}"
        if (r["plan"] != result["plan"] or r["verified"] is not True or r["mode"] != mode
                or any(g[k] != r[k] for k in ("seed","side","swap"))
                or load(out/"receipt.json") != r or digest(out/"steps.dat") != r["trajectory"]
                or any(digest(out/(k+".csv")) != r[k] for k in trial.TRACES)):
            raise ValueError("Invalid decision trial evidence")
        ep = read_steps(out/"steps.dat", r["score"])
        ep["head_active"] = trial.pilot.read_influence(out/"influence.csv", ep, r["frames"])
        # Same long-distance reward as the 8M parent. No event bonuses.
        row = dict(kind=g["kind"], context=3+(g["side"]>=5)+(g["side"]==9))
        ice_credit.shape(row, ep, learner.GAMMA)
        discount = learner.GAMMA ** np.arange(len(ep["reward"]))
        payoff = (2*r["score"]-1)*discount[-1]
        if abs(ep["reward"] @ discount - payoff) > .00001:
            raise ValueError("Potential changed the discounted result")
        episodes[mode].append(ep)
    return episodes, result["rows"]


def learn(root):
    torch.set_num_threads(1)
    parent = trial.PARENT.with_suffix(".pt")
    path = root/"learning.json"
    data, _ = read_phase(root, "collect")
    games = data["control"]
    inputs = trial.pins([parent, root/"collect/plan.json", root/"collect/results.json",
                         *[Path(m.__file__) for m in (trial, head_credit, learner, ice8, ice_credit)],
                         Path(__file__)])
    if path.exists():
        prev = load(path)
        if (prev["inputs"] != inputs or prev["outputs"] != trial.pins([root/p for p in OUTPUTS])
                or prev["lambdas"] != trial.LAMBDAS):
            raise ValueError("Changed learner or candidate files")
        return
    if any((root/p).exists() for p in OUTPUTS):
        raise ValueError("Partial candidates preserved")
    active = np.concatenate([ep["head_active"] for ep in games])
    if not active.any():
        raise ValueError("No decisions changed commands")
    disabled = tuple(int(i) for i in np.flatnonzero(~active.any(axis=0)))
    trials = {}
    print("Replay checks complete. Training from", parent, "on", len(games), "games", flush=True)
    for name, lam in trial.LAMBDAS.items():
        net = ice8.IceLearner("cuda").load(parent)
        if any(group["lr"] != ice8.RATE for group in net.optimizer.param_groups):
            raise ValueError("Unexpected parent learning rate")
        if not (root/"parent.bin").exists():
            net.export(root/"parent.bin")
        if digest(root/"parent.bin") != digest(trial.PARENT):
            raise ValueError("Wrong actor weights")
        batch = [dict(ep, gae_lambda=lam) for ep in games]
        start = time.monotonic()
        stats = head_credit.fit(net, batch, disabled=disabled)
        elapsed = time.monotonic() - start
        if stats["head_counts"] != active.sum(0).tolist():
            raise ValueError("Unexpected actor mask")
        for key in ("approx_kl", "clip_fraction", "entropy"):
            stats["active_"+key] = stats[key]*stats["steps"]/stats["actor_steps"]
        weights = [(learner.GAMMA*lam)**(len(ep["a"])-1-int(np.flatnonzero(ep["head_active"].any(1))[0]))
                   for ep in games if ep["head_active"].any()]
        stats.update(gae_lambda=lam, lr=ice8.RATE, first_outcome_weight=float(np.median(weights)),
                     credit_seconds=elapsed, cuda_recurrent_batches=net.parallel_batches)
        net.save(root/(name+".pt"))
        net.export(root/(name+".bin"))
        trials[name] = stats
        print(name, stats, flush=True)
        del net
    write(path, dict(inputs=inputs, outputs=trial.pins([root/p for p in OUTPUTS]),
                     lambdas=trial.LAMBDAS, trials=trials, device=torch.cuda.get_device_name(),
                     parent=3, disabled=disabled, promoted=False))


def activity(eps):
    active = np.concatenate([ep["head_active"] for ep in eps])
    choices = np.concatenate([ep["mask"].sum(axis=-1)>1 for ep in eps])
    opening = np.concatenate([ep["x"][:,0]*30000 < 8000 for ep in eps])
    windows = active.any(axis=1)
    return dict(steps=len(active), affected=int(windows.sum()), fraction=float(windows.mean()),
                by_head=active.sum(0).tolist(), nonforced=choices.sum(0).tolist(),
                early_steps=int(opening.sum()), early_affected=int(windows[opening].sum()),
                early_by_head=active[opening].sum(0).tolist())


def behavior(folder, rows):
    first_attack, peak, labs, plants, radar, healthy = [], [], 0, 0, 0, 0
    for r in rows:
        game = folder/f"{r['seed']}-{r['mode']}"
        with (game/"cash.csv").open(newline="") as stream:
            cash = list(csv.DictReader(stream))
        peak.append(max(int(a["miners"]) for a in cash))
        labs += any(int(a["lab"]) for a in cash)
        radar += any(int(a["radar"]) for a in cash)
        plants += any(int(a["plants"]) for a in cash)
        with (game/"squad.csv").open(newline="") as stream:
            advance = next((a for a in csv.DictReader(stream) if a["phase"]=="advance"), None)
        if advance:
            first_attack.append(int(advance["frame"]))
            healthy += int(advance["ready"])>=3
    return dict(advance_games=len(first_attack), first_advance_ready3=healthy,
                median_first_advance=float(np.median(first_attack)) if first_attack else None,
                median_peak_miners=float(np.median(peak)), radar=radar, labs=labs, plants=plants)


def report(root):
    summary = {"promoted":False}
    for stage in ("collect", "screen"):
        data, rows = read_phase(root, stage)
        phases = {}
        for m, eps in data.items():
            group = [r for r in rows if r["mode"]==m]
            outcomes = [r["score"] for r in group]
            reference = "control" if m in trial.LAMBDAS else "base"
            others = [r for r in rows if r["mode"]==reference]
            pairs = [(r["hash"]==o["hash"], r["score"]-o["score"]) for r,o in zip(group,others,strict=True)]
            phases[m] = dict(**activity(eps), **behavior(root/stage,group),
                             wdl=[outcomes.count(x) for x in (1,.5,0)], reference=reference,
                             identical_final_states=sum(x for x,_ in pairs),
                             better_equal_worse=[sum(int(np.sign(x)==s) for _,x in pairs) for s in (1,0,-1)])
            print(stage, m, phases[m], flush=True)
        summary[stage] = phases
    write(root/"summary.json", summary)
