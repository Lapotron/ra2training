"""Imitate the expert's distinguishable economy orders on verified V1 games.

From superai, run python -B economy_teacher.py runs/economy/<experiment>.
The original sampled policy is checked against the frozen model. Expert
alternatives are separate supervision and never become behavior probabilities.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import re
import tempfile

import numpy as np
import torch

import arena
import benchmark
from duel import RUNS, digest, read_steps, write
import learner
import training_replays as tr


COLUMNS = ("frame,credits,power,refs,factories,miners,tanks,plants,radar,lab,committed,forecast,"
           "free,construction,progress,vehicle,vehicle_progress,request,unit_request,plant_offer,"
           "expert,decision,equivalent").split(",")
CHOICES = ("army", "growth", "technology")
KL_BUDGET = 0.02


def require(test, message):
    if not test:
        raise ValueError(message)


def _targets(ep, labels, equivalent):
    n = len(ep["x"])
    labels, equivalent = np.asarray(labels), np.asarray(equivalent)
    require(labels.shape == equivalent.shape == (n,)
            and labels.dtype.kind == equivalent.dtype.kind == "i"
            and np.isin(labels, (-1, 0, 1, 2)).all()
            and np.isin(equivalent, (-1, 1, 2, 3, 4, 5, 6)).all()
            and np.array_equal(labels < 0, equivalent < 0), "Invalid expert labels")
    active = labels >= 0
    accepted = (equivalent[:, None] & np.array([1, 2, 4]) != 0) & active[:, None]
    legal = np.asarray(ep["mask"])[:, 0]
    require(legal.dtype == bool and legal.shape == accepted.shape
            and np.all(accepted[active, labels[active]])
            and not (accepted & ~legal).any()
            and np.all((legal & ~accepted).any(1)[active]),
            "Expert order has no legal alternative or inconsistent equivalence")
    return accepted


def load_labels(path, ep, frames=None):
    """Return integer expert and equivalent-bitmask arrays in rollout order."""
    n = len(ep["x"])
    require(n > 0 and ep["a"].shape == (n, 4) and ep["mask"].shape == (n, 4, 3)
            and np.allclose(ep["x"][:, 0] * 30000, np.arange(n)*128, rtol=0, atol=.01),
            "Invalid decision clock")
    labels = np.full(n, -1, dtype=np.int64)
    groups = labels.copy()
    count = 0
    with Path(path).open(encoding="utf8", newline="") as stream:
        rows = csv.reader(stream, strict=True)
        require(next(rows, None) == COLUMNS, "Unexpected cash.csv header")
        for tick, row in enumerate(rows):
            step = tick // 8
            require(step < n and len(row) == len(COLUMNS) and row[0] == str(tick * 16)
                    and row[-2] == str(ep["a"][step, 0]), f"Decision mismatch at tick {tick}")
            count += 1
            if tick % 8:
                continue
            require(abs(float(ep["x"][step, 1])*5000 - int(row[1])) <= .1,
                    f"Observation and credits disagree at decision {step}")
            labels[step], groups[step] = int(row[-3]), int(row[-1])
    require((count + 7)//8 == n and (frames is None or
            (type(frames) is int and frames > 0 and count == (frames+15)//16)),
            "Incomplete or trailing cash records")
    _targets(ep, labels, groups)
    return labels, groups


def _behavior(checkpoint):
    net = learner.Learner("cpu").load(checkpoint)
    net.model.eval().requires_grad_(False)
    signature = hashlib.sha256(learner.MODEL_MAGIC)
    for parameter in net.model.actor_parameters():
        signature.update(parameter.numpy().astype("<f4", copy=False).tobytes())
    require(signature.hexdigest() == digest(Path(checkpoint).with_suffix(".bin")),
            "Checkpoint and deployed actor differ")
    return net


@torch.no_grad()
def _features(net, episodes):
    games, targets = [], []
    for ep in episodes:
        game = learner._prepare(ep, ppo=False)
        x, mask, actions, _ = game
        require(np.array_equal(ep["a"], actions) and np.array_equal(ep["mask"], mask)
                and np.allclose(x[:, 0]*30000, np.arange(len(x))*128, rtol=0, atol=.01)
                and all(np.shape(ep[k]) == (len(x),) and np.isfinite(ep[k]).all()
                        for k in ("logp", "value")), "Invalid sampled rollout")
        games.append(game)
        targets.append(_targets(ep, ep["expert"], ep["equivalent"]))
    # Verify all four original heads and the critic, including unlabeled turns.
    net._verify(games, episodes, packed=False)
    features, legal, game_ids = [], [], []
    for i, (x, mask, _, _) in enumerate(games):
        encoded = net.model.encode(torch.from_numpy(x))
        states, _ = net.model.gru(encoded.unsqueeze(0))
        features.append(torch.cat((states[0], torch.ones(len(x), 1)), dim=1))
        legal.append(torch.from_numpy(mask[:, 0]))
        game_ids.append(torch.full((len(x),), i))
    return (torch.cat(features), torch.cat(legal), torch.from_numpy(np.concatenate(targets)),
            torch.cat(game_ids))


def _log_probs(features, weights, legal):
    return (features @ weights.T).masked_fill(~legal, torch.finfo(features.dtype).min).log_softmax(-1)


def _nll(logp, accepted):
    """One loss per labeled row. Equivalent orders share their probability."""
    return -logp.masked_fill(~accepted, -torch.inf).logsumexp(dim=1)


def _metrics(logp, accepted):
    chosen = logp.argmax(1)
    return dict(n=len(logp), nll=float(_nll(logp, accepted).mean()),
                agreement=float(accepted.gather(1, chosen[:, None]).float().mean()),
                probability=float((logp.exp()*accepted).sum(1).mean()))


def _train(features, legal, accepted, initial, epochs):
    active = accepted.any(1)
    require(active.any(), "No controllable expert decisions")
    prior = _log_probs(features, initial, legal)
    local = initial.clone().requires_grad_()
    opt = torch.optim.Adam([local], lr=.003)

    def divergence(logp):
        return (prior.exp() * (prior-logp)).sum(-1).mean()

    for _ in range(epochs):
        opt.zero_grad(set_to_none=True)
        logp = _log_probs(features, local, legal)
        # Keep the new head near the original on unlabeled states too.
        loss = _nll(logp[active], accepted[active]).mean() + .5*divergence(logp)
        loss.backward()
        torch.nn.utils.clip_grad_norm_([local], 1.0, error_if_nonfinite=True)
        opt.step()

    # The constraint covers this fold's training trajectories only.
    update = local.detach() - initial
    scale = 1.0
    while scale > 1e-7:
        candidate = initial + update*scale
        logp = _log_probs(features, candidate, legal)
        kl = float(divergence(logp))
        if kl <= KL_BUDGET and _nll(logp[active], accepted[active]).mean() <= _nll(
                prior[active], accepted[active]).mean():
            return candidate, kl, scale
        scale *= .5
    raise ValueError("No stable economy improvement on training labels")


def _learn(net, episodes, epochs):
    features, legal, accepted, ids = _features(net, episodes)
    out = net.model.out
    initial = torch.cat((out.weight[:3], out.bias[:3, None]), 1)
    active = accepted.any(1)
    require(active.any(), "No controllable expert decisions")
    prior = _log_probs(features, initial, legal)
    # Leave each match out in turn. No seed from the held-out match participates
    # in its optimizer, KL control or stopping rule. Final fitting uses all demos.
    held, fold_sizes = [], []
    for i in range(len(episodes)):
        train, test = ids != i, (ids == i) & active
        fold_sizes.append(int(test.sum()))
        if not test.any() or not (train & active).any():
            continue
        weights, _, _ = _train(features[train], legal[train], accepted[train], initial, epochs)
        held.append(_log_probs(features[test], weights, legal[test]))
    weights, kl, scale = _train(features, legal, accepted, initial, epochs)
    result = _log_probs(features, weights, legal)
    labels = np.concatenate([ep["expert"] for ep in episodes])
    metrics = dict(episodes=len(episodes), decisions=len(features), labeled=int(active.sum()),
                   support=dict(zip(CHOICES, [int((labels == k).sum()) for k in range(3)])),
                   ambiguous=int((accepted.sum(1) > 1).sum()), labels_per_game=fold_sizes,
                   before=_metrics(prior[active], accepted[active]),
                   after=_metrics(result[active], accepted[active]),
                   leave_one_game_out=_metrics(torch.cat(held), accepted[active]) if held else None,
                   mean_kl=kl, kl_budget=KL_BUDGET, step_scale=scale, epochs=epochs)
    with torch.no_grad():
        out.weight[:3].copy_(weights[:, :-1])
        out.bias[:3].copy_(weights[:, -1])
        # Old PPO momentum belongs to the previous economy readout.
        for parameter in (out.weight, out.bias):
            for buf in net.optimizer.state.get(parameter, {}).values():
                if torch.is_tensor(buf) and buf.shape == parameter.shape:
                    buf[:3].zero_()
    return metrics


def fit(checkpoint, episodes, folder, *, epochs=40):
    """Fit caller-verified episodes. The CLI also validates all file receipts."""
    checkpoint, episodes, folder = Path(checkpoint).resolve(strict=True), list(episodes), Path(folder).resolve()
    require(episodes and type(epochs) is int and epochs > 0, "Expected episodes and positive epochs")
    require(not folder.is_relative_to((RUNS/"campaign").resolve()) and not folder.exists(),
            "Use a new candidate directory outside the campaign")
    net = _behavior(checkpoint)
    stats = _learn(net, episodes, epochs)
    stats.update(checkpoint=digest(checkpoint), prior_actor=digest(checkpoint.with_suffix(".bin")),
                 sources=[ep.get("source") for ep in episodes])
    folder.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=folder.parent) as tmp:
        stage = Path(tmp)
        net.save(stage/"candidate.pt")
        net.export(stage/"candidate.bin")
        stats.update(candidate=digest(stage/"candidate.pt"), actor=digest(stage/"candidate.bin"))
        write(stage/"stats.json", stats)
        stage.rename(folder)
    return stats


def _episode(root, plan, receipt, checkpoint):
    seed = receipt["seed"]
    game = root/f"{seed}-expert"
    require(receipt == tr._read(game/"receipt.json") and receipt["mode"] == "expert"
            and receipt["verified"] is True and receipt["plan"] == digest(root/"plan.json")
            and receipt["evidence"] == benchmark._evidence(game)
            and receipt["trajectory"] == digest(game/"steps.dat") and receipt["cash"] == digest(game/"cash.csv"),
            f"Unverified or changed expert evidence for seed {seed}")
    manifest, cfg = tr._read(game/tr.MANIFEST), tr._read(game/tr.CONFIG)
    raw, config = arena._results(game), tr._read(game/"duel.json")
    actor = config["bots"]["Learner"]
    args = actor["args"]
    require(actor["path"] == plan["actor"]
            and manifest["bots"]["Learner"]["sha256"] == plan["files"][plan["actor"]]
            and args.count("--economy-expert") == 1
            and all(option in args for option in plan["modes"]["expert"]),
            f"Not the planned teacher actor at {game}")
    for option, target in (("--model", checkpoint.with_suffix(".bin")), ("--rollout", game/"steps.dat"),
                           ("--cash-log", game/"cash.csv")):
        require(args.count(option) == 1 and args.index(option)+1 < len(args)
                and Path(args[args.index(option)+1]).resolve() == target, f"Wrong {option} at {game}")
    seats = cfg["seats"]
    require(len(seats) == 2 and [s["name"] for s in seats] == ["Learner", "native-brutal"]
            and seats[0]["side"] == 6 and seats[1]["nativeAi"] is True
            and cfg["intervalFrames"] == config["intervalFrames"] == 16
            and config["seed"] == cfg["seed"] == raw["seed"] == seed
            and config["map"] == cfg["map"] == manifest["map"]
            and raw["stateHash"] == receipt["hash"] and raw["gameTimeFrames"] == receipt["frames"]
            and raw["nativeBrutalVerified"] is True and not raw["faults"] and not raw["timingFault"]
            and raw["timingMode"] == "lockstep" and receipt["score"] == {"p1": 1, "p2": 0, None: .5}[raw["winner"]],
            f"Invalid recorded game at {game}")
    tr.recorded_limit(config, cfg, raw)
    tr._log(game/"verify.log", dict(frames_played=receipt["frames"], stateHash=receipt["hash"]),
            dict(status=raw["status"], winners=[raw["winner"]] if raw["winner"] else [],
                 rulesHash=manifest["roundHashes"]["1"]["rulesHash"], mapSha256=manifest["mapSha256"]))
    replay = tr._read(game/tr.REPLAY)
    hashes = int(re.search(r"verified hashes=(\d+) ", (game/"verify.log").read_text())[1])
    require(replay["header"]["seed"] == seed and replay["header"]["map_name"] == cfg["map"]
            and replay["startup"]["map_sha256"] == cfg["mapSha256"] == manifest["mapSha256"]
            and replay["ending"]["state_hash"] == int(receipt["hash"], 16)
            and hashes == len(replay["ticks"]) and all(t.get("state_hash") is not None for t in replay["ticks"]),
            f"Incomplete replay verification at {game}")
    ep = read_steps(game/"steps.dat", receipt["score"])
    ep["expert"], ep["equivalent"] = load_labels(game/"cash.csv", ep, receipt["frames"])
    ep["source"] = dict(seed=seed, receipt=digest(game/"receipt.json"), cash=receipt["cash"],
                        steps=receipt["trajectory"], plan=receipt["plan"], replay=receipt["evidence"][tr.REPLAY])
    return ep


def verified(root):
    """Require every planned expert demonstration, regardless of its outcome."""
    root = Path(root).resolve(strict=True)
    require(root.parent == (RUNS/"economy").resolve(), "Expected an isolated economy experiment")
    plan, results = tr._read(root/"plan.json"), tr._read(root/"results.json")
    checkpoint = (RUNS/"campaign/v0087.pt").resolve()
    require(plan["version"] == 87 and results["plan"] == digest(root/"plan.json")
            and "--economy-expert" in plan["modes"]["expert"]
            and all(str(p) in plan["files"] for p in (checkpoint, checkpoint.with_suffix(".bin")))
            and all(digest(p) == sha for p, sha in plan["files"].items()),
            "Unpinned expert experiment or changed model inputs")
    seeds = plan["seeds"]
    rows = [r for r in results["rows"] if r["mode"] == "expert"]
    indexed = {r["seed"]: r for r in rows}
    require(seeds and all(type(seed) is int and seed > 0 for seed in seeds)
            and len(indexed) == len(rows) == len(seeds) and set(indexed) == set(seeds),
            "Missing, duplicate or unexpected expert games")
    return checkpoint, [_episode(root, plan, indexed[seed], checkpoint) for seed in seeds]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    model, demos = verified(args.root)
    print(json.dumps(fit(model, demos, args.root/"imitation"), indent=2))
