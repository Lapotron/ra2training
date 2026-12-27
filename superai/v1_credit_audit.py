"""Read-only V1 training audit for committed campaign rounds 13 through 25.

The first batch uses v12, outside the audit window. Its logged advantages
are included, but the model-based measurements begin with v14 using v13.
No evaluation files, replay simulations, optimizer updates or writes.
"""

from collections import Counter
import json
from pathlib import Path

import numpy as np
import torch

import duel
import ice_credit
import learner


ROOT = Path(__file__).resolve().parent / "runs/campaign"
PREFIX = 8


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def batch(version):
    require(13 <= version <= 25, "Outside training window")
    receipt = json.loads((ROOT / f"v{version:04}.json").read_bytes())
    metrics, rows = receipt["metrics"], receipt["games"]
    require(metrics["version"] == version and metrics["episodes"] == len(rows) == 14, "Incomplete batch")
    episodes, raw = [], []
    for row in rows:
        out = Path(row["out"]).resolve()
        require(out.parent == ROOT / "games" and out.name.startswith(f"{version:04}-"), "Not training")
        result = json.loads((out / "result.json").read_bytes())
        require({k: v for k, v in row.items() if k != "army_progress"} == result, "Changed result")
        game = json.loads((out / "match/results.jsonl").read_bytes())
        require(game["nativeBrutalVerified"] and not game["faults"] and not game["timingFault"]
                and game["stateHash"] == row["stateHash"] and game["seed"] == row["seed"]
                and game["bots"] == {"p1": "Learner", "p2": "native-brutal"}
                and game["gameTimeFrames"] == row["frames_played"]
                and game["status"] == row["status"] and row["status"] in ("finished", "timeout")
                and row["score"] == {"p1": 1, "p2": 0, None: 0.5}[game["winner"]], "Invalid training result")
        episode = duel.read_steps(out / "steps.dat", row["score"])
        n = len(episode["x"])
        require(np.allclose(episode["x"][:, 0] * 30000, 128 * np.arange(n), atol=0.1), "Frame mismatch")
        shaped = dict(row)
        ice_credit.shape(shaped, episode, learner.GAMMA)
        require(shaped == row, "Changed reward shaping")
        raw.append(learner.gae(episode["reward"], episode["value"])[0])
        episodes.append(episode)
        row["built"] = game["seenBuildingTypes"][0]
    advantages = np.concatenate(raw)
    require(advantages.std() > 1e-6 and len(advantages) == metrics["steps"], "Unexpected advantages")
    z = [(a - advantages.mean()) / advantages.std() for a in raw]
    return rows, episodes, z


@torch.no_grad()
def behavior(version, rows, episodes):
    """Check the exact recorded action probabilities and values before attribution."""
    require(14 <= version <= 25, "Behavior checkpoint outside training window")
    path = ROOT / f"v{version - 1:04}.pt"
    digest = duel.digest(path.with_suffix(".bin"))
    require(all(g["policy"] == digest for g in rows), "Wrong actor export")
    policy = learner.Policy().eval()
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    policy.load_state_dict(checkpoint["model"])
    lengths = [len(e["x"]) for e in episodes]
    x, mask, actions = (torch.from_numpy(np.concatenate([e[k] for e in episodes]))
                        for k in ("x", "mask", "a"))
    logits, value = policy.packed(x, lengths)
    logp, _ = learner.action_stats(logits, mask, actions)
    for key, pred in (("logp", logp), ("value", value)):
        require(np.allclose(np.concatenate([e[key] for e in episodes]), pred.numpy(),
                            atol=0.002, rtol=0.0005), "Mismatch in " + key)
    prob = logits.masked_fill(~mask, -torch.inf).softmax(-1)
    return [p.numpy() for p in prob.split(lengths)]


def audit():
    torch.set_num_threads(1)
    counts = {tag: Counter() for tag in ("all", "near", "far", "ice", "north", "wins")}
    starts, strengths, first, arm_counts = [], [], [], Counter()
    for version in range(13, 26):
        rows, episodes, z = batch(version)
        probs = behavior(version, rows, episodes) if version > 13 else [None] * len(rows)
        for row, ep, a, p in zip(rows, episodes, z, probs, strict=True):
            x, mask = ep["x"], ep["mask"]
            score = row["score"]
            tags = ["all", "near" if row["context"] < 3 else "far"]
            if row["map"] == "ice":
                tags.append("ice")
                require(row["opening"].startswith("R") and row["context"] >= 3, "Unexpected Ice branch")
                require(not x[:PREFIX + 1, 14].any() and np.all(mask[:PREFIX].sum(-1) == [3, 3, 1, 1]),
                        "Early action opportunity changed")
                factory = np.flatnonzero(x[:, 14] > 0)
                first.append(int(factory[0]) if len(factory) else -1)
                strengths.append(float(10 * x[:, 13].max()))
                starts.append([float(ep["value"][0]), (score * 2 - 1) * learner.GAMMA**(len(a)-1),
                               float(a[0]), (learner.GAMMA * learner.GAE_LAMBDA)**(len(a)-1)])
                arm_counts[row["context"], row["opening"]] += 1
            elif row["map"] == "ice-north":
                tags.append("north")
            if score == 1:
                tags.append("wins")
            record = Counter(games=1, steps=len(a), wins=int(score == 1), draws=int(score == .5),
                             losses=int(score == 0), z2=float(a @ a), radar=int("NARADR" in row["built"]),
                             lab=int("NATECH" in row["built"]), replay_verified=int(row["verified"]))
            if p is not None:
                # Actor term at the behavior policy, before the first optimizer
                # step. Measure each sample separately, before parameter sharing,
                # entropy, gradient clipping, minibatch means or Adam scaling.
                grad = a[:, None, None] * (p - np.eye(3)[ep["a"]])
                energy = np.square(grad).sum(axis=(1, 2))
                greedy = p.argmax(-1)
                armor = x[:, 13] >= .299
                record.update(measured_steps=len(a), energy=float(energy.sum()),
                              early_energy=float(energy[:PREFIX].sum()),
                              agree=int((greedy == ep["a"]).all(-1).sum()),
                              armor_steps=int(armor.sum()), push=int((greedy[armor, 3] == 0).sum()),
                              hold=int((greedy[armor, 3] == 1).sum()))
            for tag in tags:
                counts[tag].update(record)
    for c in counts.values():
        c["advantage_sq_share"] = c["z2"] / counts["all"]["z2"]
        c["actor_logit_sq_share"] = c["energy"] / counts["all"]["energy"]
        c["prefix_fraction"] = c["early_energy"] / c["energy"]
    ice = counts["ice"]
    return dict(training_rounds=[13, 25], behavior_rounds=[14, 25], prefix_decisions=PREFIX, groups=counts,
                ice=dict(first_factory_frame_range=[min(first)*128, max(first)*128],
                         mean_peak_main_tanks=np.mean(strengths), median_arm_faction_n=np.median(list(arm_counts.values())),
                         opening_value=np.mean(starts, 0)[0], opening_discounted_outcome=np.mean(starts, 0)[1],
                         opening_mean_advantage_z=np.mean(starts, 0)[2], terminal_coefficient=np.median(starts, 0)[3],
                         greedy_agreement=ice["agree"] / ice["measured_steps"]))


if __name__ == "__main__":
    print(json.dumps(audit(), indent=2, allow_nan=False))
