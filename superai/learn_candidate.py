"""Isolated experiment for the terminal-only Ice policy. No campaign hooks.

V2 has an unbounded linear critic and gamma = 1. With no intermediate reward,
any valid expected return is in [-1, 1]. Project the final lambda target and
the actor baseline into that support. Keep raw behavior values for the native
parity check and train raw predictions by regression so gradients stay live.
"""

import argparse
import json
import numpy as np
import torch

import learn_v2 as v2


def _project(t):
    # Project the aggregated target, not each bootstrap prediction separately.
    # For every possible terminal score y, |project(target)-y| <= |target-y|.
    return t[:, 2].clamp(-1, 1), t[:, 6].clamp(-1, 1)


def _prepare(episodes, device):
    for ep in episodes:
        reward = ep["reward"]
        if not len(reward) or reward[-1] not in (-1, 0, 1) or np.any(reward[:-1]):
            raise ValueError("projection is only valid for terminal-only game scores")
    games = v2._prepare(episodes, device, imitation=False)
    t = torch.cat([g[3] for g in games])
    target, baseline = _project(t)
    counts = torch.stack(((t[:, 2].abs() > 1).sum(), (t[:, 6].abs() > 1).sum()))
    # Do the same weighted normalization as V2, after projection. t[:,6]
    # remains the original, unclipped behavior value for _verify_and_anchor.
    weight = t[:, 4]
    adv = target - baseline
    total = weight.sum().clamp_min(1)
    centered = adv - (adv * weight).sum() / total
    std = ((centered.square() * weight).sum() / total).sqrt()
    t[:, 1] = torch.where(std > 1e-6, centered / std.clamp_min(1e-6), adv)
    t[:, 2] = target
    parts = t.split([len(g[0]) for g in games])
    return [(*g[:3], p) for g, p in zip(games, parts, strict=True)], counts


def learn(model, optimizer, episodes, device, *, imitation=False, anchor=None, round_no=0, amp=False):
    """Drop-in training function for an isolated new run, preserving the V2 actor ABI."""
    if imitation:
        return v2.learn(model, optimizer, episodes, device, imitation=True, amp=amp)
    model.gru.flatten_parameters()
    if anchor is not None:
        anchor.gru.flatten_parameters()
    games, counts = _prepare(episodes, device)
    games = v2._verify_and_anchor(model, games, anchor)
    epochs, batches = 4, (len(games) + 7) // 8
    coef = 0.08 / (1 + round_no / 12) if anchor is not None else 0.0
    totals = torch.zeros(8, device=device)
    model.train()
    for _ in range(epochs):
        order = torch.randperm(len(games)).tolist()
        for i in range(batches):
            batch = v2._batch([games[k] for k in order[i::batches]])
            totals += v2._step(model, optimizer, batch, amp, False, coef)
    names = ("loss", "policy_loss", "value_loss", "outcome_loss", "entropy",
             "approx_kl", "clip_fraction", "anchor_kl")
    result = dict(zip(names, (totals / (epochs * len(games))).tolist(), strict=True))
    masks = np.concatenate([ep["mask"] for ep in episodes])
    choices = np.column_stack([h.sum(-1) > 1 for h in np.split(masks, v2.OFFSETS[1:], axis=1)])
    issued = np.concatenate([ep["effective"] for ep in episodes]).astype(bool) & choices
    clipped, projected = counts.tolist()
    result.update(steps=len(masks), episodes=len(games), epochs=epochs, updates=batches * epochs,
                  kl_coef=coef, amp=bool(amp), opportunities=choices.sum(0).tolist(),
                  effective=issued.sum(0).tolist(), projected_targets=clipped, projected_baselines=projected)
    return result


def audit(through=None):
    """Replay the estimator on recorded training rollouts only, with no optimizer."""
    from gpu_replay import scan
    from ice_runner import OUT, load

    state, _, entries = scan(OUT, 1_000_000)
    latest = state["progress"]["round"]
    through = latest if through is None else through
    if not 1 <= through <= latest:
        raise ValueError("uncommitted round")
    groups = {"all": [], "ice_brutal": []}
    for n in range(1, through + 1):
        items = [r for r in entries if r["round"] == n]
        eps = [v2.read(r["path"], r["score"]) for r in items]
        old = v2._prepare(eps, "cpu", imitation=False)
        new, _ = _prepare(eps, "cpu")
        for record, ep, a, b in zip(items, eps, old, new, strict=True):
            row = load(record["path"].parent / "result.json")
            old_target, new_target = a[3][:, 2].numpy(), b[3][:, 2].numpy()
            terminal = ep["reward"][-1]
            weight = a[3][:, 4].numpy()
            choices = np.column_stack([h.sum(-1) > 1 for h in np.split(ep["mask"], v2.OFFSETS[1:], 1)])
            immediate = (choices & ep["effective"]).any(1)
            game = dict(steps=len(weight), choices=int((weight > 0).sum()),
                        no_choice_wins=int(terminal == 1 and not weight.any()),
                        one_choice_wins=int(terminal == 1 and (weight > 0).sum() == 1),
                        no_immediate_mass=float(weight[~immediate].sum()),
                        old_outside=int((np.abs(old_target) > 1).sum()),
                        new_outside=int((np.abs(new_target) > 1).sum()),
                        old_sse=float(np.square(old_target - terminal).sum()),
                        new_sse=float(np.square(new_target - terminal).sum()))
            groups["all"].append(game)
            if record["ice"] and row["enemy"].startswith("brutal-"):
                groups["ice_brutal"].append(game)
    result = {"through": through}
    for name, rows in groups.items():
        stats = {k: sum(r[k] for r in rows) for k in rows[0]}
        stats["games"] = len(rows)
        for variant in ("old", "new"):
            stats[variant + "_mse"] = stats.pop(variant + "_sse") / stats["steps"]
        result[name] = stats
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--through", type=int)
    torch.set_num_threads(1)
    print(json.dumps(audit(parser.parse_args().through), indent=2, allow_nan=False))
