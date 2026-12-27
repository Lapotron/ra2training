"""Frozen v2 ablation. Only verified training games from rounds 1..9.

Fit on 1..6, score complete held-out games from 7..9. The round-six policy
is frozen for every comparison. No live checkpoint or rollout is written.

Usage: .venv/Scripts/python.exe -B posture_experiment.py --device cuda
"""

import argparse
from dataclasses import dataclass
import json

import numpy as np
import torch

import gpu_replay
import ice_focus
import ice_runner
import learn_v2 as v2
import terrain_pool
from duel import digest


FIT = (1, 2, 3, 4, 5, 6)
VALID = (7, 8, 9)
NAMES = ("independent", "bias", "posture")


def _masked(logits, mask):
    return logits.masked_fill(~mask, -1e9).log_softmax(dim=-1)


def conditional_logits(logits, posture, table):
    """Actor integration: sample head 2 first, then mask these five target logits."""
    return logits[..., 19:24] + table[posture]


def choose(logits, mask, table, *, greedy=True, generator=None):
    """Choose legal commands in actor order, allowing a non-greedy policy for training."""
    def draw(z, legal):
        if not legal.any(-1).all():
            raise ValueError("an action head has no legal command")
        lp = _masked(z, legal)
        if greedy:
            return lp.argmax(-1)
        index = torch.multinomial(lp.exp().reshape(-1, z.shape[-1]), 1, generator=generator)
        return index.reshape(z.shape[:-1])

    actions = [draw(z, m) for z, m in zip(
        logits[..., :19].split((8, 8, 3), -1), mask[..., :19].split((8, 8, 3), -1), strict=True
    )]
    target = draw(conditional_logits(logits, actions[2], table), mask[..., 19:])
    return torch.stack([*actions, target], dim=-1)


def joint_stats(logits, mask, actions, table, anchor_logits, anchor_table):
    """Exact joint log probability, entropy and KL(anchor || actor).

    Never estimate entropy or KL from just the posture sampled on one path.
    The first three heads are unchanged. Argument four is conditional.
    """
    base = v2._log_probs(logits, mask)[..., :19]
    ref = v2._log_probs(anchor_logits, mask)[..., :19]
    sampled = torch.cat([
        h.gather(-1, a[..., None])
        for h, a in zip(base.split((8, 8, 3), -1), actions[..., :3].unbind(-1), strict=True)
    ], -1).sum(-1)
    arguments = _masked(logits[..., None, 19:] + table, mask[..., None, 19:])
    teacher = _masked(anchor_logits[..., None, 19:] + anchor_table, mask[..., None, 19:])
    path = (actions[..., 2] * 5 + actions[..., 3]).unsqueeze(-1)
    sampled += arguments.flatten(-2).gather(-1, path).squeeze(-1)
    entropy = -(base.exp() * base).sum(-1)
    entropy -= (base[..., 16:].exp() * (arguments.exp() * arguments).sum(-1)).sum(-1)
    kl = (ref.exp() * (ref - base)).sum(-1)
    kl += (ref[..., 16:].exp() * (teacher.exp() * (teacher - arguments)).sum(-1)).sum(-1)
    return sampled, entropy, kl


def _fixture(number, slot, row, prior):
    if number not in FIT + VALID or not 0 <= slot < 14:
        raise ValueError("not a fixed research training round")
    room, side, swap = ice_focus.assignment((number - 1) * 14 + slot)
    expected = dict(role="training", split="train", round=number, map=room,
                    seed=20_000_000 + 32 * number + slot, enemy_side=side, swap=swap, policy=prior)
    if (any(row.get(k) != v for k, v in expected.items()) or not row.get("trajectory")
            or row.get("verified") is not True or row.get("fault") is not False):
        raise ValueError("unexpected fixture or policy")
    return expected


def _episodes(root, number):
    prior = ice_runner.load(root / f"ice-{number - 1:05}.json")["policy"]
    manifest = ice_runner.load(root / f"ice-{number:05}.json")
    if manifest["summary"]["round"] != number or len(manifest["receipts"]) != 14:
        raise ValueError("incomplete round")
    for slot, name in enumerate(manifest["receipts"]):
        if not name.startswith(f"training-{number}-") or "/" in name or "\\" in name:
            raise ValueError("unexpected game directory")
        path = root / "games" / name
        row = ice_runner.load(path / "result.json")
        expected = _fixture(number, slot, row, prior)
        key = f"training-{number}-{row['seed']}-{int(row['swap'])}.json"
        receipt = ice_runner.load(root / "receipts" / key)
        if receipt["folder"] != name or receipt["sha256"] != digest(path / "result.json"):
            raise ValueError("changed receipt")
        ice_runner.validate(path, row, expected)
        yield row, v2.read(path / "steps.dat", row["score"])


@dataclass
class Game:
    seed: int
    ice: bool
    brutal: bool
    seat: bool
    logits: torch.Tensor
    mask: torch.Tensor
    posture: torch.Tensor
    target: torch.Tensor
    weight: torch.Tensor
    joint: torch.Tensor


@torch.no_grad()
def _data(root, rounds, model, device):
    games = []
    for n in rounds:
        parts = list(_episodes(root, n))
        for start in (0, 7):
            group = parts[start:start + 7]
            # Run the full history first, including forced rows. No future
            # actions, labels, metadata or game outcomes enter the encoder.
            x = torch.from_numpy(np.concatenate([e["x"] for _, e in group])).to(device)
            lengths = [len(e["x"]) for _, e in group]
            outputs = model.packed(x, lengths).cpu().split(lengths)
            for (row, ep), pred in zip(group, outputs, strict=True):
                active = ep["mask"][:, 19:].sum(-1) > 1
                if not active.any():
                    continue
                selected = pred[active]
                legal = torch.from_numpy(ep["mask"][active])
                a = torch.from_numpy(ep["a"][active])
                # A fixed outcome weight is used for both fit methods and the
                # weighted diagnostic. Ordinary NLL ignores outcomes entirely.
                advantage = ep["reward"][-1] - selected[:, 24].clamp(-1, 1)
                games.append(Game(
                    row["seed"], row["map"] == "ice", row["enemy"].startswith("brutal-"),
                    row["swap"], selected[:, 19:24].double(), legal[:, 19:], a[:, 2], a[:, 3],
                    advantage.exp().clamp(0.25, 4).double(), legal[:, 16:19].sum(-1) > 1,
                ))
    return games


def fit(games, conditioned):
    """Convex, regularized conditional likelihood with partial pooling by posture."""
    z, mask, p, y = [torch.cat([getattr(g, name) for g in games])
                     for name in ("logits", "mask", "posture", "target")]
    weights = torch.cat([g.weight / len(g.target) for g in games])
    weights /= weights.sum()
    bias = torch.zeros(5, dtype=z.dtype, requires_grad=True)
    residual = torch.zeros((3, 5), dtype=z.dtype, requires_grad=conditioned)
    params = [bias, residual] if conditioned else [bias]
    optimizer = torch.optim.LBFGS(params, max_iter=45, line_search_fn="strong_wolfe")

    def closure():
        optimizer.zero_grad()
        lp = _masked(z + bias + residual[p], mask)
        loss = -lp.gather(1, y[:, None]).squeeze(1).dot(weights)
        loss = loss + .01 * bias.square().sum() + .02 * residual.square().sum()
        loss.backward()
        return loss

    optimizer.step(closure)
    return (bias + residual).detach()


def _paired(delta):
    # Sample complete games, keeping each method's decisions paired. The
    # bootstrap is descriptive, since later rounds share an evolving policy.
    rng = np.random.default_rng(41586)
    samples = rng.choice(delta, (5000, len(delta)), replace=True).mean(1)
    return dict(delta=float(delta.mean()), ci95=np.quantile(samples, [.025, .975]).tolist(),
                games_lower=int((delta < -1e-8).sum()), games_higher=int((delta > 1e-8).sum()))


@torch.no_grad()
def evaluate(games, tables, *, joint=False):
    rows, choices = [], 0
    for game in games:
        keep = game.joint if joint else torch.ones_like(game.joint)
        if not keep.any():
            continue
        choices += int(keep.sum())
        lp = _masked(game.logits[keep] + tables[:, game.posture[keep]], game.mask[keep])
        weight = game.weight[keep]
        y = game.target[keep]
        nll = -lp.gather(-1, y[None, :, None].expand(len(tables), -1, 1)).squeeze(-1)
        rows.append(torch.stack([nll.mean(1), nll @ weight / weight.sum(),
                                 (lp.argmax(-1) == y).float().mean(1)], dim=-1))
    if not rows:
        return dict(games=0, choices=0)
    scores = torch.stack(rows).numpy()
    metrics = ("nll", "weighted_nll", "accuracy")
    return dict(
        games=len(rows), choices=choices,
        means={name: dict(zip(metrics, values.tolist(), strict=True))
               for name, values in zip(NAMES, scores.mean(0), strict=True)},
        paired={name: {metric: _paired(scores[:, 2, j] - scores[:, i, j])
                       for j, metric in enumerate(metrics[:2])}
                for i, name in enumerate(NAMES[:2])},
    )


def run(device="cpu", root=ice_runner.OUT):
    terrain_pool.register()
    ref = ice_runner.load(root / "ice-00006.json")["policy"]
    if ref["name"] != "ice-00006":
        raise ValueError("requires the frozen round-six snapshot")
    model = gpu_replay._source(ref, 6).to(device)
    train = _data(root, FIT, model, device)
    bias = fit(train, False)
    table = fit(train, True)
    tables = torch.stack([torch.zeros_like(bias), bias, table])
    # Validation trajectories are loaded only after both models are fixed.
    test = _data(root, VALID, model, device)
    if len({g.seed for g in train + test}) != len(train) + len(test):
        raise ValueError("duplicate game")
    return dict(
        train_rounds=FIT, validation_rounds=VALID, train_games=84, validation_games=42,
        train_eligible=len(train), train_choices=sum(len(g.target) for g in train),
        fit_posture_counts=torch.cat([g.posture for g in train]).bincount(minlength=3).tolist(),
        all=evaluate(test, tables), joint=evaluate(test, tables, joint=True),
        ice=evaluate([g for g in test if g.ice], tables),
        ice_brutal=evaluate([g for g in test if g.ice and g.brutal], tables),
        ice_0=evaluate([g for g in test if g.ice and not g.seat], tables),
        ice_6=evaluate([g for g in test if g.ice and g.seat], tables),
        bias=bias[0].tolist(), table=table.tolist(),
        interpretation="Per-game held-out target prediction given logged posture. Negative delta favors conditioning.",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    torch.set_num_threads(1)
    print(json.dumps(run(parser.parse_args().device), allow_nan=False))
