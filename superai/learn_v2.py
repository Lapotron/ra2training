"""Ice v2. Recurrent, masked PPO on complete games with irregular decision times."""

from copy import deepcopy
from statistics import median
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

import learner

FEATURES = 4704
HEADS = (8, 8, 3, 5)
OFFSETS = np.array((0, 8, 16, 19))
MODEL_MAGIC = b"RA2GRU02"
ROLLOUT_MAGIC = b"RA2TRA02"
RECORD = FEATURES + sum(HEADS) + 4 + 3 + 4
UNROLL = 64


class Policy(learner.Policy):
    """Same entity/spatial layout and tensor export order as v1."""

    def __init__(self):
        super().__init__()
        self.scalar = nn.Linear(96, 32)
        self.out = nn.Linear(256, 26)

    def encode(self, flat):
        scalar = F.relu(self.scalar(torch.cat((flat[:, :32], flat[:, 4640:]), -1)))
        rows = flat[:, 32:544].reshape(-1, 64, 8)
        present = rows.ne(0).any(-1, keepdim=True)
        embedded = F.relu(self.entity(rows)) * present
        mean = embedded.sum(1) / present.sum(1).clamp_min(1)
        spatial = flat[:, 544:4640].reshape(-1, 4, 32, 32)
        spatial = F.relu(self.conv2(F.relu(self.conv1(spatial))))
        pooled = F.avg_pool2d(spatial, 4).flatten(1)
        return torch.cat((scalar, mean, embedded.amax(1), pooled), dim=1)

    def forward(self, x, hidden=None):
        batch, time, _ = x.shape
        encoded = self.encode(x.reshape(-1, FEATURES))
        y, hidden = self.gru(encoded.reshape(batch, time, 160), hidden)
        out = self.out(y)
        return out[..., :24], out[..., 24], out[..., 25], hidden

    def packed(self, x, lengths, amp=False):
        # Keep recurrence, action probabilities and all loss terms in FP32.
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
            encoded = self.encode(x)
        dense = nn.utils.rnn.pad_sequence(
            encoded.float().split(lengths), batch_first=True
        )
        chunks, hidden = [], None
        for segment in dense.split(UNROLL, dim=1):
            y, hidden = self.gru(segment, hidden)
            chunks.append(y)
            hidden = hidden.detach()
        dense = torch.cat(chunks, dim=1)
        return self.out(torch.cat([dense[i, :n] for i, n in enumerate(lengths)]))


@torch.no_grad()
def warm_start(model, v1_checkpoint_path):
    checkpoint = torch.load(v1_checkpoint_path, map_location="cpu", weights_only=True)
    if checkpoint.get("format") != learner.MODEL_MAGIC:
        raise ValueError("expected a v1 policy checkpoint")
    old = learner.Policy()
    old.load_state_dict(checkpoint["model"])
    # The new policy and outcome heads have different semantics. Start fresh.
    for name in ("entity", "conv1", "conv2", "gru"):
        getattr(model, name).load_state_dict(getattr(old, name).state_dict())
    model.scalar.weight[:, :32].copy_(old.scalar.weight)
    model.scalar.bias.copy_(old.scalar.bias)
    return model


def export(model, path):
    with learner._atomic_file(path) as stream:
        stream.write(MODEL_MAGIC)
        for parameter in model.actor_parameters():
            data = parameter.detach().cpu().numpy().astype("<f4", copy=False)
            if not np.isfinite(data).all():
                raise ValueError("non-finite policy weights")
            stream.write(data.tobytes())


def _check(ep):
    n = len(ep["x"])
    if not n:
        raise ValueError("empty rollout")
    for key, shape in (
        ("x", (n, FEATURES)),
        ("mask", (n, 24)),
        ("a", (n, 4)),
        ("logp", (n,)),
        ("value", (n,)),
        ("frame", (n,)),
        ("effective", (n, 4)),
        ("reward", (n,)),
    ):
        if ep[key].shape != shape or not np.isfinite(ep[key]).all():
            raise ValueError(f"invalid {key} in rollout")
    for key in ("effective", "mask"):
        if not ((ep[key] == 0) | (ep[key] == 1)).all():
            raise ValueError(f"nonbinary {key} in rollout")
    frame = ep["frame"]
    if frame[0] < 0 or (np.diff(frame) <= 0).any() or (frame % 1).any():
        raise ValueError("invalid frame sequence")
    a = ep["a"]
    if ((a < 0) | (a >= HEADS) | (a % 1 != 0)).any() or not np.take_along_axis(
        ep["mask"], a.astype(np.int64) + OFFSETS, axis=-1
    ).all():
        raise ValueError("illegal action in rollout")


def read(path, score):
    if score not in (0, 0.5, 1):
        raise ValueError("invalid game score")
    with open(path, "rb") as source:
        if source.read(8) != ROLLOUT_MAGIC:
            raise ValueError("expected a v2 rollout")
        data = np.fromfile(source, dtype="<f4")
        if (
            source.tell() != 8 + 4 * data.size
            or source.read(1)
            or not data.size
            or data.size % RECORD
        ):
            raise ValueError("empty or truncated rollout")
    x, mask, a, stats, effective = np.split(
        data.reshape(-1, RECORD),
        [FEATURES, FEATURES + 24, FEATURES + 28, FEATURES + 31],
        axis=1,
    )
    logp, value, frame = stats.T
    reward = np.zeros(len(x), np.float32)
    reward[-1] = 2 * score - 1
    ep = dict(
        x=x,
        mask=mask,
        a=a,
        logp=logp,
        value=value,
        frame=frame,
        effective=effective,
        reward=reward,
    )
    _check(ep)
    ep.update(
        mask=mask.astype(bool), a=a.astype(np.int64), effective=effective.astype(bool)
    )
    return ep


def gae(reward, value, frame):
    """Gamma = 1. Event-driven production decisions must not shorten the horizon."""
    adv = np.empty(len(frame), dtype=np.float32)
    adv[-1] = reward[-1] - value[-1]
    decay = 0.995 ** (np.diff(frame.astype(np.float64)) / 128.0)
    for i in range(len(adv) - 2, -1, -1):
        adv[i] = reward[i] + value[i + 1] - value[i] + decay[i] * adv[i + 1]
    return adv, adv + value


def _log_probs(logits, mask):
    masked = logits.masked_fill(~mask, -1e9)
    return torch.cat([F.log_softmax(h, -1) for h in masked.split(HEADS, -1)], -1)


def action_stats(logits, mask, actions, anchor_probs=None):
    lp = _log_probs(logits, mask)
    chosen = torch.stack(
        [
            h.gather(-1, a[..., None]).squeeze(-1)
            for h, a in zip(lp.split(HEADS, -1), actions.unbind(-1), strict=True)
        ],
        -1,
    ).sum(-1)
    entropy = -(lp.exp() * lp).sum(-1)
    if anchor_probs is None:
        return chosen, entropy
    return chosen, entropy, (anchor_probs.exp() * (anchor_probs - lp)).sum(-1)


def _prepare(episodes, device, imitation):
    if not episodes:
        raise ValueError("at least one game required")
    targets = []
    for ep in episodes:
        _check(ep)
        n = len(ep["x"])
        adv, ret = gae(ep["reward"], ep["value"], ep["frame"])
        outcome = np.full(n, ep["reward"][-1], dtype=np.float32)
        active = (ep["mask"].sum(-1) > len(HEADS)).astype(np.float32)
        actor_weight = active / max(1, active.sum())
        targets.append(
            np.stack(
                [
                    ep["logp"],
                    adv,
                    outcome if imitation else ret,
                    outcome,
                    actor_weight,
                    np.full(n, 1 / n, dtype=np.float32),
                    ep["value"],
                ],
                axis=-1,
            )
        )
    lengths = [len(t) for t in targets]
    target = np.concatenate(targets).astype(np.float32, copy=False)
    # Normalize with the same episode and opportunity weights as the objective.
    adv, weight = target[:, 1], target[:, 4]
    if not imitation and weight.sum():
        mean = np.average(adv, weights=weight)
        std = np.sqrt(np.average((adv - mean) ** 2, weights=weight))
        if std > 1e-6:
            adv[:] = (adv - mean) / std
    columns = [
        torch.as_tensor(
            np.concatenate([ep[k] for ep in episodes]), dtype=dtype, device=device
        )
        for k, dtype in (("x", torch.float32), ("mask", torch.bool), ("a", torch.int64))
    ]
    columns.append(torch.as_tensor(target, device=device))
    return list(zip(*(t.split(lengths) for t in columns), strict=True))


def _batch(games):
    return (
        [len(game[0]) for game in games],
        *(torch.cat(col) for col in zip(*games, strict=True)),
    )


@torch.no_grad()
def _verify_and_anchor(model, games, anchor):
    """Check every on-policy game against FP32 before making any update."""
    output = []
    for offset in range(0, len(games), 8):
        group = games[offset : offset + 8]
        lengths, x, mask, a, t = _batch(group)
        pred = model.packed(x, lengths)
        logp, _ = action_stats(pred[:, :24], mask, a)
        if not torch.allclose(logp, t[:, 0], atol=0.002, rtol=0.0005):
            raise RuntimeError(
                "behavior policy logp mismatch, stale or incompatible rollout"
            )
        if not torch.allclose(pred[:, 24], t[:, 6], atol=0.002, rtol=0.0005):
            raise RuntimeError(
                "behavior policy value mismatch, stale or incompatible rollout"
            )
        if anchor is None:
            output.extend(group)
        else:
            reference = _log_probs(anchor.packed(x, lengths)[:, :24], mask)
            output.extend(
                (*g, p) for g, p in zip(group, reference.split(lengths), strict=True)
            )
    return output


def _step(model, optimizer, batch, amp, imitation, kl_coef):
    lengths, x, mask, a, t, *reference = batch
    old, adv, returns, result, policy_weight, value_weight, _ = t.unbind(-1)
    optimizer.zero_grad(set_to_none=True)
    out = model.packed(x, lengths, amp=amp)
    logp, entropy, *anchor = action_stats(out[:, :24], mask, a, *reference)
    if imitation:
        policy = -logp
        kl = clipped = torch.zeros_like(logp)
    else:
        delta = logp - old
        ratio = delta.exp()
        policy = -torch.minimum(ratio * adv, ratio.clamp(0.8, 1.2) * adv)
        kl = ratio - 1 - delta
        clipped = ((ratio - 1).abs() > 0.2).float()
    # Forced rows still provide useful training for both critics.
    value_loss = (out[:, 24] - returns).square()
    outcome_loss = (out[:, 25] - result).square()
    tether = anchor[0] if anchor else torch.zeros_like(logp)
    actor = policy if imitation else policy - 0.01 * entropy + kl_coef * tether
    weighted = (
        actor * policy_weight + (0.5 * value_loss + 0.2 * outcome_loss) * value_weight
    )
    loss = weighted.sum() / len(lengths)
    loss.backward()
    nn.utils.clip_grad_norm_(model.parameters(), 0.5, error_if_nonfinite=True)
    optimizer.step()
    with torch.no_grad():
        return torch.stack(
            [
                weighted,
                policy * policy_weight,
                value_loss * value_weight,
                outcome_loss * value_weight,
                entropy * policy_weight,
                kl * policy_weight,
                clipped * policy_weight,
                tether * policy_weight,
            ]
        ).sum(1)


def learn(
    model,
    optimizer,
    episodes,
    device,
    *,
    imitation=False,
    anchor=None,
    round_no=0,
    amp=False,
):
    games = _prepare(episodes, device, imitation)
    model.gru.flatten_parameters()
    if anchor is not None:
        anchor.gru.flatten_parameters()
    if not imitation:
        games = _verify_and_anchor(model, games, anchor)
    epochs = 12 if imitation else 4
    coef = 0.08 / (1 + round_no / 12) if anchor is not None else 0.0
    totals = torch.zeros(8, device=device)
    groups = (len(games) + 7) // 8
    model.train()
    for _ in range(epochs):
        # 14 games become two batches of seven instead of an undersized tail.
        order = torch.randperm(len(games)).tolist()
        for j in range(groups):
            batch = _batch([games[i] for i in order[j::groups]])
            totals += _step(model, optimizer, batch, amp, imitation, coef)
    names = (
        "loss",
        "policy_loss",
        "value_loss",
        "outcome_loss",
        "entropy",
        "approx_kl",
        "clip_fraction",
        "anchor_kl",
    )
    metrics = dict(zip(names, (totals / (len(games) * epochs)).tolist(), strict=True))
    masks = np.concatenate([ep["mask"] for ep in episodes])
    possible = np.stack(
        [h.sum(-1) > 1 for h in np.split(masks, OFFSETS[1:], axis=1)], axis=-1
    )
    executed = (
        np.concatenate([ep["effective"] for ep in episodes]).astype(bool) & possible
    )
    metrics.update(
        episodes=len(games),
        steps=len(masks),
        epochs=epochs,
        updates=epochs * groups,
        opportunities=possible.sum(0).tolist(),
        effective=executed.sum(0).tolist(),
        kl_coef=coef,
        amp=bool(amp),
    )
    return metrics


def benchmark(model, episodes, device):
    """Time real gradient updates on disposable clones. Never step the live model."""
    device = torch.device(device)
    if device.type != "cuda" or not torch.cuda.is_bf16_supported():
        return {"amp": False, "reason": "requires CUDA BF16"}
    batch = _batch(_prepare(episodes[:8], device, imitation=True))
    timing = {}
    for mixed, name in [(False, "fp32_ms"), (True, "bf16_ms")]:
        probe = deepcopy(model)
        probe.gru.flatten_parameters()
        opt = torch.optim.Adam(probe.parameters(), lr=3e-4, fused=True)
        times = []
        for _ in range(6):
            torch.cuda.synchronize(device)
            start = perf_counter()
            stats = _step(probe, opt, batch, mixed, True, 0)
            torch.cuda.synchronize(device)
            times.append((perf_counter() - start) * 1000)
        timing[name] = median(times[1:])
        if not mixed:
            baseline = stats
        else:
            close = torch.allclose(stats, baseline, atol=0.02, rtol=0.01)
    return dict(
        timing, amp=close and timing["bf16_ms"] < 0.95 * timing["fp32_ms"], parity=close
    )
