"""Recurrent policy training for full, terminal RA Arena episodes.

The actor samples four masked categorical heads. Its recorded joint log
probability and value stay fixed throughout each synchronous PPO update.
"""

from contextlib import contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


FEATURES = 32 + 64 * 8 + 4 * 32 * 32
MODEL_MAGIC = b"RA2GRU01"
GAMMA = 0.999
GAE_LAMBDA = 0.95
CLIP = 0.2
UNROLL = 64
BATCH_GAMES = 8


class Policy(nn.Module):
    """Input [games, decisions, features]. Hidden state is reset between games."""

    def __init__(self):
        super().__init__()
        self.scalar = nn.Linear(32, 32)
        self.entity = nn.Linear(8, 32)
        self.conv1 = nn.Conv2d(4, 8, 3, stride=2, padding=1)
        self.conv2 = nn.Conv2d(8, 16, 3, stride=2, padding=1)
        self.gru = nn.GRU(160, 256, batch_first=True)
        self.out = nn.Linear(256, 13)

    def encode(self, flat):
        scalar = F.relu(self.scalar(flat[:, :32]))
        entities = flat[:, 32:544].reshape(-1, 64, 8)
        present = entities.ne(0).any(dim=-1, keepdim=True)
        embedded = F.relu(self.entity(entities)) * present
        mean = embedded.sum(1) / present.sum(1).clamp_min(1)
        maximum = embedded.amax(1)
        spatial = flat[:, 544:].reshape(-1, 4, 32, 32)
        spatial = F.relu(self.conv2(F.relu(self.conv1(spatial))))
        pooled = F.avg_pool2d(spatial, 4).flatten(1)
        return torch.cat((scalar, mean, maximum, pooled), dim=1)

    def forward(self, x, hidden=None):
        batch, time, _ = x.shape
        encoded = self.encode(x.reshape(-1, FEATURES))
        sequence, hidden = self.gru(encoded.reshape(batch, time, 160), hidden)
        out = self.out(sequence)
        return out[..., :12].reshape(batch, time, 4, 3), out[..., 12], hidden

    def packed(self, x, lengths):
        """Run convolutions once on real steps. Only the small GRU input is padded.

        Recurrence still carries across every 64-step gradient boundary. Each
        game is a separate row, and no padded output participates in the loss.
        """
        encoded = self.encode(x)
        dense = nn.utils.rnn.pad_sequence(encoded.split(lengths), batch_first=True)
        chunks, hidden = [], None
        for segment in dense.split(UNROLL, dim=1):
            y, hidden = self.gru(segment, hidden)
            chunks.append(y)
            hidden = hidden.detach()
        dense = torch.cat(chunks, dim=1)
        real = torch.cat([dense[i, :n] for i, n in enumerate(lengths)])
        out = self.out(real)
        return out[:, :12].reshape(-1, 4, 3), out[:, 12]

    def actor_parameters(self):
        """Serialization order is part of the versioned CPU inference format."""
        for layer in (self.scalar, self.entity, self.conv1, self.conv2):
            yield layer.weight
            yield layer.bias
        yield self.gru.weight_ih_l0
        yield self.gru.weight_hh_l0
        yield self.gru.bias_ih_l0
        yield self.gru.bias_hh_l0
        yield self.out.weight
        yield self.out.bias


def action_stats(logits, mask, actions):
    """Return the summed log probability and entropy of the legal joint action."""
    masked = logits.masked_fill(~mask, torch.finfo(logits.dtype).min)
    log_probs = F.log_softmax(masked, dim=-1)
    chosen = log_probs.gather(-1, actions.unsqueeze(-1)).squeeze(-1)
    return chosen.sum(-1), -(log_probs.exp() * log_probs).sum((-1, -2))


def gae(reward, value, gamma=GAMMA, lam=GAE_LAMBDA):
    """Compute advantages and lambda returns. The last step is terminal."""
    advantage = np.empty(len(reward), dtype=np.float32)
    tail = next_value = 0.0
    for i in range(len(reward) - 1, -1, -1):
        delta = float(reward[i]) + gamma * next_value - float(value[i])
        tail = delta + gamma * lam * tail
        advantage[i] = tail
        next_value = float(value[i])
    return advantage, advantage + value


def _prepare(episode, ppo):
    steps = len(episode["x"])
    if not steps:
        raise ValueError("empty episode")

    def array(name, dtype, *shape):
        a = np.asarray(episode[name])
        if a.shape != (steps, *shape) or not np.isfinite(a).all():
            raise ValueError(f"invalid {name} in episode of {steps} decisions")
        # The rollout reader returns a strided view into the per-game records.
        # Materialize only the current training chunk, never a second full set.
        return np.asarray(a, dtype=dtype)

    x = array("x", np.float32, FEATURES)
    mask = array("mask", np.bool_, 4, 3)
    actions = array("a", np.int64, 4)
    if (
        (actions < 0).any()
        or (actions >= 3).any()
        or not np.take_along_axis(mask, actions[..., None], axis=-1).all()
    ):
        raise ValueError("episode contains an illegal action or empty action mask")
    zeros = np.zeros(steps, dtype=np.float32)
    if ppo:
        old_logp = array("logp", np.float32)
        value = array("value", np.float32)
        lam = episode.get("gae_lambda", GAE_LAMBDA)
        if type(lam) not in (int, float) or not 0 <= lam <= 1:
            raise ValueError("GAE lambda must be a finite number in [0, 1]")
        advantages, returns = gae(array("reward", np.float32), value, lam=lam)
    else:
        old_logp = advantages = zeros
        # Demonstrations may contain only decisions. Fit discounted returns when
        # the teacher also played the game to a known outcome.
        returns = gae(array("reward", np.float32), zeros, lam=1.0)[1] if "reward" in episode else zeros
    active = np.ones_like(zeros)
    if ppo and "policy_active" in episode:
        active = array("policy_active", np.float32)
        if not np.logical_or(active == 0, active == 1).all():
            raise ValueError("PPO policy gate must be binary")
    targets = np.stack((old_logp, advantages, returns, np.full_like(zeros, "reward" in episode), active), -1)
    return x, mask, actions, targets


def _normalize_actor(games):
    """Only actions with policy influence set the scale. Keep every value target."""
    advantages = np.concatenate([g[3][g[3][:, 4] != 0, 1] for g in games])
    scale = advantages.std() if len(advantages) else 0
    if scale > 1e-6:
        mean = advantages.mean()
        for *_, targets in games:
            targets[:, 1] = (targets[:, 1] - mean) / scale
    for *_, targets in games:
        targets[targets[:, 4] == 0, 1] = 0
    return len(advantages)


@contextmanager
def _atomic_file(path):
    """Never expose a partly written model to a newly started actor."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    stream = NamedTemporaryFile(dir=path.parent, delete=False)
    temporary = Path(stream.name)
    try:
        with stream:
            yield stream
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


class Learner:
    checkpoint_format = MODEL_MAGIC

    def __init__(self, device="auto", seed=1, *, accelerated=True):
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        self.seed = seed
        torch.manual_seed(seed)
        self.rng = torch.Generator().manual_seed(seed)
        self.model = Policy().to(self.device)
        self.accelerated = accelerated and self.device.type == "cuda"
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=3e-4, fused=self.accelerated)
        self.updates = 0

    def save(self, path):
        with _atomic_file(path) as stream:
            torch.save(
                {
                    "format": self.checkpoint_format,
                    "model": self.model.state_dict(),
                    "optimizer": self.optimizer.state_dict(),
                    "seed": self.seed,
                    "rng": self.rng.get_state(),
                    "updates": self.updates,
                },
                stream,
            )

    def load(self, path):
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        if checkpoint.get("format") != self.checkpoint_format:
            raise ValueError("unsupported training checkpoint format")
        self.model.load_state_dict(checkpoint["model"])
        for group in checkpoint["optimizer"]["param_groups"]:
            group.update(fused=self.accelerated, foreach=None)
        self.optimizer.load_state_dict(checkpoint["optimizer"])
        self.rng.set_state(checkpoint["rng"])
        self.seed = checkpoint["seed"]
        self.updates = checkpoint["updates"]
        return self

    def export(self, path):
        with _atomic_file(path) as stream:
            stream.write(MODEL_MAGIC)
            for parameter in self.model.actor_parameters():
                data = parameter.detach().cpu().numpy().astype("<f4", copy=False)
                if not np.isfinite(data).all():
                    raise ValueError("non-finite parameter in policy")
                stream.write(data.tobytes())

    def bc(self, episodes, epochs=4):
        return self._fit(episodes, epochs, ppo=False)

    def ppo(self, episodes, epochs=3, *, verify=False):
        return self._fit(episodes, epochs, ppo=True, verify=verify)

    def _fit(self, episodes, epochs, ppo, verify=False):
        # The deployed C++ GRU runs in FP32. cuDNN TF32 changed sampled
        # log probabilities by up to 0.0074 in a 469-step Ice episode.
        # Verify and optimize with the same precision as the behavior model.
        if self.device.type == "cuda":
            with torch.backends.cudnn.flags(
                enabled=torch.backends.cudnn.enabled,
                benchmark=torch.backends.cudnn.benchmark,
                deterministic=torch.backends.cudnn.deterministic,
                allow_tf32=False,
            ):
                return self._fit_batch(episodes, epochs, ppo, verify)
        return self._fit_batch(episodes, epochs, ppo, verify)

    def _fit_batch(self, episodes, epochs, ppo, verify):
        games = [_prepare(ep, ppo) for ep in episodes]
        if not games or epochs < 1:
            raise ValueError("at least one episode and one epoch are required")
        self.model.train()
        steps = sum(len(g[0]) for g in games)
        actor_steps = _normalize_actor(games) if ppo else steps
        # Limit staging for the largest allowed 128-demo collections or a
        # heavily shared GPU. The streaming path works with much less memory.
        packed = (
            self.accelerated and torch.cuda.mem_get_info(self.device)[0] > 800 * 2**20 + steps * 20000
        )
        if packed:
            lengths = [len(g[0]) for g in games]
            # One host-to-device copy per column for the entire update.
            columns = [
                torch.from_numpy(np.concatenate(items)).to(self.device).split(lengths)
                for items in zip(*games, strict=True)
            ]
            games = list(zip(*columns, strict=True))
        if verify:
            self._verify(games, episodes, packed)
        totals = torch.zeros(6, device=self.device)
        for _ in range(epochs):
            order = torch.randperm(len(games), generator=self.rng).tolist()
            for start in range(0, len(order), BATCH_GAMES):
                batch = [games[i] for i in order[start : start + BATCH_GAMES]]
                totals += self._packed_batch(batch, ppo) if packed else self._batch(batch, ppo)
        names = ("loss", "policy_loss", "value_loss", "entropy", "approx_kl", "clip_fraction")
        metrics = dict(zip(names, (totals / (steps * epochs)).tolist(), strict=True))
        metrics.update(steps=steps, episodes=len(games), epochs=epochs, updates=self.updates)
        if actor_steps != steps:
            metrics.update(actor_steps=actor_steps, scripted_steps=steps - actor_steps)
        return metrics

    @torch.no_grad()
    def _verify(self, games, episodes, packed):
        # Reject the entire batch before the first optimizer step on mismatch.
        width = BATCH_GAMES if packed else 1
        for start in range(0, len(games), width):
            batch = games[start : start + width]
            if packed:
                x, mask, actions = [torch.cat([g[i] for g in batch]) for i in range(3)]
                logits, value = self.model.packed(x, [len(g[0]) for g in batch])
            else:
                x, mask, actions = [torch.as_tensor(a, device=self.device) for a in batch[0][:3]]
                logits, value, _ = self.model(x.unsqueeze(0))
                logits, value = logits[0], value[0]
            logp, _ = action_stats(logits, mask, actions)
            prediction = torch.stack((logp, value)).cpu().numpy()
            for name, pred in zip(("logp", "value"), prediction, strict=True):
                actual = np.concatenate([ep[name] for ep in episodes[start : start + width]])
                if not np.allclose(pred, actual, atol=0.002, rtol=0.0005):
                    raise RuntimeError(f"Behavior policy {name} mismatch. Refusing stale data.")

    def _packed_batch(self, games, ppo):
        self.optimizer.zero_grad(set_to_none=True)
        x, mask, actions, targets = [torch.cat(col) for col in zip(*games, strict=True)]
        logits, values = self.model.packed(x, [len(g[0]) for g in games])
        stats = self._loss(logits, values, mask, actions, targets, ppo)
        stats[0].mean().backward()
        nn.utils.clip_grad_norm_(self.model.parameters(), 0.5, error_if_nonfinite=True)
        self.optimizer.step()
        self.updates += 1
        return torch.stack([v.detach().sum() for v in stats])

    @staticmethod
    def _loss(logits, values, mask, actions, targets, ppo):
        old_logp, advantage, returns, fit_value, active = targets.unbind(-1)
        logp, entropy = action_stats(logits, mask, actions)
        if ppo:
            difference = logp - old_logp
            ratio = difference.exp()
            clipped = ratio.clamp(1 - CLIP, 1 + CLIP)
            policy = -torch.minimum(ratio * advantage, clipped * advantage) * active
            kl = ((ratio - 1) - difference) * active
            fraction = ((ratio - 1).abs() > CLIP).float() * active
            entropy = entropy * active
        else:
            policy = -logp
            kl = fraction = torch.zeros_like(policy)
        critic = (values - returns).square() * fit_value
        loss = policy + 0.5 * critic
        if ppo:
            loss = loss - 0.01 * entropy
        return loss, policy, critic, entropy, kl, fraction

    def _batch(self, games, ppo):
        # Keep one policy fixed over a full game. Only truncate the gradient
        # history, so no chunk starts with an incorrect zero recurrent state.
        self.optimizer.zero_grad(set_to_none=True)
        lengths = [len(g[0]) for g in games]
        total = sum(lengths)
        hidden = None
        sums = torch.zeros(6, device=self.device)
        for start in range(0, max(lengths), UNROLL):
            stop = min(start + UNROLL, max(lengths))
            width = stop - start

            def chunk(index, fill=0, *, width=width, start=start, stop=stop):
                first = games[0][index]
                data = np.full((len(games), width, *first.shape[1:]), fill, dtype=first.dtype)
                for row, game in enumerate(games):
                    block = game[index][start:stop]
                    data[row, : len(block)] = block
                return torch.from_numpy(data).to(self.device)

            x, mask, actions, targets = chunk(0), chunk(1, True), chunk(2), chunk(3)
            valid = torch.as_tensor(
                np.arange(start, stop) < np.asarray(lengths)[:, None], device=self.device
            )
            logits, values, hidden = self.model(x, hidden)
            hidden = hidden.detach()
            stats = self._loss(logits, values, mask, actions, targets, ppo)
            ((stats[0] * valid).sum() / total).backward()
            with torch.no_grad():
                sums += (torch.stack(stats) * valid).sum((1, 2))
        nn.utils.clip_grad_norm_(self.model.parameters(), 0.5, error_if_nonfinite=True)
        self.optimizer.step()
        self.updates += 1
        return sums
