"""Offline sequence-model comparison. Never launches a match or saves policy weights.

The target at t is the next intent given the pre-order observation at t and
recorded intents through t-1. Both models see the same whole games and legal
choices. This measures imitation of sampled v2 behavior, not playing strength.
"""

from dataclasses import dataclass
import hashlib
import math
from pathlib import Path
import random
from time import perf_counter

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from duel import digest, write
import gpu_replay
import ice_runner
import learn_v2 as v2


OUTPUT = Path(__file__).resolve().parent / "runtime" / "transformer.json"
NAMES = ("building", "unit", "posture", "target")
SEEDS = (321, 912, 1543)
EPOCHS = 16
BATCH = 12
WIDTH = 96


def partition(records):
    groups = [[r for r in records if a <= r["round"] <= b] for a, b in ((1, 6), (7, 9))]
    seen = set()
    for group, rounds in zip(groups, (range(1, 7), range(7, 10)), strict=True):
        if any(sum(r["round"] == n for r in group) != 14 for n in rounds):
            raise ValueError("Missing or duplicate training round")
        for r in group:
            if r["demo"] or r["seed"] in seen:
                raise ValueError("Repeated seed or demonstration in sequence split")
            seen.add(r["seed"])
    return groups


def data():
    root = ice_runner.OUT
    # Reuse the verified fixture schedule, result hashes, trajectory hashes,
    # match evidence and receipt checks. Later committed games never enter a batch.
    state, _, records = gpu_replay.scan(root, window=1_000_000)
    if state["progress"]["round"] < 9:
        raise ValueError("Need committed rounds through 9")
    fit, hold = partition(records)
    source = ice_runner.load(root / "ice-00000.json")["policy"]
    if Path(source["model"]) != root / "ice-00000.bin":
        raise ValueError("Expected the pre-training demonstration checkpoint")
    ice_runner.frozen(source)
    encoder = gpu_replay._source(source, 0).eval().requires_grad_(False)
    return fit, hold, encoder, source["sha256"]


def prior_actions(a):
    # Zero start token. Shift *inside* each game before concatenating any rows.
    onehot = torch.cat([F.one_hot(a[:, i], k) for i, k in enumerate(v2.HEADS)], -1)
    return F.pad(onehot[:-1], (0, 0, 1, 0)).float()


def clean(x):
    # Drop the controller's implicit intent and effective history. Reinstate
    # only the previous recorded four-head intent with the explicit lag above.
    x = x.clone()
    x[:, 4640 + 36 : 4640 + 62] = 0
    return x


@dataclass
class Batch:
    x: torch.Tensor
    legal: torch.Tensor
    labels: torch.Tensor
    ice_brutal: list
    lengths: list


@torch.no_grad()
def prepare(records, encoder, device):
    batches = []
    rows = sorted(records, key=lambda r: r["steps"])
    for start in range(0, len(rows), BATCH):
        group = rows[start:start + BATCH]
        lengths = [r["steps"] for r in group]
        eps, ice_brutal = [], []
        for r in group:
            if digest(r["path"]) != r["sha"]:
                raise ValueError("Changed trajectory")
            ep = v2.read(r["path"], r["score"])
            receipt = ice_runner.load(r["path"].parent / "result.json")
            if (len(ep["x"]) != r["steps"] or receipt["trajectory"] != r["sha"]
                    or receipt["seed"] != r["seed"] or receipt["role"] != "training"
                    or receipt["split"] != "train" or ep["frame"][-1] > 60000):
                raise ValueError("Unexpected game")
            eps.append(ep)
            ice_brutal.append(r["ice"] and receipt["enemy"].startswith("brutal-"))
        x = torch.from_numpy(np.concatenate([ep["x"] for ep in eps])).to(device)
        encoded = torch.cat([encoder.encode(clean(block)) for block in x.split(1024)])
        a = [torch.from_numpy(ep["a"]) for ep in eps]
        prev = torch.cat([prior_actions(v) for v in a]).to(device)
        x = torch.cat([encoded, prev], -1)
        pad = nn.utils.rnn.pad_sequence
        batches.append(Batch(
            pad(x.split(lengths), batch_first=True),
            pad([torch.from_numpy(ep["mask"]) for ep in eps], batch_first=True).to(device),
            pad(a, batch_first=True).to(device),
            ice_brutal, lengths,
        ))
    return batches


class Block(nn.Module):
    """Pre-norm self-attention. No normalization over time or across games."""

    def __init__(self):
        super().__init__()
        self.qkv = nn.Sequential(nn.LayerNorm(WIDTH), nn.Linear(WIDTH, 3 * WIDTH))
        self.out = nn.Linear(WIDTH, WIDTH)
        self.ff = nn.Sequential(nn.LayerNorm(WIDTH), nn.Linear(WIDTH, WIDTH),
                                nn.GELU(), nn.Linear(WIDTH, WIDTH))

    def forward(self, x):
        b, t, d = x.shape
        q, k, v = self.qkv(x).reshape(b, t, 3, 4, d // 4).permute(2, 0, 3, 1, 4)
        h = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.out(h.transpose(1, 2).reshape(b, t, d))
        return x + self.ff(x)


class Sequence(nn.Module):
    def __init__(self, kind):
        super().__init__()
        self.stem = nn.Sequential(nn.Linear(184, WIDTH), nn.LayerNorm(WIDTH))
        self.head = nn.Sequential(nn.LayerNorm(WIDTH), nn.Linear(WIDTH, sum(v2.HEADS)))
        self.kind = kind
        if kind == "gru":
            self.core = nn.GRU(WIDTH, WIDTH, num_layers=2, batch_first=True)
        elif kind == "transformer":
            self.core = nn.Sequential(Block(), Block())
            angles = torch.arange(3751)[:, None] * torch.exp(
                -math.log(10000) * torch.arange(0, WIDTH, 2) / WIDTH
            )
            self.register_buffer("position", torch.cat((angles.sin(), angles.cos()), -1))
        else:
            raise ValueError(kind)

    def forward(self, x):
        x = self.stem(x)
        # Each row is one game with right padding, invisible to prior timesteps.
        if self.kind == "gru":
            y, _ = self.core(x)
        else:
            y = self.core(x + self.position[:x.size(1)])
        return self.head(y)


def game_terms(logits, legal, labels):
    """Sum nats and counts per game/head. Singleton actions and padding earn no credit."""
    nll, active = [], []
    for scores, mask, choice in zip(logits.split(v2.HEADS, -1), legal.split(v2.HEADS, -1),
                                    labels.unbind(-1), strict=True):
        valid = mask.sum(-1) > 1
        lp = scores.float().masked_fill(~mask, -1e9).log_softmax(-1)
        loss = -lp.gather(-1, choice.unsqueeze(-1)).squeeze(-1)
        nll.append(loss.masked_fill(~valid, 0).sum(1))
        active.append(valid.sum(1))
    return torch.stack(nll, -1), torch.stack(active, -1)


def macro(nll, count):
    totals = count.sum(-1)
    return nll.sum(-1) / totals.clamp_min(1)


@torch.no_grad()
def evaluate(model, batches):
    model.eval()
    totals, counts = zip(*(game_terms(model(b.x), b.legal, b.labels) for b in batches))
    losses, counts = torch.cat(totals), torch.cat(counts)
    valid = counts.sum(-1) > 0
    if not valid.any() or not torch.isfinite(losses).all():
        raise ValueError("No scored games or non-finite loss")
    games = macro(losses, counts)
    ice = torch.tensor([v for b in batches for v in b.ice_brutal], device=games.device)
    per_head = {name: (losses[:, i] / counts[:, i].clamp_min(1))[counts[:, i] > 0].mean().item()
                for i, name in enumerate(NAMES) if (counts[:, i] > 0).any()}
    return dict(game_macro_nll=games[valid].mean().item(), per_head=per_head,
                ice_brutal_nll=games[ice & valid].mean().item() if (ice & valid).any() else None), games[valid].cpu().numpy()


def count(batches):
    groups = [mask.sum(-1).gt(1).sum().item() for mask in
              torch.cat([b.legal.flatten(0, 1) for b in batches]).split(v2.HEADS, -1)]
    scored = [(n > 1).any().item() for b in batches
              for n in torch.stack([m.sum(-1) for m in b.legal.split(v2.HEADS, -1)], -1)]
    return dict(games=sum(len(b.lengths) for b in batches), steps=sum(sum(b.lengths) for b in batches),
                scored_games=sum(scored),
                scored_ice_brutal_games=sum(s and i for s, i in zip(scored, [v for b in batches for v in b.ice_brutal], strict=True)),
                ice_brutal_games=sum(sum(b.ice_brutal) for b in batches),
                choices=sum(groups), choices_by_head=dict(zip(NAMES, groups, strict=True)))


def train(kind, seed, batches, counts, device):
    torch.manual_seed(seed)
    rng = random.Random(seed)
    model = Sequence(kind).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.01, fused=device.type == "cuda")
    order = list(range(len(batches)))

    def objective(b):
        losses, active = game_terms(model(b.x), b.legal, b.labels)
        return macro(losses, active).sum() / active.sum(-1).gt(0).sum().clamp_min(1)

    objective(batches[0]).backward()  # kernel warm-up only, no step
    opt.zero_grad(set_to_none=True)
    gpu_replay._sync(device)
    start = perf_counter()
    for _ in range(EPOCHS):
        rng.shuffle(order)
        for i in order:
            opt.zero_grad(set_to_none=True)
            objective(batches[i]).backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.)
            opt.step()
    gpu_replay._sync(device)
    elapsed = perf_counter() - start
    return model.eval().requires_grad_(False), dict(
        seed=seed, parameters=sum(p.numel() for p in model.parameters()), train_s=elapsed,
        steps_per_s=counts["steps"] * EPOCHS / elapsed,
        choices_per_s=counts["choices"] * EPOCHS / elapsed,
    )


def main():
    torch.set_num_threads(2)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    start = perf_counter()
    fit, hold, encoder, sha = data()
    encoder.to(device)
    batches = prepare(fit, encoder, device)
    counts = count(batches)
    report = dict(device=str(device), gpu=torch.cuda.get_device_name() if device.type == "cuda" else None,
                  torch=str(torch.__version__), encoder_round=0, encoder_sha256=sha, epochs=EPOCHS,
                  train_rounds=[1, 6], holdout_rounds=[7, 9], train=counts,
                  batch_games=BATCH, width=WIDTH, layers=2, attention_heads=4,
                  metric="Mean game NLL in nats per non-forced head with teacher-forced action history",
                  timing="Synchronized optimizer training only, cached frozen embeddings, no validation",
                  trajectories_sha256=hashlib.sha256("".join(r["sha"] for r in fit + hold).encode()).hexdigest())
    models = []
    for i, seed in enumerate(SEEDS):
        for kind in (("gru", "transformer") if i % 2 == 0 else ("transformer", "gru")):
            model, run = train(kind, seed, batches, counts, device)
            print(kind, seed, run, flush=True)
            models.append((kind, model, run))
    # No optimizer, RNG schedule, normalization, or model selection sees these labels.
    validation = prepare(hold, encoder, device)
    report["holdout"] = count(validation)
    scores = {"gru": [], "transformer": []}
    for kind, model, run in models:
        metrics, games = evaluate(model, validation)
        scores[kind].append(games)
        report.setdefault(kind, {}).setdefault("runs", []).append({**run, **metrics})
    for kind in scores:
        info = report[kind]
        for key in ("game_macro_nll", "ice_brutal_nll", "steps_per_s", "choices_per_s"):
            info[key] = float(np.mean([r[key] for r in info["runs"]]))
        info["parameters"] = info["runs"][0]["parameters"]
        print(kind, info, flush=True)
    paired = np.mean(scores["transformer"], 0) - np.mean(scores["gru"], 0)
    report.update(transformer_minus_gru_nll=float(paired.mean()),
                  transformer_lower_nll_games=int((paired < 0).sum()),
                  elapsed_s=perf_counter() - start)
    write(OUTPUT, report)


if __name__ == "__main__":
    main()
