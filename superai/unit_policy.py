"""Offline imitation with unit self-attention, map CNN, LSTM and conditional actions.

This consumes player-visible training observations only. It never opens the
paired campaign, overwrites a live actor or exports to an incompatible GRU.
"""

import math
import random
import time

import torch
from torch import nn
from torch.nn import functional as F

import arena
import learn_v2
import transformer_probe as study
from duel import digest, write

ROOT = arena.RUNTIME / "unit-policy"
N = 32


class Units(nn.Module):
    """The always-valid context token makes an empty roster well-defined."""

    def __init__(self, attention):
        super().__init__()
        self.embed = nn.Sequential(nn.Linear(8, N), nn.GELU())
        self.attention = attention
        if attention:
            self.token = nn.Parameter(torch.randn(1, 1, N) * 0.05)
            self.qkv = nn.Sequential(nn.LayerNorm(N), nn.Linear(N, 3 * N))
            self.out = nn.Linear(N, N)
            self.ff = nn.Sequential(
                nn.LayerNorm(N), nn.Linear(N, 2 * N), nn.GELU(), nn.Linear(2 * N, N)
            )

    def forward(self, rows):
        b = rows.shape[0]
        valid = rows[..., 0] != 0
        embedding = self.embed(rows)
        if self.attention:
            seq = torch.cat((self.token.expand(b, 1, -1), embedding), dim=1)
            mask = F.pad(valid, (1, 0), value=True)
            q, k, v = self.qkv(seq).view(b, 65, 3, 4, N // 4).permute(2, 0, 3, 1, 4)
            x = F.scaled_dot_product_attention(
                q, k, v, attn_mask=mask[:, None, None, :]
            )
            seq = seq + self.out(x.transpose(1, 2).reshape(b, 65, N))
            seq = seq + self.ff(seq)
            first, embedding = seq[:, 0], seq[:, 1:]
        else:
            first = (embedding * valid[..., None]).sum(1) / valid.sum(
                1, keepdim=True
            ).clamp_min(1)
        peak = embedding.masked_fill(~valid[..., None], -1e4).amax(1)
        return torch.cat(
            [first, torch.where(valid.any(-1, keepdim=True), peak, 0.0)], -1
        )


class Agent(nn.Module):
    """Two command chains. Structure -> unit and posture -> target."""

    def __init__(self, attention=True, lstm=True, conditional=True):
        super().__init__()
        self.units = Units(attention)
        self.map = nn.Sequential(
            nn.Conv2d(4, 8, 5, 2, 2),
            nn.GELU(),
            nn.Conv2d(8, 16, 3, 2, 1),
            nn.GELU(),
            nn.AdaptiveAvgPool2d(2),
            nn.Flatten(),
        )
        self.scalar = nn.Sequential(nn.Linear(96 + 24, 48), nn.LayerNorm(48), nn.GELU())
        self.memory = (nn.LSTM if lstm else nn.GRU)(64 + 64 + 48, 96, batch_first=True)
        self.norm = nn.LayerNorm(96)
        self.heads = nn.ModuleList(nn.Linear(96, k) for k in learn_v2.HEADS)
        self.conditional = conditional
        if conditional:
            self.condition = nn.ModuleList(
                [
                    nn.Sequential(nn.Linear(96 + k, 48), nn.GELU(), nn.Linear(48, n))
                    for k, n in ((8, 8), (3, 5))
                ]
            )

    def encode(self, x):
        # x contains a clean visible observation and only *prior* action tokens.
        agents = self.units(x[:, 32:544].reshape(-1, 64, 8))
        planes = self.map(x[:, 544:4640].reshape(-1, 4, 32, 32))
        scalar = self.scalar(torch.cat([x[:, :32], x[:, 4640:]], -1))
        return torch.cat([agents, planes, scalar], -1)

    def forward(self, x, legal, teacher=None, state=None, sample=False):
        b, t, _ = x.shape
        encoded = self.encode(x.flatten(0, 1))
        y, state = self.memory(encoded.view(b, t, -1), state)
        y = self.norm(y)
        logits, actions = [], []
        for h, (head, mask) in enumerate(
            zip(self.heads, legal.split(learn_v2.HEADS, -1), strict=True)
        ):
            z = head(y)
            if self.conditional and h % 2:
                token = F.one_hot(actions[-1], learn_v2.HEADS[h - 1]).to(y.dtype)
                z = z + self.condition[h // 2](torch.cat((y, token), -1))
            scores = z.float().masked_fill(~mask, -1e9)
            if teacher is not None:
                choice = teacher[..., h]
            elif sample:
                choice = torch.distributions.Categorical(logits=scores).sample()
            else:
                choice = scores.argmax(-1)
            logits.append(scores)
            actions.append(choice)
        return torch.cat(logits, -1), torch.stack(actions, -1), state

    @torch.no_grad()
    def act(self, obs, mask, last=None, state=None, sample=False):
        """One step of online inference. Clear last and state at game boundaries."""
        if (
            obs.ndim != 2
            or obs.size(1) != 4704
            or mask.shape != (len(obs), 24)
            or mask.dtype != torch.bool
        ):
            raise ValueError("invalid policy input")
        if any((~head.any(-1)).any() for head in mask.split(learn_v2.HEADS, -1)):
            raise ValueError("empty legal head")
        prev = (
            obs.new_zeros((len(obs), 24))
            if last is None
            else torch.cat(
                [F.one_hot(last[:, h], k) for h, k in enumerate(learn_v2.HEADS)], -1
            ).float()
        )
        logits, a, state = self(
            torch.cat((study.clean(obs), prev), -1)[:, None],
            mask[:, None],
            state=state,
            sample=sample,
        )
        lp = sum(
            p.log_softmax(-1).gather(-1, a[:, :, i : i + 1])
            for i, p in enumerate(logits.split(learn_v2.HEADS, -1))
        )
        return a[:, 0], lp[:, 0, 0], state


def batches(records, device):
    out = []
    rows = sorted(records, key=lambda r: r["steps"])
    pad = lambda items: nn.utils.rnn.pad_sequence(items, batch_first=True).to(device)
    for start in range(0, len(rows), 6):
        group = rows[start : start + 6]
        x, legal, labels, ice = [], [], [], []
        for r in group:
            if digest(r["path"]) != r["sha"]:
                raise ValueError("changed rollout")
            ep = learn_v2.read(r["path"], r["score"])
            a = torch.from_numpy(ep["a"])
            x.append(
                torch.cat(
                    (study.clean(torch.from_numpy(ep["x"])), study.prior_actions(a)), -1
                )
            )
            legal.append(torch.from_numpy(ep["mask"]))
            labels.append(a)
            receipt = study.ice_runner.load(r["path"].parent / "result.json")
            ice.append(r["ice"] and receipt["enemy"].startswith("brutal-"))
        out.append(study.Batch(pad(x), pad(legal), pad(labels), ice, list(map(len, x))))
    return out


@torch.no_grad()
def evaluate(model, hold):
    model.eval()
    loss, count = [], []
    for b in hold:
        scores, _, _ = model(b.x, b.legal, b.labels)
        n, k = study.game_terms(scores, b.legal, b.labels)
        loss.append(n)
        count.append(k)
    loss, count = torch.cat(loss), torch.cat(count)
    active = count.sum(-1) > 0
    ice = torch.tensor(
        [flag for b in hold for flag in b.ice_brutal], device=loss.device
    )
    scores = study.macro(loss, count)
    by_head = {}
    for j, name in enumerate(study.NAMES):
        ok = count[:, j] > 0
        by_head[name] = dict(
            choices=int(count[:, j].sum()),
            nll=float((loss[ok, j] / count[ok, j]).mean()) if ok.any() else None,
        )
    return dict(
        nll=float(scores[active].mean()),
        ice_brutal=float(scores[ice & active].mean()),
        scored=int(active.sum()),
        ice_games=int((active & ice).sum()),
        heads=by_head,
    )


def run(epochs=8):
    torch.set_num_threads(2)
    fit, hold, _, _ = study.data()
    ROOT.mkdir(exist_ok=True)
    train, test = batches(fit, "cuda"), batches(hold, "cuda")
    results = []
    configs = {
        "gru": (False, False, False),
        "lstm": (False, True, False),
        "units": (True, True, False),
        "conditional": (True, True, True),
    }
    for seed in [321, 912]:
        for name, params in configs.items():
            torch.manual_seed(seed)
            model = Agent(*params).cuda()
            opt = torch.optim.AdamW(model.parameters(), lr=0.001, fused=True)
            order = list(range(len(train)))
            rng = random.Random(seed)
            torch.cuda.synchronize()
            start = time.perf_counter()
            for _ in range(epochs):
                model.train()
                rng.shuffle(order)
                for i in order:
                    b = train[i]
                    opt.zero_grad(set_to_none=True)
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        scores, _, _ = model(b.x, b.legal, b.labels)
                        n, k = study.game_terms(scores, b.legal, b.labels)
                        loss = study.macro(n, k).sum() / (
                            k.sum(-1) > 0
                        ).sum().clamp_min(1)
                    loss.backward()
                    nn.utils.clip_grad_norm_(
                        model.parameters(), 1.0, error_if_nonfinite=True
                    )
                    opt.step()
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - start
            validation = evaluate(model, test)
            if not math.isfinite(validation["nll"]):
                raise ValueError("non-finite model")
            ckpt = ROOT / f"{name}-{seed}.pt"
            torch.save(
                dict(
                    schema=1,
                    params=params,
                    model=model.state_dict(),
                    seed=seed,
                    epochs=epochs,
                ),
                ckpt,
            )
            row = dict(
                name=name,
                seed=seed,
                params=sum(p.numel() for p in model.parameters()),
                train_s=elapsed,
                sha256=digest(ckpt),
                **validation,
            )
            results.append(row)
            print(
                name,
                seed,
                elapsed,
                validation["nll"],
                validation["ice_brutal"],
                flush=True,
            )
            write(
                ROOT / "summary.json",
                dict(
                    epochs=epochs,
                    training_games=len(fit),
                    validation_games=len(hold),
                    results=results,
                ),
            )


if __name__ == "__main__":
    run()
