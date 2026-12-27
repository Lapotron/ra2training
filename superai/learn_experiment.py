"""Offline imitation experiment. Reads verified demo files, writes no checkpoints.

Run .venv/Scripts/python.exe learn_experiment.py --device cuda from superai.
Each comparison uses both opponent/start folds and the same initialization,
recurrent unrolls, minibatches, precision and update count for every method.
"""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

import benchmark
import league_v2
import learn_v2 as v2


HEADS = ("building", "unit", "posture", "target")
SEEDS = (203723, 203724, 203725)


def _digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def load_demos(root):
    """Select only the exact 24 teacher games indexed at the imitation checkpoint."""
    root = Path(root)
    state = json.loads((root / "state.json").read_bytes())
    warm = Path(state["incumbent"]["model"]).with_suffix(".pt")
    if _digest(warm) != state["seed_model"]:
        raise ValueError("invalid warm start")
    manifest = json.loads((root / "ice-00000.json").read_bytes())
    rows, episodes = [], []
    for g, name in zip(league_v2.fixtures(0, {}), manifest["receipts"], strict=True):
        key = f"demo-0-{g['seed']}-{int(g['swap'])}.json"
        receipt = json.loads((root / "receipts" / key).read_bytes())
        folder = root / "games" / name
        result, trajectory = folder / "result.json", folder / "steps.dat"
        if receipt["folder"] != name or _digest(result) != receipt["sha256"]:
            raise ValueError("inconsistent demonstration receipt")
        r = json.loads(result.read_bytes())
        if (
            any(r[k] != val for k, val in g.items())
            or r["role"] != "demo" or r["round"] != 0 or r["policy"] is not None
            or not r["verified"] or r["fault"]
            or (r["enemy"].startswith("brutal-") and not r["nativeBrutalVerified"])
            or _digest(trajectory) != r["trajectory"] or benchmark._evidence(folder) != r["evidence"]
        ):
            raise ValueError("invalid teacher evidence")
        episodes.append(v2.read(trajectory, r["score"]))
        rows.append(r)
    return rows, episodes, warm


def fold(row):
    """Keep each (opponent, seat) together, with both seats represented per fold."""
    return int(row["swap"]) ^ int(row["enemy"] in ("brutal-yuri", "baseline"))


def opportunities(mask):
    return np.column_stack([m.sum(-1) > 1 for m in np.split(mask, v2.OFFSETS[1:], axis=1)])


def head_weights(mask):
    # Normalize per head and game, with partial shrinkage for rare heads.
    # A singleton building example receives only a quarter of a full head's mass.
    active = opportunities(mask).astype(np.float32)
    weight = active / np.maximum(active.sum(0), 4)
    mass = weight.sum()
    return weight / mass if mass else weight


def _optimizer(model, device, faster):
    # During warm-up the encoder/GRU already know the game but the readout is
    # freshly initialized. Reset the optimizer entirely before any later PPO.
    groups = [
        dict(params=[p for k, p in model.named_parameters() if not k.startswith("out.")],
             lr=6e-4 if faster else 3e-4),
        dict(params=list(model.out.parameters()), lr=3e-3 if faster else 3e-4),
    ]
    return torch.optim.Adam(groups, fused=torch.device(device).type == "cuda")


def imitate(model, episodes, device, *, amp=False, faster=True, balanced=True):
    """Opt-in teacher-only warm-up. Pass fresh v1-initialized v2 weights and teacher games.

    No PPO replay, no anchor or optimizer state is accepted or retained. To use a
    variant in a future pilot, freeze the resulting anchor and create a new Adam
    optimizer for reinforcement learning exactly as in the current pilot.
    """
    if any(np.any(ep[k] != 0) for ep in episodes for k in ("logp", "value")):
        raise ValueError("teacher rollouts only")
    model.train()
    model.gru.flatten_parameters()
    games = v2._prepare(episodes, device, imitation=True)
    optimizer = _optimizer(model, device, faster)
    if balanced:
        games = [
            (*g, torch.as_tensor(head_weights(ep["mask"]), device=device))
            for g, ep in zip(games, episodes, strict=True)
        ]
    epochs, groups = 12, (len(games) + 7) // 8
    total = torch.zeros((), device=device)
    for _ in range(epochs):
        order = torch.randperm(len(games)).tolist()
        for j in range(groups):
            batch = v2._batch([games[i] for i in order[j::groups]])
            if not balanced:
                total += v2._step(model, optimizer, batch, amp, True, 0)[0]
                continue
            lengths, x, mask, a, targets, weights = batch
            optimizer.zero_grad(set_to_none=True)
            out = model.packed(x, lengths, amp=amp)
            log_probs = v2._log_probs(out[:, :24], mask)
            chosen = torch.cat([
                h.gather(1, idx[:, None])
                for h, idx in zip(log_probs.split(v2.HEADS, -1), a.T, strict=True)
            ], dim=1)
            actor = -(weights * chosen).sum()
            value = (out[:, 24] - targets[:, 2]).square()
            outcome = (out[:, 25] - targets[:, 3]).square()
            loss = actor + ((0.5 * value + 0.2 * outcome) * targets[:, 5]).sum()
            (loss / len(lengths)).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5, error_if_nonfinite=True)
            optimizer.step()
            total += loss.detach()
    return dict(episodes=len(games), steps=sum(len(g[0]) for g in games),
                epochs=epochs, updates=groups * epochs, loss=float(total) / (epochs * len(games)))


@torch.no_grad()
def _evaluate(model, episodes, device):
    """Count only genuine policy choices. Forced actions would inflate accuracy."""
    games = v2._prepare(episodes, device, imitation=True)
    rows = []
    model.eval()
    for start in range(0, len(games), 8):
        lengths, x, mask, a, t = v2._batch(games[start:start + 8])
        out = model.packed(x, lengths)
        lp = v2._log_probs(out[:, :24], mask)
        stats = []
        for h, m, idx in zip(lp.split(v2.HEADS, -1), mask.split(v2.HEADS, -1), a.T, strict=True):
            active = m.sum(1).gt(1)
            nll = -h.gather(1, idx[:, None]).squeeze(1)
            correct = h.argmax(1).eq(idx)
            stats.append(torch.stack((active, correct & active, nll * active), dim=1))
        counts = torch.stack(stats, dim=1)
        critic = (out[:, 25] - t[:, 3]).square()
        for stats, errors in zip(counts.split(lengths), critic.split(lengths), strict=True):
            rows.append((stats.sum(0).cpu().numpy(), errors.mean().item()))
    return rows


def _summary(rows):
    counts = np.stack([row[0] for row in rows]).astype(np.float64)
    n, correct, loss = counts.sum(0).T
    per_head = np.divide(counts[:, :, 2], counts[:, :, 0], out=np.zeros_like(counts[:, :, 2]),
                         where=counts[:, :, 0] > 0)
    present = (counts[:, :, 0] > 0).sum(1)
    active = present > 0
    return dict(
        choices=int(n.sum()), accuracy=float(correct.sum() / n.sum()), nll=float(loss.sum() / n.sum()),
        game_head_nll=float((per_head[active].sum(1) / present[active]).mean()),
        outcome_mse=float(np.mean([row[1] for row in rows])),
        heads={name: dict(choices=int(k), accuracy=float(c / k), nll=float(x / k)) if k else None
               for name, k, c, x in zip(HEADS, n, correct, loss, strict=True)},
    )


def compare(root, device="cpu", seeds=SEEDS):
    """Cross-fit each held-out game exactly once per seed, with no actor changes."""
    rows, eps, source = load_demos(root)
    device = torch.device(device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    methods = ("v2", "balanced", "faster", "combined")
    results = {}
    for method in methods:
        held = []
        repeats = []
        elapsed = 0
        for seed in seeds:
            scores = [None] * len(rows)
            for test in (0, 1):
                train = [ep for r, ep in zip(rows, eps, strict=True) if fold(r) != test]
                test_ids = [i for i, r in enumerate(rows) if fold(r) == test]
                torch.manual_seed(seed)
                model = v2.warm_start(v2.Policy(), source).to(device)
                torch.manual_seed(seed + test)
                start = perf_counter()
                if method == "v2":
                    opt = torch.optim.Adam(model.parameters(), lr=3e-4, fused=device.type == "cuda")
                    stats = v2.learn(model, opt, train, device, imitation=True)
                else:
                    stats = imitate(model, train, device, balanced=method != "faster",
                                    faster=method != "balanced")
                elapsed += perf_counter() - start
                if stats["updates"] != 24 or len(train) != 12:
                    raise ValueError("unequal experiment budget")
                pred = _evaluate(model, [eps[i] for i in test_ids], device)
                for i, item in zip(test_ids, pred, strict=True):
                    scores[i] = item
            summary = _summary(scores)
            repeats.append([summary[k] for k in ("accuracy", "nll", "game_head_nll", "outcome_mse")])
            held.extend(scores)
        ice = [s for r, s in zip(rows * len(seeds), held, strict=True) if r["map"] == "ice"]
        results[method] = dict(all=_summary(held), ice=_summary(ice),
                               per_seed=repeats, fit_s=elapsed)
    return dict(seeds=list(seeds), precision="fp32", folds=2, train_games=12, updates_per_fit=24,
                repeated_choice_counts=True, results=results,
                peak_mib=torch.cuda.max_memory_allocated(device) / 2**20 if device.type == "cuda" else 0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--root", type=Path, default=Path(__file__).parent / "runs" / "ice-v2")
    args = parser.parse_args()
    torch.set_num_threads(1)
    print(json.dumps(compare(args.root, args.device), indent=2, allow_nan=False))
