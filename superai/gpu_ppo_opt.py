"""Opt-in CUDA optimization of the on-policy v2 update.

Every full match remains intact. A detached prefix pass supplies the exact
64-step boundary states, then one larger GRU call backpropagates all truncated
segments in parallel. Four uneven masked distributions share one log-softmax.
The benchmark restores archived checkpoints into disposable memory only.
"""

import argparse
from copy import deepcopy
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

import learn_v2 as v2


MAX_WEIGHT_ERROR = 1e-4
MAX_MEAN_ERROR = 1e-6
MAX_METRIC_ERROR = 1e-4


def recurrent(gru, encoded, lengths):
    """Preserve hidden state, detach every 64 steps and exclude all padding."""
    unroll = v2.UNROLL
    dense = nn.utils.rnn.pad_sequence(encoded.split(lengths), batch_first=True)
    if not torch.is_grad_enabled() or max(lengths) <= unroll:
        sequence, _ = gru(dense)
        return torch.cat([sequence[i, :n] for i, n in enumerate(lengths)])
    # The last chunk needs no outgoing state. Collate only real segments
    # instead of including the full rectangular padding of shorter games.
    chunks = [(n + unroll - 1) // unroll for n in lengths]
    with torch.no_grad():
        prefix, _ = gru(dense[:, :(max(chunks) - 1) * unroll])
        boundaries = F.pad(prefix[:, unroll - 1::unroll], (0, 0, 1, 0))
        h0 = torch.cat([boundaries[i, :n] for i, n in enumerate(chunks)]).unsqueeze(0)
    padded = F.pad(dense, (0, 0, 0, max(chunks) * unroll - dense.shape[1]))
    blocks = torch.cat([padded[i, :n * unroll] for i, n in enumerate(chunks)])
    out, _ = gru(blocks.view(-1, unroll, encoded.shape[1]), h0)
    groups = out.reshape(-1, out.shape[-1]).split([n * unroll for n in chunks])
    return torch.cat([y[:n] for y, n in zip(groups, lengths, strict=True)])


class Policy(v2.Policy):
    """Same parameters, serialization and actor semantics as v2.Policy."""

    serial = False

    def packed(self, x, lengths, amp=False):
        if self.serial:
            return super().packed(x, lengths, amp)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
            encoded = self.encode(x)
        return self.out(recurrent(self.gru, encoded.float(), lengths))


def _pad(tensor, fill):
    # 8, 8, 3, 5 -> 4 x 8. Pad with illegal entries; no probability leakage.
    return torch.cat((tensor[..., :19], tensor.new_full((*tensor.shape[:-1], 5), fill),
                      tensor[..., 19:], tensor.new_full((*tensor.shape[:-1], 3), fill)), -1).unflatten(-1, (4, 8))


def action_stats(logits, mask, actions, reference=None):
    lp = _pad(logits.masked_fill(~mask, -1e9), -1e9).log_softmax(-1)
    logp = lp.gather(-1, actions[..., None]).squeeze(-1).sum(-1)
    entropy = -(lp.exp() * lp).sum((-2, -1))
    if reference is None:
        return logp, entropy
    ref = _pad(reference, -1e9)
    return logp, entropy, (ref.exp() * (ref - lp)).sum((-2, -1))


def _step(model, optimizer, batch, amp, kl_coef):
    lengths, x, mask, a, t, *reference = batch
    old, adv, returns, result, policy_weight, value_weight, _ = t.unbind(-1)
    optimizer.zero_grad(set_to_none=True)
    out = model.packed(x, lengths, amp=amp)
    logp, entropy, *anchor = action_stats(out[:, :24], mask, a, *reference)
    delta = logp - old
    ratio = delta.exp()
    policy = -torch.minimum(ratio * adv, ratio.clamp(0.8, 1.2) * adv)
    kl = ratio - 1 - delta
    clipped = ((ratio - 1).abs() > 0.2).float()
    value_loss = (out[:, 24] - returns).square()
    outcome_loss = (out[:, 25] - result).square()
    tether = anchor[0] if anchor else torch.zeros_like(logp)
    actor = policy - 0.01 * entropy + kl_coef * tether
    weighted = actor * policy_weight + (0.5 * value_loss + 0.2 * outcome_loss) * value_weight
    (weighted.sum() / len(lengths)).backward()
    nn.utils.clip_grad_norm_(model.parameters(), 0.5, error_if_nonfinite=True)
    optimizer.step()
    with torch.no_grad():
        return torch.stack([weighted, policy * policy_weight, value_loss * value_weight,
                            outcome_loss * value_weight, entropy * policy_weight, kl * policy_weight,
                            clipped * policy_weight, tether * policy_weight]).sum(1)


def learn(model, optimizer, episodes, device, *, imitation=False, anchor=None, round_no=0, amp=False):
    # Adam's first update is unusually sensitive to a sign change in a tiny
    # gradient. Preserve the stock reduction order until moments exist.
    if imitation or not optimizer.state:
        model.serial = True
        if anchor is not None:
            anchor.serial = True
        try:
            return v2.learn(model, optimizer, episodes, device, imitation=imitation,
                            anchor=anchor, round_no=round_no, amp=amp)
        finally:
            model.serial = False
            if anchor is not None:
                anchor.serial = False
    games = v2._prepare(episodes, device, imitation=False)
    model.gru.flatten_parameters()
    if anchor is not None:
        anchor.gru.flatten_parameters()
    games = v2._verify_and_anchor(model, games, anchor)
    epochs, groups = 4, (len(games) + 7) // 8
    coef = 0.08 / (1 + round_no / 12) if anchor is not None else 0.0
    totals = torch.zeros(8, device=device)
    model.train()
    for _ in range(epochs):
        order = torch.randperm(len(games)).tolist()
        for j in range(groups):
            batch = v2._batch([games[i] for i in order[j::groups]])
            totals += _step(model, optimizer, batch, amp, coef)
    names = ("loss", "policy_loss", "value_loss", "outcome_loss", "entropy",
             "approx_kl", "clip_fraction", "anchor_kl")
    metrics = dict(zip(names, (totals / (len(games) * epochs)).tolist(), strict=True))
    masks = np.concatenate([ep["mask"] for ep in episodes])
    possible = np.column_stack([h.sum(1) > 1 for h in np.split(masks, v2.OFFSETS[1:], axis=1)])
    executed = np.concatenate([ep["effective"] for ep in episodes]).astype(bool) & possible
    metrics.update(episodes=len(games), steps=len(masks), epochs=epochs, updates=groups * epochs,
                   opportunities=possible.sum(0).tolist(), effective=executed.sum(0).tolist(),
                   amp=bool(amp), kl_coef=coef)
    return metrics


def _run(data, episodes, number, optimized, amp):
    # Recreate model, anchor, Adam moments and minibatch order before every
    # timed trial. Exactly the same state and number of optimizer steps.
    model = Policy() if optimized else v2.Policy()
    model.load_state_dict(data["model"])
    model.cuda()
    anchor = deepcopy(model).eval().requires_grad_(False)
    anchor.load_state_dict(data["anchor"])
    opt = torch.optim.Adam(model.parameters(), lr=3e-4, fused=True)
    opt.load_state_dict(deepcopy(data["optimizer"]))
    torch.set_rng_state(data["rng"])
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = perf_counter()
    metrics = (learn if optimized else v2.learn)(
        model, opt, episodes, "cuda", round_no=number, anchor=anchor, amp=amp
    )
    torch.cuda.synchronize()
    seconds = perf_counter() - start
    vector = nn.utils.parameters_to_vector(model.parameters()).detach().cpu()
    return seconds, vector, metrics, torch.cuda.max_memory_allocated() / 2**20


def compare(a, b):
    delta = (a[1] - b[1]).abs()
    if not torch.isfinite(delta).all():
        raise ValueError("nonfinite parameter")
    metric = 0.
    for k, v in a[2].items():
        if isinstance(v, float):
            if not np.isfinite([v, b[2][k]]).all():
                raise ValueError("nonfinite metric")
            metric = max(metric, abs(v - b[2][k]))
        elif v != b[2][k]:
            raise ValueError(f"changed update contract: {k}")
    largest, mean = float(delta.max()), float(delta.mean())
    return dict(max_weight_delta=largest, mean_weight_delta=mean, max_metric_delta=metric,
                parity=(largest <= MAX_WEIGHT_ERROR and mean <= MAX_MEAN_ERROR and metric <= MAX_METRIC_ERROR))


def benchmark(rounds, repeats=3, amp=True):
    import gpu_replay
    import ice_runner
    from duel import digest
    from posture_experiment import _episodes, FIT, VALID
    import terrain_pool

    if not rounds or len(set(rounds)) != len(rounds) or not set(rounds) <= set(FIT + VALID) or repeats < 1:
        raise ValueError("choose unique training rounds 1..9 and at least one repeat")
    if not torch.cuda.is_available() or (amp and not torch.cuda.is_bf16_supported()):
        raise RuntimeError("CUDA or requested CUDA precision unavailable")
    terrain_pool.register()
    root = ice_runner.OUT
    results = []
    for number in rounds:
        ref = ice_runner.load(root / f"ice-{number-1:05}.json")["policy"]
        gpu_replay._source(ref, number - 1)
        data = torch.load(Path(ref["model"]).with_suffix(".pt"), map_location="cpu", weights_only=True)
        episodes = [ep for _, ep in _episodes(root, number)]
        timings = ([], [])
        peak = [0., 0.]
        errors = []
        for trial in range(repeats + 1):
            outputs = {}
            for fast in ((0, 1) if trial % 2 == 0 else (1, 0)):
                out = _run(data, episodes, number, fast, amp)
                outputs[fast] = out
                peak[fast] = max(peak[fast], out[3])
                if trial:
                    timings[fast].append(out[0])
            errors.append(compare(outputs[0], outputs[1]))
        stock, optimized = map(median, timings)
        results.append(dict(
            round=number, steps=sum(len(ep["x"]) for ep in episodes),
            stock_s=stock, optimized_s=optimized, speedup=stock/optimized,
            timings_s=timings, peak_mib=peak, parity=all(e["parity"] for e in errors),
            **{k: max(e[k] for e in errors) for k in errors[0] if k != "parity"},
        ))
    ratio = sum(r["stock_s"] for r in results) / sum(r["optimized_s"] for r in results)
    return dict(gpu=torch.cuda.get_device_name(), repeats=repeats, amp=amp, speedup=ratio,
                source_sha256=digest(__file__), base_sha256=digest(v2.__file__),
                torch_version=str(torch.__version__), cuda_version=torch.version.cuda,
                games=len(results) * 14, steps=sum(r["steps"] for r in results),
                stock_s=sum(r["stock_s"] for r in results),
                optimized_s=sum(r["optimized_s"] for r in results),
                timing="Sum of per-round medians including staging, verification, anchor and 8 PPO updates. One warmup per method excluded. Disk reads and checkpoint restoration excluded.",
                parity=all(r["parity"] for r in results), rounds=results,
                tolerances=[MAX_WEIGHT_ERROR, MAX_MEAN_ERROR, MAX_METRIC_ERROR])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rounds", type=int, nargs="+", default=list(range(1, 10)))
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--fp32", action="store_true")
    parser.add_argument("--save", action="store_true", help="record benchmark in runtime/ppo-speed.json")
    args = parser.parse_args()
    torch.set_num_threads(2)
    report = benchmark(args.rounds, args.repeats, not args.fp32)
    if args.save:
        from arena import RUNTIME
        from duel import write
        write(RUNTIME / "ppo-speed.json", report)
    print(json.dumps(report, allow_nan=False))
