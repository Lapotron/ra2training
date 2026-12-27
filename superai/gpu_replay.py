"""Offline Ice learner. The only outputs are new runs/gpu-replay/<id>/ directories.

The latest committed round is quarantined for two-start selection. The policy
immediately *before* that round supplies both the frozen encoder and opening
book. Recurrent states are computed once per game and reused for all epochs
and all readouts. Historical actions are regression labels, never PPO samples.
"""

import argparse
import hashlib
import json
import math
import random
import shutil
import time
import uuid
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
from torch import nn

import ice_runner
import league_v2
import learn_v2 as v2
import terrain_pool
from duel import RUNS, digest, write
from learn_experiment import head_weights

# Inverse advantage temperature and KL strength. The unselected default is
# deliberately conservative. Each head starts at the exact same frozen policy.
CONFIGS = (
    (0.5, 0.4),
    (1.0, 0.2),
    (2.0, 0.1),
    (0.75, 0.1),
    (1.5, 0.4),
    (2.5, 0.2),
    (0.25, 0.6),
    (1.25, 0.6),
)
MAX_STEPS = 100_000


def _identity(row, number, fixture, prior):
    expected = dict(
        fixture, role="training" if number else "demo", round=number, policy=prior
    )
    if (
        any(row.get(k) != v for k, v in expected.items())
        or row["map"] not in terrain_pool.TRAIN_MAPS
        or row["split"] != ("train" if number else "demo")
        or not row.get("trajectory")
        or not row.get("verified")
        or row.get("fault") is not False
    ):
        raise ValueError("not a verified v2 training fixture")
    return expected


def scan(root, window):
    """Pin one committed state. Never enumerate incomplete games or comparison outputs."""
    terrain_pool.register()
    state = ice_runner.load(root / "state.json")
    latest = state["progress"]["round"]
    if latest < 2:
        raise ValueError("need demonstrations and two completed training rounds")
    reference = state["latest"]
    model = Path(reference["model"])
    if (
        model != root / f"ice-{latest:05}.bin"
        or digest(model.with_suffix(".pt")) != state["checkpoint"]
    ):
        raise ValueError("inconsistent latest snapshot")
    ice_runner.frozen(reference)
    prior, performance, records = None, {}, []
    for n in range(latest + 1):
        manifest = ice_runner.load(root / f"ice-{n:05}.json")
        if manifest["summary"]["round"] != n:
            raise ValueError("incorrect round manifest")
        if n == latest and manifest["policy"] != reference:
            raise ValueError("commit and manifest disagree")
        fixtures = list(league_v2.fixtures(n, performance))
        for g, folder in zip(fixtures, manifest["receipts"], strict=True):
            key = f"{'training' if n else 'demo'}-{n}-{g['seed']}-{int(g['swap'])}"
            receipt = ice_runner.load(root / "receipts" / f"{key}.json")
            if (
                folder != receipt["folder"]
                or not folder.startswith(key + "-")
                or Path(folder).name != folder
            ):
                raise ValueError("unrecognized receipt path")
            path = root / "games" / folder
            if digest(path / "result.json") != receipt["sha256"]:
                raise ValueError("changed training receipt")
            r = ice_runner.load(path / "result.json")
            task = _identity(r, n, g, prior)
            stats = performance.setdefault(g["enemy"], [0, 0.0])
            stats[0] += 1
            stats[1] += r["score"]
            if n and n < latest - window:
                continue
            ice_runner.validate(path, r, task)
            data = path / "steps.dat"
            size = data.stat().st_size
            count, rem = divmod(size - 8, 4 * v2.RECORD)
            if rem or not 0 < count <= 3751:
                raise ValueError("invalid rollout size")
            records.append(
                dict(
                    path=data,
                    round=n,
                    seed=r["seed"],
                    sha=r["trajectory"],
                    demo=not n,
                    ice=r["map"] == "ice",
                    seat=int(r["swap"]),
                    score=r["score"],
                    steps=count,
                    bytes=size,
                    seconds=r["wall_s"],
                )
            )
        if n == latest - 1:
            source = manifest["policy"]
            if Path(source["model"]) != root / f"ice-{n:05}.bin":
                raise ValueError("wrong pre-holdout policy")
            ice_runner.frozen(source)
        prior = manifest["policy"]
    return state, source, records


def split(records, latest):
    fit = [r for r in records if r["round"] < latest]
    hold = [r for r in records if r["round"] == latest]
    if (
        len(fit) + len(hold) != len(records)
        or len({r["seed"] for r in records}) != len(records)
        or not all(any(r["demo"] == kind for r in fit) for kind in (True, False))
        or len(hold) != 14
        or any(r["demo"] for r in hold)
        or {r["seat"] for r in hold if r["ice"]} != {0, 1}
    ):
        raise ValueError("invalid training/holdout partition")
    return fit, hold


def _source(reference, number):
    model = v2.Policy().eval()
    ckpt = torch.load(
        Path(reference["model"]).with_suffix(".pt"),
        map_location="cpu",
        weights_only=True,
    )
    if ckpt["format"] != v2.MODEL_MAGIC or ckpt["round"] != number:
        raise ValueError("incorrect pre-holdout checkpoint")
    model.load_state_dict(ckpt["model"])
    sha = hashlib.sha256(v2.MODEL_MAGIC)
    for p in model.actor_parameters():
        sha.update(p.detach().numpy().astype("<f4", copy=False).tobytes())
    if sha.hexdigest() != reference["sha256"]:
        raise ValueError("checkpoint and exported pre-holdout policy disagree")
    return model


def _packs(records, limit=3072):
    """Contiguous groups of entire games. A hidden state never crosses a game."""
    pack, count = [], 0
    for r in records:
        if pack and (count + r["steps"] > limit or len(pack) >= 16):
            yield pack
            pack, count = [], 0
        pack.append(r)
        count += r["steps"]
    if pack:
        yield pack


def _log_probs(logits, mask):
    # A single batched log_softmax over all candidates, steps and four heads.
    padded = torch.cat(
        (
            logits[..., :19],
            logits.new_zeros((*logits.shape[:-1], 5)),
            logits[..., 19:24],
            logits.new_zeros((*logits.shape[:-1], 3)),
        ),
        -1,
    )
    return padded.unflatten(-1, (4, 8)).masked_fill(~mask, -1e9).log_softmax(-1)


@torch.no_grad()
def _encode(model, encoder, pack, device):
    eps = []
    for r in pack:
        if digest(r["path"]) != r["sha"]:
            raise ValueError("changed trajectory")
        ep = v2.read(r["path"], r["score"])
        if len(ep["x"]) != r["steps"] or ep["frame"][-1] > 60_000:
            raise ValueError("inconsistent trajectory")
        eps.append(ep)
    lengths = [r["steps"] for r in pack]

    def tensor(arrays):
        return torch.from_numpy(np.concatenate(arrays)).to(device)

    x = tensor([ep["x"] for ep in eps])
    h = encoder.packed(x, lengths)
    mask = tensor([ep["mask"] for ep in eps])
    padded = torch.zeros((len(h), 4, 8), device=device, dtype=torch.bool)
    for i, head in enumerate(mask.split(v2.HEADS, -1)):
        padded[:, i, : head.shape[-1]] = head
    base = model.out(h)
    lp = _log_probs(base, padded)
    a = tensor([ep["a"] for ep in eps])
    weight = tensor([head_weights(ep["mask"]) for ep in eps])
    info = torch.tensor(
        np.repeat(
            np.array(
                [
                    (r["score"] * 2 - 1, r["demo"], 1 / r["steps"], r["seat"], r["ice"])
                    for r in pack
                ],
                dtype=np.float32,
            ),
            lengths,
            axis=0,
        ),
        device=device,
    )
    design = torch.cat((h, torch.ones_like(h[:, :1])), -1)
    return design, padded, a, weight, info, lp, lp.exp(), base[:, 24].clamp(-1, 1)


def _initial(model, count):
    params = torch.cat((model.out.weight, model.out.bias[:, None]), dim=1).detach()
    return params.repeat(count, 1, 1)


def _terms(params, batch, inverse):
    design, mask, action, weight, info, ref, probabilities, value = batch
    # Shared hidden states and one GEMM for all candidate output matrices.
    pred = (
        (design @ params.flatten(0, 1).T)
        .view(len(design), len(params), 26)
        .transpose(0, 1)
    )
    lp = _log_probs(pred, mask)
    label = action[None, :, :, None].expand(len(params), -1, -1, -1)
    nll = -(lp.gather(-1, label).squeeze(-1) * weight).sum(-1)
    kl = ((probabilities * (ref - lp)).sum(-1) * weight).sum(-1)
    outcome, demo, inverse_length, _, _ = info.unbind(1)
    # AWR uses the complete terminal return. Teachers receive ordinary BC.
    # Bounded importance keeps a few surprising wins from dominating the fit.
    advantage = (outcome - value) * (1 - demo)
    factor = (inverse * advantage).clamp(-math.log(5), math.log(5)).exp()
    error = (pred[..., 24:] - outcome[:, None]).square().mean(-1)
    return (
        nll * factor,
        kl,
        error * inverse_length,
        factor.expand_as(nll) * weight.sum(-1),
    )


def train(model, cached, count, epochs, seed):
    """Independent Adam and per-candidate norm clipping, with shared GPU launches."""
    device = model.out.weight.device
    coef = torch.tensor(CONFIGS[:count], device=device)
    params = nn.Parameter(_initial(model, count))
    opt = torch.optim.Adam([params], lr=0.001, fused=device.type == "cuda")
    rng = random.Random(seed)
    totals = torch.zeros(count, device=device)
    order = list(range(len(cached)))
    for _ in range(epochs):
        rng.shuffle(order)
        for i in order:
            games, data = cached[i]
            opt.zero_grad(set_to_none=True)
            policy, kl, critic, _ = _terms(params, data, coef[:, :1])
            loss = (policy + coef[:, 1:] * kl + 0.25 * critic).sum(-1) / games
            totals += loss.detach() * games
            loss.sum().backward()
            norms = params.grad.norm(dim=(1, 2), keepdim=True)
            params.grad.mul_(0.5 / norms.clamp_min(0.5))
            opt.step()
    if not torch.isfinite(params).all() or not torch.isfinite(totals).all():
        raise RuntimeError("non-finite GPU training result")
    return params.detach(), (totals / (epochs * sum(n for n, _ in cached))).tolist()


@torch.no_grad()
def evaluate(params, cached):
    """A selection proxy, not a win rate. Use the same fixed temperature for all."""
    sums = params.new_zeros((len(params), 4, 4))
    for _, data in cached:
        weighted, kl, mse, mass = _terms(params, data, 1.0)
        group = (data[4][:, 3] + 2 * data[4][:, 4]).long()
        assignment = nn.functional.one_hot(group, num_classes=4).float()
        sums += torch.stack([t @ assignment for t in (weighted, mass, kl, mse)], -1)
    result = []
    for blocks in sums.tolist():
        groups = {
            name: nll / mass
            for name, (nll, mass, _, _) in zip(
                ("other_0", "other_6", "ice_0", "ice_6"), blocks, strict=True
            )
            if mass > 0
        }
        if not {"ice_0", "ice_6"} <= groups.keys():
            raise ValueError("missing legal Ice decisions for a held-out start")
        games = sum(n for n, _ in cached)
        result.append(
            dict(
                loss=sum(groups.values()) / len(groups),
                groups=groups,
                kl=sum(b[2] for b in blocks) / games,
                mse=sum(b[3] for b in blocks) / games,
            )
        )
    return result


def _sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def run(
    *,
    device="cuda",
    epochs=4,
    candidates=3,
    select=False,
    window=6,
    seed=203723,
    estimate=False,
    root=ice_runner.OUT,
    destination=RUNS / "gpu-replay",
):
    if (
        not 1 <= epochs <= 256
        or not 1 <= candidates <= len(CONFIGS)
        or not 1 <= window <= 32
    ):
        raise ValueError("allowed epochs 1..256, candidates 1..8, replay rounds 1..32")
    start = time.perf_counter()
    root = Path(root).resolve()
    state, source, records = scan(root, window)
    latest = state["progress"]["round"]
    fit, hold = split(records, latest)
    steps = sum(r["steps"] for r in fit)
    held = sum(r["steps"] for r in hold)
    report = dict(
        source_round=latest,
        initial_round=latest - 1,
        fit_games=len(fit),
        holdout_games=len(hold),
        fit_steps=steps,
        holdout_steps=held,
        device=str(device),
        epochs=epochs,
        seed=seed,
        candidates_count=candidates,
        raw_mib=sum(r["bytes"] for r in records) / 2**20,
        simulated_worker_seconds=sum(r["seconds"] for r in records),
        candidate_decisions=steps * epochs * candidates,
        actor_passes=epochs * candidates,
        holdout_seeds=[r["seed"] for r in hold],
        fit_seeds=[r["seed"] for r in fit],
        estimated_cache_mib=(steps + held) * 1400 / 2**20,
    )
    if estimate:
        return report
    if steps + held > MAX_STEPS:
        raise ValueError("replay cache too large, reduce --window")
    device = torch.device(device)
    if device.type == "cuda":
        if not torch.cuda.is_available() or torch.cuda.mem_get_info(device)[0] < 2**30:
            raise RuntimeError("CUDA unavailable or less than 1 GiB free")
        torch.cuda.reset_peak_memory_stats(device)
    model = _source(source, latest - 1).to(device)
    encoder = deepcopy(model)
    encoder.out = nn.Identity()
    encoder.gru.flatten_parameters()
    cached = [
        (len(pack), _encode(model, encoder, pack, device)) for pack in _packs(fit)
    ]
    _sync(device)
    before = time.perf_counter()
    params, losses = train(model, cached, candidates, epochs, seed)
    _sync(device)
    trained = time.perf_counter()
    # Bring held-out trajectories onto the device only after the weights freeze.
    validation = [
        (len(pack), _encode(model, encoder, pack, device)) for pack in _packs(hold)
    ]
    base, *metrics = evaluate(torch.cat((_initial(model, 1), params)), validation)
    options = [
        dict(
            id=i,
            inverse_temperature=CONFIGS[i][0],
            anchor_kl_coef=CONFIGS[i][1],
            fit_loss=losses[i],
            holdout=m,
        )
        for i, m in enumerate(metrics)
    ]
    chosen = min(range(candidates), key=lambda i: metrics[i]["loss"]) if select else 0
    with torch.no_grad():
        model.out.weight.copy_(params[chosen, :, :-1])
        model.out.bias.copy_(params[chosen, :, -1])
    model.cpu()
    run_dir = Path(destination).resolve() / (
        time.strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:8]
    )
    if run_dir.is_relative_to(root):
        raise ValueError("refusing to write inside live campaign")
    run_dir.mkdir(parents=True, exist_ok=False)
    # Copy, never hard-link, the latest live policy for later independent play.
    for suffix, expected in (
        (".bin", state["latest"]["sha256"]),
        (".pt", state["checkpoint"]),
        (".book", state["latest"]["book"]),
    ):
        output = run_dir / ("latest" + suffix)
        shutil.copyfile(Path(state["latest"]["model"]).with_suffix(suffix), output)
        if digest(output) != expected:
            raise ValueError("snapshot changed during copy")
    path = run_dir / "candidate.bin"
    v2.export(model, path)
    shutil.copyfile(
        Path(source["model"]).with_suffix(".book"), path.with_suffix(".book")
    )
    if digest(path.with_suffix(".book")) != source["book"]:
        raise ValueError("opening book changed")
    torch.save(
        dict(
            format=v2.MODEL_MAGIC,
            model=model.state_dict(),
            algorithm="gpu-replay-awr",
            initial_round=latest - 1,
            selection_round=latest,
            selected=chosen,
        ),
        path.with_suffix(".pt"),
    )
    actor = Path(source["exe"])
    if digest(actor) != source["actor"]:
        raise ValueError("actor changed")
    report.update(
        run_dir=str(run_dir),
        candidate=ice_runner.snapshot(actor, path),
        latest=ice_runner.snapshot(actor, run_dir / "latest.bin"),
        candidates=options,
        selection="held-out training loss" if select else "fixed first readout",
        selected=chosen,
        pre_round_holdout=base,
        improves_proxy=metrics[chosen]["loss"] < base["loss"],
        train_s=trained - before,
        elapsed_s=time.perf_counter() - start,
        decisions_per_second=steps * epochs * candidates / (trained - before),
        peak_mib=torch.cuda.max_memory_allocated(device) / 2**20
        if device.type == "cuda"
        else 0,
        note="Training-only loss proxy. No Arena qualification or promotion.",
    )
    write(run_dir / "summary.json", report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--candidates", type=int, default=3)
    parser.add_argument(
        "--window", type=int, default=6, help="past training rounds before quarantine"
    )
    parser.add_argument("--seed", type=int, default=203723)
    parser.add_argument(
        "--estimate",
        action="store_true",
        help="validate inputs and show budget without fitting",
    )
    parser.add_argument(
        "--select", action="store_true", help="choose on quarantined training loss"
    )
    torch.set_num_threads(1)
    print(json.dumps(run(**vars(parser.parse_args())), allow_nan=False))
