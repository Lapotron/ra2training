"""Imitate visible, legal 16-frame tactical interventions. Separate from PPO.

Split games/layouts as units. A lesson predicts whether to intervene this tick
when that kind of contact is visible, never the location of a hidden unit.
"""
import argparse
import csv
import hashlib
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from duel import digest, write
from learner import _atomic_file

HEADS = ("spy", "mirage", "drone", "repair_or_isolate", "finish_infested", "capture", "control")
MAGIC = b"RA2MIT01"
EXPORT = b"RA2MIC01"
SEED = 210412


def records(path, frames=None):
    with Path(path).open("rb") as f:
        if f.read(8) != MAGIC:
            raise ValueError("Unexpected micro trace format")
        data = f.read()
    if not data or len(data) % 252:
        raise ValueError("Empty or truncated micro trace")
    a = np.frombuffer(data, "<f4").reshape(-1, 63)
    t = a[:, 0]
    if (not np.isfinite(a).all() or t[0] < 0 or (np.diff(t) <= 0).any() or (t % 16).any()
            or frames is not None and t[-1] >= frames
            or a[:,1:49].min() < 0 or a[:,1:49].max() > 1
            or not np.isin(a[:,49:], (0,1)).all()
            or (a[:,56:] > a[:,49:56]).any()):
        raise ValueError("Invalid observation, frame, or teacher action")
    return a


def split_group(group):
    # Do not split a repeated sighting into train and validation examples.
    return int.from_bytes(hashlib.sha256(group.encode("utf-8")).digest()[:4], "little") % 5 == 0


def scenarios(root):
    data = records(root/"micro.dat")
    with (root/"cases.csv").open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    if len(rows) != len(data) or any(int(r["row"])!=i or int(r["frame"])!=data[i,0]
                                     or not r["group"] for i,r in enumerate(rows)):
        raise ValueError("Scenario metadata does not match teacher trace")
    test = np.array([split_group("layout/"+r["group"]) for r in rows])
    if not test.any() or test.all():
        raise ValueError("Need independent training and validation layouts")
    return data[~test], data[test]


def network():
    return nn.Sequential(nn.Linear(48,32), nn.ReLU(), nn.Linear(32,len(HEADS)))


def export(model, path, enabled):
    if len(enabled) != len(HEADS):
        raise ValueError("Expected one switch per skill")
    with _atomic_file(path) as f:
        f.write(EXPORT)
        for name, param in model.named_parameters():
            a = param.detach().cpu().numpy().astype("<f4",copy=True)
            if not np.isfinite(a).all():
                raise ValueError("Invalid micro policy")
            if name.startswith("2."):
                a[~np.array(enabled,dtype=bool)] = -1000 if name.endswith("bias") else 0
            f.write(a.tobytes())


def balanced_weights(obs, y):
    """Each observed class has equal total weight within a skill.

    Excluded absent threats cannot drown out this rare-event decision.
    """
    pos = (obs*y).sum(0)
    neg = (obs*(1-y)).sum(0)
    return (obs * (y / pos.clamp_min(1) + (1-y) / neg.clamp_min(1))
            * ((pos > 0) & (neg > 0)) / (2*len(HEADS)))


def scores(pred, data, group_ids):
    result = {}
    for i,k in enumerate(HEADS):
        visible = data[:,49+i].astype(bool)
        actual = data[:,56+i].astype(bool) & visible
        chosen = (pred[:,i]>=0) & visible
        ok = int(np.count_nonzero(actual & chosen))
        yes = int(actual.sum())
        no = int(visible.sum())-yes
        fp = int(chosen.sum())-ok
        result[k] = dict(positives=yes, negatives=no, true_positives=ok, false_positives=fp,
                         positive_groups=len(set(group_ids[actual])),
                         precision=ok/max(1,ok+fp), recall=ok/max(1,yes),
                         f1=2*ok/max(1,yes+ok+fp), always_act_f1=2*yes/max(1,2*yes+no))
    return result


def qualified(train, val):
    # This authorizes only the relative scheduling of legal, scripted guards.
    # Predicted damage, forced fire and targeting remain subject to their rules.
    return (train["positives"] >= 30 and train["negatives"] >= 30 and
            train["positive_groups"] >= 3 and val["positive_groups"] >= 3 and
            min(val["positives"],val["negatives"]) >= 20 and val["precision"] >= .85 and
            val["recall"] >= .65 and val["f1"] > val["always_act_f1"] + .05)


def fit(root, matches, prefix, device="cuda", steps=600):
    """Train from fresh deterministic initialization on the cumulative corpus.

    matches holds (scenario seed, file, digest, frame count) for verified
    games, one immutable record per seed. Reseeding the tactical module does
    not change PPO sampling or the learner's shuffle generator.
    """
    if steps < 1:
        raise ValueError("Expected at least one gradient step")
    synthetic, validation = scenarios(root)
    seen = set()
    groups = [[], []]
    for seed, path, sha, frames in matches:
        if seed in seen or digest(path) != sha:
            raise ValueError("Duplicate game or modified demonstration")
        seen.add(seed)
        key = f"ice/{seed}"
        groups[int(split_group(key))].append((key,records(path, frames)))
    def pack(group):
        if not group:
            return np.zeros((0,63),np.float32), np.array([],dtype=str)
        return (np.concatenate([a for _,a in group]),
                np.concatenate([np.repeat(key,len(a)) for key,a in group]))
    train, train_ids = pack(groups[0])
    real_test, test_ids = pack(groups[1])
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(SEED)
        model = network().to(device)
    opt = torch.optim.AdamW(model.parameters(),lr=.009,weight_decay=.001)
    a = torch.from_numpy(np.concatenate([synthetic,train])).to(device)
    x = a[:,1:49].contiguous()
    y = a[:,56:].contiguous()
    n = len(synthetic)
    w_s = balanced_weights(a[:n,49:56], y[:n])
    # Real games often contain ONLY negatives for a threat, e.g. a visible
    # engineer across the river. Keep those hard negatives even if the
    # correct close interception has only been seen in the demonstration set.
    obs = a[n:,49:56]
    pos, neg = y[n:].sum(0), (obs-y[n:]).sum(0)
    positive_mix = .85*pos/(pos+24)
    negative_mix = .85*neg/(neg+64)
    real = (y[n:]*positive_mix/pos.clamp_min(1)
            + (obs-y[n:])*negative_mix/neg.clamp_min(1)) / (2*len(HEADS))
    mix = torch.where(y[:n].bool(), positive_mix, negative_mix)
    weights = torch.cat([w_s*(1-mix),real])
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        loss = (F.binary_cross_entropy_with_logits(model(x), y, reduction="none")*weights).sum()
        loss.backward()
        opt.step()
    model.eval()
    @torch.no_grad()
    def evaluate(d, ids):
        pred = model(torch.from_numpy(d[:,1:49].copy()).to(device)).cpu().numpy()
        return scores(pred,d,ids)
    simulated = evaluate(validation, np.arange(len(validation)))
    for info in simulated.values():
        info.pop("positive_groups")
    learned = evaluate(train, train_ids)
    tested = evaluate(real_test, test_ids)
    approved = [i not in (3,4) and qualified(learned[k],tested[k]) for i,k in enumerate(HEADS)]
    raw, safe, pt, report = [prefix.with_suffix(".micro."+ext) for ext in ("bin","safe","pt","json")]
    export(model,raw,[True]*len(HEADS))
    export(model,safe,approved)
    with _atomic_file(pt) as f:
        torch.save(dict(format=EXPORT, model=model.state_dict(), heads=HEADS, steps=steps,
                        enabled=approved, seed=SEED), f)
    results = dict(layout_train=n, layout_validation=len(validation), training_games=len(groups[0]),
                   validation_games=len(groups[1]), training_rows=len(train), validation_rows=len(real_test),
                   examples=digest(root/"micro.dat"), grouped_by=digest(root/"cases.csv"),
                   synthetic_validation=simulated, real_train=learned, real_validation=tested,
                   validation_seeds=[key for key,_ in groups[1]], train_seeds=[key for key,_ in groups[0]],
                   raw_sha256=digest(raw), safe_sha256=digest(safe), checkpoint_sha256=digest(pt),
                   enabled=[k for k,v in zip(HEADS,approved) if v], loss=float(loss.detach()),
                   steps=steps,parameters=sum(p.numel() for p in model.parameters()))
    write(report,results)
    return results


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("scenarios",type=Path)
    p.add_argument("prefix",type=Path)
    a=p.parse_args()
    torch.set_num_threads(1)
    result=fit(a.scenarios,[],a.prefix)
    for name, stat in result["synthetic_validation"].items():
        print(name,stat)
