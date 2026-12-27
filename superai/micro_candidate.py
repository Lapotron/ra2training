"""Offline, real-game tactical imitation. No campaign updates or promotion.

    python -B micro_candidate.py <new-output-directory> --version 3

Fit one ridge logistic model per supported head at the observed class rate.
Choose margins from leave-one-training-game-out predictions. The frozen
Rapid validation games take no part in the fit or in threshold selection.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

import micro_learning as ml
from duel import digest, write


def corpus(root, version):
    """Replay RapidIce.teach's game selection using committed receipts."""
    import rapid8
    root = Path(root).resolve()
    state = json.loads((root/"state.json").read_text())
    if not 1 <= version <= state["version"]:
        raise ValueError("Expected a committed version")
    cfg = state["settings"]
    trial = Path(cfg["corpus"])
    if digest(trial/"summary.json") != cfg["corpus_sha"]:
        raise ValueError("Changed historical corpus")
    games = rapid8.corpus_from_trial(trial)
    for i in range(1, version+1):
        batch = json.loads((root/f"v{i:04d}.json").read_text())
        if batch["metrics"] != state["history"][i-1]:
            raise ValueError("Uncommitted batch")
        for row in batch["games"]:
            if not row["verified"] or row["micro_student"]:
                continue
            folder = Path(row["out"]).resolve()
            if (folder.parent != root/"games" or not folder.name.startswith(f"{i:04d}-")
                    or digest(folder/"verify.log") != row["telemetry"]["verification"]):
                raise ValueError("Unbound verification")
            games.append((row["seed"], folder/"micro.dat", row["telemetry"]["demonstration"],
                          row["frames_played"]))
    report = json.loads((root/f"v{version:04d}.micro.json").read_text())
    pt = root/f"v{version:04d}.micro.pt"
    if not digest(pt) == report["checkpoint_sha256"] == batch["metrics"]["micro_checkpoint_sha256"]:
        raise ValueError("Changed baseline")
    return games, report, pt


def partition(games, report):
    grouped = [{}, {}]
    for seed, path, sha, frames in games:
        key = f"ice/{seed}"
        part = grouped[int(ml.split_group(key))]
        if key in part or digest(path) != sha:
            raise ValueError("Duplicate or changed game")
        part[key] = ml.records(path, frames)
    result = []
    for table, split, key in zip(grouped, ("train", "validation"), ("training_rows", "validation_rows")):
        if (not table or list(table) != report[split+"_seeds"]
                or sum(map(len, table.values())) != report[key]):
            raise ValueError("Inconsistent frozen split")
        result.append((np.concatenate(list(table.values())),
                       np.concatenate([np.repeat(key, len(a)) for key, a in table.items()])))
    return result


def design(x, head):
    """Local inputs plus smooth one-cell transitions around common ranges.

    No absolute map data, global credits or unrelated threats. The range
    functions are features, never permission to issue a command.
    """
    z = x[:, 6+6*head:12+6*head].astype(np.float64)
    cuts = []
    if head in (0, 1, 2, 5, 6):
        reach = (4, 7, 5, 0, 0, 5, 5)[head]
        cuts = [(2, 8), (3, reach)]
    features = [np.ones(len(z)), *z.T]
    for col, cells in cuts:
        features.append(np.clip(cells+.5-16*z[:, col], 0., 1.))
    return np.column_stack(features), cuts


def ridge(x, y, groups):
    """Damped Newton solve, with less weight on prolonged sightings."""
    _, idx, n = np.unique(groups, return_inverse=True, return_counts=True)
    weight = np.sqrt(np.median(n)/n[idx]).clip(.25, 2.)
    weight /= weight.mean()
    penalty = np.full(x.shape[1], 1.25)
    penalty[0] = .01
    beta = np.zeros(x.shape[1])
    pos = weight @ y
    beta[0] = np.log((pos+.5)/(weight.sum()-pos+.5))
    for _ in range(32):
        p = 1/(1+np.exp(-(x@beta).clip(-36, 36)))
        grad = x.T@(weight*(p-y)) + penalty*beta
        hess = x.T@((weight*p*(1-p))[:, None]*x) + np.diag(penalty)
        update = np.linalg.solve(hess, grad)
        beta -= update/max(1., np.max(np.abs(update))/2)
        if np.max(np.abs(update)) < 1e-7:
            break
    return beta


def margin(logits, y):
    """Conservative F0.75 cutoff with ties kept together."""
    order = np.argsort(-logits, kind="stable")
    s = logits[order]
    ends = np.r_[s[:-1] != s[1:], True]
    tp = np.cumsum(y[order])
    score = tp/(np.arange(1, len(s)+1)+.75**2*y.sum())
    i = np.argmax(np.where(ends, score, -1))
    return float((s[i]+s[i+1])*.5 if i+1 < len(s) else s[i]-.0001)


def fit(train, ids):
    if len(train) != len(ids) or train.ndim != 2 or train.shape[1] != 63:
        raise ValueError("Expected aligned micro records and game IDs")
    # Compile the local linear part into an always-active ReLU. Each
    # clipped proximity term needs two more ReLUs. Five enemy heads and
    # two friendly heads fit in 27 of the existing 32 hidden units.
    w1 = np.zeros((32, 48))
    b1 = np.zeros(32)
    w2 = np.zeros((7, 32))
    b2 = np.full(7, -1000.)
    cursor, calibration = 0, {}
    for h, name in enumerate(ml.HEADS):
        observed = train[:, 49+h].astype(bool)
        y = train[observed, 56+h].astype(float)
        groups = ids[observed]
        support = len(set(groups[y > 0]))
        if min(y.sum(), len(y)-y.sum()) < 30 or support < 3:
            calibration[name] = dict(fitted=False, positive_games=support)
            continue
        x, cuts = design(train[observed, 1:49], h)
        held = np.empty_like(y)
        for game in np.unique(groups):
            keep = groups != game
            held[~keep] = x[~keep] @ ridge(x[keep], y[keep], groups[keep])
        cutoff = margin(held, y)
        coeff = ridge(x, y, groups)
        b1[cursor] = 1-np.minimum(coeff[1:7], 0).sum()
        w1[cursor, 6+6*h:12+6*h] = coeff[1:7]
        b2[h] = coeff[0]-cutoff-b1[cursor]
        w2[h, cursor] = 1.
        cursor += 1
        for (col, distance), value in zip(cuts, coeff[7:], strict=True):
            b1[cursor:cursor+2] = [distance+.5, distance-.5]
            w1[cursor:cursor+2, 6+6*h+col] = -16
            w2[h, cursor:cursor+2] = [value, -value]
            cursor += 2
        calibration[name] = dict(fitted=True, positive_games=support, threshold=cutoff,
                                 oof_tp=int(((held >= cutoff) & (y > 0)).sum()),
                                 oof_fp=int(((held >= cutoff) & (y == 0)).sum()))
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        net = ml.network().eval()
        for p, array in zip(net.parameters(), (w1, b1, w2, b2), strict=True):
            p.copy_(torch.from_numpy(array))
    return net, calibration


@torch.no_grad()
def evaluate(net, part):
    records, ids = part
    pred = net(torch.from_numpy(records[:, 1:49].copy())).numpy()
    return ml.scores(pred, records, ids)


def compare(root, version, out):
    games, original, pt = corpus(root, version)
    train, test = partition(games, original)
    candidate, details = fit(*train)
    base = ml.network().eval()
    base.load_state_dict(torch.load(pt, weights_only=True, map_location="cpu")["model"])
    prior = evaluate(base, test)
    if prior != original["real_validation"]:
        raise ValueError("Baseline validation does not reproduce")
    tested = evaluate(candidate, test)
    learned = evaluate(candidate, train)
    out.mkdir(parents=True, exist_ok=False)
    raw = out/"candidate.micro.bin"
    safe = out/"candidate.micro.safe"
    ml.export(candidate, raw, [details[k]["fitted"] for k in ml.HEADS])
    ml.export(candidate, safe, [False]*7)
    report = dict(version=version, enabled=[], synthetic_rows=0, training_games=len(set(train[1])),
                  validation_games=len(set(test[1])), calibration=details, real_train=learned,
                  train_seeds=original["train_seeds"], validation_seeds=original["validation_seeds"],
                  real_validation=tested, baseline=prior, baseline_sha256=digest(pt),
                  trace_sha256={str(seed): sha for seed, _, sha, _ in games},
                  raw_sha256=digest(raw), safe_sha256=digest(safe))
    write(out/"candidate.micro.json", report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--version", type=int, default=3)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent/"runs"/"ice-rapid")
    args = parser.parse_args()
    torch.set_num_threads(1)
    summary = compare(args.root, args.version, args.out)
    for head in ml.HEADS:
        print(head, summary["real_validation"][head])
