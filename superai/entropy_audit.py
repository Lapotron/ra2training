"""Compare entropy on V1's own Ice training states without starting a match.

The saved entropy averages masked actor contributions across all observations
and PPO epochs. The behavior measurement is before the update. A fixed-state
comparison uses each checkpoint on the identical observations, masks and game
boundaries. These are strategic intents, not evidence that units obeyed an order.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

import decision_credit
import duel
import learner

ROOT = duel.RUNS / "campaign"
HEADS = ("economy", "composition", "objective", "posture")


def load(path):
    return json.loads(path.read_bytes())


def policy(version):
    path = ROOT / f"v{version:04}.pt"
    snapshot = load(path.with_suffix(".json"))["metrics"]
    if snapshot["version"] != version or snapshot["sha256"] != duel.digest(
        path.with_suffix(".bin")
    ):
        raise ValueError("Mismatched training checkpoint")
    model = learner.Policy().eval()
    model.load_state_dict(
        torch.load(path, map_location="cpu", weights_only=True)["model"]
    )
    return model


def training_rows(version):
    data = load(ROOT / f"v{version:04}.json")
    m = data["metrics"]
    if (
        m["version"] != version
        or len(data["games"]) != m["episodes"]
        or m["policy_credit"] != "mechanized-prefix-v1"
    ):
        raise ValueError("Unrecognized training configuration")
    expected = duel.digest(ROOT / f"v{version - 1:04}.bin")
    games = []
    for g in data["games"]:
        out = Path(g["out"]).resolve()
        if (
            out.parent != ROOT / "games"
            or not out.name.startswith(f"{version:04}-")
            or g["policy"] != expected
            or g["enemy"] != "native-brutal"
            or g["kind"] != "brutal"
            or load(out / "result.json")
            != {k: v for k, v in g.items() if k != "army_progress"}
        ):
            raise ValueError("Unexpected training game")
        record = load(out / "match/results.jsonl")
        if (
            not record["nativeBrutalVerified"]
            or record.get("faults")
            or record.get("timingFault")
            or record["stateHash"] != g["stateHash"]
            or record["seed"] != g["seed"]
            or g["score"] != {"p1": 1, "p2": 0, None: 0.5}[record["winner"]]
        ):
            raise ValueError("Unconfirmed training outcome")
        ep = duel.read_steps(out / "steps.dat", g["score"])
        decision_credit.apply(g, ep)
        games.append((g, ep))
    if (
        sum(len(e["x"]) for _, e in games) != m["steps"]
        or sum(e["policy_active"].sum() for _, e in games) != m["actor_steps"]
    ):
        raise ValueError("Wrong number of active observations")
    return m, games


def infer(model, games, verify=False):
    lengths = [len(e["x"]) for _, e in games]
    x, mask, a = (
        torch.from_numpy(np.concatenate([e[k] for _, e in games]))
        for k in ("x", "mask", "a")
    )
    logits, values = model.packed(x, lengths)
    if verify:
        logp, _ = learner.action_stats(logits, mask, a)
        for key, pred in (("logp", logp), ("value", values)):
            if not np.allclose(
                np.concatenate([e[key] for _, e in games]),
                pred.numpy(),
                atol=0.002,
                rtol=0.0005,
            ):
                raise ValueError(f"Recorded behavior mismatch in {key}")
    logp = logits.double().masked_fill(~mask, -torch.inf).log_softmax(-1)
    prob = logp.exp()
    entropy = -(prob * logp.masked_fill(~mask, 0)).sum(-1)
    ceiling = mask.sum(-1).double().log()
    active = torch.from_numpy(np.concatenate([e["policy_active"] for _, e in games]))
    ice = torch.from_numpy(np.repeat([g["map"] == "ice" for g, _ in games], lengths))
    # Each main battle tank adds 0.1 to x[13]. Measure both
    # the greedy preference and probability, independent of the scripted wave.
    armed = (x[:, 13] > 0.299) & mask[:, 3, 0] & ice & active
    metrics = torch.cat(
        (
            entropy,
            ceiling,
            prob[:, 3],
            prob[:, 3].argmax(-1, keepdim=True).eq(0),
            a[:, 3, None].eq(0),
            armed[:, None],
            active[:, None],
        ),
        dim=1,
    )
    return metrics.numpy()


def report(samples, sampled=False):
    x = samples[samples[:, -1].astype(bool)]
    h, cap = x[:, :4], x[:, 4:8]
    out = dict(
        steps=len(samples),
        active=len(x),
        entropy_nats=float(h.sum() / len(x)),
        legal_max_nats=float(cap.sum() / len(x)),
        legal_fraction=float(h.sum() / cap.sum()),
        heads_nats=dict(zip(HEADS, h.mean(axis=0).tolist(), strict=True)),
    )
    armed = x[x[:, 13].astype(bool)]
    if len(armed):
        out["standard_ice_three_tanks"] = dict(
            observations=len(armed),
            greedy_attacks=int(armed[:, 11].sum()),
            mean_attack_probability=float(armed[:, 8].mean()),
            mean_hold_probability=float(armed[:, 9].mean()),
            mean_defend_probability=float(armed[:, 10].mean()),
        )
        if sampled:
            out["standard_ice_three_tanks"]["sampled_attacks"] = int(armed[:, 12].sum())
    return out


@torch.inference_mode()
def audit(first=31, last=36):
    if not 31 <= first < last <= load(ROOT / "state.json")["version"]:
        raise ValueError("Specify at least two complete gated campaign rounds")
    torch.set_num_threads(1)
    endpoints = {f"v{i:04}": policy(i) for i in (first, last)}
    fixed = {k: [] for k in endpoints}
    rounds, behavior, ice_scores = [], [], []
    for v in range(first, last + 1):
        m, games = training_rows(v)
        x = infer(policy(v - 1), games, verify=True)
        behavior.append(x)
        rounds.append(
            dict(
                version=v,
                dashboard=m["entropy"],
                ppo_nats_per_active=m["entropy"] * m["steps"] / m["actor_steps"],
                behavior=report(x, sampled=True),
            )
        )
        ice = [pair for pair in games if pair[0]["map"] == "ice"]
        ice_scores.extend(g["score"] for g, _ in ice)
        for key, model in endpoints.items():
            fixed[key].append(infer(model, ice))
    return dict(
        rounds=rounds,
        all_behavior=report(np.concatenate(behavior), sampled=True),
        standard_ice=dict(
            wins=ice_scores.count(1),
            draws=ice_scores.count(0.5),
            losses=ice_scores.count(0),
        ),
        matched_standard_ice={k: report(np.concatenate(xs)) for k, xs in fixed.items()},
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--first", type=int, default=31)
    parser.add_argument("--last", type=int, default=36)
    args = parser.parse_args()
    print(json.dumps(audit(args.first, args.last), indent=2, allow_nan=False))
