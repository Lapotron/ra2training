"""Compare committed 8M policies on two fixed Iraq-on-Ice histories.

    python -B anchor_check.py --candidate runs/ice-selfplay/v0003.bin
    python -B -m unittest test_anchor_check

history() returns only x, mask and head_active arrays for each game. The
historical influence bit selects a diagnostic slice after inference. It is
never an input to a policy. The two training wins give narrow coverage and
no label for which decision was good. This is not a win-rate evaluation.
"""

import argparse
from hashlib import sha256
import io
import json
from pathlib import Path
import re
from time import perf_counter

import numpy as np
import torch

import difficulty_probe
import duel
import league_pilot
import learner
import wide_policy

REFERENCE = duel.RUNS/"ice-rapid/v0003.pt"
CANDIDATE = duel.RUNS/"ice-selfplay/v0003.bin"
HEADS = ("economy", "composition", "objective", "posture")
WIDTH = 1536
# Freeze selection and the per-game steps/influence receipts, independently
# of future collection, self-play outcomes or changes to the active campaign.
SOURCES = (
    ("ice-battle", "b94d0ae39a8d69f0b05a59b4620e5a93a4c99863d8987b66d3babb0930ca00d6"),
    ("ice-rapid",  "510923c17c60229729345215cef0cceaec4e048cd6c2745fba1dcb121e69fe6a"),
)


def _read(path, expected=None):
    raw = path.read_bytes()
    if expected is not None and sha256(raw).hexdigest() != expected:
        raise ValueError(f"Changed file: {path}")
    return json.loads(raw)


def _episode(folder, row):
    """Check the original receipt and bindings without executing a replay."""
    raw = _read(folder/"match/results.jsonl")
    cfg = _read(folder/"duel.json")
    if (row["verified"] is not True or row["score"] != 1 or row["status"] != "finished"
            or row["kind"] != "brutal" or row["enemy"] != "native-brutal" or row["map"] != "ice"
            or _read(folder/"result.json") != {k:v for k,v in row.items() if k != "army_progress"}
            or raw["seed"] != row["seed"] or raw["stateHash"] != row["stateHash"]
            or raw["gameTimeFrames"] != row["frames_played"]
            or raw["bots"] != {"p1":"Learner","p2":"native-brutal"}
            or cfg["map"] != "XMP32S8.MAP" or cfg["shroud"] is not True
            or cfg["lineup"][0]["side"] != 6 or cfg["lineup"][1]["side"] != row["enemy_side"]
            or cfg["seed"] != row["seed"] or cfg["maxFrames"] != row["frame_limit"]
            or difficulty_probe.check_adjudication(raw, "brutal", row["frame_limit"]) != 1):
        raise ValueError(f"Unverified native Brutal history: {folder}")
    difficulty_probe.check_log((folder/"verify.log").read_text(encoding="utf-8"), raw)
    frames = row["frames_played"]

    steps, sidecar = folder/"steps.dat", folder/"influence.csv"
    # read_steps validates every raw float, binary support and chosen action.
    # Use a neutral terminal value and discard every behavior-policy field.
    ep = duel.read_steps(steps, .5)
    active = league_pilot.read_influence(sidecar, ep, frames)
    if (duel.digest(steps) != row["telemetry"]["steps"]
            or duel.digest(sidecar) != row["telemetry"]["influence"]
            or active.sum(0).tolist() != row["head_counts"]
            or int(active.any(1).sum()) != row["actor_steps"]):
        raise ValueError(f"Changed historical traces: {folder}")
    return dict(x=ep["x"].copy(), mask=ep["mask"].copy(), head_active=active)


def history():
    """Two fresh, validated NumPy episodes, Battle then Rapid. No PPO data."""
    episodes = []
    for run, checksum in SOURCES:
        root = duel.RUNS/run
        snapshot = _read(root/"v0003.json", checksum)
        wins = [r for r in snapshot["games"] if r["score"] == 1 and r["kind"] == "brutal"]
        if len(wins) != 1:
            raise ValueError("Unexpected historical coverage")
        row = wins[0]
        episodes.append(_episode(root/"games"/Path(row["out"]).name, row))
    return episodes


def _network(path):
    """Load CPU parameters only, and bind their actor bytes to the committed version."""
    path = Path(path)
    if path.suffix not in (".pt", ".bin") or not re.fullmatch(r"v\d{4}", path.stem):
        raise ValueError("Expected a committed vNNNN.bin or vNNNN.pt")
    version = int(path.stem[1:])
    state = _read(path.parent/"state.json")
    meta = _read(path.with_suffix(".json"))["metrics"]
    if (not 1 <= version <= state["version"] or meta["version"] != version or
            state["history"][version-1] != meta or meta["hidden"] != WIDTH):
        raise ValueError("Uncommitted or incompatible comparison model")
    payload = path.read_bytes()
    checksum = sha256(payload).hexdigest()
    # Earlier journals retain only the SHA of the exported FP32 parameters.
    # Validate that SHA even when reading an older optimizer checkpoint.
    magic = wide_policy.HEADERS[WIDTH]
    with torch.random.fork_rng(devices=[]), torch.device("cpu"):
        model = wide_policy.widened(learner.Policy(), WIDTH, seed=0).eval()
    tensors = tuple(learner.Policy.actor_parameters(model))
    if path.suffix == ".bin":
        if (checksum != meta["sha256"] or payload[:8] != magic or
                len(payload) != 8+4*sum(p.numel() for p in tensors)):
            raise ValueError("Bad actor hash, header or length")
        values = torch.from_numpy(np.frombuffer(payload, "<f4", offset=8).copy())
        with torch.no_grad():
            for p, block in zip(tensors, values.split([p.numel() for p in tensors])):
                p.copy_(block.view_as(p))
    else:
        if version == state["version"] and checksum != state["checkpoint_sha256"]:
            raise ValueError("Bad learner checkpoint hash")
        saved = torch.load(io.BytesIO(payload), map_location="cpu", weights_only=True)
        if saved["format"] != magic:
            raise ValueError("Bad learner checkpoint format")
        model.load_state_dict(saved["model"], strict=True)
    h = sha256(magic)
    for p in tensors:
        block = p.detach().numpy().astype("<f4", copy=False)
        if not np.isfinite(block).all():
            raise ValueError("Nonfinite actor parameters")
        h.update(block)
    if h.hexdigest() != meta["sha256"]:
        raise ValueError("Actor parameters and checkpoint differ")
    return model.requires_grad_(False), meta["sha256"]


@torch.inference_mode()
def _predict(model, episodes):
    # Each call begins at zero. Keep every observation, even the ones where
    # no head changed an order. Each model advances its own causal GRU.
    outputs = []
    for ep in episodes:
        x = ep["x"]
        if x.ndim != 2 or x.shape[1] != learner.FEATURES or not len(x) or not np.isfinite(x).all():
            raise ValueError("Invalid policy history")
        logits, _, _ = model(torch.from_numpy(x).unsqueeze(0))
        outputs.append(logits[0])
    return torch.cat(outputs)


def drift(reference, candidate, mask, active):
    """Mean forward KL in nats and masked argmax agreement per influential head."""
    if (reference.shape != candidate.shape or reference.shape != mask.shape or
            reference.ndim != 3 or reference.shape[1:] != (4, 3) or
            active.shape != mask.shape[:2] or active.dtype != torch.bool or mask.dtype != torch.bool or
            not mask.any(-1).all() or (active & (mask.sum(-1)<2)).any() or
            not torch.isfinite(reference).all() or not torch.isfinite(candidate).all()):
        raise ValueError("Invalid logits, legal support or activity")
    lp, lq = [v.double().masked_fill(~mask, -torch.inf).log_softmax(-1)
              for v in (reference, candidate)]
    # Mask before subtracting so illegal entries never contribute inf-inf.
    kl = (lp.exp()*(lp.masked_fill(~mask, 0)-lq.masked_fill(~mask, 0))).sum(-1).clamp_min(0)
    same = lp.argmax(-1) == lq.argmax(-1)
    if not torch.isfinite(kl).all():
        raise ValueError("Nonfinite KL")

    def stats(eligible):
        n = int(eligible.sum())
        matches = int(same[eligible].sum())
        return dict(count=n, matches=matches, agreement=matches/n if n else None,
                    kl_nats=float(kl[eligible].mean()) if n else None)

    columns = torch.eye(4, dtype=torch.bool, device=mask.device)
    return dict(decisions=len(mask), active_decisions=int(active.any(1).sum()),
                overall=stats(active), heads={name:stats(active & col) for name,col in zip(HEADS,columns)})


def compare(candidate=CANDIDATE, reference=REFERENCE):
    """Run a retrospective CPU check. Positive KL measures drift, not quality."""
    started = perf_counter()
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        episodes = history()
        def evaluate(path):
            policy, digest = _network(path)
            return _predict(policy, episodes), digest
        old, source = evaluate(reference)
        new, target = evaluate(candidate)
        mask, active = [torch.from_numpy(np.concatenate([ep[k] for ep in episodes]))
                        for k in ("mask","head_active")]
        return dict(reference_sha256=source, candidate_sha256=target,
                    metric="KL(reference || candidate) on historically active legal heads",
                    sources=[f"{name}/v0003.json" for name, _ in SOURCES],
                    games=len(episodes), game_decisions=[len(ep["x"]) for ep in episodes],
                    seconds=round(perf_counter()-started, 3), **drift(old, new, mask, active))
    finally:
        torch.set_num_threads(threads)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate", type=Path, default=CANDIDATE)
    parser.add_argument("--reference", type=Path, default=REFERENCE)
    args = parser.parse_args()
    torch.set_num_interop_threads(1)
    print(json.dumps(compare(args.candidate, args.reference), allow_nan=False, indent=2))
