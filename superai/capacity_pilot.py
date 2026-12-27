"""Compare recurrent widths on verified Ice trajectories. Never touch the campaign."""
from pathlib import Path
import time
import uuid

import numpy as np
import torch

import arena
import benchmark
from duel import RUNS, digest, read_steps, write
import league_pilot as pilot
import learner
import wide_policy

WIDTHS = (256, 512, 768, 1536)
SEEDS = (3101, 3102, 3103)
LEAGUE = RUNS / "league-pilot/v87-column"
ECONOMY = RUNS / "economy/0a0364958a"
HOLDOUT = RUNS / "economy/50e29b4746"


def read_cohort(root, parent):
    """Only sample the original policy. Teacher overrides and student rows are excluded."""
    plan = pilot.load(root / "plan.json")
    league = root == LEAGUE
    if (plan["version"] != 87 or plan["limit"] not in arena.RECORDED_LIMITS or
            any(plan["files"][str(p)] != digest(p) for p in
                (parent, parent.with_suffix(".pt"), parent.with_suffix(".book")))):
        raise ValueError("Wrong behavior checkpoint or rules")
    games = plan["games" if league else "fixtures"]
    # The holdout consists of every frozen base fixture. The parallel teacher
    # and student games need not have finished. Do not consume their results.
    if league:
        rows = pilot.load(root / "result.json")["rows"]
    else:
        rows = [pilot.load(root / f"{g['seed']}-base/receipt.json") for g in games]
        if any(r["mode"] != "base" for r in rows):
            raise ValueError("Cannot use teacher or student rollouts")
    if len(rows) != 8 or len(games) != len(rows):
        raise ValueError("Incomplete comparison")
    for g, r in zip(games, rows, strict=True):
        seed = g["seed"]
        folder = root / (f"{g['index']:02}-{seed}" if league else f"{seed}-base")
        data = folder / "steps.dat"
        config = pilot.load(folder / "duel.json")
        raw = arena._results(folder)
        actor = config["bots"]["Learner"]
        args = actor["args"]
        seat = r["seat"] if league else "p1"
        frames = r["frames_played"] if league else r["frames"]
        state = r["stateHash"] if league else r["hash"]
        outcome = .5 if raw["winner"] is None else float(raw["winner"] == seat)
        if (not r["verified"] or pilot.load(folder / "receipt.json") != r
                or g["map"] != "ice" or config["map"] != arena.MAPS["ice"][0]
                or config["seed"] != seed or raw["seed"] != seed
                or raw["bots"][seat] != "Learner" or raw["gameTimeFrames"] != frames
                or raw["stateHash"] != state or raw["faults"] or raw["timingFault"]
                or raw["status"] not in ("finished", "timeout") or outcome != r["score"]
                or not (folder / "verify.log").read_text().strip().endswith(f" final_tick={frames} hash={state}")
                or args[:3] != ["--model", str(parent), "--sample"]
                or any(a.startswith("--economy-") for a in args)
                or plan["files"][actor["path"]] != digest(Path(actor["path"]))
                or r["trajectory"] != digest(data) or r["evidence"] != benchmark._evidence(folder)
                or not league and r["plan"] != digest(root / "plan.json")):
            raise ValueError(f"Evidence changed in {folder}")
        ep = read_steps(data, outcome)
        if not np.array_equal(np.rint(ep["x"][:, 0]*30000), np.arange(0, frames, 128)):
            raise ValueError("Incomplete decision sequence")
        yield dict(seed=seed, score=outcome, steps=len(ep["x"]), sha256=r["trajectory"]), ep


@torch.inference_mode()
def evaluate(model, episodes, *, check=False):
    """Log likelihood describes fidelity to the parent, never win probability."""
    device = next(model.parameters()).device
    lengths = [len(e["x"]) for e in episodes]
    cols = [torch.from_numpy(np.concatenate([e[k] for e in episodes])).to(device)
            for k in ("x", "mask", "a", "logp", "value")]
    x, mask, actions, logp, value = cols
    targets = torch.from_numpy(np.concatenate([learner.gae(e["reward"], e["value"])[1]
                                               for e in episodes])).to(device)
    with torch.backends.cudnn.flags(enabled=True, allow_tf32=False):
        logits, pred = model.packed(x, lengths)
    chosen, entropy = learner.action_stats(logits, mask, actions)
    if check:
        for old, new in ((logp, chosen), (value, pred)):
            torch.testing.assert_close(old, new, atol=.002, rtol=.0005)
    return dict(steps=sum(lengths), nll=float(-chosen.mean()), entropy=float(entropy.mean()),
                value_mse=float((targets-pred).square().mean()), max_logp_change=float((chosen-logp).abs().max()),
                max_value_change=float((pred-value).abs().max()))


def run():
    torch.set_num_threads(1)
    source = pilot.model(87)
    train = [*read_cohort(LEAGUE, source), *read_cohort(ECONOMY, source)]
    test = list(read_cohort(HOLDOUT, source))
    if len({r["seed"] for r, _ in train+test}) != len(train)+len(test):
        raise ValueError("Overlapping seed")
    root = RUNS / "capacity" / uuid.uuid4().hex[:10]
    root.mkdir(parents=True)
    print(root, flush=True)
    parent = learner.Learner().load(source.with_suffix(".pt"))
    parent.export(root / "parent.bin")
    if digest(root / "parent.bin") != digest(source):
        raise ValueError("Checkpoint differs from behavior model")
    report = dict(parent=digest(source), train=[r for r, _ in train], heldout=[r for r, _ in test],
                  device=str(parent.device), widths=WIDTHS, seeds=SEEDS, match_seed=SEEDS[0],
                  promoted=False, trials=[])
    write(root / "plan.json", report)
    train_eps = [e for _, e in train]
    test_eps = [e for _, e in test]
    for index, seed in enumerate(SEEDS):
        for width in WIDTHS[index:]+WIDTHS[:index]:
            net = learner.Learner(device=parent.device, seed=seed)
            net.model = wide_policy.widened(parent.model, width, seed)
            net.optimizer = torch.optim.Adam(net.model.parameters(), lr=3e-4, fused=net.accelerated)
            before = evaluate(net.model, test_eps, check=True)
            if net.accelerated:
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
            t = time.perf_counter()
            stats = net.ppo(train_eps, epochs=3, verify=True)
            if net.accelerated:
                torch.cuda.synchronize()
            seconds = time.perf_counter()-t
            after = evaluate(net.model, test_eps)
            if not np.isfinite([*stats.values(), *after.values()]).all():
                raise ValueError("Nonfinite result")
            rec = dict(width=width, seed=seed, parameters=sum(p.numel() for p in net.model.parameters()),
                       before=before, after=after, ppo=stats, seconds=seconds)
            if net.accelerated:
                rec["peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
            if seed == SEEDS[0]:
                path = root / f"w{width}.pt"
                torch.save(dict(width=width, seed=seed, model=net.model.state_dict()), path)
                rec["checkpoint"] = digest(path)
                wide_policy.export_width(net.model, path.with_suffix(".bin"))
                rec["binary"] = digest(path.with_suffix(".bin"))
            print(width, seed, f"{seconds:.3f}s", after, flush=True)
            report["trials"].append(rec)
            write(root / "metrics.json", report)
            del net
    return root


if __name__ == "__main__":
    print(run())
