"""GPU-resident strategy imitation and PPO on reduced, two-sided skirmishes.

No Arena player can load these checkpoints. Report skirmish results separately.
"""

import argparse
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from .bindings import HERE, ROOT, Simulator, digest
from .scenarios import batch, provenance

# Four categorical choices. The padded positions are always illegal.
INDEX = [[0, 1, 2, 3, 4], [5, 6, 7, 14, 14], [8, 9, 10, 14, 14], [11, 12, 13, 14, 14]]
FRAMES = 6144
LENGTH = FRAMES // 128


def features(rows):
    # 46 and 47 (reward and outcome) never go into the policy.
    return rows[..., :32].float().mul_(0.001)


class Player(nn.Module):
    def __init__(self, aligned=False):
        super().__init__()
        self.aligned = aligned
        self.body = nn.Sequential(
            nn.Linear(32, 128), nn.SiLU(), nn.Linear(128, 128), nn.SiLU()
        )
        self.output = nn.Linear(128, 21)
        self.register_buffer("index", torch.tensor(INDEX).flatten())

    def forward(self, rows):
        x = features(rows)
        if self.aligned:
            from .aligned import policy_inputs

            x = policy_inputs(x)
        y = self.output(self.body(x))
        raw = y[..., :20].reshape(*y.shape[:-1], 4, 5)
        mask = F.pad(rows[..., 32:46], (0, 1)).index_select(-1, self.index).view_as(raw)
        if self.aligned:
            from .aligned import action_mask

            mask = action_mask(mask)
        return raw.masked_fill(mask == 0, -1e8), y[..., 20]


def script(rows, style):
    """Stationary teacher pool using only this seat's observed features and legal masks."""

    def val(i):
        return rows[..., i]

    cash, mines, tanks = val(1), val(2), val(3)
    defend = (style == 1) & (tanks < 625) & (val(0) < 500)
    threatened = val(20) > 0
    grow = (mines < 400) & (cash > 290) & ~threatened
    grow |= (style == 2) & (mines < 600) & (tanks >= 375) & (cash > 400)
    heavy = (val(27) > 0) & (cash > 350) & (tanks >= 250) & (style != 0)
    item = torch.where(heavy, 4, 2)
    item = torch.where(grow | (mines == 0), 1, item)
    posture = (~defend & ~threatened).int()
    target = torch.where(threatened, 0, style % 3)
    mine = torch.where(threatened, 2, 1)
    a = torch.stack([item, posture, target, mine], -1).long()
    indices = torch.stack(
        [a[..., 0] + 32, a[..., 1] + 37, a[..., 2] + 40, a[..., 3] + 43], -1
    )
    return (a * rows.gather(-1, indices)).int()


def stats(logits, act):
    lp = logits.log_softmax(-1)
    chosen = lp.gather(-1, act.long().unsqueeze(-1)).squeeze(-1)
    return chosen.sum(-1), -(lp.exp() * lp).sum((-1, -2))


def synced(dev):
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    return time.perf_counter()


def write(path, data):
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False))
    os.replace(tmp, path)


@torch.no_grad()
def collect(sim, worlds, model, imitation):
    n = len(worlds)
    device = worlds.device
    a = torch.zeros(n, 2, 4, dtype=torch.int32, device=device)
    obs = sim.step(worlds, a, 0)
    style = torch.randint(3, (n,), device=device, dtype=torch.int32)
    advice = torch.full_like(style, 2)
    rows, actions, old, V, R, alive = [], [], [], [], [], []
    for _ in range(LENGTH):
        ego = obs[:, 0]
        logits, value = model(ego)
        if imitation:
            act = script(ego, advice)
        else:
            # Gumbel-max avoids categorical validation or a per-step host sync.
            act = (
                (logits - torch.empty_like(logits).exponential_().log_())
                .argmax(-1)
                .int()
            )
        opp = script(obs[:, 1], style)
        lp, _ = stats(logits, act)
        rows.append(ego)
        actions.append(act)
        old.append(lp)
        V.append(value)
        alive.append(ego[:, 47] == 0)
        obs = sim.step(worlds, torch.stack((act, opp), 1))
        R.append(obs[:, 0, 46].float() * 0.001)

    v, valid, r = map(torch.stack, (V, alive, R))
    # Boundaries are absorbing. No returns or gradients cross an episode.
    next_val, tail = torch.zeros_like(v[0]), torch.zeros_like(v[0])
    gae = torch.empty_like(v)
    for t in reversed(range(LENGTH)):
        tail = (r[t] + 0.997 * next_val - v[t] + 0.997 * 0.95 * tail) * valid[t]
        gae[t] = tail
        next_val = v[t] * valid[t]
    returns = gae + v
    count = valid.sum().clamp_min(1)
    mean = gae.sum() / count
    scale = (((gae - mean).square() * valid).sum() / count + 1e-6).sqrt()
    data = (
        torch.stack(rows),
        torch.stack(actions),
        torch.stack(old),
        (gae - mean) / scale,
        returns,
        valid,
    )
    return [x.flatten(0, 1) for x in data], worlds[:, 1].clone()


def update(model, optimizer, data, bc, epochs):
    device = data[0].device
    n = len(data[0])
    accum = torch.zeros(4, device=device)
    for _ in range(epochs):
        # Minibatches include padding with zero loss. No dynamic device->CPU
        # compaction and no value bootstrapping after victory.
        ids = torch.randperm(n, device=device)
        for idx in ids.split(16384):
            row, a, old, adv, target, valid = [x.index_select(0, idx) for x in data]
            logits, value = model(row)
            logp, entropy = stats(logits, a)
            if bc:
                pi = -logp
            else:
                ratio = (logp - old).exp()
                pi = -torch.minimum(ratio * adv, ratio.clamp(0.8, 1.2) * adv)
            value_loss = 0.5 * (value - target).square()
            loss = (
                (pi + value_loss - 0.006 * entropy) * valid
            ).sum() / valid.sum().clamp_min(1)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 0.6)
            optimizer.step()
            accum += torch.stack(
                [
                    (pi * valid).sum(),
                    (value_loss.detach() * valid).sum(),
                    (entropy * valid).sum(),
                    valid.sum(),
                ]
            ).detach()
    return accum


def swapped(state):
    other = state.clone()
    other[:, 4:292] = state[:, 4:292].view(-1, 2, 144).flip(1).flatten(1)
    other[:, 340] = 2 * (state[:, 340] & 1) + (state[:, 340] >> 1)
    other[:, 2] ^= 1
    return other


@torch.no_grad()
def evaluate(sim, source, models):
    # Same starts for every model, mirrored seats, no parameter updates.
    source = torch.cat((source, swapped(source)))
    style = (
        torch.arange(len(source) // 2, dtype=torch.int32, device=sim.device)
        .remainder(3)
        .repeat(2)
    )
    outputs = {}
    for label, model in models.items():
        state = sim.prepare(source)
        obs = sim.step(
            state,
            torch.zeros(len(state), 2, 4, dtype=torch.int32, device=sim.device),
            0,
        )
        for _ in range(LENGTH):
            if model is None:
                ego = script(obs[:, 0], torch.full_like(style, 2))
            else:
                ego = model(obs[:, 0])[0].argmax(-1).int()
            opp = script(obs[:, 1], style)
            obs = sim.step(state, torch.stack([ego, opp], dim=1))
        result = state[:, 1].cpu()
        if (result == 0).any():
            raise ValueError("Unfinished evaluation")
        outputs[label] = result
    summary = {}
    base = outputs["teacher"]
    score = lambda r: (r == 1).float() + 0.5 * (r == 3)
    for label, result in outputs.items():
        diff = (score(result) - score(base)).reshape(2, -1).mean(0)
        summary[label] = dict(
            wins=int((result == 1).sum()),
            draws=int((result == 3).sum()),
            losses=int((result == 2).sum()),
            mean_score=score(result).mean().item(),
            paired_delta_vs_teacher=diff.mean().item(),
            paired_standard_error=diff.std().item() / len(diff) ** 0.5,
        )
    return summary


def sources(fused=False):
    files = {
        p: digest(HERE / p)
        for p in ("learn.py", "bindings.py", "scenarios.py", "graphs.py", "aligned.py")
    }
    if fused:
        from . import learner_build

        files.update(learner_build.sources())
        files["fused.py"] = digest(HERE / "fused.py")
    return files


def compatible(record):
    """Earlier pilots used the same network and unchanged simulator and scenarios."""
    current = sources()
    prior_graphs = "e378794ec610b5a5e00e0ddb1f9ff4521c93cfdad9ebe1e86da3b4af857b7f80"
    return (
        record == current
        or record == sources(True)
        or record
        == {
            **current,
            "learn.py": "b075c403a7e3edf8650a20537cbe97961600f1b3ae59e2513e61577c9e075645",
            "graphs.py": prior_graphs,
        }
        or record
        == {
            "learn.py": "89e39dd92746d743c4394c470d80617948a9b580adb5a28d7274ca3609a67631",
            "graphs.py": prior_graphs,
            "bindings.py": current["bindings.py"],
            "scenarios.py": current["scenarios.py"],
        }
        or record
        == {
            "learn.py": "319b6fb67e7d126849591760ea11d29b640458d8814b1f6a205f4ed100429ee0",
            "bindings.py": current["bindings.py"],
            "scenarios.py": current["scenarios.py"],
        }
    )


def start_batch(n, seed, split, aligned):
    source = batch(n, seed, split, FRAMES)
    if aligned:
        from .aligned import worlds

        source = worlds(source)
    return source


def batches(args, first, sim, prefetch):
    """Generate one independent CPU batch ahead while CUDA runs the current round.

    Only the caller touches CUDA. Each round has its own NumPy generator, so
    a stop or resume can discard the pending batch without advancing any RNG.
    """
    end = args.bc + args.rounds

    def make(i):
        return start_batch(args.worlds, args.seed + 13 * i, "train", args.aligned)

    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="scenarios") as worker:
        future = None
        for i in range(first, end):
            t = synced(sim.device)
            source = make(i) if future is None else future.result()
            if prefetch and i + 1 < end:
                future = worker.submit(make, i + 1)
            yield i, t, sim.prepare(source)


def main(args):
    if args.fused and args.device != "cuda":
        raise ValueError("--fused requires --device cuda")
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    sim = Simulator(args.device)
    sim.check_rules()
    dev = sim.device
    use_graphs = dev.type == "cuda" and not args.eager
    prefetch = dev.type == "cuda" and not args.serial
    model = Player(args.aligned).to(dev)
    kernels = None
    if args.fused:
        from .fused import Kernels

        kernels = Kernels(sim, model)
    optimizer = torch.optim.Adam(
        model.parameters(), lr=0.00075, fused=dev.type == "cuda"
    )
    banks = [provenance(name) for name in ("train", "ice", "test")]
    if sum(x["games"] for x in banks) != len(set(k for b in banks for k in b["seeds"])):
        raise ValueError("Overlapping scenario sources")
    config = dict(
        seed=args.seed,
        worlds=args.worlds,
        bc=args.bc,
        rounds=args.rounds,
        epochs=args.epochs,
        frames=FRAMES,
        evaluate=args.eval,
        device=str(dev),
        graphs=use_graphs,
        prefetch=prefetch,
        aligned=args.aligned,
        build=sim.build,
        source=sources(args.fused),
        banks=banks,
    )
    if kernels is not None:
        config.update(fused=True, learner_build=kernels.build)
    root = (
        ROOT / "runs/gpu-sim" / f"pilot-{time.time_ns()}"
        if not args.resume
        else args.resume.resolve(strict=True)
    )
    root.mkdir(parents=True, exist_ok=bool(args.resume))
    print(root, dev, flush=True)
    if args.resume:
        if (
            json.loads((root / "config.json").read_bytes()) != config
            or (root / "evaluation.json").exists()
        ):
            raise ValueError("Different or already scored run")
        state = torch.load(root / "current.pt", map_location="cpu", weights_only=True)
        model.load_state_dict(state["model"])
        if args.fused:
            # Loading can replace buffers and increments their versions.
            kernels = Kernels(sim, model)
        optimizer.load_state_dict(state["optimizer"])
        torch.set_rng_state(state["cpu_rng"])
        if dev.type == "cuda":
            torch.cuda.set_rng_state(state["gpu_rng"], dev)
        history = state["history"]
    else:
        write(root / "config.json", config)
        history = []
        torch.save(model.state_dict(), root / "initial.pt")
    graph, previous_phase = None, None
    for i, t, state in batches(args, len(history), sim, prefetch):
        bc = i < args.bc
        prepared = synced(dev)
        if use_graphs:
            if previous_phase != bc:
                if graph is not None:
                    graph.check_sources()
                graph = None
                previous_phase = bc
            elif graph is None:
                from .graphs import Graphs

                graph = Graphs(
                    sim, model, optimizer, state, bc, args.epochs, kernels=kernels
                )
        t1 = synced(dev)
        if graph is None:
            if kernels is not None:
                kernels.check_sources()
            run = kernels.collect if kernels is not None else collect
            data, result = run(sim, state, model, bc)
        else:
            data, result = graph.collect(state)
            state = graph.state
        t2 = synced(dev)
        if graph is None:
            fit = kernels.update if kernels is not None else update
            metrics = fit(model, optimizer, data, bc, args.epochs)
        else:
            metrics = graph.update()
        t3 = synced(dev)
        steps = int(data[-1].sum())
        if not bool(torch.isfinite(metrics).all()) or (result == 0).any():
            raise RuntimeError("Invalid update")
        row = dict(
            update=i + 1,
            stage="imitation" if bc else "ppo",
            worlds=args.worlds,
            steps=steps,
            setup_s=prepared - t,
            capture_s=t1 - prepared,
            graph=graph is not None,
            collect_s=t2 - t1,
            learn_s=t3 - t2,
            frames=int(state[:, 0].long().sum()),
            wins=int((result == 1).sum()),
            draws=int((result == 3).sum()),
            losses=int((result == 2).sum()),
            entropy=float(metrics[2] / metrics[3]),
            policy_loss=float(metrics[0] / metrics[3]),
            critic_loss=float(metrics[1] / metrics[3]),
        )
        history.append(row)
        if i + 1 == args.bc:
            torch.save(model.state_dict(), root / "imitation.pt")
        stopping = (root / "STOP").exists()
        if stopping or i % 5 == 0 or i + 1 in (args.bc, args.bc + args.rounds):
            if kernels is not None:
                kernels.check_sources()
            snap = dict(
                history=history,
                model=model.state_dict(),
                optimizer=optimizer.state_dict(),
                cpu_rng=torch.get_rng_state(),
                gpu_rng=torch.cuda.get_rng_state(dev) if dev.type == "cuda" else None,
            )
            torch.save(snap, root / "pending.pt")
            os.replace(root / "pending.pt", root / "current.pt")
            write(root / "history.json", history)
            print(
                row["update"],
                row["stage"],
                row["wins"],
                row["draws"],
                row["losses"],
                "seconds",
                round(t3 - t, 3),
                flush=True,
            )
        if stopping:
            return
    if graph is not None:
        graph.check_sources()
    pool = {"teacher": None, "ppo": model.eval()}
    for key in ["initial", "imitation"]:
        net = Player(args.aligned).to(dev)
        net.load_state_dict(
            torch.load(root / f"{key}.pt", map_location=dev, weights_only=True)
        )
        pool[key] = net.eval()
    scores = {}
    for split in ("ice", "test"):
        scores[split] = evaluate(
            sim, start_batch(args.eval, args.seed + 810011, split, args.aligned), pool
        )
        print(split, scores[split], flush=True)
    if kernels is not None:
        kernels.check_sources()
    if sources(args.fused) != config["source"]:
        raise ValueError("Changed training files")
    write(
        root / "evaluation.json",
        dict(
            scores=scores,
            checkpoint=digest(root / "current.pt"),
            config=digest(root / "config.json"),
            scope="reduced ground skirmishes only",
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    p.add_argument("--eager", action="store_true", help="Disable CUDA graphs")
    p.add_argument(
        "--fused",
        action="store_true",
        help="Use the optional FP32 CUDA training kernels built by build-learner.ps1",
    )
    p.add_argument(
        "--serial",
        action="store_true",
        help="Disable overlap of CPU world generation with CUDA",
    )
    p.add_argument(
        "--aligned",
        action="store_true",
        help="Train on longer approaches with Arena-observable tactical inputs",
    )
    p.add_argument(
        "--worlds", type=int, choices=range(32, 8193), default=4096, metavar="N"
    )
    p.add_argument("--eval", type=int, choices=range(6, 4097), default=768, metavar="N")
    p.add_argument("--bc", type=int, choices=range(1, 25), default=5, metavar="N")
    p.add_argument("--rounds", type=int, choices=range(1, 401), default=60, metavar="N")
    p.add_argument("--epochs", type=int, choices=range(1, 5), default=3)
    p.add_argument("--seed", type=int, default=93173)
    p.add_argument("--resume", type=Path)
    main(p.parse_args())
