"""Out-of-pool evaluation for the reduced GPU skirmisher.

Run from superai with python -m gpu_sim.challenge runs/gpu-sim/<run>.
A source world is tested six ways, once per rival and controlled seat.
Reassigning policies rather than copying positions leaves initiative, ore,
terrain, starting resources, and per-slot random draws on the same side.
No training, real-match qualification, checkpoint selection or Arena launch.
"""

import argparse
import hashlib
import json
from pathlib import Path

import torch

from .bindings import Simulator, digest
from .learn import FRAMES, LENGTH, Player, compatible, script, start_batch
from .scenarios import provenance

STYLES = ("pressure", "reserve", "trade")
# Relative to the run seed, independent of training (+13i) and eval (+810011).
OFFSETS = {"ice": 3_207_709, "test": 4_401_731}
WORLDS = 256


def adversary(public, style):
    """Three fixed styles. Input ends at the legal mining mask, before reward."""
    if public.shape[-1] != 46:
        raise ValueError("Only this side's features and masks are allowed")
    clock, funds, miners, armor, infantry, cargo = public[:, :6].unbind(1)
    hp, progress, garrison, hostile, trucks, structures, raiders = public[
        :, 14:21
    ].unbind(1)
    cash = funds * 4
    fighting = hostile > 0
    near_home = raiders > 0
    outgunned = hostile > armor + (infantry * 3 // 8) + 125
    ahead = armor >= hostile + 125
    needs_income = (miners == 0) & (public[:, 11] > 0) & (public[:, 10] > 0)
    can_tech = public[:, 36] > 0
    underfunded = (cash < 540) & (cargo < 125)
    # A short infantry screen during a cash gap. Otherwise train tanks,
    # delaying expensive orders if an enemy wave can reach the factory.
    screen = (infantry < 333) & (underfunded | (near_home & (armor == 0)))
    build = torch.where(screen, 3, 2)
    build = torch.where(can_tech & (cash >= 1860) & ~near_home, 4, build)
    target = torch.where((trucks > 0) & ~near_home, 1, 0)
    mine = torch.where((public[:, 23] > 0) & ~near_home, 1, 0)

    # Pressure attacks immediately, prioritizing production over cash unless
    # a miner is exposed. The reserve force pushes after massing near home.
    pressure, reserve, trade = (style == i for i in range(3))
    build = torch.where(pressure & (clock < 300) & (infantry < 166), 3, build)
    posture = torch.ones_like(clock)
    target = torch.where(pressure & (structures > 0) & (trucks == 0), 2, target)
    secure = ~near_home & ~fighting
    reserve_growth = reserve & secure & (miners < 600) & (clock < 400) & (cash >= 1350)
    build = torch.where(reserve_growth, 1, build)
    massed = (garrison >= 666) | (armor >= 625) | (progress > 400)
    hold = reserve & ((near_home & ~ahead) | (~massed & (clock < 500)))
    posture = torch.where(hold, 0, posture)
    target = torch.where(reserve & (structures > 0) & ~fighting, 2, target)

    # Trading gives ground while damaged or outnumbered, then tries a
    # counterattack. Commit in the final quarter rather than farm a draw.
    pull = trade & fighting & ~near_home & (outgunned | (hp < 550)) & (clock < 750)
    regroup = trade & secure & (armor < 250) & (clock < 360)
    posture = torch.where(pull, 2, torch.where(regroup, 0, posture))
    target = torch.where(trade & fighting, 0, target)
    target = torch.where(trade & ~fighting & (structures > 0), 2, target)
    build = torch.where(needs_income & (cash >= 1300) & (clock < 650), 1, build)
    mine = torch.where(near_home | (trade & fighting), 2, mine)
    action = torch.stack((build, posture, target, mine), 1).int()
    legal = torch.stack(
        [
            mask.gather(1, choice.long())
            for mask, choice in zip(
                public[:, 32:46].split((5, 3, 3, 3), 1), action.split(1, 1), strict=True
            )
        ],
        1,
    ).squeeze(-1)
    return action * legal


def freeze(run, sim):
    tracked = ("config.json", "evaluation.json", "current.pt", "imitation.pt")
    hashes = {name: digest(run / name) for name in tracked}
    cfg = json.loads((run / "config.json").read_bytes())
    ev = json.loads((run / "evaluation.json").read_bytes())
    if (
        ev["config"] != hashes["config.json"]
        or ev["checkpoint"] != hashes["current.pt"]
        or not compatible(cfg["source"])
        or cfg["build"] != sim.build
        or cfg["frames"] != FRAMES
    ):
        raise ValueError(
            "Require the original completed run, source and simulation build"
        )
    if cfg["banks"] != [provenance(split) for split in ("train", "ice", "test")]:
        raise ValueError("Scenario bank changed")
    frozen = torch.load(run / "current.pt", weights_only=True, map_location="cpu")
    if (
        len(frozen["history"]) != cfg["bc"] + cfg["rounds"]
        or frozen["history"][-1]["stage"] != "ppo"
    ):
        raise ValueError("PPO run is incomplete")
    models = {"teacher": None}
    bc = torch.load(run / "imitation.pt", weights_only=True, map_location="cpu")
    for name, weights in (("imitation", bc), ("ppo", frozen["model"])):
        model = Player(cfg.get("aligned", False))
        if not torch.equal(model.index, weights["index"]):
            raise ValueError("Checkpoint mask indices changed")
        model.load_state_dict(weights, strict=True)
        if not all(torch.isfinite(p).all() for p in model.parameters()):
            raise ValueError("Nonfinite frozen weights")
        models[name] = model.eval().requires_grad_(False).to(sim.device)
    return cfg, hashes, models


def count(score):
    return dict(
        wins=int((score == 1).sum()),
        draws=int((score == 0.5).sum()),
        losses=int((score == 0).sum()),
        score=score.mean().item(),
    )


@torch.inference_mode()
def challenge(sim, worlds, models):
    n = len(worlds)
    # Shape [seat, style, independent world]. Everyone encounters every style.
    style = torch.arange(len(STYLES), dtype=torch.int32, device=sim.device)
    style = style.repeat_interleave(n).repeat(2)
    seats = torch.arange(2, device=sim.device).repeat_interleave(len(STYLES) * n)
    index = torch.arange(len(style), device=sim.device)
    initial = sim.prepare(worlds).repeat(2 * len(STYLES), 1)
    empty = torch.zeros(len(style), 2, 4, dtype=torch.int32, device=sim.device)
    results, scores = {}, {}
    for label, model in models.items():
        state = initial.clone()
        obs = sim.step(state, empty, ticks=0)
        shaped = torch.zeros_like(style)
        for _ in range(LENGTH):
            public = obs[index, seats, :46]
            if model is None:
                act = script(public, torch.full_like(style, 2))
            else:
                act = model(public)[0].argmax(-1).int()
            opp = adversary(obs[index, 1 - seats, :46], style)
            commands = torch.stack((act, opp), 1)
            half = len(commands) // 2
            commands[half:] = commands[half:].flip(1)
            obs = sim.step(state, commands)
            shaped += obs[index, seats, 46]
        winner = state[:, 1]
        if not ((winner >= 1) & (winner <= 3)).all():
            raise ValueError("Incomplete challenge game")
        score = ((winner == seats + 1).float() + 0.5 * (winner == 3)).cpu()
        shaping = shaped.cpu() - ((score * 2 - 1) * 2000).int()
        panel = score.view(2, len(STYLES), n)
        scores[label] = panel
        results[label] = dict(
            total=count(score),
            starts={str(i): count(panel[i]) for i in range(2)},
            opponents={name: count(panel[:, j]) for j, name in enumerate(STYLES)},
            draws_with_positive_shaping=int(((score == 0.5) & (shaping > 0)).sum()),
            outcomes_sha256=hashlib.sha256(score.numpy().tobytes()).hexdigest(),
        )
    for label in ("teacher", "imitation"):
        # Six dependent outcomes per world, never six independent observations.
        delta = (scores["ppo"] - scores[label]).mean(dim=(0, 1))
        results["ppo"]["paired_vs_" + label] = dict(
            score_delta=delta.mean().item(),
            standard_error=delta.std().item() / n**0.5,
            better_worlds=int((delta > 0).sum()),
            worse_worlds=int((delta < 0).sum()),
        )
    return results


def main(run, device):
    torch.set_num_threads(2)
    sim = Simulator(device)
    sim.check_rules()
    cfg, hashes, models = freeze(run, sim)
    report = dict(
        scope="Frozen reduced skirmish challenge only",
        files=hashes,
        protocol=digest(Path(__file__)),
        device=str(sim.device),
        independent_starts_per_split=WORLDS,
        seeds={},
        scores={},
    )
    for split, offset in OFFSETS.items():
        seed = cfg["seed"] + offset
        report["seeds"][split] = seed
        worlds = start_batch(WORLDS, seed, split, cfg.get("aligned", False))
        result = challenge(sim, worlds, models)
        report["scores"][split] = result
        for model, summary in result.items():
            print(split, model, summary["total"], summary["starts"], flush=True)
    if any(digest(run / path) != h for path, h in hashes.items()) or not compatible(
        cfg["source"]
    ):
        raise ValueError("Inputs changed during challenge")
    target = run / "challenge.json"
    if target.exists():
        if json.loads(target.read_bytes()) != report:
            raise ValueError("Preserving earlier challenge report")
    else:
        with target.open("x", encoding="utf-8") as file:
            json.dump(report, file, indent=2, allow_nan=False)
    print(target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    main(args.run.resolve(strict=True), args.device)
