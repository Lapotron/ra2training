"""Compare GAE horizons from identical behavior snapshots. Never save or promote weights."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

import battle8
import duel
import ice_start
import league_pilot
import learner
import retention
import stall_cost


def read_round(root, version):
    journal = json.loads((root / "state.json").read_bytes())
    doc = json.loads((root / f"v{version:04d}.json").read_bytes())
    if (not 1 <= version <= journal["version"] or doc["metrics"] != journal["history"][version-1]
            or len(doc["games"]) != 32 or doc["metrics"]["verified_games"] != 32):
        raise ValueError("Expected a committed 32-game round")
    source = root / f"v{version-1:04d}.pt"
    policy = duel.digest(source.with_suffix(".bin"))
    train, holdout = [], []
    # Hold out every fourth seed, never splitting a mirror or a swapped pair.
    seeds = {}
    for game in doc["games"]:
        if game["verified"] is not True or game["policy"] != policy:
            raise ValueError("Wrong behavior policy")
        dest = holdout if seeds.setdefault(game["seed"], len(seeds)) % 4 == 3 else train
        folder = Path(game["out"])
        if folder.resolve().parent != root / "games":
            raise ValueError("Unexpected game folder")
        for other in (False, True) if "mirror" in game else (False,):
            row = game["mirror"] if other else game
            pins = row if other else row["telemetry"]
            steps = folder / ("mirror.dat" if other else "steps.dat")
            influence = folder / ("mirror-influence.csv" if other else "influence.csv")
            if (duel.digest(steps) != pins["steps"] or duel.digest(influence) != pins["influence"]
                    or other and game["enemy_policy"] != policy):
                raise ValueError("Changed rollout or off-policy mirror")
            ep = duel.read_steps(steps, row["score"])
            active = league_pilot.read_influence(influence, ep, game["frames_played"])
            ep.update(head_active=active, policy_active=active.any(1))
            dest.append(stall_cost.apply(ep, row["stalls"]))
    return source, train, holdout


@torch.no_grad()
def validation(net, games):
    lengths = [len(g["x"]) for g in games]
    x = torch.as_tensor(np.concatenate([g["x"] for g in games]), device=net.device)
    _, values = net.model.packed(x, lengths)
    target = np.concatenate([learner.gae(g["reward"], np.zeros(len(g["x"])), lam=1)[1] for g in games])
    return float(np.mean((values.reshape(-1).cpu().numpy()-target)**2))


def compare(root, version, rates_only=False):
    source, train, holdout = read_round(root.resolve(), version)
    net = ice_start.StarterLearner("cuda", 1).load(source)
    reference = [dict(x=g["x"], mask=g["mask"], head_active=g["mask"].sum(-1)>1) for g in train[:8]]
    guard = retention.Guard(reference, net, net)
    print(f"Round {version}, {len(train)} training and {len(holdout)} held-out trajectories, "
          f"initial value MSE {validation(net, holdout):.5f}", flush=True)
    settings = [(learner.GAE_LAMBDA, 1.), (learner.GAE_LAMBDA, .25)]
    if not rates_only:
        settings += [(learner.GAE_LAMBDA, .5), (.98, 1.), (.99, 1.)]
    for lam, rate in settings:
        def reset():
            net.load(source)
            for group in net.optimizer.param_groups:
                group["lr"] *= rate
        reset()
        games = [dict(g, gae_lambda=lam) for g in train]
        result = retention.guarded_fit(net, battle8.BattleIce.fit, games, guard, reset)
        print(json.dumps(dict(gae_lambda=lam, multiplier=rate, held_out_value_mse=validation(net, holdout),
                              max_kl=max(guard.check(net)), scale=result["retention"]["accepted_scale"],
                              updates=net.updates)), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=duel.RUNS / "ice-pairs")
    parser.add_argument("rounds", type=int, nargs="+")
    parser.add_argument("--rates-only", action="store_true")
    torch.set_num_threads(2)
    args = parser.parse_args()
    for version in args.rounds:
        compare(args.root, version, args.rates_only)
