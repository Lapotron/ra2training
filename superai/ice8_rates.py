"""Replay initial Ice 8M updates at several rates. Never commit a new player."""
import json
from pathlib import Path
import uuid

import numpy as np
import torch

import arena
import decision_credit
from duel import digest, read_steps, write, RUNS
import ice8
import ice_credit
import ice_only
import learner


def read(path):
    return json.loads(path.read_bytes())


def batch(version, state):
    root=ice8.OUT
    report=read(root / f"v{version:04d}.json")
    stats, rows = report["metrics"], report["games"]
    model = root / f"v{version-1:04d}.bin"
    expected = digest(model)
    if stats != state["history"][version-1] or len(rows) != 42:
        raise ValueError("Expected the original complete round")
    ice_only.validate(state["ice_only"], stats["first_game_index"],rows)
    for game in rows:
        folder = Path(game["out"])
        if folder.parent != root/"games" or game["policy"] != expected:
            raise ValueError("Unexpected training source")
        raw = arena._results(folder)
        record = read(folder / "result.json")
        if (game["reader"]["sha"] != state["settings"]["player"] or not raw["nativeBrutalVerified"]
                or raw["stateHash"] != game["stateHash"] or raw["gameTimeFrames"] != game["frames_played"]
                or raw["seed"] != game["seed"] or raw["faults"] or raw["timingFault"]
                or game["score"] != {"p1":1,"p2":0,None:.5}[raw["winner"]]):
            raise ValueError("Invalid match record")
        ep = read_steps(folder / "steps.dat", game["score"])
        ice_credit.shape(record, ep, learner.GAMMA)
        decision_credit.apply(record, ep)
        if record != game:
            raise ValueError("Training record changed")
        yield ep


@torch.inference_mode()
def measure(model, eps):
    device=next(model.parameters()).device
    x,mask = [torch.from_numpy(np.concatenate([ep[k] for ep in eps])).to(device) for k in ("x","mask")]
    with torch.backends.cudnn.flags(enabled=True, allow_tf32=False):
        logit, value = model.packed(x, [len(e["x"]) for e in eps])
    support = mask.clone()
    support[:,1] = False
    support[:,1,0] = True
    logp=logit.masked_fill(~support, -1e9).log_softmax(-1)
    returns=torch.tensor(np.concatenate([learner.gae(ep["reward"],ep["value"])[1] for ep in eps]),
                         device=device)
    return logp, float((returns-value).square().mean())


def run():
    torch.set_num_threads(1)
    state=read(ice8.OUT/"state.json")
    out=RUNS/"ice8-rates"/uuid.uuid4().hex[:10]
    out.mkdir(parents=True)
    records=[]
    print(out,flush=True)
    for version in (1,2,3):
        data=list(batch(version,state))
        # Keep the final complete six-game cycle out of each optimizer step.
        train, holdout = data[:-6], data[-6:]
        active=torch.tensor(np.concatenate([e["policy_active"] for e in holdout]),device="cuda")
        checkpoint=ice8.OUT / f"v{version-1:04d}.pt"
        net=ice8.IceLearner("cuda").load(checkpoint)
        before, base=measure(net.model,holdout)
        for rate in (1e-4,2e-4,3e-4,5e-4,1e-3):
            net.load(checkpoint)
            for group in net.optimizer.param_groups:
                group["lr"]=rate
            original=net.model.out.weight[3:6].detach().clone()
            stats=ice8.FixedIce.fit(net,train)
            if stats["head_counts"][1] or not torch.equal(original,net.model.out.weight[3:6]):
                raise ValueError("Ignored composition received an update")
            after, mse=measure(net.model,holdout)
            kl=(before.exp()*(before-after)).sum((-1,-2))[active]
            changed=(before.argmax(-1)!=after.argmax(-1)).any(-1)[active]
            r=dict(round=version,lr=rate,steps=stats["steps"],heldout=int(active.sum()),
                   clip=stats["clip_fraction"], train_kl=stats["approx_kl"], heldout_kl=float(kl.mean()),
                   changed=float(changed.float().mean()),before_mse=base,after_mse=mse,
                   checkpoint=digest(checkpoint),heads=stats["head_counts"])
            print(version,rate,r["clip"],r["heldout_kl"],r["after_mse"],flush=True)
            records.append(r)
            write(out/"metrics.json",dict(candidates=records,train_games=36,holdout_games=6,
                                          credit=ice8.FixedIce.credit,promoted=False))
        del net
    return out


if __name__=="__main__":
    print(run())
