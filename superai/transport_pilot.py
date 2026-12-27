"""Run the transport student in isolated Ice games. Never enter PPO."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from collections import Counter
from pathlib import Path
import threading
import uuid

import torch

import arena
import battle8
import battle_host
import duel
import ice_only
import match_slots
import rapid8
import transport_learning


def run(args):
    if not 1<=args.pairs<=12 or not 1<=args.seed<=699_999_950:
        raise ValueError("Invalid Ice trial")
    actor=args.actor.resolve(strict=True)
    policy=args.policy.resolve(strict=True)
    model=rapid8.SOURCE
    report=rapid8.read(policy.with_suffix(".json"))
    if (duel.digest(policy)!=report["sha256"] or b"--transport-model" not in actor.read_bytes()
            or report["unseen"]["rows"]<1):
        raise ValueError("Unverified tactical student")
    rapid8.parent()
    fixed=battle8.BattleIce(actor,model)
    root=duel.RUNS/"transport-trials"/uuid.uuid4().hex[:10]
    root.mkdir(parents=True)
    duel.write(root/"plan.json",dict(player=duel.digest(actor),source=duel.digest(model),
                                    policy=report["sha256"],seed=args.seed,pairs=args.pairs))
    print(root,flush=True)
    stop=threading.Event()
    def play(i,slot,student):
        _,side,swap=ice_only.assignment(i+args.offset)
        seed=args.seed+i
        folder=root/f"{i:02d}"/("student" if student else "control")
        folder.mkdir(parents=True)
        seat=duel.player(model,6,name="Learner",seed=seed,rollout=folder/"steps.dat")
        seat["exe"]=actor
        fixed.prepare(seat,folder/"sample.book",seed)
        seat["args"].extend(["--choice",str(folder/"choice.txt"),"--book",str(folder/"sample.book"),
                             "--short-game",str(folder/"sales.txt"),*rapid8.FLAGS])
        if student:
            seat["args"].extend(["--transport-policy","--transport-model",str(policy),
                                 "--transport-teach",str(folder/"transport.dat")])
        r=battle_host.runner(slot).run(folder,seat,duel.player("native-brutal",side),"ice",seed,
                                       swap,profile=True,verify=True,timeout=1200)
        if r["fault"] or not r["nativeBrutalVerified"] or not r["verified"]:
            raise RuntimeError((folder,r.get("error"),r["reason"]))
        ep=duel.read_steps(folder/"steps.dat",r["score"])
        battle8.league_pilot.read_influence(folder/"influence.csv",ep,r["frames_played"])
        row=dict(seed=seed,side=side,swap=swap,frames=r["frames_played"],score=r["score"],
                 state=r["stateHash"],verified=duel.digest(folder/"verify.log"),
                 replay=duel.digest(arena._replay(folder)),student=student)
        if student:
            a=transport_learning.observations(folder/"transport.dat")
            if not (a[1:,0]>a[:-1,0]).all() or a[-1,0]>=row["frames"]:
                raise ValueError("Invalid transport event sequence")
            row.update(trace=duel.digest(folder/"transport.dat"),
                       carrier_ticks=int(a[:,1].sum()),engineer_near_ticks=int(a[:,10].sum()),
                       observed_loaded_ticks=int(a[:,27].sum()),
                       orders=dict(Counter(transport_learning.ACTIONS[int(k)] for k in a[:,-1])))
        duel.write(folder/"trial.json",row)
        return row
    rows=[]
    for i in range(args.pairs):
        with match_slots.spare_pair(stop) as slots, ThreadPoolExecutor(2) as pool:
            futures=[pool.submit(play,i,slots[(i+j)%2],bool(j)) for j in range(2)]
            a,b=[f.result() for f in futures]
        print(i,a["score"],b["score"],a["state"]==b["state"],b["orders"],flush=True)
        rows.append(dict(control=a,student=b))
    duel.write(root/"summary.json",dict(pairs=rows))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--actor",required=True,type=Path)
    p.add_argument("--policy",required=True,type=Path)
    p.add_argument("--seed",type=int,default=473200000)
    p.add_argument("--offset",type=int,default=0)
    p.add_argument("--pairs",type=int,default=1)
    torch.set_num_threads(1)
    run(p.parse_args())
