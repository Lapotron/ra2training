"""Teach one executed purchase to the frozen 8M player and test on fresh Ice seeds."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from pathlib import Path
import re
import time

import numpy as np

import arena
import decision_trial as dt
from duel import digest, write
import match_slots

TRUST = .02


def examples(out, ep, frames):
    """Use the first observed purchase exactly on a decision, followed by delivery."""
    with (out/"cash.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    if (len(rows)!=(frames+15)//16 or len(ep["x"])!=(len(rows)+7)//8 or
            any(int(r["frame"])!=16*t or int(r["decision"])!=ep["a"][t//8,0]
                for t,r in enumerate(rows))):
        raise ValueError("Economy log and actor differ")
    lab = np.zeros(len(ep["x"]), bool)
    for t,r in enumerate(rows):
        if int(r["miners"])>=3:
            break
        if int(r["miners"])!=2 or r["unit_request"]!="HARV":
            continue
        j=t//8
        # In this prerequisite state growth and tech both request the third
        # miner. Exclude replacements, mid-window and previously queued buys.
        if (t%8 or int(r["decision"]) not in (1,2) or not ep["head_active"][j,0]
                or int(r["tanks"])!=2 or int(r["factories"])<1 or int(r["refs"])<1
                or int(r["free"])<1700 or int(r["radar"]) or not 0<=int(r["power"])<50
                or r["vehicle"] or int(r["committed"]) or r["request"]
                or not np.isclose(ep["x"][j,8],.2) or not np.isclose(ep["x"][j,13],.2)
                or not ep["mask"][j,0].all()):
            break
        lab[j]=any(int(next_row["miners"])>=3 for next_row in rows[t+1:t+81])
        break
    return lab


def solve(x, active, initial):
    """Minimize off-target squared logit drift under a small supervised margin.

    Fit one direction with a ridge penalty. Preserve tech versus growth
    preference. Only the training games set the direction and shrinkage.
    """
    import torch
    x,initial=x.double(),initial.double()
    pos,other=x[active],x[~active]
    if not len(pos) or not len(other):
        raise ValueError("Missing demonstration or preservation examples")
    scores=pos @ initial.T
    margin=(scores[:,0] - scores[:,1:].amax(1) + .25).clamp_min(0)
    covariance=(other.T @ other) / len(other)
    covariance.diagonal().add_(.001)
    basis=torch.linalg.solve(covariance,pos.T)
    gram=pos @ basis
    gram.diagonal().add_(.001)
    direction=basis @ torch.linalg.solve(gram,margin)
    delta=direction[None]*x.new_tensor([[-2/3],[1/3],[1/3]])
    prior=(other @ initial.T).log_softmax(-1)
    for power in range(16):
        candidate=initial + delta / 2**power
        current=(other @ candidate.T).log_softmax(-1)
        kl=(prior.exp()*(prior-current)).sum(1).mean()
        if float(kl)<=TRUST:
            return candidate.float()
    raise ValueError("Off-target policy shift exceeds budget")


def score(x, active, initial, fitted):
    a,b=[(x @ w.T).log_softmax(-1) for w in (initial,fitted)]
    if not active.any() or active.all():
        raise ValueError("Incomplete split")
    return dict(labels=int(active.sum()), before=int((a[active].argmax(1)!=0).sum()),
                after=int((b[active].argmax(1)!=0).sum()),off_target=int((~active).sum()),
                other_changes=int((a[~active].argmax(1)!=b[~active].argmax(1)).sum()),
                other_kl=float((a.exp()*(a-b)).sum(1)[~active].mean()))


def models(source,focused=False):
    return {"control":dt.PARENT, "student":dt.PARENT if focused else source/"teacher/student.bin"}


def inputs(source,actor):
    folder=source/"teacher"
    return [*dt.inputs(source,"collect",actor),source/"collect/plan.json",
            source/"collect/results.json",folder/"metrics.json",folder/"student.pt",folder/"student.bin"]


def learn(source,actor):
    import torch
    import decision_study as study
    import ice8
    import learner
    torch.set_num_threads(1)
    folder=source/"teacher"
    data,rows=study.read_phase(source,"collect")
    games=data["control"]
    receipts=[r for r in rows if r["mode"]=="control"]
    plan=dt.pilot.load(source/"collect/plan.json")
    labels=[]
    for r,g,ep in zip(receipts,plan["fixtures"],games,strict=True):
        out=source/"collect"/f"{r['seed']}-control"
        players=dt.players(out,g,dt.PARENT,actor,plan["modes"]["control"],False)
        raw=dict(r,frames_played=r["frames"],stateHash=r["hash"])
        if dt.record(out,g,players,raw,"control",r["plan"])!=r:
            raise ValueError("Changed demonstration")
        labels.append(examples(out,ep,r["frames"]))
    net=ice8.IceLearner("cuda").load(dt.PARENT.with_suffix(".pt"))
    net.model.eval()
    with torch.no_grad(), torch.backends.cudnn.flags(enabled=True,allow_tf32=False):
        net._verify([learner._prepare(ep,True) for ep in games],games,packed=False)
        features=[]
        for ep in games:
            encoded=net.model.encode(torch.as_tensor(ep["x"],device=net.device))
            states=net.model.gru(encoded[None])[0][0]
            features.append(torch.nn.functional.pad(states,(0,1),value=1))
        out=net.model.out
        initial=torch.cat((out.weight[:3],out.bias[:3,None]),1)
        first=torch.cat(features[:6])
        tags=torch.as_tensor(np.concatenate(labels[:6]),device=net.device)
        fitted=solve(first,tags,initial)
        train=score(first,tags,initial,fitted)
        held=score(torch.cat(features[6:]),torch.as_tensor(np.concatenate(labels[6:]),device=net.device),
                   initial,fitted)
        print("Income demonstration",train,held,flush=True)
        if train["other_kl"]>TRUST or train["after"]<=train["before"]:
            raise ValueError("No usable supervised change")
        out.weight[:3].copy_(fitted[:,:-1])
        out.bias[:3].copy_(fitted[:,-1])
        for param in out.parameters():
            for value in net.optimizer.state[param].values():
                if torch.is_tensor(value) and value.shape==param.shape:
                    value[:3].zero_()
    folder.mkdir()
    net.save(folder/"student.pt")
    net.export(folder/"student.bin")
    write(folder/"metrics.json",dict(train=train,held=held,source=digest(source/"collect/results.json"),
        parent=digest(dt.PARENT),student=digest(folder/"student.bin"),checkpoint=digest(folder/"student.pt"),
        labels=[dict(seed=r["seed"],frames=(np.flatnonzero(a)*128).tolist(),split="train" if i<6 else "validation")
                for i,(r,a) in enumerate(zip(receipts,labels,strict=True))],promoted=False))


def modes(source,focused):
    flags=[*dt.FLAGS,"--decision-policy"]
    extra=["--opening-student",str(source/"teacher/student.bin")] if focused else []
    return dict(control=flags,student=flags+extra)


def play(source,actor,workers,focused=False):
    stage="focus" if focused else "teacher"
    folder=source/stage
    folder.mkdir(exist_ok=True)
    block=dt.pilot.load(source/"collect/plan.json")["block"]+1
    games=dt.fixtures("screen",block)
    flags=modes(source,focused)
    roster=models(source,focused)
    files=inputs(source,actor)
    plan=dict(version=3,stage=stage,block=block,actor=str(actor),files=dt.pins(files),
              modes=flags,fixtures=games,seeds=[g["seed"] for g in games],
              greedy=True,limit=arena.FRAME_LIMIT,lambdas={})
    path=folder/"plan.json"
    if path.exists() and dt.pilot.load(path)!=plan:
        raise ValueError("Different teacher at this path")
    if not path.exists():
        write(path,plan)
    stamp=digest(path)

    def match(job):
        g,m=job
        out=folder/f"{g['seed']}-{m}"
        seats=dt.players(out,g,roster[m],actor,flags[m],True)
        receipt=out/"receipt.json"
        if receipt.exists():
            r=dt.pilot.load(receipt)
            if dt.record(out,g,seats,dict(r,stateHash=r["hash"],frames_played=r["frames"]),m,stamp)!=r:
                raise ValueError("Changed demonstration evaluation")
            return r
        if out.exists():
            raise ValueError(f"Incomplete evaluation preserved in {out}")
        raw=match_slots.run(out,*seats,"ice",g["seed"],g["swap"],frames=arena.FRAME_LIMIT,
                            verify=True,profile=True,timeout=1800)
        if raw["fault"] or not raw["verified"]:
            raise RuntimeError(f"Match failed at {out}")
        r=dt.record(out,g,seats,raw,m,stamp)
        write(receipt,r)
        print(out.name,r["score"],r["frames"],flush=True)
        return r

    now=time.monotonic()
    with ThreadPoolExecutor(workers) as pool:
        rows=list(pool.map(match,[(g,m) for g in games for m in roster]))
    if plan["files"]!=dt.pins(files) or digest(path)!=stamp:
        raise ValueError("Evaluation inputs changed")
    if not (folder/"results.json").exists():
        write(folder/"results.json",dict(plan=stamp,rows=rows,seconds=time.monotonic()-now))
    elif dt.pilot.load(folder/"results.json")["rows"]!=rows:
        raise ValueError("Evaluation results changed")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("source")
    p.add_argument("--workers",type=int,default=12,choices=range(1,33))
    p.add_argument("--resume",action="store_true")
    p.add_argument("--focus-actor",type=Path,help="Evaluate only the first affordable third-miner opportunity")
    args=p.parse_args()
    if not re.fullmatch("[a-f0-9]{10}",args.source):
        p.error("Use a decision trial identifier")
    root=dt.ROOT/args.source
    exe=Path(dt.pilot.load(root/"collect/plan.json")["actor"])
    if (exe.parent.parent!=arena.RUNTIME/"campaign-io" or exe.name!="frontier-io.exe"
            or not re.fullmatch("[a-f0-9]{10}",exe.parent.name)
            or digest(exe)!=dt.pilot.load(root/"collect/plan.json")["files"][str(exe)]):
        raise ValueError("Changed or unrecognized controller")
    if args.resume or args.focus_actor:
        meta=dt.pilot.load(root/"teacher/metrics.json")
        if (meta["parent"]!=digest(dt.PARENT) or meta["source"]!=digest(root/"collect/results.json")
                or meta["student"]!=digest(root/"teacher/student.bin")
                or meta["checkpoint"]!=digest(root/"teacher/student.pt")):
            raise ValueError("Teacher receipts changed")
    else:
        learn(root,exe)
    if args.focus_actor:
        focus=args.focus_actor.resolve(strict=True)
        if (focus.parent.parent!=arena.RUNTIME/"campaign-io" or focus.name!="frontier-io.exe"
                or not re.fullmatch("[a-f0-9]{10}",focus.parent.name)):
            raise ValueError("Expected an isolated local actor")
        a,b=[dt.pilot.load(f.with_name("field.json")) for f in (exe,focus)]
        def hashes(manifest):
            return {Path(r["Path"]).name:r["Hash"].lower() for r in manifest["hashes"]}
        original,new=hashes(a),hashes(b)
        if (a["flags"]!=b["flags"] or new[focus.name]!=digest(focus)
                or any(new.get(k)!=v for k,v in original.items()
                       if k not in ("main.cpp","model.hpp",focus.name))):
            raise ValueError("Controller changed outside the student readout")
        exe=focus
    play(root,exe,args.workers,focused=bool(args.focus_actor))
