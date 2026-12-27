"""Recheck the Ice decision experiments and compare outcomes, orders and side effects."""

import argparse
from collections import defaultdict
import csv
from pathlib import Path
import re

import numpy as np
import torch

import decision_trial as dt
from duel import digest, read_steps, write
import ice8
import learner
import pilot_replays as index


def tally(folder, row):
    with (folder/"cash.csv").open(newline="") as f:
        cash=list(csv.DictReader(f))
    if len(cash)!=(row["frames_played"]+15)//16:
        raise ValueError("Incomplete economic history")
    with (folder/"squad.csv").open(newline="") as f:
        phase={int(r["frame"]):r["phase"] for r in csv.DictReader(f)}
    last=max((i for i,r in enumerate(cash) if int(r["factories"])>0),default=-1)
    fall=None
    if row["score"]==0 and 0<=last<len(cash)-1:
        fall={k:int(cash[last][k]) for k in ("frame","miners","tanks","credits")}
    return dict(score=row["score"],seed=row["seed"],frames=row["frames_played"],
                last_factory_before_loss=fall,
                miners8k=int(cash[500]["miners"]) if len(cash)>500 else 0,
                armor8k=int(cash[500]["tanks"]) if len(cash)>500 else 0,
                armor12k=int(cash[750]["tanks"]) if len(cash)>750 else 0,
                retreats=sum(v=="regroup" and phase.get(frame-16)=="advance" for frame,v in phase.items()),
                **{k:any(int(r[k]) for r in cash) for k in ("radar","lab","plants")})


def totals(rows):
    outcomes=[r["score"] for r in rows]
    falls=[r["last_factory_before_loss"] for r in rows if r["last_factory_before_loss"] is not None]
    return dict(wdl=[outcomes.count(i) for i in (1,.5,0)],
                factory_losses=len(falls), no_armor=sum(x["tanks"]==0 for x in falls),
                below_two_miners=sum(x["miners"]<2 for x in falls),
                third_by_8k=sum(r["miners8k"]>=3 for r in rows),
                median_armor8k=float(np.median([r["armor8k"] for r in rows])),
                median_armor12k=float(np.median([r["armor12k"] for r in rows])),
                **{k:sum(r[k] for r in rows) for k in ("radar","lab","plants","retreats")})


@torch.no_grad()
def check_focus(source, group):
    """Independently check actual greedy scores against both frozen readouts."""
    net=ice8.IceLearner("cuda").load(dt.PARENT.with_suffix(".pt"))
    net.model.eval()
    student=torch.load(source/"teacher/student.pt",map_location="cpu",weights_only=True)["model"]
    for k,v in net.model.state_dict().items():
        before=v.cpu()
        if k.startswith("out."):
            before=before[3:]
            after=student[k][3:]
        else:
            after=student[k]
        if not torch.equal(before,after):
            raise ValueError("Student changed the shared network")
    changes=[]
    with torch.backends.cudnn.flags(enabled=True,allow_tf32=False):
        for folder,row in group:
            ep=read_steps(folder/"steps.dat",row["score"])
            x,mask,a=[torch.as_tensor(ep[k],device=net.device) for k in ("x","mask","a")]
            if not mask[:,0].all():
                raise ValueError("Unexpected constrained economy support")
            states=net.model.gru(net.model.encode(x)[None])[0][0]
            scores=net.model.out(states)
            logits=scores[:,:12].clone().reshape(-1,4,3)
            greedy=logits.masked_fill(~mask,-torch.inf).argmax(-1)
            diff=torch.nonzero(a!=greedy).cpu().tolist()
            if len(diff)!=1 or diff[0][1]!=0:
                raise ValueError(f"Expected one changed economy action in {folder}")
            j=diff[0][0]
            logits[j,0]=torch.nn.functional.linear(states[j],student["out.weight"][:3].cuda(),
                                                   student["out.bias"][:3].cuda())
            if int(logits[j,0].argmax())!=int(a[j,0]):
                raise ValueError("Different teacher decision")
            logp=learner.action_stats(logits,mask,a)[0]
            for value,key in [(logp,"logp"),(scores[:,12],"value")]:
                if not np.allclose(value.cpu().numpy(),ep[key],atol=.002,rtol=.0005):
                    raise ValueError("Unexpected readout mismatch")
            changes.append(dict(seed=row["seed"],decisions=len(a),frame=j*128,
                                before=int(greedy[j,0]),after=int(a[j,0])))
    return changes


def review(source):
    torch.set_num_threads(1)
    by_stage={}
    heads={}
    for stage in ("collect","screen","teacher","focus"):
        folder=source/stage
        if not folder.is_dir():
            continue
        event=f"decision-{source.name}-{stage}"
        cohort=index._cohort(event,True)
        if cohort[3] is None:
            raise ValueError(f"Incomplete {stage}")
        rows=defaultdict(list)
        heads[stage]=defaultdict(list)
        for g in cohort[1]["fixtures"]:
            for mode in cohort[1]["modes"]:
                match,row=index._admit(cohort,event,g,mode,True)
                rows[mode].append(tally(match,row))
                heads[stage][mode].append((match,row))
        by_stage[stage]={m:dict(**totals(records),games=records) for m,records in rows.items()}
        for m,r in by_stage[stage].items():
            print(stage,m,{k:v for k,v in r.items() if k!="games"})
    report=dict(stages=by_stage,promoted=False)
    if "focus" in heads:
        pairs=zip(heads["teacher"]["control"],heads["focus"]["control"],strict=True)
        for (_,a),(_,b) in pairs:
            if any(a[k]!=b[k] for k in ("hash","seed","score","trajectory","cash","squad","influence")):
                raise ValueError("Changed control between the two builds")
        report["matching_controls"]=len(heads["focus"]["control"])
        report["single_decisions"]=check_focus(source,heads["focus"]["student"])
        print(report["single_decisions"])
    report["phases"]={s:digest(source/s/"results.json") for s in heads}
    write(source/"review.json",report)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("sources",nargs="+")
    for tag in p.parse_args().sources:
        if not re.fullmatch("[a-f0-9]{10}",tag):
            p.error("Use a trial identifier")
        review(dt.ROOT/tag)
