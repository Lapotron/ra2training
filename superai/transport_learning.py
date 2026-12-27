"""Supervised raid sequencing from player observations and issued legal commands."""

import argparse
import csv
from pathlib import Path

import numpy as np
import torch
from torch import nn

from duel import digest, write
from learner import _atomic_file
from micro_learning import split_group

ACTIONS = ("wait","board_engineer","board_escort","drive","unload","capture")
FORMAT = b"RA2TRP01"
SEED = 281129


def observations(path):
    with Path(path).open("rb") as f:
        if f.read(8) != b"RA2TRN01":
            raise ValueError("Unexpected transport demonstration format")
        data = f.read()
    if not data or len(data) % 136:
        raise ValueError("Empty or truncated transport demonstration")
    rows = np.frombuffer(data, "<f4").reshape(-1,34)
    if (not np.isfinite(rows).all() or rows[:,0].min()<0 or (rows[:,0]%16).any()
            or (rows[:,1:33]<0).any() or (rows[:,1:33]>1).any()
            or not np.isin(rows[:,-1],np.arange(6)).all()):
        raise ValueError("Invalid transport observation or command")
    return rows


def layouts(folder):
    a = observations(folder/"transport.dat")
    with (folder/"cases.csv").open(encoding="utf-8-sig",newline="") as f:
        meta=list(csv.DictReader(f))
    if (len(a)!=len(meta) or any(int(r["row"])!=i or int(r["frame"])!=a[i,0]
            or not r["group"] or not r["scenario"] for i,r in enumerate(meta))):
        raise ValueError("Mismatched scenario index")
    groups=np.array([r["group"] for r in meta])
    val=np.array([split_group("raid-layout/"+k) for k in groups])
    if not val.any() or val.all():
        raise ValueError("At least one held-out layout required")
    # Some layouts vary absolute map positions while reporting identical local
    # distances. Measure transfer separately on genuinely unseen feature rows.
    seen=set(row.tobytes() for row in a[~val,1:33])
    novel=np.array([row.tobytes() not in seen for row in a[val,1:33]])
    return a[~val],a[val],novel,len(set(groups[~val])),len(set(groups[val]))


def counts(actual,predicted):
    result={}
    for i,action in enumerate(ACTIONS):
        positive=actual==i
        predicted_class=predicted==i
        correct=int((positive & predicted_class).sum())
        result[action]=dict(examples=int(positive.sum()),correct=correct,
                            precision=correct/max(1,int(predicted_class.sum())),
                            recall=correct/max(1,int(positive.sum())))
    return result


def evaluate(net, rows, device):
    if not len(rows):
        return dict(rows=0)
    y=rows[:,-1].astype(np.int64)
    with torch.no_grad():
        scores=net(torch.from_numpy(rows[:,1:33].copy()).to(device)).cpu().numpy()
    top=scores.argmax(1)
    ready=(top==1) & (scores[:,1]>=scores[:,0]+.5)
    return dict(rows=len(rows),accuracy=float((y==top).mean()),actions=counts(y,top),
                initiation_accepts=int((ready & (y==1)).sum()),
                initiation_misses=int((~ready & (y==1)).sum()),
                invalid_proposals=int((ready & (y!=1)).sum()))


def train(folder,prefix,device="cuda",steps=600):
    a,val,novel,n,m=layouts(folder)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(SEED)
        net=nn.Sequential(nn.Linear(32,32),nn.ReLU(),nn.Linear(32,6)).to(device)
    x=torch.from_numpy(a[:,1:33].copy()).to(device)
    y=torch.from_numpy(a[:,-1].astype(np.int64)).to(device)
    freq=torch.bincount(y,minlength=6).float()
    if (freq==0).any() or steps<1:
        raise ValueError("Missing transport stage or gradient steps")
    opt=torch.optim.AdamW(net.parameters(),lr=.01,weight_decay=.001)
    loss_function=nn.CrossEntropyLoss(weight=freq.rsqrt())
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        loss=loss_function(net(x),y)
        loss.backward()
        opt.step()
    net.eval()
    path=prefix.with_suffix(".transport.bin")
    checkpoint=prefix.with_suffix(".transport.pt")
    with _atomic_file(path) as stream:
        stream.write(FORMAT)
        for p in net.parameters():
            values=p.detach().cpu().numpy().astype("<f4",copy=False)
            if not np.isfinite(values).all():
                raise ValueError("Invalid transport weights")
            stream.write(values.tobytes())
    with _atomic_file(checkpoint) as stream:
        torch.save(dict(format=FORMAT,seed=SEED,model=net.state_dict(),actions=ACTIONS,steps=steps),stream)
    result=dict(steps=steps, parameters=sum(p.numel() for p in net.parameters()), loss=float(loss.detach()),
                layouts=n, train_rows=len(a), validation_layouts=m,
                validation=evaluate(net,val,device), unseen=evaluate(net,val[novel],device),
                source=digest(folder/"transport.dat"), index=digest(folder/"cases.csv"),
                checkpoint=digest(checkpoint), sha256=digest(path), deployment="experimental")
    write(prefix.with_suffix(".transport.json"),result)
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("scenarios",type=Path)
    p.add_argument("prefix",type=Path)
    args=p.parse_args()
    torch.set_num_threads(1)
    print(train(args.scenarios,args.prefix))
