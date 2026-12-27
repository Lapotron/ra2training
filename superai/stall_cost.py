"""Small training-only cost for repeated, unproductive attempts to advance.

An Arena alias can change every callback. Follow the occupied cell and
unchanged health instead. Nothing about an opponent or hidden terrain is
inferred. Repetition alone, or inactivity during defense, is insufficient.
"""
import csv
from hashlib import sha256
from pathlib import Path

import numpy as np

PENALTY = .002
MAX_WINDOWS = 5
MOVE = ("march", "attack_march")
HEADER = ("frame,phase,tank,x,y,health,moving,dest_x,dest_y,current,in_range,command,"
          "target,target_type,target_x,target_y,core,ready").split(",")


def stalls(rows, actions, heads, frames):
    """Yield at most one cost per decision and one per continuous stationary cell."""
    n=(frames+127)//128
    if (actions.shape!=(n,4) or heads.shape!=(n,4) or heads.dtype!=np.bool_ or frames<=0):
        raise ValueError("Decision count or active heads disagree")
    # Require a repeat of the SAME influential tactical choice in two
    # consecutive decision windows. Ignore uncredited production choices.
    repeated=(heads[1:,2:] & heads[:-1,2:] & (actions[1:,2:]==actions[:-1,2:])).any(1)
    previous={}
    current={}
    tick=-16
    charged=set()
    attempts=0
    for r in rows:
        if len(r)!=len(HEADER):
            raise ValueError("Invalid squad telemetry")
        frame=int(r[0])
        if frame<tick or frame%16 or frame>=frames:
            raise ValueError("Out of order or incomplete squad log")
        if frame!=tick:
            previous,current=(current if frame==tick+16 else {}),{}
            tick=frame
        # Only non-engaged, healthy, motionless advancing vehicles. Never
        # penalize assembling, a defense, a target lock or any firing order.
        if (r[1]!="advance" or r[6]!="0" or r[9] or r[10]!="0" or r[12] or
                r[11] not in ("continue",*MOVE) or int(r[5])<65):
            continue
        cell=(r[3],r[4],r[5])
        if cell in current:
            current[cell]=None
            continue
        prior=previous.get(cell)
        if prior is None:
            prior=(frame,"",0,False)
        since,last,count,done=prior
        cmd=r[11]
        if cmd in MOVE:
            if cmd!=last:
                since,last,count,done=frame,cmd,0,False
            count+=1
            step=frame//128
            if not done and count>=3 and frame-since>=128:
                attempts+=1
                if step and repeated[step-1]:
                    charged.add(step)
                done=True
        current[cell]=since,last,count,done
    return attempts,sorted(charged)[:MAX_WINDOWS]


def inspect(path, digest, episode, frames):
    # The same receipt that binds the other sidecars must cover this log.
    path=Path(path)
    with path.open("rb") as stream:
        h=sha256()
        for block in iter(lambda:stream.read(1<<20), b""):
            h.update(block)
        if h.hexdigest()!=digest:
            raise ValueError("Changed squad trace")
    with path.open(encoding="utf-8",newline="") as stream:
        rows=csv.reader(stream,strict=True)
        if next(rows,None)!=HEADER:
            raise ValueError("Unexpected squad log schema")
        attempts,windows=stalls(rows,episode["a"],episode["head_active"],frames)
    return dict(stalled_cells=attempts,windows=windows,cost=len(windows)*PENALTY)


def apply(episode, report):
    # Native win/draw/loss, score, stock verifier and evaluation stay unchanged.
    windows=report["windows"]
    if (windows!=sorted(set(windows)) or len(windows)>MAX_WINDOWS or
            any(i<=0 or i>=len(episode["reward"]) for i in windows)
            or report["cost"]!=len(windows)*PENALTY):
        raise ValueError("Changed repetition attribution")
    rewards=episode["reward"].copy()
    if windows:
        rewards[windows]-=PENALTY
    return dict(episode,reward=rewards)
