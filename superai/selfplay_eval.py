"""Independent paired Brutal comparison of a self-play checkpoint and its parent.

With --after-run, share the current pilot's time budget and stop request. No
resubmission, continued background service, training updates or promotion.
"""
import argparse
import msvcrt
from pathlib import Path
import time

import psutil
import arena
import duel
import field_trial
import selfplay8 as sp


def evaluation_window(live, started, goal, now, stop):
    if (stop or live["started"] != started or live["goal"] != goal or
            live["phase"] in {"failed","stopped"} or now >= started+live["budget_s"]):
        raise InterruptedError("Pilot stopped, changed or exceeded its budget")
    return live["phase"]=="complete" and live["current"]==goal


def wait_for_run():
    path=sp.OUT/"live.json"
    original=sp.read(path)
    started,goal=original["started"],original["goal"]
    print("Waiting for the active pilot through checkpoint",goal,flush=True)
    while True:
        live=sp.read(path)
        if evaluation_window(live,started,goal,time.time(),(sp.OUT/"STOP").exists()):
            break
        if not psutil.pid_exists(original["pid"]):
            raise InterruptedError("Trainer exited before committing the final round")
        time.sleep(5)
    remaining=started+original["budget_s"]-time.time()
    if remaining<300:
        raise TimeoutError("Insufficient remaining pilot budget for complete paired matches")
    return goal,time.monotonic()+remaining


def run(version,seed,cases=12,workers=24):
    if not 1<=cases<=48 or not 1<=workers<=32 or not 400000000<=seed<=499999900:
        raise ValueError("Use a separate development seed range and a bounded pool")
    if version is None:
        version,deadline=wait_for_run()
    else:
        deadline=time.monotonic()+1800
    with (arena.RUNTIME/"campaign.lock").open("a+b") as lock:
        # The trainer writes final telemetry just after publishing 'complete'.
        lock.seek(0)
        msvcrt.locking(lock.fileno(),msvcrt.LK_LOCK,1)
        if (sp.OUT/"STOP").exists():
            raise InterruptedError("Stopped before evaluation")
        model=sp.OUT/f"v{version:04d}.bin"
        source=sp.parent()
        actor=Path(source["settings"]["battle_actor"]).resolve(strict=True)
        print("Testing",model,"against the parent on",cases,"fresh Ice fixtures",flush=True)
        result=field_trial.run(actor,["base","selfplay"],seed,cases,workers,0,
                               challenger=model,deadline=deadline)
        summary=sp.read(result/"summary.json")
        scores=sp.read(result/"outcomes.json")
        record=dict(version=version,seed=seed,model=duel.digest(model),parent=duel.digest(sp.PARENT),
                    root=str(result),summary=summary["summary"],verified_games=scores["verified_games"],
                    plan_sha256=scores["plan_sha256"],automatic_promotion=False)
        folder=sp.OUT/"evaluations"
        folder.mkdir(exist_ok=True)
        duel.write(folder/f"v{version:04d}-{result.name}.json",record)
        print("Paired comparison saved",result,flush=True)
        return record


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    mode=p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--after-run",action="store_true")
    mode.add_argument("--version",type=int)
    p.add_argument("--seed",type=int,required=True)
    p.add_argument("--cases",type=int,default=12)
    p.add_argument("--workers",type=int,default=24)
    args=p.parse_args()
    run(args.version,args.seed,args.cases,args.workers)
