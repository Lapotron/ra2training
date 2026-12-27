"""Time-bounded Ice country league. Can join an already running paired pilot."""
import argparse
import json
import math
from contextlib import contextmanager
import msvcrt
import os
import shutil
import threading
import time
import traceback

import psutil
import torch

import country_league
import duel
import paired8 as core
import train


def schedule(started,end):
    # Separate matches, on the same time budget and with no promotion.
    if end-started < 3600:
        return []
    return [*range(7200,int(end-started)-1200,7200),int(end-started)-900]


def fresh_seed(first):
    used=set()
    for path in (duel.RUNS/"field-trials").glob("*/plan.json"):
        plan=core.read(path)
        rows=plan.get("fixtures",plan.get("games"))
        if not isinstance(rows,list):
            raise ValueError("Unknown field trial format")
        used.update(r["seed"] for r in rows)
    while used.intersection(range(first,first+12)):
        first+=100
    if first>499999900:
        raise ValueError("Development seeds exhausted")
    return first


@contextmanager
def claim(name,wait=False):
    with (core.arena.RUNTIME/name).open("a+b") as f:
        f.seek(0)
        msvcrt.locking(f.fileno(),msvcrt.LK_LOCK if wait else msvcrt.LK_NBLCK,1)
        try:
            yield
        finally:
            f.seek(0)
            msvcrt.locking(f.fileno(),msvcrt.LK_UNLCK,1)


class Session:
    def __init__(self,root,minutes,workers,rounds,join):
        self.root=root
        self.stop=root/"STOP"
        self.live=root/"live.json"
        self.journal=root/"state.json"
        self.path=root/"session8h.json"
        self.workers,self.rounds=workers,rounds
        self.original=core.read(self.live) if join else None
        if join and self.original["pid"]!=join:
            raise ValueError("A different trainer is active")
        self.started=self.original["started"] if join else time.time()
        self.end=self.started+minutes*60
        self.deadline=time.monotonic()+(self.end-time.time())
        self.checks=[self.started+t for t in schedule(self.started,self.end)]
        self.stop_thread=threading.Event()
        self.lock=threading.Lock()
        self.record=dict(pid=os.getpid(),created=psutil.Process().create_time(),
                         started=self.started,end=self.end,version=core.read(self.journal)["version"],
                         workers=workers,evaluations=[],evaluation_errors=[],phase="joining" if join else "training")

    def publish(self,**fields):
        with self.lock:
            self.record.update(fields,updated=time.time(),next_check=self.checks[0] if self.checks else None)
            duel.write(self.path,self.record)
            if fields or not (self.root/"session8h-backup.json").exists():
                duel.write(self.root/"session8h-backup.json",self.record)

    def recover(self):
        """Recover an interrupted boot without charging downtime or resetting the budget."""
        if self.stop.exists():
            raise InterruptedError("A stop request is pending")
        live=core.read(self.live)
        boot=psutil.boot_time()
        if not live["started"]<=live["updated"]<boot<=self.started:
            raise ValueError("Recovery requires a prior boot")
        # A zero-filled status file was observed after a hard reset. If
        # necessary use a durable handoff with the same absolute deadline.
        prior=None
        candidates=[self.path,self.root/"session8h-backup.json"]
        candidates+=sorted(self.root.glob("league-*.json"),key=lambda p:p.stat().st_mtime,reverse=True)
        for p in candidates:
            try:
                item=core.read(p)
            except (OSError,ValueError):
                continue
            if p==self.path and item.get("phase") in ("complete","stopped","failed"):
                raise ValueError("This session ended normally or was stopped")
            if (item.get("started",math.inf)<=live["started"] and
                    abs(item.get("end",0)-live["started"]-live["budget_s"])<5 and
                    item.get("version",math.inf)<=self.record["version"]):
                prior=item
                break
        if prior is None:
            raise ValueError("Missing matching session clock")
        last=max(live["updated"],self.path.stat().st_mtime if self.path.exists() else 0,
                 self.journal.stat().st_mtime,prior.get("updated",0))
        stop=min(boot,last+30)
        budget=prior["end"]-prior["started"]+prior.get("active_before_s",0)
        spent=stop-prior["started"]+prior.get("active_before_s",0)
        if not 0<spent<budget<=28800.001:
            raise ValueError("No remaining session time")
        remaining=budget-spent
        self.end=self.started+remaining
        self.deadline=time.monotonic()+max(0,self.end-time.time())
        self.checks=[self.started+max(0,t-spent) for t in schedule(0,round(budget))
                     if prior.get("next_check") and
                     prior["started"]+max(0,t-prior.get("active_before_s",0))>=prior["next_check"]-.001]
        self.record.update(end=self.end,original_start=prior.get("original_start",prior["started"]),
                           active_before_s=spent,previous_pid=live["pid"],last_boot=boot,
                           evaluations=prior["evaluations"],evaluation_errors=prior["evaluation_errors"])
        archive=self.root/f"interruption-{int(boot)}-{os.getpid()}"
        archive.mkdir()
        for p in [self.live,self.path,self.root/"session8h-backup.json"]:
            if p.is_file():
                shutil.copy2(p,archive/p.name)
        (archive/"recovery.json").write_text(json.dumps(dict(self.record,scheduled=self.checks),indent=2))
        print("Prior active seconds",round(spent),"remaining",round(remaining),"s",flush=True)

    def retain_window(self,prior):
        if prior["end"]-prior["started"]>28800 or prior["end"]<=time.time():
            raise ValueError("Invalid or expired original session")
        self.started,self.end=prior["started"],prior["end"]
        self.deadline=time.monotonic()+self.end-time.time()
        self.checks=[self.started+t for t in schedule(self.started,self.end)
                     if prior.get("next_check") and self.started+t>=prior["next_check"]]
        self.record.update(started=self.started,end=self.end,previous_pid=prior["pid"],
                           evaluations=prior["evaluations"],evaluation_errors=prior["evaluation_errors"])

    def heartbeat(self):
        while not self.stop_thread.wait(15):
            self.publish()

    def join(self):
        if not self.original:
            if self.stop.exists():
                self.stop.unlink()
            return
        orig=self.original
        print("Joining pilot",orig["pid"],"at checkpoint",orig["goal"],flush=True)
        while True:
            live=core.read(self.live)
            if (any(live[k]!=orig[k] for k in ("pid","started","goal"))
                    or self.stop.exists() or time.monotonic()>=self.deadline):
                raise InterruptedError("Pilot changed, stopped or timed out")
            if live["phase"]=="complete" and live["current"]==orig["goal"]:
                break
            if live["phase"] in ("stopped","failed") or not psutil.pid_exists(orig["pid"]):
                raise RuntimeError("Pilot stopped without a committed handoff")
            time.sleep(3)
        if core.read(self.journal)["version"]!=orig["goal"]:
            raise ValueError("Mismatched handoff version")
        # The campaign lock is released after telemetry is persisted.

    def after_checkpoint(self,version,deadline):
        self.publish(version=version)
        if (not self.checks or time.time()<self.checks[0] or self.stop.exists()
                or self.deadline-time.monotonic()<330):
            return
        self.checks.pop(0)
        self.publish(phase="evaluating")
        try:
            import paired_eval
            seed=fresh_seed(476200000)
            print("Checking checkpoint",version,"against native Brutal. First seed",seed,flush=True)
            result=paired_eval.evaluate(version,seed,min(self.deadline,deadline,time.monotonic()+1200),
                                        workers=min(24,self.workers))
            self.publish(evaluations=[*self.record["evaluations"],result])
            print("Evaluation",result,flush=True)
        except Exception as exc:
            # A partial comparison never contributes a score or an update.
            traceback.print_exc()
            self.publish(evaluation_errors=[*self.record["evaluation_errors"],dict(version=version,error=str(exc))])
        finally:
            self.publish(phase="training")

    def train(self):
        self.join()
        with claim("campaign.lock",wait=True):
            if (self.stop.exists() or self.deadline<=time.monotonic() or
                    shutil.disk_usage(self.root).free<20*2**30):
                raise InterruptedError("Pause request, deadline or low disk")
            if core.campaign.trainer() is not None or not torch.cuda.is_available():
                raise RuntimeError("Another trainer is active or CUDA is unavailable")
            torch.set_num_threads(2)
            fixed=country_league.CountryLeague()
            fixed.load_guard()
            fixed.after_checkpoint=self.after_checkpoint
            version=core.read(self.journal)["version"]
            self.publish(version=version,phase="training")
            left=min(self.deadline-time.monotonic(),self.end-time.time())
            print("Resuming paired Ice",version,"for up to",round(left),"s",flush=True)
            if left<=fixed.round_reserve(core.read(self.journal)) or self.stop.exists():
                return
            train.train(argparse.Namespace(out=self.root,resume=True,fixed=fixed,side=6,
                init=None,actor=core.ACTOR,book=core.PARENT.with_suffix(".book"),
                seed=core.SEED,batch=core.BATCH,ice_blocks=1,workers=self.workers,minutes=left/60,
                rounds=self.rounds,streaming=False,device="cuda",demos=0,curriculum=True,evolve=True,
                ice_focus=True,ice_only=True,exploit=None,specialist=None))

    def run(self):
        print("Eight-hour maximum. Session end",time.ctime(self.end),flush=True)
        self.publish()
        worker=threading.Thread(target=self.heartbeat,daemon=True)
        worker.start()
        try:
            self.train()
            final=core.read(self.journal)["version"]
            self.publish(version=final,phase="stopped" if self.stop.exists() else "complete")
        except InterruptedError as exc:
            self.publish(phase="stopped",reason=str(exc))
        except BaseException as exc:
            self.publish(phase="failed",reason=str(exc))
            raise
        finally:
            self.stop_thread.set()
            worker.join(timeout=4)
            duel.write(self.root/f"league-{int(self.started)}-{os.getpid()}.json",self.record)


def switch_at_checkpoint(pid):
    """Coordinate a session update without restarting a match or resetting the clock."""
    root=core.OUT
    info=core.read(root/"session8h.json")
    live=core.read(root/"live.json")
    proc=psutil.Process(pid)
    if (info["pid"]!=pid or live["pid"]!=pid or abs(proc.create_time()-info["created"])>1
            or info["phase"]!="training" or live["phase"]!="collecting" or info["end"]<=time.time()):
        raise ValueError("Not the currently collecting session")
    stop=root/"STOP"
    marker=f"Hand off {pid} to {os.getpid()}"
    with stop.open("x",encoding="ascii") as f:
        f.write(marker)
    print("Waiting for current checkpoint",live["current"],flush=True)
    proc.wait(timeout=max(1,info["end"]-time.time()))
    after=core.read(root/"session8h.json")
    if (not stop.is_file() or stop.read_text(encoding="ascii")!=marker or after["pid"]!=pid
            or after["phase"]!="stopped" or after["version"]<live["current"]
            or after["version"]!=core.read(root/"state.json")["version"]):
        raise InterruptedError("Session handoff cancelled or no new checkpoint")
    return after,marker


def run(minutes=480,workers=32,rounds=128,join=None,handoff=None,recover=False):
    core.budget(rounds,minutes,workers)
    prior,marker=switch_at_checkpoint(handoff) if handoff else (None,None)
    with claim("paired-session.lock"):
        if not (core.OUT/"state.json").is_file():
            raise FileNotFoundError("Initialize a paired checkpoint with paired8.py first")
        if not join:
            live=core.read(core.OUT/"live.json")
            if live.get("phase") in ("starting","collecting","learning","paused") and psutil.pid_exists(live["pid"]):
                raise RuntimeError("Paired trainer already running")
        job=Session(core.OUT,minutes,workers,rounds,join)
        if recover:
            job.recover()
        if prior:
            job.retain_window(prior)
            if job.stop.read_text(encoding="ascii")!=marker:
                raise InterruptedError("New stop request during handoff")
        job.run()


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--minutes",type=float,default=480)
    parser.add_argument("--rounds",type=int,default=128)
    parser.add_argument("--workers",type=int,default=32)
    group=parser.add_mutually_exclusive_group()
    group.add_argument("--join",type=int,help="Finish the active pilot first and count its time")
    group.add_argument("--handoff",type=int,help="Resume this running session at its next full checkpoint")
    group.add_argument("--recover",action="store_true",help="Resume the remaining time after an unexpected reboot")
    run(**vars(parser.parse_args()))
