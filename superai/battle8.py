"""Bounded Ice training from the saved wide player with combat and miner protection."""

import argparse
import json
import msvcrt
from pathlib import Path
import re
import shutil

import numpy as np
import torch

import arena
import campaign
import difficulty_probe
from duel import digest, RUNS
import head_credit
import ice8
import ice_only
import league_pilot
import learner
import match_slots
import train


OUT = RUNS/"ice-battle"
PARENT = ice8.OUT/"v0003.bin"
FLAGS = (*ice8.FLAGS, "--decision-policy", "--battle-policy")
SEED = 6_410_000
LOGS = (("--influence","influence.csv"), ("--cash-log","cash.csv"),
        ("--squad-log","squad.csv"), ("--distress-log","distress.csv"))


def read(path):
    return json.loads(path.read_bytes())


def validate_parent():
    state = read(ice8.OUT/"state.json")
    metrics = read(PARENT.with_suffix(".json"))["metrics"]
    if (metrics["version"]!=3 or metrics["parameters"]!=ice8.PARAMETERS
            or state["history"][2]!=metrics or metrics["sha256"]!=digest(PARENT)
            or metrics["book_sha256"]!=digest(PARENT.with_suffix(".book"))
            or state["version"]==3 and state["checkpoint_sha256"]!=digest(PARENT.with_suffix(".pt"))):
        raise ValueError("The saved Ice 8M v0003 parent has changed")
    return metrics


class BattleLearner(ice8.IceLearner):
    def warm_start(self, path):
        # Same width as the parent. Resume its optimizer, shuffling RNG and update count.
        baseline = validate_parent()
        if Path(path)!=PARENT.with_suffix(".pt"):
            raise ValueError("Expected the saved 8M checkpoint")
        self.load(path)
        if (self.updates!=baseline["updates"] or not self.optimizer.state
                or any(g["lr"]!=ice8.RATE for g in self.optimizer.param_groups)):
            raise ValueError("Incomplete parent optimizer or unexpected learning rate")

    def export(self, path):
        super().export(path)
        if Path(path).name=="v0000.bin" and digest(path)!=digest(PARENT):
            raise RuntimeError("Parent export differs from the deployed v0003 weights")


def attach_trace(folder, row, episode):
    """Bind the sidecar before the worker publishes its result, without a shared job queue."""
    raw = arena._results(folder)
    if (row["kind"]!="brutal" or row["enemy"]!="native-brutal" or row["map"]!="ice"
            or difficulty_probe.check_adjudication(raw,"brutal",arena.FRAME_LIMIT)!=row["score"]
            or raw["seed"]!=row["seed"] or raw["stateHash"]!=row["stateHash"]
            or raw["gameTimeFrames"]!=row["frames_played"]
            or raw["bots"]!={"p1":"Learner","p2":"native-brutal"}
            or row["score"]>=.5 and row["verified"] is not True):
        raise ValueError("Mismatch between the training result and native Brutal match")
    cfg = read(folder/"duel.json")
    args = cfg["bots"]["Learner"]["args"]
    if (cfg["shroud"] is not True or cfg["maxFrames"]!=arena.FRAME_LIMIT or cfg["map"]!=ice_only.ROOM[0]
            or any(args.count(flag)!=1 for flag in (*FLAGS,"--sample","--seed"))
            or int(args[args.index("--seed")+1])!=(row["seed"] ^ 0x39A40DB3)
            or any(args.count(flag)!=1 or Path(args[args.index(flag)+1])!=folder/name for flag,name in LOGS)):
        raise ValueError("Unexpected training controller, seed or telemetry location")
    sidecar = folder/"influence.csv"
    trace = league_pilot.trace_digests(folder,args)
    gate = league_pilot.read_influence(sidecar,episode,row["frames_played"])
    if digest(sidecar)!=trace["influence"]:
        raise ValueError("Influence log changed during validation")
    row["telemetry"] = dict(steps=digest(folder/"steps.dat"), **trace,
                            **{Path(name).stem:digest(folder/name) for _,name in LOGS[1:]})
    row["head_counts"] = gate.sum(0).tolist()
    row["actor_steps"] = int(gate.any(axis=1).sum())
    episode["head_active"] = gate


class BattleIce(ice8.FixedIce):
    learner = BattleLearner
    credit = "observed-orders-v1"

    def settings(self):
        return dict(super().settings(), flags=list(FLAGS), source_version=3, source_run="ice-8m",
                    source_binary=digest(PARENT), battle_actor=self.reader["actor"], controller=self.credit, gae_lambda=learner.GAE_LAMBDA,
                    ice_blocks=3, frame_limit=arena.FRAME_LIMIT)

    def prepare(self, player, path, seed):
        super().prepare(player,path,seed)
        player["args"].extend(FLAGS[len(ice8.FLAGS):])
        for flag,name in LOGS:
            player["args"].extend((flag,str(path.parent/name)))
        player["record_episode"]=attach_trace

    @staticmethod
    def fit(net, episodes):
        gates = np.concatenate([ep["head_active"] for ep in episodes])
        if not gates.any() or any(not np.array_equal(ep["policy_active"],ep["head_active"].any(1))
                                  for ep in episodes):
            raise ValueError("Missing usable controller credit")
        disabled = tuple(int(i) for i in np.flatnonzero(~gates.any(0)))
        stats = head_credit.fit(net, episodes, disabled=disabled)
        if stats["head_counts"]!=gates.sum(0).tolist():
            raise RuntimeError("Measured influence and PPO gates differ")
        for name in ("entropy","approx_kl","clip_fraction"):
            stats["active_"+name] = stats[name]*stats["steps"]/stats["actor_steps"]
        stats["influence_fraction"]=stats["actor_steps"]/stats["steps"]
        return stats


def run(actor, rounds, minutes, workers, resume):
    if (not 1<=workers<=match_slots.WORKERS or not 1<=rounds<=24 or not 0<minutes<=120
            or arena.FRAME_LIMIT!=60_000 or arena.MAPS["ice"]!=ice_only.ROOM):
        raise ValueError("Invalid local budget or modified Ice rules")
    with (arena.RUNTIME/"campaign.lock").open("a+b") as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        if campaign.trainer() is not None:
            raise RuntimeError("A legacy training session is still active")
        journal = OUT/"state.json"
        existing=journal.is_file()
        if existing and not resume:
            raise ValueError("Use --resume to continue the existing battle run")
        if actor is None and existing:
            actor=Path(read(journal)["settings"]["battle_actor"])
        if actor is None:
            raise ValueError("Specify the new --actor on the first launch")
        actor=actor.resolve(strict=True)
        if (actor.name!="frontier-io.exe" or actor.parent.parent!=arena.RUNTIME/"campaign-io"
                or not re.fullmatch("[0-9a-f]{10}",actor.parent.name)
                or b"--battle-policy" not in actor.read_bytes()):
            raise ValueError("Expected the isolated battle-policy actor")
        validate_parent()
        fixed=BattleIce(actor,PARENT)
        if existing and read(journal)["settings"]["player"]!=fixed.reader["sha"]:
            raise RuntimeError("A different player owns these battle checkpoints")
        if not torch.cuda.is_available() or shutil.disk_usage(RUNS).free<20*2**30:
            raise RuntimeError("CUDA or checkpoint disk space unavailable")
        if existing and resume:
            (OUT/"STOP").unlink(missing_ok=True)
        start=read(journal)["version"] if existing else 0
        print("Ice Battle 8M", "resume" if existing else "from Ice v0003",
              "|",workers,"workers |",rounds,"rounds of 42 |",torch.cuda.get_device_name(),flush=True)
        train.train(argparse.Namespace(
            out=OUT,resume=existing,fixed=fixed,init=None if existing else PARENT.with_suffix(".pt"),
            actor=actor,book=PARENT.with_suffix(".book"),side=6,seed=SEED,batch=14,ice_blocks=3,
            workers=workers,minutes=minutes,rounds=rounds,streaming=False,device="cuda",demos=12,
            curriculum=True,evolve=True,ice_focus=True,ice_only=True,exploit=None,specialist=None))
        if read(journal)["version"]<=start:
            raise SystemExit("Stopped without committing a new training round")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--actor",type=Path)
    p.add_argument("--rounds",type=int,default=6)
    p.add_argument("--workers",type=int,default=match_slots.WORKERS)
    p.add_argument("--minutes",type=float,default=120)
    p.add_argument("--resume",action="store_true")
    a=p.parse_args()
    run(a.actor,a.rounds,a.minutes,a.workers,a.resume)
