"""On-policy Iraq self-play on Ice. Every learner game is replay-verified.

One version is fixed for a full rollout. Half the fixture pairs play a mirror of
that version, the rest face frozen historical snapshots. No snapshot trajectory
or evaluation game enters the learner. Only the learner's own observations do.
"""
import argparse
from functools import partial
import msvcrt
from pathlib import Path
import shutil

import torch

import arena
import battle8
import battle_host
import campaign
import duel
import ice8
import ice_only
import league_pilot
import match_slots
import rapid8
import train

OUT = duel.RUNS / "ice-selfplay"
PARENT = rapid8.OUT / "v0003.bin"
BATCH = 32
SEED = 7_210_000
OTHER = 0x201ACADE
LEARNER = 0x39A40DB3
FLAGS = (*battle8.FLAGS, *rapid8.FLAGS)
read = battle8.read
digest = duel.digest


def parent():
    state = read(rapid8.OUT/"state.json")
    metadata = read(PARENT.with_suffix(".json"))["metrics"]
    if (state["version"] != 3 or metadata != state["history"][2] or
            metadata["parameters"] != ice8.PARAMETERS or metadata.get("micro_enabled") or
            digest(PARENT) != state["sha256"] or state["sha256"] != metadata["sha256"] or
            digest(PARENT.with_suffix(".pt")) != state["checkpoint_sha256"] or
            digest(PARENT.with_suffix(".book")) != state["book_sha256"]):
        raise ValueError("Rapid v0003 warm-start inputs changed")
    return state


class SelfLearner(ice8.IceLearner):
    def warm_start(self, checkpoint):
        initial = parent()
        if Path(checkpoint) != PARENT.with_suffix(".pt"):
            raise ValueError("Expected the pinned Rapid learner")
        self.load(checkpoint)
        if (not self.optimizer.state or self.updates != initial["history"][2]["updates"] or
                any(g["lr"] != ice8.RATE for g in self.optimizer.param_groups)):
            raise ValueError("Missing optimizer state or unexpected learning rate")

    def export(self, path):
        super().export(path)
        if Path(path).name == "v0000.bin" and digest(path) != digest(PARENT):
            raise RuntimeError("Self-play warm start changed the Rapid weights")


def fixture(version, index):
    if version < 0 or index//BATCH != version:
        raise ValueError("Unexpected self-play index")
    pair, reverse = divmod(index, 2)
    group = pair % 4
    if group in (0, 2):
        branch, frozen = OUT, version
    elif group == 1 and version:
        # Rotate recent and older opponents with an equal number of games at each start.
        branch, frozen = OUT, version-1-((pair//4) % min(4,version))
    else:
        branch, frozen = rapid8.OUT, 1 + ((pair//4 + int(group == 3)) % 2)
    return dict(map="ice", seed=SEED + 100000 + pair, swap=bool(reverse),
                kind="selfplay", enemy="Snapshot", enemy_side=6,
                enemy_run=branch.name, enemy_version=frozen)


def opponent_file(g):
    root = {OUT.name:OUT, rapid8.OUT.name:rapid8.OUT}[g["enemy_run"]]
    return train.policy_path(root, g["enemy_version"])


def checked_match(*args, **kwargs):
    kwargs["verify"] = True
    return rapid8.cached_match(*args, **kwargs)


def bind(folder, row, episode, *, game, players, pins):
    # arena._config reverses two external actors when the starts swap. Use the
    # matching seat from the config, never interpret p1 as always the learner.
    if (any(row[k] != game[k] for k in ("kind","map","seed","swap","enemy","enemy_side")) or
            row["policy"] != pins["policy"] or not row["verified"]):
        raise ValueError("Mismatched learner rollout")
    claim = league_pilot.verify(folder, game, players, row)
    receipt = read(folder / battle_host.RECEIPT)
    if (not receipt["verified_at_return"] or receipt["fault"] or
            receipt["actors"] != {"Learner":pins["actor"],"Snapshot":pins["actor"]} or
            receipt["replay"] != claim["evidence"]["match/replays/round-1.json"] or
            receipt["verification"] != claim["evidence"]["verify.log"] or
            receipt["state"] != row["stateHash"] or claim["seat"] != ("p2" if game["swap"] else "p1")):
        raise ValueError("Incomplete stock replay receipt")
    for seat, key in zip(players, ("policy","enemy_policy"),strict=True):
        args=seat["args"]
        if digest(args[args.index("--model")+1]) != pins[key] or digest(args[args.index("--book")+1]) != pins["book"]:
            raise ValueError("Frozen model or opening changed")
    heads=league_pilot.read_influence(folder/"influence.csv",episode,row["frames_played"])
    if digest(folder/"influence.csv") != claim["influence"]:
        raise ValueError("Changed decision influence")
    telemetry={Path(name).stem:digest(folder/name) for flag,name in battle8.LOGS}
    telemetry.update(steps=claim["trajectory"], replay=receipt["replay"],verification=receipt["verification"])
    row.update(game,enemy_policy=pins["enemy_policy"], seat=claim["seat"],
               replay=telemetry["replay"], verification=telemetry["verification"], telemetry=telemetry,
               actor_steps=int(heads.any(axis=1).sum()),head_counts=heads.sum(0).tolist())
    episode["head_active"]=heads


class SelfIce(battle8.BattleIce):
    learner=SelfLearner

    def __init__(self):
        state=parent()
        super().__init__(Path(state["settings"]["battle_actor"]),PARENT)
        if self.reader["sha"] != state["settings"]["player"]:
            raise ValueError("Changed campaign executable")
        self.prior={v:state["history"][v-1]["sha256"] for v in (1,2,3)}
        self.book_sha=state["book_sha256"]
        self.runner=battle_host.binding(0)["play"]["host"]

    def settings(self):
        return dict(super().settings(),source_run="ice-rapid",source_binary=self.prior[3],
                    source_version=3,flags=list(FLAGS),ice_blocks=1, selfplay=True,
                    rival_weights=list(self.prior.values()),schedule="paired-snapshots-v1",
                    trainer_sha=digest(__file__),view_host=self.runner,verify_every_game=True)

    def prepare(self, player, path, seed):
        super().prepare(player,path,seed)
        player["args"].extend(rapid8.FLAGS)
        player["match_runner"]=checked_match

    def expected(self,state,game):
        v=game["enemy_version"]
        if game["enemy_run"]==rapid8.OUT.name:
            return self.prior[v]
        if not 0<=v<=state["version"]:
            raise ValueError("Future snapshot")
        return state["history"][v-1]["sha256"] if v else self.prior[3]

    def selfplay_opponent(self,p,folder,state,version,index):
        g=fixture(version,index)
        path=opponent_file(g)
        sha=self.expected(state,g)
        if (state["version"]!=version or digest(path)!=sha or
                digest(path.with_suffix(".book"))!=self.book_sha):
            raise ValueError("Changed self-play opponent")
        # Both orientations use the same environment seed and per-role RNG.
        args=p["args"]
        args[args.index("--seed")+1]=str(g["seed"] ^ LEARNER)
        q=duel.player(path,6,name="Snapshot",seed=g["seed"] ^ OTHER)
        q["exe"]=p["exe"]
        q["args"].extend([*FLAGS,"--book",str(folder/"sample.book"),
                          "--short-game",str(folder/"mirror-sales.txt")])
        pins=dict(policy=state["sha256"],enemy_policy=sha,book=self.book_sha,actor=self.reader["sha"])
        actors=[{k:seat[k] for k in ("bot","exe","side","args")} for seat in (p,q)]
        p["record_episode"]=partial(bind,game=g,players=actors,pins=pins)
        return q,g["seed"],g["swap"]

    def validate_selfplay(self,state,version,first,rows):
        if len(rows)!=BATCH or first!=BATCH*version or state["version"]!=version:
            raise ValueError("Incomplete self-play batch")
        for i,r in enumerate(rows,first):
            g=fixture(version,i)
            if (any(r[k]!=v for k,v in g.items()) or not r["verified"] or
                    r["enemy_policy"]!=self.expected(state,g) or r["policy"]!=state["sha256"]
                    or r["seat"]!=("p2" if g["swap"] else "p1")
                    or r["score"] not in (0,.5,1)):
                raise ValueError("Unexpected self-play fixture")

    @staticmethod
    def teach(net,path,rows):
        groups={}
        for r in rows:
            group="mirror" if r["enemy_policy"]==r["policy"] else "history"
            wdl=groups.setdefault(group,[0,0,0])
            wdl[(1,.5,0).index(r["score"])]+=1
        return dict(selfplay_wdl=groups,opponent_count=len({r["enemy_policy"] for r in rows}))


def run(rounds=3,minutes=90,workers=match_slots.WORKERS,resume=False):
    if (not 1<=workers<=match_slots.WORKERS or not 1<=rounds<=24 or not 0<minutes<=120 or
            arena.FRAME_LIMIT!=60000 or arena.MAPS["ice"]!=ice_only.ROOM):
        raise ValueError("Invalid budget or Ice rules")
    with (arena.RUNTIME/"campaign.lock").open("a+b") as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        if campaign.trainer() is not None:
            raise RuntimeError("Training is already running")
        if not torch.cuda.is_available() or shutil.disk_usage(OUT.parent).free < 20*2**30:
            raise RuntimeError("CUDA or disk space unavailable")
        fixed=SelfIce()
        journal=OUT/"state.json"
        exists=journal.is_file()
        if exists:
            if not resume:
                raise ValueError("Use --resume for the existing self-play run")
            state=read(journal)
            if any(state["settings"].get(k)!=v for k,v in fixed.settings().items()):
                raise ValueError("Self-play settings changed")
            (OUT/"STOP").unlink(missing_ok=True)
        today=read(journal)["version"] if exists else 0
        print(f"Ice self-play 8M | v{today:04d} | {workers} workers | {rounds} x {BATCH} games |",
              torch.cuda.get_device_name(),flush=True)
        train.train(argparse.Namespace(out=OUT,resume=exists,fixed=fixed,side=6,
            init=None if exists else PARENT.with_suffix(".pt"),actor=Path(fixed.reader["actor"]),
            book=PARENT.with_suffix(".book"),seed=SEED,batch=BATCH,ice_blocks=1,
            workers=workers,minutes=minutes,rounds=rounds,streaming=False,device="cuda",demos=0,
            curriculum=True,evolve=True,ice_focus=True,ice_only=True,exploit=None,specialist=None))
        if read(journal)["version"]<=today:
            raise SystemExit("Stopped without committing an update")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume",action="store_true")
    parser.add_argument("--workers",type=int,default=match_slots.WORKERS)
    parser.add_argument("--minutes",type=float,default=90)
    parser.add_argument("--rounds",type=int,default=3)
    run(**vars(parser.parse_args()))
