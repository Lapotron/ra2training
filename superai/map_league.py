"""Isolated PPO branch for the map-aware player. Never edits the reference league."""
import argparse
from functools import partial
from pathlib import Path
import shutil

import psutil
import torch

import arena
import country_league as country
import duel
import field_trial
import ice8
import map_memory
import paired8 as core
import paired_session
import remote_start
import train

OUT = duel.RUNS / "ice-map"
ACTOR = arena.RUNTIME / "campaign-io/175547c519/frontier-io.exe"
ACTOR_SHA = "6c1606196f0baa055d198194cae329174d8415fcd0e4b357067b494c4f075c64"
SEED = 81_610_000


def fixture(version, index):
    g = country.fixture(version,index)
    if g["enemy_run"] == core.OUT.name:
        g["enemy_run"] = OUT.name
    # Both starts of a frozen match see the same prior. Swap which countries
    # have the prior over time. A missing survey must also be a trained case.
    i = index % core.BATCH
    pair = i if i < 16 else (i-16)//2
    g.update(seed=g["seed"]-core.SEED+SEED, surveyed=bool((pair+version//2)%2))
    return g


class MapLearner(country.CountryLearner):
    def warm_start(self, checkpoint):
        self.load(checkpoint)
        if not self.optimizer.state or self.updates < 1:
            raise ValueError("Missing warm-start optimizer")
        self.initial_export = duel.digest(Path(checkpoint).with_suffix(".bin"))

    def export(self, path):
        ice8.IceLearner.export(self,path)
        if Path(path).name == "v0000.bin" and duel.digest(path) != self.initial_export:
            raise ValueError("Warm-start policy differs from parent")


class MapLeague(country.CountryLeague):
    learner = MapLearner

    def __init__(self, source, survey):
        super().__init__()
        self.source = Path(source)
        self.survey = Path(survey)
        field_trial.paired_models(core.ACTOR,self.source)
        base = core.read(core.OUT/"state.json")
        self.version = int(source.stem[1:])
        self.initial = base["history"][self.version-1]["sha256"]
        self.reader = ice8.FixedIce(ACTOR,self.source).reader
        if self.reader["sha"] != ACTOR_SHA or duel.digest(self.source) != self.initial:
            raise ValueError("Changed map player or warm start")
        self.memory = duel.digest(self.survey)
        if self.survey.name != self.memory+".survey":
            raise ValueError("Expected an immutable verified survey")
        self.parent = duel.digest(source.with_suffix(".pt"))
        if self.version == base["version"] and self.parent != base["checkpoint_sha256"]:
            raise ValueError("Unverified parent optimizer")

    def settings(self):
        return dict(super().settings(),source_run=core.OUT.name,source_version=self.version,
                    source_binary=self.initial,map_memory=self.memory,map_trainer=duel.digest(__file__),
                    schedule="map-16-mirror-16-frozen-v1",flags=[*core.sp.FLAGS,"--map-policy"])

    def expected(self,state,g):
        if g["enemy_run"] == core.sp.OUT.name:
            return self.prior[g["enemy_version"]]
        n = g["enemy_version"]
        if g["enemy_run"] != OUT.name or not 0 <= n <= state["version"]:
            raise ValueError("Unknown map league opponent")
        return state["history"][n-1]["sha256"] if n else self.initial

    def selfplay_opponent(self,p,folder,state,version,index):
        g = fixture(version,index)
        dual = index % core.BATCH < 16
        root = core.sp.OUT if g["enemy_run"] == core.sp.OUT.name else OUT
        model = train.policy_path(root,g["enemy_version"])
        expected = self.expected(state,g)
        if (state["version"] != version or duel.digest(model) != expected
                or duel.digest(model.with_suffix(".book")) != self.book_sha):
            raise ValueError("Opponent snapshot changed")
        self.checkpoint = train.policy_path(OUT,version).with_suffix(".pt")
        self.checkpoint_sha = state["checkpoint_sha256"]
        args = p["args"]
        args[args.index("--seed")+1] = str(g["seed"] ^ core.sp.LEARNER)
        q = duel.player(model,g["enemy_side"],name="Snapshot",seed=g["seed"] ^ core.sp.OTHER,
                        rollout=folder/"mirror.dat" if dual else None)
        q["exe"] = p["exe"]
        q["args"].extend([*core.sp.FLAGS,"--book",str(folder/"sample.book"),
                          "--short-game",str(folder/"mirror-sales.txt")])
        if dual:
            q["args"].extend(["--influence",str(folder/"mirror-influence.csv"),
                              "--squad-log",str(folder/"mirror-squad.csv")])
        for player,style in ((p,g["style"]),(q,g["enemy_style"])):
            player["args"].extend([*core.style_flags(style),"--map-policy"])
            if g["surveyed"]:
                player["args"].extend(["--map-memory",str(self.survey)])
        p["args"].extend(["--map-log",str(folder/"map.csv"),"--gem-log",str(folder/"gems.csv")])
        pins = dict(policy=state["sha256"],enemy_policy=expected,book=self.book_sha,actor=self.reader["sha"])
        players = [{k:seat[k] for k in ("bot","exe","side","args")} for seat in (p,q)]
        p["record_episode"] = partial(core.attach,game=g,players=players,pins=pins,dual=dual)
        return q,g["seed"],g["swap"]

    def validate_selfplay(self,state,version,first,rows):
        if (len(rows)!=32 or first!=version*32 or state["version"]!=version
                or state["country_league"]!=self.league_plan(state)
                or duel.digest(self.survey)!=self.memory or duel.digest(ACTOR)!=ACTOR_SHA):
            raise ValueError("Changed map, player or incomplete batch")
        seen = set()
        for i,r in enumerate(rows,first):
            g = fixture(version,i)
            dual = i % 32 < 16
            if (any(r[k]!=v for k,v in g.items()) or r["verified"] is not True
                    or r["policy"]!=state["sha256"] or r["enemy_policy"]!=self.expected(state,g)
                    or r["seat"]!=("p2" if g["swap"] else "p1") or r["score"] not in (0,.5,1)
                    or dual!=("mirror" in r) or dual!=(r["policy"]==r["enemy_policy"])):
                raise ValueError("Mismatched Ice map training game")
            if dual:
                partner=r["mirror"]
                if (partner["seat"]!=("p1" if g["swap"] else "p2") or partner["score"]!=1-r["score"]
                        or partner["decisions"]!=(r["frames_played"]+127)//128):
                    raise ValueError("Invalid on-policy mirror")
                seen.add(partner["steps"])
            seen.add(r["telemetry"]["steps"])
        if len(seen)!=48:
            raise ValueError("Missing or duplicated rollout")


def run(minutes,rounds,workers):
    core.budget(rounds,minutes,workers)
    with paired_session.claim("campaign.lock"):
        if not torch.cuda.is_available() or shutil.disk_usage(duel.RUNS).free<20*2**30:
            raise RuntimeError("CUDA and 20 GiB free space required")
        torch.set_num_threads(2)
        journal = OUT/"state.json"
        resume = journal.is_file()
        if resume:
            settings = core.read(journal)["settings"]
            version = settings["source_version"]
            survey = map_memory.ROOT/(settings["map_memory"]+".survey")
        else:
            version = core.read(core.OUT/"state.json")["version"]
            survey = map_memory.current()
            if survey is None:
                raise ValueError("Run the map player in practice first")
        source = train.policy_path(core.OUT,version)
        fixed = MapLeague(source,survey)
        fixed.load_guard()
        (OUT/"STOP").unlink(missing_ok=True)
        train.train(argparse.Namespace(out=OUT,resume=resume,fixed=fixed,side=6,
            init=None if resume else source.with_suffix(".pt"),actor=ACTOR,book=core.PARENT.with_suffix(".book"),
            seed=SEED,batch=32,ice_blocks=1,workers=workers,minutes=minutes,rounds=rounds,
            streaming=False,device="cuda",demos=0,curriculum=True,evolve=True,
            ice_focus=True,ice_only=True,exploit=None,specialist=None))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--minutes",type=float,default=90)
    parser.add_argument("--rounds",type=int,default=1)
    parser.add_argument("--workers",type=int,default=remote_start.workers(psutil.cpu_count() or 1,
                                                                           psutil.virtual_memory().available))
    run(**vars(parser.parse_args()))
