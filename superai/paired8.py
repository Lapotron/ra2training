"""Protected Ice self-play. Two current seats can learn from one verified game."""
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
import retention
import stall_cost
import selfplay8 as sp
import train

OUT=duel.RUNS/"ice-pairs"
PARENT=sp.OUT/"v0003.bin"
PARENT_SHA="6bc553ca5c0bda9004d84a4f076434fc5e48035d5aafd8d25e1d544d77d1a65b"
CHECKPOINT="e227dae94f22167278d658c209b4a485cdf621fa9357dd1365a19fa6de2e85bf"
ACTOR=arena.RUNTIME/"campaign-io/8879110614/frontier-io.exe"
ACTOR_SHA="3e3c62d22c0c889be6be79b6668fa813757b4178455cbc599695bb1a5be12842"
STYLES=("standard","bunker","tech","cover")
SEED=7_610_000
BATCH=32
digest=duel.digest
read=sp.read


def parent():
    original=sp.parent()
    state=read(sp.OUT/"state.json")
    if (state["version"]<3 or state["settings"]["source_binary"]!=original["sha256"]
            or digest(ACTOR)!=ACTOR_SHA or digest(PARENT)!=PARENT_SHA
            or digest(PARENT.with_suffix(".pt"))!=CHECKPOINT
            or digest(PARENT.with_suffix(".book"))!=original["book_sha256"]):
        raise ValueError("Changed self-play parent, book or controller")
    for v in (1,2,3):
        model=train.policy_path(sp.OUT,v)
        m=state["history"][v-1]
        if (read(model.with_suffix(".json"))["metrics"]!=m or m["sha256"]!=digest(model)
                or m["verified_games"]!=m["episodes"] or m["episodes"]!=32
                or m["book_sha256"]!=original["book_sha256"]):
            raise ValueError("Incomplete parent history")
    return state


class PairedLearner(ice8.IceLearner):
    def warm_start(self,path):
        if Path(path)!=PARENT.with_suffix(".pt") or digest(path)!=CHECKPOINT:
            raise ValueError("Expected the verified self-play checkpoint")
        self.load(path)
        if (self.updates!=parent()["history"][2]["updates"] or not self.optimizer.state
                or any(g["lr"]!=ice8.RATE for g in self.optimizer.param_groups)):
            raise ValueError("Missing optimizer state")

    def export(self,path):
        super().export(path)
        if Path(path).name=="v0000.bin" and digest(path)!=PARENT_SHA:
            raise ValueError("Changed initial policy")


def fixture(version,index):
    if version<0 or index//BATCH!=version:
        raise ValueError("Unexpected paired match index")
    i=index%BATCH
    if i<16:
        # A mirror already yields both starts. Use a different seed for every
        # match and cover every ordered pair of opening scripts exactly once.
        a,b=divmod(i,4)
        seed=i
        swap=bool((a+b+version)%2)
        source,v=OUT,version
        style,other=STYLES[b],STYLES[(a+version)%4]
    else:
        # Under an older opponent only one trajectory is on-policy. Play
        # each fixture in both orientations to retain balanced seat coverage.
        j,reverse=divmod(i-16,2)
        seed=16+j
        swap=bool(reverse)
        style=STYLES[j%4]
        other=STYLES[(j+1+j//4+version)%4]
        if j<4 or version==0:
            source,v=sp.OUT,1+((j+j//4+version)%2)
        else:
            source,v=OUT,version-1-((j-4)%min(version,4))
    return dict(kind="selfplay",map="ice",seed=SEED+100000+24*version+seed,swap=swap,
                enemy="Snapshot",enemy_side=6,enemy_run=source.name,enemy_version=v,
                style=style,enemy_style=other)


def mirror(game,version):
    return game["enemy_run"]==OUT.name and game["enemy_version"]==version


def style_flags(style):
    if style not in STYLES:
        raise ValueError("Unknown opening")
    return [] if style=="standard" else ["--human-"+style]


def attach(folder,row,ep,*,game,players,pins,dual):
    sp.bind(folder,row,ep,game=game,players=players,pins=pins)
    if dual!=(pins["policy"]==pins["enemy_policy"]):
        raise ValueError("Only the current policy may provide a second trajectory")
    for i,seat in enumerate(players):
        args=seat["args"]
        expected=style_flags(game["enemy_style" if i else "style"])
        if (args.count("--sample")!=1 or args.count("--seed")!=1 or
                int(args[args.index("--seed")+1])!=game["seed"]^(sp.OTHER if i else sp.LEARNER)
                or [a for a in args if a.startswith("--human-")]!=expected
                or any(args.count(f)!=1 for f in sp.FLAGS)):
            raise ValueError("Changed opening or sampling stream")
        for flag,name in (("--rollout","mirror.dat" if i else "steps.dat"),
                          ("--influence","mirror-influence.csv" if i else "influence.csv")):
            if i and not dual:
                if flag in args:
                    raise ValueError("Historical trajectory requested")
            elif args.count(flag)!=1 or Path(args[args.index(flag)+1])!=folder/name:
                raise ValueError("Invalid trajectory path")
    row["stalls"]=stall_cost.inspect(folder/"squad.csv",row["telemetry"]["squad"],ep,row["frames_played"])
    ep["stalls"]=row["stalls"]
    if not dual:
        return
    seat="p1" if row["seat"]=="p2" else "p2"
    raw=arena._results(folder)
    score=.5 if raw.get("winner") is None else float(raw["winner"]==seat)
    if raw["bots"][seat]!="Snapshot" or score!=1-row["score"]:
        raise ValueError("Wrong mirror seat or terminal score")
    data,sidecar=folder/"mirror.dat",folder/"mirror-influence.csv"
    other=duel.read_steps(data,score)
    heads=league_pilot.read_influence(sidecar,other,row["frames_played"])
    steps=digest(data)
    if steps==row["telemetry"]["steps"]:
        raise ValueError("Repeated identical rollout")
    row["mirror"]=dict(steps=steps,influence=digest(sidecar),seat=seat,score=score,
                       decisions=len(heads),actor_steps=int(heads.any(1).sum()),head_counts=heads.sum(0).tolist())
    other.update(head_active=heads,policy_active=heads.any(1))
    squad=folder/"mirror-squad.csv"
    args=players[1]["args"]
    if args.count("--squad-log")!=1 or Path(args[args.index("--squad-log")+1])!=squad:
        raise ValueError("Missing mirror squad trace")
    row["mirror"]["squad"]=digest(squad)
    other["stalls"]=stall_cost.inspect(squad,row["mirror"]["squad"],other,row["frames_played"])
    row["mirror"]["stalls"]=other["stalls"]
    ep["mirror"]=other


def validate(rows,version,first,policy,expected):
    if len(rows)!=BATCH or first!=version*BATCH:
        raise ValueError("Partial batch or incorrect position")
    seen=set()
    for i,row in enumerate(rows,first):
        g=fixture(version,i)
        dual=mirror(g,version)
        if (any(row[k]!=v for k,v in g.items()) or row["verified"] is not True or
                row["policy"]!=policy or row["enemy_policy"]!=expected(g) or
                row["seat"]!=("p2" if g["swap"] else "p1") or row["score"] not in (0,.5,1)
                or dual!=("mirror" in row) or dual!=(policy==row["enemy_policy"])):
            raise ValueError("Unverified match or changed opponent")
        if dual:
            partner=row["mirror"]
            if (partner["seat"]!=("p1" if g["swap"] else "p2") or partner["score"]!=1-row["score"]
                    or partner["decisions"]!=(row["frames_played"]+127)//128):
                raise ValueError("Invalid additional seat")
            seen.add(partner["steps"])
        seen.add(row["telemetry"]["steps"])
    if len(seen)!=48:
        raise ValueError("Repeated or missing trajectory")

class PairedIce(battle8.BattleIce):
    learner=PairedLearner

    @staticmethod
    def round_reserve(state):
        # Reuse recent wall times to avoid playing an entire partial batch
        # at the end of a session. A hard timeout remains in the match host.
        recent=state["history"][-3:]
        return round(max((m["collect_s"]+m["learn_s"] for m in recent),default=0)+15)

    def __init__(self):
        meta=parent()
        super().__init__(ACTOR,PARENT)
        self.book_sha=meta["history"][2]["book_sha256"]
        self.prior={i:meta["history"][i-1]["sha256"] for i in (1,2,3)}
        self.runner=battle_host.binding(0)["play"]["host"]
        self.guard=None

    def settings(self):
        import anchor_check
        return dict(super().settings(),source_run=sp.OUT.name,source_binary=PARENT_SHA,
                    source_version=3,flags=list(sp.FLAGS),ice_blocks=1,selfplay=True,
                    styles={style:style_flags(style) for style in STYLES},rival_weights=list(self.prior.values()),
                    schedule="dual-16-past-16-v1",trainer_sha=digest(__file__),view_host=self.runner,
                    guard_sha=digest(retention.__file__),trace_sha=digest(anchor_check.__file__),
                    verifier_sha=digest(sp.__file__),stall_sha=digest(stall_cost.__file__),
                    stall_penalty=stall_cost.PENALTY,stall_limit=stall_cost.MAX_WINDOWS,verify_every_game=True)

    def load_guard(self):
        import anchor_check
        # The guard retains only action distributions and player observations.
        # No old action or return is passed to the learner.
        reference=self.learner("cuda",SEED).load(sp.PARENT.with_suffix(".pt"))
        initial=self.learner("cuda",SEED).load(PARENT.with_suffix(".pt"))
        self.guard=retention.Guard(anchor_check.history(),reference,initial)
        print("Guard active decisions",self.guard.active.sum(0).tolist(),"limits",self.guard.caps,flush=True)

    def prepare(self,player,path,seed):
        super().prepare(player,path,seed)
        player["args"].extend(sp.rapid8.FLAGS)
        player["match_runner"]=sp.checked_match

    def expected(self,state,game):
        v=game["enemy_version"]
        if game["enemy_run"]==sp.OUT.name:
            return self.prior[v]
        if game["enemy_run"]!=OUT.name or not 0<=v<=state["version"]:
            raise ValueError("Unknown snapshot")
        return state["history"][v-1]["sha256"] if v else PARENT_SHA

    def selfplay_opponent(self,p,folder,state,version,index):
        game=fixture(version,index)
        dual=mirror(game,version)
        root=sp.OUT if game["enemy_run"]==sp.OUT.name else OUT
        path=train.policy_path(root,game["enemy_version"])
        expected=self.expected(state,game)
        if (state["version"]!=version or digest(path)!=expected or
                digest(path.with_suffix(".book"))!=self.book_sha):
            raise ValueError("Snapshot changed")
        self.checkpoint=Path(p["args"][p["args"].index("--model")+1]).with_suffix(".pt")
        self.checkpoint_sha=state["checkpoint_sha256"]
        args=p["args"]
        args[args.index("--seed")+1]=str(game["seed"]^sp.LEARNER)
        args.extend(style_flags(game["style"]))
        q=duel.player(path,6,name="Snapshot",seed=game["seed"]^sp.OTHER,
                      rollout=folder/"mirror.dat" if dual else None)
        q["exe"]=p["exe"]
        q["args"].extend([*sp.FLAGS,"--book",str(folder/"sample.book"),
                          "--short-game",str(folder/"mirror-sales.txt"),*style_flags(game["enemy_style"])])
        if dual:
            q["args"].extend(["--influence",str(folder/"mirror-influence.csv"),
                              "--squad-log",str(folder/"mirror-squad.csv")])
        pins=dict(policy=state["sha256"],enemy_policy=expected,book=self.book_sha,actor=self.reader["sha"])
        players=[{k:seat[k] for k in ("bot","exe","side","args")} for seat in (p,q)]
        p["record_episode"]=partial(attach,game=game,players=players,pins=pins,dual=dual)
        return q,game["seed"],game["swap"]

    def validate_selfplay(self,state,version,first,rows):
        if state["version"]!=version:
            raise ValueError("Stale batch")
        validate(rows,version,first,state["sha256"],partial(self.expected,state))

    def fit(self,net,episodes):
        if self.guard is None or digest(self.checkpoint)!=self.checkpoint_sha:
            raise ValueError("Missing guard or previous checkpoint")
        games=[{k:v for k,v in ep.items() if k!="mirror"} for ep in episodes]
        games.extend(ep["mirror"] for ep in episodes if "mirror" in ep)
        if len(episodes)!=BATCH or len(games)!=48:
            raise ValueError("Expected 32 verified matches and 48 seat trajectories")
        games=[stall_cost.apply(ep,ep["stalls"]) for ep in games]
        def restore():
            if digest(self.checkpoint)!=self.checkpoint_sha:
                raise ValueError("Previous checkpoint changed before retry")
            net.load(self.checkpoint)
        stats=retention.guarded_fit(net,battle8.BattleIce.fit,games,self.guard,restore)
        stats.update(trajectories=len(games),episodes=len(episodes),
                     stalled_cells=sum(ep["stalls"]["stalled_cells"] for ep in games),
                     penalized_windows=sum(len(ep["stalls"]["windows"]) for ep in games),
                     stall_cost=sum(ep["stalls"]["cost"] for ep in games),
                     extra_decisions=sum(len(ep["x"]) for ep in games[len(episodes):]))
        return stats

    @staticmethod
    def teach(net,path,rows):
        return dict(sp.SelfIce.teach(net,path,rows),distinct_seeds=len({g["seed"] for g in rows}),
                    styles={k:sum(g["style"]==k for g in rows) for k in STYLES})


def budget(rounds,minutes,workers):
    if (not 1<=workers<=match_slots.WORKERS or not 1<=rounds<=128 or not 0<minutes<=480 or
            arena.FRAME_LIMIT!=50000 or arena.MAPS["ice"]!=ice_only.ROOM):
        raise ValueError("Invalid budget or Ice rules")


def run(rounds=1,minutes=30,workers=32,resume=False):
    budget(rounds,minutes,workers)
    with (arena.RUNTIME/"campaign.lock").open("a+b") as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        if campaign.trainer() is not None:
            raise RuntimeError("Training is already running")
        if not torch.cuda.is_available() or shutil.disk_usage(OUT.parent).free < 20*2**30:
            raise RuntimeError("CUDA or disk unavailable")
        torch.set_num_threads(2)
        fixed=PairedIce()
        fixed.load_guard()
        journal=OUT/"state.json"
        exists=journal.is_file()
        if exists:
            if not resume:
                raise ValueError("Use --resume for the paired run")
            settings=read(journal)["settings"]
            if any(settings.get(k)!=v for k,v in fixed.settings().items()):
                raise ValueError("Changed paired training settings")
            (OUT/"STOP").unlink(missing_ok=True)
        start=read(journal)["version"] if exists else 0
        print("Ice paired self-play",start,"on",torch.cuda.get_device_name(),"32 matches per round",flush=True)
        train.train(argparse.Namespace(out=OUT,resume=exists,fixed=fixed,side=6,
            init=None if exists else PARENT.with_suffix(".pt"),actor=ACTOR,book=PARENT.with_suffix(".book"),
            seed=SEED,batch=BATCH,ice_blocks=1,workers=workers,minutes=minutes,rounds=rounds,streaming=False,
            device="cuda",demos=0,curriculum=True,evolve=True,ice_focus=True,ice_only=True,exploit=None,specialist=None))
        if read(journal)["version"]<=start:
            raise SystemExit("No paired update was committed")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume",action="store_true")
    parser.add_argument("--workers",type=int,default=32)
    parser.add_argument("--minutes",type=float,default=30,help="Time limit, at most 480 minutes")
    parser.add_argument("--rounds",type=int,default=1,help="Additional complete rounds, at most 128")
    run(**vars(parser.parse_args()))
