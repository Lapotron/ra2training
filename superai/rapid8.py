"""Continue Ice Battle v0003 with faster collection and tactical imitation."""
import argparse
from contextlib import contextmanager, nullcontext
import csv
import msvcrt
from pathlib import Path
import re
import shutil
import statistics

import torch

import arena
import battle8
import battle_host
import campaign
import cuda_inference
from duel import RUNS, digest
import ice8
import ice_only
import match_slots
import micro_learning
import train

OUT = RUNS/"ice-rapid"
SOURCE = battle8.OUT/"v0003.bin"
FLAGS = ("--drone-policy","--intercept-policy")
EVENTS = ("infested","repair","isolate","finish","drone","capture","control")
read = battle8.read


def parent():
    state = read(battle8.OUT/"state.json")
    metrics = read(SOURCE.with_suffix(".json"))["metrics"]
    if (metrics != state["history"][2] or metrics["version"] != 3 or
            metrics["parameters"]!=ice8.PARAMETERS or metrics["sha256"]!=digest(SOURCE)
            or metrics["book_sha256"]!=digest(SOURCE.with_suffix(".book"))
            or digest(SOURCE.with_suffix(".pt"))!="f2fca25dbeeeedaa906282209509a3807a75e7cedc44662b5ae18ccd643d13d3"):
        raise ValueError("Ice Battle v0003 parent changed")
    return metrics


class RapidLearner(ice8.IceLearner):
    def warm_start(self,path):
        if Path(path)!=SOURCE.with_suffix(".pt"):
            raise ValueError("Expected Ice Battle v0003")
        prior=parent()
        self.load(path)
        if (self.updates!=prior["updates"] or not self.optimizer.state
                or any(g["lr"]!=ice8.RATE for g in self.optimizer.param_groups)):
            raise ValueError("Missing saved Adam state or changed learning rate")

    def export(self,path):
        super().export(path)
        if Path(path).name=="v0000.bin" and digest(path)!=digest(SOURCE):
            raise RuntimeError("Warm start changed deployed actor weights")


def cached_match(*args, **kwargs):
    with match_slots.slot(kwargs.get("cancel")) as slot:
        return battle_host.runner(slot).run(*args, **kwargs)


def micro_events(path, frames):
    totals=dict.fromkeys(EVENTS,0)
    last=-1
    with path.open("r",newline="") as stream:
        reader=csv.reader(stream)
        if next(reader,None)!=["frame",*EVENTS]:
            raise ValueError("Unexpected tactical event log")
        for record in reader:
            t,*values=map(int,record)
            if (t<=last or t%16 or t>=frames or len(values)!=len(EVENTS)
                    or min(values)<0 or not any(values)):
                raise ValueError("Invalid tactical event")
            last=t
            for key,v in zip(EVENTS,values,strict=True):
                totals[key]+=v
    return totals


def prior_costs():
    """Schedule likely stragglers first using completed parent games only."""
    data={}
    for v in range(1,4):
        for g in read(battle8.OUT/f"v{v:04d}.json")["games"]:
            key=(g["enemy_side"],g["swap"])
            work=g["frames_played"]*(1+.5*g["verified"])
            data.setdefault(key,[]).append(work)
    return {f"{side}-{int(start)}":round(statistics.mean(lengths)) for (side,start),lengths in data.items()}


def corpus_from_trial(folder):
    """Count each matched pair once. Only replay-checked, script-only lessons."""
    plan=read(folder/"plan.json")
    info=read(folder/"summary.json")
    if (not plan["micro"] or info["matched"]!=info["pairs"] or info["pairs"]!=plan["pairs"]
            or plan["weights"]!=digest(SOURCE)):
        raise ValueError("Expected verified Ice tactical demonstration pairs")
    results=[]
    for i in range(info["pairs"]):
        case=folder/f"{i:02d}"
        pair=read(case/"pair.json")
        row=pair["left"]
        game=case/plan["left"]
        cfg=read(game/"duel.json")
        raw=arena._results(game)
        args=cfg["bots"]["Learner"]["args"]
        seed=plan["seed"]+i
        if (pair["mismatch"] or row["seed"]!=seed or raw["seed"]!=seed
                or row["state"]!=raw["stateHash"] or row["frames"]!=raw["gameTimeFrames"]
                or not raw["nativeBrutalVerified"] or not cfg["shroud"] or cfg["map"]!=ice_only.ROOM[0]
                or "--micro-model" in args or any(k not in args for k in (*FLAGS,"--micro-teach"))
                or row["verified"]!=digest(game/"verify.log") or row["replay"]!=digest(arena._replay(game))
                or row["actor"]!=plan["executable"]):
            raise ValueError("Trial replay or teacher changed")
        results.append((seed, game/"micro.dat", row["logs"]["micro.dat"], row["frames"]))
    return results


class RapidIce(battle8.BattleIce):
    learner=RapidLearner

    def __init__(self,actor,scenarios,inference="cpu",cache=True,corpus=None):
        if inference not in ("cpu","cuda"):
            raise ValueError("Unknown inference implementation")
        super().__init__(actor,SOURCE)
        self.scenarios=scenarios.resolve(strict=True)
        self.inference=inference
        self.cache=cache
        self.corpus=corpus.resolve(strict=True) if corpus else None
        self.costs=prior_costs()
        self.server=None
        self.micro_model=None
        self.service_stats=None

    def settings(self):
        return dict(super().settings(), flags=list(battle8.FLAGS+FLAGS), source_run="ice-battle",
                    source_binary=digest(SOURCE), inference=self.inference, view_cache=self.cache,
                    cache_proof=battle_host.PROOF_SHA if self.cache else None,
                    synthetic=str(self.scenarios), scenarios_sha=digest(self.scenarios/"micro.dat"),
                    layouts_sha=digest(self.scenarios/"cases.csv"), dispatch=self.costs,
                    corpus=str(self.corpus) if self.corpus else None,
                    corpus_sha=digest(self.corpus/"summary.json") if self.corpus else None,
                    micro_learner=digest(micro_learning.__file__), tactical_format=1)

    def dispatch(self,jobs):
        return sorted(range(len(jobs)),key=lambda i:
                      -self.costs.get(f"{jobs[i][2]['side']}-{int(jobs[i][5])}",0))

    @contextmanager
    def collect(self,net,model,count):
        self.current=Path(model)
        self.micro_model=None
        if self.current.stem!="v0000":
            previous=read(self.current.with_suffix(".json"))["metrics"]
            if previous.get("micro_enabled"):
                policy=self.current.with_suffix(".micro.safe")
                if digest(policy)!=previous["micro_safe_sha256"]:
                    raise ValueError("Tactical policy changed")
                self.micro_model=policy
        bound=(cuda_inference.Inference(net.model,model,count).serve() if self.inference=="cuda"
               else nullcontext())
        with bound as server:
            self.server=server
            try:
                yield
            finally:
                self.server=None
        self.service_stats=server.stats() if server else None

    def prepare(self,player,path,seed):
        super().prepare(player,path,seed)
        args=player["args"]
        args.extend((*FLAGS, "--micro-log",str(path.parent/"micro.csv"),
                     "--micro-teach",str(path.parent/"micro.dat")))
        if self.micro_model:
            args.extend(("--micro-model",str(self.micro_model)))
        if self.cache:
            player["match_runner"]=cached_match
        channel=self.server.attach(player) if self.server else None
        if (channel is not None)!=(self.inference=="cuda"):
            raise RuntimeError("Inference service is not bound")
        frozen=list(args)
        def record(folder,row,episode):
            battle8.attach_trace(folder,row,episode)
            actual=read(folder/"duel.json")["bots"]["Learner"]["args"]
            if (actual[:len(frozen)]!=frozen or Path(actual[actual.index("--model")+1])!=self.current
                    or actual.count("--cuda-channel")!=int(channel is not None)
                    or actual.count("--micro-model")!=int(self.micro_model is not None)
                    or any(actual.count(k)!=1 for k in (*FLAGS,"--micro-log","--micro-teach"))):
                raise ValueError("Unexpected inference or tactical control flags")
            if channel and len(episode["x"])!=channel.seq:
                raise RuntimeError("CUDA request count differs from recorded trajectory")
            if self.cache:
                receipt=read(folder/battle_host.RECEIPT)
                if (receipt["proof"]!=battle_host.PROOF_SHA or receipt["state"]!=row["stateHash"]
                        or receipt["config"]!=digest(folder/"duel.json")
                        or receipt["replay"]!=digest(arena._replay(folder))):
                    raise RuntimeError("Playback host receipt mismatch")
                row["telemetry"]["view_host"]=digest(folder/battle_host.RECEIPT)
            row["inference"]=self.inference
            row["micro_student"]=self.micro_model is not None
            row["micro_events"]=micro_events(folder/"micro.csv",row["frames_played"])
            trace=folder/"micro.dat"
            lessons=micro_learning.records(trace,row["frames_played"])
            row["micro_examples"]=len(lessons)
            row["micro_labels"]=lessons[:,56:].sum(0).astype(int).tolist()
            row["telemetry"].update(micro=digest(folder/"micro.csv"),demonstration=digest(trace))
            if row["verified"]:
                row["telemetry"]["verification"]=digest(folder/"verify.log")
        player["record_episode"]=record

    def teach(self,net,path,rows):
        matches=corpus_from_trial(self.corpus) if self.corpus else []
        for v in range(1,int(path.stem[1:])+1):
            batch=rows if v==int(path.stem[1:]) else read(path.with_name(f"v{v:04d}.json"))["games"]
            for row in batch:
                # Avoid teaching the network its own previous priority choices.
                if not row["verified"] or row["micro_student"]:
                    continue
                folder=Path(row["out"])
                if (folder.parent!=path.parent/"games" or not folder.name.startswith(f"{v:04d}-")
                        or row["telemetry"]["verification"]!=digest(folder/"verify.log")):
                    raise ValueError("Unbound micro demonstration")
                matches.append((row["seed"],folder/"micro.dat",row["telemetry"]["demonstration"],
                                row["frames_played"]))
        report=micro_learning.fit(self.scenarios,matches,path,device=net.device)
        return dict(inference_stats=self.service_stats, micro_safe_sha256=report["safe_sha256"],
                    micro_checkpoint_sha256=report["checkpoint_sha256"],micro_enabled=report["enabled"],
                    micro_train_games=report["training_games"],micro_validation_games=report["validation_games"],
                    micro_events={k:sum(g["micro_events"][k] for g in rows) for k in EVENTS},
                    micro_labels={k:sum(g["micro_labels"][i] for g in rows)
                                  for i,k in enumerate(micro_learning.HEADS)})


def run(a):
    if (not 1<=a.workers<=match_slots.WORKERS or not 1<=a.rounds<=24 or not 0<a.minutes<=120
            or arena.FRAME_LIMIT!=60_000 or arena.MAPS["ice"]!=ice_only.ROOM):
        raise ValueError("Invalid local budget or changed Ice rules")
    with (arena.RUNTIME/"campaign.lock").open("a+b") as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        if campaign.trainer() is not None:
            raise RuntimeError("Legacy training still active")
        journal=OUT/"state.json"
        exists=journal.is_file()
        if exists:
            if not a.resume:
                raise ValueError("Use --resume for the existing Ice Rapid run")
            settings=read(journal)["settings"]
            a.actor=a.actor or Path(settings["battle_actor"])
            a.scenarios=a.scenarios or Path(settings["synthetic"])
            a.corpus=a.corpus or (Path(settings["corpus"]) if settings["corpus"] else None)
            a.inference=a.inference or settings["inference"]
            a.stock=a.stock or not settings["view_cache"]
        if not a.actor or not a.scenarios:
            raise ValueError("A pinned actor and synthetic lesson set are required on the first launch")
        actor=a.actor.resolve(strict=True)
        if (actor.name!="frontier-io.exe" or actor.parent.parent!=arena.RUNTIME/"campaign-io"
                or not re.fullmatch("[0-9a-f]{10}", actor.parent.name)
                or b"--micro-teach" not in actor.read_bytes()):
            raise ValueError("Expected the isolated teaching actor")
        if not torch.cuda.is_available() or shutil.disk_usage(RUNS).free<20*2**30:
            raise RuntimeError("CUDA or checkpoint disk space unavailable")
        parent()
        fixed=RapidIce(actor,a.scenarios,a.inference or "cpu",not a.stock,a.corpus)
        micro_learning.scenarios(fixed.scenarios)
        if a.corpus:
            corpus_from_trial(fixed.corpus)
        if fixed.cache:
            battle_host.binding(0)
        if exists:
            if any(settings.get(k)!=v for k,v in fixed.settings().items()):
                raise ValueError("Run settings have changed")
            (OUT/"STOP").unlink(missing_ok=True)
        start=read(journal)["version"] if exists else 0
        print("Ice Rapid 8M", "resume" if exists else "from Ice Battle v0003",
              "|",a.workers,"workers |",a.rounds,"rounds of 42 |",fixed.inference,"actor |",
              torch.cuda.get_device_name(),flush=True)
        train.train(argparse.Namespace(
            out=OUT,resume=exists,fixed=fixed,init=None if exists else SOURCE.with_suffix(".pt"),
            actor=actor,book=SOURCE.with_suffix(".book"),side=6,seed=6_710_000,batch=14,ice_blocks=3,
            workers=a.workers,minutes=a.minutes,rounds=a.rounds,streaming=False,device="cuda",demos=12,
            curriculum=True,evolve=True,ice_focus=True,ice_only=True,exploit=None,specialist=None))
        if read(journal)["version"]<=start:
            raise SystemExit("Stopped without committing a new training round")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("actor","scenarios","corpus"):
        p.add_argument("--"+key,type=Path)
    p.add_argument("--inference",choices=("cpu","cuda"))
    p.add_argument("--stock",action="store_true")
    p.add_argument("--rounds",type=int,default=3)
    p.add_argument("--workers",type=int,default=match_slots.WORKERS)
    p.add_argument("--minutes",type=float,default=120)
    p.add_argument("--resume",action="store_true")
    run(p.parse_args())
