"""Matched development fixtures on stock Ice. No optimizer updates or promotion."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import json
from pathlib import Path
import statistics
import time
import uuid

import torch

import arena
import battle8
import battle_host
import duel
import ice_only
import match_slots
import rapid8

MODEL = rapid8.OUT / "v0003.bin"
MODES = {"base": (), "selfplay": (), "paired": (), "field": ("--field-docks", "--field-squads", "--field-budget"),
         "tech": ("--field-docks", "--field-squads", "--human-tech"),
         "docks": ("--field-docks",), "squads": ("--field-squads",),
         "opening": ("--human-tech",), "control": (),
         "cover": ("--field-docks", "--field-squads", "--human-cover"),
         "bunker": ("--field-docks", "--field-squads", "--human-bunker")}
TARGETS = {"NACNST","GACNST","YACNST","NAWEAP","GAWEAP","YAWEAP"}
LANDMARKS = (6144,8192,12288,15000)


class TrialStop:
    """Cancellation interface used by the shared Arena worker pool."""
    def __init__(self, deadline, challenger):
        self.deadline = deadline
        self.stop = challenger.parent / "STOP" if challenger is not None else None

    def is_set(self):
        return ((self.deadline is not None and time.monotonic() >= self.deadline)
                or (self.stop is not None and self.stop.is_file()))


def metrics(folder):
    with (folder/"cash.csv").open(newline="") as f:
        rows=list(csv.DictReader(f))
    out={"last_frame":int(rows[-1]["frame"])}
    for k in ("lab","plants","radar"):
        out[k]=next((int(r["frame"]) for r in rows if int(r[k])),None)
    for code in ("APOC","HARV","HTNK","DRON"):
        times=[int(r["frame"]) for r in rows if r["unit_request"]==code]
        out[code]=len(times)
        out[code+"_first"]=min(times,default=None)
    out["snapshots"]={}
    for t in LANDMARKS:
        if out["last_frame"]>=t:
            row=next(r for r in reversed(rows) if int(r["frame"])<=t)
            out["snapshots"][str(t)]={k:int(row[k]) for k in ("miners","tanks","credits","refs","lab")}
    with (folder/"squad.csv").open(newline="") as f:
        focus=set()
        for row in csv.DictReader(f):
            if (row["in_range"]=="1" and row["target_type"] in TARGETS and
                    row["target"] and row["target"]==row["current"]):
                focus.add(int(row["frame"]))
    out["factory_or_yard_focus_frames"]=len(focus)
    if (folder/"bunker.csv").is_file():
        path=folder/"bunker.csv"
        with path.open(newline="") as stream:
            log=csv.DictReader(stream)
            expected=["frame","buy_bunker","recruit","bunkers","occupants","garrison"]
            data=list(log)
            complete=log.fieldnames==expected and bool(data) and all(
                len(r)==len(expected) and all((r.get(k) or "").isdigit() for k in expected) for r in data)
        out["bunker"]=dict(digest=duel.digest(path),valid_rows=complete)
        if complete:
            out["bunker"].update({k:sum(int(r[k]) for r in data) for k in ("buy_bunker","recruit","garrison")})
            out["bunker"]["peak_occupants"]=max(int(r["occupants"]) for r in data)
    return out


def report(results, modes, n, *, model_hashes=None):
    if len(results)!=len(modes)*n or len(set(modes))!=len(modes) or "base" not in modes:
        raise ValueError("Incomplete or duplicated comparison")
    grouped={m:{r["case"]:r for r in results if r["mode"]==m} for m in modes}
    summary={}
    for m,rows in grouped.items():
        if sorted(rows)!=list(range(n)):
            raise ValueError("Missing scenario")
        changes=[]
        for i,row in rows.items():
            other=grouped["base"][i]
            expected=other["weights"] if model_hashes is None else model_hashes[m]
            if (not row["verified"] or row["score"] not in (0,.5,1) or row["weights"]!=expected or
                    any(row[k]!=other[k] for k in ("seed","side","swap","book"))):
                raise ValueError("Unmatched fixture")
            if m=="control" and row["state"]!=other["state"]:
                raise ValueError("Unflagged actor changed state")
            changes.append(row["score"]-other["score"])
        summary[m]=dict(wdl=[sum(r["score"]==s for r in rows.values()) for s in (1,.5,0)],
                        paired_better_same_worse=[sum(x>0 for x in changes),changes.count(0),sum(x<0 for x in changes)],
                        lab_games=sum(r["lab"] is not None for r in rows.values()),
                        plant_games=sum(r["plants"] is not None for r in rows.values()),
                        apoc_games=sum(r["APOC"]>0 for r in rows.values()),
                        yard_or_factory_focus_games=sum(r["factory_or_yard_focus_frames"]>0 for r in rows.values()),
                        median_frames=statistics.median(r["frames"] for r in rows.values()))
        for t in LANDMARKS:
            data=[r["snapshots"][str(t)] for r in rows.values() if str(t) in r["snapshots"]]
            if data:
                summary[m][str(t)]=dict(n=len(data),**{k:statistics.median(r[k] for r in data) for k in data[0]})
    return summary


def audit_scores(root):
    """Recheck outcomes from original replay receipts independently of optional telemetry."""
    plan=json.loads((root/"plan.json").read_bytes())
    limit = plan["frame_limit"]
    if type(limit) is not int or limit not in arena.RECORDED_LIMITS or plan.get("mechanics_only") or "base" not in plan["flags"]:
        raise ValueError("Only complete matches can be scored")
    results={}
    for mode,flags in plan["flags"].items():
        values=[]
        for scenario in plan["fixtures"]:
            folder=root/f"{scenario['case']:02d}"/mode
            cfg=json.loads((folder/"duel.json").read_bytes())
            h=json.loads((folder/"battle-host.json").read_bytes())
            row=arena._results(folder)
            one,two=cfg["lineup"]
            seats=(6,0) if scenario["swap"] else (0,6)
            args=cfg["bots"]["Learner"]["args"]
            winner=row.get("winner")
            capped=(row["status"]=="timeout" and row["reason"]=="maxFrames reached" and
                    h["frames"]==limit and not winner)
            if (not h["verified_at_return"] or h["fault"] or h["config"]!=duel.digest(folder/"duel.json")
                    or h["verification"]!=duel.digest(folder/"verify.log") or h["replay"]!=duel.digest(arena._replay(folder))
                    or h["actors"]["Learner"]!=plan["actors"][mode]["sha"] or h["state"]!=row["stateHash"]
                    or not (h["seed"]==row["seed"]==cfg["seed"]==scenario["seed"])
                    or not 0<h["frames"]<=limit or h["frames"]!=row["gameTimeFrames"]
                    or not row["nativeBrutalVerified"] or row.get("timingFault") or row.get("faults") or row.get("winners")
                    or winner not in ("p1","p2",None) or not (row["status"]=="finished" or capped)
                    or (one["side"],two["side"])!=(6,scenario["side"])
                    or (one["bot"],two["bot"])!=("Learner","native-brutal")
                    or (one["waypoint"],two["waypoint"])!=seats or cfg["map"]!=ice_only.ROOM[0]
                    or cfg["crates"] or not cfg["superweapons"] or not cfg["shroud"] or cfg["maxFrames"]!=limit
                    or cfg["intervalFrames"]!=16 or any(k not in args for k in flags)
                    or duel.digest(args[args.index("--model")+1])!=plan.get("model_hashes",{}).get(mode,plan["weights"])
                    or duel.digest(folder/"sample.book")!=plan["book"]):
                raise ValueError(f"Changed Ice result at {folder}")
            values.append(.5 if not winner else float(winner=="p1"))
        results[mode]=dict(wdl=[values.count(s) for s in (1,.5,0)],scores=values)
    return dict(verified_games=sum(len(a["scores"]) for a in results.values()),results=results,
                plan_sha256=duel.digest(root/"plan.json"))


def paired_fixtures(seed):
    if type(seed) is not int or not 400_000_000 <= seed <= 499_999_988:
        raise ValueError("Expected twelve development seeds")
    fixtures = []
    for i in range(12):
        name, side, swap = ice_only.assignment(i)
        if name != "ice" or side not in (0, 4, 6, 7, 8, 9):
            raise ValueError("Unexpected country or map in paired comparison")
        fixtures.append(dict(case=i, seed=seed+i, side=side, swap=swap))
    return fixtures


def paired_models(actor, challenger):
    """Bind both seats of the protected training comparison to their committed lineage."""
    import paired8 as p
    if actor != p.ACTOR or challenger is None or challenger.parent != p.OUT:
        raise ValueError("Expected the paired actor and a paired training checkpoint")
    parent = p.parent()
    state = p.read(p.OUT/"state.json")
    settings = state["settings"]
    version = int(challenger.stem[1:])
    if not 1 <= version <= state["version"] or challenger.name != f"v{version:04d}.bin":
        raise ValueError("Expected a committed paired checkpoint")
    stats = state["history"][version-1]
    book = parent["history"][2]["book_sha256"]
    if (settings["source_binary"] != p.PARENT_SHA or settings["parent"] != p.CHECKPOINT
            or settings["player"] != p.ACTOR_SHA or settings["flags"] != [*battle8.FLAGS, *rapid8.FLAGS]
            or settings["styles"]["standard"] != [] or not settings["verify_every_game"]
            or duel.digest(p.OUT/"v0000.bin") != p.PARENT_SHA
            or duel.digest(p.OUT/"v0000.book") != book
            or stats != p.read(challenger.with_suffix(".json"))["metrics"]
            or stats["version"] != version or stats["training_actor"] != p.ACTOR_SHA
            or stats["frame_limit"] not in arena.RECORDED_LIMITS or stats["verified_games"] != p.BATCH
            or stats["episodes"] != p.BATCH or stats["trajectories"] != 48
            or stats["sha256"] != duel.digest(challenger) or stats["book_sha256"] != book
            or duel.digest(challenger.with_suffix(".book")) != book):
        raise ValueError("Changed paired checkpoint, receipt, book or controller")
    return {"base":p.PARENT, "paired":challenger}, p.PARENT_SHA, book


def _rapid_models(actor,modes,probe,challenger):
    old=rapid8.read(rapid8.OUT/"state.json")["settings"]["battle_actor"]
    base=Path(old).resolve(strict=True)
    meta=rapid8.read(MODEL.with_suffix(".json"))["metrics"]
    weights=duel.digest(MODEL)
    book=duel.digest(MODEL.with_suffix(".book"))
    if (weights!=meta["sha256"] or meta["micro_enabled"] or book!=meta["book_sha256"] or
            duel.digest(battle8.PARENT.with_suffix(".book"))!=book):
        raise ValueError("Unexpected Rapid checkpoint")
    models={m:MODEL for m in modes}
    if "selfplay" in modes or challenger is not None:
        if (set(modes)!={"base","selfplay"} or challenger is None or actor!=base or probe or
                challenger.parent!=duel.RUNS/"ice-selfplay"):
            raise ValueError("Use a committed self-play model with an identical controller")
        v=int(challenger.stem[1:])
        state=rapid8.read(challenger.parent/"state.json")
        if not 1<=v<=state["version"] or challenger.name!=f"v{v:04d}.bin":
            raise ValueError("Expected a committed snapshot")
        stats=state["history"][v-1]
        if (stats!=rapid8.read(challenger.with_suffix(".json"))["metrics"] or
                stats["sha256"]!=duel.digest(challenger) or stats["training_actor"]!=duel.digest(base) or
                stats["book_sha256"]!=book or duel.digest(challenger.with_suffix(".book"))!=book or
                stats["verified_games"]!=stats["episodes"] or state["settings"]["source_binary"]!=weights):
            raise ValueError("Changed self-play weights, actor, parent or opening")
        models["selfplay"]=challenger
    return base,models,weights,book


def run(actor,modes,seed,n,workers,offset,libya=False,probe=False,*,challenger=None,deadline=None):
    if (not 1<=workers<=match_slots.WORKERS or not 1<=n<=96 or offset<0 or
            not 1<=seed<=699999999-n or len(set(modes))!=len(modes) or
            (not probe and ("base" not in modes or len(modes)<2)) or not modes or arena.FRAME_LIMIT!=60000 or
            arena.MAPS["ice"]!=ice_only.ROOM):
        raise ValueError("Invalid Ice trial")
    stop=TrialStop(deadline, challenger)
    if stop.is_set():
        raise InterruptedError("Stopped before evaluation")
    if "paired" in modes:
        if set(modes)!={"base","paired"} or probe or libya or n!=12 or offset!=0:
            raise ValueError("Expected the full standard paired evaluation")
        models,weights,book=paired_models(actor,challenger)
        base,source=actor,models["base"]
    else:
        base,models,weights,book=_rapid_models(actor,modes,probe,challenger)
        source=battle8.PARENT
    torch.set_num_threads(1)
    hashes={k:duel.digest(p) for k,p in models.items()}
    plans={m:battle8.BattleIce(base if m=="base" else actor,source) for m in modes}
    root=duel.RUNS/("opening-probes" if probe else "field-trials")/uuid.uuid4().hex[:10]
    limit=8192 if probe else arena.FRAME_LIMIT
    root.mkdir(parents=True)
    fixtures=paired_fixtures(seed) if "paired" in modes else [
        dict(case=i,seed=seed+i,side=ice_only.assignment(offset+i)[1],
             swap=ice_only.assignment(offset+i)[2]) for i in range(n)]
    if libya:
        # Development only. Include the second human opponent from each start.
        if n>94 or seed+n+1>=700000000:
            raise ValueError("Extra Libya fixtures exceed trial limits")
        fixtures.extend(dict(case=n+i,seed=seed+n+i,side=5,swap=bool(i)) for i in range(2))
        n+=2
    duel.write(root/"plan.json",dict(fixtures=fixtures,weights=weights,book=book,workers=workers,
        model_hashes=hashes,models={k:str(p) for k,p in models.items()},
        flags={m:MODES[m] for m in modes},actors={k:p.reader for k,p in plans.items()},
        script=duel.digest(__file__),frame_limit=limit,mechanics_only=probe))
    print(root,flush=True)
    def play(config,mode):
        folder=root/f"{config['case']:02d}"/mode
        folder.mkdir(parents=True)
        plan=plans[mode]
        seed=config["seed"]
        seat=duel.player(models[mode],6,name="Learner",seed=seed,rollout=folder/"steps.dat")
        seat["exe"]=Path(plan.reader["actor"])
        plan.prepare(seat,folder/"sample.book",seed)
        seat["args"].extend(["--choice",str(folder/"choice.txt"),"--book",str(folder/"sample.book"),
                             "--short-game",str(folder/"sales.txt"),*rapid8.FLAGS,
                             "--micro-log",str(folder/"micro.csv"),"--micro-teach",str(folder/"micro.dat"),
                             *MODES[mode]])
        if mode=="bunker":
            seat["args"].extend(["--bunker-log",str(folder/"bunker.csv")])
            if probe and b"--bunker-inspect" in seat["exe"].read_bytes():
                seat["args"].extend(["--bunker-inspect",str(folder/"positions.csv")])
        with match_slots.slot(cancel=stop) as slot:
            remaining=1600 if deadline is None else min(1600,deadline-time.monotonic())
            if remaining<5:
                raise TimeoutError("No budget for another match")
            r=battle_host.runner(slot).run(folder,seat,duel.player("native-brutal",config["side"]),
                 "ice",seed,config["swap"],frames=limit,verify=True,profile=True,timeout=remaining,cancel=stop)
        if stop.is_set():
            raise InterruptedError("Stopped during evaluation")
        if (r["fault"] or not r["verified"] or not r["nativeBrutalVerified"] or
                duel.digest(models[mode])!=hashes[mode] or duel.digest(folder/"sample.book")!=book or
                duel.digest(seat["exe"])!=plan.reader["sha"]):
            raise RuntimeError((folder,r.get("error"),r["reason"]))
        ep=duel.read_steps(folder/"steps.dat",r["score"])
        battle8.league_pilot.read_influence(folder/"influence.csv", ep, r["frames_played"])
        row=dict(config,mode=mode,weights=hashes[mode],book=book,state=r["stateHash"],score=None if probe else r["score"],
                 frames=r["frames_played"],verified=True,verification=duel.digest(folder/"verify.log"),
                 replay=duel.digest(arena._replay(folder)),elapsed=r["wall_s"],
                 observations=len(ep["x"]),telemetry={k:duel.digest(folder/f"{k}.csv") for k in ("cash","squad")},
                 **metrics(folder))
        duel.write(folder/"evidence.json",row)
        return row
    start=time.monotonic()
    results=[]
    with ThreadPoolExecutor(workers) as pool:
        jobs=[pool.submit(play,c,m) for c in fixtures for m in modes]
        try:
            for job in as_completed(jobs):
                r=job.result()
                results.append(r)
                print(len(results),r["case"],r["mode"],r["score"],r["frames"],r["lab"],r["APOC"],flush=True)
        except BaseException:
            for pending in jobs:
                pending.cancel()
            raise
    if probe:
        summary={m:[dict(case=r["case"],**r.get("bunker",{})) for r in sorted(results,key=lambda a:a["case"])
                    if r["mode"]==m] for m in modes}
    else:
        summary=report(results,modes,n,model_hashes=hashes)
        verified=audit_scores(root)
        if any(verified["results"][k]["wdl"]!=v["wdl"] for k,v in summary.items()):
            raise ValueError("Replay receipt disagrees with win count")
        duel.write(root/"outcomes.json",verified)
    duel.write(root/"summary.json",dict(summary=summary,seconds=time.monotonic()-start))
    print(json.dumps(summary))
    return root


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--actor",type=Path,required=True)
    p.add_argument("--modes",choices=[k for k in MODES if k not in ("selfplay","paired")],nargs="+",default=["base","field","tech"])
    p.add_argument("--seed",type=int,required=True)
    p.add_argument("--cases",type=int,default=12)
    p.add_argument("--workers",type=int,default=24)
    p.add_argument("--offset",type=int,default=0)
    p.add_argument("--libya",action="store_true",help="Add two mirrored Libya opponents for development only")
    p.add_argument("--probe",action="store_true",help="Check mechanics through frame 8192 only, no scores")
    a=p.parse_args()
    run(a.actor.resolve(strict=True),a.modes,a.seed,a.cases,a.workers,a.offset,a.libya,a.probe)
