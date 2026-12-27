"""Local, read-only admission of economy, GRU width and policy control trials."""
from functools import lru_cache
from pathlib import Path
import re

import arena
from duel import RUNS, digest, player
import training_replays as tr


KEY = (r"(?:economy-[a-f0-9]{10}_[1-9][0-9]{8}_(?:base|expert|student)|"
       r"decision-[a-f0-9]{10}-(?:collect|screen)_[1-9][0-9]{8}_(?:base|control|gae95|gae98)|"
       r"decision-[a-f0-9]{10}-(?:teacher|focus)_[1-9][0-9]{8}_(?:control|student)|"
       r"capacity-[a-f0-9]{10}-[a-f0-9]{10}_[1-9][0-9]{8}_w(?:256|512|768|1536))")
WIDTHS = {256:(b"RA2GRU01",327173), 512:(b"RA2GR512",1044741),
          768:(b"RA2GR768",2155525), 1536:(b"RA2G1536",7847173)}
COMMON = ["--squads", "--contact-guard"]
INVALID = tr.INVALID + (RuntimeError, AttributeError)
FILES = (tr.REPLAY, tr.RESULT, tr.CONFIG, tr.MANIFEST, "duel.json", "verify.log", "receipt.json", "steps.dat")


def _check(ok):
    if not ok:
        raise ValueError("Invalid pilot replay or changed trial evidence")


def _stamp(path, limit=1 << 20):
    _check(path.resolve(strict=True)==path)
    return tr._stamp(path, limit)


def _actor(name):
    p=Path(name)
    _check(p.parent.parent==arena.RUNTIME/"campaign-io" and p.name=="frontier-io.exe"
           and re.fullmatch("[a-f0-9]{10}",p.parent.name))
    return p


def _model(path,width):
    magic,params=WIDTHS[width]
    with path.open("rb") as stream:
        _check(stream.read(8)==magic and stream.seek(0,2)==8+4*params)


@lru_cache(maxsize=2048)
def _cached_hash(path, stamp):
    return digest(path)


def _cohort(event, fresh):
    panel, *ids=event.split("-")
    if panel=="decision":
        return _decision(ids, fresh)
    wide=panel=="capacity"
    source=RUNS/panel/ids[0]
    root=source/"matches"/ids[1] if wide else source
    plan_path=root/"plan.json"
    _stamp(plan_path)
    plan=tr._read(plan_path)
    _check(plan["version"]==87 and plan["limit"] in arena.RECORDED_LIMITS)
    parent=RUNS/"campaign/v0087.bin"
    book=parent.with_suffix(".book")
    files=[book,arena.HOST,arena.RUNNER,arena.RUNNER.with_suffix(".dll"),arena.RUNTIME/"archives.json"]
    if wide:
        flags={f"w{w}":COMMON+["--miner-guard","--economy-policy"] for w in WIDTHS}
        _check(plan["greedy"] is True and set(plan["actors"])==set(flags))
        actors={m:_actor(plan["actors"][m]) for m in flags}
        _check(len(set(actors.values()))==len(flags))
        models={m:source/(m+".bin") for m in flags}
        files.extend([source/"metrics.json",*models.values(),*actors.values()])
        guarded=True
    else:
        guarded="--miner-guard" in plan["modes"]["base"]
        base=COMMON+(["--miner-guard"] if guarded else [])
        flags=dict(base=base,expert=base+["--economy-expert"])
        models=dict(base=parent,expert=parent)
        if "student" in plan["modes"]:
            flags["student"]=base+["--economy-policy"]
            student,=[Path(p) for p in plan["files"] if Path(p).name=="candidate.bin"]
            _check(student.parents[2]==RUNS/"economy" and student.parent.name=="imitation"
                   and re.fullmatch("[0-9a-f]{10}",student.parents[1].name))
            models["student"]=student
            files.append(student)
        actor=_actor(plan["actor"])
        actors=dict.fromkeys(flags,actor)
        files.extend([actor,parent,parent.with_suffix(".pt")])
    _check(plan["modes"]==flags and set(plan["files"])=={str(p) for p in files})

    def sha(p):
        stamp=_stamp(p, (1 if p.suffix==".json" and p.name=="metrics.json" else 512)<<20)
        return digest(p) if fresh else _cached_hash(p,stamp)

    _check(all(plan["files"][str(p)]==sha(p) for p in files))
    if wide:
        metrics=tr._read(source/"metrics.json")
        _check(metrics["widths"]==list(WIDTHS) and metrics["parent"]==sha(parent)
               and plan["match_seed"]==metrics["match_seed"])
        for mode,model in models.items():
            width=int(mode[1:])
            trial,=[t for t in metrics["trials"] if t["seed"]==plan["match_seed"] and t["width"]==width]
            _model(model,width)
            _check(trial["parameters"]==WIDTHS[width][1] and trial["binary"]==plan["files"][str(model)]
                   and trial["checkpoint"]==sha(model.with_suffix(".pt")))
    else:
        for model in set(models.values()):
            _model(model,256)
    seeds=plan["seeds"]
    _check(1<=len(seeds)<=48 and len(set(seeds))==len(seeds)
           and [g["seed"] for g in plan["fixtures"]]==seeds
           and all(type(s) is int and 100000000<=s<=999999999 for s in seeds)
           and all(g["kind"]=="brutal" and g["map"]=="ice" and type(g["swap"]) is bool
                   and type(g["side"]) is int and g["side"] in (0,4,6,9) for g in plan["fixtures"]))
    return _finish(root,plan,models,actors,book,guarded)


def _decision(ids, fresh):
    import decision_trial as dt
    source=RUNS/"decision"/ids[0]
    stage=ids[1]
    root=source/stage
    _stamp(root/"plan.json")
    plan=tr._read(root/"plan.json")
    actor=_actor(plan["actor"])
    teaching=stage in ("teacher","focus")
    if teaching:
        import decision_teacher as teacher
        models=teacher.models(source,stage=="focus")
        modes=teacher.modes(source,stage=="focus")
        fixtures=dt.fixtures("screen",plan["block"])
        files=teacher.inputs(source,actor)
    else:
        models,modes=dt.variants(source,stage)
        fixtures=dt.fixtures(stage,plan["block"])
        files=dt.inputs(source,stage,actor)
    _check(plan["stage"]==stage and plan["version"]==3 and plan["limit"] in arena.RECORDED_LIMITS
           and plan["greedy"] is (stage!="collect") and plan["lambdas"]==({} if teaching else dt.LAMBDAS)
           and plan["fixtures"]==fixtures and plan["seeds"]==[g["seed"] for g in fixtures]
           and plan["modes"]==modes and set(plan["files"])=={str(p) for p in files})
    for p in files:
        stamp=_stamp(p,512<<20)
        _check(plan["files"][str(p)]==(digest(p) if fresh else _cached_hash(p,stamp)))
    for model in set(models.values()):
        _model(model,1536)
    meta=tr._read(dt.PARENT.with_suffix(".json"))["metrics"]
    _check(meta["sha256"]==plan["files"][str(dt.PARENT)] and meta["version"]==3
           and meta["book_sha256"]==plan["files"][str(dt.BOOK)])
    if teaching:
        fit=tr._read(source/"teacher/metrics.json")
        _model(source/"teacher/student.bin",1536)
        origin=tr._read(source/"collect/plan.json")
        _check((stage=="focus" or origin["actor"]==str(actor)) and origin["block"]+1==plan["block"]
               and fit["source"]==plan["files"][str(source/"collect/results.json")]
               and fit["student"]==plan["files"][str(source/"teacher/student.bin")]
               and fit["checkpoint"]==plan["files"][str(source/"teacher/student.pt")]
               and fit["parent"]==meta["sha256"])
    if stage=="screen":
        fit=tr._read(source/"learning.json")
        _check(fit["lambdas"]==dt.LAMBDAS and fit["parent"]==3
               and all(fit["outputs"][str(p)]==plan["files"][str(p)] for name in dt.LAMBDAS
                       for p in (models[name],models[name].with_suffix(".pt")))
               and all(fit["inputs"][str(p)]==plan["files"][str(p)] for p in (
                       source/"collect/results.json",source/"collect/plan.json",dt.PARENT.with_suffix(".pt"))))
    return _finish(root,plan,models,dict.fromkeys(modes,actor),dt.BOOK,True)


def _finish(root,plan,models,actors,book,guarded):
    seeds,flags=plan["seeds"],plan["modes"]
    plan_hash=digest(root/"plan.json")
    summary=root/"results.json"
    rows=None
    if summary.exists():
        _stamp(summary,16<<20)
        doc=tr._read(summary)
        rows=doc["rows"]
        _check(doc["plan"]==plan_hash and len(rows)==len(flags)*len(seeds)
               and {(r["seed"],r["mode"]) for r in rows}=={(s,m) for s in seeds for m in flags})
    return root,plan,plan_hash,rows,models,actors,book,guarded


def _admit(cohort, event, game, mode, fresh):
    root,plan,plan_hash,rows,models,actors,book,guarded=cohort
    seed=game["seed"]
    wide=event.startswith("capacity-")
    decision=event.startswith("decision-")
    folder=root/f"{seed}-{mode}"
    extra=[] if wide else ["cash.csv"]+(["distress.csv"] if guarded else [])
    if decision:
        import decision_trial as dt
        extra=[k+".csv" for k in dt.TRACES]
    stamps={name:_stamp(folder/name,32<<20 if name in (tr.REPLAY,"steps.dat","squad.csv") else 1<<20)
            for name in (*FILES,*extra)}
    r=tr._read(folder/"receipt.json")
    _check(r["verified"] is True and not r.get("fault") and r["plan"]==plan_hash
           and r["seed"]==seed and r["mode"]==mode and r["side"]==game["side"]
           and r["swap"] is game["swap"] and (rows is None or rows.count(r)==1))
    def sha(name):
        return digest(folder/name) if fresh else _cached_hash(folder/name,stamps[name])
    _check(r["evidence"]=={name:sha(name) for name in FILES[:6]}
           and r["trajectory"]==sha("steps.dat")
           and all(r[Path(name).stem]==sha(name) for name in extra))
    if decision:
        learner,_=dt.players(folder,game,models[mode],actors[mode],plan["modes"][mode],plan["greedy"])
    else:
        learner=player(models[mode],6,name="Learner",seed=None if wide else seed,rollout=folder/"steps.dat")
        learner["exe"]=actors[mode]
        learner["args"]+=["--book",str(book),"--short-game",str(folder/"sales.txt")]
        if not wide:
            learner["args"]+=["--cash-log",str(folder/"cash.csv")]
        learner["args"]+=plan["modes"][mode]
        if not wide and guarded:
            learner["args"]+=["--distress-log",str(folder/"distress.csv")]
    expected,seat=arena._config(learner,player("native-brutal",game["side"]),"ice",seed,game["swap"],plan["limit"])
    raw,cfg,manifest=(tr._read(folder/k) for k in (tr.RESULT,tr.CONFIG,tr.MANIFEST))
    _check(seat=="p1" and expected==tr._read(folder/"duel.json")
           and manifest["bots"]["Learner"]["sha256"]==plan["files"][str(actors[mode])]
           and cfg["seed"]==raw["seed"]==seed and cfg["map"]=="XMP32S8.MAP"
           and cfg["mapSha256"]==manifest["mapSha256"]
           and [p["side"] for p in cfg["seats"]]==[6,game["side"]]
           and [p["startWaypoint"] for p in cfg["seats"]]==[p["waypoint"] for p in expected["lineup"]]
           and cfg["seats"][1]["nativeAi"] is True and raw["bots"]==dict(p1="Learner",p2="native-brutal")
           and raw["nativeBrutalVerified"] is True and raw["timingMode"]=="lockstep"
           and raw["nativeAiProof"]==dict(nonPassiveHouses=2,human=False,commandDriven=False,difficulty="hard")
           and not raw.get("faults") and not raw.get("timingFault") and not raw.get("winners")
           and raw["stateHash"]==r["hash"] and raw["gameTimeFrames"]==r["frames"]
           and r["score"]=={"p1":1,"p2":0,None:.5}[raw["winner"]]
           and tr.recorded_limit(expected,cfg,raw)==plan["limit"])
    tr._log(folder/"verify.log",dict(frames_played=r["frames"],stateHash=r["hash"]),
            dict(status=raw["status"],winners=[raw["winner"]] if raw["winner"] else [],
                 rulesHash=manifest["roundHashes"]["1"]["rulesHash"],mapSha256=manifest["mapSha256"]))
    width=int(mode[1:]) if wide else 1536 if decision else 256
    return folder,dict(r,stateHash=r["hash"],frames_played=r["frames"],p1_seat="p1",frame_limit=plan["limit"],
                       recorded_at=stamps[tr.REPLAY][0]/1e9,guarded=guarded,width=width,params=WIDTHS[width][1])


def recorded(key):
    """Revalidate all hashes on Watch and Units. Never run a trial executable."""
    _check(re.fullmatch(KEY,key))
    event,seed,mode=key.split("_")
    cohort=_cohort(event,True)
    game,=[g for g in cohort[1]["fixtures"] if g["seed"]==int(seed)]
    _check(mode in cohort[1]["modes"])
    return _admit(cohort,event,game,mode,True)


def _events():
    for source in (RUNS/"decision").glob("*"):
        if re.fullmatch("[a-f0-9]{10}",source.name):
            for stage in ("collect","screen","teacher","focus"):
                if (source/stage/"plan.json").is_file():
                    yield f"decision-{source.name}-{stage}"
    for p in (RUNS/"economy").glob("*"):
        if re.fullmatch("[a-f0-9]{10}",p.name):
            yield "economy-"+p.name
    for p in (RUNS/"capacity").glob("*/matches/*"):
        if all(re.fullmatch("[a-f0-9]{10}",s) for s in (p.parents[1].name,p.name)):
            yield "capacity-"+p.parents[1].name+"-"+p.name


def games(tech):
    result=[]
    for event in _events():
        try:
            cohort=_cohort(event,False)
        except INVALID:
            continue
        panel=event.split("-")[0]
        for game in cohort[1]["fixtures"]:
            for mode in cohort[1]["modes"]:
                key=f"{event}_{game['seed']}_{mode}"
                try:
                    folder,row=_admit(cohort,event,game,mode,False)
                    result.append(dict(source="pilot-trials",id=key,event=event,panel=panel,mode=mode,
                        role=panel+"-"+mode,map="ice",enemy="brutal-"+tr.COUNTRIES[row["side"]],
                        waypoint=6 if row["swap"] else 0,tech=tech(folder,row,"Learner"),
                        **{k:row[k] for k in ("seed","score","swap","verified","frames_played",
                                              "recorded_at","frame_limit","guarded","width","params")}))
                except INVALID:
                    continue
    return result
