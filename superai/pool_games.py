"""One immutable Ice fixture for a trusted private training pool.

Send typed game options only. Each PC builds command lines from its own files.
The coordinator reruns Arena verification and the normal training trace checks.
"""
from pathlib import Path, PureWindowsPath
import hashlib
import json
import re
import shutil
import tempfile
import time

import arena
import battle8
import battle_host
import country_league
import duel
import fight_ice
import match_slots
import paired8
import pool_bundle
import selfplay8
import train
import training_replays

SCHEMA = 1
FIELDS = {"schema","job","version","seed","swap","side","style","other","policy","opponent","actor","book"}
TYPES = ("policy","opponent","actor","book")
LOG_FLAGS = {"--rollout","--influence","--cash-log","--squad-log","--distress-log",
             "--short-game","--book","--choice"}


def sha(value):
    return isinstance(value,str) and bool(re.fullmatch("[0-9a-f]{64}",value))


def validate(spec):
    if (not isinstance(spec,dict) or set(spec)!=FIELDS or spec["schema"]!=SCHEMA
            or not all(sha(spec[k]) for k in TYPES)
            or not isinstance(spec["job"],str) or not re.fullmatch("[0-9a-f]{32}",spec["job"])
            or type(spec["version"]) is not int or spec["version"]<0
            or type(spec["seed"]) is not int or not 0<spec["seed"]<=2**31-1
            or type(spec["swap"]) is not bool or type(spec["side"]) is not int
            or spec["side"] not in (6,*country_league.COUNTRIES)
            or (spec["side"]==6)!=(spec["policy"]==spec["opponent"])
            or spec["style"] not in paired8.STYLES or spec["other"] not in paired8.STYLES):
        raise ValueError("Invalid Ice self-play descriptor")


def players(spec, actor, folder, policy, opponent):
    """Reproduce only the two supported launch profiles, including mirror logging."""
    validate(spec)
    dual = spec["opponent"] == spec["policy"]
    p = duel.player(policy,6,name="Learner",seed=spec["seed"] ^ selfplay8.LEARNER,
                    rollout=folder/"steps.dat")
    p["args"].extend(battle8.FLAGS)
    for flag,name in battle8.LOGS:
        p["args"].extend([flag,str(folder/name)])
    p["args"].extend([*selfplay8.rapid8.FLAGS, "--choice",str(folder/"choice.txt"),
                      "--book",str(folder/"sample.book"), "--short-game",str(folder/"sales.txt"),
                      *paired8.style_flags(spec["style"])])
    q = duel.player(opponent,spec["side"],name="Snapshot",seed=spec["seed"] ^ selfplay8.OTHER,
                    rollout=folder/"mirror.dat" if dual else None)
    q["args"].extend([*selfplay8.FLAGS, "--book",str(folder/"sample.book"),
                      "--short-game",str(folder/"mirror-sales.txt"), *paired8.style_flags(spec["other"])])
    if dual:
        q["args"].extend(["--influence",str(folder/"mirror-influence.csv"),
                          "--squad-log",str(folder/"mirror-squad.csv")])
    p["exe"] = q["exe"] = actor
    return p,q


def config(p,q,spec):
    return arena._config(p,q,"ice",spec["seed"],spec["swap"],arena.FRAME_LIMIT)[0]


def describe(job, version, uid, files):
    folder,p,q,room,seed,swap,kind,policy,_ = job
    if (room!="ice" or kind!="selfplay" or p["exe"]!=q["exe"]
            or "transport" in p or "resignation" in p):
        raise ValueError("Only stock tactical Ice self-play can be distributed")
    def model(player):
        return Path(player["args"][player["args"].index("--model")+1])
    def pin(path):
        if path not in files:
            files[path] = duel.digest(path)
        return files[path]
    actor = p["exe"]
    spec = dict(schema=SCHEMA,job=uid,version=version,seed=seed,swap=swap,side=q["side"],
                style=training_replays.player_style(p["args"]),
                other=training_replays.player_style(q["args"]),actor=pin(actor),
                policy=pin(model(p)),opponent=pin(model(q)),book=pin(folder/"sample.book"))
    validate(spec)
    local = players(spec,actor,folder,model(p),model(q))
    if policy!=spec["policy"] or config(p,q,spec)!=config(*local,spec):
        raise ValueError("Unexpected actor options or policy in training plan")
    return spec


def run_worker(spec, actor, folder, cache, cancel):
    """A worker simulates once. Only the coordinator can issue a verified receipt."""
    validate(spec)
    if duel.digest(actor)!=spec["actor"]:
        raise ValueError("This league requires a different local actor")
    policy,opp,book = (cache[spec[k]] for k in ("policy","opponent","book"))
    shutil.copyfile(book,folder/"sample.book")
    p,q = players(spec,actor,folder,policy,opp)
    with match_slots.slot(cancel):
        row = arena.run(folder,p,q,"ice",spec["seed"],spec["swap"],frames=arena.FRAME_LIMIT,
                        verify=False,timeout=1800,cancel=cancel)
    if cancel.is_set():
        raise InterruptedError("Lease ended")
    if row["fault"]:
        raise ValueError("Contributor simulation failed")
    if any(duel.digest(cache[spec[k]])!=spec[k] for k in ("policy","opponent","book")):
        raise ValueError("Model changed during simulation")
    return pool_bundle.pack(folder, spec["policy"]==spec["opponent"])


def check_paths(remote, canonical, spec):
    """Compare flags and expected basenames without opening any worker paths."""
    for name,key in (("Learner","policy"),("Snapshot","opponent")):
        local = canonical["bots"][name]
        bot = remote["bots"][name]
        if PureWindowsPath(bot["path"]).name!="frontier-io.exe":
            raise ValueError("Unexpected contributor actor")
        bot["path"] = local["path"]
        args = bot["args"]
        if not isinstance(args,list) or len(args)!=len(local["args"]):
            raise ValueError("Unexpected contributor arguments")
        for i,flag in enumerate(local["args"][:-1]):
            if flag!="--model" and flag not in LOG_FLAGS:
                continue
            expected = spec[key]+".bin" if flag=="--model" else Path(local["args"][i+1]).name
            if PureWindowsPath(args[i+1]).name!=expected:
                raise ValueError("Wrong model or telemetry path")
            args[i+1]=local["args"][i+1]
    if remote!=canonical:
        raise ValueError("Different game or actor configuration")


def expected_engine(cfg):
    """Pin the VERA startup and viewing options used by this Arena revision."""
    seats = [dict(name=r["bot"],side=r["side"],color=i,startWaypoint=r["waypoint"])
             for i,r in enumerate(cfg["lineup"])]
    return dict(map=cfg["map"],seed=cfg["seed"],rules="full",bases=True,shortGame=True,
                unitCount=0,startingCredits=10000,superweapons=True,allowPowerToggle=False,
                allowSetArchive=False,allowPaidSuperweapons=False,tickMs=22,intervalFrames=16,
                maxOrdersPerStep=128,maxFrames=arena.FRAME_LIMIT,seats=seats,mapSha256=fight_ice.MAP_SHA,
                stockMode=1,stockLayer=dict(originalRow=1,overrideFile="MPBattleMD.ini",includeSha256=[],
                overrideSha256="50406e81d7523f6be1954daab6b25bd85a8347c455f3d53dcf515d7f719b4963"),
                mcvRedeploy=True,fogOfWar=False,ruleChunks=True,terrainGems=True,harvestCargo=True,
                terrainDelta=True,observations=True,unitState=True,transportCargo=True,mapObjects=True,
                playerRoster=True,ownVeterancy=True,publicVisuals=True,undeploy=True,mapKnowledge=True,
                strategicMovement=True,nativePaths=True)


def check_result(stage, spec, cfg):
    raw = arena._results(stage)
    seats = cfg["lineup"]
    engine = json.loads((stage/"match/engine/round-1.json").read_bytes())
    manifest = json.loads((stage/"match/manifest.json").read_bytes())
    training_replays.recorded_limit(cfg,engine,raw)
    settings = manifest["settings"]
    if (engine != expected_engine(cfg)
            or raw["waypoints"]!={"p1":0,"p2":6}
            or raw["bots"]!={f"p{i+1}":r["bot"] for i,r in enumerate(seats)}
            or raw["seed"]!=spec["seed"] or raw["timingMode"]!="lockstep"
            or any(raw.get(k) for k in ("faults","timingFault","winners","nativeAiProof","nativeBrutalVerified"))
            or engine["mapSha256"]!=fight_ice.MAP_SHA or manifest["mapSha256"]!=fight_ice.MAP_SHA
            or manifest["roundHashes"]["1"]["rulesHash"]!="77cfab55410f7e53"
            or settings["lineup"]!=[dict(r,team=None) for r in seats]
            or any(settings[k]!=v for k,v in cfg.items() if k not in ("lineup","bots"))
            or any(manifest["bots"][k]["sha256"]!=spec["actor"] for k in ("Learner","Snapshot"))):
        raise ValueError("Unexpected Ice match settings or result")
    seat = "p2" if spec["swap"] else "p1"
    return dict(raw,frames_played=raw["gameTimeFrames"],fault=False,p1_seat=seat,
                score=.5 if not raw["winner"] else float(raw["winner"]==seat))


def accept(job, spec, worker, data, verifier, cancel, *, started=None, check_behavior=None):
    """Keep remote evidence separate until the local independent check succeeds."""
    folder,p,q,_,_,_,_,_,deadline = job
    started = time.monotonic() if started is None else started
    canonical = config(p,q,spec)
    with tempfile.TemporaryDirectory(dir=folder.parent,prefix=".pool-") as scratch:
        stage = Path(scratch)/"game"
        stage.mkdir()
        pool_bundle.unpack(data,stage,spec["opponent"]==spec["policy"])
        if any(duel.digest(d/"sample.book")!=spec["book"] for d in (folder,stage)):
            raise ValueError("Wrong opening book")
        check_paths(json.loads((stage/"duel.json").read_bytes()),canonical,spec)
        row = check_result(stage,spec,canonical)
        with match_slots.slot(cancel) as slot:
            begin = time.monotonic()
            left = min(1800,deadline-begin)
            if left<=0 or cancel.is_set():
                raise InterruptedError("Round ended")
            if verifier is None:
                ok = arena.verify_replay(stage,left,cancel)
                engine = dict(mode="stock")
            else:
                ok,engine = verifier(stage,left,cancel)
        if cancel.is_set() or time.monotonic() >= deadline - 1:
            raise InterruptedError("Round ended")
        if not ok:
            raise ValueError("Coordinator replay verification failed")
        row.update(verified=True,verification_engine=engine,verify_s=time.monotonic()-begin,
                   out=str(folder),wall_s=time.monotonic()-started)
        duel.write(stage/battle_host.RECEIPT,dict(schema="stock-ice-v1",slot=slot,verified_at_return=True,
                   fault=False,state=row["stateHash"],seed=spec["seed"],replay=duel.digest(arena._replay(stage)),
                   actors={name:spec["actor"] for name in ("Learner","Snapshot")},
                   verification=duel.digest(stage/"verify.log")))
        (stage/"duel.json").rename(stage/"worker-duel.json")
        duel.write(stage/"duel.json",canonical)
        origin = dict(worker=worker,job=spec["job"],bytes=len(data),sha256=hashlib.sha256(data).hexdigest(),
                      original_config=duel.digest(stage/"worker-duel.json"))
        duel.write(stage/"origin.json",origin)
        # Restore the paths the normal trainer expects. Never run a command from the bundle.
        if {f.name for f in folder.iterdir()}!={"sample.book"}:
            raise ValueError("Refusing to replace a nonempty game")
        empty = Path(scratch)/"planned"
        folder.rename(empty)
        try:
            stage.rename(folder)
            assigned = dict(p,match_runner=lambda *args,**kwargs: row)
            result = train.play_one((folder,assigned,*job[2:]))
            if result is None:
                raise InterruptedError("Training deadline expired")
            if check_behavior is not None:
                check_behavior(result[1])
            result[0]["contributor"] = origin
            duel.write(folder/"result.json",result[0])
            return result
        except BaseException:
            if folder.exists():
                folder.rename(stage)
            empty.rename(folder)
            raise
