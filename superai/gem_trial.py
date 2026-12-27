"""Short, matched standard Ice mechanics probes. No training, win rates or promotion."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import json
import msvcrt
from pathlib import Path
import threading
import time
import uuid

import arena
import duel
import match_slots


MODEL = duel.RUNS / "ice-pairs/v0002.bin"
WEIGHTS = "9a705f036217741d24ddd06b5fa56a013a65e0bf17988c96cf9be7cda1a21bfe"
BOOK = "fa79e67b68167e925c538012558325c31fc3af7bdba295d0932fb62ceec2009c"
ROOT = duel.RUNS / "gem-trials"
COUNTRIES = (0, 2, 3, 4, 5, 6, 7, 8, 9)
HEADER = "frame,visible,reachable,orders,stages,diversions,on_gems,on_ore,gem_pickups,ore_pickups,gem_value,ore_value".split(",")
CASH = ("frame", "credits", "miners", "refs", "tanks")
ARTIFACTS = ("duel.json", "battle-host.json", "match/results.jsonl", "match/manifest.json",
             "match/engine/round-1.json", "match/replays/round-1.json", "verify.log", "sample.book",
             "steps.dat", "cash.csv", "squad.csv", "influence.csv", "distress.csv")


def read(path):
    return json.loads(path.read_bytes())


def ice_room(starts):
    """Alternate waypoints are for isolated checks only. Preserve the training room."""
    if (not isinstance(starts,(tuple,list)) or len(starts)!=2 or starts[0]==starts[1]
            or any(type(i) is not int or not 0 <= i <= 7 for i in starts)):
        raise ValueError("Choose two different Ice waypoints in 0 through 7")
    filename,standard,rally = arena.MAPS["ice"]
    if (filename,standard)!=("XMP32S8.MAP",(0,6)):
        raise ValueError("Unexpected training room")
    if tuple(starts)==standard:
        return "ice"
    key = f"gem-ice-{starts[0]}-{starts[1]}"
    value = filename,tuple(starts),rally
    if arena.MAPS.setdefault(key,value)!=value:
        raise ValueError("Changed Ice development starts")
    return key


def fixtures(seed, seeds, side):
    if (type(seed) is not int or type(seeds) is not int or not 1 <= seeds <= 4
            or not 476400000 <= seed <= 476500000-seeds or type(side) is not int or side not in COUNTRIES):
        raise ValueError("Expected 1–4 development seeds in 4764xxxxx and a non-Korea opponent")
    return [dict(case=2*i+int(swap), seed=seed+i, side=side, swap=swap)
            for i in range(seeds) for swap in (False, True)]


def fresh(cases):
    seeds = {c["seed"] for c in cases}
    for root in (ROOT, duel.RUNS/"opening-probes", duel.RUNS/"field-trials"):
        for path in root.glob("*/plan.json"):
            plan = read(path)
            if any(c["seed"] in seeds for c in plan.get("fixtures", plan.get("games", ()))):
                raise ValueError(f"Development seed already scheduled in {path}")


def samples(path, fields, frames):
    if not 0 < path.stat().st_size <= 2 << 20:
        raise ValueError(f"Invalid telemetry size in {path}")
    with path.open(newline="", encoding="ascii") as stream:
        reader = csv.DictReader(stream, strict=True)
        header = reader.fieldnames or []
        if (header != HEADER if fields == HEADER else not set(fields) <= set(header)) or len(header) != len(set(header)):
            raise ValueError(f"Unexpected header in {path}")
        rows = []
        for frame in range(0, frames, 16):
            row = next(reader, None)
            if (not row or None in row or None in row.values() or
                    any(not row[k].isdigit() or len(row[k]) > 10 for k in fields) or int(row["frame"]) != frame):
                raise ValueError(f"Missing or invalid callback {frame} in {path}")
            rows.append({k:int(row[k]) for k in fields})
        if next(reader, None) is not None:
            raise ValueError(f"Trailing callbacks in {path}")
        return rows


def metrics(folder, frames, *, reference=False):
    cash = samples(folder/"cash.csv", CASH, frames)
    last = cash[-1]
    deltas = [b["credits"]-a["credits"] for a,b in zip(cash,cash[1:])]
    result = dict(callbacks=len(cash), last_frame=last["frame"], final_credits=last["credits"],
                  observed_credit_rises=sum(max(0,d) for d in deltas), net_cash_change=sum(deltas),
                  miners=last["miners"], refs=last["refs"], tanks=last["tanks"],
                  peak_miners=max(r["miners"] for r in cash), miner_samples=sum(r["miners"] for r in cash),
                  third_miner=next((r["frame"] for r in cash if r["miners"] >= 3), None),
                  checkpoints=[r for r in cash if r["frame"] in (4096,6144,8192,last["frame"])])
    if reference:
        return result
    gems = samples(folder/"gems.csv", HEADER, frames)
    if any(g["gem_value"] != 50*g["gem_pickups"] or g["ore_value"] != 25*g["ore_pickups"] for g in gems):
        raise ValueError("Pickup values disagree with observed bales")
    for key in ("visible","reachable"):
        result[key+"_callbacks"] = sum(g[key] > 0 for g in gems)
        result[key+"_peak"] = max(g[key] for g in gems)
    result.update({k:sum(g[k] for g in gems) for k in HEADER[3:]})
    result["pickup_value"] = result["gem_value"] + result["ore_value"]
    return result


def summarize(plan, rows):
    modes = list(plan["actors"])
    expected = {(c["case"],m) for c in plan["fixtures"] for m in modes}
    by_case = {(row["case"],row["mode"]):row for row in rows}
    if (not plan["mechanics_only"] or len(rows) != len(expected) or set(by_case) != expected
            or set(modes) not in ({"base","gem"}, {"base","gem","reference"})):
        raise ValueError("Incomplete or duplicated probe")
    keys = ("gem_pickups","ore_pickups","pickup_value","orders","stages","diversions",
            "visible_callbacks","reachable_callbacks","on_gems","on_ore","final_credits",
            "observed_credit_rises","miners","miner_samples","refs","tanks")
    comparisons = []
    for case in plan["fixtures"]:
        group = {m:by_case[case["case"],m] for m in modes}
        for m,r in group.items():
            if (not r["verified"] or r["frames"] != plan["frame_limit"] or r["actor"] != plan["actors"][m]["sha"]
                    or any(r[k] != v for k,v in case.items()) or r["weights"] != WEIGHTS or r["book"] != BOOK):
                raise ValueError("Mismatched fixture or actor")
        base, gem = group["base"], group["gem"]
        if "reference" in group:
            ref = group["reference"]
            if (ref["state"] != base["state"] or any(ref["evidence"][f] != base["evidence"][f]
                    for f in ("steps.dat","cash.csv","influence.csv","squad.csv","distress.csv"))):
                raise ValueError(f"Disabled-policy parity failed on case {case['case']}")
        diff = {k:gem["metrics"][k]-base["metrics"][k] for k in keys}
        comparisons.append(dict(**case, state_changed=gem["state"] != base["state"], delta=diff))
    totals = {m:{k:sum(by_case[c["case"],m]["metrics"][k] for c in plan["fixtures"]) for k in keys}
              for m in ("base","gem")}
    return dict(mechanics_only=True, verified_probes=len(rows), fixtures=len(comparisons),
                reference_parity=True if "reference" in modes else None, totals=totals,
                delta={k:totals["gem"][k]-totals["base"][k] for k in keys}, comparisons=comparisons,
                interpretation="Totals across matched starts. Pickup value is a bale proxy. Cash rises include other credits and overlap spending. Neither is delivered mining income.")


def evidence(folder, mode):
    return {f:duel.digest(folder/f) for f in (*ARTIFACTS, *(("gems.csv","miners.csv") if mode != "reference" else ()))}


def check_game(folder, plan, case, mode, expected, result):
    import battle_host
    import difficulty_probe
    import league_pilot
    frames = plan["frame_limit"]
    proof = read(folder/battle_host.RECEIPT)
    raw = arena._results(folder)
    engine = read(folder/"match/engine/round-1.json")
    actor = plan["actors"][mode]
    hashes = evidence(folder,mode)
    difficulty_probe.check_adjudication(raw,"brutal",frames)
    if (result["fault"] or not result["verified"] or not result["nativeBrutalVerified"]
            or raw["status"] != "timeout" or raw["gameTimeFrames"] != frames or proof["frames"] != frames
            or result["frames_played"] != frames or proof["fault"] or not proof["verified_at_return"]
            or not proof["state"] == raw["stateHash"] == result["stateHash"]
            or not proof["seed"] == raw["seed"] == case["seed"] == engine["seed"]
            or engine["maxFrames"] != frames or engine["map"] != expected["map"]
            or engine["mapSha256"] != plan["map_sha256"] or read(folder/"duel.json") != expected
            or proof["proof"] != battle_host.PROOF_SHA or proof["config"] != hashes["duel.json"]
            or proof["actors"] != {"Learner":actor["sha"]} or duel.digest(actor["actor"]) != actor["sha"]
            or proof["verification"] != hashes["verify.log"] or proof["replay"] != hashes["match/replays/round-1.json"]
            or duel.digest(MODEL) != WEIGHTS or hashes["sample.book"] != BOOK):
        raise ValueError(f"Incomplete horizon or unverified mechanics probe in {folder}")
    ep = duel.read_steps(folder/"steps.dat",result["score"])
    league_pilot.read_influence(folder/"influence.csv",ep,frames)
    data = metrics(folder,frames,reference=mode=="reference")
    return dict(**case,mode=mode,actor=actor["sha"],book=BOOK,weights=WEIGHTS,state=raw["stateHash"],
                frames=frames,verified=True,evidence=hashes,metrics=data)


class Stop(threading.Event):
    def __init__(self, root, minutes):
        super().__init__()
        self.deadline = time.monotonic()+minutes*60
        self.root = root

    def is_set(self):
        return (super().is_set() or time.monotonic() >= self.deadline or (self.root/"STOP").exists()
                or (MODEL.parent/"STOP").exists())


def run(actor, seed, seeds=1, side=6, frames=8192, workers=2, reference=False, minutes=45,
        starts=(0,6), regression=None, scout=False):
    room=ice_room(starts)
    cases = fixtures(seed,seeds,side)
    if (frames not in range(8192,12289,128) or not 1 <= workers <= 4 or not 1 <= minutes <= 90
            or arena.MAPS["ice"][:2] != ("XMP32S8.MAP",(0,6))):
        raise ValueError("Invalid Ice probe limits")
    actor = Path(actor).resolve(strict=True)
    binary = actor.read_bytes()
    if not all(flag in binary for flag in (b"--gem-policy",b"--gem-log",b"--gem-inspect")):
        raise ValueError("Expected an actor with gem diagnostics and policy flags")
    if scout and b"--gem-scout" not in binary:
        raise ValueError("Actor does not support local reconnaissance")
    import battle8
    import battle_host
    import field_trial
    import paired8
    import rapid8

    _,_,book = field_trial.paired_models(paired8.ACTOR, MODEL)
    if duel.digest(MODEL) != WEIGHTS or book != BOOK:
        raise ValueError("Unexpected paired checkpoint or opening book")
    field_trial.torch.set_num_threads(1)
    modes = ("reference","base","gem") if reference else ("base","gem")
    players = {m:battle8.BattleIce(paired8.ACTOR if m=="reference" else actor, MODEL) for m in modes}
    root = ROOT / uuid.uuid4().hex[:10]
    stop = Stop(root,minutes)
    if stop.is_set():
        raise InterruptedError("Campaign stop requested")
    ROOT.mkdir(exist_ok=True)
    with (ROOT/"probe.lock").open("a+b") as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        prior={}
        if regression is None:
            fresh(cases)
        else:
            # Reproduce a previously observed failure. Keep these cases separate
            # from held-out evidence and require an identical baseline state.
            regression=Path(regression).resolve(strict=True)
            previous=read(regression/"plan.json")
            if (regression.parent!=ROOT.resolve() or previous["fixtures"]!=cases
                    or previous["frame_limit"]!=frames or previous.get("starts",[0,6])!=list(starts)
                    or not previous["mechanics_only"] or previous["weights"]!=WEIGHTS or previous["book"]!=BOOK
                    or read(regression/"summary.json")["plan_sha256"]!=duel.digest(regression/"plan.json")):
                raise ValueError("Regression must reproduce a completed probe with identical conditions")
            for c in cases:
                folder=regression/f"{c['case']:02d}"/"base"
                ev=read(folder/"evidence.json")
                if (not ev["verified"] or ev["plan_sha256"]!=duel.digest(regression/"plan.json")
                        or ev["state"]!=arena._results(folder)["stateHash"]
                        or any(duel.digest(folder/f)!=ev["evidence"][f] for f in ARTIFACTS)):
                    raise ValueError("Regression evidence changed")
                prior[c["case"]]=ev["state"]
        root.mkdir()
        plan = dict(mechanics_only=True,fixtures=cases,frame_limit=frames,workers=workers,minutes=minutes,
                    starts=list(starts),regression=regression.name if regression else None,gem_scout=scout,
                    model=str(MODEL),weights=WEIGHTS,book=BOOK,script=duel.digest(__file__),
                    map_sha256="1098b6556114e5a6da206efc9090852cca4c96c2b683a399cd05aae75a416fa7",
                    actors={m:p.reader for m,p in players.items()},flags=[*battle8.FLAGS,*rapid8.FLAGS],
                    gem_policy=["gem"],gem_log=["base","gem"],proof=battle_host.PROOF_SHA)
        duel.write(root/"plan.json",plan)
        pin=duel.digest(root/"plan.json")
        print(root,flush=True)

        def play(case,mode):
            folder = root/f"{case['case']:02d}"/mode
            folder.mkdir(parents=True)
            seat = duel.player(MODEL,6,name="Learner",seed=case["seed"],rollout=folder/"steps.dat")
            seat["exe"] = Path(players[mode].reader["actor"])
            players[mode].prepare(seat,folder/"sample.book",case["seed"])
            seat["args"].extend(["--choice",str(folder/"choice.txt"),"--book",str(folder/"sample.book"),
                "--short-game",str(folder/"sales.txt"),*rapid8.FLAGS,"--micro-log",str(folder/"micro.csv"),
                "--micro-teach",str(folder/"micro.dat")])
            if mode != "reference":
                seat["args"].extend(["--gem-log",str(folder/"gems.csv"),"--gem-inspect",str(folder/"miners.csv")])
            if mode == "gem":
                seat["args"].append("--gem-policy")
                if scout:
                    seat["args"].append("--gem-scout")
            enemy = duel.player("native-brutal",case["side"])
            expected,_ = arena._config(seat,enemy,room,case["seed"],case["swap"],frames)
            with match_slots.slot(cancel=stop,retry_s=.8) as slot:
                remaining=min(1600,stop.deadline-time.monotonic())
                if remaining<5 or stop.is_set():
                    raise InterruptedError("Probe budget expired")
                r = battle_host.runner(slot).run(folder,seat,enemy,room,case["seed"],case["swap"],
                    frames=frames,profile=True,verify=True,timeout=remaining,cancel=stop)
            if stop.is_set() or r["fault"] or not r["verified"]:
                raise RuntimeError(f"Cancelled or failed probe at {folder}")
            row = check_game(folder,plan,case,mode,expected,r)
            if prior and mode=="base" and row["state"]!=prior[case["case"]]:
                raise ValueError("The regression no longer reproduces the original baseline")
            row["plan_sha256"]=pin
            duel.write(folder/"evidence.json",row)
            return row

        results=[]
        with ThreadPoolExecutor(workers) as pool:
            jobs=[pool.submit(play,c,m) for c in cases for m in modes]
            try:
                for job in as_completed(jobs):
                    r=job.result()
                    results.append(r)
                    print(len(results),r["case"],r["mode"],r["metrics"].get("pickup_value"),flush=True)
            except BaseException:
                stop.set()
                for task in jobs:
                    task.cancel()
                raise
        if pin != duel.digest(root/"plan.json"):
            raise ValueError("Changed probe plan")
        for row in results:
            folder = root/f"{row['case']:02d}"/row["mode"]
            if read(folder/"evidence.json") != row or evidence(folder,row["mode"]) != row["evidence"]:
                raise ValueError("Changed probe evidence")
        summary = summarize(plan,results)
        summary.update(starts=plan["starts"],regression=plan["regression"])
        duel.write(root/"summary.json",dict(summary,plan_sha256=pin))
        print(json.dumps(summary),flush=True)
        return root


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--actor",type=Path,required=True)
    parser.add_argument("--seed",type=int,required=True)
    parser.add_argument("--seeds",type=int,default=1)
    parser.add_argument("--side",type=int,choices=COUNTRIES,default=6)
    parser.add_argument("--frames",type=int,default=8192)
    parser.add_argument("--workers",type=int,default=2)
    parser.add_argument("--reference",action="store_true",help="Also require parity with paired8.ACTOR")
    parser.add_argument("--minutes",type=int,default=45)
    parser.add_argument("--starts",type=int,nargs=2,default=[0,6],metavar=("FIRST","SECOND"))
    parser.add_argument("--regression",type=Path,help="Repeat an existing probe as a regression, never held out")
    parser.add_argument("--scout",action="store_true",help="Use a second available dog to survey near the yard")
    run(**vars(parser.parse_args()))
