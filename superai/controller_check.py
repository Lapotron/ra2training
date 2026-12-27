"""Compare an Ice controller with frozen, previously verified development games."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import uuid

import arena
import benchmark
import campaign
import challenge
from duel import digest, player, RUNS, write
import formation_trial
from league_check import compare
from league_pilot import load, model
import match_slots
import terrain_pool


def checked(folder, game, seat, result, actor):
    raw = arena._results(folder)
    expected, side = arena._config(seat,player("native-brutal",game["side"]),game["map"],
                                   game["seed"],game["swap"],arena.FRAME_LIMIT)
    score = .5 if raw["winner"] is None else int(raw["winner"] == side)
    frames = raw["gameTimeFrames"]
    if (not result["verified"] or not result["nativeBrutalVerified"] or not raw["nativeBrutalVerified"]
            or raw["faults"] or raw["timingFault"] or raw["seed"]!=game["seed"]
            or raw["status"] not in ("timeout","finished") or raw["stateHash"]!=result["stateHash"]
            or frames!=result["frames_played"] or score!=result["score"]
            or (raw["status"]=="timeout" and frames!=arena.FRAME_LIMIT)
            or expected!=load(folder/"duel.json")
            or load(folder/"match/manifest.json")["bots"]["Iraq"]["sha256"]!=digest(actor)
            or not (folder/"verify.log").read_text().strip().endswith(
                f" final_tick={frames} hash={raw['stateHash']}")):
        raise ValueError(f"Unverified result at {folder}")
    return dict(score=score,frames=frames,hash=raw["stateHash"],verified=True,
                folder=str(folder),evidence=benchmark._evidence(folder))


def run(actor,version,mode,workers):
    terrain_pool.register()
    policy = model(version)
    book = policy.with_suffix(".book")
    panel = campaign.OUT/"development"/policy.stem
    games = sorted(campaign.development(version),key=lambda r:r["map"]!="ice")
    flags = list(formation_trial.FLAGS[mode])
    root = RUNS/"controller-check"/uuid.uuid4().hex[:10]
    root.mkdir(parents=True)
    pins = {str(p):digest(p) for p in (policy,book,campaign.ACTOR,actor,arena.HOST,arena.RUNNER,
                                       arena.RUNNER.with_suffix(".dll"),arena.RUNTIME/"archives.json")}
    base = {}
    for g in games:
        key = f"{g['seed']}-{int(g['swap'])}"
        row = load(panel/(key+".json"))
        folder = (panel/row["folder"]).resolve(strict=True)
        if (not folder.is_relative_to(panel) or row["game"]!=g or
                row["sha256"]!={"model":digest(policy),"book":digest(book),"actor":digest(campaign.ACTOR)}):
            raise ValueError("Control mismatch")
        seat = challenge.policy(campaign.ACTOR,policy,book)
        base[key] = checked(folder,g,seat,row,campaign.ACTOR)
        if row["evidence"]!=base[key]["evidence"]:
            raise ValueError("Development game changed")
    write(root/"plan.json",dict(version=version,flags=flags,files=pins,games=games,controls=base))
    print("Frozen controller screen",root,flush=True)
    def play(g):
        key = f"{g['seed']}-{int(g['swap'])}"
        out = root/key
        seat = challenge.policy(actor,policy,book)
        seat["args"].extend(flags)
        r = match_slots.run(out,seat,player("native-brutal",g["side"]),g["map"],g["seed"],g["swap"],
                            frames=arena.FRAME_LIMIT,verify=True,timeout=1800)
        if r["fault"] or not r.get("verified"):
            raise RuntimeError(f"Failed game at {out}")
        row = dict(game=g,parent=base[key],candidate=checked(out,g,seat,r,actor))
        write(out/"receipt.json",row)
        print(key,g["map"],row["parent"]["score"],row["candidate"]["score"],flush=True)
        return row
    with ThreadPoolExecutor(workers) as pool:
        rows = list(pool.map(play,games))
    if any(digest(Path(p))!=h for p,h in pins.items()):
        raise ValueError("Changed inputs")
    summary = {k:compare([r for r in rows if (r["game"]["map"]=="ice")==ice])
               for k,ice in (("ice",True),("transfer",False))}
    write(root/"results.json",dict(plan=digest(root/"plan.json"),rows=rows,summary=summary,promoted=False))
    print(summary,flush=True)
    return root


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("actor",type=Path)
    p.add_argument("--version",type=int,required=True)
    p.add_argument("--mode",choices=tuple(formation_trial.FLAGS),default="column")
    p.add_argument("--workers",type=int,choices=range(1,19),default=10)
    a=p.parse_args()
    run(a.actor.resolve(strict=True),a.version,a.mode,a.workers)
