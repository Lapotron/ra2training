"""Run a watchable local Ice game with the squad and target controller."""
import argparse
from pathlib import Path
import secrets
import uuid

import arena
from duel import RUNS, digest, player, write
import league_pilot as pilot
import match_slots
import replay_viewer
import terrain_pool


def select(candidate=False):
    root=RUNS/"league-pilot"/"v87-column"
    plan=pilot.load(root/"plan.json")
    if (plan["version"]!=87 or plan["squad_args"]!=list(pilot.COLUMN_ARGS)
            or plan["limit"]!=arena.FRAME_LIMIT or not plan["standard_ice"]):
        raise ValueError("Unexpected Ice pilot")
    actor, = [Path(f) for f in plan["files"] if Path(f).name=="frontier-io.exe"]
    policy=pilot.model(plan["version"])
    book=policy.with_suffix(".book")
    if not actor.resolve(strict=True).is_relative_to(arena.RUNTIME/"campaign-io"):
        raise ValueError("Invalid local player")
    for path in (actor,policy,book,arena.HOST,arena.RUNNER,arena.RUNNER.with_suffix(".dll")):
        if digest(path)!=plan["files"][str(path)]:
            raise ValueError(f"Changed input {path.name}")
    if candidate:
        report=pilot.load(root/"result.json")
        if (len(report["rows"])!=len(plan["games"]) or not all(r["verified"] for r in report["rows"])
                or any(digest(root/p)!=report["files"][p] for p in ("plan.json","candidate.bin","candidate.pt"))):
            raise ValueError("Unverified candidate")
        policy=root/"candidate.bin"
    return actor,policy,book


def budget_player(student):
    # This is a separate diagnostic actor. Use its original book and policy
    # while checking that neither the planner nor the fitted head has changed.
    plan=pilot.load(RUNS/"economy"/"50e29b4746"/"plan.json")
    actor=Path(plan["actor"])
    if (actor.parent.parent!=arena.RUNTIME/"campaign-io" or actor.name!="frontier-io.exe"
            or actor.resolve(strict=True)!=actor or plan["version"]!=87 or plan["limit"]!=arena.FRAME_LIMIT):
        raise ValueError("Unexpected budget player or game settings")
    original=pilot.model(plan["version"])
    policy=original
    book=original.with_suffix(".book")
    if student:
        policy=RUNS/"economy"/"0a0364958a"/"imitation"/"candidate.bin"
        if digest(policy)!=pilot.load(policy.with_name("stats.json"))["actor"]:
            raise ValueError("Economy weights changed")
    for path in (actor,policy,book,arena.HOST,arena.RUNNER,arena.RUNNER.with_suffix(".dll")):
        if digest(path)!=plan["files"][str(path)]:
            raise ValueError(f"Changed budget input {path.name}")
    return actor,policy,book


def play(side,seed,swap,candidate,budget=None):
    terrain_pool.register()
    actor,policy,book=budget_player(budget=="student") if budget else select(candidate)
    folder=RUNS/"column-play"/f"{seed}-{uuid.uuid4().hex[:8]}"
    g=dict(kind="brutal",side=side,map="ice",seed=seed,swap=swap)
    p=player(policy,6,name="Learner",rollout=folder/"steps.dat")
    p["exe"]=actor
    p["args"].extend(["--book",str(book),"--squad-log",str(folder/"tanks.csv")])
    players=pilot.squad_players(g,folder,(p,player("native-brutal",side)),pilot.COLUMN_ARGS)
    if budget:
        p["args"].extend(["--miner-guard","--economy-expert" if budget=="expert" else "--economy-policy",
                          "--cash-log",str(folder/"cash.csv"),"--distress-log",str(folder/"distress.csv")])
    result=match_slots.run(folder,*players,"ice",seed,swap,frames=arena.FRAME_LIMIT,
                           profile=True,verify=True,timeout=1800)
    if result["fault"]:
        raise RuntimeError(f"Match fault at {folder}")
    row=pilot.verify(folder,g,players,result)
    write(folder/"receipt.json",dict(row,actor=digest(actor),policy=digest(policy),tanks=digest(folder/"tanks.csv")))
    print(folder, {1:"Win",.5:"Draw",0:"Loss"}[row["score"]],row["frames_played"],"frames",flush=True)
    return folder


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--enemy",choices=(0,4,6,7,8,9),type=int,default=0)
    p.add_argument("--seed",type=int,default=500_000_000+secrets.randbelow(50_000_000))
    p.add_argument("--swap",action="store_true")
    policy=p.add_mutually_exclusive_group()
    policy.add_argument("--candidate",action="store_true",help="Use the isolated PPO update instead of frozen v87")
    policy.add_argument("--budget",choices=["expert","student"],help="Add miner protection and the expert or imitation economy")
    p.add_argument("--watch",action="store_true",help="Open the game after stock verification")
    a=p.parse_args()
    out=play(a.enemy,a.seed,a.swap,a.candidate,a.budget)
    if a.watch:
        replay_viewer.watch(out).wait()
