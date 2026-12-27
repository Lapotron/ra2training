"""Matched stock Ice games with an explicit economic teacher and the same combat controller."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import uuid

import arena
from duel import RUNS, digest, player, write
import league_pilot as pilot
import match_slots
import terrain_pool

SIDES = (0,0,6,6,9,9,4,4)


def run(actor, workers, guard=False, student=None):
    terrain_pool.register()
    model = pilot.model(87)
    book = model.with_suffix(".book")
    files = [model,book,model.with_suffix(".pt"),actor,arena.HOST,arena.RUNNER,
             arena.RUNNER.with_suffix(".dll"),arena.RUNTIME/"archives.json"]
    common = [*pilot.COLUMN_ARGS]
    if guard:
        common.append("--miner-guard")
    flags = dict(base=list(common),expert=common+["--economy-expert"])
    if student:
        files.append(student)
        flags["student"]=common+["--economy-policy"]
    offset = 450_100_000+100*int(guard)+200*int(bool(student))
    games = [dict(kind="brutal",map="ice",side=side,swap=bool(i%2),seed=offset+i)
             for i,side in enumerate(SIDES)]
    root = RUNS/"economy"/uuid.uuid4().hex[:10]
    root.mkdir(parents=True)
    print("Frozen Ice budget experiments",root,flush=True)
    pins = {str(f):digest(f) for f in files}
    write(root/"plan.json",dict(files=pins,version=87,actor=str(actor),modes=flags,
                                seeds=[g["seed"] for g in games],fixtures=games,limit=arena.FRAME_LIMIT))
    plan_hash=digest(root/"plan.json")

    def play(job):
        g,mode=job
        folder=root/f"{g['seed']}-{mode}"
        seat=player(student if mode=="student" else model,6,name="Learner",
                    seed=g["seed"],rollout=folder/"steps.dat")
        seat["exe"]=actor
        seat["args"].extend(["--book",str(book),"--short-game",str(folder/"sales.txt"),
                             "--cash-log",str(folder/"cash.csv"),*flags[mode]])
        if guard:
            seat["args"].extend(["--distress-log",str(folder/"distress.csv")])
        players=seat,player("native-brutal",g["side"])
        r=match_slots.run(folder,*players,"ice",g["seed"],g["swap"],
                          frames=arena.FRAME_LIMIT,verify=True,profile=True,timeout=1800)
        if r["fault"] or not r["verified"]:
            raise RuntimeError(f"Failed at {folder}")
        valid=pilot.verify(folder,g,players,r)
        rec=dict(mode=mode,seed=g["seed"],side=g["side"],swap=g["swap"],score=valid["score"],
                 frames=valid["frames_played"],hash=valid["stateHash"],verified=True,
                 trajectory=valid["trajectory"],cash=digest(folder/"cash.csv"),plan=plan_hash,
                 evidence=valid["evidence"])
        if guard:
            rec["distress"]=digest(folder/"distress.csv")
        write(folder/"receipt.json",rec)
        print(folder.name,rec["score"],rec["frames"],flush=True)
        return rec

    jobs=[(g,mode) for i,g in enumerate(games) for mode in (list(flags) if i%2 else list(flags)[::-1])]
    with ThreadPoolExecutor(workers) as pool:
        rows=list(pool.map(play,jobs))
    if any(digest(Path(p))!=h for p,h in pins.items()) or plan_hash!=digest(root/"plan.json"):
        raise ValueError("Experiment input changed")
    write(root/"results.json",dict(rows=rows,plan=plan_hash))
    return root


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("actor",type=Path)
    p.add_argument("--workers",type=int,choices=range(1,17),default=10)
    p.add_argument("--guard",action="store_true")
    p.add_argument("--student",type=Path)
    a=p.parse_args()
    print(run(a.actor.resolve(strict=True),a.workers,a.guard,a.student.resolve(strict=True) if a.student else None))
