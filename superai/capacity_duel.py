"""Run paired, replay-verified Ice duels with isolated width checkpoints."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import uuid

import arena
from duel import digest, player, write
import league_pilot as pilot
import match_slots
import terrain_pool


def run(source, actors, workers):
    terrain_pool.register()
    report = pilot.load(source / "metrics.json")
    book = pilot.model(87).with_suffix(".book")
    widths = report["widths"]
    names = [f"w{w}" for w in widths]
    binaries = {mode:source/f"{mode}.bin" for mode in names}
    if (not 1 <= workers <= match_slots.WORKERS or widths != [256, 512, 768, 1536]
            or len(set(actors)) != len(widths) or report["parent"] != digest(book.with_suffix(".bin"))
            or len(report["trials"]) != len(widths) * len(report["seeds"])):
        raise ValueError("Expected a complete frozen comparison")
    executables = dict(zip(names, actors, strict=True))
    trials = {f"w{r['width']}":r for r in report["trials"] if r["seed"] == report["match_seed"]}
    for name, path in binaries.items():
        if trials[name]["binary"] != digest(path) or trials[name]["checkpoint"] != digest(path.with_suffix(".pt")):
            raise ValueError("Wrong checkpoint")
    flags = {n:[*pilot.COLUMN_ARGS, "--miner-guard", "--economy-policy"] for n in names}
    games = [dict(kind="brutal", map="ice", side=side, swap=bool(i%2), seed=461_300_000+i)
             for i,side in enumerate((0,0,6,6,9,9))]
    used = {r["seed"] for r in report["train"] + report["heldout"]}
    if used.intersection(g["seed"] for g in games):
        raise ValueError("Scenario seed overlaps training or validation")
    files = [source/"metrics.json", book, *binaries.values(), *actors, arena.HOST, arena.RUNNER,
             arena.RUNNER.with_suffix(".dll"), arena.RUNTIME/"archives.json"]
    pins = {str(f):digest(f) for f in files}
    folder = source / "matches" / uuid.uuid4().hex[:10]
    folder.mkdir(parents=True)
    write(folder/"plan.json", dict(version=87, files=pins, actors={k:str(v) for k,v in executables.items()},
                                   modes=flags, fixtures=games, seeds=[g["seed"] for g in games],
                                   greedy=True, limit=arena.FRAME_LIMIT, match_seed=report["match_seed"]))
    stamp = digest(folder/"plan.json")
    print(folder, flush=True)

    def play(job):
        game, name = job
        out = folder/f"{game['seed']}-{name}"
        seat = player(binaries[name], 6, name="Learner", rollout=out/"steps.dat")
        seat["exe"] = executables[name]
        seat["args"].extend(["--book",str(book),"--short-game",str(out/"sales.txt"),*flags[name]])
        players = seat, player("native-brutal", game["side"])
        result = match_slots.run(out,*players,"ice",game["seed"],game["swap"],
                                 frames=arena.FRAME_LIMIT, profile=True, verify=True, timeout=1800)
        if result["fault"] or not result["verified"]:
            raise RuntimeError(f"Invalid game in {out} {result.get('error')}")
        valid = pilot.verify(out,game,players,result)
        rec = dict(mode=name, seed=game["seed"], side=game["side"], swap=game["swap"], score=valid["score"],
                   frames=valid["frames_played"], hash=valid["stateHash"], verified=True, plan=stamp,
                   trajectory=valid["trajectory"], evidence=valid["evidence"])
        write(out/"receipt.json",rec)
        print(out.name, rec["score"], rec["frames"], flush=True)
        return rec

    jobs = [(game,mode) for i,game in enumerate(games) for mode in names[i%4:]+names[:i%4]]
    with ThreadPoolExecutor(workers) as pool:
        rows = list(pool.map(play,jobs))
    if any(digest(Path(p))!=h for p,h in pins.items()) or stamp!=digest(folder/"plan.json"):
        raise ValueError("Experiment input changed")
    write(folder/"results.json",dict(rows=rows,plan=stamp))
    return folder


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("source",type=Path)
    p.add_argument("actors",type=Path,nargs=4,help="Executables in order 256, 512, 768, 1536")
    p.add_argument("--workers",type=int,choices=range(1,25),default=12)
    a=p.parse_args()
    print(run(a.source.resolve(strict=True), [f.resolve(strict=True) for f in a.actors], a.workers))
