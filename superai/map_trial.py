"""Play matched Ice games while holding the model, seat, opponent and random stream fixed."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from pathlib import Path
import secrets
import uuid

import arena
import battle8
import battle_host
import difficulty_probe
import duel
import field_trial
import gem_trial
import match_slots
import paired8
import play_gems
import replay_viewer

OUT = duel.RUNS / "map-trials"


def game(mode, actor, version, enemy, seed, starts, swap, frames, prior=None, room="ice", trained_map=False):
    if room == "ice":
        room = gem_trial.ice_room(starts)
    elif room in ("dune","hail-mary","egypt"):
        starts = arena.MAPS[room][1]
    else:
        raise ValueError("Unknown test map")
    if not 1 <= seed <= 2147483647 or enemy not in gem_trial.COUNTRIES or not 512 <= frames <= arena.FRAME_LIMIT:
        raise ValueError("Invalid Ice scenario")
    league = duel.RUNS/"ice-map" if trained_map else paired8.OUT
    model = league / f"v{version:04}.bin"
    if trained_map:
        import map_league
        journal = paired8.read(league/"state.json")
        if mode!="map" or not 1<=version<=journal["version"]:
            raise ValueError("Choose a completed map training checkpoint")
        row = journal["history"][version-1]
        book = row["book_sha256"]
        if (row!=paired8.read(model.with_suffix(".json"))["metrics"] or
                row["sha256"]!=duel.digest(model) or row["verified_games"]!=32 or
                row["training_actor"]!=map_league.ACTOR_SHA or Path(actor).resolve()!=map_league.ACTOR or
                duel.digest(actor)!=map_league.ACTOR_SHA or duel.digest(model.with_suffix(".book"))!=book):
            raise ValueError("Invalid map checkpoint or actor")
    else:
        _,_,book = field_trial.paired_models(paired8.ACTOR, model)
    settings = paired8.read(paired8.OUT / "state.json")["settings"]
    if mode == "base":
        actor = paired8.ACTOR
    elif mode == "gems":
        actor = play_gems.ACTOR
    elif mode != "map" or actor is None:
        raise ValueError("Supply the map-aware player")
    actor = Path(actor).resolve(strict=True)
    battle8.BattleIce(actor, model)
    signature, weights = duel.digest(actor), duel.digest(model)
    if mode == "map" and b"--map-policy" not in actor.read_bytes():
        raise ValueError("Expected a map-aware player")
    if mode == "gems" and signature != play_gems.ACTOR_SHA:
        raise ValueError("Gem reference changed")
    standard = room == "ice" and list(starts) == [0,6] and frames == arena.FRAME_LIMIT
    folder = (play_gems.ROOT if mode == "map" and standard else OUT) / f"v{version:04}-{seed}-{uuid.uuid4().hex[:8]}"
    folder.mkdir(parents=True)
    p = duel.player(model,6,name="Learner",seed=seed^0x39A40DB3)
    p["exe"] = actor
    p["args"].extend([*settings["flags"],"--book",str(model.with_suffix(".book")),
                      "--short-game",str(folder/"sales.txt"),"--cash-log",str(folder/"cash.csv"),
                      "--squad-log",str(folder/"squad.csv")])
    if mode != "base":
        p["args"].extend(["--gem-policy","--gem-scout","--gem-log",str(folder/"gems.csv")])
    if mode == "map":
        p["args"].extend(["--map-policy","--map-log",str(folder/"map.csv"),
                          "--map-survey",str(folder/"map.survey")])
        if prior:
            p["args"].extend(["--map-memory",str(prior)])
    q = duel.player("native-brutal",enemy)
    cfg,seat = arena._config(p,q,room,seed,swap,frames)
    print("Testing",mode,"at",starts[int(swap)],folder,flush=True)
    with match_slots.slot() as slot:
        result = battle_host.runner(slot).run(folder,p,q,room,seed,swap,frames=frames,profile=True,
                                              verify=True,timeout=1800)
    raw = arena._results(folder)
    if (result["fault"] or not result["verified"] or not result["nativeBrutalVerified"]
            or result["score"] != difficulty_probe.check_adjudication(raw,"brutal",frames)
            or raw["stateHash"] != result["stateHash"] or raw["seed"] != seed
            or cfg != paired8.read(folder/"duel.json") or seat != "p1" or duel.digest(actor) != signature
            or duel.digest(model) != weights or duel.digest(model.with_suffix(".book")) != book
            or cfg["lineup"][0]["waypoint"] != starts[int(swap)]):
        raise ValueError(f"Unverified map match {folder}")
    played = result["frames_played"]
    evidence = {key:duel.digest(folder/key) for key in
                ("cash.csv","duel.json","verify.log","match/replays/round-1.json","match/results.jsonl","battle-host.json")}
    observed = {}
    if mode != "base":
        evidence["gems.csv"] = duel.digest(folder/"gems.csv")
        with (folder/"gems.csv").open(newline="") as f:
            rows = list(csv.DictReader(f))
        if [int(x["frame"]) for x in rows] != list(range(0,played,16)):
            raise ValueError("Missing gem observations")
        observed = {key:sum(int(x[key]) for x in rows) for key in ("gem_pickups","ore_pickups","orders","stages")}
    receipt = dict(mode=mode,room=room,league=league.name,seed=seed,enemy=enemy,swap=swap,starts=list(starts),waypoint=starts[int(swap)],
                   version=version,model=weights,actor=signature,book=book,state=raw["stateHash"],verified=True,
                   frames=played,frame_limit=frames,score=result["score"],evidence=evidence,observed=observed)
    if mode == "map":
        receipt["map_trace"] = duel.digest(folder/"map.csv")
        receipt["survey"] = duel.digest(folder/"map.survey")
        receipt["prior"] = duel.digest(prior) if prior else None
    duel.write(folder/"receipt.json",receipt)
    print(mode,seed,starts[int(swap)],result["score"],played,observed,flush=True)
    return folder


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--mode",choices=("base","gems","map"),default="map")
    cli.add_argument("--actor",type=Path,default=arena.RUNTIME/"campaign-io/175547c519/frontier-io.exe")
    cli.add_argument("--map",choices=("ice","dune","hail-mary","egypt"),default="ice",
                     help="Other maps are isolated evaluation only")
    cli.add_argument("--memory",type=Path)
    cli.add_argument("--cold",action="store_true",help="Ignore prior surveys")
    cli.add_argument("--practice",action="store_true",help="Learn from this practice set after all games verify")
    cli.add_argument("--enemy",type=int,default=6)
    cli.add_argument("--version",type=int)
    cli.add_argument("--trained-map",action="store_true",help="Use a completed experimental map league checkpoint")
    cli.add_argument("--seed",type=int)
    cli.add_argument("--starts",type=int,nargs=2,default=[0,6])
    cli.add_argument("--frames",type=int,default=arena.FRAME_LIMIT)
    cli.add_argument("--workers",type=int,choices=range(1,5),default=2)
    cli.add_argument("--pairs",type=int,choices=range(1,9))
    cli.add_argument("--swap",action="store_true")
    cli.add_argument("--watch",action="store_true")
    a = cli.parse_args()
    if a.pairs and (a.swap or a.watch):
        cli.error("Use --pairs for paired tests or --swap/--watch for a single match")
    seed = a.seed if a.seed is not None else 540000000+secrets.randbelow(10000000)
    league = duel.RUNS/"ice-map" if a.trained_map else paired8.OUT
    version = a.version if a.version is not None else paired8.read(league/"state.json")["version"]
    jobs = ([(seed+i,side) for i in range(a.pairs) for side in (False,True)] if a.pairs else [(seed,a.swap)])
    prior = a.memory.resolve(strict=True) if a.memory else None
    if a.mode=="map" and not a.cold and not prior:
        import map_memory
        prior = map_memory.current()
    if a.cold and a.memory:
        cli.error("Choose --cold or --memory")
    if a.practice and (a.mode!="map" or a.map!="ice"):
        cli.error("Practice memory only accepts the map player on Ice")
    if a.map!="ice" and a.starts!=[0,6]:
        cli.error("--starts is for Ice only")
    with ThreadPoolExecutor(a.workers) as pool:
        paths = list(pool.map(lambda case: game(a.mode,a.actor,version,a.enemy,case[0],a.starts,case[1],a.frames,prior,a.map,a.trained_map),jobs))
    if a.practice:
        import map_memory
        print("Saved practice memory",map_memory.remember(paths))
    if a.watch:
        replay_viewer.watch(paths[0]).wait()


if __name__ == "__main__":
    main()
