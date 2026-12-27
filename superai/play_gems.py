"""One stock-verified, watchable Ice match with the gem controller and a committed 8M model."""
import argparse
import csv
import json
from pathlib import Path
import secrets
import uuid

import arena
import battle_host
import difficulty_probe
import duel
import field_trial
import gem_trial
import match_slots
import paired8
import replay_viewer

ACTOR = arena.RUNTIME / "campaign-io/32d343fab0/frontier-io.exe"
ACTOR_SHA = "9b38159c5b90f4e34159b6f2a156933f0044434f6e20b26864e5b8ab62afda58"
ROOT = duel.RUNS / "gem-play"


def play(enemy=6, seed=None, swap=False, version=None, actor=ACTOR):
    if seed is None:
        seed=530000000+secrets.randbelow(10000000)
    if (enemy not in gem_trial.COUNTRIES or not 1<=seed<=2147483647 or
            arena.FRAME_LIMIT!=60000 or arena.MAPS["ice"][1]!=(0,6)):
        raise ValueError("Expected a standard Ice scenario")
    state=paired8.read(paired8.OUT/"state.json")
    if version is None:
        version=state["version"]
    model=paired8.OUT/f"v{version:04d}.bin"
    _,_,book=field_trial.paired_models(paired8.ACTOR,model)
    weights=duel.digest(model)
    actor=Path(actor).resolve(strict=True)
    signature=duel.digest(actor)
    if actor==ACTOR and signature!=ACTOR_SHA:
        raise ValueError("Changed tested gem actor")
    manifest=json.loads(actor.with_name("field.json").read_text(encoding="utf-8-sig"))
    pins={Path(x["Path"]):x["Hash"].lower() for x in manifest["hashes"]}
    if pins.get(actor)!=signature or manifest["flags"]!=["/DEXPERIMENTAL_GRU=1536"]:
        raise ValueError("Expected a pinned 1536-wide controller")
    if b"--gem-scout" not in actor.read_bytes():
        raise ValueError("Rebuild the controller with gem scouting")
    folder=ROOT/f"v{version:04d}-{seed}-{uuid.uuid4().hex[:8]}"
    folder.mkdir(parents=True)
    # Keep the same sampling stream as the development probes. Only play
    # the real trajectory. Omit PPO buffers and counterfactual branches.
    p=duel.player(model,6,name="Learner",seed=seed^0x39A40DB3)
    p["exe"]=actor
    p["args"].extend([*state["settings"]["flags"],"--book",str(model.with_suffix(".book")),
                      "--short-game",str(folder/"sales.txt"),"--gem-policy","--gem-scout",
                      "--gem-log",str(folder/"gems.csv"),"--cash-log",str(folder/"cash.csv")])
    q=duel.player("native-brutal",enemy)
    cfg,_=arena._config(p,q,"ice",seed,swap,arena.FRAME_LIMIT)
    print("Playing",folder,flush=True)
    with match_slots.slot() as slot:
        result=battle_host.runner(slot).run(folder,p,q,"ice",seed,swap,
            frames=arena.FRAME_LIMIT,profile=True,verify=True,timeout=1800)
    raw=arena._results(folder)
    if (result["fault"] or not result["verified"] or not result["nativeBrutalVerified"]
            or result["score"]!=difficulty_probe.check_adjudication(raw,"brutal",arena.FRAME_LIMIT)
            or raw["stateHash"]!=result["stateHash"] or raw["seed"]!=seed
            or cfg!=paired8.read(folder/"duel.json") or duel.digest(actor)!=signature
            or duel.digest(model)!=weights or duel.digest(model.with_suffix(".book"))!=book):
        raise ValueError(f"Unverified gem match in {folder}")
    with (folder/"gems.csv").open(newline="") as f:
        rows=list(csv.DictReader(f))
    if [int(x["frame"]) for x in rows]!=list(range(0,result["frames_played"],16)):
        raise ValueError("Missing gem telemetry")
    evidence={key:duel.digest(folder/key) for key in ("gems.csv","cash.csv","duel.json","verify.log",
                "match/replays/round-1.json","match/results.jsonl","battle-host.json")}
    receipt=dict(seed=seed,enemy=enemy,swap=swap,version=version,model=weights,actor=signature,book=book,
                 state=raw["stateHash"],verified=True,frames=result["frames_played"],score=result["score"],
                 evidence=evidence,observed={k:sum(int(x[k]) for x in rows)
                                            for k in ("gem_pickups","ore_pickups","orders","stages")})
    duel.write(folder/"receipt.json",receipt)
    print({0:"Loss",.5:"Draw",1:"Win"}[receipt["score"]],receipt["frames"],"frames",receipt["observed"])
    return folder


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--enemy",type=int,choices=gem_trial.COUNTRIES,default=6)
    cli.add_argument("--seed",type=int)
    cli.add_argument("--version",type=int)
    cli.add_argument("--swap",action="store_true")
    cli.add_argument("--actor",type=Path,default=ACTOR)
    cli.add_argument("--watch",action="store_true")
    args=vars(cli.parse_args())
    watch=args.pop("watch")
    path=play(**args)
    if watch:
        replay_viewer.watch(path).wait()
