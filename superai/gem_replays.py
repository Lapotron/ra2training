"""Read-only catalog of the isolated full-length gem experiments."""
import csv
import hashlib
import json
from pathlib import Path
import re
from functools import lru_cache

import arena

KEY=r"v[0-9]{4}-[1-9][0-9]{0,9}-[a-f0-9]{8}"
FILES=("gems.csv","cash.csv","duel.json","verify.log","match/replays/round-1.json",
       "match/results.jsonl","battle-host.json")
NATIONS=("america","korea","france","germany","britain","libya","iraq","cuba","russia","yuri")


def _paths(runs,key):
    if not re.fullmatch(KEY,key):
        raise ValueError("Invalid gem match id")
    folder=Path(runs).absolute()/"gem-play"/key
    if folder.resolve(strict=True)!=folder:
        raise ValueError("Unexpected replay directory")
    stamps=[]
    for name in (*FILES,"receipt.json"):
        f=folder/name
        limit=64<<20 if name.endswith("round-1.json") else 8<<20
        if f.resolve(strict=True)!=f or not f.is_file():
            raise ValueError("Unexpected replay file")
        st=f.stat()
        if not 0<st.st_size<=limit:
            raise ValueError("Unexpected evidence size")
        stamps.append((st.st_mtime_ns,st.st_size))
    return folder,tuple(stamps)


def _check(folder,stamps):
    r=json.loads((folder/"receipt.json").read_bytes())
    digests=r["evidence"]
    if set(digests)!=set(FILES):
        raise ValueError("Missing gem match evidence")
    for name in FILES:
        with (folder/name).open("rb") as stream:
            if hashlib.file_digest(stream,"sha256").hexdigest()!=digests[name]:
                raise ValueError("Changed gem match file")
    cfg=json.loads((folder/"duel.json").read_bytes())
    proof=json.loads((folder/"battle-host.json").read_bytes())
    raw=json.loads((folder/"match/results.jsonl").read_bytes())
    args=cfg["bots"]["Learner"]["args"]
    with (folder/"gems.csv").open(encoding="ascii",newline="") as stream:
        log=list(csv.DictReader(stream))
    if ([int(row["frame"]) for row in log]!=list(range(0,r["frames"],16)) or
            sum(int(row["gem_pickups"]) for row in log)!=r["observed"]["gem_pickups"]):
        raise ValueError("Invalid gem pickup log")
    key=folder.name
    wp=6 if r["swap"] else 0
    score={"p1":1.0,"p2":0.0,None:.5}[raw["winner"]]
    if (r["verified"] is not True or proof["verified_at_return"] is not True or proof["fault"]
            or raw["nativeBrutalVerified"] is not True or raw["faults"] or raw["timingFault"]
            or not key.startswith(f"v{r['version']:04d}-{r['seed']}-")
            or not r["frames"]==raw["gameTimeFrames"]==proof["frames"]
            or not r["state"]==raw["stateHash"]==proof["state"]
            or not r["seed"]==cfg["seed"]==raw["seed"]==proof["seed"]
            or proof["config"]!=digests["duel.json"] or proof["verification"]!=digests["verify.log"]
            or proof["replay"]!=digests["match/replays/round-1.json"]
            or proof["actors"]!={"Learner":r["actor"]} or r["score"]!=score
            or cfg["map"]!="XMP32S8.MAP" or cfg["gameMode"]!="yr:battle" or cfg["rules"]!="full"
            or not cfg["shroud"] or not cfg["superweapons"] or cfg["maxFrames"] not in arena.RECORDED_LIMITS
            or not 0 < r["frames"] <= cfg["maxFrames"] or (raw["winner"] is None and r["frames"] != cfg["maxFrames"])
            or cfg["lineup"]!=[dict(bot="Learner",side=6,waypoint=wp),
                               dict(bot="native-brutal",side=r["enemy"],waypoint=6-wp)]
            or r["enemy"] not in (0,2,3,4,5,6,7,8,9) or raw["bots"]!={"p1":"Learner","p2":"native-brutal"}
            or args.count("--gem-policy")!=1 or args.count("--gem-scout")!=1):
        raise ValueError("Mismatched gem match evidence")
    return dict(source="gem-play",id=key,role="experiment",map="ice",waypoint=wp,
                map_player=args.count("--map-policy")==1, prior_survey=args.count("--map-memory")==1,
                map_trained=r.get("league")=="ice-map",
                enemy="brutal-"+NATIONS[r["enemy"]],score=score,seed=r["seed"],swap=r["swap"],
                verified=True,recorded_at=stamps[4][0]/1e9,frames_played=r["frames"],
                gem_pickups=int(r["observed"]["gem_pickups"]),version=r["version"])


@lru_cache(maxsize=128)
def _listed(folder,stamps):
    return _check(folder,stamps)


def games(runs):
    for path in (Path(runs)/"gem-play").glob("v*"):
        try:
            yield _listed(*_paths(runs,path.name))
        except (ValueError,OSError,KeyError,TypeError,IndexError,AttributeError,OverflowError,csv.Error):
            continue


def recorded(runs,key):
    folder,stamps=_paths(runs,key)
    _check(folder,stamps)
    return folder
