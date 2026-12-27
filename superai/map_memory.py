"""Accumulate only the player's terrain and resource sightings after verified practice.

Never consumes opponent telemetry, game map files, replay commands or benchmark
outcomes. All workers in a comparison read the same immutable survey.
"""
from contextlib import contextmanager
import hashlib
import json
import msvcrt
from pathlib import Path
import re
from tempfile import NamedTemporaryFile

import arena

ROOT = arena.ROOT / "runs/map-memory"
MAGIC = "RA2SURVEY1"
LIMIT = 32 << 20


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def current(root=ROOT):
    journal = root / "current.json"
    if not journal.exists():
        return None
    expected = read(journal)["sha256"]
    if not re.fullmatch("[a-f0-9]{64}",expected):
        raise ValueError("Invalid survey key")
    path = root / (expected + ".survey")
    if digest(path) != expected:
        raise ValueError("Changed survey")
    return path


def parse(path):
    if not 0 < path.stat().st_size <= LIMIT:
        raise ValueError("Invalid survey size")
    with path.open(encoding="ascii") as f:
        if next(f,"").strip() != MAGIC:
            raise ValueError("Invalid map survey format")
        for line in f:
            key,w,h,x,y,kind,resource = map(int,line.split())
            if not (0<key<2**64 and 0<w<=512 and 0<h<=512 and 0<=x<512 and 0<=y<512
                    and 0<=kind<12 and 0<=resource<=2):
                raise ValueError("Invalid map coordinates")
            yield (key,w,h,x,y),(kind,resource)


def merge(paths):
    tiles = {}
    for path in paths:
        for point,(kind,resource) in parse(path):
            prior,hint = tiles.get(point,(kind,0))
            if prior!=kind:
                raise ValueError("Terrain changed for this map. Keep the old survey separate.")
            tiles[point] = (kind,max(hint,resource))
    if not tiles:
        raise ValueError("Empty map survey")
    text = MAGIC + "\n" + "".join(" ".join(map(str,(*point,*tiles[point])))+"\n" for point in sorted(tiles))
    data = text.encode("ascii")
    if len(data)>LIMIT:
        raise ValueError("Survey too large")
    return data,len(tiles)


def verified(folder):
    receipt = read(folder/"receipt.json")
    proof = read(folder/"battle-host.json")
    config = read(folder/"duel.json")
    bot = config["bots"]["Learner"]
    args = bot["args"]
    survey = folder/"map.survey"
    if (receipt.get("mode")!="map" or receipt["verified"] is not True or
            proof["verified_at_return"] is not True or proof["fault"] or
            proof["config"]!=digest(folder/"duel.json") or proof["verification"]!=digest(folder/"verify.log")
            or proof["state"]!=receipt["state"] or proof["actors"]["Learner"]!=receipt["actor"]
            or receipt["seed"]!=proof["seed"] or config["shroud"] is not True
            or args.count("--map-policy")!=1 or args.count("--map-survey")!=1
            or Path(args[args.index("--map-survey")+1])!=survey or digest(survey)!=receipt["survey"]):
        raise ValueError("Practice survey failed its match checks")
    return survey


@contextmanager
def lock(root):
    root.mkdir(parents=True,exist_ok=True)
    with (root/"writer.lock").open("a+b") as f:
        f.seek(0)
        msvcrt.locking(f.fileno(),msvcrt.LK_LOCK,1)
        try:
            yield
        finally:
            f.seek(0)
            msvcrt.locking(f.fileno(),msvcrt.LK_UNLCK,1)


def atomic(path,data):
    with NamedTemporaryFile(dir=path.parent,delete=False) as f:
        f.write(data)
    Path(f.name).replace(path)


def remember(folders,root=ROOT):
    if not folders:
        raise ValueError("Missing verified practice games")
    surveys = [verified(f) for f in folders]
    with lock(root):
        prior = current(root)
        data,count = merge(([prior] if prior else [])+surveys)
        sha = hashlib.sha256(data).hexdigest()
        target = root / (sha+".survey")
        if not target.exists():
            atomic(target,data)
        if digest(target)!=sha:
            raise ValueError("Survey hash conflict")
        previous = read(root/"current.json")["sources"] if prior else []
        sources = sorted(set(previous).union(f.parent.name+"/"+f.name for f in surveys))
        atomic(root/"current.json", json.dumps(dict(sha256=sha,tiles=count,sources=sources),indent=2).encode())
    return target
