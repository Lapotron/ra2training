"""Local, read-only Ice ratings from verified checkpoint games.

A score belongs to a specific checkpoint, country and controller style.
Score one seed after both starts finish. The native benchmark is independent.
"""
from collections import Counter, defaultdict
from dataclasses import dataclass
from functools import lru_cache
import json
import math
from pathlib import Path
import threading
import time

import training_replays as tr

BASE = 1500.
K = 24.
PROVISIONAL = 12
LABELS = {"ice-pairs": "Paired", "ice-map":"Map", "ice-remote": "Remote", "ice-remote-v0036": "Remote36", "ice-remote-v0046": "Remote46", "ice-remote-v0047": "Remote47", "ice-remote-tactics": "Tactics", "ice-selfplay": "Self-play", "ice-rapid": "Rapid"}
_lock = threading.Lock()


@dataclass(frozen=True, order=True)
class Player:
    branch: str
    version: int
    side: int
    style: str
    digest: str

    @property
    def label(self):
        return f"{LABELS[self.branch]} v{self.version:04}"


@dataclass(frozen=True)
class Result:
    version: int
    seed: int
    swap: bool
    learner: Player
    opponent: Player
    score: float
    proof: str


def expected(a,b):
    return 1.0 / (1.0 + 10.0 ** ((b-a)/400.0))


def rate(results, *, latest, updated=0, invalid=0, mirrors=0, branch="ice-pairs"):
    """All pair updates in one checkpoint use ratings at the start of that round."""
    groups=defaultdict(list)
    seen=Counter()
    for row in results:
        groups[row.seed].append(row)
        seen[row.proof]+=1
    rounds=defaultdict(list)
    for group in groups.values():
        if len(group)!=2:
            invalid+=1
            continue
        a,b=group
        if (a.version!=b.version or type(a.swap)!=bool or type(b.swap)!=bool or a.swap==b.swap
                or a.learner!=b.learner or a.opponent!=b.opponent or a.learner.side!=6
                or any(r.score not in (0.,.5,1.) or type(r.score)==bool or seen[r.proof]!=1 for r in group)):
            invalid+=1
            continue
        if a.learner.digest==a.opponent.digest:
            mirrors+=2
            continue
        scores = (b.score,a.score) if a.swap else (a.score,b.score)
        rounds[a.version].append((a.learner,a.opponent,scores))

    ratings=defaultdict(lambda:BASE)
    records=defaultdict(Counter)
    starts=(Counter(),Counter())
    roles=defaultdict(set)
    adjacent=defaultdict(set)
    pairs=0
    for version in sorted(rounds):
        changes=defaultdict(list)
        for a,b,scores in rounds[version]:
            delta=K*(sum(scores)/2-expected(ratings[a],ratings[b]))
            changes[a].append(delta)
            changes[b].append(-delta)
            records[a].update(scores)
            for i,score in enumerate(scores):
                starts[i][score]+=1
            records[b].update(1-score for score in scores)
            roles[a].add("learner")
            roles[b].add("opponent")
            adjacent[a].add(b)
            adjacent[b].add(a)
            pairs+=1
        for player,values in changes.items():
            ratings[player]+=math.fsum(values)

    # Even in one run, disconnected sets have no common strength reference.
    pools=[]
    seen_players=set()
    for start in sorted(adjacent):
        if start in seen_players:
            continue
        pool=set()
        todo=[start]
        while todo:
            player=todo.pop()
            if player not in pool:
                pool.add(player)
                todo.extend(adjacent[player]-pool)
        pools.append(pool)
        seen_players.update(pool)
    rows=[]
    for number,pool in enumerate(sorted(pools,key=lambda g:(-len(g),min(g))),1):
        for player in sorted(pool,key=lambda p:(-ratings[p],p)):
            scores=records[player]
            n=scores.total()//2
            rows.append(dict(label=player.label,country=tr.COUNTRIES[player.side].title(),style=player.style,
                             pool=number,rating=round(ratings[player],2),pairs=n,games=n*2,
                             wins=scores[1.],draws=scores[.5],losses=scores[0.],
                             provisional=n<PROVISIONAL,
                             role="both" if len(roles[player])==2 else next(iter(roles[player]))))
    def split(counters):
        return [dict(waypoint=w,wins=c[1.],draws=c[.5],losses=c[0.],games=c.total())
                for w,c in zip((0,6),counters)]
    return dict(rated_games=2*pairs,pairs=pairs,skipped_mirrors=mirrors,invalid_pairs=invalid,
                learner_starts=split(starts),
                latest=latest,updated=updated,rows=rows,unrated=f"{LABELS[branch]} v{latest:04}",
                k=K,initial=BASE,provisional_pairs=PROVISIONAL)


@lru_cache(maxsize=8192)
def _verified(folder,model,pins,stamps,serialized,settings):
    # Stamps for all recorded files and immutable settings are part of the
    # cache key. Appending a new journal entry needn't rehash old replays.
    proof=tr._listing(folder,model,pins,stamps,serialized)
    cfg=tr._read(folder/"duel.json")
    if (not proof["verified"] or proof["frame_limit"] not in tr.arena.RECORDED_LIMITS
            or proof["frame_limit"]!=cfg["maxFrames"] or cfg["map"]!="XMP32S8.MAP"
            or cfg["rules"]!="full" or cfg["gameMode"]!="yr:battle" or cfg["intervalFrames"]!=16
            or not cfg["superweapons"] or not cfg["shroud"] or cfg["crates"]
            or cfg["startingCredits"]!=10000 or not cfg["shortGame"] or cfg["unitCount"]!=0):
        raise ValueError("Unverified or nonstandard Ice result")
    return True


def audit(root):
    """Recheck evidence file metadata immediately. Never launch a match or replay."""
    root=Path(root).absolute()
    if root.name not in tr.PAIRED_RUNS or root!=root.resolve():
        raise ValueError("Expected the paired Ice league")
    state=root/"state.json"
    stamp=tr._stamp(state,16<<20,optional=True)
    if not stamp:
        return rate([],latest=0,branch=root.name)
    journal=tr._read(state)
    latest=journal["version"]
    settings=json.dumps(journal["settings"],sort_keys=True)
    rows=[]
    invalid=set()
    mirrors=0
    for number in range(1,latest+1):
        _,games=tr._round(root,number)
        for g in games:
            # A current-weight mirror is never rating evidence, even if it
            # uses a different opening. These games have single, unpaired seeds.
            if g.get("enemy_policy")==g.get("policy"):
                mirrors+=1
                continue
            try:
                folder,model,pins,stamps=tr._paths(root,number,g)
                # _paths places the mutable journal stamp immediately after
                # the learner, verifier and opponent stamps.
                index=len(tr.FILES)+3
                if stamps[index]!=stamp:
                    raise ValueError("Journal changed during rating calculation")
                stable=stamps[:index]+(settings,)+stamps[index+1:]
                _verified(folder,model,pins,stable,json.dumps(g),settings)
                a=Player(root.name,number-1,6,g["style"],g["policy"])
                b=Player(g["enemy_run"],g["enemy_version"],g["enemy_side"],g["enemy_style"],g["enemy_policy"])
                rows.append(Result(number,g["seed"],g["swap"],a,b,g["score"],g["replay"]))
            except tr.INVALID:
                invalid.add(g.get("seed"))
    if tr._stamp(state,16<<20)!=stamp:
        raise ValueError("League advanced during rating calculation, retry")
    return rate([g for g in rows if g.seed not in invalid],latest=latest,
                updated=stamp[0]//1_000_000_000,invalid=len(invalid),mirrors=mirrors,branch=root.name)


@lru_cache(maxsize=4)
def _cached(root,stamp,period):
    return audit(root)


def snapshot(root):
    """Cached status for the monitor. Refresh on commit or after sixty seconds."""
    with _lock:
        root=Path(root).absolute()
        stamp=tr._stamp(root/"state.json",16<<20,optional=True)
        return _cached(root,stamp,int(time.monotonic()//60))


if __name__=="__main__":
    print(json.dumps(audit(Path(__file__).parent/"runs/ice-pairs"),allow_nan=False,indent=2))
