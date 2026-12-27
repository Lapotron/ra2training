"""Match tank telemetry by fixture and duration across frozen Ice trials."""
import argparse
from collections import Counter
import csv
from itertools import groupby
import json
from pathlib import Path

from duel import digest, write
import squad_report as audit


def read(path):
    return json.loads(path.read_bytes())


def tally(rows, home, end):
    """Tanks are never linked across callbacks. Group by simultaneous positions."""
    c = Counter({k:0 for k in ("observations", "forward", "isolated", "split", "three_plus",
                              "attack_orders", "supported_attacks", "multi_attack_ticks", "focus_ticks",
                              "focus_orders", "mirage_orders", "factory_or_yard")})
    last = -1
    for frame, group in groupby(rows, lambda r:int(r["frame"])):
        if last >= frame:
            raise ValueError("Non-monotonic tank trace")
        if frame >= end:
            break
        last = frame
        units = list(group)
        if len(set(u["tank"] for u in units)) != len(units):
            raise ValueError("Duplicate tank at one decision")
        cells = [(int(row["x"]),int(row["y"])) for row in units]
        sizes = audit._groups(cells)
        volley = Counter()
        for u, cell, n in zip(units, cells, sizes, strict=True):
            c["observations"] += 1
            if sum((x-y)**2 for x,y in zip(home,cell)) >= audit.AWAY**2:
                c["forward"] += 1
                c["isolated"] += n == 1
                c["split"] += n == 1 and len(units)>1
                c["three_plus"] += n >= 3
            if u["command"] not in ("attack","force_attack") or not u["target"]:
                continue
            c["attack_orders"] += 1
            c["supported_attacks"] += n>=2
            name = u["target_type"]
            c["mirage_orders"] += name=="MGTK"
            c["factory_or_yard"] += name in ("GAWEAP","GACNST","NAWEAP","NACNST","YAWEAP","YACNST")
            volley[u["target"]] += 1
        c["multi_attack_ticks"] += sum(volley.values())>=2
        c["focus_ticks"] += any(n>=2 for n in volley.values())
        c["focus_orders"] += sum(n for n in volley.values() if n>=2)
    return dict(c)


def verified(root, mode):
    plan = read(root/"plan.json")
    record = read(root/"results.json")
    stamp = digest(root/"plan.json")
    if stamp != record["plan"] or mode not in plan["modes"]:
        raise ValueError("Unexpected plan or arm")
    if any(digest(Path(p)) != h for p,h in plan["files"].items()):
        raise ValueError("Inputs changed since the trial")
    games = {}
    for rec in record["rows"]:
        if rec["mode"] != mode:
            continue
        seed = rec["seed"]
        folder = root/f"{seed}-{mode}"
        if (seed in games or not rec["verified"] or rec["plan"]!=stamp or
                read(folder/"receipt.json")!=rec or
                any(digest(folder/k)!=h for k,h in rec["evidence"].items()) or
                digest(folder/"tanks.csv")!=rec["tanks"] or digest(folder/"steps.dat")!=rec["trajectory"] or
                not (folder/"verify.log").read_text().strip().endswith(
                    f" final_tick={rec['frames']} hash={rec['hash']}")):
            raise ValueError(f"Changed result in {folder}")
        if mode=="base" and not rec["baseline"]["matches"]:
            raise ValueError("Original player changed")
        first = next(audit._observations(folder/"steps.dat",rec["report"]["interval_frames"],
                                         rec["frames"],read(folder/"duel.json")["rally"]))
        games[seed] = rec,folder,first[1]
    if sorted(games)!=sorted(r["seed"] for r in plan["cases"]):
        raise ValueError("Incomplete trial")
    return plan,games


def compare(control, candidate, mode="combined"):
    left, base = verified(control,"base")
    right, treatment = verified(candidate,mode)
    if left["cases"]!=right["cases"] or left["limit"]!=right["limit"] or left["modes"]["base"]:
        raise ValueError("Different fixtures or control flags")
    # A later build may change the player executable. Compare all other inputs.
    def environment(p):
        return {k:v for k,v in p["files"].items() if k!=p["actor"]}
    if environment(left)!=environment(right):
        raise ValueError("Different Arena builds")
    rows = []
    totals = {}
    for seed in base:
        end = min(base[seed][0]["frames"],treatment[seed][0]["frames"])
        row = dict(seed=seed,end=end)
        if base[seed][2]!=treatment[seed][2]:
            raise ValueError("Different starts")
        for arm, (rec,folder,home) in (("base",base[seed]),(mode,treatment[seed])):
            with (folder/"tanks.csv").open(newline="") as stream:
                counts = tally(csv.DictReader(stream),home,end)
            row[arm] = dict(counts,score=rec["score"],frames=rec["frames"])
            total = totals.setdefault(arm,Counter())
            total.update(counts)
            for key, score in (("wins",1),("draws",.5),("losses",0)):
                total[key] += rec["score"]==score
        rows.append(row)
    return dict(control=control.name,candidate=candidate.name,mode=mode,summary=totals,rows=rows)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("control", type=Path)
    p.add_argument("candidate", type=Path)
    p.add_argument("--mode",choices=["formation","combined","guard","column"],default="combined")
    a=p.parse_args()
    result=compare(a.control,a.candidate,a.mode)
    write(a.candidate/f"matched-{a.mode}.json",result)
    print(json.dumps(result["summary"],indent=2))
