"""Build a local, offline viewer for verified human_ice demonstration labels."""
import argparse
import csv
import json
from math import hypot
from pathlib import Path

import human_ice as h
import human_tactics

COUNTRIES=("America","Korea","France","Germany","Britain","Libya","Iraq","Cuba","Russia","Yuri")


def defense_sequence(events):
    """Summarize an ordered wall opening and a remote defensive expansion.

    Distances compare command coordinates. A placement need not succeed.
    """
    places=[e for e in events if e["action"]=="place"]

    def first(code):
        return next((e for e in places if e["type"]==code),None)

    def distance(a,b):
        return hypot(a["x"]-b["x"],a["y"]-b["y"])

    power,war,bunker=map(first,("NAPOWR","NAWEAP","NABNKR"))
    if not (power and war and bunker):
        return None
    walls=[e["frame"] for e in places if e["type"]=="NAWALL" and e["frame"]<war["frame"]]
    if not walls:
        return None
    # Use the first power order as a reference. The remote pair must be
    # separated from it by at least twice the 12-cell neighborhood radius.
    for coil,ref in zip(places,places[1:]):
        if (coil["type"]=="TESLA" and ref["type"]=="NAREFN"
                and coil["frame"]>bunker["frame"] and ref["frame"]>coil["frame"]
                and min(distance(power,coil),distance(power,ref))>=24 and distance(coil,ref)<=12):
            return dict(walls=walls,bunker=bunker["frame"],tesla=coil["frame"],
                        refinery=ref["frame"],power=power["frame"],
                        distance=round(distance(power,coil)),gap=round(distance(coil,ref),1))
    return None


def group_chapters(data,owner,events):
    """Export frame links for the two largest directly observed groups."""
    sequences=human_tactics.regroup_sequences(data,owner)
    ordinary={(e["frame"],e["action"],e["actors"]) for e in events
              if "actors" in e and not e.get("planned")}
    chapters=[]
    for row in sorted(sequences,key=lambda r:(-r["size"],r["enter"])):
        actions=[kind for kind in ("attack","move","enter") if row.get(kind) is not None]
        if (row["size"]<2 or len(chapters)>=2):
            break
        if (not row["attack"]<row["enter"] or
                (row.get("move") is not None and not row["attack"]<row["move"]<row["enter"]) or
                not all((row[k],k,row["size"]) in ordinary for k in actions)):
            continue
        entry=dict(size=row["size"],**{k:row[k] for k in actions})
        if (row.get("returning")==row["size"] and row.get("next_attack") is not None and
                row["next_attack"]>row["enter"] and
                (row["next_attack"],"attack",row.get("next_size")) in ordinary):
            entry.update(next_attack=row["next_attack"],next_size=row["next_size"])
        chapters.append(entry)
    return sorted(chapters,key=lambda r:r["attack"])


def read(directory):
    archive=directory/"replay.json"
    verified=json.loads((directory/"verified.json").read_bytes())
    analysis=json.loads((directory/"analysis.json").read_bytes())
    labels=directory/"events.csv"
    if (verified["replay_sha256"]!=h.digest(archive) or analysis["replay_sha256"]!=verified["replay_sha256"]
            or analysis["events_sha256"]!=h.digest(labels)):
        raise ValueError("Changed replay or command labels")
    data=json.loads(archive.read_bytes())
    events,summary=h.analyse(data,verified["receipt"])
    with labels.open(newline="",encoding="utf-8") as f:
        rows=list(csv.DictReader(f))
    if (rows!=[{k:str(e.get(k,"")) for k in h.COLUMNS} for e in events]
            or any(summary[k]!=analysis[k] for k in summary)):
        raise ValueError("Recomputed command labels disagree")
    s=summary["scenario"]
    return dict(enemy=COUNTRIES[s["opponent_country"]],scenario={k:v for k,v in s.items() if k!="owner"},
                transport=human_tactics.transport_sequence(data,s["owner"]),defense=defense_sequence(events),
                regroups=group_chapters(data,s["owner"],events),events=events,
                checks=verified["receipt"]["checked_hashes"],groups=summary["group_commands"].get("attack",{}),
                digest=verified["replay_sha256"])


def render(sources):
    games=[read(Path(source)) for source in sources]
    if len(games)!=len({game["digest"] for game in games}):
        raise ValueError("Duplicate demonstration")
    for game in games:
        del game["digest"]
    html=Path(__file__).with_suffix(".html").read_text(encoding="utf-8")
    lib=h.ROOT/"web/vendor"
    data=json.dumps(games,ensure_ascii=True,separators=(",",":")).replace("<",r"\u003c")
    html=html.replace("/*STYLE*/",(lib/"bootstrap.min.css").read_text(encoding="utf-8"))
    html=html.replace("/*CHART*/",(lib/"chart.umd.min.js").read_text(encoding="utf-8"))
    return html.replace("/*GAMES*/",data)


def build(sources,out):
    html=render(sources)
    with out.open("x",encoding="utf-8") as page:
        page.write(html)
    return out


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("recordings",type=Path,nargs="+")
    p.add_argument("--out",required=True,type=Path)
    a=p.parse_args()
    print(build(a.recordings,a.out))
