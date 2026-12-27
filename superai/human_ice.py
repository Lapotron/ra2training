"""Verify an installed VERA v7 Iraq-on-Ice JSON replay and extract own command labels.

All output is demonstration-only. A production request or PLACE is not a build receipt.
Opaque IDs are used transiently to group clicks and never enter the exported labels.
"""
import argparse
from collections import Counter, defaultdict
import csv
from hashlib import sha256
import json
import os
from pathlib import Path
from struct import unpack_from
import subprocess
import tomllib
import uuid

import match_slots
from record_human import HUMAN, ROOT, digest

ICE_SHA = "1098b6556114e5a6da206efc9090852cca4c96c2b683a399cd05aae75a416fa7"
RULES = ROOT / "runtime/ini/rulesmd.ini"
RULES_SHA = "3d341ef8a13a4b5ab24af2eef48ac94931ac2bb87d950fe3330a07e2d25672ef"
BATTLE_RULES = 17637918380645805726
REGISTRIES = {"buildingtypes":7,"vehicletypes":40,"infantrytypes":16,"aircrafttypes":3}
QUEUE = {14:"produce",15:"suspend",16:"cancel",46:"cancel_all"}
MISSIONS = {1:"attack",2:"move",7:"enter",8:"capture",10:"harvest",11:"guard",16:"unload",
            29:"attack_move"}
DIRECT = {6:"idle",9:"deploy",21:"repair",22:"sell"}
COLUMNS = ("frame","execute_tick","action","type","actors","planned","x","y")


def registries(text):
    # VERA rules/ruleset/loading.rs parse_registry. Numeric keys have holes and
    # NAPSYA occurs twice. Preserve the first occurrence of each type ID.
    entries={k:{} for k in REGISTRIES.values()}
    active=None
    for raw in text.splitlines():
        line=raw.split(";",1)[0].strip()
        if line.startswith("[") and line.endswith("]"):
            active=REGISTRIES.get(line[1:-1].strip().lower())
        elif active is not None and "=" in line:
            item=line.split("=",1)[1].strip().upper()
            if item:
                entries[active].setdefault(item,None)
    return {k:list(v) for k,v in entries.items()}


def selector(types,rtti,index):
    if rtti not in types or not 0<=index<len(types[rtti]):
        raise ValueError("Unknown production selector")
    return types[rtti][index]


def check(data,receipt):
    ticks=data["ticks"]
    ending=data["ending"]
    if (not ticks or receipt["ticks"]!=len(ticks) or receipt["final_tick"]!=ticks[-1]["tick"]
            or receipt["final_state_hash"]!=ending["state_hash"]
            or ticks[-1]["state_hash"]!=ending["state_hash"]
            or receipt["checked_hashes"]!=sum("state_hash" in t for t in ticks)
            or receipt["checked_hashes"]<1 or receipt["terminal_score_snapshot"]!=ending["terminal_score_snapshot"]
            or any(t["tick"]!=i+1 for i,t in enumerate(ticks[:-1]))
            or ticks[-1]["tick"] not in (len(ticks),len(ticks)-1)):
        raise ValueError("Incomplete or inconsistent native verification")


def scenario(data):
    h=data["header"]
    start=data["startup"]
    b=start["blueprint"]
    if (h["version"]!=7 or start["version"]!=6 or h["map_name"].upper()!="XMP32S8.MAP" or
            start["map_sha256"]!=ICE_SHA or h["rules_hash"]!=BATTLE_RULES or
            b["kind"]!="skirmish" or b["mode"]["class"]!="Battle" or len(b["humans"])!=1 or
            b["local_player_index"]!=0 or len(b["opponents"])!=1):
        raise ValueError("Expected a supported v7 stock Ice Battle duel with a known rules registry")
    player=b["humans"][0]["slot"]
    enemy=b["opponents"][0]
    side=player["start_position"]["Position"]
    other=enemy["start_position"]["Position"]
    admitted=b["admitted"]
    houses=admitted["start_slot_houses"]
    owner=houses[str(side)]
    foe=houses[str(other)]
    if (player["country"]!=6 or owner!=admitted["view"]["current_house"] or owner==foe
            or player["country_random"] or not b["options"]["shroud"]):
        raise ValueError("Expected a local, shrouded Iraq seat")
    rows={r["owner"]:r for r in data["ending"]["terminal_score_snapshot"]["rows"]}
    return dict(owner=owner, country=6, start=side, opponent_country=enemy["country"],
                opponent_start=other, original_ai=enemy["raw_slot_index"] in b["original_ai_slots"],
                difficulty=enemy["difficulty"], map=h["map_name"], tick_hz=h["tick_hz"], seed=h["seed"],
                frames=data["ticks"][-1]["tick"], won=rows[owner]["survived"] and not rows[foe]["survived"],
                kills=rows[owner]["kills"], losses=rows[owner]["losses"], built=rows[owner]["built"],
                options={k:b["options"][k] for k in ("crates","super_weapons","shroud","starting_credits",
                    "short_game","unit_count","ally_change_allowed","fog_of_war")},
                building_queue=b["personal_rules"]["building_production_queue"], benchmark_eligible=False)


def collect(data,owner,types):
    events=[]
    groups=defaultdict(set)
    assignments=[]
    skipped=Counter()
    own_commands=0
    synced=0
    for tick in data["ticks"]:
        frame=tick["tick"]
        for c in tick["commands"]:
            if c["owner"]!=owner:
                continue
            own_commands+=1
            execute=c["execute_tick"]
            body=c["payload"]
            if "AssignControlGroup" in body:
                assignments.append((execute,set(body["AssignControlGroup"]["entity_ids"])))
            if "SynchronizedRecord" not in body:
                continue
            synced+=1
            r=bytes(body["SynchronizedRecord"]["record"])
            if len(r)!=111 or r[2]!=owner or frame-execute not in (0,1):
                raise ValueError("Unexpected local command envelope")
            code=r[0]
            event=dict(frame=frame,execute_tick=execute)
            if code in QUEUE:
                event.update(action=QUEUE[code],type=selector(types,*unpack_from("<ii",r,7)))
            elif code==11:
                family,index=unpack_from("<ii",r,7)
                if family==6:
                    x,y=unpack_from("<hh",r,19)
                    event.update(action="place",type=selector(types,7,index),x=x,y=y)
                elif family in (1,2,15) and index==-1:
                    # Automatic mobile release cannot be labelled by unit type.
                    event.update(action="release",type={1:"vehicle",2:"aircraft",15:"infantry"}[family])
                else:
                    raise ValueError("Unknown placement record")
            elif code in DIRECT:
                event.update(action=DIRECT[code])
            elif code in (4,55):
                # command.rs MegaMissionRecord and planning_batch.rs pack.
                if code==4 and r[11]==52:
                    ids=(unpack_from("<i",r,7)[0],)
                    offset=12
                elif code==55 and r[11]==4 and 1<=r[12]<=20:
                    ids=unpack_from("<"+"i"*r[12],r,31)
                    offset=13
                else:
                    skipped[str(code)]+=1
                    continue
                # Ignore padding and source. Match mission, target and destination.
                mission=r[offset]
                if mission not in MISSIONS:
                    skipped[f"mission-{mission}"]+=1
                    continue
                target=r[offset+2:offset+12]
                key=(frame,execute,MISSIONS[mission],code==55,target)
                groups[key].update(ids)
                continue
            else:
                skipped[str(code)]+=1
                continue
            events.append(event)
    active=[]
    for (frame,execute,action,planned,target),ids in groups.items():
        event=dict(frame=frame,execute_tick=execute,action=action,planned=int(planned),actors=len(ids))
        if action in ("move","harvest","attack_move") and target[9]==11:
            cell=unpack_from("<i",target,5)[0]
            if cell>=0:
                event.update(x=cell%1000,y=cell//1000)
        if action=="attack" and not planned:
            active.append((execute,frozenset(ids),target))
        events.append(event)
    longest=counter=0
    previous=None
    targets=set()
    distinct=0
    for _,party,target in active:
        if party!=previous or len(party)<2:
            counter=0
            targets.clear()
        if len(party)>=2:
            counter+=1
            targets.add(target)
            if counter>longest:
                longest=counter
                distinct=len(targets)
        previous=party
    events.sort(key=lambda r:(r["frame"],r["execute_tick"]))
    stats=dict(commands=own_commands,synchronized=synced,other_opcodes=dict(skipped),
               control_group_sizes=[len(ids) for _,ids in assignments],
               produce_requests=dict(Counter(e["type"] for e in events if e["action"]=="produce")),
               placement_attempts=dict(Counter(e["type"] for e in events if e["action"]=="place")),
               actions=dict(Counter(e["action"] for e in events)),
               repeated_party_attacks=longest, repeated_party_targets=distinct,
               group_commands={})
    for action in MISSIONS.values():
        group=[e["actors"] for e in events if e["action"]==action and not e["planned"]]
        if group:
            stats["group_commands"][action]=dict(ordinary_batches=len(group),actors=sum(group),
                        multiple=sum(n>1 for n in group),four_or_more=sum(n>=4 for n in group))
    return events,stats


def analyse(data,receipt):
    check(data,receipt)
    info=scenario(data)
    rules=RULES.read_bytes()
    if sha256(rules).hexdigest()!=RULES_SHA:
        raise ValueError("Stock registry changed")
    events,summary=collect(data,info["owner"],registries(rules.decode("latin-1")))
    return events,dict(scenario=info,**summary)


def verify(path):
    # Only run the locally installed VERA client, never an executable supplied
    # alongside the replay. Keep its settings and all derived files isolated.
    path=path.resolve(strict=True)
    if path.suffix.lower()!=".json" or not 0<path.stat().st_size<=64*1024*1024:
        raise ValueError("Expected a VERA JSON recording up to 64 MiB")
    exe=Path(os.environ["LOCALAPPDATA"])/"Programs/VERA20K/vera20k.exe"
    config=tomllib.loads(exe.with_name("config.toml").read_text(encoding="utf-8-sig"))
    game=Path(config["paths"]["ra2_dir"])
    if not (game/"ra2md.mix").is_file():
        raise FileNotFoundError("Missing installed game data")
    raw=path.read_bytes()
    data=json.loads(raw)
    scenario(data)
    out=HUMAN/("ice-iraq-"+uuid.uuid4().hex[:8])
    out.mkdir(parents=True)
    # Verify the very same bytes from which labels are extracted.
    snapshot=out/"replay.json"
    snapshot.write_bytes(raw)
    client=digest(exe)
    with match_slots.slot():
        r=subprocess.run([exe,"--replay-verify",snapshot,"--ra2-dir",game,"--settings-dir",out],
                         cwd=out,capture_output=True,creationflags=subprocess.CREATE_NO_WINDOW,timeout=1200)
    (out/"verify.log").write_bytes(r.stdout+r.stderr)
    if r.returncode or digest(exe)!=client or snapshot.read_bytes()!=raw:
        raise ValueError(f"Native verification failed. See {out/'verify.log'}")
    receipt=json.loads(r.stdout)
    events,summary=analyse(data,receipt)
    evidence=dict(client_sha256=client,replay_sha256=sha256(raw).hexdigest(),receipt=receipt)
    (out/"verified.json").write_text(json.dumps(evidence,indent=2),encoding="utf-8")
    with (out/"events.csv").open("x",newline="",encoding="utf-8") as f:
        writer=csv.DictWriter(f,fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(events)
    summary.update(replay_sha256=evidence["replay_sha256"],rules_sha256=RULES_SHA,
                   checked_hashes=receipt["checked_hashes"],events_sha256=digest(out/"events.csv"),
                   decoder_sha256=digest(Path(__file__)))
    (out/"analysis.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
    return out


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("replay",type=Path)
    print(verify(parser.parse_args().replay))
