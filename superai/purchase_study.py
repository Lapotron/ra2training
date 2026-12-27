"""Full-game paired rollouts on standard Ice. No update of any live player."""
import argparse
from collections import Counter
import csv
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
from pathlib import Path
import re
import time

import arena
import duel
import evaluate_tactics
import fight_ice
import match_slots
import paired_outcomes
import purchase_probe
import selfplay8


def collect(actor, seed, seeds, workers):
    out = arena.RUNTIME/"purchase-lab"/f"pairs-{time.time_ns()}"
    out.mkdir(parents=True)
    _, policy, book = fight_ice.player("v0047")
    inputs = dict(seed=seed, seeds=seeds, policy=duel.digest(policy), actor=duel.digest(actor),
                  book=duel.digest(book), cutoff=seed+seeds-2, workers=workers)
    duel.write(out/"inputs.json", inputs)
    print(out,flush=True)

    def play(task):
        i,(number,side,swap,arm) = task
        folder = out / str(i)
        threshold = 2 + ((number-seed) % 2)
        p = duel.player(policy,6,name="Learner")
        p["exe"] = actor
        p["args"].extend(["--book",str(book),*selfplay8.FLAGS,
                          "--cash-log",str(folder/"cash.csv"),
                          "--pair-min",str(threshold),"--pair-arm",str(arm)])
        with match_slots.slot():
            row = arena.run(folder,p,duel.player("native-brutal",side),"ice",number,swap,
                            frames=60000, verify=True, timeout=1800)
        if (row["fault"] or not row["verified"] or not row["nativeBrutalVerified"]
                or row["seed"]!=number or row["waypoints"]["p1"]!=(6 if swap else 0)
                or row["bots"]!={"p1":"Learner","p2":"native-brutal"}):
            raise RuntimeError(f"Bad game {folder} {row.get('error','')}")
        hashes = {key:duel.digest(folder/key) for key in EVIDENCE}
        duel.write(folder/"game.json",dict(seed=number,side=side,swap=swap,arm=arm,
                     score=row["score"],frames=row["frames_played"],threshold=threshold,
                     verified=True,hashes=hashes))
        print(i, number, side, swap, arm, row["score"], row["frames_played"],flush=True)
    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(play,enumerate(evaluate_tactics.fixtures(seed,seeds))))
    if [duel.digest(p) for p in (policy,actor,book)] != [inputs[k] for k in ("policy","actor","book")]:
        raise ValueError("A trial input changed")
    return out


EVIDENCE=("cash.csv","match/replays/round-1.json","duel.json","match/engine/round-1.json",
          "match/results.jsonl","match/manifest.json","verify.log")

HEADER = (purchase_probe.COLUMNS + ",frame,credits,power,refs,factories,miners,tanks,plants,"
          "radar,lab,committed,forecast,free,construction,progress,vehicle,vehicle_progress,"
          "request,unit_request,plant_offer,expert,decision,equivalent").split(",")
VEHICLES = ("HTNK", "HTK")
ECONOMY_PLANS = ("default", "growth", "technology")
MILESTONES = {"third_miner": ("miners",3), "radar": ("radar",1),
              "lab": ("lab",1), "plant": ("plants",1)}
INTERVAL = 16
LIMIT = 60000


def _check(ok, message):
    if not ok:
        raise ValueError(message)


class Excluded(ValueError):
    """Two independently verified games that do not isolate the requested choice."""


def _setup(out):
    info = json.loads((out/"inputs.json").read_bytes())
    seed, seeds = info["seed"], info["seeds"]
    _check(type(seed) is int and type(seeds) is int and 1 <= seed <= 1_000_000_000
           and 2 <= seeds <= 128 and info["cutoff"] == seed+seeds-2, "Invalid reserved seeds")
    pin = fight_ice.RELEASES["v0047"]
    _check(info["policy"] == pin["policy"] and info["book"] == pin["ice-8m.book"],
           "Expected the published v0047 player and book")
    # Recheck only existing local inputs. Offline analysis never starts an
    # executable, installs a player or downloads an artifact.
    bot = json.loads((out/"0/duel.json").read_bytes())["bots"]["Learner"]
    actor = Path(bot["path"])
    policy, book = (Path(bot["args"][i]) for i in (1,3))
    _check(actor.parent == arena.RUNTIME/"purchase-lab"
           and re.fullmatch(r"probe-\d+\.exe", actor.name)
           and (policy,book) in (
               (duel.RUNS/"ice-pairs/v0047.bin",duel.RUNS/"ice-pairs/v0047.book"),
               (fight_ice.build.BASE/"v0047.bin",duel.RUNS/"hf-v0047/ice-8m.book")),
           "Unexpected input paths")
    for key, path in (("actor", actor), ("policy", policy), ("book", book)):
        _check(path.resolve() == path and duel.digest(path) == info[key], "Changed " + key)
    return info, actor, policy, book


def _read_evidence(folder, row):
    files = {}
    _check(set(row["hashes"]) == set(EVIDENCE), "Incomplete collector receipt")
    for key in EVIDENCE:
        path = folder/key
        _check(path.resolve() == path, "Unexpected evidence path")
        data = path.read_bytes()
        _check(hashlib.sha256(data).hexdigest() == row["hashes"][key], "Changed " + key)
        files[key] = data
    return files


def _cash(data, frames):
    reader = csv.DictReader(io.StringIO(data.decode("utf-8"), newline=""), strict=True)
    _check(reader.fieldnames == HEADER, "Unexpected probe columns")
    rows = list(reader)
    _check(len(rows) == (frames+INTERVAL-1)//INTERVAL, "Incomplete observations")
    decision, original = -1, -1
    for index, row in enumerate(rows):
        frame = index*INTERVAL
        _check(None not in row and None not in row.values() and int(row["frame"]) == frame,
               "Missing or out-of-order observation")
        if decision == -1 and int(row["decision_frame"]) == frame:
            decision, original = frame, int(row["base_support"])
            _check(original in (0,1), "Missing original choice")
        _check(int(row["decision_frame"]) == decision and int(row["base_support"]) == original,
               "Inconsistent intervention timing")
    return decision, rows


def _snapshot(row):
    view = {name:int(row[name]) for name in ("frame", *paired_outcomes.FIELDS)}
    _check(all(n >= 0 or k in ("free","credits") for k,n in view.items())
           and view["credits"]-int(row["committed"]) == view["free"],
           "Invalid player-visible snapshot")
    return view


def _economy(cash):
    """Observe inventories and the current policy intent over the entire game."""
    reached = dict.fromkeys(MILESTONES, False)
    callbacks = dict.fromkeys(ECONOMY_PLANS, 0)
    decisions = callbacks.copy()
    for row in cash:
        for milestone,(field,minimum) in MILESTONES.items():
            count = int(row[field])
            _check(count >= 0, "Negative inventory count")
            reached[milestone] |= count >= minimum
        intent = int(row["decision"])
        _check(intent in range(len(ECONOMY_PLANS)), "Unknown economy intent")
        if int(row["tanks"]) >= 2 and int(row["miners"]) == 2:
            plan = ECONOMY_PLANS[intent]
            callbacks[plan] += 1
            # main.cpp draws a new strategic choice every eight callbacks.
            if int(row["frame"]) % (8*INTERVAL) == 0:
                decisions[plan] += 1
    return dict(reached=reached, callback_intents=callbacks, decision_intents=decisions)


def _economy_summary(pairs):
    def aggregate(arms):
        stats = [p[arm]["economy"] for p in pairs for arm in arms]
        def counts(key, names):
            return {name:sum(g[key][name] for g in stats) for name in names}
        return dict(games=len(stats), reached=counts("reached",MILESTONES),
                    callback_intents=counts("callback_intents",ECONOMY_PLANS),
                    decision_intents=counts("decision_intents",ECONOMY_PLANS))
    return dict(total=aggregate(("armor","support")), armor=aggregate(("armor",)),
                support=aggregate(("support",)), intent_filter=dict(miners=2, minimum_tanks=2),
                callback_interval=INTERVAL, decision_interval=8*INTERVAL)


def _result(raw, row, log, rules):
    winner, frames = raw["winner"], raw["gameTimeFrames"]
    _check(type(frames) is int and 0 < frames <= LIMIT and row["frames"] == frames
           and not raw["faults"] and not raw["timingFault"] and not raw["winners"]
           and raw["nativeBrutalVerified"] is True and raw["nativeAiProof"]["difficulty"] == "hard"
           and raw["nativeAiProof"]["human"] is False and raw["nativeAiProof"]["commandDriven"] is False,
           "Incomplete or unverified Brutal result")
    if raw["status"] == "finished":
        _check(winner in ("p1","p2"), "Invalid victory")
        score = float(winner == "p1")
    else:
        _check(raw["status"] == "timeout" and raw["reason"] == "maxFrames reached"
               and frames == LIMIT and winner is None, "Invalid draw")
        score = .5
    _check(type(row["score"]) in (int,float) and row["score"] == score, "Different game score")
    lines = [s for s in log.decode("utf-8").splitlines() if s.startswith("verified ")]
    proof = dict(mapSha256=fight_ice.MAP_SHA,rulesHash=rules,status=raw["status"],
                 winners=[winner] if winner else [])
    records = frames + int(bool(winner))
    _check(len(lines) == 2 and lines[0].startswith("verified stock ")
           and json.loads(lines[0].removeprefix("verified stock ")) == proof
           and re.fullmatch("[a-f0-9]{16}",raw["stateHash"])
           and lines[1] == f"verified hashes={records} final_tick={frames} hash={raw['stateHash']}",
           "Invalid verification log")
    return records


def _game(folder, fixture, setup):
    info, actor, policy, book = setup
    number, side, swap, arm = fixture
    threshold = 2 + (number-info["seed"])%2
    row = json.loads((folder/"game.json").read_bytes())
    _check(row["verified"] is True and row["seed"] == number and row["side"] == side
           and row["swap"] is swap and row["arm"] == arm and row["threshold"] == threshold,
           "Wrong collector receipt")
    files = _read_evidence(folder,row)
    player = duel.player(policy,6,name="Learner")
    player.update(exe=actor)
    player["args"].extend(["--book",str(book),*selfplay8.FLAGS,"--cash-log",str(folder/"cash.csv"),
                           "--pair-min",str(threshold),"--pair-arm",str(arm)])
    cfg, _ = arena._config(player,duel.player("native-brutal",side),"ice",number,swap,LIMIT)
    _check(json.loads(files["duel.json"]) == cfg, "Changed fixture or controller options")
    manifest = json.loads(files["match/manifest.json"])
    engine = json.loads(files["match/engine/round-1.json"])
    raw = json.loads(files["match/results.jsonl"])
    settings = manifest["settings"]
    first = manifest["rounds"][0]
    _check(len(manifest["rounds"]) == 1 and raw["gameId"] == first["gameId"]
           and raw["seed"] == first["seed"] == engine["seed"] == number
           and manifest["bots"]["Learner"]["sha256"] == info["actor"]
           and manifest["mapSha256"] == engine["mapSha256"] == fight_ice.MAP_SHA
           and manifest["map"] == engine["map"] == cfg["map"]
           and all(settings[key] == value for key,value in cfg.items() if key not in ("lineup","bots"))
           and all(engine[k] == cfg[k] for k in ("rules","shortGame","intervalFrames","maxFrames",
                   "mcvRedeploy","superweapons","fogOfWar","startingCredits","unitCount")),
           "Manifest or engine mismatch")
    _check(settings["lineup"] == [dict(s,team=None) for s in cfg["lineup"]]
           and len(first["seats"]) == len(engine["seats"]) == 2
           and first["seats"][1]["difficulty"] == "hard" and engine["seats"][1]["nativeAi"] is True,
           "Wrong Arena lineup")
    for i, seat in enumerate(cfg["lineup"]):
        a, b, key = first["seats"][i], engine["seats"][i], f"p{i+1}"
        _check(a["name"] == b["name"] == raw["bots"][key] == seat["bot"]
               and a["side"] == b["side"] == seat["side"]
               and a["waypoint"] == b["startWaypoint"] == raw["waypoints"][key] == seat["waypoint"],
               "Wrong faction or waypoint")
    mode = manifest["roundHashes"]["1"]
    rules = mode["rulesHash"]
    _check(mode["effectiveMode"]["techLevel"] == 10 and mode["effectiveMode"]["shroud"] is True,
           "Wrong tech level or visibility")
    records = _result(raw,row,files["verify.log"],rules)
    replay = json.loads(files["match/replays/round-1.json"])
    header, start, ticks = replay["header"], replay["startup"], replay["ticks"]
    blueprint = start["blueprint"]
    humans, rivals = blueprint["humans"], blueprint["opponents"]
    _check(header["seed"] == blueprint["admitted"]["seed"] == number
           and header["version"] == 7 and header["map_name"] == cfg["map"]
           and header["rules_hash"] == int(rules,16) and start["map_sha256"] == fight_ice.MAP_SHA
           and len(humans) == len(rivals) == 1 and humans[0]["name"] == "Learner"
           and humans[0]["slot"]["country"] == 6 and rivals[0]["country"] == side
           and humans[0]["slot"]["start_position"] == {"Position": raw["waypoints"]["p1"]}
           and rivals[0]["start_position"] == {"Position": raw["waypoints"]["p2"]}
           and rivals[0]["difficulty"] == "Hard", "Wrong replay startup")
    frames = row["frames"]
    _check(len(ticks) == records and replay["ending"]["state_hash"] == ticks[-1]["state_hash"]
           == int(raw["stateHash"],16) and all(t["tick"] == min(i,frames)
           and type(t["state_hash"]) is int and isinstance(t["commands"],list)
           for i,t in enumerate(ticks,1)), "Invalid replay frames")
    frame, cash = _cash(files["cash.csv"],frames)
    return dict(row=row, header=header, startup=start, ticks=ticks, frame=frame, cash=cash,
                folder=folder.name)


def _queue(code, tick):
    return dict(owner=0,execute_tick=tick,payload=dict(QueueProduction=dict(type_id=code)))


def _order_change(left, right, frame):
    # IDs differ per matchup. Anchor the stock Ice vehicle layout at the
    # first reactor and confirm the barracks and refinery offsets as well.
    if min(len(left),len(right)) <= frame or left[:frame] != right[:frame]:
        raise Excluded("different_replay_prefix")
    ids = [cmd["payload"]["QueueProduction"]["type_id"] for tick in left[:frame]
           for cmd in tick["commands"] if cmd["owner"] == 0 and "QueueProduction" in cmd["payload"]]
    if not ids or not {ids[0]+2,ids[0]+6,ids[0]-100}.issubset(ids):
        raise Excluded("unrecognized_production_layout")
    tick = frame+1
    if left[frame]["tick"] != tick or right[frame]["tick"] != tick:
        raise Excluded("wrong_execution_tick")
    a,b = left[frame]["commands"], right[frame]["commands"]
    tank, track = _queue(ids[0]-100,tick), _queue(ids[0]-86,tick)
    if (len(a) != len(b) or a.count(tank) != 1 or b.count(track) != 1
            or track in a or tank in b or [(x,y) for x,y in zip(a,b) if x!=y] != [(tank,track)]):
        raise Excluded("not_one_rhino_for_flak_substitution")
    if left[frame]["state_hash"] == right[frame]["state_hash"]:
        raise Excluded("no_state_change")


def _compare(a, b):
    if a["header"] != b["header"] or a["startup"] != b["startup"]:
        raise Excluded("different_initial_state")
    frame = a["frame"]
    if frame != b["frame"]:
        raise Excluded("different_decision_frame")
    if frame < 0:
        if a["ticks"] != b["ticks"]:
            raise Excluded("different_replay_prefix")
        raise Excluded("no_eligible_purchase")
    _order_change(a["ticks"],b["ticks"],frame)
    index = frame//INTERVAL
    ca,cb = a["cash"],b["cash"]
    if ca[:index] != cb[:index] or dict(ca[index],unit_request="") != dict(cb[index],unit_request=""):
        raise Excluded("different_observation_prefix")
    if (ca[index]["unit_request"],cb[index]["unit_request"]) != VEHICLES:
        raise Excluded("wrong_vehicle_requests")
    row = a["row"]
    view = _snapshot(ca[index])
    if (view["frame"] != frame or view["tracks"] or view["tanks"] < row["threshold"]
            or ca[index]["vehicle"]):
        raise Excluded("unexpected_purchase_context")

    def outcome(game, code):
        cash, result = game["cash"], game["row"]
        # Confirm each request actually reached the vehicle lane.
        if index+1 >= len(cash) or cash[index+1]["vehicle"] != code:
            raise Excluded("unconfirmed_production")
        at = index + paired_outcomes.HORIZON//INTERVAL
        horizon = _snapshot(cash[at]) if at < len(cash) else None
        return dict(score=result["score"], frames=result["frames"], horizon=horizon, economy=_economy(cash),
                    game=game["folder"], replay=result["hashes"]["match/replays/round-1.json"])

    return dict(verified=True, seed=row["seed"], side=row["side"], swap=row["swap"],
                threshold=row["threshold"], base_support=int(ca[index]["base_support"]),
                decision_frame=frame, before=view, armor=outcome(a,"HTNK"), support=outcome(b,"HTK"))


def load_pair(out, index, setup=None, *, fixtures=None):
    """Recheck a finished pair, identified by its even-numbered armor folder."""
    out = Path(out).resolve()
    setup = setup or _setup(out)
    info = setup[0]
    if fixtures is None:
        fixtures = list(evaluate_tactics.fixtures(info["seed"],info["seeds"]))
    _check(0 <= index < len(fixtures) and index%2 == 0, "Expected an armor game index")
    return _compare(*(_game(out/str(i),fixtures[i],setup) for i in (index,index+1)))


def analyze(out: Path):
    out = Path(out).resolve()
    setup = _setup(out)
    info = setup[0]
    pairs, excluded = [], []
    fixtures = list(evaluate_tactics.fixtures(info["seed"],info["seeds"]))
    _check(all((out/str(i)/"game.json").is_file() for i in range(len(fixtures))),
           "Wait for every scheduled game to finish before scoring this panel")
    for index in range(0,len(fixtures),2):
        try:
            pairs.append(load_pair(out,index,setup,fixtures=fixtures))
        except Excluded as exc:
            seed,side,swap,_ = fixtures[index]
            excluded.append(dict(seed=seed,side=side,swap=swap,index=index,reason=str(exc)))
    holdout = range(info["cutoff"],info["seed"]+info["seeds"])
    report = paired_outcomes.analyze(pairs,holdout)
    report.update(inputs=info, games=len(fixtures), scheduled=len(fixtures)//2, economy=_economy_summary(pairs),
                  included=len(pairs), excluded=len(excluded), exclusions=excluded,
                  exclusion_counts=dict(Counter(item["reason"] for item in excluded)))
    duel.write(out/"pairs.json",pairs)
    report["pairs_sha256"] = duel.digest(out/"pairs.json")
    duel.write(out/"report.json",report)
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", type=int, default=476981521)
    p.add_argument("--seeds", type=int, default=6, help="Last two seeds are reserved for evaluation")
    p.add_argument("--workers", type=int, default=12)
    p.add_argument("--analyze", type=Path, metavar="DIR", help="Recheck a completed panel without playing")
    args = p.parse_args()
    out = args.analyze
    if out is None:
        if not (1 <= args.seed <= 1_000_000_000 and 2 <= args.seeds <= 128 and 1 <= args.workers <= 32):
            p.error("Choose a positive seed up to one billion, 2–128 seeds and 1–32 workers")
        out = collect(purchase_probe.make_actor(),args.seed,args.seeds,args.workers)
    report = analyze(out)
    print(json.dumps({k:report[k] for k in ("included","excluded","exclusion_counts","total","policy","economy")},
                     indent=2))
    print(out/"report.json")


if __name__ == "__main__":
    main()
