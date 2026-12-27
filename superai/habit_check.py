"""Read-only regression check for completed paired field_trial games.

    python -B habit_check.py runs/field-trials/<trial> --json

Pass an evaluation JSON or its field-trial directory. Requires receipts
that bind both CSVs. Observations and targets never leave the local check.
"""
import argparse
from collections import Counter
import csv
import hashlib
import io
import json
import math
from pathlib import Path
from statistics import fmean, median

import arena
import battle8
import duel
import field_trial as trial
import rapid8


def require(ok, detail):
    if not ok:
        raise ValueError(detail)


def read(path):
    return json.loads(path.read_bytes())


def _csv(data, keys):
    reader = csv.DictReader(io.StringIO(data.decode("utf-8-sig")), strict=True)
    names = reader.fieldnames or []
    require(set(keys) <= set(names) and len(set(names)) == len(names), "Missing or duplicate columns")
    for row in reader:
        require(None not in row and None not in row.values(), "Malformed CSV row")
        yield row


def traces(cash, squad, evidence, limit=arena.FRAME_LIMIT):
    """Cross-check both raw files and align the tank roster at every observation."""
    for key, data in (("cash", cash), ("squad", squad)):
        require(hashlib.sha256(data).hexdigest() == evidence.get("telemetry", {}).get(key),
                "Missing or changed "+key+" trace digest")
    frames = evidence["frames"]
    snapshots = []
    metrics = ("miners", "tanks", "refs", "factories", "credits", "committed", "free", "lab")
    for row in _csv(cash, ("frame", *metrics)):
        values = {k: int(row[k]) for k in metrics}
        require(int(row["frame"]) == len(snapshots)*16 and
                min(values[k] for k in metrics if k != "free") >= 0 and
                values["free"] == values["credits"]-values["committed"], "Inconsistent economy trace")
        snapshots.append(values)
    require(limit in arena.RECORDED_LIMITS and 0 < frames <= limit and len(snapshots) == (frames+15)//16, "Incomplete economy trace")
    previous = -1
    columns = ("frame", "tank", "core", "ready", "current", "target", "target_type", "in_range")
    for row in _csv(squad, columns):
        frame = int(row["frame"])
        require(0 <= frame < frames and frame % 16 == 0 and frame >= previous, "Invalid tank frame")
        s = snapshots[frame//16]
        core, ready = int(row["core"]), int(row["ready"])
        if frame != previous:
            actors, targets = set(), Counter()
            s.update(core=core, ready=ready)
            previous = frame
        require(0 <= ready <= core <= s["tanks"] and (core, ready) == (s["core"], s["ready"])
                and row["tank"] and row["tank"] not in actors and row["in_range"] in ("0", "1"),
                "Inconsistent tank roster")
        actors.add(row["tank"])
        s["observed"] = len(actors)
        # An alias only connects tanks seen on this one callback. Two tanks
        # tracking a target in range do not establish firing, damage or a kill.
        if (row["in_range"] == "1" and row["target"] and row["target"] == row["current"]
                and row["target_type"]):
            targets[row["target"]] += 1
            if targets[row["target"]] >= 2:
                s["group"] = True
            if row["target_type"] in trial.TARGETS:
                s["objective"] = True
    require(all(r.get("observed", 0) == r["tanks"] for r in snapshots), "Incomplete tank roster")
    return dict(score=evidence["score"], frames=frames, rows=snapshots)


def identity(plan, mode):
    """Check the committed model, book and compiled actor for one arm."""
    if "paired" in plan["flags"]:
        import paired8 as p
        require(mode in ("base", "paired") and plan["flags"] == {"base": [], "paired": []},
                "Expected identical standard paired controls")
        challenger = Path(plan["models"]["paired"])
        models, weights, book = trial.paired_models(p.ACTOR, challenger)
        reader = dict(actor=str(p.ACTOR), sha=p.ACTOR_SHA, hidden=1536)
        require(plan["actors"] == {k: reader for k in models}
                and plan["models"] == {k: str(v) for k, v in models.items()}
                and plan["model_hashes"] == {k: duel.digest(v) for k, v in models.items()}
                and plan["weights"] == weights and plan["book"] == book,
                "Changed paired evaluation identity")
        return
    model = Path(plan["models"][mode]).resolve(strict=True)
    actor = plan["actors"][mode]
    base = read(trial.MODEL.parent/"state.json")["settings"]
    require(actor["hidden"] == 1536 and duel.digest(actor["actor"]) == actor["sha"]
            and duel.digest(model) == plan["model_hashes"][mode]
            and duel.digest(model.with_suffix(".book")) == plan["book"]
            and tuple(plan["flags"][mode]) == trial.MODES[mode], "Actor, policy, book or flags changed")
    if mode in ("base", "selfplay"):
        require(actor["sha"] == base["player"] and actor == plan["actors"]["base"],
                "Self-play controller differs from parent")
    if mode == "selfplay":
        require(model.parent == duel.RUNS/"ice-selfplay" and model.stem[0] == "v"
                and model.stem[1:].isdigit(), "Invalid self-play model")
        version = int(model.stem[1:])
        state = read(model.parent/"state.json")
        require(1 <= version <= state["version"] and model.name == f"v{version:04d}.bin"
                and state["settings"]["source_binary"] == plan["weights"], "Uncommitted learner")
        stats = state["history"][version-1]
        require(stats == read(model.with_suffix(".json"))["metrics"]
                and stats["training_actor"] == actor["sha"]
                and stats["verified_games"] == stats["episodes"], "Unverified training checkpoint")
    else:
        require(model == trial.MODEL and plan["model_hashes"][mode] == plan["weights"],
                "Unexpected baseline")
        stats = read(model.with_suffix(".json"))["metrics"]
    require(stats["sha256"] == plan["model_hashes"][mode] and stats["book_sha256"] == plan["book"],
            "Policy metadata mismatch")


def _config(folder, plan, case, mode):
    seed = case["seed"]
    player = duel.player(plan["models"][mode], 6, name="Learner", seed=seed ^ 0x39A40DB3,
                         rollout=folder/"steps.dat")
    player["exe"] = plan["actors"][mode]["actor"]
    args = player["args"]
    args.extend(battle8.FLAGS)
    for flag, name in battle8.LOGS:
        args.extend((flag, str(folder/name)))
    args.extend(("--choice", str(folder/"choice.txt"), "--book", str(folder/"sample.book"),
                 "--short-game", str(folder/"sales.txt"), *rapid8.FLAGS,
                 "--micro-log", str(folder/"micro.csv"), "--micro-teach", str(folder/"micro.dat"),
                 *trial.MODES[mode]))
    if mode == "bunker":
        args.extend(("--bunker-log", str(folder/"bunker.csv")))
    return arena._config(player, duel.player("native-brutal", case["side"]), "ice",
                         seed, case["swap"], plan["frame_limit"])[0]


def game(root, plan, case, mode, score):
    folder = root/f"{case['case']:02d}"/mode
    evidence = read(folder/"evidence.json")
    host = read(folder/"battle-host.json")
    require(read(folder/"duel.json") == _config(folder, plan, case, mode), "Changed strategy or arguments")
    expected = dict(case, mode=mode, weights=plan["model_hashes"][mode], book=plan["book"],
                    frames=host["frames"], state=host["state"], verification=host["verification"],
                    verified=True, score=score, replay=host["replay"])
    require(all(evidence.get(k) == v for k, v in expected.items())
            and (folder/"verify.log").read_text().strip().endswith(
                f" final_tick={host['frames']} hash={host['state']}"), "Invalid game receipt")
    return traces((folder/"cash.csv").read_bytes(), (folder/"squad.csv").read_bytes(), evidence, plan["frame_limit"])


def paired(values):
    values = list(values)
    if not values:
        return {"pairs": 0}
    delta = [b-a for a, b in values]
    return dict(pairs=len(delta), base_median=median(a for a, _ in values),
                candidate_median=median(b for _, b in values),
                mean_change=round(fmean(delta), 4), median_change=median(delta),
                higher=sum(v > 0 for v in delta), same=delta.count(0), lower=sum(v < 0 for v in delta))


def binary(values):
    pairs = list(values)
    return dict(pairs=len(pairs), base=sum(int(a) for a, b in pairs),
                candidate=sum(int(b) for a, b in pairs),
                gained=sum(bool(b and not a) for a, b in pairs),
                lost=sum(bool(a and not b) for a, b in pairs))


def protected(s):
    return s["miners"] >= 3 and s["tanks"] >= 2 and s["factories"] >= 1 and s["refs"] >= 1


def summarize(pairs):
    """Use a common risk set at each landmark and a common time window per pair."""
    n = len(pairs)
    require(n > 0, "No matched games")
    outcomes = [(a["score"], b["score"]) for a, b in pairs]
    wdl = [[sum(s[i] == value for s in outcomes) for value in (1, .5, 0)] for i in (0, 1)]
    result = dict(pairs=n, base_wdl=wdl[0], candidate_wdl=wdl[1], outcome=paired(outcomes),
                  victories=binary((a == 1, b == 1) for a, b in outcomes), checkpoints={})
    for frame in trial.LANDMARKS:
        sample = [(a["rows"][frame//16], b["rows"][frame//16]) for a, b in pairs
                  if frame < min(a["frames"], b["frames"])]
        def defeated(g):
            return g["frames"] <= frame and g["score"] == 0
        measures = {k: paired((a[k], b[k]) for a, b in sample) for k in ("miners", "tanks", "free")}
        result["checkpoints"][str(frame)] = dict(
            paired_live=len(sample), censored=n-len(sample), **measures,
            defeats_by_frame=binary((defeated(a), defeated(b)) for a, b in pairs),
            no_free_cash=binary((a["free"] <= 0, b["free"] <= 0) for a, b in sample),
            protected=binary((protected(a), protected(b)) for a, b in sample))
    # Count only exposure common to the two games. Early victories and
    # defeats still count in the full paired result, never as fake zeros.
    windows = []
    for a, b in pairs:
        size = min(len(a["rows"]), len(b["rows"]))
        windows.append((a["rows"][:size], b["rows"][:size]))
    def first_lab(rows):
        return next((16*i for i, s in enumerate(rows) if s["lab"]), None)
    first = [(first_lab(a), first_lab(b)) for a, b in windows]
    result["lab_observed"] = binary((a is not None, b is not None) for a, b in first)
    result["first_lab_frame"] = paired((a, b) for a, b in first if a is not None and b is not None)
    for feature in ("group", "objective"):
        result[feature+"_contact"] = binary((any(s.get(feature) for s in a),
                                             any(s.get(feature) for s in b)) for a, b in windows)
    def concentrated(rows):
        return round(100*sum(s.get("ready", 0) >= 3 for s in rows)/len(rows), 2)
    # Starting at the same point avoids including the initial MCV-only phase.
    start = trial.LANDMARKS[0]//16
    result["three_ready_pct"] = paired((concentrated(a[start:]), concentrated(b[start:]))
                                       for a, b in windows if len(a) > start)
    # Review thresholds, not a promotion test or a significance claim.
    alerts = []
    if n >= 8 and sum(b-a for a, b in outcomes) <= -.25*n:
        alerts.append("Paired score fell by at least 25 percentage points")
    checks = [(result["victories"], "Fewer victories", -1),
              (result["checkpoints"]["15000"]["defeats_by_frame"], "More defeats by frame 15000", 1),
              (result["checkpoints"]["8192"]["protected"], "Fewer protected economies at frame 8192", -1),
              (result["group_contact"], "Fewer shared targets in range", -1)]
    for metric, reason, sign in checks:
        if metric["pairs"] >= 8 and sign*(metric["gained"]-metric["lost"]) >= max(3, math.ceil(metric["pairs"]/4)):
            alerts.append(reason)
    result.update(alerts=alerts, automatic_promotion=False,
                  scope="Paired Ice development games only. Contact means tracking in range. Damage is unknown.",
                  definitions=dict(protected="Three miners, two tanks, one refinery and one factory or more.",
                                   no_free_cash="Credits at or below committed production costs.",
                                   group_contact="Two tanks tracking one visible target in range on the same callback.",
                                   objective_contact="A tank tracking a visible factory or yard in range.",
                                   three_ready_pct="Percent of shared callbacks from frame 6144 with three or more ready tanks in the squad core.",
                                   first_lab_frame="First observed lab when both reached one in the shared window."),
                  review_rule="At least 8 pairs and 25 percentage points worse, with 3 net events for binary checks.")
    return result


def audit(path, mode=None):
    source = Path(path).resolve(strict=True)
    record = read(source) if source.is_file() else None
    root = Path(record["root"]).resolve(strict=True) if record else source
    plan = read(root/"plan.json")
    if mode is None:
        mode = "paired" if "paired" in plan["flags"] else "selfplay"
    fixtures = plan["fixtures"]
    require(mode != "base" and mode in plan["flags"] and set(plan["flags"]) <= set(trial.MODES)
            and "base" in plan["flags"] and 0 < len(fixtures) <= 96
            and [c["case"] for c in fixtures] == list(range(len(fixtures)))
            and len({c["seed"] for c in fixtures}) == len(fixtures), "Invalid pairing")
    identity(plan, "base")
    if mode != "paired":
        identity(plan, mode)
    else:
        require(fixtures == trial.paired_fixtures(fixtures[0]["seed"]), "Unexpected periodic fixture schedule")
    proof = trial.audit_scores(root)
    require(proof == read(root/"outcomes.json"), "Outcome receipts changed")
    if record:
        require(mode in ("selfplay", "paired") and record["plan_sha256"] == proof["plan_sha256"]
                and record["verified_games"] == proof["verified_games"]
                and record["model"] == plan["model_hashes"][mode] and record["parent"] == plan["weights"],
                "Evaluation does not match the trial")
    pairs = [tuple(game(root, plan, case, arm, proof["results"][arm]["scores"][case["case"]])
                   for arm in ("base", mode)) for case in fixtures]
    result = summarize(pairs)
    if record and mode == "paired":
        require(record["habits"] == result and record["seed"] == fixtures[0]["seed"]
                and Path(plan["models"]["paired"]).name == f"v{record['version']:04d}.bin",
                "Periodic report differs from the verified games")
    return result


def describe(report):
    print("Verified paired games", report["pairs"])
    print("Wins / draws / losses", report["base_wdl"], "->", report["candidate_wdl"])
    scores = report["outcome"]
    print("Better / tied / worse outcomes", scores["higher"], scores["same"], scores["lower"])
    print("Frame     Pairs    Median miners     Median tanks    No free cash    Protected  Fewer tanks")
    for frame, d in report["checkpoints"].items():
        columns = []
        for name in ("miners", "tanks", "no_free_cash", "protected"):
            suffix = "_median" if name in ("miners", "tanks") else ""
            m = d[name]
            columns.append(f"{m['base'+suffix]} -> {m['candidate'+suffix]}" if m["pairs"] else "-")
        lower = d["tanks"].get("lower", "-")
        print(f"{frame:>5}  {d['paired_live']:>8}", *(f"{item:>15}" for item in columns), f"{lower:>9}")
    for name in ("lab_observed", "group_contact", "objective_contact"):
        value = report[name]
        print(name.replace("_", " "), value["base"], "->", value["candidate"])
    early = report["checkpoints"]["15000"]["defeats_by_frame"]
    print("Defeats by frame 15000", early["base"], "->", early["candidate"])
    lab = report["first_lab_frame"]
    if lab["pairs"]:
        print("First lab, median frame change", lab["median_change"],
              "across", lab["pairs"], "pair" if lab["pairs"] == 1 else "pairs")
    concentration = report["three_ready_pct"]
    if concentration["pairs"]:
        print("Three ready tanks or more, median paired share change in percentage points",
              concentration["median_change"])
    print("Protected requires", report["definitions"]["protected"].lower())
    print("Fewer tanks counts pairs with a lower candidate tank count at that frame.")
    print(report["scope"])
    print(report["review_rule"])
    if not report["alerts"]:
        print("No severe review threshold was reached.")
    for alert in report["alerts"]:
        print("Review", alert)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trial", type=Path)
    parser.add_argument("--mode", choices=sorted(set(trial.MODES)-{"base"}))
    parser.add_argument("--json", action="store_true", help="Print aggregate JSON to standard output")
    args = parser.parse_args()
    report = audit(args.trial, args.mode)
    if args.json:
        print(json.dumps(report, indent=2, allow_nan=False))
    else:
        describe(report)
