"""Read-only native Brutal breakdown of the frozen Ice v2 comparison.

Only committed results or receipts from the comparison phase are admissible.
No training journals, qualification fixtures, exhibition results or script scores.
"""

import argparse
import json
import math
from pathlib import Path

import arena
from benchmark import _bootstrap
from duel import digest
import ice_runner
import league_v2 as league
import terrain_pool


SPLITS = ("ice", "familiar", "transfer")
FAMILY = {0: "Allied", 2: "Allied", 6: "Soviet", 5: "Soviet", 9: "Yuri"}


def _key(g):
    return g["seed"], g["swap"]


def _index(rows, plan, role):
    expected = {_key(g): g for g in plan}
    index = {}
    for row in rows:
        key = _key(row)
        if (key not in expected or key in index or row["role"] != role
                or any(row.get(k) != v for k, v in expected[key].items())
                or row.get("fault") is not False or not league._valid(row)):
            raise ValueError("invalid, duplicate or unexpected comparison result")
        index[key] = row
    return index


def _read_receipt(root, task, command):
    key = f"{task['role']}-{task['round']}-{task['seed']}-{int(task['swap'])}"
    receipt = root / "receipts" / (key + ".json")
    if not receipt.is_file():
        return None
    tag = ice_runner.load(receipt)
    name = tag["folder"]
    folder = (root / "games" / name).resolve(strict=True)
    if (not name.startswith(key + "-") or Path(name).name != name
            or folder.parent != (root / "games").resolve()
            or digest(folder / "result.json") != tag["sha256"]):
        raise ValueError("invalid comparison receipt")
    row = ice_runner.validate(folder, ice_runner.load(folder / "result.json"), task)
    agent = ice_runner.load(folder / "duel.json")["bots"]["Iraq"]
    if (agent["kind"] != "exe" or agent["path"] != str(command["exe"])
            or agent["args"] != list(map(str, command["args"]))):
        raise ValueError("comparison used different actor or model")
    return row


def _read(root):
    state = ice_runner.load(root / "state.json")
    plan = list(league.comparison())
    final = root / "comparison.json"
    committed = None
    if final.exists():
        saved = ice_runner.load(final)
        if saved["plan"] != plan:
            raise ValueError("comparison schedule changed")
        committed = {role: _index(saved["results"][role], plan, role) for role in league.ROLES}
    elif state["stage"] != "comparison":
        raise ValueError("the paired comparison has not started")
    plan = [g for g in plan if g["split"] in SPLITS]
    rows, names = {}, {}
    for role in league.ROLES:
        ref = state["incumbent"] if role == "incumbent" else state["latest"]
        if role == "challenger" and committed and committed[role]:
            # A promoted run may already have advanced beyond the compared version.
            ref = next(iter(committed[role].values()))["policy"]
        version = int(ref["name"][1:] if role == "incumbent" else ref["name"].removeprefix("ice-"))
        if role == "challenger" and ice_runner.load(root / f"ice-{version:05}.json")["policy"] != ref:
            raise ValueError("unknown frozen comparison policy")
        command = ice_runner.frozen(ref)
        names[role] = ref["name"]
        records = []
        for g in plan:
            if committed and _key(g) not in committed[role]:
                continue
            row = _read_receipt(root, dict(g, role=role, round=version, policy=ref), command)
            if committed and row != committed[role][_key(g)]:
                raise ValueError("committed result differs from saved replay receipt")
            if row:
                records.append(row)
        rows[role] = _index(records, plan, role)
    return plan, rows, names, "committed" if committed else "comparing"


def _wilson(wins, n):
    if not n:
        return None
    z = 1.95996398454
    p = wins / n
    scale = 1 + z * z / n
    center = (p + z * z / (2 * n)) / scale
    radius = z * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n) / scale
    return [max(0, center - radius), min(1, center + radius)]


def _tally(index, keys, per_start):
    outcomes = [index[k]["score"] for k in keys if k in index]
    wins = outcomes.count(1)
    return dict(wins=wins, draws=outcomes.count(0.5), losses=outcomes.count(0),
                missing=len(keys) - len(outcomes),
                win_rate_ci95=_wilson(wins, len(outcomes)) if per_start else None)


def summarize(plan, rows, per_start=False):
    keys = [_key(g) for g in plan]
    paired = [k for k in keys if all(k in rows[role] for role in league.ROLES)]
    gains = {k: int(rows["challenger"][k]["score"] == 1) -
                int(rows["incumbent"][k]["score"] == 1) for k in paired}
    seeds = {seed for seed, _ in keys}
    # Each mirror shares its simulation seed. Keep it together when estimating
    # uncertainty, and don't give a partially observed mirror full seed weight.
    grouped = []
    for seed in sorted(seeds):
        cluster = [k for k in keys if k[0] == seed]
        if all(k in gains for k in cluster):
            grouped.append(sum(gains[k] for k in cluster) / len(cluster))
    return dict(
        scheduled=len(keys), matched=len(paired), missing_pairs=len(keys) - len(paired),
        verified={role: _tally(rows[role], keys, per_start) for role in league.ROLES},
        paired={role: _tally(rows[role], paired, per_start) for role in league.ROLES},
        win_delta=sum(gains.values()) if paired else None,
        win_rate_delta=sum(gains.values()) / len(paired) if paired else None,
        scheduled_seeds=len(seeds), complete_seeds=len(grouped),
        complete_seed_delta=sum(grouped) / len(grouped) if grouped else None,
        complete_seed_delta_ci95=_bootstrap(tuple(grouped)) if len(set(grouped)) > 1 else None,
    )


def report():
    terrain_pool.register()
    plan, rows, models, phase = _read(ice_runner.OUT)
    splits = {}
    detail = []
    for split in SPLITS:
        subset = [g for g in plan if g["split"] == split]
        splits[split] = summarize(subset, rows)
        grouped = {}
        for g in subset:
            start = arena.MAPS[g["map"]][1][int(g["swap"])]
            group = g["map"], start, FAMILY[g["enemy_side"]], g["enemy"].removeprefix("brutal-")
            grouped.setdefault(group, []).append(g)
        for (room, waypoint, family, country), fixtures in sorted(grouped.items()):
            detail.append(dict(split=split, map=room, waypoint=waypoint, family=family, country=country,
                               **summarize(fixtures, rows, per_start=True)))
    return dict(phase=phase, models=models, total=summarize(plan, rows), splits=splits,
                by_start_family=detail, notes=[
                    "W/D/L uses verified native games. Paired differences use the same seed and waypoint only.",
                    "Each scheduled seed repeats at both starts for both players. Starts are fixed across seeds.",
                    "Overall intervals use 5,000 bootstrap draws of fully paired seeds. Constant or tiny samples may give no interval.",
                    "Per-start win rates use Wilson 95% intervals. Most transfer cells have just one seed.",
                    "Ice cross tests a different start pair on Ice. No inference to all maps or unseen factions.",
                    "Incomplete pairs can bias interim comparisons. This report never promotes or trains a player.",
                ])


def _wdl(d):
    return f"{d['wins']}/{d['draws']}/{d['losses']}"


def render(result):
    print(f"{result['phase']}    {result['models']['incumbent']} vs {result['models']['challenger']}")
    print(f"{'Native Brutal':<43} {'W/D/L verified':>19} {'W/D/L paired':>19} {'Pairs':>6} {'Win delta':>10}")
    def line(name, r):
        def scores(which):
            return "  ".join(_wdl(r[which][role]) for role in league.ROLES)
        delta = f"{r['win_delta']:+d}" if r["matched"] else "-"
        pair = f"{r['matched']}/{r['scheduled']}"
        print(f"{name:<43} {scores('verified'):>19} {scores('paired'):>19} {pair:>6} {delta:>10}")

    line("All", result["total"])
    for name, summary in result["splits"].items():
        line(name, summary)
        for row in result["by_start_family"]:
            if row["split"] == name:
                line(f"  {row['map']} start {row['waypoint']} {row['family']} ({row['country']})", row)
    for name, row in [("all", result["total"]), *result["splits"].items()]:
        ci = row["complete_seed_delta_ci95"]
        interval = f"[{ci[0]:+.1%}, {ci[1]:+.1%}]" if ci else "not estimable"
        print(f"{name}    {row['complete_seeds']}/{row['scheduled_seeds']} complete seeds    "
              f"paired win-rate difference 95% interval {interval}")
    print(*result["notes"], sep="\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true", help="include per-start Wilson intervals")
    args = parser.parse_args()
    data = report()
    if args.json:
        print(json.dumps(data, allow_nan=False))
    else:
        render(data)
