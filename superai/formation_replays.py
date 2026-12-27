"""Read-only admission of verified stock formation diagnostics for the A/B tab."""
from functools import lru_cache
from pathlib import Path
import re

import arena
import formation_trial as trial
from duel import digest
import training_replays as tr


KEY = r"([0-9a-f]{10})_([1-9][0-9]{5,8})_(base|formation|guard|combined|column)"
ARTIFACTS = (tr.REPLAY, tr.RESULT, tr.CONFIG, tr.MANIFEST, "duel.json", "verify.log", "receipt.json",
             "choice.txt", "steps.dat", "tanks.csv")


def _stamp(path, limit=1 << 20):
    if path.resolve(strict=True) != path:
        raise ValueError("Redirected diagnostic path")
    return tr._stamp(path, limit)


def _paths(key):
    found = re.fullmatch(KEY, key)
    if not found:
        raise ValueError("Invalid squad diagnostic ID")
    run, seed, mode = found.groups()
    root = trial.ROOT / run
    folder = root / f"{seed}-{mode}"
    stamps = tuple(_stamp(folder / f, 32 << 20 if f in (tr.REPLAY, "steps.dat", "tanks.csv") else 1 << 20)
                   for f in ARTIFACTS)
    plan = root / "plan.json"
    stamps += (_stamp(plan),)
    actor = Path(tr._read(plan)["actor"])
    if (actor.parent.parent != arena.RUNTIME / "campaign-io" or actor.name != "frontier-io.exe"
            or not re.fullmatch("[0-9a-f]{10}", actor.parent.name)):
        raise ValueError("Unexpected diagnostic actor")
    inputs = (actor, arena.HOST, arena.RUNNER, arena.RUNNER.with_suffix(".dll"), arena.RUNTIME/"archives.json")
    stamps += tuple(_stamp(p, 512 << 20) for p in inputs)
    summary = root / "results.json"
    stamps += (_stamp(summary, 16 << 20) if summary.exists() else None,)
    return folder, int(seed), mode, inputs, stamps


def _admit(folder, seed, mode, inputs, stamps):
    root = folder.parent
    plan = tr._read(root / "plan.json")
    row = tr._read(folder / "receipt.json")
    if (row["verified"] is not True or row.get("fault") or row["mode"] != mode or row["seed"] != seed
            or row["plan"] != digest(root/"plan.json") or plan["modes"][mode] != list(trial.FLAGS[mode])
            or plan["actor"] != str(inputs[0]) or plan["files"] != {str(p):digest(p) for p in inputs}
            or row["evidence"] != tr.benchmark._evidence(folder)
            or row["trajectory"] != digest(folder/"steps.dat") or row["tanks"] != digest(folder/"tanks.csv")):
        raise ValueError("Unverified squad diagnostic")
    if stamps[-1]:
        summary = tr._read(root/"results.json")
        if summary["plan"] != row["plan"] or summary["rows"].count(row) != 1:
            raise ValueError("Changed diagnostic summary")
    case, = [f for f in plan["cases"] if f["seed"] == seed]
    g, model, src, info = trial.fixture(case["version"], case["index"])
    if (info != case or row["side"] != g["enemy_side"] or row["swap"] is not g["swap"]
            or digest(folder/"choice.txt") != info["opening"]):
        raise ValueError("Wrong source training game")
    player, enemy = trial.original.setup(g, model, src, folder, inputs[0])
    player["args"].extend(["--squad-log", str(folder/"tanks.csv"), *trial.FLAGS[mode]])
    expected, seat = arena._config(player, enemy, "ice", seed, g["swap"], plan["limit"])
    cfg = tr._read(folder/tr.CONFIG)
    raw = tr._read(folder/tr.RESULT)
    manifest = tr._read(folder/tr.MANIFEST)
    points = [p["waypoint"] for p in expected["lineup"]]
    if (expected != tr._read(folder/"duel.json") or seat != "p1" or cfg["seed"] != seed or raw["seed"] != seed
            or cfg["map"] != "XMP32S8.MAP" or cfg["mapSha256"] != manifest["mapSha256"]
            or [p["side"] for p in cfg["seats"]] != [6, row["side"]]
            or [p["startWaypoint"] for p in cfg["seats"]] != points or cfg["seats"][1]["nativeAi"] is not True
            or manifest["bots"]["Learner"]["sha256"] != plan["files"][str(inputs[0])]
            or raw["bots"] != dict(p1="Learner", p2="native-brutal") or raw["timingMode"] != "lockstep"
            or raw.get("faults") or raw.get("timingFault") or raw.get("winners")
            or raw["nativeBrutalVerified"] is not True
            or raw["nativeAiProof"] != dict(nonPassiveHouses=2, human=False, commandDriven=False, difficulty="hard")
            or raw["stateHash"] != row["hash"] or raw["gameTimeFrames"] != row["frames"]
            or tr.recorded_limit(expected, cfg, raw) != plan["limit"]
            or row["score"] != {"p1":1,"p2":0,None:.5}[raw["winner"]]):
        raise ValueError("Unexpected stock diagnostic settings")
    tr._log(folder/"verify.log", dict(stateHash=row["hash"], frames_played=row["frames"]),
            dict(status=raw["status"], winners=[raw["winner"]] if raw["winner"] else [],
                 rulesHash=manifest["roundHashes"]["1"]["rulesHash"], mapSha256=manifest["mapSha256"]))
    return dict(row, stateHash=row["hash"], frames_played=row["frames"], p1_seat="p1", frame_limit=plan["limit"])


def recorded(key):
    """Recheck the local evidence on every launch, without trusting display caches."""
    args = _paths(key)
    return args[0], _admit(*args)


@lru_cache(maxsize=512)
def _listing(folder, seed, mode, inputs, stamps, tech):
    row = _admit(folder, seed, mode, inputs, stamps)
    run = folder.parent.name
    return dict(source="squad-guard", id=f"{run}_{seed}_{mode}", panel="squad", event=run,
                mode=mode, role="squad-"+mode, map="ice", enemy="brutal-"+tr.COUNTRIES[row["side"]],
                swap=row["swap"], seed=seed, score=row["score"], verified=True,
                frames_played=row["frames"], frame_limit=row["frame_limit"], recorded_at=stamps[0][0]/1e9,
                waypoint=6 if row["swap"] else 0, tech=tech(folder, row, "Learner"))


def games(tech):
    rows = []
    for path in trial.ROOT.glob("*/*/receipt.json"):
        if path.parent.name.count("-") != 1 or "_" in path.parent.name:
            continue
        key = path.parent.parent.name + "_" + path.parent.name.replace("-", "_")
        try:
            rows.append(_listing(*_paths(key), tech).copy())
        except tr.INVALID + (RuntimeError, AttributeError):
            continue
    return rows
