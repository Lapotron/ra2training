"""Check final learner finances by replaying recorded gem trials through stock verify.

From superai run python -B gem_wallet.py runs/gem-trials/2e1482efa6/00
Omit /00 to check all paired starts in a trial. Writes only JSON to stdout.
"""
import argparse
import json
from pathlib import Path
import re
import subprocess

import arena
import duel
import gem_trial as trial
import match_slots


def require(ok, what):
    if not ok:
        raise ValueError(f"Invalid gem wallet evidence ({what})")


def check_proof(text, expected, frames, state):
    lines = [s for s in text.splitlines() if s.startswith("verified ")]
    require(len(lines) == 2 and lines[0].startswith("verified stock ")
            and json.loads(lines[0].removeprefix("verified stock ")) == expected
            and lines[1] == f"verified hashes={frames} final_tick={frames} hash={state}",
            "stock result, frame count or end state")


def wallet(text, expected, frames, state, start):
    check_proof(text, expected, frames, state)
    snapshots = [s.removeprefix("SNAPSHOT ") for s in text.splitlines() if s.startswith("SNAPSHOT ")]
    require(len(snapshots) == 1, "missing or duplicate stock snapshot")
    snap = json.loads(snapshots[0])
    require(snap["frame"] == frames and set(snap["players"]) == {"p1", "p2"}, "snapshot seats or tick")
    # Native AI is always the second seat, including mirrored starts.
    own = snap["players"]["p1"]
    credits, spent = own["credits"], own["stats"]["spent"]
    require(all(type(n) is int and n >= 0 for n in (credits, spent, start)), "wallet amounts")
    return dict(credits=credits, spent=spent, net_receipts=credits + spent - start)


def waypoints(plan, case):
    starts = plan.get("starts", [0, 6])
    require(isinstance(starts, list) and len(starts) == 2
            and all(type(x) is int and x in range(8) for x in starts)
            and starts[0] != starts[1], "Ice starts")
    return starts[::-1] if case["swap"] else starts


def inspect(folder, plan, case, mode):
    read, digest = trial.read, duel.digest
    ev = read(folder/"evidence.json")
    files = ev["evidence"]
    required = {*trial.ARTIFACTS, "gems.csv"}
    # The first trial predates the miners.csv digest. Never read an unpinned log.
    if plan["script"] != "ac6d711d4cae3869eb29a23a02896b4964c802fe77593bb903718b33b1bc19f1":
        required.add("miners.csv")
    require(set(files) == required and all(digest(folder/f) == files[f] for f in required), "file digests")
    require(read(folder.parent.parent/"plan.json") == plan
            and ev["plan_sha256"] == digest(folder.parent.parent/"plan.json")
            and ev["mode"] == mode and ev["verified"] is True
            and all(ev[k] == v for k, v in case.items()), "fixture or plan")
    proof = read(folder/"battle-host.json")
    raw = arena._results(folder)
    manifest = read(folder/"match/manifest.json")
    engine = read(folder/"match/engine/round-1.json")
    config = read(folder/"duel.json")
    actor = plan["actors"][mode]
    seed, frames, state = case["seed"], plan["frame_limit"], ev["state"]
    require(proof["verified_at_return"] is True and not proof["fault"]
            and proof["proof"] == plan["proof"] and proof["config"] == files["duel.json"]
            and proof["verification"] == files["verify.log"]
            and proof["replay"] == files["match/replays/round-1.json"]
            and proof["binding"]["verify"]["host"] == digest(arena.HOST)
            and raw["stateHash"] == proof["state"] == state and re.fullmatch("[0-9a-f]{16}", state)
            and ev["frames"] == proof["frames"] == raw["gameTimeFrames"] == frames
            and proof["seed"] == raw["seed"] == engine["seed"] == seed == manifest["settings"]["scenarioSeed"],
            "stock host, replay, seed or state")
    require(raw["status"] == "timeout" and not raw["winner"] and not raw["winners"]
            and raw["nativeBrutalVerified"] is True and not raw["faults"] and not raw["timingFault"]
            and raw["nativeAiProof"] == dict(nonPassiveHouses=2, human=False, commandDriven=False, difficulty="hard")
            and raw["bots"] == {"p1":"Learner", "p2":"native-brutal"}, "adjudication or players")
    player = config["bots"]["Learner"]
    args = player["args"]
    require(player["path"] == actor["actor"] and ev["actor"] == actor["sha"] == digest(actor["actor"])
            and proof["actors"] == {"Learner":actor["sha"]}
            and manifest["bots"]["Learner"]["sha256"] == actor["sha"]
            and ev["book"] == plan["book"] == files["sample.book"] == trial.BOOK
            and ev["weights"] == plan["weights"] == digest(trial.MODEL) == trial.WEIGHTS
            and plan["model"] == str(trial.MODEL) and args.count("--model") == 1
            and args.count("--sample") == args.count("--seed") == 1
            and args[args.index("--seed")+1] == str(seed ^ 0x39A40DB3)  # ice8.prepare
            and args[args.index("--model")+1] == plan["model"] and args.count("--book") == 1
            and args[args.index("--book")+1] == str(folder/"sample.book")
            and args.count("--gem-policy") == int(mode == "gem")
            and all(args.count(flag) == 1 for flag in plan["flags"]), "actor, policy or model")
    expected, _ = arena._config(dict(bot="Learner", side=6, exe=actor["actor"], args=args),
                                duel.player("native-brutal", case["side"]), "ice", seed, case["swap"], frames)
    for seat, start in zip(expected["lineup"], waypoints(plan, case), strict=True):
        seat["waypoint"] = start
    seats = [dict(bot=s["name"], side=s["side"], waypoint=s["startWaypoint"]) for s in engine["seats"]]
    require(config == expected and seats == config["lineup"]
            and not engine["seats"][0].get("nativeAi") and engine["seats"][1]["nativeAi"] is True
            and raw["waypoints"] == {f"p{i+1}":s["waypoint"] for i,s in enumerate(seats)}
            and all(engine[k] == config[k] for k in ("map","maxFrames","rules","startingCredits"))
            and engine["mapSha256"] == manifest["mapSha256"] == plan["map_sha256"], "Ice setup or seats")
    result = dict(status="timeout", winners=[], mapSha256=plan["map_sha256"],
                  rulesHash=manifest["roundHashes"]["1"]["rulesHash"])
    check_proof((folder/"verify.log").read_text(encoding="utf8"), result, frames, state)
    return result, frames, state, config["startingCredits"]


def review(folder, plan, case, mode):
    proof = inspect(folder, plan, case, mode)
    args = [arena.HOST, "verify", "--ra2-dir", arena.GAME, "--replay", arena._replay(folder),
            "--config", folder/"match/engine/round-1.json", "--review-frame", str(proof[1])]
    with match_slots.slot():
        verified = subprocess.run(args, cwd=arena.ARENA, env=dict(arena._env(), RAYON_NUM_THREADS="1"),
                                  capture_output=True, check=True, timeout=600,
                                  creationflags=subprocess.CREATE_NO_WINDOW)
    result = wallet(verified.stdout.decode("utf8"), *proof)
    require(inspect(folder, plan, case, mode) == proof, "evidence changed during review")
    return dict(state=proof[2], **result)


def compare(path):
    root = Path(path).resolve(strict=True)
    selected = None
    if re.fullmatch("[0-9]{2}", root.name):
        selected, root = int(root.name), root.parent
    require(root.parent == trial.ROOT.resolve() and re.fullmatch("[0-9a-f]{10}", root.name), "trial path")
    plan = trial.read(root/"plan.json")
    cases = plan["fixtures"]
    require(plan["mechanics_only"] is True and plan["actors"]["base"] == plan["actors"]["gem"]
            and cases == trial.fixtures(cases[0]["seed"], len(cases)//2, cases[0]["side"])
            and (selected is None or selected < len(cases)), "paired trial")
    rows = []
    for case in cases:
        if selected is not None and case["case"] != selected:
            continue
        pair = {m:review(root/f"{case['case']:02d}"/m, plan, case, m) for m in ("base","gem")}
        delta = {k:pair["gem"][k]-pair["base"][k] for k in ("credits","spent","net_receipts")}
        rows.append(dict(**case, waypoints=waypoints(plan, case), **pair, delta=delta))
    return dict(trial=root.name, frames=plan["frame_limit"], rows=rows,
                interpretation="Net receipts equal ending credits plus spending minus initial credits. "
                "They can include sales, refunds and other income. Gem bales cannot be inferred directly.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trial_or_case", type=Path)
    print(json.dumps(compare(parser.parse_args().trial_or_case), indent=2))
