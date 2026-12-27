"""Compare V1 observation readers with frozen training games. Original evaluator stays pinned."""
import argparse
import json
import re
import uuid
from pathlib import Path

import arena
import benchmark
import sim_bench
import sim_host
import terrain_pool
from duel import RUNS, digest, player, write

BASE = arena.RUNTIME / "frontier.exe"
SELECTED = arena.RUNTIME / "campaign-reader.json"
FIXTURES = (12, 5, 0, 4, 8)
CAMPAIGN = RUNS / "campaign"


def load(file):
    return json.loads(file.read_bytes())


def fixture(index):
    terrain_pool.register()
    cfg = load(CAMPAIGN / "state.json")
    g = load(CAMPAIGN / "v0016.json")["games"][index]
    src = Path(g["out"])
    if (cfg["version"] < 16 or cfg["settings"]["player"] != digest(BASE)
            or cfg["settings"]["host"] != digest(arena.HOST)
            or g["policy"] != digest(CAMPAIGN / "v0015.bin")
            or g["seed"] != 610210 + index or g["enemy"] != "native-brutal"
            or src.parent != CAMPAIGN / "games"
            or {k: v for k, v in g.items() if k != "army_progress"} != load(src / "result.json")):
        raise ValueError("Frozen training input changed")
    return g, src


def players(g, src, out, exe):
    bot = player(CAMPAIGN / "v0015.bin", 6, name="Learner", seed=g["seed"], rollout=out / "steps.dat")
    bot["exe"] = exe
    bot["args"] += ["--choice", out / "choice.txt", "--book", src / "sample.book"]
    return bot, player(g["enemy"], g["enemy_side"])


def evidence(g, src, out, exe):
    orig = arena._results(src)
    row = arena._results(out)
    cfg, _ = arena._config(*players(g, src, out, exe), g["map"], g["seed"], g["swap"],
                           load(src / "duel.json")["maxFrames"])
    if (load(out / "duel.json") != cfg or row["seed"] != g["seed"]
            or row["stateHash"] != g["stateHash"] or row["gameTimeFrames"] != g["frames_played"]
            or row.get("faults") or row.get("timingFault") or not row["nativeBrutalVerified"]
            or not (out / "verify.log").read_text().strip().endswith(
                f" final_tick={g['frames_played']} hash={g['stateHash']}")
            or any(orig[k] != row[k] for k in ("winner", "ordersSent", "ordersByKind", "waypoints", "bots"))
            or any(digest(src / p) != digest(out / p) for p in
                   ("steps.dat", "choice.txt", "match/replays/round-1.json"))):
        raise ValueError(f"Actions, trajectory, replay or adjudication differed at {out}")
    pipe = load(out / "match/pipeline-1.json")
    log = out / "match/engine/round-1.stderr.log"
    timing = dict(re.findall(r"\b(\w+Ms)=([0-9.]+)", next(
        line for line in log.read_text().splitlines() if line.startswith("veraPipeline "))))
    if not 0 < float(timing["replyWaitMs"]) < pipe["wallMs"]:
        raise ValueError("Bad pipeline timing")
    return dict(play_ms=pipe["wallMs"], wait_ms=float(timing["replyWaitMs"]),
                observations=pipe["botObservationBytes"], trajectory=digest(out / "steps.dat"),
                choice=digest(out / "choice.txt"), sha=digest(exe), profile=digest(log),
                pipeline=digest(out / "match/pipeline-1.json"), files=benchmark._evidence(out))


def comparison(root, index, exe):
    g, src = fixture(index)
    folder = root / str(g["seed"])
    arms = [("base", BASE), ("candidate", exe)]
    if FIXTURES.index(index) % 2:
        arms.reverse()
    setting = sim_host.settings()

    def task(label, actor):
        def run(ready, slot):
            out = folder / label
            runner = sim_host.runner_for(setting, slot, False)
            binding = sim_host.binding(runner)
            sha = digest(actor)
            ready.wait()
            r = runner.run(out, *players(g, src, out, actor), g["map"], g["seed"], g["swap"],
                           frames=load(src / "duel.json")["maxFrames"], profile=True, verify=True, timeout=900)
            if (r["fault"] or r["score"] != g["score"] or not r["verified"]
                    or digest(actor) != sha or sim_host.binding(runner) != binding):
                raise ValueError(f"Failed game at {out}: {r.get('error')}")
            return label, dict(slot=slot, binding=binding, data=evidence(g, src, out, actor))
        return run

    result = dict(sim_bench.pair(*(task(*arm) for arm in arms)))
    write(folder / "pair.json", result)
    print(g["seed"], g["map"], g["frames_played"], {k: v["data"]["play_ms"] for k, v in result.items()}, flush=True)
    return result


def compare(exe):
    root = RUNS / "campaign-io" / uuid.uuid4().hex[:10]
    print(root, flush=True)
    pairs = [comparison(root, i, exe) for i in FIXTURES]
    write(root / "proof.json", dict(actor=str(exe), pairs=pairs))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("exe", type=Path)
    compare(parser.parse_args().exe.resolve(strict=True))
