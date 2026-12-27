"""Replay gate for the local 1v1 learner's endgame fallback, separate from the ladder."""
from concurrent.futures import ThreadPoolExecutor
import argparse
from pathlib import Path
import re
import uuid

import arena
import benchmark
import build_last_stand as build
import campaign_io as io
from duel import digest, write
import match_slots
import short_game_trial as trial
import sim_host
import terrain_pool
import zone_trial

ROOT = io.RUNS / "last-stand"
SELECTED = arena.RUNTIME / "last-stand.json"
# Frozen campaign episodes: one formerly timed-out game, two more stranded
# bases, a normal sale, an Ice win and a short win. No qualification seeds.
PANEL = ((73, 14), (72, 20), (72, 31), (74, 5), (73, 29), (73, 10))
EVENT = re.compile(r"learnerResign start=(\d+) frame=(\d+) credits=(\d+) offers=(\d+) assets=([A-Z,]+)")


def event(folder):
    log = folder / "match/engine/round-1.stderr.log"
    lines = [l for l in log.read_text(encoding="utf8").splitlines() if "learnerResign" in l]
    if not lines:
        return None
    m = EVENT.fullmatch(lines[0]) if len(lines)==1 else None
    if not m:
        raise ValueError("Invalid resignation log")
    start, frame, credits, offers = map(int, m.groups()[:4])
    assets = m[5].split(",")
    if (frame-start != 480 or start % 16 or offers >= len(assets)
            or set(assets)-{"NAPOWR","NAREFN","NARADR","NATECH","NANRCT","NAINDP","NADEPT"}):
        raise ValueError("Unexpected endgame assets or timing")
    return dict(frame=frame, since=start, assets=assets, offers=offers, credits=credits)


def check_loss(out, r, notice):
    if not (r["status"] == "finished" and r["score"] == 0 and r["winner"] == "p2"
            and r.get("nativeBrutalVerified") and not r.get("faults") and not r.get("timingFault")
            and notice["frame"] < r["frames_played"] <= notice["frame"]+480):
        raise ValueError(f"Resignation was not a native loss: {out}")
    ticks = io.load(arena._replay(out))["ticks"]
    commands = [(step["tick"], c) for step in ticks for c in step["commands"] if c["payload"]=="Destruct"]
    tick = notice["frame"]+1
    if commands != [(tick, dict(owner=0, execute_tick=tick, payload="Destruct"))]:
        raise ValueError(f"Unmatched engine surrender command at {out}")
    return ticks


def inspect(folder, pair, actor):
    row, model, src = trial.source(*pair)
    out = folder / str(row["seed"])
    raw = arena._results(out)
    players = trial.setup(row, model, src, out, actor)
    config, seat = arena._config(*players, row["map"], row["seed"], row["swap"], arena.FRAME_LIMIT)
    end = raw["gameTimeFrames"]
    if (seat != "p1" or io.load(out / "duel.json") != config or raw.get("faults") or raw.get("timingFault")
            or io.load(out / "match/manifest.json")["bots"]["Learner"]["sha256"] != digest(actor)
            or raw["seed"] != row["seed"] or not raw["nativeBrutalVerified"]
            or not (out / "verify.log").read_text().strip().endswith(f" final_tick={end} hash={raw['stateHash']}")):
        raise ValueError(f"Unverified fixture: {out}")
    notice = event(out)
    if notice:
        times = check_loss(out, dict(raw, frames_played=end, score=0), notice)
        prefix = notice["frame"]
        if row["score"] == 1 or end >= row["frames_played"]:
            raise ValueError(f"Non-stranded game changed at {out}")
    else:
        times = io.load(arena._replay(out))["ticks"]
        prefix = len(times)
        if raw["stateHash"] != row["stateHash"] or end != row["frames_played"]:
            raise ValueError(f"Control changed at {out}")
    old = io.load(arena._replay(src))["ticks"]
    before = (src / "steps.dat").read_bytes()
    after = (out / "steps.dat").read_bytes()
    n = 8+(notice["frame"]//128+1)*4658*4 if notice else len(before)
    if (times[:prefix] != old[:prefix] or len(after)<n or before[:n] != after[:n]
            or not notice and before != after):
        raise ValueError(f"Changed observations or simulation before surrender: {out}")
    return dict(seed=row["seed"], original=row["frames_played"], end=end, notice=notice,
                winner=raw.get("winner"), hash=raw["stateHash"], folder=str(out),
                evidence=benchmark._evidence(out), decisions=digest(out / "steps.dat"))


def inputs():
    terrain_pool.register()
    actor = zone_trial.actor()
    transport = zone_trial.active(io.load(io.SELECTED))
    host = build.runner()
    if not transport or not transport.get("host"):
        raise ValueError("Requires the verified V1 projected transport")
    return actor, transport, host


def run(workers):
    actor, transport, host = inputs()
    folder = ROOT / uuid.uuid4().hex[:10]
    folder.mkdir(parents=True)
    print("Local endgame panel", folder, flush=True)
    setting = sim_host.settings()

    def play(pair):
        row, model, src = trial.source(*pair)
        out = folder / str(row["seed"])
        with match_slots.slot() as slot:
            stock = sim_host.runner_for(setting, slot, False)
            runner = zone_trial.projected(stock, Path(transport["path"]), host)
            r = runner.run(out, *trial.setup(row, model, src, out, actor), row["map"], row["seed"], row["swap"],
                           frames=arena.FRAME_LIMIT, profile=True, verify=True, timeout=1500)
        if r["fault"] or not r["verified"]:
            raise ValueError(f"Stock verification failed at {out}: {r.get('error')}")
        item = inspect(folder, pair, actor)
        print(item["seed"], item["original"], "->", item["end"], item["notice"], flush=True)
        return item

    with ThreadPoolExecutor(workers) as pool:
        games = list(pool.map(play, PANEL))
    write(folder / "proof.json", dict(actor=digest(actor), transport=transport, host=str(host), sha=digest(host),
                                      limit=arena.FRAME_LIMIT, games=games))
    return folder / "proof.json"


def approve(proof):
    proof = proof.resolve(strict=True)
    if proof.name != "proof.json" or proof.parent.parent != ROOT:
        raise ValueError("Wrong endgame proof location")
    before = digest(proof)
    data = io.load(proof)
    actor, transport, host = inputs()
    rows = [inspect(proof.parent, pair, actor) for pair in PANEL]
    if (data != dict(actor=digest(actor), transport=transport, host=str(host), sha=digest(host),
                     limit=arena.FRAME_LIMIT, games=rows)
            or not all(r["notice"] for r in rows[:3]) or any(r["notice"] for r in rows[3:])
            or any(r["winner"] != "p1" for r in rows[-2:]) or before != digest(proof)):
        raise ValueError("Endgame controls or evidence changed")
    return dict(actor=data["actor"], transport=transport["sha"], host=str(host), sha=digest(host),
                proof=str(proof), proof_hash=before, limit=arena.FRAME_LIMIT)


def active(transport):
    if not transport or not SELECTED.exists():
        return None
    # Recheck the approved build and every input binding at batch boundaries.
    # The replay checks at selection cover the complete ordered prefix.
    cfg = io.load(SELECTED)
    proof = Path(cfg["proof"]).resolve(strict=True)
    if (proof.name != "proof.json" or proof.parent.parent != ROOT or digest(proof) != cfg["proof_hash"]
            or cfg["limit"] != arena.FRAME_LIMIT or cfg["transport"] != transport["sha"]
            or cfg["actor"] != transport["actor"] or digest(Path(cfg["host"])) != cfg["sha"]):
        raise ValueError("Changed local resignation controller")
    data = io.load(proof)
    if (data["transport"] != transport or any(cfg[k]!=data[k] for k in ("actor","host","sha","limit"))):
        raise ValueError("Endgame proof binding changed")
    return cfg


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers", type=int, default=6, choices=range(1,7))
    p.add_argument("--select", type=Path, help="Revalidate a completed panel for subsequent training")
    p.add_argument("--watch", type=int, help="Play one approved local panel seed")
    args = p.parse_args()
    if args.select:
        setting = approve(args.select)
        write(SELECTED, setting)
        print(setting)
    elif args.watch:
        import replay_viewer
        proof = Path(io.load(SELECTED)["proof"])
        if approve(proof) != io.load(SELECTED):
            raise ValueError("Changed replay evidence")
        game, = [r for r in io.load(proof)["games"] if r["seed"] == args.watch]
        replay_viewer.watch(Path(game["folder"])).wait()
    else:
        print(run(args.workers))
