"""Exercise local Short Game on frozen, unmodified campaign training examples."""
import argparse
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import arena
import benchmark
import campaign_io as io
import match_slots
import sim_host
import terrain_pool
from duel import digest, player, write

# Known tails, then a win and losses without stranded bases.
PANEL = ((14, 6), (16, 1), (6, 7), *((16, i) for i in io.FIXTURES))


def source(v, index):
    row = io.load(io.CAMPAIGN / f"v{v:04}.json")["games"][index]
    model = io.CAMPAIGN / f"v{v-1:04}.bin"
    src = Path(row["out"])
    if (io.load(io.CAMPAIGN / "state.json")["version"] < v or digest(model) != row["policy"]
            or row["enemy"] != "native-brutal" or src.parent != io.CAMPAIGN / "games"
            or row["stateHash"] != arena._results(src)["stateHash"]):
        raise ValueError("Original fixture changed")
    return row, model, src


def setup(g, model, src, out, exe):
    actor = player(model, 6, name="Learner", seed=g["seed"], rollout=out / "steps.dat")
    actor["exe"] = exe
    actor["args"] += ["--choice", out / "choice.txt", "--book", src / "sample.book",
                      "--short-game", out / "sales.txt"]
    return actor, player("native-brutal", g["enemy_side"])


def check(folder, pair, exe):
    g, model, src = source(*pair)
    out = folder / str(g["seed"])
    raw = arena._results(out)
    old = arena._results(src)
    cfg, seat = arena._config(*setup(g, model, src, out, exe), g["map"], g["seed"], g["swap"],
                              io.load(src / "duel.json")["maxFrames"])
    sales = out / "sales.txt"
    attempts = sales.read_text().splitlines() if sales.exists() else []
    steps = (out / "steps.dat").read_bytes()
    original = (src / "steps.dat").read_bytes()
    end = raw["gameTimeFrames"]
    if (cfg != io.load(out / "duel.json") or raw["seed"] != g["seed"]
            or io.load(out / "match/manifest.json")["bots"]["Learner"]["sha256"] != digest(exe)
            or not raw["nativeBrutalVerified"] or raw["faults"] or raw["timingFault"]
            or not (out / "verify.log").read_text().strip().endswith(
                f" final_tick={end} hash={raw['stateHash']}")
            or digest(out / "choice.txt") != digest(src / "choice.txt")):
        raise ValueError(f"Invalid result {out}")
    if attempts:
        frame = int(attempts[0].split()[0])
        prefix = 8 + (frame // 128 + 1) * 4658 * 4
        if (frame < 480 or frame >= end or end >= g["frames_played"] or g["score"] == 1
                or raw["winner"] != "p2" or seat != "p1" or raw["status"] != "finished"
                or len(steps) < prefix or steps[:prefix] != original[:prefix]
                or raw["ordersByKind"][0].get("sell", 0) < 1):
            raise ValueError(f"Unconfirmed sale or changed earlier decisions at {out}")
        # Independently inspect all strategy observations within the 480-frame
        # window. The actor checks every 16 frames, trajectories every 128.
        from duel import read_steps
        x = read_steps(out / "steps.dat", 0)["x"]
        times = (x[:, 0] * 30000).round()
        tail = x[(times >= frame - 480) & (times <= frame)]
        if len(tail) < 3 or tail[:, [4, 5, 8, 10, 11, 12, 14]].any():
            raise ValueError(f"Production, weapon, unit or factory present at {out}")
    elif (steps != original or digest(arena._replay(out)) != digest(arena._replay(src))
          or any(raw[k] != old[k] for k in ("stateHash", "ordersSent", "ordersByKind", "gameTimeFrames", "winner"))):
        raise ValueError(f"Unexpected change without a surrender at {out}")
    return dict(seed=g["seed"], original=g["frames_played"], end=end, sales=attempts,
                winner=raw["winner"], old_score=g["score"], steps=digest(out / "steps.dat"),
                evidence=benchmark._evidence(out))


def run(exe, workers):
    terrain_pool.register()
    folder = io.RUNS / "short-game" / uuid.uuid4().hex[:10]
    print(folder, flush=True)
    sha = digest(exe)
    setting = sim_host.settings()

    def game(pair):
        g, model, src = source(*pair)
        out = folder / str(g["seed"])
        with match_slots.slot(retry_s=.05) as slot:
            engine = sim_host.runner_for(setting, slot, False)
            r = engine.run(out, *setup(g, model, src, out, exe), g["map"], g["seed"], g["swap"],
                           frames=io.load(src / "duel.json")["maxFrames"], profile=True, verify=True, timeout=900)
        if r["fault"] or not r["verified"] or digest(exe) != sha:
            raise ValueError(f"Invalid game {out} {r.get('error')}")
        row = check(folder, pair, exe)
        write(out / "receipt.json", row)
        print(row["seed"], row["original"], "->", row["end"], row["sales"], flush=True)
        return row

    with ThreadPoolExecutor(workers) as pool:
        rows = list(pool.map(game, PANEL))
    write(folder / "proof.json", dict(actor=str(exe), sha=sha, original=digest(io.BASE), games=rows))


def approved(proof):
    terrain_pool.register()
    proof = proof.resolve(strict=True)
    before = digest(proof)
    data = io.load(proof)
    actor = Path(data["actor"]).resolve(strict=True)
    if (proof.name != "proof.json" or proof.parent.parent != io.RUNS / "short-game"
            or actor.name != "frontier-io.exe" or actor.parent.parent != arena.RUNTIME / "campaign-io"
            or data["sha"] != digest(actor) or data["original"] != digest(io.BASE)
            or len(data["games"]) != len(PANEL)):
        raise ValueError("Unrecognized short game trial or actor")
    for pair, row in zip(PANEL, data["games"], strict=True):
        if check(proof.parent, pair, actor) != row:
            raise ValueError("Trial evidence changed")
    if not any(r["sales"] for r in data["games"][:3]) or not any(
            not r["sales"] and r["old_score"] == 1 for r in data["games"]):
        raise ValueError("Need a verified surrender and an unaffected control win")
    if digest(proof) != before or digest(actor) != data["sha"]:
        raise ValueError("Proof changed during validation")
    return dict(actor=str(actor), sha=data["sha"], original=data["original"],
                proof=str(proof), proof_hash=before)


def active(out, actor):
    if out != io.CAMPAIGN or actor != io.BASE or not io.SELECTED.exists():
        return None
    cfg = io.load(io.SELECTED)
    if approved(Path(cfg["proof"])) != cfg:
        raise ValueError("Active reader does not match the verified selection")
    return cfg


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path, help="Actor executable or a completed proof with --select")
    parser.add_argument("--select", action="store_true", help="Enable for future Iraq campaign training batches")
    parser.add_argument("--workers", type=int, default=2, choices=range(1, 5))
    args = parser.parse_args()
    if args.select:
        setting = approved(args.path)
        write(io.SELECTED, setting)
        print(setting)
    else:
        run(args.path.resolve(strict=True), args.workers)
