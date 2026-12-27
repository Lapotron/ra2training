"""Collect opening outcomes against native Brutal. Short games are for training only."""

from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import argparse
import arena
import terrain_pool
from duel import player, write, digest, SIDES

terrain_pool.register()


def trial(exe, model, folder, opening, scenario, seed, frames, verify=False, params=()):
    m, enemy, swap = scenario
    agent = player(model, debug=folder / "bot.log")
    agent["exe"] = exe
    agent["args"].extend(["--opening", opening, *params])
    r = arena.run(
        folder, agent, player("native-brutal", enemy), m, seed, swap, frames=frames, verify=verify
    )
    if r["fault"] or not r.get("nativeBrutalVerified"):
        raise RuntimeError(r)
    row = dict(
        map=m,
        enemy=enemy,
        swap=swap,
        seed=seed,
        opening=opening,
        frames=r["frames_played"],
        duration=r["wall_s"],
        score=r["score"],
        verified=r["verified"],
        status=r["status"],
        folder=folder.name,
    )
    write(folder / "outcome.json", row)
    return row


def cases(maps):
    return [(m, s, w) for m in maps for s in SIDES for w in (False, True)]


def batch(out, exe, model, jobs, workers, frames, verify=False):
    out = out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    exe = exe.resolve()
    write(out / "inputs.json", dict(agent=digest(exe), model=digest(model), jobs=jobs, frames=frames))
    rows = []
    with ThreadPoolExecutor(workers) as pool:
        futures = [
            pool.submit(trial, exe, model, out / f"g{i:04}", token, sc, seed, frames, verify)
            for i, (token, sc, seed) in enumerate(jobs)
        ]
        for f in as_completed(futures):
            r = f.result()
            rows.append(r)
            print(
                r["folder"],
                r["opening"],
                r["map"],
                r["enemy"],
                int(r["swap"]),
                r["score"],
                r["frames"],
                flush=True,
            )
            write(out / "outcomes.json", rows)
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("options", nargs="+")
    p.add_argument("--maps", nargs="+", default=["ice"])
    p.add_argument("--exe", type=Path, default=Path("runtime/scout.exe"))
    p.add_argument("--model", type=Path, default=Path("runs/openings/v0002.bin"))
    p.add_argument("--workers", type=int, default=12)
    p.add_argument("--frames", type=int, default=7200)
    p.add_argument("--seed", type=int, default=82000)
    args = p.parse_args()
    jobs = [(a, sc, args.seed + i // 2) for i, sc in enumerate(cases(args.maps)) for a in args.options]
    batch(args.out, args.exe, args.model, jobs, args.workers, args.frames)
