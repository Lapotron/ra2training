"""Run paired tactical experiments on a fixed panel of committed training fixtures."""

import argparse
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import benchmark
import ice_runner
import match_slots
import sim_bench
import sim_host
from duel import RUNS, brief, digest, write

SEEDS = (20000290, 20000323, 20000165, 20000161, 20000320, 20000324, 20000075, 20000109)


def trial(actor, workers):
    signature = digest(actor)
    root = RUNS / "squad-trials" / uuid.uuid4().hex[:10]
    root.mkdir(parents=True)
    print(root, flush=True)
    setting = sim_host.settings()

    def play(seed):
        src, g = sim_bench.original(seed)
        if (
            g["round"]
            > ice_runner.load(ice_runner.OUT / "state.json")["progress"]["round"]
        ):
            raise ValueError("Uncommitted fixture")
        ice_runner.frozen(g["policy"])
        out = root / str(seed)
        args = [
            "--book",
            src / "sample.book",
            "--choice",
            out / "choice.txt",
            "--profile",
            out / "timing.txt",
            "--rollout",
            out / "steps.dat",
            "--model",
            g["policy"]["model"],
            "--sample",
            "--seed",
            str(seed),
        ]
        with match_slots.slot(retry_s=0.015) as i:
            engine = sim_host.runner_for(setting, i, False)
            r = engine.run(
                out,
                dict(bot="Iraq", side=6, exe=actor, args=args),
                ice_runner.opponent(g, g.get("historical")),
                g["map"],
                seed,
                g["swap"],
                profile=True,
                verify=True,
                timeout=1800,
            )
        if (
            r["fault"]
            or not r["verified"]
            or not r.get("nativeBrutalVerified")
            or (src / "choice.txt").read_bytes() != (out / "choice.txt").read_bytes()
            or signature != digest(actor)
        ):
            raise ValueError(f"Invalid game {out}: {r.get('error')}")
        row = dict(
            **brief(r),
            seed=seed,
            swap=g["swap"],
            enemy=g["enemy"],
            enemy_side=g["enemy_side"],
            p1_seat=r["p1_seat"],
            opening=g["opening"],
            map=g["map"],
            role="trial",
            split="trial",
            previous=g["score"],
            original=src.name,
            policy=g["policy"],
            actor=signature,
            fault=False,
            nativeBrutalVerified=True,
            trajectory=digest(out / "steps.dat"),
            evidence=benchmark._evidence(out),
        )
        ice_runner.validate(out, row, {})
        write(out / "result.json", row)
        print(
            seed,
            g["map"],
            g["enemy"],
            "swap",
            g["swap"],
            g["score"],
            "->",
            row["score"],
            row["frames_played"],
            flush=True,
        )
        return row

    with ThreadPoolExecutor(workers) as pool:
        rows = list(pool.map(play, SEEDS))
    write(root / "summary.json", dict(rows=rows))
    print("verified", len(rows), "results", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("actor", type=Path)
    p.add_argument("--workers", type=int, choices=range(1, 5), default=2)
    args = p.parse_args()
    trial(args.actor.resolve(strict=True), args.workers)
