"""Select policies on development maps without touching the qualification seeds."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import json
import statistics

import arena
from duel import player, digest, write, brief, SIDES


def evaluate(out, policies, workers, side=6):
    out = Path(out).resolve()
    out.mkdir(parents=True, exist_ok=False)
    cases = [
        (m, s, w, 700000000 + 10 * j + s)
        for j, m in enumerate(("dune", "ice"))
        for s in SIDES
        for w in (False, True)
    ]
    policies = list(dict.fromkeys(str(p) for p in policies))
    pins = {p: digest(arena.PLAYER if p in ("0", "1", "2") else p) for p in policies}
    pins["actor"] = digest(arena.PLAYER)
    write(out / "inputs.json", dict(policies=pins, side=side, cases=cases))

    def game(k, i):
        m, s, w, seed = cases[i]
        folder = out / f"p{k}-{i:02d}"
        r = arena.run(
            folder,
            player(policies[k], side, name="Candidate", debug=folder / "bot.log"),
            player("native-brutal", s),
            m,
            seed,
            w,
            timeout=900,
        )
        if r["fault"] or not r.get("nativeBrutalVerified"):
            raise RuntimeError(brief(r))
        row = dict(brief(r), map=m, enemy=s, swap=w, seed=seed, policy=policies[k])
        write(folder / "result.json", row)
        print(k, i, m, s, w, r["score"], r["frames_played"], flush=True)
        return row

    results = {p: [] for p in policies}
    with ThreadPoolExecutor(workers) as pool:
        jobs = [pool.submit(game, k, i) for i in range(len(cases)) for k in range(len(policies))]
        for job in as_completed(jobs):
            row = job.result()
            results[row["policy"]].append(row)
    if digest(arena.PLAYER) != pins["actor"]:
        raise ValueError("Actor changed during evaluation")
    report = {}
    for p, rows in results.items():
        scores = [r["score"] for r in rows]
        # Break ties in favor of robustness across enemy countries, then faster victories.
        report[p] = dict(
            wins=scores.count(1),
            draws=scores.count(0.5),
            losses=scores.count(0),
            score=statistics.mean(scores),
            worst=min(statistics.mean(r["score"] for r in rows if r["enemy"] == s) for s in SIDES),
            win_frames=statistics.mean([r["frames_played"] for r in rows if r["score"] == 1] or [arena.FRAME_LIMIT]),
        )
    best = max(report, key=lambda p: (report[p]["score"], report[p]["worst"], -report[p]["win_frames"]))
    summary = dict(selected=best, results=report)
    write(out / "summary.json", summary)
    print(json.dumps(summary, indent=2))
    return best


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("policies", nargs="+", help="Scripts (0/1/2) or .bin files")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--side", type=int, choices=SIDES, default=6)
    args = ap.parse_args()
    evaluate(args.out, args.policies, args.workers, args.side)
