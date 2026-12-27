"""Paired real observations test the optimized JSON path against the Arena SDK."""

import json
import uuid
from concurrent.futures import ThreadPoolExecutor

import arena
from duel import RUNS, brief, digest, player, write


def smoke():
    root = RUNS / "smoke-v2" / uuid.uuid4().hex[:8]
    book = RUNS / "campaign/v0012.book"

    def trial(pair):
        engine, swap = pair
        folder = root / f"{engine}-{int(swap)}"
        bot = dict(
            bot="Iraq",
            side=6,
            exe=arena.RUNTIME / f"ice-{engine}.exe",
            args=[
                "--book",
                book,
                "--rollout",
                folder / "steps.dat",
                "--profile",
                folder / "time.txt",
            ],
        )
        r = arena.run(
            folder,
            bot,
            player("native-brutal", 9),
            "ice",
            19980001,
            swap,
            frames=6000,
            profile=True,
            verify=True,
            timeout=300,
        )
        print(engine, swap, brief(r), flush=True)
        if r["fault"]:
            raise RuntimeError(r["out"])
        return dict(
            **brief(r),
            steps=digest(folder / "steps.dat"),
            profile=(folder / "time.txt").read_text().splitlines()[-1],
        )

    with ThreadPoolExecutor(4) as pool:
        rows = list(
            pool.map(
                trial, [(e, s) for s in (False, True) for e in ("reference", "v2")]
            )
        )
    write(root / "profile.json", dict(rows=rows))
    for a, b in zip(rows[::2], rows[1::2]):
        for k in ("stateHash", "steps", "score"):
            if a[k] != b[k]:
                raise ValueError(f"{k} differs on identical inputs")
    print(json.dumps(rows, indent=1))
    return rows


if __name__ == "__main__":
    smoke()
