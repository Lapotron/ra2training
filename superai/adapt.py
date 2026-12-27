"""Sample opening strategies by visible country group and distance to map center."""

import random
from pathlib import Path

SHORT = ("DDDEEE", "DEDDEEE", "DEEDDDDDDEE", "BDDDEEE", "DDDDEEEE", "DDDEDEEE", "BDDEDEE")
LONG = ("R591", "R480", "R503", "R604", "R595", "R682", "R570", "R351", "R443", "R751")


def init(book):
    fmt, threshold, near, far = Path(book).read_text().split()
    if fmt != "RA2OPEN1" or near not in SHORT or far not in LONG or not 1 <= int(threshold) <= 512:
        raise ValueError("Unrecognized parent book")
    return {
        "threshold": int(threshold),
        "parent": [near] * 3 + [far] * 3,
        "counts": [{} for _ in range(6)],
    }


def arms(context):
    if context not in range(6):
        raise ValueError("Invalid context")
    return SHORT if context < 3 else LONG


def choose(state, context, rng=None):
    # Beta priors keep the parent opening available while Thompson sampling
    # explores alternatives. Greedy exports use posterior means only.
    first = state["parent"][context]

    def value(token):
        n, reward = state["counts"][context].get(token, [0, 0])
        a = 1 + reward + (token == first)
        b = 2 + n - reward
        return rng.betavariate(a, b) if rng else a / (a + b)

    if rng and rng.random() < 0.25:
        rng = None
    return max(arms(context), key=value)


def export(state, path, seed=None):
    rng = random.Random(seed) if seed is not None else None
    tokens = [choose(state, i, rng) for i in range(6)]
    path.write_text(
        "RA2OPEN2 " + str(state["threshold"]) + " " + " ".join(tokens) + "\n", encoding="ascii"
    )


def selected(folder, side):
    context, token = (folder / "choice.txt").read_text().split()
    context = int(context)
    expected = 2 if side == 9 else int(5 <= side <= 8)
    choices = (folder / "sample.book").read_text().split()[2:]
    if (
        token not in arms(context)
        or context % 3 != expected
        or len(choices) != 6
        or choices[context] != token
    ):
        raise ValueError(f"Inconsistent actor choice in {folder}")
    return {"context": context, "opening": token}


def update(state, rows):
    for row in rows:
        ctx, token, score = row["context"], row["opening"], row["score"]
        if row["kind"] != "brutal" or token not in arms(ctx) or score not in (0, 0.5, 1):
            raise ValueError("Invalid training outcome")
        stats = state["counts"][ctx].setdefault(token, [0, 0.0])
        stats[0] += 1
        stats[1] += score
