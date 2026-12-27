"""Deterministic Ice curriculum, evidence-gated openings and paired promotion."""

import random
from collections import defaultdict

import ice_focus
import terrain_pool as terrain
from benchmark import _bootstrap

COUNTRIES = (
    "america",
    "korea",
    "france",
    "germany",
    "britain",
    "libya",
    "iraq",
    "cuba",
    "russia",
    "yuri",
)
PRIMARY = (0, 6, 9)
SPLITS = ("ice", "transfer", "familiar", "script")
ROLES = ("incumbent", "challenger")


def _brutal(side):
    return "brutal-" + COUNTRIES[side]


def _weight(performance, name):
    # Prefer intermediate opponents, with two prior games and an exploration floor.
    n, score = performance.get(name, (0, 0))
    p = (score + 1) / (n + 2)
    return 0.05 + p * (1 - p)


def fixtures(round_no, performance):
    """All stochastic opponent sampling depends only on prior completed rounds."""
    if not 0 <= round_no < 1_000_000:
        raise ValueError("invalid training round")
    base = 20_000_000 + round_no * 32
    if round_no == 0:
        # Two standard Ice blocks, northern Ice and six rotating other games.
        # Demonstrations never touch the playoff fixtures.
        for i in range(24):
            block, seat = divmod(i, 6)
            room = (
                "ice",
                "ice",
                "ice-north",
                ice_focus.OTHER[seat % len(ice_focus.OTHER)],
            )[block]
            side = PRIMARY[seat % 3]
            enemy = (_brutal(side), "native-medium", "baseline", _brutal(side))[
                (block + seat % 3) % 4
            ]
            yield dict(
                map=room,
                enemy=enemy,
                enemy_side=side,
                seed=base + i,
                swap=seat >= 3,
                split="demo",
            )
        return

    rng = random.Random(base)
    rooms = [ice_focus.assignment((round_no - 1) * 14 + i) for i in range(14)]
    # Four standard Ice games equally split across starts, one northern Ice
    # game and one rotating other game must be against the real Brutal AI.
    fixed = {rng.randrange(8, 10), rng.randrange(10, 14)}
    for seat in (False, True):
        fixed.update(rng.sample([i for i in range(8) if rooms[i][2] == seat], 2))
    counts = defaultdict(int)
    for i, (room, side, swap) in enumerate(rooms):
        enemy = _brutal(side)
        if i not in fixed:
            candidates = ["native-medium", "ares", "baseline"]
            if side == 6:
                candidates.append("frozen")
            # Discourage repeat visits within a batch without discarding the
            # difficulty preference across batches.
            weights = [
                _weight(performance, name) / (1 + counts[name]) for name in candidates
            ]
            enemy = rng.choices(candidates, weights)[0]
            counts[enemy] += 1
        yield dict(
            map=room,
            enemy=enemy,
            enemy_side=side,
            seed=base + i,
            swap=swap,
            split="train",
        )


def opening_book(parent, records, seed=None):
    """Thompson sampling in training. Export only locally demonstrated alternatives."""
    schema, threshold, *original = parent.split()
    if schema != "RA2OPEN2" or len(original) != 6 or not 1 <= int(threshold) <= 512:
        raise ValueError("invalid incumbent opening book")
    rng = random.Random(seed) if seed is not None else None
    local = defaultdict(list)
    shared = defaultdict(list)
    for r in records:
        if r.get("split", "train") not in ("demo", "train") or (
            "enemy" in r
            and not r["enemy"].startswith("brutal-")
            and r["enemy"] != "native-brutal"
        ):
            raise ValueError("opening evidence must come from Brutal training fixtures")
        context, token = r["context"], r["opening"]
        if context not in range(6) or r["score"] not in (0, 0.5, 1):
            raise ValueError("bad opening evidence")
        local[context, token].append(r)
        shared[context // 3, token].append(r)

    def pick(context):
        incumbent = original[context]
        pool = (
            ("DDDEEE", "DEEDDDDDDEE", "BDDEDEE")
            if context < 3
            else ("R341", "R591", "R595")
        )
        scores = {}
        for token in dict.fromkeys((incumbent, *pool)):
            trials = local[context, token]
            if rng is None and not (
                len({r["seed"] for r in trials}) >= 2
                and {r["swap"] for r in trials} == {False, True}
                and any(r["score"] == 1 for r in trials)
            ):
                continue
            # Transfer at most two pseudo-games across opponent factions.
            other = [
                r["score"]
                for r in shared[context // 3, token]
                if r["context"] != context
            ]
            prior = (1 + sum(other)) / (2 + len(other))
            success = sum(r["score"] for r in trials)
            a = 2 * prior + success
            b = 2 * (1 - prior) + len(trials) - success
            scores[token] = rng.betavariate(a, b) if rng else a / (a + b)
        return max(scores, key=scores.get, default=incumbent)

    return " ".join([schema, threshold, *(pick(i) for i in range(6))]) + "\n"


def comparison(event=0):
    """36 reserved seeds, each played from both starts by each frozen player."""
    if not 0 <= event < 100_000:
        raise ValueError("invalid comparison event")
    seed = 600_000_000 + event * 1000
    for split, maps, opponents, repeats in (
        ("ice", ("ice",), PRIMARY, 4),
        ("transfer", terrain.TRANSFER_MAPS, terrain.TRANSFER_SIDES, 1),
        ("familiar", ("dune", "hail-mary"), PRIMARY, 1),
        ("script", terrain.TEST_MAPS, (6,), 2),
    ):
        for _ in range(repeats):
            for room in maps:
                for side in opponents:
                    enemy = "baseline" if split == "script" else _brutal(side)
                    for swap in (False, True):
                        yield dict(
                            map=room,
                            enemy=enemy,
                            enemy_side=side,
                            seed=seed,
                            swap=swap,
                            split=split,
                        )
                    seed += 1


def tally(records, scheduled):
    scores = [
        r["score"]
        for r in records
        if not r.get("fault") and r.get("score") in (0, 0.5, 1)
    ]
    return dict(
        wins=scores.count(1),
        draws=scores.count(0.5),
        losses=scores.count(0),
        completed=len(scores),
        scheduled=scheduled,
    )


def _valid(row):
    return (
        row.get("verified") is True
        and not row.get("fault")
        and row.get("score") in (0, 0.5, 1)
        and (row["split"] == "script" or row.get("nativeBrutalVerified") is True)
    )


def report(plan, results):
    return {
        role: {
            split: tally(
                (r for r in results.get(role, []) if r["split"] == split and _valid(r)),
                sum(g["split"] == split for g in plan),
            )
            for split in SPLITS
        }
        for role in ROLES
    }


def _key(row):
    return row["seed"], row["swap"]


def promotion(plan, results):
    """Use verified wins only. Bootstrap the paired change, preserving mirrored starts."""
    if len(plan) != 72:
        return False, "Incomplete 72-game comparison plan", {}
    event = (min(g["seed"] for g in plan) - 600_000_000) // 1000
    if not 0 <= event < 100_000:
        return False, "Invalid comparison seed block", {}
    expected = {_key(g): g for g in comparison(event)}
    values = []
    for name, rows in [
        ("plan", plan),
        *((role, results.get(role, [])) for role in ROLES),
    ]:
        indexed = {_key(r): r for r in rows}
        if len(rows) != len(expected) or indexed.keys() != expected.keys():
            return False, f"Incomplete or duplicate fixtures in {name}", {}
        for key, game in expected.items():
            row = indexed[key]
            if any(row.get(k) != v for k, v in game.items()):
                return False, f"Fixture mismatch in {name}", {}
            if name != "plan" and not _valid(row):
                return False, f"Invalid or unverified result in {name}", {}
        if name != "plan":
            values.append(indexed)

    current, new = values
    gain = {
        key: int(new[key]["score"] == 1) - int(current[key]["score"] == 1)
        for key in expected
    }

    def delta(split, **where):
        return sum(
            gain[key]
            for key, g in expected.items()
            if g["split"] == split and all(g[k] == v for k, v in where.items())
        )

    intervals = {}
    for split in SPLITS:
        means = tuple(
            (gain[seed, False] + gain[seed, True]) / 2
            for (seed, swap), g in expected.items()
            if not swap and g["split"] == split
        )
        intervals[split] = _bootstrap(means)
    checks = (
        (delta("ice") >= 3, "Fewer than three extra Ice wins"),
        (
            all(delta("ice", swap=s) > 0 for s in (False, True)),
            "Ice needs improvement at both starts",
        ),
        (
            sum(delta("ice", enemy_side=s) > 0 for s in PRIMARY) >= 2,
            "Ice needs gains against two factions",
        ),
        (delta("transfer") >= -1, "Transfer results dropped by more than one win"),
        (
            all(delta("transfer", map=m) >= -1 for m in terrain.TRANSFER_MAPS),
            "Transfer map regression",
        ),
        (delta("familiar") >= -1, "Familiar maps dropped by more than one win"),
    )
    for passed, message in checks:
        if not passed:
            return False, message, intervals
    return True, "Ice gains and all generalization checks passed", intervals
