"""Batched, approximate two-sided skirmish starts on CPU.

The train bank uses only standard Ice campaign decisions from updates 13–24.
The ice bank reserves standard Ice 25–30. The test bank takes the north
Ice starts and distant Deadman's Ridge starts from rounds 13–30.
These splits are held apart for this simulator. All of these are *training*
matches for the original campaign. No qualification, development or field
trial games are loaded. The synthetic split is for archive-free tests only.

Only the controlled player's initial position, credits, miner and armor
counts, tech and coarse visible ore pixels enter a template. Use the own
spawn-to-rally vector to orient a compressed, symmetric combat lane. The
second army is generated independently on the reflected end. Mining patches
are rescaled from surveyed pixels. Their content, depletion, gems, all
opposition, individual units and placements are randomized. No map collision,
hidden deposits, enemy state, scores or later events are supplied as features.
The result is a randomized practice problem.
"""

import json
from collections import Counter
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

from .bindings import HERE, ROOT, SLOTS, TYPES, WORDS

SPLITS = ("train", "ice", "test", "synthetic")
CAMPAIGN = ROOT / "runs" / "campaign"
CELL = 256
SIDE_WORDS = 16 + SLOTS * 8
ORE = 4 + 2 * SIDE_WORDS
_rules = json.loads((HERE / "oracle.json").read_bytes())["units"]
HP = np.array([0] + [_rules[t]["hp"] for t in TYPES[1:]], dtype=np.int32)


def _unit(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True).clip(min=1e-6)


def _template(x, rally):
    # agent/features.hpp: x[32:40] is the first friendly entity. The two
    # offset channels normalize the MCV's initial cell by the public rally.
    if x[0, 32] != 1 or x[0, 0] != 0:
        raise ValueError("Expected the initial own MCV")
    offset = np.rint(x[0, 33:35] * rally)
    if np.linalg.norm(offset) <= 38:
        return
    spawn = rally + offset
    for i in (40, 56, 72, 88, 104, 120, 136):
        if i >= len(x):
            break
        row = x[i]
        if row[14] < 0.25 or row[8] < 0.05:
            continue
        # Surveyed resource plane only. Its intensity uses a saturating sum,
        # so it cannot tell us exact reserves or whether a cell contains gems.
        y, z = np.nonzero(row[2592:3616].reshape(32, 32))
        points = (np.column_stack((z, y)) + 0.5) * rally / 16 - spawn
        dist = np.linalg.norm(points, axis=-1)
        order = np.argsort(dist, kind="stable")
        close = order[(dist[order] > 0.25) & (dist[order] <= 32)]
        if len(close) < 6:
            continue
        yield np.concatenate(
            (
                rally,
                offset,
                [5000 * row[1], 10 * row[8], 10 * row[13], row[15]],
                points[close[:6]].ravel(),
            )
        )


@lru_cache(maxsize=4)
def _bank(split):
    if split not in SPLITS:
        raise ValueError("Unknown skirmish split")
    if split == "synthetic":
        return np.array(
            [
                [
                    100,
                    100,
                    -52,
                    11,
                    1200,
                    3,
                    4,
                    0,
                    -4,
                    2,
                    -4,
                    8,
                    -6,
                    -3,
                    -10,
                    4,
                    2,
                    12,
                    -8,
                    15,
                ]
            ],
            dtype=float,
        ), ()
    from duel import read_steps

    templates, sources = [], []
    versions = {"train": range(13, 25), "ice": range(25, 31), "test": range(13, 31)}
    maps = ("ice-north", "ridge") if split == "test" else ("ice",)
    for version in versions[split]:
        archive = json.loads((CAMPAIGN / f"v{version:04d}.json").read_bytes())
        if archive["metrics"]["version"] != version or len(archive["games"]) != 14:
            raise ValueError("Incomplete campaign checkpoint")
        for game in archive["games"]:
            if game["map"] not in maps:
                continue
            path = Path(game["out"]).resolve(strict=True)
            if path.parent != CAMPAIGN / "games" or not path.name.startswith(
                f"{version:04d}-"
            ):
                raise ValueError("Not a campaign training trajectory")
            receipt = json.loads((path / "result.json").read_bytes())
            if any(
                receipt[k] != game[k]
                for k in ("seed", "stateHash", "map", "swap", "policy")
            ):
                raise ValueError("Training game provenance mismatch")
            rally = np.asarray(
                json.loads((path / "duel.json").read_bytes())["rally"], dtype=float
            )
            # Only x is used. A neutral placeholder prevents passing outcomes.
            x = read_steps(path / "steps.dat", 0.5)["x"]
            rows = list(_template(x, rally))
            if rows:
                templates.extend(rows)
                sources.append((game["map"], game["seed"]))
    if not templates or len(set(sources)) != len(sources):
        raise ValueError("Empty or duplicated scenario source bank")
    return np.asarray(templates), tuple(sources)


def provenance(split):
    """Small read-only receipt. Map names and game seeds never enter the world."""
    rows, games = _bank(split)
    return dict(
        split=split,
        templates=len(rows),
        games=len(games),
        maps=dict(Counter(m for m, _ in games)),
        seeds=sorted(k for _, k in games),
    )


def batch(n: int, seed: int, split: str = "train", frames: int = 4096):
    """Return fresh, contiguous CPU int32 worlds ready for Simulator.step."""
    if type(n) is not int or not 1 <= n <= 65536:
        raise ValueError("Use 1..65536 worlds")
    if type(seed) is not int or seed < 0:
        raise ValueError("Expected a nonnegative integer seed")
    if type(frames) is not int or frames % 16 or not 16 <= frames <= 1_000_000:
        raise ValueError("Expected a positive multiple of 16 up to one million frames")
    bank, _ = _bank(split)
    rng = np.random.default_rng([seed, SPLITS.index(split)])
    src = bank[rng.integers(len(bank), size=n)]
    w = np.zeros((n, WORDS), dtype=np.int32)
    w[:, 2] = rng.integers(1, 2**31, n)
    w[:, 3] = frames
    sides = w[:, 4:ORE].reshape(n, 2, SIDE_WORDS)
    patches = w[:, ORE:-1].reshape(n, 2, 6, 4)
    center = (src[:, :2] + rng.uniform(-5, 5, (n, 2))).clip(58, 171)
    offset = src[:, 2:4]
    # Keep opposite starts and vary the axis slightly between rollouts.
    direction = _unit(-offset + rng.normal(0, 4, (n, 2)))
    gap = (np.linalg.norm(offset, axis=1) * rng.uniform(0.45, 1.14, n)).clip(22, 60)
    near = rng.random(n) < 0.5
    unit_num = np.arange(SLOTS)[None, :]
    raw = src[:, 8:].reshape(n, 6, 2)
    for seat in (0, 1):
        side = sides[:, seat]
        forward = direction * (1 - 2 * seat)
        lateral = forward[:, ::-1] * [-1, 1]
        half = forward * (gap[:, None] / 2)
        home = center - half
        side[:, 8:10] = np.rint(home * CELL)
        side[:, 10:12] = np.rint((center + half) * CELL)
        side[:, 0] = np.where(
            rng.random(n) < 0.5,
            rng.integers(0, 4801, n),
            (src[:, 4] + rng.normal(0, 350, n)).clip(0, 6000),
        )
        tech = (rng.random(n) < 0.24) | (src[:, 7] > 0.5)
        w[:, -1] |= tech.astype(np.int32) << seat
        miners = (np.rint(src[:, 5]).astype(int) + rng.integers(-2, 2, n)).clip(1, 4)
        army = (np.rint(src[:, 6]).astype(int) + rng.integers(-1, 4, n)).clip(2, 6)
        units = side[:, 16:].reshape(n, SLOTS, 8)
        units[:, :, 6] = -1
        units[:, :3, 0] = [9, 8, 7]
        units[:, 0, 2:4] = side[:, 8:10]
        units[:, 1, 2:4] = np.rint((home + forward * 4) * CELL)
        units[:, 2, 2:4] = np.rint((home - forward * 4) * CELL)
        trucks = (unit_num >= 3) & (unit_num < 3 + miners[:, None])
        troops = (unit_num >= 3 + miners[:, None]) & (
            unit_num < (3 + miners + army)[:, None]
        )
        units[:, :, 0][trucks] = 1
        tank = rng.choice([2, 4, 5], (n, 1), p=[0.64, 0.18, 0.18])
        roll = rng.random((n, SLOTS))
        types = np.where(
            roll < 0.23, 3, np.where((roll > 0.85) & tech[:, None], 6, tank)
        )
        units[:, :, 0][troops] = types[troops]
        units[:, :, 1] = np.rint(
            HP[units[:, :, 0]] * rng.uniform(0.58, 1.0, (n, SLOTS))
        )
        lead = np.where(near, gap / 2 - rng.uniform(2, 5, n), rng.uniform(4, 7, n))
        depth = np.where(trucks, -3.0, lead[:, None]) + rng.uniform(
            -1.6, 1.6, (n, SLOTS)
        )
        lane = rng.uniform(-4, 4, (n, SLOTS))
        pos = (
            home[:, None]
            + depth[:, :, None] * forward[:, None]
            + lane[:, :, None] * lateral[:, None]
        )
        units[:, :, 2:4][troops | trucks] = np.rint(pos[troops | trucks] * CELL)

        # Four local positive deposits per seat. Two outlying markers can be
        # depleted and cannot be mined until visible. The model uses bales.
        ore = patches[:, seat]
        vectors = _unit(raw * (1 - 2 * seat) + rng.normal(0, 0.45, raw.shape))
        radii = np.linalg.norm(raw, axis=-1) * rng.uniform(0.65, 1.15, (n, 6))
        radii[:, :4] = radii[:, :4].clip(4, 11.5)
        radii[:, 4:] = radii[:, 4:].clip(12.5, 18)
        ore[:, :, :2] = np.rint((home[:, None] + vectors * radii[:, :, None]) * CELL)
        ore[:, :, 2] = rng.integers(5, 151, size=(n, 6))
        ore[:, 4:, 2] *= rng.random((n, 2)) >= 0.32
        ore[:, :, 3] = rng.random((n, 6)) < 0.2
    return torch.from_numpy(w)
