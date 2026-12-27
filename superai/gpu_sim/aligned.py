"""Transfer experiment for the two tactical heads. No archive access at runtime.

Calibration uses only standard Ice training trajectories in campaign v13–24.
Distances use each initial controlled MCV's displacement from rally. Counts use
own features at the first two-tank decision and the _template sampling points
with at least two tanks. Nearby infantry (within 18 cells of our spawn) are a
proxy for support troops. The archived features cannot distinguish every scout.
"""

import numpy as np
import torch

from .bindings import SLOTS, WORDS
from .scenarios import CELL, HP, ORE, SIDE_WORDS


def policy_inputs(x):
    """Normalized features available to warp_plan.hpp, without modifying the input."""
    if x.shape[-1] != 32:
        raise ValueError("Expected 32 policy features")
    visible = x.clone()
    visible[..., 7] = 0
    visible[..., 25:27] = 0
    return visible


def action_mask(mask):
    """The mechanized field budget never queues an E2. Keep existing legality."""
    if mask.shape[-2:] != (4, 5):
        raise ValueError("Expected four padded action heads")
    legal = mask.clone()
    legal[..., 0, 3] = 0
    return legal


def _draw(key, salt, size):
    # No generator state or batch dependence. The initiative bit flips when
    # sides swap. Ignore that bit and identify each physical base by position.
    x = key + np.uint32(salt)
    x = (x ^ (x >> 16)) * np.uint32(0x7FEB352D)
    x = (x ^ (x >> 15)) * np.uint32(0x846CA68B)
    return ((x ^ (x >> 16)) % size).astype(np.int32)


def _roster(units, home, delta, forward, seed):
    """Adjust fresh scenario armies, keeping their armor family and readiness."""
    n = len(units)
    kinds = units[..., 0]
    original = (kinds == 1).sum(1)
    strength = ((kinds >= 2) & (kinds <= 6)).sum(1)
    if (
        np.any((original < 1) | (original > 4))
        or np.any((strength < 2) | (strength > 6))
        or not np.all(kinds[:, :3] == [9, 8, 7])
    ):
        raise ValueError("Expected fresh scenario rosters")
    key = (
        (seed.astype(np.uint32) >> 1)
        ^ (home[:, 0].astype(np.uint32) << 16)
        ^ home[:, 1].astype(np.uint32)
    )
    # Preserve low versus high miner starts. In 256 eligible window samples
    # 36 had <=3 miners, 134 had four, 36 had five and 50 had >=6.
    q = _draw(key, 11, 100)
    trucks = np.select(
        [original == 1, original == 2, original == 3],
        [2 + (q >= 50), 3 + (q >= 40), 4],
        default=4 + (q >= 34) + (q >= 63),
    )
    # Source scenarios generate 2–6 fighters, approximately the observed
    # armor count distribution. Restore support separately instead of
    # replacing tanks with cheap infantry in two-unit openings.
    tanks = strength
    early = _draw(key, 23, 96)
    later = _draw(key, 41, 142)
    # 75/96 first two-tank windows had no nearby infantry, one had one,
    # and 20 had two. 55/142 larger formations had none and 48 had >=3.
    men = np.where(
        tanks == 2,
        np.searchsorted([75, 76], early, side="right"),
        np.searchsorted([55, 87, 94], later, side="right"),
    )
    men = np.minimum(men, SLOTS - 3 - trucks - tanks)
    index = np.arange(n)
    lateral = np.stack((-forward[:, 1], forward[:, 0]), axis=1)
    shift = home + delta
    units[:, :3, 2:4] += delta[:, None]
    # Copy before rebuilding the population. The source always places
    # trucks first. Leave the resource reservation and cooldown fields clear.
    old = units.copy()
    units[:, 3:] = 0
    units[:, 3:, 6] = -1
    for i in range(6):
        use = trucks > i
        truck = units[:, 3 + i]
        truck[use, 0] = 1
        truck[use, 1] = HP[1]
        truck[use, 2:4] = np.rint(
            shift[use] + CELL * (-3 * forward[use] + (i - 2.5) * 1.4 * lateral[use])
        )
        keep = original > i
        truck[keep] = old[keep, 3 + i]
        truck[keep, 2:4] += delta[keep]
    # Keep the generated front contact near the middle of the lane. Home
    # defenders follow the base. Apply one shift to the whole formation.
    center = old[index, 3 + original, 2:4]
    main = ((center - home) * forward).sum(1) > 10 * CELL
    army_delta = np.where(main[:, None], 0, delta)
    for i in range(6):
        use = index[tanks > i]
        row = old[use, 3 + original[use] + i].copy()
        foot = row[:, 0] == 3
        row[foot, 0] = 2
        row[foot, 1] = np.rint(row[foot, 1] * (HP[2] / HP[3]))
        row[:, 2:4] += army_delta[use]
        units[use, 3 + trucks[use] + i] = row
    for i in range(3):
        use = index[men > i]
        slot = 3 + trucks[use] + tanks[use] + i
        units[use, slot, 0] = 3
        units[use, slot, 1] = HP[3]
        units[use, slot, 2:4] = np.rint(
            shift[use] + CELL * (6 * forward[use] + (i - 1) * 2 * lateral[use])
        )


def worlds(source):
    """Copy a fresh scenarios.batch(), preserving seed, fog, layout and swap symmetry."""
    if (
        source.device.type != "cpu"
        or source.dtype != torch.int32
        or source.ndim != 2
        or source.shape[1] != WORDS
        or not 1 <= len(source) <= 65536
    ):
        raise ValueError("Expected a batch of host int32 worlds")
    out = source.clone(memory_format=torch.contiguous_format)
    w = out.numpy()
    if w[:, :2].any():
        raise ValueError("Cannot transform an in-progress skirmish")
    sides = w[:, 4:ORE].reshape(-1, 2, SIDE_WORDS)
    units = sides[:, :, 16:].reshape(-1, 2, SLOTS, 8)
    ore = w[:, ORE:-1].reshape(-1, 2, 6, 4)
    home = sides[:, :, 8:10].copy()
    axis = home[:, 1] - home[:, 0]
    length = np.linalg.norm(axis, axis=1)
    if (length < CELL).any():
        raise ValueError("Expected separated bases")
    forward = axis / length[:, None]
    # 48 spawns at (-61,-18), 48 at (46,-24) relative to rally. A 107-cell
    # separation vs ~46 in the randomized train bank. Preserve lane diversity.
    shift = np.rint(forward * (31 * CELL)).astype(np.int32)
    delta = np.stack((-shift, shift), axis=1)
    # learn.swapped flips player blocks but leaves the ore bank in physical
    # order. Associate each six-patch cluster with its nearest home jointly.
    centers = ore[..., :2].mean(2)
    cutoff = ((centers[:, 1] - centers[:, 0]) * axis).sum(1)
    reversed_order = (cutoff < 0) | (
        (cutoff == 0) & ((axis[:, 0] < 0) | ((axis[:, 0] == 0) & (axis[:, 1] < 0)))
    )
    ore[..., :2] += np.where(reversed_order[:, None, None], delta[:, ::-1], delta)[
        :, :, None
    ]
    for i in (0, 1):
        _roster(units[:, i], home[:, i], delta[:, i], forward * (1 - 2 * i), w[:, 2])
    # Translate the entire scene if a widened start reaches a map edge.
    # Never clip individual patches, which would change the mining routes.
    live = units[..., 0] != 0
    positions = units[..., 2:4]
    points = np.concatenate(
        (
            ore[..., :2],
            np.where(live[..., None], positions, (home + delta)[:, :, None]),
        ),
        axis=2,
    )
    lo, hi = points.min((1, 2)), points.max((1, 2))
    if ((hi - lo) > 240 * CELL).any():
        raise ValueError("Extended start exceeds the simulator map")
    fix = np.maximum(-lo, 0) + np.minimum(240 * CELL - hi, 0)
    ore[..., :2] += fix[:, None, None]
    positions += fix[:, None, None] * live[..., None]
    sides[:, :, 8:10] = home + delta + fix[:, None]
    sides[:, :, 10:12] = sides[:, ::-1, 8:10].copy()
    return out
