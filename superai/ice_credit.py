"""Training-only feedback for long games using the actor's own recorded features."""

import numpy as np

import adapt


def enable_early_waves():
    """Extend the long-distance pool once, before any worker threads start."""
    # Keep all existing posterior counts. Each new arm starts with the same
    # prior as every non-parent opening. Digits set miners, attack size, mode.
    additions = ("R230", "R240", "R330", "R341", "R431", "R443", "R532")
    adapt.LONG = tuple(dict.fromkeys((*adapt.LONG, *additions)))


def shape(row, episode, gamma):
    if row["kind"] != "brutal" or row["context"] < 3:
        return
    x = episode["x"]
    # Match agent/features.hpp. All fields are owned units. Useful progress is
    # capped so stockpiling tanks or refineries cannot create unbounded rewards.
    miners = np.clip(x[:, 8] / 0.4, 0, 1)
    factory = np.clip(x[:, 14] / 0.33, 0, 1)
    armor = np.clip(x[:, 13] / 0.8, 0, 1)
    power = (x[:, 2] >= x[:, 3]).astype(np.float32)
    strength = 0.35 * miners + 0.15 * factory * power + 0.5 * armor
    # Potential differences telescope, with zero initial and terminal potential.
    # This preserves the exact discounted outcome from the first decision.
    potential = strength * 0.18
    potential[0] = 0
    episode["reward"][:-1] += gamma * potential[1:]
    episode["reward"] -= potential

    # Compare progress at fixed early/midgame times only. A loss before the
    # measurement counts as zero. Never invent a win or give credit for stalling.
    frames = x[:, 0] * 30000
    values = [strength[i] if i < len(x) else 0 for i in np.searchsorted(frames, (4800, 8000, 12000))]
    row["army_progress"] = float(np.mean(values))


def update_openings(state, rows):
    # Small tie-breaker on losses only. Official scores and PPO rewards are separate.
    for row in rows:
        if row["score"] == 0 and "army_progress" in row:
            value = row["army_progress"]
            if not 0 <= value <= 1 or row["context"] < 3 or row["kind"] != "brutal":
                raise ValueError("Invalid opening feedback")
            state["counts"][row["context"]][row["opening"]][1] += value * 0.08
