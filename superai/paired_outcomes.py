"""Offline paired production study on verified, single-intervention Ice games.

The collector checks the shared replay prefix and executed orders before it
sets verified=True. This module checks the resulting evidence table. Only
the terminal game score is a training target. Horizon changes are descriptive
and restricted to pairs still observable in both games at the same time.
"""
from collections import Counter, defaultdict
from statistics import mean

import numpy as np


HORIZON = 3072
FIELDS = ("credits", "free", "miners", "tanks", "factories", "refs", "radar",
          "lab", "enemy_air", "enemy_foot", "enemy_armor", "ally_aa",
          "tracks", "armor_hp", "track_hp")
# Scale and clip using fixed game units, never statistics of the held-out games.
SCALES = dict(free=4000, miners=4, tanks=6, enemy_air=1, enemy_foot=6,
              enemy_armor=4, ally_aa=1)
RIDGE = 1.
MIN_SEEDS = 3
MARGIN = .05


def _snapshot(view):
    if not isinstance(view, dict) or any(
            type(view.get(key)) is not int or (view[key] < 0 and key not in ("credits", "free"))
            for key in ("frame", *FIELDS)):
        raise ValueError("Expected integer observations and nonnegative unit counts")


def _validate(pairs):
    seen = set()
    for p in pairs:
        if (not isinstance(p, dict) or p.get("verified") is not True
                or type(p.get("seed")) is not int or p["seed"] <= 0
                or type(p.get("side")) is not int or type(p.get("swap")) is not bool):
            raise ValueError("Unverified or incomplete production pair")
        key = p["seed"], p["side"], p["swap"]
        if key in seen:
            raise ValueError("Duplicate production fixture")
        seen.add(key)
        _snapshot(p.get("before"))
        start = p["before"]["frame"]
        for arm in ("armor", "support"):
            game = p.get(arm)
            if (not isinstance(game, dict) or type(game.get("score")) not in (int, float)
                    or game["score"] not in (0., .5, 1.)
                    or type(game.get("frames")) is not int or not start < game["frames"] <= 60000
                    or (game["score"] == .5 and game["frames"] != 60000)):
                raise ValueError("Missing or invalid game result")
            if game.get("horizon") is not None:
                _snapshot(game["horizon"])
                t = game["horizon"]["frame"]
                if t != start + HORIZON or t > game["frames"]:
                    raise ValueError("Mismatched or post-game observation")


def _wdl(scores):
    return [scores.count(i) for i in (1., .5, 0.)]


def _gain(p):
    return p["support"]["score"] - p["armor"]["score"]


def _summary(pairs):
    complete = [p for p in pairs if all(p[a].get("horizon") is not None
                                        for a in ("armor", "support"))]
    changes = {}
    if complete:
        for field in FIELDS:
            a, b = (mean(p[arm]["horizon"][field] - p["before"][field] for p in complete)
                    for arm in ("armor", "support"))
            changes[field] = dict(armor=a, support=b, support_minus_armor=b-a)
        # One Flak Track can directly replace a tank order. Count both together
        # to avoid attributing the substitution itself to vehicle losses.
        changes["vehicles"] = {k: changes["tanks"][k] + changes["tracks"][k]
                               for k in changes["tanks"]}
    gain = [_gain(p) for p in pairs]
    return dict(pairs=len(pairs), seeds=len({p["seed"] for p in pairs}),
                informative_seeds=len({p["seed"] for p in pairs if _gain(p)}),
                armor_wdl=_wdl([p["armor"]["score"] for p in pairs]),
                support_wdl=_wdl([p["support"]["score"] for p in pairs]),
                support_better=sum(g>0 for g in gain), support_worse=sum(g<0 for g in gain),
                tied=gain.count(0), mean_support_minus_armor=mean(gain) if gain else None,
                horizon=dict(offset=HORIZON, matched=len(complete), missing=len(pairs)-len(complete),
                             mean_changes=changes))


def _x(view):
    return np.clip([1., *(view[k]/limit for k, limit in SCALES.items())], -1., 1.)


def _fit(train):
    # One unit of weight per seed, split across its starts and opponents.
    # Sufficient statistics also let us omit each seed without rereading games.
    groups = defaultdict(list)
    for p in train:
        groups[p["seed"]].append(p)
    pieces = []
    for group in groups.values():
        x = np.array([_x(p["before"]) for p in group])
        y = np.array([_gain(p) for p in group])
        pieces.append((x.T @ x / len(x), x.T @ y / len(x)))
    gram = RIDGE * np.eye(1+len(SCALES)) + sum(m for m, _ in pieces)
    rhs = sum(v for _, v in pieces)
    return np.array([np.linalg.solve(gram, rhs),
                     *(np.linalg.solve(gram-m, rhs-v) for m, v in pieces)])


def _recommend(weights, view):
    if weights is None:
        return dict(choice="abstain", reason="too_few_informative_seeds")
    estimates = weights @ _x(view)
    # A sensitivity test to single-seed dependence, not a confidence interval.
    low, high = float(estimates.min()), float(estimates.max())
    choice = "support" if low > MARGIN else "armor" if high < -MARGIN else "abstain"
    return dict(choice=choice, reason="unstable_or_small_gain" if choice=="abstain" else "stable_gain",
                estimated_gain=float(estimates[0]), sensitivity_range=[low, high])


def analyze(pairs, holdout_seeds):
    """Keep both starts and every opponent for a seed in the same split.

    An empty split can occur when no alternative order was executable. The
    fallback always selects armor. The reported policy score uses an observed
    arm per held-out pair, so it only evaluates that one production choice.
    """
    pairs = list(pairs)
    holdout = set(holdout_seeds)
    if not holdout or any(type(s) is not int or s<=0 for s in holdout):
        raise ValueError("Specify reserved positive seeds")
    _validate(pairs)
    train = [p for p in pairs if p["seed"] not in holdout]
    test = [p for p in pairs if p["seed"] in holdout]
    training = _summary(train)
    weights = _fit(train) if training["informative_seeds"] >= MIN_SEEDS else None
    model = dict(target="support_score_minus_armor_score", ridge=RIDGE, margin=MARGIN,
                 min_informative_seeds=MIN_SEEDS, scales=dict(SCALES),
                 features=["bias", *SCALES], weights=None if weights is None else weights[0].tolist())
    predictions = []
    for p in test:
        row = _recommend(weights, p["before"])
        action = "support" if row["choice"]=="support" else "armor"
        predictions.append(dict(row, seed=p["seed"], side=p["side"], swap=p["swap"],
                                frame=p["before"]["frame"], action=action, score=p[action]["score"]))
    scores = [r["score"] for r in predictions]
    choices = Counter(r["choice"] for r in predictions)
    policy = dict(fallback="armor", abstained=choices["abstain"], armor=choices["armor"],
                  support=choices["support"], wdl=_wdl(scores), mean_score=mean(scores) if scores else None)
    for arm in ("armor","support"):
        policy["mean_gain_vs_"+arm] = (mean(s-p[arm]["score"] for s,p in zip(scores,test,strict=True))
                                       if scores else None)
    return dict(automatic_promotion=False, holdout_seeds=sorted(holdout),
                total=_summary(pairs), train=training, held_out=_summary(test),
                model=model, policy=policy, predictions=predictions)
