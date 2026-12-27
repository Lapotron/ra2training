"""Isolated 42-game Iraq training schedule. This module never starts a game or writes files.

Preview the first update with python -m practice_league --round 0 --requests.
Use --exclude-korea to rotate only America and Britain on the Allied side.
Run python -m unittest test_practice_league to check the schedule and Arena requests.

For a pilot, call terrain_pool.register() once before starting workers. For each g in
schedule(round_no), call players(g, out, model=model, book=book, actor=actor, history=past).
The returned pair works with match_slots.run(out, p1, p2, g["map"], g["seed"], g["swap"]).
Use one fresh out per index. Freeze and pin all inputs before collecting the whole batch.
Keep g["kind"] for scoring and apply the native Brutal proof check only to the Brutal
subset. Never feed mixed outcomes into the campaign's Brutal-only opening posterior.
"""

import argparse
from collections import Counter
import json
from pathlib import Path
import re

import arena
from duel import RUNS, digest, player
import terrain_pool


SEED_BASE = 440_000_000
OTHER = tuple(m for m in terrain_pool.TRAIN_MAPS if m not in ("ice", "ice-north"))
COUNTRIES = ((0, 1, 4), (6, 8, 7), (9,))
NATIVE = ("easy", "medium", "brutal")
# Each entry below supplies three mirrored pairs. Another trio is always
# Brutal on standard Ice. The three local opponent groups remain constant.
LEVELS = (
    ("easy", "medium", "medium"),
    ("brutal", "medium", "medium"),
    ("brutal", "brutal", "medium"),
    ("brutal", "brutal", "brutal"),
)
LOCAL = ("script", "self", "past")


def schedule(round_no, *, exclude_korea=False, seed_base=SEED_BASE):
    """Return 21 mirrored scenario pairs. Round 0 is the first training update."""
    if type(round_no) is not int or round_no < 0 or type(seed_base) is not int:
        raise ValueError("Expected a nonnegative round and an integer scenario seed")
    first = seed_base + 100 * round_no
    if not 1 <= first <= 2_147_483_647 - 20:
        raise ValueError("Scenario seeds outside Arena's range")
    levels = LEVELS[min(round_no, len(LEVELS) - 1)]
    games = []
    for lane in range(7):
        for faction, countries in enumerate(COUNTRIES):
            # One pair per faction per lane. Each faction sees all seven
            # groups, with one local opponent on standard Ice each update.
            k = (faction + round_no) % 3
            local = LOCAL[round_no % 3:] + LOCAL[:round_no % 3]
            rest = (levels[(k+2) % 3], local[(k+1) % 3], local[(k+2) % 3])
            roles = ("brutal", levels[k], levels[(k+1) % 3], local[k]) + rest[k:] + rest[:k]
            kind = roles[lane]
            if exclude_korea and faction == 0:
                countries = (0, 4)
            side = countries[(lane + round_no) % len(countries)]
            if kind == "self" and faction == 1:
                side = 6  # Include a true Iraq mirror.
            if lane < 4:
                name = "ice"
            elif lane == 4:
                name = "ice-north"
            else:
                name = OTHER[((lane-5)*3 + faction + round_no) % len(OTHER)]
            pair = lane * 3 + faction
            for swap in (False, True):
                g = dict(round=round_no, index=len(games), map=name, side=side,
                         seed=first+pair, swap=swap, kind=kind)
                if kind == "script":
                    g["style"] = (faction + round_no) % 3
                games.append(g)
    return games


def _checkpoint(model, book):
    model, book = Path(model).resolve(strict=True), Path(book).resolve(strict=True)
    with model.open("rb") as f:
        if f.read(8) != b"RA2GRU01" or model.stat().st_size != 1_308_700:
            raise ValueError("Expected a complete V1 .bin export")
    data = book.read_text(encoding="utf-8").split()
    if (len(data) < 2 or len(data) != {"RA2OPEN1": 4, "RA2OPEN2": 8}.get(data[0])
            or not 1 <= int(data[1]) <= 512
            or any(not re.fullmatch(r"R[0-9]{3}|B?[DEC]{1,63}|[DEC]{64}", s) for s in data[2:])):
        raise ValueError("Invalid V1 opening book")
    return model, book


def _actor(actor):
    path = Path(actor).resolve(strict=True)
    if not path.is_file():
        raise ValueError("Expected a local V1 actor executable")
    return str(path)


def _past(model, history):
    current = Path(model).resolve(strict=True)
    paths = [Path(p).resolve(strict=True) for p in history]
    if not paths or current in paths or len(set(paths)) != len(paths):
        raise ValueError("Supply distinct prior V1 checkpoints")
    for p in paths:
        if (p.parent == current.parent and re.fullmatch(r"v[0-9]+", current.stem)
                and re.fullmatch(r"v[0-9]+", p.stem) and int(p.stem[1:]) >= int(current.stem[1:])):
            raise ValueError("Historical checkpoint must precede the current version")
    return paths


def opponent(game, *, model, book, actor, history):
    """Build a standard duel.player with no learner logging or rollout flags."""
    kind, side = game["kind"], game["side"]
    if (game["map"] not in terrain_pool.TRAIN_MAPS or side not in terrain_pool.TRAIN_SIDES
            or side in (2, 3, 5)):
        raise ValueError("Not a training fixture")
    if kind in NATIVE:
        return player("native-" + kind, side)
    if kind == "script":
        style = game["style"]
        if type(style) is not int or style not in range(3):
            raise ValueError("Invalid script style")
        p = player(style, side, name=f"Script{style}")
    elif kind in ("self", "past"):
        if kind == "past":
            old = _past(model, history)
            faction = next(i for i, pool in enumerate(COUNTRIES) if side in pool)
            model = old[(game["round"] + faction) % len(old)]
            book = model.with_suffix(".book")
        model, book = _checkpoint(model, book)
        # Current-policy mirrors sample independently. Historical opponents
        # replay their own greedy policy with their original opening book.
        seed = (game["seed"] + 50_001) % 2_147_483_647 + 1 if kind == "self" else None
        p = player(model, side, name="Mirror" if kind == "self" else "History", seed=seed)
        p["args"] += ["--book", str(book)]
    else:
        raise ValueError("Unknown training opponent")
    p["exe"] = _actor(actor)
    return p


def players(game, out, *, model, book, actor, history, report_choice=False):
    """Return (sampled Iraq learner, opponent). Only the learner records decisions."""
    model, book = _checkpoint(model, book)
    out = Path(out).resolve()
    learner = player(model, 6, name="Learner", seed=game["seed"], rollout=out / "steps.dat")
    learner["exe"] = _actor(actor)
    learner["args"] += ["--book", str(book)]
    if report_choice:
        learner["args"] += ["--choice", str(out / "choice.txt")]
    return learner, opponent(game, model=model, book=book, actor=actor, history=history)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    campaign = RUNS / "campaign"
    parser.add_argument("--round", type=int, default=0)
    parser.add_argument("--seed-base", type=int, default=SEED_BASE)
    parser.add_argument("--exclude-korea", action="store_true")
    parser.add_argument("--requests", action="store_true", help="Include resolved Arena player arguments")
    parser.add_argument("--actor", type=Path, default=arena.RUNTIME / "frontier.exe")
    parser.add_argument("--model", type=Path, default=campaign / "v0063.bin")
    parser.add_argument("--book", type=Path, help="Defaults to the model's adjacent .book")
    parser.add_argument("--history", nargs="+", type=Path,
                        default=[campaign / "v0024.bin", campaign / "v0051.bin"])
    args = parser.parse_args()
    games = schedule(args.round, exclude_korea=args.exclude_korea, seed_base=args.seed_base)
    plan = dict(round=args.round, training_only=True, games=games,
                opponents=Counter(g["kind"] for g in games), maps=Counter(g["map"] for g in games))
    if args.requests:
        model, book = _checkpoint(args.model, args.book or args.model.with_suffix(".book"))
        old = _past(model, args.history)
        inputs = [Path(_actor(args.actor)), model, book]
        for path in old:
            inputs.extend(_checkpoint(path, path.with_suffix(".book")))
        plan["sha256"] = {str(p): digest(p) for p in inputs}
        terrain_pool.register()
        for g in games:
            out = RUNS / "practice-league" / f"r{args.round:04}-{g['index']:02}"
            p1, p2 = players(g, out, model=model, book=book, actor=args.actor, history=old)
            _, seat = arena._config(p1, p2, g["map"], g["seed"], g["swap"], 60000)
            g.update(learner=p1, opponent=p2, learner_seat=seat)
    print(json.dumps(plan, indent=2))


if __name__ == "__main__":
    main()
