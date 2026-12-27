"""Translate replay IDs from the fixed local schedules, never user paths."""

import json
import re


def source(key):
    if not re.fullmatch(r"\d{9,10}-[01]", key, re.ASCII):
        raise ValueError("Invalid record ID")
    seed = int(key[:-2])
    if 700_000_000 <= seed < 800_000_000:
        return "development"
    if 1_001_000_000 <= seed < 1_900_000_000:
        return "challenge"
    return "transfer" if seed >= 1_000_000_000 else "qualification"


def folder(runs, key):
    kind = source(key)
    seed = int(key[:-2])
    if kind == "development":
        return runs / "campaign" / kind / f"v{(seed - 700_000_000) // 100:04}"
    if kind == "challenge":
        return runs / "campaign" / "tests" / f"event-{(seed - 1_000_000_000) // 10000}"
    return runs / kind


def records(out):
    dev = out.parent.name == "development"
    for path in sorted((out if dev else out / "records").glob("*-[01].json")):
        row = json.loads(path.read_text(encoding="utf-8"))
        if not row["verified"] or (dev and not row["nativeBrutalVerified"]) or row.get("fault"):
            continue
        if dev:
            game = row["game"]
            enemy = {0: "america", 6: "iraq", 9: "yuri"}[game["side"]]
            row.update(game, id=path.stem, enemy="brutal-" + enemy)
        if row["id"] != path.stem or f"{row['seed']}-{int(row['swap'])}" != path.stem:
            raise ValueError("Replay ID mismatch")
        yield row
