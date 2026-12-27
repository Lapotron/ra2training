"""Read-only replay admission for field_trials. A trial actor is never run."""

from functools import lru_cache
import json
from pathlib import Path
import re

import arena
import field_trials as trial
from duel import digest


PANEL = r"(practice|screen|confirm)-(0|[1-9][0-9]?)-([a-z0-9-]{1,32})"
KEY = rf"{PANEL}_(83[012][0-9]{{6}}-[01])"
REPLAY = "match/replays/round-1.json"
ARTIFACTS = ("receipt.json", REPLAY, "duel.json", "match/results.jsonl", "match/manifest.json",
             "match/engine/round-1.json", "verify.log", "choice.txt", "steps.dat")
INVALID = (ValueError, KeyError, TypeError, IndexError, OSError, RuntimeError, AttributeError)


def _path(path):
    # No directory junction, reparse point or symlink may redirect evidence.
    if path.resolve(strict=True) != path:
        raise ValueError("Unexpected field replay path")
    return path


def _inputs(plan):
    # Never hash paths taken from an untrusted files dictionary. Reconstruct
    # the allowlist used by local runs before consulting the actor metadata.
    actor, book = Path(plan["actor"]), Path(plan["book"])
    if actor != arena.RUNTIME / "frontier.exe" and not (
        actor.parent.parent == arena.RUNTIME / "campaign-io"
        and re.fullmatch("[0-9a-f]{10}", actor.parent.name)
        and actor.name == "frontier-io.exe"
    ):
        raise ValueError("Unknown trial actor")
    if book != trial.BOOK and not (
        book.parent == arena.RUNTIME and re.fullmatch(r"field-[a-z0-9-]{1,48}\.book", book.name)
    ):
        raise ValueError("Unknown opening book")
    return (actor, book, trial.MODEL, arena.HOST, arena.RUNNER,
            arena.RUNNER.with_suffix(".dll"), arena.RUNTIME / "archives.json")


def _plan(root, panel, event):
    plan = trial.load(_path(root / "plan.json"))
    games = trial.schedule(event, panel)
    if plan["event"] != event or plan["panel"] != panel or plan["games"] != games:
        raise ValueError("Wrong field schedule")
    if plan["files"] != {str(path): digest(_path(path)) for path in _inputs(plan)}:
        raise ValueError("Trial build changed")
    summary = None
    if (root / "summary.json").exists():
        summary = trial.load(_path(root / "summary.json"))
        if summary["plan"] != digest(root / "plan.json") or len(summary["games"]) != len(games):
            raise ValueError("Inconsistent field summary")
    return plan, summary


def _admit(folder, plan, summary, index):
    game = plan["games"][index]
    if folder.name != trial.label(game):
        raise ValueError("Wrong fixture ID")
    for name in ARTIFACTS:
        _path(folder / name)
    row = trial.load(folder / "receipt.json")
    if (row["verified"] is not True or row.get("fault") or row["score"] not in (0, 0.5, 1)
            or (summary is not None and summary["games"][index] != row)):
        raise ValueError("Invalid field receipt")
    trial.validate(folder, row, plan, game)
    raw = arena._results(folder)
    manifest = trial.load(folder / "match/manifest.json")
    lines = [line for line in (folder / "verify.log").read_text(encoding="utf-8").splitlines()
             if line.startswith("verified ")]
    expected = dict(status=raw["status"], winners=[raw["winner"]] if raw["winner"] else [],
                    rulesHash=manifest["roundHashes"]["1"]["rulesHash"], mapSha256=manifest["mapSha256"])
    if (raw["winner"] not in (None, "p1", "p2") or raw.get("winners")
            or (raw["winner"] is None) != (raw["status"] == "timeout")
            or raw["bots"] != {"p1": "Iraq", "p2": "native-brutal"}
            or raw["timingMode"] != "lockstep" or raw["nativeBrutalVerified"] is not True
            or len(lines) != 2 or not lines[0].startswith("verified stock ")
            or json.loads(lines[0].removeprefix("verified stock ")) != expected
            or not re.fullmatch(r"verified hashes=[0-9]+ final_tick=[0-9]+ hash=[a-f0-9]{16}", lines[1])):
        raise ValueError("Inconsistent verified result")
    return row


def recorded(key):
    """No display cache at launch. Only the validated match folder leaves this module."""
    match = re.fullmatch(KEY, key)
    if not match:
        raise ValueError("Invalid field replay ID")
    panel, event, _, fixture = match.groups()
    root = trial.ROOT / key.split("_")[0]
    plan, summary = _plan(root, panel, int(event))
    for index, game in enumerate(plan["games"]):
        if trial.label(game) == fixture:
            folder = root / fixture
            _admit(folder, plan, summary, index)
            return folder
    raise ValueError("Unscheduled field fixture")


def _stamp(path):
    stat = path.stat()
    return stat.st_mtime_ns, stat.st_size


@lru_cache(maxsize=128)
def _cached_plan(root, panel, event, version):
    return _plan(root, panel, event)


@lru_cache(maxsize=2048)
def _listing(root, panel, event, name, version, index, stamps, tech):
    plan, summary = _cached_plan(root, panel, event, version)
    game = plan["games"][index]
    folder = root / trial.label(game)
    row = _admit(folder, plan, summary, index)
    return dict(id=root.name + "_" + folder.name, source="field-trials", role=name,
                panel=panel, event=event, frame_limit=trial._limit(plan),
                map=game["map"], enemy="brutal-" + trial.NATIONS[game["side"]],
                seed=game["seed"], swap=game["swap"], score=row["score"], frames_played=row["frames"],
                waypoint=arena.MAPS[game["map"]][1][int(game["swap"])], recorded_at=stamps[1][0] / 1e9,
                tech=tech(folder, dict(row, p1_seat="p1", seed=game["seed"])))


def games(tech):
    """Only requested by the A/B tab. Ignore incomplete and changed artifacts."""
    rows = []
    for root in trial.ROOT.glob("*"):
        found = re.fullmatch(PANEL, root.name)
        if not found:
            continue
        panel, event, name = found.groups()
        try:
            inputs = _inputs(trial.load(_path(root / "plan.json")))
            summary = root / "summary.json"
            version = (_stamp(root / "plan.json"), _stamp(summary) if summary.exists() else None,
                       *(_stamp(_path(p)) for p in inputs))
            plan, _ = _cached_plan(root, panel, int(event), version)
        except INVALID:
            continue
        for i, game in enumerate(plan["games"]):
            folder = root / trial.label(game)
            try:
                stamps = tuple(_stamp(folder / f) for f in ARTIFACTS)
                rows.append(_listing(root, panel, int(event), name, version, i, stamps, tech))
            except INVALID:
                continue
    return sorted(rows, key=lambda row: row["recorded_at"], reverse=True)
