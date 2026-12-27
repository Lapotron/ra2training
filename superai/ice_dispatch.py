"""Opt-in Ice queue ordering and an offline historical timing comparison.

Call order(out, version, jobs, workers) with the *frozen policy* version, i.e.
version + 1 is about to be collected. Only submission order changes. Drain
futures by original index as in train.new_batch. No actor or match is run here.

Read the commit journal and at most WINDOW training snapshots. For H rows in
that window and B pending jobs, grouping and sorting cost O(H + B log B)
after parsing the journal. Only one historical snapshot is held at a time.
The forward comparison assumes unchanged service times on 32 slots. It cannot
model load changes when an individual job moves to an earlier or later slot.
"""

import argparse
from collections import defaultdict
import heapq
import json
from pathlib import Path
import re

WINDOW = 12
PRIOR = 8
PANEL = 42
SLOTS = 32


def _read(path):
    return json.loads(path.read_bytes())


def _history(state, cutoff):
    if state["settings"]["side"] != 6 or not 1 <= cutoff <= state["version"]:
        raise ValueError("Expected a committed Iraq checkpoint")
    return {r["version"]: r for r in state["history"]
            if r["stage"] == "ppo" and r["version"] <= cutoff}


def _games(out, history, version, seed):
    """Bind the training snapshot to its commit, previous policy and seed block."""
    meta = history[version]
    parent = history[version - 1]["sha256"]
    batch = _read(out / f"v{version:04d}.json")
    games = batch["games"]
    if batch["metrics"] != meta or len(games) != meta["episodes"]:
        raise ValueError("Incomplete training batch")
    for i, row in enumerate(games):
        frames = row["frames_played"]
        limit = meta.get("frame_limit", 60000)
        if (row["policy"] != parent or row["kind"] != "brutal" or row["enemy"] != "native-brutal"
                or row["seed"] != seed + 100000 + meta["first_game_index"] + i
                or row.get("faults") or row.get("error") or not row["stateHash"]
                or type(row["enemy_side"]) is not int or not 0 <= row["enemy_side"] <= 9
                or type(row["swap"]) is not bool or type(row["verified"]) is not bool
                or type(frames) is not int or not 0 < frames <= limit
                or not (row["status"] == "finished" or row["status"] == "timeout" and frames == limit)):
            raise ValueError("Invalid historical training fixture")
    return games


def _faction(side):
    return 2 if side == 9 else int(side >= 5)


def _rank(out, history, version, seed, features):
    # Frames are independent of CPU contention and queue position. The training
    # runner also verifies shortened games. In calibration batches 55–67 those
    # games took a median 1.50x play time. Use integer half-frame work units.
    groups = defaultdict(lambda: [0, 0])
    nations = defaultdict(lambda: [0, 0])
    for v in range(version - WINDOW + 1, version + 1):
        for r in _games(out, history, v, seed):
            if r["map"] != "ice":
                continue
            side, swap = r["enemy_side"], r["swap"]
            work = r["frames_played"] * (3 if r["verified"] else 2)
            for bucket in (groups[_faction(side), swap], nations[side, swap]):
                bucket[0] += work
                bucket[1] += 1

    def prediction(pair):
        side, swap = pair
        total, count = groups[_faction(side), swap]
        if count < PRIOR:
            raise ValueError("Insufficient faction and start history")
        work, n = nations[pair]
        return (work + PRIOR * total / count) / (n + PRIOR)

    scores = {pair: prediction(pair) for pair in set(features)}
    return sorted(range(len(features)), key=lambda i: -scores[features[i]])


def order(out, version, jobs, workers):
    """Return original indices. Missing or incompatible history retains the current dispatch."""
    baseline = list(range(len(jobs)))
    if len(jobs) != PANEL or type(workers) is not int or not 1 < workers <= SLOTS or version < WINDOW + 1:
        return baseline
    if any(job[3] != "ice" for job in jobs):
        return sorted(baseline, key=lambda i: jobs[i][3] not in ("ice", "ice-north"))
    try:
        out = Path(out)
        state = _read(out / "state.json")
        if state["version"] != version:
            return baseline
        history = _history(state, version)
        policy = history[version]["sha256"]
        if policy != state["sha256"]:
            return baseline
        features = []
        last = history[version]
        first = state["settings"]["seed"] + 100000 + last["first_game_index"] + last["episodes"]
        for i, job in enumerate(jobs):
            if (job[6] != "brutal" or job[7] != policy or job[2]["bot"] != "native-brutal"
                    or job[1]["side"] != 6 or type(job[5]) is not bool or job[4] != first + i
                    or type(job[2]["side"]) is not int or not 0 <= job[2]["side"] <= 9):
                return baseline
            features.append((job[2]["side"], job[5]))
        return _rank(out, history, version, state["settings"]["seed"], features)
    except (OSError, ValueError, KeyError, IndexError, TypeError):
        return baseline


def _span(times, indices):
    available = [0.0] * SLOTS
    for i in indices:
        heapq.heapreplace(available, available[0] + times[i])
    return max(available)


def _service(out, version, i, row):
    # Evaluation only. wall_s stops before the separate Short Game replay check.
    if not row["verified"]:
        return row["wall_s"]
    folder = Path(row["out"])
    if (folder.parent != out / "games" or not re.fullmatch(rf"{version:04d}-{i:02d}-[a-f0-9]{{6}}", folder.name)
            or folder.resolve(strict=True) != folder):
        raise ValueError("Unexpected archived path")
    end = folder / "result.json"
    if _read(end)["stateHash"] != row["stateHash"]:
        raise ValueError("Result mismatch")
    elapsed = (end.stat().st_mtime_ns - (folder / "duel.json").stat().st_mtime_ns) / 1e9
    if not row["wall_s"] - 1 <= elapsed <= 4 * row["wall_s"] + 1:
        raise ValueError("Timestamps unavailable for replay verification estimate")
    return max(elapsed, row["wall_s"])


def compare(out):
    """Walk forward over committed standard-Ice batches. No current batch labels in _rank."""
    out = Path(out).resolve()
    state = _read(out / "state.json")
    seed = state["settings"]["seed"]
    for v in range(state["ice_only"]["version"], state["version"] + 1):
        full = _history(state, v)
        if full[v]["episodes"] != PANEL or full[v]["workers"] != SLOTS:
            continue
        rows = _games(out, full, v, seed)
        if any(r["map"] != "ice" for r in rows):
            raise ValueError("Not a standard Ice training panel")
        queue = _rank(out, _history(state, v - 1), v - 1, seed,
                      [(r["enemy_side"], r["swap"]) for r in rows])
        report = dict(version=v, collect_s=full[v]["collect_s"])
        for label, times in (
            ("play_s", [r["wall_s"] for r in rows]),
            ("including_checks_s", [_service(out, v, i, r) for i, r in enumerate(rows)]),
            ("frames", [r["frames_played"] for r in rows]),
        ):
            report[label] = dict(original=_span(times, range(PANEL)), proposed=_span(times, queue),
                                 lower_bound=max(max(times), sum(times) / SLOTS))
        yield report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path, nargs="?", default=Path(__file__).parent / "runs/campaign")
    print(json.dumps(list(compare(parser.parse_args().out)), indent=2))
