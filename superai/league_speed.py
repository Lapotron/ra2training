"""Read-only timing audit of an existing league_pilot + league_check folder.

On Windows, verify.log is created immediately before the stock verifier process
tree starts. Its final write marks the end of its output. These timestamps are
estimates. Do not point this tool at copied runs with new creation times.
"""

import argparse
import hashlib
import json
import re
import sys
from collections import defaultdict
from pathlib import Path
from statistics import median

BASE = Path(__file__).resolve().parent / "runs" / "league-pilot"
EVIDENCE = (
    "duel.json",
    "match/results.jsonl",
    "match/manifest.json",
    "match/engine/round-1.json",
    "match/replays/round-1.json",
    "verify.log",
)


def load(path):
    return json.loads(path.read_bytes())


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def birth(path):
    stat = path.stat()
    if hasattr(stat, "st_birthtime_ns"):
        return stat.st_birthtime_ns
    if sys.platform == "win32":
        return stat.st_ctime_ns
    raise ValueError("This filesystem does not report file creation times")


def check(ok, context):
    if not ok:
        raise ValueError(f"Cannot establish timings for {context}")


def host_profile(path):
    (line,) = (s for s in path.read_text(encoding="utf-8").splitlines() if s.startswith("veraPipeline "))
    return {key: float(value) for key, value in re.findall(r"(\w+)=([0-9.]+)", line)}


def timed_row(folder, expected, game, phase):
    receipt = folder / "receipt.json"
    row = load(receipt)
    check(row == expected and row["game"] == game and row["verified"], receipt)
    checks = {name: sha(folder / name) for name in EVIDENCE}
    check(checks == row["evidence"] and row["trajectory"] == sha(folder / "steps.dat"), receipt)
    result = load(folder / "match/results.jsonl")
    manifest = load(folder / "match/manifest.json")
    log = folder / "verify.log"
    proof, hashes = (s for s in log.read_text().splitlines() if s.startswith("verified "))
    frames = int(row["frames_played"])
    check(
        result["gameTimeFrames"] == frames
        and result["stateHash"] == row["stateHash"]
        and result["seed"] == game["seed"]
        and result["status"] in ("finished", "timeout")
        and not result.get("faults")
        and not result.get("timingFault"),
        receipt,
    )
    winner = result.get("winner")
    target = dict(
        mapSha256=manifest["mapSha256"],
        rulesHash=manifest["roundHashes"]["1"]["rulesHash"],
        status=result["status"],
        winners=[winner] if winner else [],
    )
    # Stock terminal game frames add a final state. A capped replay ends at the frame count.
    count = frames + int(result["status"] == "finished")
    check(
        proof.startswith("verified stock ")
        and json.loads(proof.removeprefix("verified stock ")) == target
        and hashes == f"verified hashes={count} final_tick={frames} hash={row['stateHash']}",
        log,
    )
    host = host_profile(folder / "match/engine/round-1.stderr.log")
    pipe = load(folder / "match/pipeline-1.json")
    check(host["frames"] == frames and pipe["decisions"] == result["decisions"], folder)
    start = birth(folder / "duel.json")
    verifying = birth(log)
    end = log.stat().st_mtime_ns
    finished = receipt.stat().st_mtime_ns
    check(start <= verifying <= end <= finished and end > verifying, log)
    play = (verifying - start) / 1e9
    check(play >= host["wallMs"] / 1000 - 0.1, log)
    return dict(
        phase=phase,
        name=folder.name,
        kind=game["kind"],
        map=game["map"],
        frames=frames,
        status=result["status"],
        start=start / 1e9,
        verifying=verifying / 1e9,
        finish=finished / 1e9,
        play_s=play,
        verify_s=(end - verifying) / 1e9,
        receipt_s=(finished - end) / 1e9,
        total_s=(finished - start) / 1e9,
        host_s=host["wallMs"] / 1000,
        advance_s=host["advanceMs"] / 1000,
        view_s=host["viewMs"] / 1000,
        view_write_s=host["viewWriteMs"] / 1000,
        reply_wait_s=host["replyWaitMs"] / 1000,
        replay_io_s=(host["replayRecordMs"] + host["replayWriteMs"]) / 1000,
        host_setup_s=host["setupMs"] / 1000,
        decide_s=pipe["decideMs"] / 1000,
        filter_s=pipe["filterMs"] / 1000,
        encode_s=pipe["encodeMs"] / 1000,
        parse_s=pipe["parseMs"] / 1000,
        observations=sum(s["count"] for s in pipe["bySeat"].values()),
        observation_bytes=pipe["botObservationBytes"],
        view_bytes=pipe["viewBytes"],
        verifier_inputs=[checks[name] for name in EVIDENCE[1:]],
        trajectory=row["trajectory"],
    )


def summarize(rows):
    sums = {k: sum(r[k] for r in rows) for k in rows[0] if k.endswith("_s")}
    start = min(r["start"] for r in rows)
    finish = max(r["finish"] for r in rows)
    latest_play = max(r["verifying"] for r in rows)
    span = finish - start
    obs = sum(r["observations"] for r in rows)
    size = sum(r["observation_bytes"] for r in rows)
    frames = sum(r["frames"] for r in rows)
    peak = max(sum(r["start"] <= job["start"] < r["finish"] for r in rows) for job in rows)
    last = max(rows, key=lambda r: r["finish"])
    return dict(
        games=len(rows),
        frames=frames,
        timeouts=sum(r["status"] == "timeout" for r in rows),
        span_s=span,
        peak_jobs=peak,
        mean_jobs=sums["total_s"] / span,
        tail_after_play_s=finish - latest_play,
        last_finish=last["name"],
        worker_seconds=sums,
        verify_share=sums["verify_s"] / sums["total_s"],
        median_verify_s=median(r["verify_s"] for r in rows),
        frames_per_wall_s=frames / span,
        observations=obs,
        observation_bytes=size,
        mean_payload_bytes=size / obs,
        view_bytes=sum(r["view_bytes"] for r in rows),
    )


def audit(root):
    pilot, outcome = load(root / "plan.json"), load(root / "result.json")
    check(all(sha(root / path) == value for path, value in outcome["files"].items()), root)
    training = []
    for game, row in zip(pilot["games"], outcome["rows"], strict=True):
        folder = root / f"{game['index']:02d}-{game['seed']}"
        training.append(timed_row(folder, row, game, "pilot"))
    panel = root / "check"
    plan, outcome_check = load(panel / "plan.json"), load(panel / "results.json")
    evaluation, identical = [], []
    for i, (game, pair) in enumerate(zip(plan["games"], outcome_check["pairs"], strict=True)):
        a, b = [
            timed_row(panel / f"{role}-{i:02d}", pair[role], game, "check")
            for role in ("parent", "candidate")
        ]
        evaluation.extend((a, b))
        if a["verifier_inputs"] == b["verifier_inputs"]:
            identical.append(
                dict(
                    fixture=i,
                    map=game["map"],
                    frames=a["frames"],
                    same_trajectory=a["trajectory"] == b["trajectory"],
                )
            )
    all_rows = training + evaluation
    by_room = defaultdict(list)
    for r in evaluation:
        by_room[r["map"]].append(r)
    start = min(r["start"] for r in evaluation)
    timeline = [
        dict(
            name=r["name"],
            map=r["map"],
            frames=r["frames"],
            ready_s=r["start"] - start,
            play_s=r["play_s"],
            verify_s=r["verify_s"],
            done_s=r["finish"] - start,
        )
        for r in sorted(evaluation, key=lambda r: r["finish"])
    ]
    return dict(
        cohort=root.name,
        pilot=summarize(training),
        check=summarize(evaluation),
        overall=summarize(all_rows),
        pilot_recorded_s=outcome["run_s"],
        pilot_ppo_s=outcome["learn_s"],
        paired_identical=identical,
        check_timeline=timeline,
        check_rooms={room: summarize(rows) for room, rows in by_room.items()},
        notes=[
            "Timings are diagnostic. File creation and final-write times estimate verifier time. "
            "Moving archives or manually rerunning a verifier may invalidate timing.",
            "Worker-seconds overlap. Span includes idle gaps. Peak jobs counts this cohort only.",
            "Host wait includes Arena and actor work. Filter and encode overlap decide. "
            "These counters must not be added together.",
            "Identical pairs matched engine config, manifest, results, replay and stock verification bytes. "
            "This audit neither skips nor reruns verification.",
        ],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("label", nargs="?", default="r66-no-korea")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    if not re.fullmatch("[a-z0-9-]{1,48}", args.label):
        parser.error("Expected a league-pilot experiment label")
    report = audit(BASE / args.label)
    if args.json:
        print(json.dumps(report, indent=2, allow_nan=False))
        return
    print("phase    games   frames    span_s  play_worker_s  verify_worker_s  verify_pct  final_wait_s")
    for phase in ("pilot", "check", "overall"):
        s = report[phase]
        w = s["worker_seconds"]
        print(
            f"{phase:8} {s['games']:5} {s['frames']:8} {s['span_s']:9.1f} {w['play_s']:14.1f}"
            f" {w['verify_s']:16.1f} {s['verify_share'] * 100:11.1f} {s['tail_after_play_s']:13.1f}"
        )
    print(f"Pilot PPO {report['pilot_ppo_s']:.2f} s of {report['pilot_recorded_s']:.2f} s")
    print("Slowest checks", [(r["name"], round(r["done_s"], 1)) for r in report["check_timeline"][-3:]])
    print("Identical replay and proof pairs", [r["fixture"] for r in report["paired_identical"]])
    for note in report["notes"]:
        print(note)


if __name__ == "__main__":
    main()
