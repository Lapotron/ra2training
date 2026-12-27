"""Verified, restartable Arena fixtures. Only this process schedules pilot matches."""

import json
import re
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import arena
import benchmark
import sim_host
from match_slots import WORKERS, slot
from duel import RUNS, brief, digest, player, write

OUT = RUNS / "ice-v2"
ACTOR = arena.RUNTIME / "ice-v2.exe"


def load(path):
    return json.loads(path.read_text(encoding="utf8"))


def snapshot(exe, model):
    return dict(
        exe=str(exe),
        model=str(model),
        actor=digest(exe),
        sha256=digest(model),
        book=digest(model.with_suffix(".book")),
        name=model.stem,
    )


def frozen(ref):
    exe, model = Path(ref["exe"]), Path(ref["model"])
    if snapshot(exe, model) != ref:
        raise RuntimeError("Frozen player changed on disk")
    return dict(
        bot="Iraq",
        side=6,
        exe=exe,
        args=["--model", model, "--book", model.with_suffix(".book")],
    )


def opponent(g, previous):
    name = g["enemy"]
    if name == "frozen":
        return dict(frozen(previous), bot="Historic")
    if name == "native-medium":
        return player(name, g["enemy_side"])
    if name == "ares":
        ini = arena.RUNTIME / "ini"
        return dict(
            bot="ares",
            side=g["enemy_side"],
            exe=arena.ARENA / "runtime/ares/target/fast/ares-bot.exe",
            args=[
                "--rules",
                ini / "rulesmd.ini",
                "--art",
                ini / "artmd.ini",
                "--match-info",
            ],
        )
    return benchmark._opponent(g, 0, {})


def profile(folder):
    pipeline = load(folder / "match/pipeline-1.json")
    data = {
        k: pipeline[k]
        for k in ("encodeMs", "decideMs", "filterMs", "wallMs", "botObservationBytes")
    }
    line = (
        (folder / "match/engine/round-1.stderr.log")
        .read_text(encoding="utf8")
        .splitlines()[0]
    )
    data.update(
        {
            k: float(v)
            for k, v in re.findall(r"(advanceMs|viewMs|replyWaitMs)=([\d.]+)", line)
        }
    )
    log = folder / "timing.txt"
    if log.exists() and log.stat().st_size:
        last = log.read_text().splitlines()[-1].split()
        data.update(
            zip(
                ["ticks", "decisions", "jsonMs", "actorMs", "inferenceMs"],
                map(float, last),
            )
        )
    return data


def validate(folder, row, task):
    folder = Path(folder).resolve(strict=True)
    if Path(row["out"]).resolve(strict=True) != folder:
        raise ValueError("Rollout path differs from the verified match")
    if row["role"] != "trial" and folder.parent != (OUT / "games").resolve():
        raise ValueError("Pilot receipt points outside this campaign")
    if (
        any(row.get(k) != v for k, v in task.items())
        or not row["verified"]
        or row["fault"]
        or row["score"] not in (0, 0.5, 1)
        or row["evidence"] != benchmark._evidence(folder)
        or (row["enemy"].startswith("brutal-") and not row["nativeBrutalVerified"])
    ):
        raise ValueError(f"Invalid replay evidence in {folder}")
    raw = arena._results(folder)
    seat = row["p1_seat"]
    actual = 0.5 if not raw.get("winner") else float(raw["winner"] == seat)
    config = load(folder / "duel.json")
    if config.get("maxFrames") not in (arena.FRAME_LIMIT, arena.LEGACY_LIMIT):
        raise ValueError("Unexpected match cap")
    enemy = row["enemy"]
    bot = "native-brutal" if enemy.startswith("brutal-") else "Historic" if enemy == "frozen" else enemy
    expected, own_seat = arena._config(
        dict(bot="Iraq", side=6), dict(bot=bot, side=row["enemy_side"]),
        row["map"], row["seed"], row["swap"], config["maxFrames"],
    )
    lineup = expected["lineup"]
    capped = (raw["status"] == "timeout" and raw["reason"] == "maxFrames reached"
              and raw["gameTimeFrames"] == expected["maxFrames"] and not raw.get("winner"))
    if (
        any(config.get(k) != expected[k] for k in expected if k != "bots")
        or raw.get("faults") or raw.get("timingFault") or raw.get("winners")
        or raw.get("winner") not in (None, "p1", "p2")
        or raw["status"] != row["status"] or raw["reason"] != row["reason"]
        or (raw["status"] != "finished" and not capped)
        or raw["gameTimeFrames"] != row["frames_played"]
        or not 0 < raw["gameTimeFrames"] <= config["maxFrames"]
        or seat != own_seat
        or raw["bots"] != {f"p{i}": p["bot"] for i, p in enumerate(lineup, 1)}
        or raw["waypoints"] != {f"p{i}": p["waypoint"] for i, p in enumerate(lineup, 1)}
        or raw["seed"] != row["seed"]
        or raw["stateHash"] != row["stateHash"]
        or actual != row["score"]
        or (row["enemy"].startswith("brutal-") and not raw.get("nativeBrutalVerified"))
    ):
        raise ValueError("Inconsistent game receipt")
    if row["role"] in ("training", "demo") and not row.get("trajectory"):
        raise ValueError("Missing training trajectory")
    if row.get("trajectory") and digest((folder / "steps.dat").resolve(strict=True)) != row["trajectory"]:
        raise ValueError("Changed rollout")
    return row


def match(task, cancel):
    key = f"{task['role']}-{task['round']}-{task['seed']}-{int(task['swap'])}"
    receipt = OUT / "receipts" / f"{key}.json"
    if receipt.exists():
        tag = load(receipt)
        folder = OUT / "games" / tag["folder"]
        if digest(folder / "result.json") != tag["sha256"]:
            raise ValueError("Changed receipt")
        return validate(folder, load(folder / "result.json"), task)
    setting = sim_host.settings()
    with slot(cancel) as index:
        folder = OUT / "games" / f"{key}-{uuid.uuid4().hex[:8]}"
        folder.mkdir(parents=True)
        train = task["role"] in ("demo", "training")
        ref = task["policy"]
        if ref:
            bot = frozen(ref)
        else:
            bot = dict(bot="Iraq", side=6, exe=ACTOR, args=[])
        if task.get("decoder"):
            candidate = arena.RUNTIME / "ice-reuse.exe"
            if not train or digest(candidate) != task["decoder"]["sha256"]:
                raise ValueError("Training decoder differs from verified executable")
            bot["exe"] = candidate
        if train:
            book = folder / "sample.book"
            book.write_text(task["sample_book"], encoding="ascii")
            bot["args"] = [
                "--book",
                book,
                "--choice",
                folder / "choice.txt",
                "--profile",
                folder / "timing.txt",
                "--rollout",
                folder / "steps.dat",
            ]
            if ref:
                bot["args"] += [
                    "--model",
                    ref["model"],
                    "--sample",
                    "--seed",
                    str(task["seed"]),
                ]
        enemy = opponent(task, task.get("historical"))
        runner = sim_host.runner_for(setting, index, training=train)
        r = runner.run(
            folder,
            bot,
            enemy,
            task["map"],
            task["seed"],
            task["swap"],
            verify=True,
            profile=train,
            timeout=1800,
            cancel=cancel,
        )
        if r["fault"] or not r["verified"]:
            # arena.run normalizes OSError (including InterruptedError) into a fault.
            if cancel.is_set():
                write(folder / "cancelled.json", brief(r))
                raise InterruptedError("pilot boundary")
            write(folder / "failed.json", brief(r))
            raise RuntimeError(f"{folder.name} {r.get('error') or r['reason']}")
        row = dict(
            **task,
            **brief(r),
            fault=False,
            nativeBrutalVerified=r.get("nativeBrutalVerified", False),
            p1_seat=r["p1_seat"],
            evidence=benchmark._evidence(folder),
        )
        if setting:
            row["simulator"] = dict(
                sha256=digest(runner.HOST),
                verifier=setting["stock"],
                proof=setting["digest"],
                slot=index,
                cache=index % 2 if setting["affinity"] else None,
            )
        if train:
            context, token = (folder / "choice.txt").read_text().split()
            if (
                not 0 <= int(context) < 6
                or token != task["sample_book"].split()[2 + int(context)]
            ):
                raise ValueError("Actor did not use the sampled opening")
            row.update(
                context=int(context),
                opening=token,
                profile=profile(folder),
                trajectory=digest(folder / "steps.dat"),
            )
        validate(folder, row, task)
        write(folder / "result.json", row)
        write(receipt, dict(folder=folder.name, sha256=digest(folder / "result.json")))
        return row


def collect(tasks, publish, deadline=None):
    # Schedule physical long maps first, but present episodes to the learner in
    # deterministic plan order. Never train on the fastest subset of a batch.
    cancel = threading.Event()
    timer = None
    if deadline:
        timer = threading.Timer(max(0, deadline - time.time()), cancel.set)
        timer.daemon = True
        timer.start()

    from ice_schedule import priority

    rows = {}
    try:
        with ThreadPoolExecutor(WORKERS) as pool:
            futures = {
                pool.submit(match, task, cancel): i
                for i, task in sorted(enumerate(tasks), key=priority)
            }
            try:
                for f in as_completed(futures):
                    try:
                        rows[futures[f]] = f.result()
                    except InterruptedError:
                        if cancel.is_set():
                            break
                        raise
                    publish(list(rows.values()))
                    if (OUT / "STOP").exists() and tasks[0]["role"] not in (
                        "training",
                        "demo",
                    ):
                        cancel.set()
                        break
            except BaseException:
                cancel.set()
                raise
    finally:
        if timer:
            timer.cancel()
    return [rows[i] for i in sorted(rows)]
