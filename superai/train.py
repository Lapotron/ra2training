"""Synchronous imitation learning and self-play in the public RA Arena interface."""

import argparse
from contextlib import nullcontext
from functools import partial
import os
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import random
import shutil
import subprocess
import threading
import time
import uuid

import numpy as np
import psutil
import torch

import adapt
import arena
import decision_credit
import match_slots
import pause_control
import ice_focus
import ice_only
import ice_credit
import terrain_pool
from duel import SIDES, player, brief, write, read_steps, digest
from learner import GAMMA, action_stats
from v1_cuda import Learner


class Monitor:
    def __init__(self):
        self.stop = threading.Event()
        self.paused = threading.Event()
        self.samples = []

    def poll(self):
        psutil.cpu_percent()
        while not self.stop.wait(2):
            if self.paused.is_set():
                continue
            sample = {"cpu": psutil.cpu_percent(), "free_gib": psutil.virtual_memory().available / 2**30}
            if torch.cuda.is_available():
                try:
                    result = subprocess.check_output(
                        [
                            "nvidia-smi",
                            "--query-gpu=utilization.gpu,memory.used",
                            "--format=csv,noheader,nounits",
                            "-i",
                            "0",
                        ],
                        creationflags=subprocess.CREATE_NO_WINDOW,
                        timeout=3,
                        text=True,
                    )
                    sample["gpu"], sample["vram_mib"] = map(int, result.strip().split(","))
                except (OSError, subprocess.SubprocessError, ValueError):
                    pass
            self.samples.append(sample)


def rollout_check(net, ep):
    # A stale export, reset hidden state or inconsistent mask silently biases PPO.
    with torch.no_grad():
        x, mask, a = [torch.as_tensor(ep[k], device=net.device).unsqueeze(0) for k in ("x", "mask", "a")]
        logits, value, _ = net.model(x)
        logp, _ = action_stats(logits, mask, a)
        for k, data in (("logp", logp), ("value", value)):
            if not np.allclose(data[0].cpu().numpy(), ep[k], atol=0.002, rtol=0.0005):
                raise RuntimeError(f"Behavior policy {k} mismatch. Refusing stale data.")


def policy_path(out, version):
    return out / f"v{version:04d}.bin"


def opponent(out, version, index, side, seed, exploit=None, specialists=()):
    rng = random.Random(seed)
    if exploit:
        return player(exploit, side, name="Target"), "exploit"
    # Stratified in consecutive blocks of ten, shuffled within each block.
    kinds = ["self"] * 3 + ["past"] * 3 + ["teacher"] * 2 + ["native"] * 2
    random.Random(index // 10 + 1305).shuffle(kinds)
    kind = kinds[index % 10]
    if kind == "past" and version == 0:
        kind = rng.choices(["self", "teacher", "native"], [3, 2, 2])[0]
    if kind == "native":
        return player(rng.choice(["native-medium", "native-brutal"]), rng.choice(SIDES)), kind
    if kind == "teacher":
        if specialists and rng.random() < 0.5:
            return player(rng.choice(specialists), side, name="Specialist"), "specialist"
        return player(rng.randrange(3), side, name="Script"), kind
    other = version if kind == "self" else rng.randrange(version)
    return player(policy_path(out, other), side, name=f"Policy{other}", seed=seed + 50001), kind


def play_one(job):
    out, p, enemy, map_name, seed, swap, kind, policy_id, deadline = job
    remaining = deadline - time.monotonic()
    if remaining < 2:
        return None
    run = p.get("match_runner", match_slots.run)
    if p.get("transport"):
        import zone_trial
        run = zone_trial.run
    r = run(out, p, enemy, map_name, seed, swap, profile=True, timeout=remaining)
    reader = p.get("reader")
    sales = out / "sales.txt"
    resignation = None
    if reader and not r["fault"]:
        actor_sha = json.loads((out / "match/manifest.json").read_bytes())["bots"]["Learner"]["sha256"]
        if actor_sha != reader["sha"] or digest(p["exe"]) != actor_sha:
            raise RuntimeError("Training actor changed during play")
        if p.get("resignation"):
            import last_stand
            resignation = last_stand.event(out)
            if resignation:
                last_stand.check_loss(out, r, resignation)
        if not r.get("verified") and (sales.exists() or resignation or
                                      (p.get("verify_outcomes") and r["score"] >= .5)):
            # Count the engine's actual result only. Check each shortened
            # trajectory with the canonical verifier before passing it to PPO.
            with match_slots.slot():
                left = deadline - time.monotonic()
                if left < 2:
                    return None
                if not arena.verify_replay(out, timeout=left):
                    if time.monotonic() >= deadline - 1:
                        return None
                    raise RuntimeError(f"Training replay verification failed in {out}")
            r["verified"] = True
    row = dict(
        brief(r),
        kind=kind,
        enemy=enemy["bot"],
        enemy_side=enemy["side"],
        map=map_name,
        seed=seed,
        swap=swap,
        policy=policy_id,
        frame_limit=arena.FRAME_LIMIT,
    )
    if "verify_s" in r:
        row["verify_s"] = r["verify_s"]
        row["verification_engine"] = r.get("verification_engine", {"mode": "stock"})
    if not r["fault"] and (out / "sample.book").exists():
        row.update(adapt.selected(out, enemy["side"]))
    if reader:
        row["reader"] = reader
        row["sale_attempts"] = sales.read_text().splitlines() if sales.exists() else []
        if p.get("transport"):
            row["transport"] = p["transport"]
        if p.get("resignation"):
            row["resignation_controller"] = p["resignation"]
            row["resignation"] = resignation
    ep = None
    if not r["fault"] and p.get("record_episode"):
        ep = read_steps(out / "steps.dat", r["score"])
        p["record_episode"](out, row, ep)
    write(out / "result.json", row)
    print(
        f"{out.name} {kind} {map_name} {enemy['bot']} {r['score']} "
        f"{r['frames_played']} frames in {r['wall_s']:.1f}s",
        flush=True,
    )
    if r["fault"] or (kind == "brutal" and not r.get("nativeBrutalVerified")):
        if time.monotonic() >= deadline - 1:
            return None
        raise RuntimeError(row)
    if ep is None:
        ep = read_steps(out / "steps.dat", r["score"])
    return row, ep


def batch_span(args, state, version):
    """Use the committed game count, including after changing pool size or resuming."""
    if version < 0:
        return 0, args.demos
    if not args.ice_focus:
        return version * args.batch, args.batch
    count = sum(r["episodes"] for r in state["history"] if r["stage"] == "ppo")
    if count < state["ice_focus"]["start"] or count % args.batch:
        raise ValueError("Incomplete Ice curriculum block in training history")
    return count, args.batch * args.ice_blocks


def plan_batch(args, state, version, deadline, *, game_root=None):
    """Prepare all fixtures. A calibration run redirects only the game outputs."""
    if game_root is None:
        game_root = args.out / "games"
    teacher = version < 0
    fixed = getattr(args, "fixed", None)
    reader = None
    transport = None
    resignation = None
    if fixed:
        reader = fixed.reader
    elif not teacher and args.ice_focus and args.evolve and args.curriculum and args.side == 6:
        import short_game_trial
        import zone_trial
        reader = short_game_trial.active(args.out, args.actor)
        transport = zone_trial.active(reader)
        if transport:
            import last_stand
            resignation = last_stand.active(transport)
    jobs = []
    first, size = batch_span(args, state, version)
    for i in range(size):
        index = first + i
        seed = args.seed + index + (0 if teacher else 100000)
        out = game_root / f"{version + 1:04d}-{i:02d}-{uuid.uuid4().hex[:6]}"
        script = i % 3
        map_name, swap = ("dune", "ice")[index % 2], bool((index // 2) % 2)
        if not teacher and args.curriculum:
            if "ice_only" in state:
                map_name, side, swap, seed = ice_only.fixture(state["ice_only"], index)
            elif args.ice_focus:
                map_name, side, swap = ice_focus.assignment(index - state["ice_focus"]["start"])
            else:
                map_name, side, swap = terrain_pool.assignment(index)
            enemy = player("native-brutal", side)
            kind = "brutal"
            policy, policy_id = policy_path(args.out, version), state["sha256"]
        elif teacher:
            # Vary starts and opponents across each set of three teachers.
            enemy = player(
                "native-medium" if i // 3 % 2 == 0 else "native-brutal", SIDES[(i + i // 3) % 3]
            )
            kind, policy, policy_id = f"demo{script}", script, f"script{script}"
        else:
            enemy, kind = opponent(
                args.out, version, index, args.side, seed, args.exploit, args.specialist
            )
            policy, policy_id = policy_path(args.out, version), state["sha256"]
        p = player(
            policy, args.side, name="Learner", seed=None if teacher else seed, rollout=out / "steps.dat"
        )
        if args.book:
            p["exe"] = args.actor
            book = args.book
            if args.evolve:
                out.mkdir(parents=True)
                book = out / "sample.book"
                if fixed:
                    fixed.prepare(p, book, seed)
                else:
                    adapt.export(state["openings"], book, seed + 17543)
                p["args"].extend(["--choice", str(out / "choice.txt")])
            p["args"].extend(["--book", str(book)])
            if reader:
                p["exe"] = Path(reader["actor"])
                p["reader"] = reader
                if transport:
                    p["transport"] = transport
                if resignation:
                    p["resignation"] = resignation
                p["args"].extend(["--short-game", str(out / "sales.txt")])
        if fixed and hasattr(fixed, "selfplay_opponent"):
            if teacher or not args.ice_only or not args.evolve or not args.curriculum:
                raise ValueError("Self-play requires the pinned Ice player")
            enemy, seed, swap = fixed.selfplay_opponent(p, out, state, version, index)
            # The live host and independent evaluation always stay stock.
            verifier = getattr(args, "replay_verifier", None)
            if verifier is not None:
                p["match_runner"] = partial(p["match_runner"], replay_verifier=verifier)
            kind = "selfplay"
        jobs.append(
            (
                out,
                p,
                enemy,
                map_name,
                seed,
                swap,
                kind,
                policy_id,
                deadline,
            )
        )
    return jobs


def new_batch(args, state, version, deadline):
    jobs = plan_batch(args, state, version, deadline)
    if coordinator := getattr(args,"coordinator",None):
        return coordinator.collect(args,version,jobs,deadline)
    size = len(jobs)
    teacher = version < 0
    fixed = getattr(args, "fixed", None)
    # Ice matches are usually longest. Dispatch them first, then restore the
    # curriculum order so thread completion order cannot affect PPO or the book.
    order = list(range(size))
    if args.ice_focus and size > args.batch and not teacher:
        order.sort(key=lambda i: jobs[i][3] not in ("ice", "ice-north"))
    if fixed and hasattr(fixed, "dispatch"):
        order = fixed.dispatch(jobs)
        if sorted(order) != list(range(size)):
            raise ValueError("Dispatch must preserve every planned game exactly once")
    with ThreadPoolExecutor(args.workers) as pool:
        pending = {i: pool.submit(play_one, jobs[i]) for i in order}
        return [item for i in range(size) if (item := pending[i].result()) is not None]


# These two sealed trainers changed only their 50k startup guard to 60k.
# Keep validating the exact old and new code, actor, assets and all other settings.
_LIMIT_UPGRADES = {
    "9876c15b29c21e8022811edefe6b321f65d0c4f07ec7ef9665393751fc537b02":
        "a91fcf7871c1dadc00a89b14f1568c2dfd839be905e27764c4cfade542f8ae90",
    "5e23899c292caf5d98b7f1aa2088883e53a756811a5ccb6cba827ce1814eb657":
        "96169e18c92f4818908c0c9f87fcde4bc38902053dffaa6669242257132131fa",
}


def resume_compatible(saved, current):
    if saved == current:
        return True
    if (saved.get("frame_limit") != arena.LEGACY_LIMIT or saved.get("selfplay") is not True
            or current.get("frame_limit") != arena.FRAME_LIMIT):
        return False
    expected = dict(saved, frame_limit=arena.FRAME_LIMIT)
    for key in ("trainer_sha", "verifier_sha"):
        if expected.get(key) in _LIMIT_UPGRADES:
            expected[key] = _LIMIT_UPGRADES[expected[key]]
    return expected == current


def train(args):
    start = time.monotonic()
    deadline = start + args.minutes * 60
    out = args.out.resolve()
    args.out = out
    out.mkdir(parents=True, exist_ok=args.resume)
    torch.set_num_threads(2)
    fixed = getattr(args, "fixed", None)
    net = (fixed.learner if fixed else Learner)(args.device, args.seed, accelerated=not args.streaming)
    settings = dict(
        side=args.side,
        seed=args.seed,
        batch=args.batch,
        player=digest(args.actor if args.book else arena.PLAYER),
        host=digest(arena.HOST),
        archive_hash=digest(arena.RUNTIME / "archives.json"),
    )
    if args.curriculum:
        terrain_pool.register()
        settings["curriculum"] = digest(terrain_pool.__file__)
    if fixed:
        settings.update(fixed.settings())
    if args.book:
        settings["book"] = digest(args.book)
    if args.evolve:
        settings["evolve"] = digest(adapt.__file__)
    if args.exploit:
        settings["target"] = digest(args.exploit)
    if args.specialist:
        settings["specialists"] = [digest(p) for p in args.specialist]
    journal = out / "state.json"
    if args.resume:
        state = json.loads(journal.read_text())
        if not resume_compatible(state["settings"], settings):
            raise ValueError("Run parameters, player, host or assets changed. Start a new run.")
        # This is persisted only when a completed round commits the journal.
        state["settings"] = settings
        version = state["version"]
        if digest(policy_path(out, version)) != state["sha256"]:
            raise ValueError("Changed actor export")
        checkpoint = out / f"v{version:04d}.pt"
        if args.evolve and (
            digest(checkpoint) != state["checkpoint_sha256"]
            or digest(checkpoint.with_suffix(".book")) != state["book_sha256"]
        ):
            raise ValueError("Changed checkpoint or opening book")
        net.load(checkpoint)
    else:
        version = -1
        state = dict(settings=settings, history=[])
        if args.init:
            version = 0
            if fixed:
                net.warm_start(args.init)
            else:
                net.load(args.init)
            path = policy_path(out, version)
            net.save(path.with_suffix(".pt"))
            net.export(path)
            state.update(version=0, sha256=digest(path), initial_checkpoint=digest(args.init))
            if args.evolve:
                if fixed:
                    fixed.copy_book(path.with_suffix(".book"))
                else:
                    state["openings"] = adapt.init(args.book)
                    adapt.export(state["openings"], path.with_suffix(".book"))
                state.update(
                    book_sha256=digest(path.with_suffix(".book")),
                    checkpoint_sha256=digest(path.with_suffix(".pt")),
                )
            write(journal, state)
    if args.ice_focus:
        mode = state.setdefault(
            "ice_focus", dict(start=version * args.batch, sha256=digest(ice_focus.__file__))
        )
        if mode["sha256"] != digest(ice_focus.__file__):
            raise ValueError("Ice schedule changed")
        feedback = mode.setdefault(
            "feedback", dict(version=version + 1, sha256=digest(ice_credit.__file__))
        )
        if feedback["sha256"] != digest(ice_credit.__file__):
            raise ValueError("Training feedback changed")
        ice_credit.enable_early_waves()
    elif "ice_focus" in state:
        raise ValueError("Resume this training run with --ice-focus")
    if args.ice_only:
        state["ice_only"] = ice_only.plan(state)
    elif "ice_only" in state:
        raise ValueError("Resume this training run with --ice-only")
    if fixed and hasattr(fixed, "league_plan"):
        league_plan = fixed.league_plan(state)
        if state.setdefault("country_league", league_plan) != league_plan:
            raise ValueError("Country league schedule changed")
    elif "country_league" in state:
        raise ValueError("Resume the country league using paired_session.py")
    print("Device", net.device, "workers", args.workers, "initial version", version, flush=True)
    monitor = Monitor()
    status = dict(
        pid=os.getpid(),
        pause_id=uuid.uuid4().hex,
        started=time.time(),
        workers=args.workers,
        side=args.side,
        batch=args.batch * args.ice_blocks,
        demos=args.demos,
        device=str(net.device),
        focus="ice" if args.ice_focus else None,
        ice_only=state.get("ice_only"),
        goal=max(0, version) + args.rounds,
        budget_s=args.minutes * 60,
    )

    if fixed:
        status.update(hidden=settings["hidden"], parameters=settings["parameters"])

    def publish(phase, current):
        if phase == "paused":
            monitor.paused.set()
        else:
            monitor.paused.clear()
        write(out / "live.json", dict(status, phase=phase, current=current, updated=time.time()))

    publish("starting", version + 1)
    thread = threading.Thread(target=monitor.poll, daemon=True)
    thread.start()
    rollout_s = learn_s = paused_s = 0.0
    n = frames = decisions = 0
    try:
        if settings.get("experiment") == "remote-ice-v1" and os.environ.get("ICE_INTEL_TUNE") == "1":
            import intel_sim

            def progress(trial):
                status.update(workers=trial.workers, rayon_threads=trial.threads)
                publish("calibrating", version + 1)

            plan = intel_sim.configure(args, state, deadline, progress)
            status.update(workers=args.workers, rayon_threads=plan.threads)
        # Intel auto-tuning can change Rayon threads. Only accept local timings
        # for the final thread setting, after any startup calibration finishes.
        if factory := getattr(args, "verifier_factory", None):
            args.replay_verifier = factory()
        coordinator = getattr(args, "coordinator", None)
        if coordinator:
            coordinator.net = net
            coordinator.publish(out,state)
        for _ in range(args.rounds + int(version < 0)):
            # The preceding round's model, optimizer and journal have all committed.
            paused_s += pause_control.wait_at_checkpoint(
                out, status["pause_id"], deadline, publish, version + 1)
            if (
                time.monotonic() + 3 >= deadline
                or shutil.disk_usage(out).free < (20 if args.evolve else 10) * 2**30
            ):
                break
            if (out / "STOP").exists():
                break
            if fixed and hasattr(fixed, "round_reserve"):
                reserve = fixed.round_reserve(state)
                if deadline - time.monotonic() < reserve:
                    print("Stopping before an incomplete batch. Estimated seconds required", reserve, flush=True)
                    break
            t = time.monotonic()
            publish("collecting", version + 1)
            collection = (fixed.collect(net, policy_path(out, version), args.batch * args.ice_blocks)
                          if fixed and hasattr(fixed, "collect") else nullcontext())
            with collection:
                batch = new_batch(args, state, version, deadline)
            batch_s = time.monotonic() - t
            rollout_s += batch_s
            first, size = batch_span(args, state, version)
            if len(batch) != size:
                break  # Never label interrupted games or update from selected fast games.
            rows, episodes = zip(*batch, strict=True)
            if args.ice_only:
                if fixed and hasattr(fixed, "selfplay_opponent"):
                    fixed.validate_selfplay(state, version, first, rows)
                else:
                    ice_only.validate(state["ice_only"], first, rows)
            if args.ice_focus:
                for row, episode in zip(rows, episodes, strict=True):
                    ice_credit.shape(row, episode, GAMMA)
                    if "head_active" in episode:
                        # Measured command influence supersedes the estimated
                        # opening prefix. Retain all recurrent and critic steps.
                        episode["policy_active"] = episode["head_active"].any(axis=1)
                    elif row.get("reader") and version >= 0:
                        decision_credit.apply(row, episode)
            publish("learning", version + 1)
            t = time.monotonic()
            if version < 0:
                stats = net.bc(episodes, epochs=args.bc_epochs)
            elif fixed:
                stats = fixed.fit(net, episodes)
            else:
                stats = net.ppo(episodes, verify=True)
            if fixed and hasattr(fixed, "teach"):
                stats.update(fixed.teach(net, policy_path(out, version + 1), rows))
            elapsed = time.monotonic() - t
            learn_s += elapsed
            n += len(batch)
            frames += sum(r["frames_played"] for r in rows)
            decisions += stats["steps"]
            version += 1
            path = policy_path(out, version)
            net.save(path.with_suffix(".pt"))
            net.export(path)
            stats.update(
                workers=args.workers,
                first_game_index=first,
                cuda_recurrent_batches=net.parallel_batches,
                version=version,
                stage="bc" if version == 0 else "ppo",
                train_score=float(np.mean([r["score"] for r in rows])),
                learn_s=elapsed,
                collect_s=batch_s,
                sha256=digest(path),
                frame_limit=arena.FRAME_LIMIT,
            )
            if all("verify_s" in row for row in rows):
                # These durations overlap across workers. Keep them separate from collect_s.
                durations = [row["verify_s"] for row in rows]
                modes = [row["verification_engine"]["mode"] for row in rows]
                stats.update(verification_engines={name:modes.count(name) for name in sorted(set(modes))},
                             verification_worker_s=sum(durations),
                             verification_median_s=float(np.median(durations)),
                             verification_max_s=max(durations))
            if "rayon_threads" in status:
                stats["rayon_threads"] = status["rayon_threads"]
            if args.ice_only:
                stats["ice_only_sha256"] = state["ice_only"]["sha256"]
            if args.evolve:
                if not fixed:
                    adapt.update(state["openings"], rows)
                if "reader" in rows[0]:
                    stats["training_actor"] = rows[0]["reader"]["sha"]
                    stats["short_game_attempts"] = sum(bool(r["sale_attempts"]) for r in rows)
                    stats["resignations"] = sum(bool(r.get("resignation")) for r in rows)
                    if "transport" in rows[0]:
                        stats["training_transport"] = rows[0]["transport"]["assembly"]
                    if "policy_active" in episodes[0]:
                        stats["policy_credit"] = fixed.credit if fixed else "mechanized-prefix-v1"
                if args.ice_focus:
                    if not fixed:
                        ice_credit.update_openings(state["openings"], rows)
                    ice = [r for r in rows if r["map"] in ("ice", "ice-north")]
                    stats.update(
                        ice_games=len(ice),
                        ice_wins=sum(r["score"] == 1 for r in ice),
                        ice_draws=sum(r["score"] == 0.5 for r in ice),
                    )
                if fixed:
                    fixed.copy_book(path.with_suffix(".book"))
                    stats.update(hidden=settings["hidden"], parameters=settings["parameters"],
                                 verified_games=sum(r["verified"] for r in rows))
                else:
                    adapt.export(state["openings"], path.with_suffix(".book"))
                stats["book_sha256"] = digest(path.with_suffix(".book"))
                state.update(
                    book_sha256=stats["book_sha256"], checkpoint_sha256=digest(path.with_suffix(".pt"))
                )
            write(path.with_suffix(".json"), dict(metrics=stats, games=rows))
            if args.evolve:
                for suffix in (".pt", ".bin", ".book", ".json"):
                    with path.with_suffix(suffix).open("r+b") as file:
                        os.fsync(file.fileno())
            state.update(version=version, sha256=stats["sha256"])
            state["history"].append(stats)
            write(journal, state)
            if coordinator:
                coordinator.publish(out,state)
            print(json.dumps(stats), flush=True)
            if fixed and hasattr(fixed, "after_checkpoint"):
                fixed.after_checkpoint(version, deadline)
    except BaseException:
        publish("failed", version + 1)
        raise
    else:
        publish("complete" if version == status["goal"] else "stopped", version)
    finally:
        monitor.stop.set()
        thread.join(timeout=4)
        try:
            pause_control.clear_marker(out, status["pause_id"])
        except (OSError, ValueError) as exc:
            print("Could not clear expired pause request", exc, flush=True)
        wall = max(1e-6, time.monotonic() - start - paused_s)
        summary = dict(
            paused_s=paused_s,
            device=str(net.device),
            games=n,
            seconds=wall,
            frames=frames,
            games_h=n * 3600 / wall,
            fps=frames / wall,
            decisions=decisions,
            collect_s=rollout_s,
            learn_s=learn_s,
            learner_fraction=learn_s / wall,
            final_version=version,
            samples=len(monitor.samples),
        )
        if net.device.type == "cuda":
            summary.update(
                gpu_name=torch.cuda.get_device_name(),
                torch_peak_mib=torch.cuda.max_memory_allocated() / 2**20,
            )
        for k in ("cpu", "gpu", "free_gib", "vram_mib"):
            vals = [s[k] for s in monitor.samples if k in s]
            if vals:
                summary[k] = dict(mean=float(np.mean(vals)), min=min(vals), max=max(vals))
        write(out / f"session-{time.time_ns()}.json", summary)
        print(json.dumps(summary, indent=2), flush=True)
    if version < 0:
        raise SystemExit("No complete training batch within budget.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument("--side", type=int, choices=SIDES, default=6)
    parser.add_argument("--seed", type=int, default=31000)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--demos", type=int, default=12)
    parser.add_argument("--bc-epochs", type=int, default=12)
    parser.add_argument("--rounds", type=int, default=20)
    parser.add_argument("--minutes", type=float, default=120)
    parser.add_argument("--workers", type=int)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--curriculum", action="store_true", help="Rotate standard maps and play native Brutal only"
    )
    parser.add_argument("--book", type=Path, help="Training-only learned opening book")
    parser.add_argument("--evolve", action="store_true", help="Learn context-dependent opening choices")
    parser.add_argument("--ice-focus", action="store_true", help="Allocate ten games per block to Ice")
    parser.add_argument("--ice-only", action="store_true", help="Train only on standard Ice against native Brutal")
    parser.add_argument("--ice-blocks", type=int, choices=(1, 2, 3), default=1,
                        help="Number of complete 14-game Ice blocks collected per PPO update")
    parser.add_argument(
        "--actor", type=Path, default=arena.RUNTIME / "expedition.exe", help="Actor for --book"
    )
    parser.add_argument("--streaming", action="store_true", help="Use low-memory chunked CUDA training")
    parser.add_argument("--init", type=Path, help="Start a new league branch from a .pt checkpoint")
    parser.add_argument("--exploit", type=Path, help="Learn only against this frozen target .bin")
    parser.add_argument(
        "--specialist",
        type=Path,
        action="append",
        default=[],
        help="Add a frozen exploiter .bin to the scripted opponent pool",
    )
    args = parser.parse_args()
    if args.ice_only:
        args.ice_focus = True
    if args.ice_focus and (not args.evolve or args.batch != 14):
        parser.error("Ice focus requires --evolve --batch 14")
    if args.ice_blocks != 1 and not args.ice_focus:
        parser.error("Multiple Ice blocks require --ice-focus")
    if args.evolve and not args.book:
        parser.error("Adaptive openings require a parent --book")
    if args.curriculum and (args.exploit or args.specialist):
        parser.error("Curriculum selects the opponents")
    if args.book:
        args.actor = args.actor.resolve(strict=True)
        args.book = args.book.resolve(strict=True)
        if args.side != 6 or not args.curriculum or not (args.resume or args.init):
            parser.error("Iraq opening books require --curriculum and --init or --resume")
    if args.init and args.resume or args.exploit and args.specialist:
        parser.error("Choose init or resume, and exploit or specialist")
    if args.workers is None:
        args.workers = json.loads((arena.RUNTIME / "profile.json").read_text())["workers"]
    if (
        not 1 <= args.workers <= match_slots.WORKERS
        or not 1 <= args.batch <= 64
        or args.rounds < 0
        or not 3 <= args.demos <= 128
        or not 0 < args.minutes <= 120
        or not 1 <= args.seed <= 10000000
    ):
        parser.error("invalid worker, batch, round, demonstration count, seed or time budget")
    train(args)
