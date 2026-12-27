"""Start or resume a separate stock Ice league from a pinned public checkpoint."""
import argparse
import json
import msvcrt
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import torch

import arena
import duel
import ice_start
import paired8
import replay_speed
import remote_selfplay as league
import train


WINDOWS = Path(__file__).resolve().parent / "windows"
RELEASES = json.loads((WINDOWS / "checkpoints.json").read_bytes())


def prepare(version, actor, source):
    spec = RELEASES[version]
    subprocess.run(["powershell.exe", "-NoProfile", "-ExecutionPolicy", "RemoteSigned",
                    "-File", str(WINDOWS / "ice-model.ps1"), "-Version", version], check=True)
    fixed = league.RemoteLeague(actor, source)
    if fixed.parent != spec["ice-8m.pt"] or fixed.book_sha != spec["ice-8m.book"]:
        raise ValueError(f"Published {version} checkpoint or book changed")
    fixed.initial_policy = spec["policy"]
    return fixed


def tactical_source(actor, parent, source, resume):
    """Freeze one verified parent including Adam. Later parent rounds never change a child."""
    import checkpoint_sync as sync
    from tactical_league import TacticalLeague

    source.parent.mkdir(exist_ok=True, parents=True)
    pin = source.with_name("seed.json")
    if not pin.exists():
        if resume:
            raise ValueError("The tactical league's original seed is missing")
        journal = parent / "state.json"
        if parent.exists() and not journal.is_file():
            raise ValueError("Check the existing v0047 folder. Its committed journal is missing.")
        state = sync.read_state(parent) if journal.is_file() else None
        if state and (state["initial_checkpoint"] != RELEASES["v0047"][sync.MODEL]
                      or state["settings"]["initial_policy"] != RELEASES["v0047"]["policy"]):
            raise ValueError("The v0047 league has a different initial checkpoint")
        with tempfile.TemporaryDirectory(dir=source.parent) as tmp:
            temp = Path(tmp)
            if state and state["version"] > 0:
                meta = sync.stage(parent, state, state["version"], temp)
                sync.check_historical(parent, temp/sync.MODEL, meta["actor_sha256"], meta["optimizer_updates"])
            else:
                spec = RELEASES["v0047"]
                base = duel.RUNS / "hf-v0047" / sync.MODEL
                prepare("v0047", actor, base)
                for name in (sync.MODEL, sync.BOOK):
                    shutil.copyfile(base.with_name(name), temp/name)
                meta = dict(league="published v0047", version=0, optimizer_updates=spec["updates"],
                            actor_sha256=spec["policy"], sha256={k:spec[k] for k in (sync.MODEL,sync.BOOK)})
            for name in (sync.MODEL, sync.BOOK):
                (temp/name).replace(source.with_name(name))
            duel.write(pin, meta)
    meta = json.loads(pin.read_bytes())
    fixed = TacticalLeague(actor, source)
    if fixed.parent != meta["sha256"][sync.MODEL] or fixed.book_sha != meta["sha256"][sync.BOOK]:
        raise ValueError("Tactical parent checkpoint changed")
    fixed.initial_policy = meta["actor_sha256"]
    return fixed, dict(seed=36100000, updates=meta["optimizer_updates"]), meta


def start(args, actor, out, source):
    version = args.version
    spec = RELEASES[version]
    resume = (out / "state.json").is_file()
    if not resume and out.exists():
        raise ValueError(f"Existing folder has no committed journal. Inspect {out} before starting.")
    if getattr(args, "tactics", False):
        fixed, spec, meta = tactical_source(actor, duel.RUNS / "ice-remote-v0047", source, resume)
        version = f"{meta['league']} round {meta['version']}"
    else:
        fixed = prepare(version, actor, source)
    if resume:
        state = json.loads((out / "state.json").read_bytes())
        if state["initial_checkpoint"] != fixed.parent or state["settings"]["initial_policy"] != fixed.initial_policy:
            raise ValueError("This league belongs to another checkpoint.")
        print(f"Resuming {out.name} at local round {state['version']}", flush=True)
    else:
        print(f"Starting {out.name} from {version} with {spec['updates']} inherited Adam updates", flush=True)
        ice_start.check(actor, source, "cuda", spec["seed"])
    # The legacy v0036 launcher is itself hashed into existing journals.
    # Bind its fixture generator only for this invocation under campaign.lock.
    previous = league.OUT, league.SEED
    try:
        league.OUT, league.SEED = out, spec["seed"]
        if not args.no_monitor:
            subprocess.Popen([sys.executable, "-B", str(arena.ROOT / "monitor.py"), "--open", "--port", "0"],
                             cwd=arena.ROOT, creationflags=subprocess.CREATE_NEW_CONSOLE)
        train.train(argparse.Namespace(
            out=out, resume=resume, fixed=fixed, init=None if resume else source, actor=actor,
            verifier_factory=replay_speed.approved, coordinator=getattr(args,"coordinator",None),
            book=source.with_suffix(".book"), side=6, seed=league.SEED, batch=league.BATCH, ice_blocks=1,
            workers=args.workers, minutes=args.minutes, rounds=args.rounds, streaming=False,
            device="cuda", demos=0, curriculum=True, evolve=True, ice_focus=True, ice_only=True,
            exploit=None, specialist=None))
    finally:
        league.OUT, league.SEED = previous


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--from", dest="version", choices=sorted(RELEASES), default=max(RELEASES))
    parser.add_argument("--workers", type=int, help="Local slots (default 8 for a pool, 32 otherwise)")
    parser.add_argument("--minutes", type=float, default=480)
    parser.add_argument("--rounds", type=int, default=128)
    parser.add_argument("--no-monitor", action="store_true")
    parser.add_argument("--tactics", action="store_true",
                        help="Separate league seeded once from the latest local remote-v0047 round")
    parser.add_argument("--pool-host",help="Enable private contributions on a literal ZeroTier IP")
    parser.add_argument("--pool-port",type=int,default=8777)
    parser.add_argument("--pool-verifiers",type=int,choices=range(1,17),default=4)
    args = parser.parse_args()
    if args.workers is None:
        args.workers = 8 if args.pool_host else league.BATCH
    if args.pool_host and (not args.tactics or args.workers>=league.BATCH or not 1<=args.pool_port<=65535):
        parser.error("For a pool use Train-Tactics.cmd --pool-host IP --workers 8 with a port in 1 to 65535")
    paired8.budget(args.rounds, args.minutes, args.workers)
    out = duel.RUNS / f"ice-remote-{args.version}"
    source = duel.RUNS / f"hf-{args.version}" / "ice-8m.pt"
    if args.tactics:
        if args.version != "v0047":
            parser.error("--tactics starts from the v0047 league")
        out = duel.RUNS / "ice-remote-tactics"
        source = duel.RUNS / "tactics-seed" / "ice-8m.pt"
        if source.resolve() != source:
            parser.error("Redirected seed folder")
    if out.resolve() != out:
        parser.error("Redirected league folder")
    if (out / "STOP").exists():
        parser.error(f"Remove {out / 'STOP'} when ready to resume this league.")
    with (arena.RUNTIME / "campaign.lock").open("a+b") as lock:
        lock.seek(0)
        try:
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError:
            parser.error("Another trainer is running. Wait for its current round to finish and exit.")
        torch.set_num_threads(2)
        if not torch.cuda.is_available():
            parser.error("CUDA unavailable. Check the NVIDIA driver and PyTorch installation.")
        if shutil.disk_usage(arena.RUNTIME).free < 21 * 2**30:
            parser.error("Keep at least 21 GiB free for training.")
        if args.tactics:
            import tactical_player
            if (out/"state.json").exists():
                actor = Path(json.loads((out/"state.json").read_bytes())["settings"]["battle_actor"])
                tactical_player.validate(actor)
            else:
                actor = tactical_player.actor()
        else:
            actor = Path((arena.RUNTIME / "ice-actor.txt").read_text(encoding="utf-8-sig").strip()).resolve(strict=True)
        if args.pool_host:
            import training_pool
            with training_pool.host(actor,args.pool_host,args.pool_port,
                                    verify_workers=args.pool_verifiers) as args.coordinator:
                start(args, actor, out, source)
        else:
            start(args, actor, out, source)


if __name__ == "__main__":
    main()
