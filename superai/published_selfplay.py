"""Start or resume a separate stock Ice league from a pinned public checkpoint."""
import argparse
import json
import msvcrt
from pathlib import Path
import shutil
import subprocess
import sys

import torch

import arena
import duel
import ice_start
import paired8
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


def start(args, actor, out, source):
    version = args.version
    spec = RELEASES[version]
    resume = (out / "state.json").is_file()
    if not resume and out.exists():
        raise ValueError(f"Existing folder has no committed journal. Inspect {out} before starting.")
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
            book=source.with_suffix(".book"), side=6, seed=league.SEED, batch=league.BATCH, ice_blocks=1,
            workers=args.workers, minutes=args.minutes, rounds=args.rounds, streaming=False,
            device="cuda", demos=0, curriculum=True, evolve=True, ice_focus=True, ice_only=True,
            exploit=None, specialist=None))
    finally:
        league.OUT, league.SEED = previous


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--from", dest="version", choices=sorted(RELEASES), default=max(RELEASES))
    parser.add_argument("--workers", type=int, default=league.BATCH)
    parser.add_argument("--minutes", type=float, default=480)
    parser.add_argument("--rounds", type=int, default=128)
    parser.add_argument("--no-monitor", action="store_true")
    args = parser.parse_args()
    paired8.budget(args.rounds, args.minutes, args.workers)
    out = duel.RUNS / f"ice-remote-{args.version}"
    source = duel.RUNS / f"hf-{args.version}" / "ice-8m.pt"
    if out.resolve() != out:
        parser.error("Redirected league folder")
    if (out / "STOP").exists():
        parser.error(f"Remove {out / 'STOP'} when ready to resume this league.")
    actor = Path((arena.RUNTIME / "ice-actor.txt").read_text(encoding="utf-8-sig").strip()).resolve(strict=True)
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
        start(args, actor, out, source)


if __name__ == "__main__":
    main()
