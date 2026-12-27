"""Start an independent Iraq PPO run on standard Ice without a private league archive."""
import argparse
import msvcrt
from pathlib import Path
import shutil
import tempfile

import torch

import arena
import duel
import ice8
import match_slots
import train


class StarterLearner(ice8.IceLearner):
    def warm_start(self, checkpoint):
        # The input already has 1,536 recurrent units. Keep Adam and RNG state.
        self.load(checkpoint)


class Starter(ice8.FixedIce):
    learner = StarterLearner

    def settings(self):
        settings = super().settings()
        del settings["source_version"]  # The paired league's legacy v93 is unrelated.
        return dict(settings, experiment="local-ice-v1")


def initialize(folder, source, device, seed):
    """Freeze a local initializer once. Resuming never reads the original source."""
    net = StarterLearner(device, seed)
    if source is None:
        # Three near and three far openings, in Allied, Soviet, Yuri order.
        book = b"RA2OPEN2 38 DDDEEE DDDEEE DDDEEE R591 R591 R591\n"
    else:
        if source.suffix != ".pt":
            raise ValueError("Supply a trusted 8M .pt checkpoint with a matching .book file")
        net.load(source)
        book = source.with_suffix(".book").read_bytes()
        if not book.startswith(b"RA2OPEN2 ") or len(book.split()) != 8:
            raise ValueError("Expected an RA2OPEN2 book with six openings")
    folder.mkdir(parents=True, exist_ok=False)
    net.save(folder / "initial.pt")
    (folder / "initial.book").write_bytes(book)
    return net


def check(actor, source, device, seed):
    """Exercise the real game, verifier and policy export without creating a run."""
    with tempfile.TemporaryDirectory(dir=arena.RUNTIME, prefix="ice-check-") as tmp:
        folder = Path(tmp) / "probe"
        net = initialize(folder, source, device, seed)
        model = folder / "initial.bin"
        net.export(model)
        fixed = Starter(actor, model)
        p = duel.player(model, 6, name="Learner", seed=seed, rollout=folder / "steps.dat")
        p["exe"] = actor
        fixed.prepare(p, folder / "sample.book", seed)
        p["args"].extend(["--book", str(folder / "sample.book"), "--choice", str(folder / "choice.txt")])
        with match_slots.slot():
            row = arena.run(folder, p, duel.player("native-brutal", 6), "ice", seed,
                            frames=512, verify=True, timeout=180)
        if (row["fault"] or not row["verified"] or not row.get("nativeBrutalVerified")
                or row["frames_played"] != 512):
            raise RuntimeError(f"Ice verification failed: {row.get('reason')}")
        episode = duel.read_steps(folder / "steps.dat", row["score"])
        train.rollout_check(net, episode)
        print(f"Ice ready on {net.device}, {ice8.PARAMETERS:,} parameters, "
              f"{len(episode['x'])} decisions verified over 512 frames.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--actor", type=Path, help="Wide actor from build-campaign-io.ps1 -GruWidth 1536")
    parser.add_argument("--out", type=Path, default=duel.RUNS / "local-ice")
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--seed", type=int, default=18_200_000)
    parser.add_argument("--rounds", type=int, default=1)
    parser.add_argument("--minutes", type=float, default=90)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--check", action="store_true")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--init", type=Path, help="Optional trusted 8M .pt with sibling .book")
    mode.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if not 1 <= args.workers <= match_slots.WORKERS or not 1 <= args.rounds <= 128:
        parser.error("Choose 1–32 workers and 1–128 rounds")
    if not 0 < args.minutes <= 480 or not 1 <= args.seed <= 600_000_000:
        parser.error("Choose up to 480 minutes and a seed between 1 and 600000000")
    if args.check and args.resume:
        parser.error("--check is a preflight. Use --init to check a specific checkpoint")
    actor = args.actor
    if actor is None:
        pointer = arena.RUNTIME / "ice-actor.txt"
        if not pointer.is_file():
            parser.error("Build the 8M actor with setup.ps1 -Ice or pass --actor")
        actor = Path(pointer.read_text(encoding="utf-8-sig").strip())
    actor = actor.resolve(strict=True)
    torch.set_num_threads(2)
    if args.check:
        check(actor, args.init, args.device, args.seed)
        return
    root = args.out.resolve()
    out = root / "league"
    initial = root / "initial.pt"
    with (arena.RUNTIME / "campaign.lock").open("a+b") as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        drive = next(p for p in (root, *root.parents) if p.exists())
        if shutil.disk_usage(drive).free < 21 * 2**30:
            raise RuntimeError("Leave at least 21 GiB free for initialization and collection")
        if args.resume:
            if not (out / "state.json").is_file():
                parser.error("No saved league in this --out directory")
            if (out / "STOP").exists():
                parser.error("Remove the local league's STOP file before resuming")
        else:
            if root.exists():
                parser.error("Choose a fresh --out directory or use --resume")
            initialize(root, args.init, args.device, args.seed)
        fixed = Starter(actor, initial)
        train.train(argparse.Namespace(
            out=out, resume=args.resume, fixed=fixed, init=None if args.resume else initial,
            actor=actor, book=initial.with_suffix(".book"), side=6, seed=args.seed,
            batch=14, ice_blocks=1, workers=args.workers, minutes=args.minutes, rounds=args.rounds,
            streaming=False, device=args.device, demos=0, curriculum=True, evolve=True,
            ice_focus=True, ice_only=True, exploit=None, specialist=None))


if __name__ == "__main__":
    main()
