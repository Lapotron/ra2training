"""Validate and run a private Ice checkpoint export on another Windows PC."""
import argparse
from pathlib import Path
import hashlib
import json
import os
import shutil
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parent
HOME = ROOT / ".venv/Scripts"
RUNTIME = ROOT / "runtime"
RUN = ROOT / "runs/ice-pairs"
READY = RUNTIME / "remote-ready.json"
MARKER = RUNTIME / "windows-transfer.json"
ACTORS = ("8879110614", "32d343fab0", "175547c519")


def read(file):
    return json.loads(file.read_bytes())


def sha(file):
    with file.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def save(file, data):
    temp = file.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="ascii")
    temp.replace(file)


def workers(threads, available):
    # One match can also spin up the Arena runner, a verifier and two actors.
    # Leave headroom for Windows, the GPU learner and the replay viewer.
    memory_slots = max(0, (available - (3 << 30)) // (640 << 20))
    return min(32, max(1, threads - 2), memory_slots)


def relocate():
    """Remap the live controller only. Historical receipts stay byte-for-byte intact."""
    marker = read(MARKER)
    src = Path(marker["source_root"])
    state = read(RUN / "state.json")
    if src == ROOT or src.name != "superai" or not src.is_absolute() or ".." in src.parts:
        raise ValueError("Unexpected transfer source")
    if READY.is_file():
        if Path(read(READY)["root"]) != ROOT:
            raise ValueError("This installation moved. Extract the archives in a fresh folder.")
        return
    if state["version"] != marker["version"] or state["checkpoint_sha256"] != marker["checkpoint"]:
        raise ValueError("Snapshot changed before initialization")
    for actor_id in ACTORS:
        rel = Path("runtime/campaign-io") / actor_id / "frontier-io.exe"
        path = ROOT / rel
        manifest = path.with_name("field.json")
        data = json.loads(manifest.read_text(encoding="utf-8-sig"))
        pin, = [x for x in data["hashes"] if Path(x["Path"]) in (src / rel, path)]
        if pin["Hash"].lower() != sha(path):
            raise ValueError("Transferred actor differs from the build record")
        pin["Path"] = str(path)
        save(manifest, data)
        if actor_id == ACTORS[0]:
            if (Path(state["settings"]["battle_actor"]) not in (src / rel, path) or
                    state["settings"]["player"] != pin["Hash"].lower()):
                raise ValueError("Unexpected player in league journal")
            state["settings"]["battle_actor"] = str(path)
    journal = RUN / "state.json"
    save(journal, state)
    modified = marker["committed_ns"]
    os.utime(journal, ns=(modified, modified))
    if not (RUN / "live.json").exists():
        save(RUN / "live.json", dict(phase="idle", current=state["version"] + 1, updated=modified / 1e9))


def load_checkpoint(state):
    import adapt
    import arena
    import country_league
    import field_trial
    import ice_credit
    import ice_focus
    import ice_only
    import paired8
    import retention
    import terrain_pool

    v = state["version"]
    model = RUN / f"v{v:04}.bin"
    fixed = country_league.CountryLeague()
    terrain_pool.register()
    settings = dict(side=6, seed=paired8.SEED, batch=paired8.BATCH, player=sha(paired8.ACTOR),
                    host=sha(arena.HOST), archive_hash=sha(RUNTIME / "archives.json"),
                    curriculum=sha(Path(terrain_pool.__file__)), **fixed.settings(),
                    book=sha(paired8.PARENT.with_suffix(".book")), evolve=sha(Path(adapt.__file__)))
    if state["settings"] != settings:
        keys = [k for k in state["settings"].keys() | settings.keys()
                if state["settings"].get(k) != settings.get(k)]
        raise ValueError(f"Checkpoint settings changed {keys}")
    if (state["country_league"] != fixed.league_plan(state) or state["ice_only"] != ice_only.plan(state)
            or state["ice_focus"]["sha256"] != sha(Path(ice_focus.__file__))
            or state["ice_focus"]["feedback"]["sha256"] != sha(Path(ice_credit.__file__))):
        raise ValueError("Changed league or map schedule")
    field_trial.paired_models(paired8.ACTOR, model)
    for ext, key in (("pt","checkpoint_sha256"), ("bin","sha256"), ("book","book_sha256")):
        if sha(model.with_suffix("." + ext)) != state[key]:
            raise ValueError(f"Changed {ext} checkpoint")
    fixed.load_guard()
    net = fixed.learner("cuda", paired8.SEED, accelerated=True).load(model.with_suffix(".pt"))
    if (net.updates != state["history"][-1]["updates"] or not net.optimizer.state or
            not retention.within(fixed.guard.check(net), fixed.guard.caps)):
        raise ValueError("Optimizer or policy retention check failed")
    print(f"Loaded v{v:04} with {net.updates} optimizer updates and {settings['parameters']:,} parameters")
    return fixed


def smoke(fixed, state):
    import battle_host
    import duel
    import match_slots
    import paired8
    import map_league
    import map_memory

    version = state["version"]
    for index, tag in enumerate(("self-play", "Brutal","map memory")):
        folder = Path(tempfile.mkdtemp(dir=RUNTIME, prefix="remote-check-"))
        seed = 519000002 + index
        p = duel.player(RUN / f"v{version:04}.bin", 6, name="Learner", seed=seed, rollout=folder / "steps.dat")
        p["exe"] = paired8.ACTOR
        fixed.prepare(p, folder / "sample.book", seed)
        p["args"].extend(["--choice", str(folder / "choice.txt"), "--book", str(folder / "sample.book"),
                          "--short-game", str(folder / "sales.txt")])
        if index==2:
            prior = map_memory.current()
            map_league.MapLeague(RUN / f"v{version:04}.bin", prior)
            p["exe"] = map_league.ACTOR
            p["args"].extend(["--map-policy","--map-memory",str(prior),"--map-log",str(folder/"map.csv")])
        q = (duel.player("native-brutal", 6) if index else
             fixed.selfplay_opponent(p, folder, state, version, version * paired8.BATCH)[0])
        with match_slots.slot() as slot:
            row = battle_host.runner(slot).run(folder, p, q, "ice", seed, frames=512,
                                                profile=True, verify=True, timeout=180)
        if (row["fault"] or not row["verified"] or row["frames_played"] != 512
                or index and not row.get("nativeBrutalVerified")):
            raise RuntimeError(f"Failed {tag} smoke test. See {folder}")
        print(f"{tag} verified at 512 frames, state {row['stateHash']}")
        if index==2:
            data = (folder/"map.csv").read_text().splitlines()
            if len(data)!=33 or int(data[-1].split(",")[1])<1:
                raise ValueError("Missing map observations")
        # This unique directory contains only this probe. Preserve failures for diagnosis.
        if folder.resolve().parent == RUNTIME and folder.name.startswith("remote-check-"):
            shutil.rmtree(folder)


def verify():
    import ice_elo
    import training_replays as tr

    relocate()
    state = read(RUN / "state.json")
    fixed = load_checkpoint(state)
    smoke(fixed, state)
    print("Checking game archives and the saved replay evidence...")
    for item in read(RUNTIME / "archives.json"):
        if sha(RUNTIME / "yr" / item["File"]) != item["Hash"].lower():
            raise ValueError("Game files differ from the original installation")
    version = state["version"]
    for n in range(1, version + 1):
        data = tr.games(RUN, n)
        if data["missing"] or len(data["rows"]) != 32 or not all(r["verified"] for r in data["rows"]):
            raise ValueError(f"Missing or unverifiable evidence in v{n:04}")
    elo = ice_elo.audit(RUN)
    if (elo["invalid_pairs"] or elo["rated_games"] != version*16 or elo["skipped_mirrors"] != version*16
            or elo["latest"] != version):
        raise ValueError("Self-play Elo evidence is incomplete")
    print(f"Verified {version*32} Ice replays including {elo['rated_games']} rated games")
    save(READY, dict(root=str(ROOT), version=version, verified=time.time(), rated=elo["rated_games"]))
    print("Ready. Training has not started.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["check", "train", "recover"])
    parser.add_argument("--minutes", type=float, default=480)
    parser.add_argument("--workers", type=int)
    args = parser.parse_args()
    if (not MARKER.is_file() or Path(sys.prefix) != HOME or
            Path(sys.executable).parent != HOME or sys.prefix != sys.base_prefix):
        raise RuntimeError("Use the launchers in an extracted Windows transfer")
    os.environ["PATH"] = str(HOME) + os.pathsep + os.environ["PATH"]
    import psutil
    import torch
    if not all(Path(pkg.__file__).resolve().is_relative_to(HOME) for pkg in (psutil, torch)):
        raise RuntimeError("Unexpected Python installation")
    torch.set_num_threads(2)
    if not torch.cuda.is_available():
        raise RuntimeError("Cannot use CUDA. Check the NVIDIA driver and GPU access, then run Check-Remote.cmd.")
    # Actually launch a GPU kernel to catch incompatible GPU architectures and drivers.
    x = torch.ones((256, 256), device="cuda")
    if (x @ x)[0,0].item() != 256:
        raise RuntimeError("CUDA computation failed")
    threads = psutil.cpu_count() or 1
    count = workers(threads, psutil.virtual_memory().available) if args.workers is None else args.workers
    print("GPU", torch.cuda.get_device_name(), "PyTorch", torch.__version__, "CUDA", torch.version.cuda)
    print(threads, "logical CPUs,", count, "match workers,", shutil.disk_usage(ROOT).free >> 30, "GiB free")
    if args.action == "check":
        verify()
    else:
        if not READY.is_file() or Path(read(READY)["root"]) != ROOT:
            raise RuntimeError("Run Check-Remote.cmd first")
        if count < 1 or count > 32 or not 0 < args.minutes <= 480:
            raise ValueError("Use 1-32 workers and up to 480 minutes. Close other programs if memory is low.")
        if shutil.disk_usage(ROOT).free < 20 * 2**30:
            raise RuntimeError("Training requires at least 20 GiB free")
        import paired_session
        paired_session.run(minutes=args.minutes, workers=count, rounds=128, recover=args.action == "recover")


if __name__ == "__main__":
    main()
