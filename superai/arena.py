"""Local, non-ranked RA Arena matches. All player arguments are passed verbatim."""

import ctypes as C
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parent
ARENA = ROOT.parent / "ra-arena"
RUNTIME = ROOT / "runtime"
GAME = RUNTIME / "yr"
RUNNER = ARENA / "dotnet/Arena/bin/Release/net8.0/RaArena.exe"
HOST = ARENA / "target/release/ra-arena-vera.exe"
VIEWER = ARENA / "target/fast/ra-arena-viewer.exe"
PLAYER = RUNTIME / "player.exe"
FRAME_LIMIT = 60_000
LEGACY_LIMIT = 50_000
UNVERSIONED_LIMIT = 60_000  # Plans written before limits were recorded.
RECORDED_LIMITS = (FRAME_LIMIT, LEGACY_LIMIT)
MAPS = {
    # Retail name, paired starts, public rally cell from RA Arena's guide.
    "ice": ("XMP32S8.MAP", (0, 6), (100, 100)),
    "dune": ("PCOFDUNE.MAP", (0, 1), (69, 68)),
    "hail-mary": ("XHAILMARY.MAP", (0, 1), (84, 85)),
    "egypt": ("TOUROFEGYPT.MAP", (1, 4), (66, 66)),
}
NATIVE = {"native-easy", "native-normal", "native-medium", "native-brutal", "native-vera"}


def _config(p1, p2, map_name, seed, swap, frames):
    name, starts, rally = MAPS[map_name]
    if not 1 <= seed <= 2147483647:
        raise ValueError("Arena scenarioSeed must be in [1, 2147483647]")
    if not 30 <= frames <= 216000:
        raise ValueError("Arena maxFrames must be in [30, 216000]")
    bots, seats = {}, []
    for index, player in enumerate((p1, p2)):
        bot = player["bot"]
        if bot not in NATIVE:
            # Two copies of the same policy can have different seeds and log paths.
            if bot in bots:
                bot = bot[:30] + "-2"
            exe = Path(player.get("exe") or PLAYER).resolve()
            bots[bot] = {"kind": "exe", "path": str(exe), "args": list(map(str, player.get("args", [])))}
        seats.append({"bot": bot, "side": player["side"], "waypoint": starts[index ^ bool(swap)]})
    if not bots:
        raise ValueError("At least one seat must be an external player")
    # Native seats are always last. External mirrors also exchange seat order.
    reverse = p1["bot"] in NATIVE or (swap and p2["bot"] not in NATIVE)
    return {
        "rules": "full",
        "gameMode": "yr:battle",
        "map": name,
        "rally": list(rally),
        "lineup": seats[::-1] if reverse else seats,
        "bots": bots,
        "trustedBots": True,
        "seed": seed,
        "scenarioSeed": seed,
        "repeats": 1,
        "trace": "none",
        "unitCount": 0,
        "startingCredits": 10000,
        "crates": False,
        "superweapons": True,
        "mcvRedeploy": True,
        "shortGame": True,
        "shroud": True,
        "fogOfWar": False,
        "intervalFrames": 16,
        "maxFrames": frames,
        "botMs": 600,
        "workerMemoryMb": 256,
    }, "p2" if reverse else "p1"


def _env(profile=False):
    return dict(
        os.environ,
        DOTNET_ROOT=str(RUNTIME / "dotnet"),
        RA2_DIR=str(GAME),
        RAYON_NUM_THREADS=os.environ.get("RAYON_NUM_THREADS", "2"),
        RA_ARENA_PROFILE="1" if profile else "0",
    )


def _execute(args, log, timeout, profile=False, cancel=None, *, verifier_serial=None):
    """Run the entire process tree inside a kill-on-close Windows Job."""
    from ctypes import wintypes as W

    class BasicLimits(C.Structure):
        _fields_ = [
            ("time", C.c_int64 * 2),
            ("flags", W.DWORD),
            ("working_set", C.c_size_t * 2),
            ("processes", W.DWORD),
            ("affinity", C.c_size_t),
            ("priority", W.DWORD),
            ("scheduling", W.DWORD),
        ]

    class ExtendedLimits(C.Structure):
        _fields_ = [("basic", BasicLimits), ("io", C.c_uint64 * 6), ("memory", C.c_size_t * 4)]

    api = C.WinDLL("kernel32", use_last_error=True)
    api.CreateJobObjectW.restype = W.HANDLE
    api.SetInformationJobObject.argtypes = [W.HANDLE, C.c_int, C.c_void_p, W.DWORD]
    api.AssignProcessToJobObject.argtypes = [W.HANDLE, W.HANDLE]
    api.CloseHandle.argtypes = [W.HANDLE]
    limits = ExtendedLimits()
    limits.basic.flags = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
    # Release the launcher only after assignment so even the first child is
    # covered. A Python parent exiting unexpectedly also closes the job handle.
    gate = (
        "import subprocess,sys\n"
        "if sys.stdin.buffer.read(1):\n"
        " sys.exit(subprocess.call(sys.argv[1:],stdin=subprocess.DEVNULL,"
        "creationflags=subprocess.CREATE_NO_WINDOW))"
    )
    launcher = [sys._base_executable, "-I", "-S", "-c", gate, *args]
    child = None
    deadline = None if timeout is None else time.monotonic() + timeout
    job = api.CreateJobObjectW(None, None)
    if not job:
        raise C.WinError(C.get_last_error())
    try:
        if not api.SetInformationJobObject(job, 9, C.byref(limits), C.sizeof(limits)):
            raise C.WinError(C.get_last_error())
        env = _env(profile)
        if verifier_serial is not None:
            env["ICE_VERIFY_SERIAL"] = "1" if verifier_serial else "0"
        with log.open("wb") as output:
            child = subprocess.Popen(
                launcher,
                cwd=ARENA,
                env=env,
                stdin=subprocess.PIPE,
                stdout=output,
                stderr=subprocess.STDOUT,
                creationflags=subprocess.CREATE_NO_WINDOW,
            )
            if not api.AssignProcessToJobObject(job, int(child._handle)):
                raise C.WinError(C.get_last_error())
            child.stdin.write(b"1")
            child.stdin.close()
            if cancel is None:
                return child.wait(timeout=timeout)
            while not cancel.is_set():
                left = 0.25 if deadline is None else deadline - time.monotonic()
                if left <= 0:
                    raise subprocess.TimeoutExpired(args, timeout)
                try:
                    return child.wait(timeout=min(0.25, left))
                except subprocess.TimeoutExpired:
                    continue
            raise InterruptedError("Cancelled by caller")
    finally:
        try:
            if profile and child is not None and child.returncode is not None:
                # Windows JobObjectBasicAccountingInformation includes exited
                # descendants. Read once, after play, before releasing the job.
                api.QueryInformationJobObject.argtypes = [
                    W.HANDLE, C.c_int, C.c_void_p, W.DWORD, C.c_void_p
                ]
                block = (C.c_int64 * 6)()
                if api.QueryInformationJobObject(job, 1, C.byref(block), C.sizeof(block), None):
                    log.with_suffix(".cpu.json").write_text(json.dumps(
                        dict(user_s=block[0]/1e7, kernel_s=block[1]/1e7)), encoding="utf-8")
        finally:
            api.CloseHandle(job)
        if child is not None:
            if not child.stdin.closed:
                child.stdin.close()
            child.wait(timeout=5)


def _results(out):
    # One explicit round. Reject missing, truncated, or multiple result records.
    return json.loads((out / "match/results.jsonl").read_text(encoding="utf-8"))


def _replay(out):
    return out / "match/replays/round-1.json"


def verify_replay(out, timeout=1800, cancel=None, *, binary=None, log=None, serial=None):
    """Re-simulate, then compare the adjudication, map, rules and end state."""
    out = Path(out).resolve()
    log = log or out / "verify.log"
    args = [
        HOST if binary is None else binary,
        "verify",
        "--ra2-dir",
        GAME,
        "--replay",
        _replay(out),
        "--config",
        out / "match/engine/round-1.json",
    ]
    try:
        options = {} if serial is None else {"verifier_serial": serial}
        if _execute(args, log, timeout, cancel=cancel, **options) != 0:
            return False
        row = _results(out)
        manifest = json.loads((out / "match/manifest.json").read_text(encoding="utf-8"))
        stock, hashes = [
            line for line in log.read_text(encoding="utf-8").splitlines() if line.startswith("verified ")
        ]
        expected = {
            "status": row["status"],
            "winners": [row["winner"]] if row.get("winner") else [],
            "mapSha256": manifest["mapSha256"],
            "rulesHash": manifest["roundHashes"]["1"]["rulesHash"],
        }
        if binary is not None:
            # A frame-limit draw can end without an additional terminal record.
            ticks = row["gameTimeFrames"]
            if not hashes.startswith((f"verified hashes={ticks} ", f"verified hashes={ticks+1} ")):
                return False
        return json.loads(stock.removeprefix("verified stock ")) == expected and hashes.endswith(
            f" final_tick={row['gameTimeFrames']} hash={row['stateHash']}"
        )
    except InterruptedError:
        raise
    except (KeyError, OSError, ValueError, subprocess.TimeoutExpired):
        return False


def run(
    out,
    p1,
    p2,
    map_name,
    seed,
    swap=False,
    frames=FRAME_LIMIT,
    profile=False,
    verify=False,
    timeout=None,
    cancel=None,
    replay_verifier=None,
):
    """Run one duel. Score is from the caller's p1 perspective, even after swapping."""
    out = Path(out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    cfg, seat = _config(p1, p2, map_name, seed, swap, frames)
    match = out / "match"
    if match.exists():
        raise FileExistsError(match)
    config = out / "duel.json"
    with config.open("x", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2)
    host = (
        HOST.with_name("ra-arena-vera-adaptive.exe") if "native-vera" in (p1["bot"], p2["bot"]) else HOST
    )
    args = [
        RUNNER,
        "run",
        "--config",
        config,
        "--out",
        match,
        "--game",
        GAME,
        "--vera-host",
        host,
        "--mode",
        "headless",
        "--timing",
        "lockstep",
        "--trace",
        "none",
    ]
    start = time.monotonic()
    row = {}
    score, verified = None, False
    try:
        code = _execute(args, out / "arena.log", timeout, profile, cancel)
        # Arena also returns 2 for a valid frame-limit draw.
        if code not in (0, 2):
            raise ValueError(f"RA Arena exited with code {code}, see arena.log")
        row = _results(out)
        for idx, player in enumerate(cfg["lineup"], 1):
            if any(
                row[key][f"p{idx}"] != player[field]
                for key, field in (("bots", "bot"), ("waypoints", "waypoint"))
            ):
                raise ValueError("Arena lineup or starting positions differ from configuration")
        if row["seed"] != seed:
            raise ValueError("Arena seed differs from configuration")
        winner = row.get("winner")
        if winner not in (None, "p1", "p2") or row.get("winners"):
            raise ValueError("Unexpected winners in a 1v1 match")
        capped = (
            row["status"] == "timeout"
            and row["reason"] == "maxFrames reached"
            and row["gameTimeFrames"] == frames
            and not winner
        )
        if (
            (row["status"] == "finished" or capped)
            and 0 < row["gameTimeFrames"] <= frames
            and row.get("stateHash")
            and not row.get("faults")
            and not row.get("timingFault")
            and _replay(out).is_file()
        ):
            if verify:
                left = 1800 if timeout is None else max(0, timeout - (time.monotonic() - start))
                verify_start = time.monotonic()
                if replay_verifier is None:
                    verified = verify_replay(out, left, cancel)
                else:
                    verified, row["verification_engine"] = replay_verifier(out, left, cancel)
                row["verify_s"] = time.monotonic() - verify_start
                if not verified:
                    raise ValueError("Replay verification failed, see verify.log")
            score = 0.5 if not winner else float(winner == seat)
    except subprocess.TimeoutExpired:
        row["error"] = f"Process tree exceeded {timeout}s, see arena.log"
    except (KeyError, OSError, ValueError) as exc:
        row["error"] = str(exc)
    row.setdefault("status", "invalid")
    row.setdefault("reason", row.get("error", "Missing Arena result"))
    return dict(
        row,
        wall_s=time.monotonic() - start,
        out=str(out),
        score=score,
        p1_seat=seat,
        verified=verified,
        fault=score is None,
        frames_played=row.get("gameTimeFrames", 0),
    )


def _viewer(out):
    replay = _replay(out)
    if not replay.is_file():
        raise FileNotFoundError(replay)
    return [VIEWER, "--arena-replay", replay, "--ra2-dir", GAME]


def watch(out):
    """Launch the interactive replay viewer and return its process."""
    out = Path(out).resolve()
    with (out / "viewer.log").open("wb") as log:
        return subprocess.Popen(
            _viewer(out),
            cwd=ARENA,
            env=_env(),
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=subprocess.STDOUT,
            creationflags=subprocess.CREATE_NO_WINDOW,
        )


def snapshot(out):
    """Render the last frame and check the viewer receipt before saving the PNG."""
    out = Path(out).resolve()
    # The viewer requires a fresh absolute path outside all source checkouts.
    with tempfile.TemporaryDirectory() as temp:
        image = Path(temp).resolve() / "snapshot.png"
        if _execute([*_viewer(out), "--replay-capture", image], out / "snapshot.log", 1800):
            raise RuntimeError("Viewer capture failed, see snapshot.log")
        receipt = image.with_suffix(".json")
        data = json.loads(receipt.read_text(encoding="utf-8"))
        final = data["verification"]
        row = _results(out)
        if (
            not final
            or final["final_tick"] != row["gameTimeFrames"]
            or final["final_state_hash"] != int(row["stateHash"], 16)
            or data["png_sha256"] != hashlib.sha256(image.read_bytes()).hexdigest()
        ):
            raise ValueError("Viewer receipt does not match the round or PNG")
        for path in (image, receipt):
            (out / path.name).write_bytes(path.read_bytes())
        return out / image.name
