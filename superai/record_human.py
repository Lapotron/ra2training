"""Collect local VERA recordings. The index checks archive structure only."""

import argparse
import json
import os
import subprocess
import sys
import tempfile
from datetime import datetime
from hashlib import file_digest, sha256
from pathlib import Path

import match_slots

ROOT = Path(__file__).resolve().parent
VERA = ROOT.parent / "vera20k"
GAME = ROOT / "runtime/yr"
HUMAN = ROOT / "runs/human"
MIB = 1 << 20


def client():
    # Match tools/cargo_run.py's checkout-specific target. Never pick another checkout.
    namespace = sha256(os.fsencode(VERA.resolve())).hexdigest()[:16]
    target = VERA / "target"
    for base in (target / "owned-worktrees" / namespace, target):
        exe = base / "fast/vera20k.exe"
        if exe.is_file():
            if not (GAME / "ra2md.mix").is_file():
                raise FileNotFoundError(f"Missing Yuri's Revenge data in {GAME}")
            return exe
    raise FileNotFoundError("VERA fast client missing. Finish the VERA build before recording.")


def digest(path):
    with path.open("rb") as f:
        return file_digest(f, "sha256").hexdigest()


def inspect(path):
    """Read only the prefix and directory as in sim/replay/archive.rs."""
    size = path.stat().st_size
    if not path.is_file() or path.is_symlink() or not 44 < size <= 512 * MIB:
        raise ValueError("Invalid recording file or size")
    with path.open("rb") as f:
        prefix = f.read(44)
        length = int.from_bytes(prefix[8:12], "little")
        if prefix[:8] != b"VERAREP\x01" or not 1 <= length <= MIB:
            raise ValueError("Unknown recording format or index length")
        data = f.read(length)
    if len(data) != length or sha256(data).digest() != prefix[12:]:
        raise ValueError("Damaged replay directory")
    try:
        d = json.loads(data.decode("utf-8"))
        count, interval, minutes = d["records"], d["interval"], d["minutes"]
        name, mode = d["map_name"], d["mode"]
        if (type(count) is not int or count <= 0 or type(interval) is not int
                or not 60 <= interval <= 60000 or interval % 60
                or not isinstance(minutes, list) or len(minutes) != (count - 1) // interval
                or len(minutes) > 1440 or mode not in ("Skirmish", "Lan", "Wol")
                or not isinstance(name, str) or not 0 < len(name.encode()) <= 240
                or not name.isprintable()):
            raise ValueError("Invalid replay metadata")
        parts = [(d["journal"], 256), (d["map"], 16)]
        parts.extend((m["world"], 72) for m in minutes if m is not None)
        end = 44 + length
        for part, cap in parts:
            if (type(part["raw"]) is not int or not 0 < part["raw"] <= cap * MIB
                    or type(part["size"]) is not int or not 0 < part["size"] <= (cap + 1) * MIB
                    or len(part["sha256"]) != 64 or len(bytes.fromhex(part["sha256"])) != 32):
                raise ValueError("Invalid block metadata")
            end += part["size"]
        if end != size:
            raise ValueError("Truncated or trailing replay data")
    except (KeyError, TypeError, RecursionError) as exc:
        raise ValueError("Malformed replay directory") from exc
    return dict(file=path.name, map=name, mode=mode, records=count, directory_sha256=prefix[12:].hex())


def record():
    exe = client()
    HUMAN.mkdir(parents=True, exist_ok=True)
    session = Path(tempfile.mkdtemp(prefix=datetime.now().strftime("%Y%m%d-%H%M%S-"), dir=HUMAN))
    folder = session / "replays"
    folder.mkdir()
    (session / "VERA.INI").write_text("[VERA]\nCompressReplays=no\n", encoding="ascii")
    print(f"Replay folder: {folder}\nWaiting for a free match slot...", flush=True)
    with match_slots.slot(retry_s=0.03):
        result = subprocess.run([exe, "--ra2-dir", GAME, "--settings-dir", session], cwd=session)
    entries = []
    for path in sorted(folder.glob("*.vrep")):
        try:
            entries.append(inspect(path))
        except (ValueError, OSError) as error:
            entries.append(dict(file=path.name, error=str(error)))
    with (session / "index.json").open("x", encoding="utf-8") as f:
        json.dump(dict(status="unverified", recordings=entries, exit_code=result.returncode), f, indent=2)
    print(f"{len(entries)} recording(s) found. No verification or training performed.")
    for row in entries:
        if "error" in row:
            print(row["file"], row["error"])
        else:
            print(row["map"], row["mode"], row["records"], "records")
            print(f'Optional check: .venv\\Scripts\\python.exe record_human.py --verify "{folder / row["file"]}"')
    return result.returncode


def verify(path):
    path = path.resolve(strict=True)
    session = path.parent.parent
    if (session.parent != HUMAN.resolve() or path.parent.name != "replays"
            or path.suffix.lower() != ".vrep"):
        raise ValueError("Select a .vrep in runs/human/<session>/replays")
    metadata = inspect(path)
    exe = client()
    with match_slots.slot():
        before = digest(path)
        binary = digest(exe)
        result = subprocess.run([exe, "--replay-verify", path, "--ra2-dir", GAME,
                                 "--settings-dir", session], cwd=session, capture_output=True, timeout=1800)
        if result.returncode:
            raise ValueError("VERA verification failed. " + result.stderr.decode(errors="replace")[-800:])
        receipt = json.loads(result.stdout)
        fields = ("ticks", "checked_hashes", "final_tick", "final_state_hash")
        if (not isinstance(receipt, dict) or any(type(receipt.get(k)) is not int or receipt[k] < 0
                                                for k in fields)
                or receipt["ticks"] != metadata["records"] or receipt["checked_hashes"] > receipt["ticks"]
                or before != digest(path) or binary != digest(exe)):
            raise ValueError("Inconsistent receipt or changed file")
    report = dict(metadata, replay_sha256=before, client_sha256=binary, receipt=receipt)
    with tempfile.NamedTemporaryFile(mode="w", dir=session, prefix="verified-", suffix=".json",
                                     encoding="utf-8", delete=False) as f:
        json.dump(report, f, indent=2)
    print(f"VERA verified playback for {receipt['ticks']} records. Receipt: {f.name}")
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--record", action="store_true", help="Launch an interactive session")
    group.add_argument("--verify", type=Path, metavar="FILE", help="Check one recording using VERA")
    args = parser.parse_args(argv)
    try:
        return record() if args.record else verify(args.verify)
    except (OSError, ValueError, subprocess.TimeoutExpired) as error:
        print(error, file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
