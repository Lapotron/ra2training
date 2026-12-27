# /// script
# requires-python = ">=3.12"
# dependencies = ["huggingface-hub==2.4.0", "socksio==1.0.0"]
# ///
"""Publish completed Ice self-play rounds from this PC in a separate process."""
import argparse
from contextlib import contextmanager
import getpass
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import time
import uuid


ROOT = Path(__file__).resolve().parent
REPO = "azuss2/ra2-ice-8m"
HUB = "https://huggingface.co"
LEAGUES = ("ice-remote", "ice-remote-v0036", "ice-remote-v0041", "ice-remote-v0046", "ice-remote-v0047", "ice-remote-tactics")
CURSOR = ".hf-sync.json"
MODEL, BOOK = "ice-8m.pt", "ice-8m.book"


class SyncError(Exception):
    """An integrity or configuration error. Retrying blindly is unsafe."""


def require(condition, message):
    if not condition:
        raise SyncError(message)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def encoded(data):
    return (json.dumps(data, allow_nan=False, sort_keys=True, indent=2) + "\n").encode()


def save_cursor(path, cursor):
    tmp = path.with_name(f".hf-{uuid.uuid4().hex}.tmp")
    try:
        with tmp.open("xb") as stream:
            stream.write(encoded(cursor))
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


@contextmanager
def single_watcher():
    import msvcrt
    # Never take the trainer's campaign.lock or hold its journal open.
    with (ROOT / "runtime" / "hf-sync.lock").open("a+b") as lock:
        lock.seek(0)
        try:
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError as exc:
            raise SyncError("Another checkpoint watcher is active in this installation.") from exc
        yield


def select_run(requested):
    runs = ROOT / "runs"
    if requested:
        return runs / requested
    found = [runs / name for name in LEAGUES if (runs / name / "state.json").is_file()]
    if len(found) > 1:
        raise SyncError("Multiple remote leagues. Specify --run " + " or --run ".join(p.name for p in found))
    return found[0] if found else None


def read_state(root):
    path = root / "state.json"
    require(root.name in LEAGUES and path.resolve() == path, "Unexpected league path.")
    state = json.loads(path.read_bytes())
    settings = state["settings"]
    require(settings["experiment"] == "remote-ice-v1" and settings["selfplay"] is True
            and settings["verify_every_game"] is True and settings["side"] == 6
            and settings["parameters"] == 7847173 and settings["batch"] == 32
            and settings["parent"] == state["initial_checkpoint"]
            and re.fullmatch("[0-9a-f]{64}", state["initial_checkpoint"]),
            "Expected a verified 8M remote Iraq self-play league.")
    require(type(state["version"]) is int and state["version"] == len(state["history"]),
            "Inconsistent checkpoint journal.")
    return state


def check_historical(root, checkpoint, policy_hash, updates):
    # The journal stores a .pt digest only for its newest round. For missed
    # rounds verify the earlier model against the committed actor on CPU.
    python = ROOT / ".venv/Scripts/python.exe"
    code = """
import sys, torch
from pathlib import Path
from ice_start import StarterLearner
torch.set_num_threads(1)
net = StarterLearner("cpu", 1).load(Path(sys.argv[1]))
if net.updates != int(sys.argv[3]):
    raise ValueError("Optimizer step does not match the journal")
net.export(Path(sys.argv[2]))
"""
    export = checkpoint.with_suffix(".bin")
    env = {k: v for k, v in os.environ.items() if k.upper() not in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN")}
    result = subprocess.run([python, "-B", "-E", "-s", "-c", code, checkpoint, export, str(updates)],
                            cwd=ROOT, env=env, timeout=180, capture_output=True)
    require(result.returncode == 0 and digest(export) == policy_hash,
            f"Cannot verify missed checkpoint from {root.name}. Check the training environment and files.")


def stage(root, state, version, folder):
    """Copy only the two immutable files. Never serialize raw receipts or local paths."""
    require(1 <= version <= state["version"], "Round has not committed yet.")
    row = state["history"][version - 1]
    prefix = f"v{version:04d}"
    require(row["version"] == version and row["stage"] == "ppo"
            and row["episodes"] == row["ice_games"] == row["verified_games"] == 32
            and row["trajectories"] == (64 if version == 1 else 48)
            and type(row["updates"]) is int and row["updates"] > 0,
            f"{prefix} is not a complete verified self-play round.")
    def source(suffix):
        path = root / (prefix + suffix)
        require(path.resolve() == path and path.is_file(), f"Missing or redirected {path.name}")
        return path
    receipt = json.loads(source(".json").read_bytes())
    games = receipt["games"]
    require(receipt["metrics"] == row and len(games) == 32 and all(
        g["verified"] is True and g["kind"] == "selfplay" and g["map"] == "ice"
        and g["policy"] == (state["history"][version - 2]["sha256"] if version > 1
                            else state["settings"]["initial_policy"]) for g in games),
        f"Changed or incomplete match records at {prefix}.")
    require(digest(source(".bin")) == row["sha256"], f"Changed actor at {prefix}.")
    for name, suffix in ((MODEL, ".pt"), (BOOK, ".book")):
        shutil.copyfile(source(suffix), folder / name)
    hashes = {name: digest(folder / name) for name in (MODEL, BOOK)}
    require(hashes[BOOK] == row["book_sha256"] == state["settings"]["book"],
            f"Opening book mismatch at {prefix}.")
    if version == state["version"]:
        require(hashes[MODEL] == state["checkpoint_sha256"] and hashes[BOOK] == state["book_sha256"]
                and row["sha256"] == state["sha256"], f"Checkpoint mismatch at {prefix}.")
    else:
        check_historical(root, folder / MODEL, row["sha256"], row["updates"])
    return dict(schema="ice-remote-v1", league=root.name, version=version,
                initial_checkpoint=state["initial_checkpoint"], actor_sha256=row["sha256"],
                optimizer_updates=row["updates"], verified_games=32, sha256=hashes)


def login(prompt=False):
    from huggingface_hub import HfApi, get_token
    token = None if prompt else get_token()
    if not token:
        require(sys.stdin.isatty(), "Set HF_TOKEN or run in an interactive CMD window.")
        token = getpass.getpass("Hugging Face write token for " + REPO + " (hidden, this session only): ").strip()
    require(token, "No token supplied.")
    return HfApi(endpoint=HUB, token=token)


def verified_files(api, revision, paths, local):
    files = api.get_paths_info(REPO, list(paths), revision=revision)
    if {f.path for f in files} != set(paths):
        return False
    for f in files:
        wanted = paths[f.path]
        if f.lfs:
            if f.lfs.sha256 != wanted:
                return False
        else:
            if f.size > 65536:
                return False
            downloaded = api.hf_hub_download(REPO, f.path, revision=revision, cache_dir=local)
            if digest(Path(downloaded)) != wanted:
                return False
    return True


def publish(api, branch, cursor, manifest, folder):
    from huggingface_hub import CommitOperationAdd
    version = manifest["version"]
    dest = f"{branch}/v{version:04d}"
    latest = branch + "/latest.json"
    payload = encoded(manifest)
    record = hashlib.sha256(payload).hexdigest()
    paths = {f"{dest}/{name}": sha for name, sha in manifest["sha256"].items()}
    paths.update({f"{dest}/checkpoint.json": record, latest: record})
    head = api.repo_info(REPO, expand=["sha"]).sha
    require(head, "Missing Hub revision.")
    present = {f.path for f in api.get_paths_info(REPO, list(paths), revision=head)}
    if present - {latest}:
        # A failed network response can hide a successful commit. Reconcile it.
        require(verified_files(api, head, paths, folder), "Remote version already exists with different files.")
        return head, record
    if cursor["last"]:
        require(verified_files(api, head, {latest: cursor["record"]}, folder),
                "Remote history changed. Refusing to replace another checkpoint.")
    else:
        require(not present, "Remote folder already in use.")
    ops = [CommitOperationAdd(path_in_repo=f"{dest}/{name}", path_or_fileobj=folder / name)
           for name in (MODEL, BOOK)]
    ops += [CommitOperationAdd(path_in_repo=path, path_or_fileobj=payload)
            for path in (f"{dest}/checkpoint.json", latest)]
    result = api.create_commit(REPO, operations=ops, parent_commit=head,
                               commit_message=f"Sync {branch} v{version:04d}")
    if not verified_files(api, result.oid, paths, folder):
        raise OSError("Hub verification pending")
    return result.oid, record


def sync(root, api, *, dry_run=False):
    state = read_state(root)
    current = state["version"]
    path = root / CURSOR
    require(path.resolve() == path, "Unexpected sync cursor location.")
    if path.exists():
        cursor = json.loads(path.read_bytes())
        require(re.fullmatch("[0-9a-f]{16}", cursor["id"]) and cursor["repo"] == REPO
                and cursor["initial"] == state["initial_checkpoint"] and cursor["league"] == root.name
                and type(cursor["last"]) is int and 0 <= cursor["last"] <= current
                and type(cursor["first"]) is int and 1 <= cursor["first"] <= max(current, 1),
                "Unexpected sync cursor or league rollback.")
        if cursor["last"]:
            require(cursor["actor"] == state["history"][cursor["last"] - 1]["sha256"],
                    "Local training history changed since the last upload.")
    else:
        cursor = dict(repo=REPO, league=root.name, id=uuid.uuid4().hex[:16],
                      initial=state["initial_checkpoint"], first=max(1, current), last=0)
        if not dry_run:
            save_cursor(path, cursor)
    branch = f"remote/{root.name}/{cursor['id']}"
    if current == 0:
        return "Waiting for the first completed PPO round."
    first = cursor["last"] + 1 if cursor["last"] else cursor["first"]
    for number in range(current if dry_run else first, current + 1):
        with TemporaryDirectory(prefix="ice-sync-") as temp:
            folder = Path(temp)
            manifest = stage(root, state, number, folder)
            if dry_run:
                return f"Verified locally. No upload.\n{encoded(manifest).decode()}"
            print(f"Uploading {root.name} v{number:04d} to {branch} ...", flush=True)
            oid, record = publish(api, branch, cursor, manifest, folder)
            cursor.update(last=number, actor=manifest["actor_sha256"], revision=oid, record=record)
            save_cursor(path, cursor)
            print(f"Verified v{number:04d} at {HUB}/{REPO}/tree/{oid}/{branch}/v{number:04d}", flush=True)
    return f"Synced through v{current:04d}. {HUB}/{REPO}/tree/main/{branch}"


def watch(args, api):
    root, previous, failures = None, None, 0
    while True:
        try:
            root = root or select_run(args.run)
            if root is None or not (root / "state.json").exists():
                message = "Waiting for remote self-play to start."
            else:
                message = sync(root, api, dry_run=args.dry_run)
            if message != previous:
                print(message, flush=True)
            previous, failures = message, 0
            if args.once or args.dry_run:
                return
            time.sleep(args.interval)
        except (SyncError, KeyError, TypeError, json.JSONDecodeError):
            raise
        except Exception as exc:
            # Do not print request URLs, headers, tokens, or signed storage responses.
            code = getattr(getattr(exc, "response", None), "status_code", None)
            if code in (401, 403):
                raise SyncError(f"Hub access denied. Rerun with --prompt and a token with write permission for {REPO}.") from None
            error = type(exc).__name__ + (f" (HTTP {code})" if code else "")
            if args.once or args.dry_run:
                raise SyncError(error + ". Sync incomplete.") from None
            delay = min(300, 10 * 2**min(failures, 5))
            print(f"{error}. Will retry in {delay}s. Training is independent.", flush=True)
            previous, failures = None, failures + 1
            time.sleep(delay)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", choices=LEAGUES, help="Select a league when multiple runs exist")
    parser.add_argument("--interval", type=int, default=20, help="Seconds between local checks")
    parser.add_argument("--once", action="store_true", help="Sync pending rounds and exit")
    parser.add_argument("--dry-run", action="store_true", help="Verify the latest round locally, no Hub access")
    parser.add_argument("--prompt", action="store_true", help="Ignore saved credentials and prompt for a session-only token")
    args = parser.parse_args()
    if args.interval < 5:
        parser.error("Use at least 5 seconds between checks.")
    if args.dry_run:
        watch(args, None)
        return
    print(f"Public sync to {HUB}/{REPO}/tree/main/remote. Ctrl+C stops only sync.", flush=True)
    with single_watcher():
        watch(args, login(args.prompt))


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("Sync stopped.")
    except SyncError as exc:
        sys.exit(str(exc))
    except (ValueError, KeyError, TypeError, OSError) as exc:
        sys.exit(f"Sync stopped ({type(exc).__name__}). Check the installation and league journal.")
