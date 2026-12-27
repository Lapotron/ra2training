"""Cooperative pause at a checkpoint. No process suspension or worker termination."""
import hashlib
import re
import time

import psutil


ACTIVE = {"starting", "calibrating", "collecting", "learning", "paused"}
TOKEN = r"[a-f0-9]{32}"


def running(live):
    try:
        pid = live["pid"]
        if type(pid) is not int or pid <= 0:
            return False
        proc = psutil.Process(pid)
        return proc.is_running() and proc.create_time() <= live["started"] + 2
    except (psutil.Error, KeyError, ValueError, TypeError, OverflowError):
        return False


def marker(folder, token):
    if not isinstance(token, str) or not re.fullmatch(TOKEN, token):
        raise ValueError("Invalid training session")
    return folder / f"pause-{token}.request"


def clear_marker(folder, token):
    path = marker(folder, token)
    if not path.exists():
        return
    if path.resolve(strict=True) != path or not path.is_file() or path.stat().st_size:
        raise ValueError("Unexpected pause marker")
    path.unlink()


def describe(folder, live):
    if live.get("phase") not in ACTIVE or not running(live):
        return None
    token = live.get("pause_id")
    legacy = token is None
    if legacy:
        # Previously launched trainers only support closing at a checkpoint.
        token = hashlib.sha256(f"{live['pid']}/{live['started']}".encode()).hexdigest()[:32]
    if not isinstance(token, str) or not re.fullmatch(TOKEN, token):
        return None
    if (folder / "STOP").exists():
        state = "stopping"
    elif not legacy and marker(folder, token).exists():
        state = "paused" if live["phase"] == "paused" else "pending"
    elif live["phase"] == "paused":
        state = "resuming"
    else:
        state = "running"
    return dict(id=token, state=state, legacy=legacy)


def request(folder, live, token, action):
    """The caller resolves the fixed run name and rereads live.json before each request."""
    info = describe(folder, live)
    if not info or info["id"] != token or info["state"] == "stopping":
        raise ValueError("Trainer session changed or is stopping")
    if action == "pause":
        if info["state"] in ("paused", "pending"):
            return
        if info["state"] != "running":
            raise ValueError("Trainer is resuming")
        path = folder / "STOP" if info["legacy"] else marker(folder, token)
        # Never overwrite a handoff marker or follow an existing link.
        with path.open("xb"):
            pass
    elif action == "resume" and not info["legacy"] and info["state"] in ("paused", "pending"):
        clear_marker(folder, token)
    else:
        raise ValueError("No matching pause request")


def wait_at_checkpoint(folder, token, deadline, publish, current):
    """Wait between batches. A stop request or the original wall-clock deadline still wins."""
    path = marker(folder, token)
    if not path.exists():
        return 0.0
    start = time.monotonic()
    publish("paused", current)
    while path.exists() and not (folder / "STOP").exists():
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            break
        time.sleep(min(0.5, remaining))
    return time.monotonic() - start
