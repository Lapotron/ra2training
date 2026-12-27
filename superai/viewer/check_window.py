"""Windows integration test. Use a scratch copy of a short, finished Arena replay."""

import ctypes as C
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from ctypes import wintypes as W
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import arena

ui = C.WinDLL("user32", use_last_error=True)
ui.SetProcessDPIAware()
ui.PostMessageW.argtypes = W.HWND, W.UINT, W.WPARAM, W.LPARAM


def find_window(pid):
    found = []

    @C.WINFUNCTYPE(W.BOOL, W.HWND, W.LPARAM)
    def visit(hwnd, _):
        owner = W.DWORD()
        ui.GetWindowThreadProcessId(hwnd, C.byref(owner))
        if owner.value == pid:
            rect = W.RECT()
            ui.GetClientRect(hwnd,C.byref(rect))
            if rect.right > 240 and rect.bottom > 160:
                found.append((rect.right * rect.bottom, hwnd))
        return True

    ui.EnumWindows(visit, 0)
    return max(found, default=(0, None))[1]


def exercise(proc, log, replay):
    startup = time.monotonic()
    until = startup + 60
    hwnd = None

    def trace():
        lines = log.read_text(encoding="utf-8", errors="replace")
        if proc.poll() is not None or "timeline failed:" in lines:
            raise RuntimeError(lines[-2400:])
        return lines

    def post(message, p1, p2):
        if proc.poll() is not None or not ui.PostMessageW(hwnd, message, p1, p2):
            raise RuntimeError("Viewer closed")

    def mouse(x, y, to=None):
        post(0x200, 0, x | y << 16)
        post(0x201, 1, x | y << 16)
        if to is not None:
            time.sleep(0.08)
            post(0x200, 1, (x + to) // 2 | y << 16)
            time.sleep(0.08)
            x = to
            post(0x200, 1, x | y << 16)
            time.sleep(0.08)
        post(0x202, 0, x | y << 16)

    def key(code, virtual, scan):
        anchor = len(trace())
        post(0x100, virtual, 1 | scan << 16)
        post(0x101, virtual, 1 | scan << 16 | 0xC0000000)
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            action = re.search(
                rf"timeline key={code} tick=(\d+) paused=(\w+) speed=(\d+) marks=(\d+)",
                trace()[anchor:],
            )
            if action:
                return (
                    int(action[1]),
                    action[2] == "true",
                    int(action[3]),
                    int(action[4]),
                )
            time.sleep(0.05)
        raise TimeoutError(trace()[-2400:])

    def space():
        return key("Space", 0x20, 0x39)[:2]

    def wheel(x, y, steps):
        anchor = len(trace())
        post(0x200, 0, x | y << 16)
        time.sleep(0.1)
        pt = W.POINT(x, y)
        ui.ClientToScreen(hwnd, C.byref(pt))
        post(
            0x20A, (120 * steps & 0xFFFF) << 16, (pt.x & 0xFFFF) | (pt.y & 0xFFFF) << 16
        )
        deadline = time.monotonic() + 4
        while time.monotonic() < deadline:
            m = re.search(
                r"timeline wheel bar=(\w+) camera=([-.\d]+) ([-.\d]+)", trace()[anchor:]
            )
            if m:
                return m[1] == "true", float(m[2]), float(m[3])
            time.sleep(0.05)
        raise TimeoutError(trace()[-1300:])

    while time.monotonic() < until:
        hwnd = find_window(proc.pid)
        if hwnd and not ui.IsWindowVisible(hwnd):
            # Winit on Windows needs a drawable surface for asynchronous map
            # loading. Place only this test process off the virtual desktop.
            offscreen = ui.GetSystemMetrics(76) - 4096
            if not ui.SetWindowPos(hwnd, 1, offscreen, 0, 1180, 780, 0x10 | 0x40):
                raise C.WinError()
            print("Offscreen test surface", hwnd, flush=True)
        rect = re.search(r"rect=(\d+),(\d+),(\d+),(\d+)", trace())
        if rect and hwnd:
            break
        if hwnd:
            mouse(100, 100)
        time.sleep(0.5)
    else:
        raise TimeoutError(trace()[-2400:])
    left, top, width, height = map(int, rect.groups())
    print(
        f"Ready in {time.monotonic() - startup:.1f}s. {replay['header']['map_name']} HUD {rect[0]}",
        flush=True,
    )
    hashes = {t["tick"]: t["state_hash"] for t in replay["ticks"]}
    hashes[0] = replay["startup"]["initial_hash"]
    total = max(hashes)
    track = width - 20
    row = top + height - 11
    button = left + 30, top + 12

    def seek(fraction, paused, drag_from=None):
        n = round(fraction * track)
        dest = left + 10 + n
        expected = (n * total + track // 2) // track
        minute = max(1, replay["header"]["tick_hz"]) * 60
        near = (expected + minute // 2) // minute * minute
        if (
            0 < near < total
            and expected < total
            and abs(track * near // total - n) <= 1
            and track * minute // total >= 6
        ):
            expected = near
        anchor = len(trace())
        t0 = time.monotonic()
        if drag_from is None:
            mouse(dest, row)
        else:
            mouse(left + 10 + round(drag_from * track), row, dest)
        while time.monotonic() - t0 < 120:
            match = re.search(
                r"timeline arrived=(\d+) hash=([0-9a-f]+) paused=(\w+)",
                trace()[anchor:],
            )
            if match:
                print(f"{match[0]} in {time.monotonic() - t0:.2f}s", flush=True)
                assert int(match[1]) == expected
                assert int(match[2], 16) == hashes[expected]
                assert match[3] == str(paused).lower()
                return expected
            time.sleep(0.05)
        raise TimeoutError(trace()[-2400:])

    mouse(*button)
    if "--timeline" in sys.argv:
        # Isolate seeking from camera constraints on starts near a map edge.
        for factor in (2, 4, 8, 16, 32):
            assert key("KeyS", 0x53, 0x1F)[2] == factor
        print("Speed cycle to 32x passed", flush=True)
        before = len(trace())
        mouse(left + 10 + track, row)
        time.sleep(.05)
        post(0x100, 0x1B, 1 | 1 << 16)
        post(0x101, 0x1B, 1 | 1 << 16 | 0xC0000000)
        time.sleep(.3)
        assert "timeline cancelled" in trace()[before:], trace()[-560:]
        print("Cancelled end jump", flush=True)
        seek(0.83, True, drag_from=0.25)
        seek(0.17, True, drag_from=0.4)
        t,paused = space()
        assert not paused
        time.sleep(.9)
        now,paused = space()
        assert now>t and paused
        print("32x advanced",now-t,"frames",flush=True)
        assert key("KeyS", 0x53, 0x1F)[2] == 1
        seek(1.0, True)
        seek(0, True)
        assert "timeline fallback" not in trace() and trace().count("indexed=true") >= 4
        return
    top_pos = wheel(left + 120, top - 120, 1)
    bottom_pos = wheel(left + 120, top - 120, -1)
    print("Map wheel", top_pos, bottom_pos, flush=True)
    assert not top_pos[0] and not bottom_pos[0] and bottom_pos[2] > top_pos[2]

    # Each speed sample keeps playback paused. Only the first move
    # after the press changes the pointer. The camera must keep travelling.
    def camera():
        start = len(trace())
        assert key("KeyS", 0x53, 0x1F)[1]
        match = re.search(
            r"timeline key=KeyS .*?camera=([-.\d]+) ([-.\d]+)", trace()[start:]
        )
        return tuple(map(float, match.groups()))

    x, y = left + width // 2, top - 130
    # On a start near the map edge, let the native viewport clamp a
    # wheel increment before checking that a stationary press stays put.
    time.sleep(0.3)
    print("Viewer active", ui.GetForegroundWindow() == hwnd, flush=True)
    post(0x200, 0, x | y << 16)
    post(0x207, 0x10, x | y << 16)
    time.sleep(0.15)
    origin = camera()
    post(0x200, 0x10, (x + 26) | y << 16)
    time.sleep(0.22)
    first = camera()
    time.sleep(0.25)
    post(0x208, 0, (x + 26) | y << 16)
    time.sleep(0.12)
    released = camera()
    time.sleep(0.25)
    stopped = camera()
    assert key("KeyS", 0x53, 0x1F)[2] == 32
    assert key("KeyS", 0x53, 0x1F)[2] == 1
    print("Middle hold", origin, first, released, stopped, flush=True)
    assert first[0] > origin[0]
    assert released[0] > first[0] and stopped == released
    mid = seek(0.50, True, drag_from=0.2)
    assert key("KeyM", 0x4D, 0x32) == (mid, True, 1, 1)
    assert key("KeyS", 0x53, 0x1F) == (mid, True, 2, 1)
    assert key("KeyS", 0x53, 0x1F) == (mid, True, 4, 1)
    if os.environ.get("SUPERAI_TEST_CAPTURE"):
        post(0x200, 0, (left + width * 3 // 4) | row << 16)
        time.sleep(0.3)
        subprocess.run(
            [
                "powershell.exe",
                "-NoProfile",
                "-ExecutionPolicy",
                "Bypass",
                "-File",
                Path(__file__).with_name("capture_test.ps1"),
                str(hwnd),
                str(proc.pid),
            ],
            check=True,
            creationflags=subprocess.CREATE_NO_WINDOW,
        )
    time.sleep(0.5)
    tick, paused = space()
    assert tick == mid and not paused
    # Pan in the opposite direction while advancing at 4x, then release.
    start = len(trace())
    post(0x200, 0, x | y << 16)
    post(0x207, 0x10, x | y << 16)
    time.sleep(0.10)
    post(0x200, 0x10, (x - 22) | y << 16)
    time.sleep(0.30)
    post(0x208, 0, (x - 22) | y << 16)
    time.sleep(0.10)
    tick, paused = space()
    assert paused and tick > mid
    pan = re.findall(
        r"timeline middle=(true|false) camera=([-.\d]+) ([-.\d]+)", trace()[start:]
    )
    print("During playback", pan, flush=True)
    assert [p[0] for p in pan] == ["true", "false"] and float(pan[1][1]) < float(
        pan[0][1]
    )
    print("Fast playback", tick - mid, "frames", flush=True)
    assert key("KeyS", 0x53, 0x1F)[2] == 8
    assert key("KeyS", 0x53, 0x1F)[2] == 16
    assert key("KeyS", 0x53, 0x1F)[2] == 32
    assert key("KeyS", 0x53, 0x1F)[2] == 1
    start = len(trace())
    assert wheel(left + width // 2, row, 1)[0]
    frame = min(total, tick + 10 * replay["header"]["tick_hz"])
    deadline = time.monotonic() + 30
    while (
        f"timeline arrived={frame} hash={hashes[frame]:016x} paused=true"
        not in trace()[start:]
    ):
        if time.monotonic() >= deadline:
            raise TimeoutError(trace()[-1600:])
        time.sleep(0.1)
    seek(0.10, True, drag_from=0.35)
    mouse(*button)
    seek(0.40, False, drag_from=0.25)
    seek(1.0, True)
    seek(0, False, drag_from=0.8)


def main():
    path = (
        Path(sys.argv[1])
        if sys.argv[1:]
        else arena.ROOT / "runs/smoke/match/replays/round-1.json"
    )
    with tempfile.TemporaryDirectory(dir=arena.RUNTIME) as tmp:
        copy = Path(tmp) / "replay.json"
        shutil.copyfile(path, copy)
        replay = json.loads(copy.read_bytes())
        log = arena.RUNTIME / "test-replay-window.log"
        binary = arena.VIEWER.with_name("ra-arena-viewer-indexed.exe")
        with log.open("wb") as f:
            proc = subprocess.Popen(
                [binary, "--arena-replay", copy, "--ra2-dir", arena.GAME],
                cwd=arena.ARENA,
                env=dict(arena._env(), SUPERAI_VIEWER_TRACE="1", SUPERAI_TIMELINE_TEST="1"),
                stdin=subprocess.DEVNULL,
                stdout=f,
                stderr=subprocess.STDOUT,
                creationflags=subprocess.CREATE_NO_WINDOW,
            )
        try:
            exercise(proc, log, replay)
        finally:
            if proc.poll() is None:
                if hwnd := find_window(proc.pid):
                    ui.PostMessageW(hwnd, 0x10, 0, 0)
                try:
                    proc.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()


if __name__ == "__main__":
    main()
