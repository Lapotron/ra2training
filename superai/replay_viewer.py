"""Interactive playback. The evaluator and automated captures keep their pinned viewer."""

import subprocess
from pathlib import Path

import arena

LEGACY = arena.VIEWER.with_name("ra-arena-viewer-slider.exe")
CONTROLS = arena.VIEWER.with_name("ra-arena-viewer-controls.exe")
VIEWER = arena.VIEWER.with_name("ra-arena-viewer-indexed.exe")


def watch(out):
    out = Path(out).resolve()
    binary = next(p for p in (VIEWER, CONTROLS, LEGACY, arena.VIEWER) if p.is_file())
    args = [binary, *arena._viewer(out)[1:]]
    # A watch must not write into a benchmark's sealed evidence directory.
    log_path = arena.RUNTIME / "replay-viewer.log"
    with log_path.open("ab") as log:
        return subprocess.Popen(
            args,
            cwd=arena.ARENA,
            env=arena._env(),
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=subprocess.STDOUT,
            creationflags=subprocess.CREATE_NO_WINDOW,
        )
