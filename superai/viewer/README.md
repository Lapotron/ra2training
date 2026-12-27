# Interactive replay controls

Open a completed game with **Watch.cmd**, **Replays.cmd** or the duel viewer.
The bar appears at the bottom of the battlefield above the game's command strip.
It uses VERA20K's pixel font, house colours and tactical viewport.

**Hold down the mouse wheel over the map** and move the pointer away from
the press point. The camera scrolls continuously while you hold it there.
Move farther to go faster, move back to the anchor to stop, or let go anywhere.
This uses VERA20K's tactical drag controller, including its zoom and scroll
rate settings. The gesture works while paused and ends on focus loss.

| Action | Mouse | Keyboard |
| --- | --- | --- |
| Play or pause | Play or Pause | Space |
| Preview a time | Hold and drag the slider | |
| Jump to a time | Click the track or release the slider | |
| Skip one minute | −60s or +60s | Page Up or Page Down |
| Jump to start or finish | Click the left or right endpoint | Home or End |
| Step one frame and pause | | Comma or period |
| Cycle 1×, 2×, 4×, 8×, 16× and 32× | Speed | S |
| Cancel an in-progress jump | | Esc |
| Skip ten seconds | Roll the wheel over the timeline or use −10s / +10s | J / L |
| Jump to a tenth of the recording | | 0–9 |
| Toggle a session bookmark | Mark | M |
| Previous or next bookmark or battle | Click the marker or use the arrow buttons | [ / ] |
| Scroll by one increment | Roll the wheel on the map, hold Shift for horizontal | |
| Zoom | Ctrl + wheel over the map | |

Amber marks are personal bookmarks. Red marks indicate clusters of attack
orders or a superweapon launch. Hover for a preview time. Narrow windows
hide some buttons, and their keyboard shortcuts remain available.

The clock uses the recording's tick rate. Seeking preserves speed and pause.
Play at the end starts the replay again. The speed setting is a target.
The CPU can fall behind at 32× while training or in a large battle.

Arena records game commands. A background worker reconstructs them and keeps
up to nine checkpoints in memory. During a jump, the displayed map stays
on the last verified frame. The amber indicator tracks the requested time
and reconstruction progress. Another click replaces the request. Press Esc
to keep your previous position. Dragging previews a time and releasing
requests a single jump.

The first jump near the end of a long game can take time while the index
is still building. Subsequent jumps can start from a saved world and its
matching command cursor. The viewer checks the destination hash before
showing it. The index is local to that viewer and closes with the replay.

## Build and check

Run these commands from the `superai` directory in PowerShell with the local
environment, Rust toolchain and retail assets installed.

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\viewer.ps1
.\.venv\Scripts\python.exe .\viewer\overlay.py --check
.\.venv\Scripts\python.exe .\viewer\check_window.py
```

The build uses the adjacent `vera20k` checkout's replay HUD and geometry.
It temporarily applies the playback adapter to a clean copy of the relevant
files in `ra-arena` and restores those files when Cargo exits. Avoid concurrent
Arena builds. The output is `ra-arena/target/fast/ra-arena-viewer-indexed.exe`.
The stock viewer remains available for capture and as a fallback if the
interactive build is missing. Rebuild to enable the bar after a fresh install.

`--check` runs Rust control tests and validates the source locations for
the adapter. The Windows integration test opens an offscreen viewer on a scratch
copy of `runs/smoke/match/replays/round-1.json`. You can supply a different
short completed replay on a retail map as its first argument. It exercises
continuous middle-button panning, release, wheel scrolling, speed changes,
bookmarking, click and drag seeks in both directions, pause state and both endpoints,
checks recorded state hashes, then closes the test window. Window test traces
go to `runtime/test-replay-window.log`. For a long game, pass the replay path
followed by `--timeline` to focus on cancellation, backward navigation,
hash checks at both endpoints and 32× playback. The regular launcher writes to
`runtime/replay-viewer.log`.
