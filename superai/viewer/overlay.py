"""Build a viewer-only adaptation of VERA20K's bundled native replay bar.

The Arena host, live sessions, screenshot path and recorded games stay unchanged.
Only pristine files may be overlaid. A concurrent edit is never restored over.
"""

from contextlib import contextmanager
import os
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
ARENA = ROOT.parent / "ra-arena"
VERA = ARENA / "third_party/vera20k"
APP = VERA / "src/app"
NATIVE = ROOT.parent / "vera20k/src/app"
DRIVER = ARENA / "engines/vera/viewer/control.rs"


def read(path):
    return path.read_text(encoding="utf-8")


def replace(source, old, new):
    if source.count(old) != 1:
        raise RuntimeError(f"Unsupported VERA20K version at {old!r}")
    return source.replace(old, new)


def controls():
    # v0.5.2's pixel geometry, minute snapping and pointer capture work with
    # the v0.5.0 file cursor once the native seek-cache layer is replaced.
    source = read(NATIVE / "match_diagnostics/replay_controls.rs")
    geometry = source[source.index("#[derive(Default)]"):source.index("impl MatchDiagnosticsState")]
    geometry = replace(geometry, "    pub(super) controllers: Vec<(String, String)>,\n", "")
    geometry = replace(geometry, "    Seek(usize),", "    Fast, Mark, PrevMark, NextMark, BackTen, ForwardTen,\n    Seek(usize),")
    return geometry.replace("pub(super) ", "") + read(HERE / "transport.rs")


def patches():
    cargo = VERA / "Cargo.toml"
    yield cargo, replace(read(cargo), 'name = "ra-arena-viewer"', 'name = "ra-arena-viewer-indexed"')
    build = VERA / "build.rs"
    yield build, replace(read(build), "link-arg-bin=ra-arena-viewer=", "link-arg-bin=ra-arena-viewer-indexed=")
    init = APP / "initialize.rs"
    marker = "        let window_visible = window_visible && !hidden_spawn_window;"
    yield init, replace(read(init), marker, """        let hidden_spawn_window = hidden_spawn_window ||
            std::env::var_os("SUPERAI_TIMELINE_TEST").is_some();
""" + marker)
    player = VERA / "src/sim/replay/player.rs"
    yield player, replace(read(player), "impl ReplayPlayback {", """impl ReplayPlayback {
    // Immutable Arena files only. A live receiver has no seekable copy.
    pub fn fork_recording(&self) -> Option<Self> {
        if self.live.is_some() || self.failure.is_some() || !self.initial_effects.is_empty() {
            return None;
        }
        Some(Self {
            replay:self.replay.clone(), index:self.index, tick_ms:self.tick_ms,
            network:ReplayNetworkBoundary {
                checksum:self.network.checksum.clone(),
                every_frame_network:self.network.every_frame_network,
            },
            initial_effects:Vec::new(), failure:None, live:None,
        })
    }""")
    diag = APP / "match_diagnostics.rs"
    text = replace(read(diag), "pub struct MatchDiagnosticsState {", """
mod timeline {
""" + controls() + """
}
pub use timeline::{ReplayBar, ReplayButton, ReplayTime, Transport};
pub mod seek {
""" + read(HERE / "seek.rs") + """
}
pub struct FileReplay {
    pub reconstructing: bool,
    pub index: Option<seek::Index>,
    pub bar: Transport,
    pub source: std::sync::Arc<ReplayLog>,
    pub map: Option<String>,
    pub colors: Vec<(String, String)>,
    pub digest: String,
    pub restore: Option<(f32, f32, f32, f32, Option<String>)>,
    pub trace: bool,
    pub pan: Option<(f32, f32)>,
    pub last: Option<std::time::Instant>,
    pub credit: f64,
    pub wheel: f32,
}
pub struct MatchDiagnosticsState {
    pub timeline: Option<FileReplay>,""")
    text = replace(text, "            replay_log: None,", "            timeline: None,\n            replay_log: None,")
    marker = "                let effects = playback.take_initial_effects();"
    text = replace(text, marker, marker + """
                if let Some(f) = self.timeline.as_mut() {
                    f.index=match seek::Index::start(runtime, &playback, f.bar.total as u64, f.trace) {
                        Ok(index)=>Some(index),
                        Err(e)=>{log::warn!("Replay index unavailable: {e:#}");None}
                    };
                }""")
    text = replace(text, "    pub fn end_playback(&mut self) {",
                   "    pub fn end_playback(&mut self) {\n        self.timeline = None;")
    yield diag, replace(text, "    pub fn playback_can_advance(&self) -> bool {",
                       """    pub fn playback_can_advance(&self) -> bool {
        if self.timeline.as_ref().is_some_and(|f| f.bar.blocked() || f.bar.speed() > 1) {
            return false;
        }""")
    render = APP / "presentation/render/mod.rs"
    hud = read(HERE / "skin.rs")
    text = read(render) + "\nmod replay_hud {\n" + hud + "\n}\n"
    marker = "        .return_message_hud(message_hud);"
    yield render, replace(text, marker, marker + "\n" + read(HERE / "hud.rs"))
    yield DRIVER, read(DRIVER) + "\npub(crate) mod timeline {\n" + read(HERE / "driver.rs") + "\n}\n"
    handler = APP / "handler.rs"
    text = read(handler)
    marker = "                            state.match_state.match_diagnostics.begin_playback("
    text = replace(text, marker, """                            crate::app::arena_control::timeline::install(&mut state, &request);
""" + marker)
    marker = "        let replay_observer = replay && in_game && state.frontend.replays.playing();"
    text = replace(text, marker, marker + """
        if replay && in_game {
            if matches!(event, WindowEvent::Focused(false))
                && let Some(file) = &mut state.match_state.match_diagnostics.timeline
            {
                file.bar.cancel_drag();
                if file.pan.take().is_some() {
                    state.match_state.input.tactical_mouse_mut()
                        .record_viewer_button(MouseButton::Right,false);
                }
            }
            if let WindowEvent::MouseWheel { delta, .. } = &event {
                let (dx,dy) = match delta {
                    MouseScrollDelta::LineDelta(x,y) => (*x,*y),
                    MouseScrollDelta::PixelDelta(p) => (p.x as f32/40.,p.y as f32/40.),
                };
                if crate::app::arena_control::timeline::wheel(state, dx,dy) {
                    return;
                }
            }
            if let WindowEvent::MouseInput { button: MouseButton::Middle, state: edge, .. } = &event
                && crate::app::arena_control::timeline::middle(state,edge.is_pressed())
            {
                return;
            }
            if let WindowEvent::KeyboardInput { event, .. } = &event
                && event.state.is_pressed()
                && let PhysicalKey::Code(code) = event.physical_key
                && crate::app::arena_control::timeline::key(state, code, event.repeat)
            {
                return;
            }
        }""")
    marker = "                    // Client module nodes take a viewer's pointer too."
    text = replace(text, marker, """                    if in_game && crate::app::arena_control::timeline::pointer(state, None) {
                        return;
                    }
""" + marker)
    marker = "                    if observer_mouse && button_state.is_pressed() {"
    text = replace(text, marker, """                    if in_game && *button == MouseButton::Left
                        && crate::app::arena_control::timeline::pointer(state, Some(button_state.is_pressed()))
                    {
                        return;
                    }
""" + marker)
    # A seek reconstructs the simulation behind the last presented frame.
    # Do not spend a GPU render or reveal an intermediate battlefield.
    marker = "                // Inside the draw limits the draw waits for `about_to_wait`."
    text = replace(text, marker, """                if crate::app::arena_control::timeline::hidden(state) {
                    event_loop.set_control_flow(ControlFlow::Poll);
                    return;
                }
""" + marker)
    marker = "        // For the performance panel's Ticks row."
    yield handler, replace(text, marker, """        if let Some(state) = self.state.as_mut() {
            crate::app::arena_control::timeline::pump(state);
            if crate::app::arena_control::timeline::hidden(state) {
                event_loop.set_control_flow(ControlFlow::Poll);
                return;
            }
        }
""" + marker)


@contextmanager
def overlay():
    files = dict(patches())
    subprocess.run(["git", "diff", "--quiet", "HEAD", "--", *files], cwd=ARENA, check=True)
    original = {p: p.read_bytes() for p in files}
    stat = {p: p.stat() for p in files}
    encoded = {p: text.replace("\n", "\r\n" if b"\r\n" in original[p] else "\n").encode()
               for p, text in files.items()}
    try:
        for path, buf in encoded.items():
            path.write_bytes(buf)
            if path.name == "Cargo.toml":
                # util_build.rs watches this for the version, which has not changed.
                os.utime(path, ns=(stat[path].st_atime_ns, stat[path].st_mtime_ns))
        yield
    finally:
        collisions = []
        for path, buf in original.items():
            if path.read_bytes() == encoded[path]:
                path.write_bytes(buf)
                if path.name == "Cargo.toml":
                    os.utime(path, ns=(stat[path].st_atime_ns, stat[path].st_mtime_ns))
            elif path.read_bytes() != buf:
                collisions.append(path)
        if collisions:
            raise RuntimeError(f"Concurrent edits left intact. Inspect {collisions}")


def main():
    env = dict(os.environ, CARGO_TARGET_DIR=str(ARENA / "target"))
    runtime = ROOT / "runtime"
    runtime.mkdir(exist_ok=True)
    probe = runtime / "test-replay-timeline.exe"
    subprocess.run(["rustc", "+1.98.0", "--edition", "2024", "--test", "-", "-o", probe],
                   input=controls().encode(), cwd=runtime, check=True)
    subprocess.run([probe], check=True)
    if "--check" in sys.argv:
        list(patches())
        return
    bins = ["--bin", "ra-arena-viewer-indexed"]
    if "--ini" in sys.argv:
        bins += ["--bin", "extract-ini"]
    with overlay():
        subprocess.run(["cargo", "+1.98.0", "build", "--manifest-path", "third_party/vera20k/Cargo.toml",
                        "--locked", "--profile", "fast", "-p", "vera20k", "--features", "arena", *bins],
                       cwd=ARENA, env=env, check=True)


if __name__ == "__main__":
    main()
