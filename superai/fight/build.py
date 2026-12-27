"""Build the offline human-vs-Iraq client from a private, pinned Arena snapshot."""
import os
import hashlib
from pathlib import Path
import shutil
import subprocess
import tarfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
ARENA = ROOT.parent / "ra-arena"
REV = "b91bfb84d40a21e1380522c1d33c61fd32fb5ee2"
BASE = ROOT / "runtime" / "challenge" / REV[:12]
SOURCE = BASE / "source"
VERA = SOURCE / "third_party/vera20k"
TARGET = BASE / "target"
DOTNET = ROOT / "runtime/dotnet"
CLIENT = TARGET / "fast/ice-challenge.exe"
ADAPTER = BASE / "adapter/RaArena.exe"
STAMP = BASE / "built.txt"


def fingerprint():
    h = hashlib.sha256(REV.encode())
    for name in ("build.py", "opponent.rs", "restore.rs", "Challenge.cs"):
        h.update((HERE / name).read_bytes())
    return h.hexdigest()


def ready():
    return (CLIENT.is_file() and ADAPTER.is_file() and STAMP.is_file()
            and STAMP.read_text() == fingerprint())


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ARENA)


def snapshot():
    if git("rev-parse", "HEAD").decode().strip() != REV:
        raise ValueError("Expected the pinned Arena version")
    if not (BASE / "snapshot-ready").exists():
        BASE.mkdir(exist_ok=True, parents=True)
        archive = BASE / "source.tar"
        git("archive", "--output", str(archive), "--format=tar", REV, "Cargo.toml", "Cargo.lock",
            "third_party/vera20k", "engines/vera", "protocol", "dotnet", "examples", "tests/protocol")
        with tarfile.open(archive) as stream:
            stream.extractall(SOURCE, filter="data")
        archive.unlink()
        icons = Path("src/render/room_icons")
        (VERA / icons).mkdir(exist_ok=True, parents=True)
        for name in ["hourglass-amber-anim-16.png", *(f"ping-{i}-16.png" for i in range(5))]:
            if not (VERA / icons / name).exists():
                shutil.copyfile(ROOT.parent / "vera20k" / icons / name, VERA / icons / name)
        (BASE / "snapshot-ready").touch()


def overlay(file, changes):
    text = git("show", f"{REV}:{file.relative_to(SOURCE).as_posix()}").decode()
    for before, after in changes:
        if text.count(before) != 1:
            raise ValueError(f"Expected exactly one {before!r} in {file.name}")
        text = text.replace(before, after)
    if file.read_bytes() != text.encode():
        file.write_bytes(text.encode())


def bridge():
    snapshot()
    project = SOURCE / "dotnet/Arena"
    if (not (project / "Challenge.cs").exists() or
            (project / "Challenge.cs").read_bytes() != (HERE / "Challenge.cs").read_bytes()):
        shutil.copyfile(HERE / "Challenge.cs", project / "Challenge.cs")
    subprocess.run([str(DOTNET / "dotnet.exe"), "build", "-c", "Release",
                    "--output", str(ADAPTER.parent), "-p:StartupObject=RaArena.Challenge", "-p:RestoreLockedMode=true",
                    "-p:NuGetAudit=false", "--nologo", "-v:q"],
                   cwd=project, env=dict(os.environ, DOTNET_ROOT=str(DOTNET)), check=True)


def rust():
    snapshot()
    overlay(VERA / "Cargo.toml", [
        ('[[bin]]\nname = "vera20k"', '[[bin]]\nname = "ice-challenge"'),
        ("[dependencies]\n", '[dependencies]\nra-arena-vera = { path = "../../engines/vera/host" }\n'),
    ])
    overlay(VERA / "build.rs", [
        ("rustc-link-arg-bin=vera20k=", "rustc-link-arg-bin=ice-challenge="),
        ('resource.compile_for("vera20k")', 'resource.compile_for("ice-challenge")'),
        ('"OriginalFilename", "vera20k.exe"', '"OriginalFilename", "ice-challenge.exe"'),
    ])
    host = SOURCE / "engines/vera/host/src"
    overlay(host / "lib.rs", [("pub mod actions;", "pub mod actions;\npub mod opponent;")])
    opponent = (HERE / "opponent.rs").read_bytes()
    if not (host / "opponent.rs").exists() or (host / "opponent.rs").read_bytes() != opponent:
        (host / "opponent.rs").write_bytes(opponent)
    tick = VERA / "src/app/match_runtime/sim_tick_driver.rs"
    recovery = tick.with_name("ice_restore.rs")
    if not recovery.exists() or recovery.read_bytes() != (HERE / "restore.rs").read_bytes():
        shutil.copyfile(HERE / "restore.rs", recovery)
    marker = "    let resuming = resume != FrameResume::None;"
    overlay(tick, [("fn advance_one_simulation_frame(",
                    '#[path = "ice_restore.rs"]\npub(crate) mod ice_restore;\n\nfn advance_one_simulation_frame('),
                   (marker, marker + """
    if !resuming && !replaying && tick_lane == TickLane::Ordinary
        && state.match_state.live_network.is_none()
        && state.match_state.session_mode() == SessionMode::Skirmish
        && std::env::var_os("ICE_CHALLENGE").is_some()
    {
        let host = &mut state.match_state.sim_runtime;
        let generation = host.scenario_generation();
        if let Some((rt, _)) = host.tick_parts() {
            if ice_restore::pending() {
                let result = ice_restore::recover(rt, generation,
                    state.match_state.map_meta.source(), state.match_state.map_meta.hash());
                match result {
                    Ok(ice_restore::Step::Progress(done, total)) => {
                        if let Some(w) = state.platform.window.as_winit() {
                            w.set_title(&format!("Ice | Recovering match {}%  ({done} / {total})", done*100/total));
                        }
                        state.platform.window.request_redraw();
                        return false;
                    }
                    Ok(ice_restore::Step::Ready(prefix)) => {
                        if let Some(log) = state.match_state.match_diagnostics.get_or_begin_replay(rt) {
                            *log = prefix;
                        } else {
                            state.external_launch.fail("Replay recorder unavailable".to_owned());
                            state.external_launch.request_leave_at_frame(0, false);
                            return false;
                        }
                        if let Some(w) = state.platform.window.as_winit() {
                            w.set_title(crate::app::WINDOW_TITLE);
                        }
                        state.platform.window.request_redraw();
                    }
                    Err(error) => {
                        let message = format!("Recovery failed: {error:#}");
                        let _ = std::fs::write("restore-progress.txt", &message);
                        state.external_launch.fail(message);
                        state.external_launch.request_leave_at_frame(0, false);
                        return false;
                    }
                }
            }
            if rt.simulation.session().tick() % 64 == 0 && std::env::var_os("ICE_DISPLAY_PROBE").is_some()
                && rt.simulation.session().tick() >= 64
            {
                static REQUESTED: std::sync::Once = std::sync::Once::new();
                REQUESTED.call_once(|| state.match_state.input.request_retail_screenshot());
            }
            if !ra_arena_vera::opponent::tick(generation, &mut rt.simulation, &rt.resources.rules, true) {
                state.external_launch.fail("Iraq controller failed. See opponent.log".to_owned());
                state.external_launch.request_leave_at_frame(0, false);
            }
        }
    }""")])
    # Do not apply mouse/keyboard orders to the temporary opening position.
    # Keep the normal window, redraw, resizing and close events responsive.
    window = "    fn window_event(&mut self, event_loop: &ActiveEventLoop, _id: WindowId, event: WindowEvent) {"
    overlay(VERA / "src/app/handler.rs", [(window, window + """
        if crate::app::match_runtime::sim_tick_driver::ice_restore::pending()
            && matches!(&event, WindowEvent::KeyboardInput { .. } | WindowEvent::MouseInput { .. }
                | WindowEvent::MouseWheel { .. } | WindowEvent::Touch(_))
        {
            return;
        }""")])
    # An opt-in display test needs a real swapchain presentation after
    # handoff. Offscreen screenshots alone cannot catch a white window.
    present = "            queue.present(surface);"
    overlay(VERA / "src/render/gpu.rs", [(present, present + """
            static PROBE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            if *PROBE.get_or_init(|| std::env::var_os("ICE_DISPLAY_PROBE").is_some()) {
                static SAVED: std::sync::Once = std::sync::Once::new();
                if !SAVED.is_completed() && std::fs::read_to_string("restore-progress.txt")
                    .is_ok_and(|s| s.starts_with("ready ")) {
                    SAVED.call_once(|| { let _ = std::fs::write("window-presented.txt", "presented"); });
                }
            }""")])
    # Record the result before the normal leave path. An already decided
    # victory or defeat takes precedence. Dismiss early scores only in tests.
    deadline = "            if let Some(leave_at) = leave_at {"
    overlay(VERA / "src/app/cncnet.rs", [(deadline, deadline + """
                let challenge = state.external_launch.progress().mode == ExternalLaunchMode::Single
                    && std::env::var_os("ICE_CHALLENGE").is_some();
                let smoke = std::env::var_os("ICE_TEST_MATCH").is_some();
                if challenge && !smoke && !on_score
                    && state.external_launch.progress().frames >= leave_at {
                    state.external_launch.record_result(|| Some((ExternalMatchResult::Draw, None)));
                }
                let leave_at = if challenge && on_score
                    && (smoke || state.external_launch.error().is_some()) { 0 } else { leave_at };""")])
    spawn = VERA / "src/app/frontend/cncnet_spawn.rs"
    overlay(spawn, [("    session.set_bot_seats(bots).map_err(anyhow::Error::msg)?;", """
    session.set_bot_seats(bots).map_err(anyhow::Error::msg)?;
    if !multiplayer && std::env::var_os("ICE_CHALLENGE").is_some() {
        ensure!(session.humans.len() == 1 && session.opponents.len() == 1
            && session.bot_seats().is_empty() && session.opponents[0].country == LaunchCountry::ALL[6],
            "Ice Challenge requires one local player and one Iraq opponent");
        let rival = session.opponents.remove(0);
        session.ai_player_count = 0;
        session.humans.push(SkirmishHumanSlot {
            name: String::from("Ice 8M"),
            raw_slot_index: Some(rival.raw_slot_index),
            role: LaunchHumanRole::from_observer(false),
            slot: SkirmishLocalSlot {
                country: rival.country, country_random: false, color_index: rival.color_index,
                color_random: false, start_position: rival.start_position, team: rival.team,
            }
        });
    }""")])
    env = dict(os.environ, CARGO_TARGET_DIR=str(TARGET))
    subprocess.run(["cargo", "+1.98.0", "build", "--profile", "fast", "--jobs", "10",
                    "-p", "vera20k", "--features", "arena", "--bin", "ice-challenge"],
                   cwd=VERA, env=env, check=True)


if __name__ == "__main__":
    bridge()
    rust()
    STAMP.write_text(fingerprint())
