//! Measure one authored Arena replay. Built as an isolated host example.
use anyhow::{Context, Result, ensure};
use serde_json::json;
use std::{collections::VecDeque, path::Path, sync::Arc, time::Instant};
use vera20k_core::{
    headless_scenario,
    sim::{
        replay::{ReplayLog, ReplayPlayback, prepare_authored_replay_world},
        world::{FrameEffects, hash_profile, unit_ai_profile},
    },
};

fn p95(values: &mut [u64]) -> u64 {
    values.sort_unstable();
    values
        .get((95 * values.len()).div_ceil(100).saturating_sub(1))
        .copied()
        .unwrap_or(0)
}

fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().collect();
    let phases = args.len() == 5 && args[4] == "--phases";
    ensure!(args.len() == 4 || phases, "expected REPLAY MAP RETAIL [--phases]");
    let start = Instant::now();
    let log = ReplayLog::load(Path::new(&args[1]))?;
    let startup = log.standalone_startup()?;
    ensure!(startup.room_inis.is_none(), "custom rules unsupported");
    ensure!(log.header.map_name == args[2], "wrong retail map");
    let mut loaded = headless_scenario::load_with_launch_and_ini(
        Path::new(&args[3]),
        &args[2],
        startup.seed(),
        startup.launch_descriptor(&args[2])?,
        &Default::default(),
        startup.recorded_game_mode(),
        Some(startup.native_id_prefix()?),
        None,
    )
    .map_err(anyhow::Error::msg)?;
    prepare_authored_replay_world(&mut loaded.runtime.simulation);
    let mut playback = ReplayPlayback::prepare(
        &mut loaded.runtime,
        Arc::new(log),
        &loaded.source,
        loaded.map.ini.content_hash(),
    )?;
    if phases {
        loaded.runtime.simulation.set_frame_profiling(true);
    }
    let mut previous = loaded
        .runtime
        .simulation
        .path_batch_stats()
        .context("no path batch")?;
    ensure!(previous.samples == 0, "path timer was already in use");
    let mut window = VecDeque::with_capacity(64);
    let mut sum_ns = 0_u64;
    let mut searches = Vec::new();
    let mut steps = Vec::new();
    let mut active_searches = Vec::new();
    let mut active_steps = Vec::new();
    let (mut frames, mut tails, mut unchanged) = (0_u64, 0, 0);
    let (mut path_ms, mut active_ms) = (0.0, 0.0);
    let setup_ms = start.elapsed().as_secs_f64() * 1000.0;
    let start = Instant::now();
    while playback.can_advance() {
        let out = playback
            .advance(&mut loaded.runtime, &mut FrameEffects::empty())?
            .context("missing tick")?;
        let tick = out.tick.tick;
        let pass = loaded
            .runtime
            .simulation
            .path_batch_stats()
            .context("serial path mode")?;
        if tick == frames {
            // Arena's score tail is hash checked but reuses the final tick.
            ensure!(pass == previous, "unexpected new pass on repeated tick");
            tails += 1;
            continue;
        }
        ensure!(tick == frames + 1, "non-contiguous frames");
        frames = tick;
        // One object pass per simulation tick, including an explicit zero-
        // search finish on idle ticks. Validate the engine's rolling 64-pass
        // timer instead of treating samples (capped at 64) as a counter.
        let nanos = (pass.last_ms * 1e6).round() as u64;
        let evict = if window.len() == 64 { window[0] } else { 0 };
        let expected_sum = sum_ns - evict + nanos;
        let size = (window.len() + 1).min(64);
        let measured_sum = (pass.mean_ms * 1e6 * size as f64).round() as u64;
        if pass.samples as usize != size || measured_sum != expected_sum {
            ensure!(pass == previous, "unexplained path timer jump at {tick}");
            unchanged += 1;
            searches.push(0);
            steps.push(0);
            continue;
        }
        if window.len() == 64 {
            window.pop_front();
        }
        window.push_back(nanos);
        sum_ns = expected_sum;
        previous = pass;
        searches.push(u64::from(pass.searched));
        steps.push(pass.steps);
        path_ms += pass.last_ms;
        if pass.searched > 0 {
            active_searches.push(u64::from(pass.searched));
            active_steps.push(pass.steps);
            active_ms += pass.last_ms;
        }
    }
    let wall_ms = start.elapsed().as_secs_f64() * 1000.0;
    let verified = playback.verification(&loaded.runtime)?;
    ensure!(
        frames > 0 && frames == verified.final_tick,
        "wrong frame count"
    );
    ensure!(
        verified.checked_hashes == verified.ticks,
        "missing frame hashes"
    );
    ensure!(
        !active_searches.is_empty() && path_ms > 0.0,
        "no path statistics"
    );
    let total_searches: u64 = searches.iter().sum();
    let total_steps: u64 = steps.iter().sum();
    let active = active_searches.len();
    let native = if phases {
        let report = loaded.runtime.simulation.frame_profile().report().context("missing phase data")?;
        ensure!(report.frames == frames, "incomplete frame profile");
        Some(report)
    } else {
        None
    };
    println!(
        "{}",
        json!({
            "native": native, "phase_keys": vera20k_core::sim::frame_profile::PHASE_KEYS,
            "state_ns": hash_profile::read(), "state_keys": hash_profile::NAMES,
            "unit_ns": unit_ai_profile::read(), "unit_keys": unit_ai_profile::NAMES,
            "frames": frames, "repeated_ticks": tails, "no_pass_frames": unchanged,
            "setup_ms": setup_ms, "wall_ms": wall_ms, "path_ms": path_ms,
            "active_path_ms": active_ms, "active_frames": active,
            "searches": total_searches, "steps": total_steps,
            "mean_searches": total_searches as f64 / frames as f64,
            "p95_searches": p95(&mut searches),
            "mean_steps": total_steps as f64 / frames as f64,
            "p95_steps": p95(&mut steps),
            "active_mean_searches": total_searches as f64 / active as f64,
            "active_p95_searches": p95(&mut active_searches),
            "active_mean_steps": total_steps as f64 / active as f64,
            "active_p95_steps": p95(&mut active_steps),
            "checked_hashes": verified.checked_hashes,
            "state_hash": format!("{:016x}", verified.final_state_hash),
            "hash_verified": true,
            "timing_scope": "Replay playback excluding scenario load and terminal verification. Path pass wall time includes overlapping actor preparation and target scans. Unbatched path searches are outside this timer."
        })
    );
    Ok(())
}
