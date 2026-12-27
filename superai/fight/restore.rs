//! An offline challenge branch. Run the recorded world while the window is
//! hidden. Only a verified, pre-exit world ever passes to the local player.
use std::{num::NonZeroU64, path::Path, sync::Arc};
use anyhow::{Context, Result, ensure};
use crate::sim::{replay::{ReplayLog, ReplayPlayback}, runtime::SimRuntime, world::FrameEffects};

pub(super) fn recover(
    rt: &mut SimRuntime,
    generation: u64,
    source: Option<&crate::map::source::LoadedMapSource>,
    map_hash: Option<u64>,
    expected: &str,
) -> Result<ReplayLog> {
    let (log, hash) = ReplayLog::load_bound(Path::new("resume.json"))?;
    ensure!(hash == expected, "The source replay changed");
    let log = Arc::new(log);
    let count = log.ticks.len().checked_sub(1).context("Empty replay")?;
    ensure!(count > 0 && log.ticks[count].tick == count as u64, "Expected a final leave record");
    let ending = log.ending().context("No final seal")?;
    ensure!(ending.terminal_score().is_none(), "Match is decided");
    let last = log.ticks[count - 1].state_hash.context("No pre-exit hash")?;
    let mut player = ReplayPlayback::prepare(
        rt, log.clone(), source.context("No map source")?, map_hash.context("No map digest")?
    )?;
    // Hash only where the offline recorder did, and check the independent
    // seal on a copy. The last same-frame leave must never enter live play.
    for (i, entry) in log.ticks[..count].iter().enumerate() {
        ensure!(entry.tick == (i+1) as u64, "Missing frame {}", i+1);
        if i % 1500 == 0 {
            std::fs::write("restore-progress.txt", format!("{i}/{count}"))?;
        }
        // Restore recurrent memory, map exploration and the decision clock
        // from the opponent's own views. Recorded commands drive both seats.
        ensure!(ra_arena_vera::opponent::tick(generation, &mut rt.simulation, &rt.resources.rules, false),
                "Opponent failed at frame {i}");
        rt.simulation.hash_state_every(if entry.state_hash.is_some() {
            NonZeroU64::MIN
        } else { NonZeroU64::MAX });
        player.advance(rt, &mut FrameEffects::empty())?.context("Replay ended early")?;
    }
    ensure!(rt.simulation.session().tick() == count as u64 && rt.simulation.state_hash() == last,
            "Pre-exit world differs");
    let mut exit = SimRuntime { simulation: rt.simulation.clone(), resources: rt.resources.clone() };
    exit.simulation.hash_state_every(NonZeroU64::MIN);
    player.advance(&mut exit, &mut FrameEffects::empty())?.context("Missing leave")?;
    player.verification(&exit)?;
    drop(player);
    let mut branch = Arc::into_inner(log).context("Replay is still in use")?;
    branch.ticks.pop();
    branch.finish(&rt.simulation);
    rt.simulation.hash_state_every(super::play_hash_interval(false));
    std::fs::write("restore-progress.txt", format!("ready {count} {last:016x}"))?;
    Ok(branch)
}
