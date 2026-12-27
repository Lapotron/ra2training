//! Offline replay recovery. Work on a separate simulation in short slices
//! so Windows can repaint and process close events while checking the prefix.
use std::{cell::{Cell, RefCell}, num::NonZeroU64, path::Path, sync::Arc, time::{Duration, Instant}};
use anyhow::{Context, Result, ensure};
use crate::sim::{
    command::{Command, CommandEnvelope, EXIT_OPCODE},
    replay::{ReplayLog, ReplayPlayback}, runtime::SimRuntime, world::FrameEffects,
};

struct Recovery {
    rt: SimRuntime,
    player: ReplayPlayback,
    log: Arc<ReplayLog>,
    index: usize,
    generation: u64,
}

thread_local! {
    static PENDING: Cell<bool> = Cell::new(std::env::var_os("ICE_RESUME_SHA").is_some());
    static JOB: RefCell<Option<Recovery>> = const { RefCell::new(None) };
}

pub(crate) fn pending() -> bool { PENDING.with(Cell::get) }

pub(super) enum Step {
    Progress(usize, usize),
    Ready(ReplayLog),
}

fn start(
    live: &SimRuntime, generation: u64,
    source: Option<&crate::map::source::LoadedMapSource>,
    map_hash: Option<u64>,
) -> Result<Recovery> {
    let (log, hash) = ReplayLog::load_bound(Path::new("resume.json"))?;
    ensure!(hash == std::env::var("ICE_RESUME_SHA")?, "The source replay changed");
    let log = Arc::new(log);
    let count = log.ticks.len().checked_sub(1).context("Empty replay")?;
    ensure!(count > 0 && log.ticks[count].tick == count as u64, "Expected a final leave record");
    ensure!(matches!(log.ticks[count].commands.as_slice(),
        [CommandEnvelope { payload: Command::SynchronizedRecord { record }, .. }]
            if record.opcode() == EXIT_OPCODE), "Expected the recorded exit");
    ensure!(log.ending().context("No final seal")?.terminal_score().is_none(), "Match is decided");
    let mut rt = SimRuntime { simulation: live.simulation.clone(), resources: live.resources.clone() };
    let player = ReplayPlayback::prepare(
        &mut rt, log.clone(), source.context("No map source")?, map_hash.context("No map digest")?
    )?;
    Ok(Recovery { rt, player, log, index: 0, generation })
}

pub(super) fn recover(
    live: &mut SimRuntime, generation: u64,
    source: Option<&crate::map::source::LoadedMapSource>,
    map_hash: Option<u64>,
) -> Result<Step> {
    JOB.with_borrow_mut(|slot| {
        if slot.is_none() {
            *slot = Some(start(live, generation, source, map_hash)?);
        }
        let job = slot.as_mut().context("Missing recovery job")?;
        ensure!(job.generation == generation, "World changed while restoring");
        let count = job.log.ticks.len() - 1;
        let until = Instant::now() + Duration::from_millis(32);
        while job.index < count {
            let i = job.index;
            let entry = &job.log.ticks[i];
            ensure!(entry.tick == (i+1) as u64, "Missing frame {}", i+1);
            if i % 1500 == 0 {
                std::fs::write("restore-progress.txt", format!("{i}/{count}"))?;
            }
            // Rebuild recurrent memory from the bot's own views. Only the
            // recorded commands drive the simulation during this stage.
            let rt = &mut job.rt;
            ensure!(ra_arena_vera::opponent::tick(generation, &mut rt.simulation, &rt.resources.rules, false),
                    "Opponent failed at frame {i}");
            rt.simulation.hash_state_every(if entry.state_hash.is_some() {
                NonZeroU64::MIN
            } else { NonZeroU64::MAX });
            job.player.advance(rt, &mut FrameEffects::empty())?.context("Replay ended early")?;
            job.index += 1;
            if job.index < count && Instant::now() >= until {
                return Ok(Step::Progress(job.index, count));
            }
        }
        let Recovery { mut rt, mut player, log, .. } = slot.take().context("Lost replay")?;
        let last = log.ticks[count - 1].state_hash.context("No pre-exit hash")?;
        ensure!(rt.simulation.session().tick() == count as u64 && rt.simulation.state_hash() == last,
                "Pre-exit world differs");
        // The forced exit is verified on a copy and never sent to the live world.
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
        *live = rt;
        PENDING.with(|p| p.set(false));
        Ok(Step::Ready(branch))
    })
}
