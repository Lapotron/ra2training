//! File-only replay index. The presentation world stays at its last verified
//! frame while a single worker uses the same replay cursor as stock verification.
use crate::sim::{replay::ReplayPlayback, runtime::SimRuntime, world::FrameEffects};
use anyhow::{Result, ensure, Context};
use std::sync::{Arc, mpsc, atomic::{AtomicU64, Ordering}};

pub struct Point {
    pub world: Box<SimRuntime>,
    pub cursor: ReplayPlayback,
}

impl Point {
    fn tick(&self) -> u64 {
        self.world.simulation.session().tick()
    }

    fn copy(world: &SimRuntime, cursor: &ReplayPlayback) -> Result<Self> {
        let cursor = cursor.fork_recording().context("cannot fork this replay")?;
        // Simulation::clone intentionally shares the mutable fallback cell
        // with its presentation copy. An independently advanced world needs
        // its own cell, including its occupation bits and neighbor count.
        let mut simulation=world.simulation.clone();
        simulation.bind_shared_cell_dummy(world.simulation.effective_shared_cell_dummy().fork_query_identity());
        ensure!(simulation.state_hash()==world.simulation.state_hash(), "inexact replay checkpoint");
        let world = Box::new(SimRuntime {
            simulation,
            resources: Arc::clone(&world.resources),
        });
        Ok(Self {world, cursor})
    }

    fn duplicate(&self) -> Result<Self> {
        Self::copy(&self.world, &self.cursor)
    }
}

type Request = (u64, Option<u64>);

pub struct Index {
    tx: mpsc::Sender<Request>,
    rx: mpsc::Receiver<(u64, Point)>,
    meter: Arc<AtomicU64>,
    requested: Request,
}

impl Index {
    pub fn start(world:&SimRuntime, cursor:&ReplayPlayback, end:u64, trace:bool) -> Result<Self> {
        let initial = Point::copy(world, cursor)?;
        ensure!(initial.tick() == 0 && end > 0, "missing replay origin");
        let (tx, requests) = mpsc::channel();
        let (answers, rx) = mpsc::channel();
        let meter = Arc::new(AtomicU64::new(0));
        let progress = meter.clone();
        std::thread::Builder::new().name("replay-index".into()).stack_size(16<<20).spawn(move || {
            if let Err(e) = index(initial, end, requests, answers, progress, trace) {
                log::warn!("File replay index stopped: {e:#}");
                if trace {eprintln!("timeline index failed: {e:#}");}
            }
        })?;
        Ok(Self {tx, rx, meter, requested:(0,None)})
    }

    pub fn progress(&self) -> u64 {
        self.meter.load(Ordering::Relaxed)
    }

    pub fn request(&mut self, target:Option<u64>) -> Result<Option<Point>> {
        if self.requested.1 != target {
            self.requested = (self.requested.0.wrapping_add(1),target);
            self.tx.send(self.requested).context("replay index worker unavailable")?;
        }
        loop {
            match self.rx.try_recv() {
                Ok((id,point)) if id == self.requested.0 && target == Some(point.tick()) => {
                    self.requested.1=None;
                    return Ok(Some(point))
                }
                Ok(_) => continue, // Superseded click. Never publish stale frames.
                Err(mpsc::TryRecvError::Empty) => return Ok(None),
                Err(_) => anyhow::bail!("replay worker disconnected"),
            }
        }
    }
}

fn index(initial:Point, end:u64, requests:mpsc::Receiver<Request>,
         answers:mpsc::Sender<(u64,Point)>, progress:Arc<AtomicU64>, trace:bool) -> Result<()> {
    // Hold no more than nine anchors. Revisit at most one interval once
    // indexing has reached the target. A jump preempts speculative work.
    let stride=end.div_ceil(8).max(512);
    let mut current=initial.duplicate()?;
    let mut anchors=vec![initial];
    let mut goal=None;
    let mut serial=0;
    loop {
        loop {
            match requests.try_recv() {
                Ok((id, target)) => { serial=id; goal=target; }
                Err(mpsc::TryRecvError::Empty) => break,
                Err(_) => return Ok(()),
            }
        }
        let indexed=anchors.last().unwrap().tick();
        if goal.is_none() && indexed == end {
            let Ok((id,target)) = requests.recv() else {return Ok(())};
            serial=id;
            goal=target;
            continue;
        }
        let target=goal.unwrap_or(end);
        ensure!(target<=end, "seek outside recording");
        let nearest=anchors.iter().rev().find(|a| a.tick()<=target).unwrap();
        if current.tick()>target || nearest.tick()>current.tick() {
            current=nearest.duplicate()?;
        }
        progress.store(current.tick(), Ordering::Relaxed);
        if current.tick()==target && (target!=end || !current.cursor.can_advance()) {
            if goal.is_some() {
                if answers.send((serial,current.duplicate()?)).is_err() {return Ok(())}
                goal=None;
            }
            continue;
        }
        let before=current.tick();
        current.cursor.advance(&mut current.world, &mut FrameEffects::empty())?
            .context("recording ended before requested time")?;
        let frame=current.tick();
        ensure!(frame>before || (frame==end && !current.cursor.can_advance()), "stalled at {frame}");
        if frame>indexed && ((frame==end && !current.cursor.can_advance())
                || (frame<end && frame % stride == 0)) {
            anchors.push(current.duplicate()?);
            if trace { eprintln!("timeline index={frame} anchors={}", anchors.len()); }
        }
    }
}
