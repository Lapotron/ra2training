//! Offline-only opponent. This module lives in a private copy of the host, so
//! request validation and terrain projection are the same ones used in training.
use std::{
    cell::RefCell,
    fs::{File, OpenOptions},
    io::{BufReader, Write},
    process::{Child, Command as Process, Stdio},
    sync::mpsc::{sync_channel, Receiver, SyncSender},
    time::Duration,
};
use anyhow::{Context, Result, ensure};
use vera20k_core::{
    rules::ruleset::RuleSet,
    sim::{command::{Command, CommandEnvelope}, intern::InternedId, world::Simulation},
};
use crate::{
    actions::{self, Checks, Extensions, MOBILE_LANES, Scope, factory},
    protocol::{self, Reply}, view, public_rules,
};

fn log() -> Result<File> {
    Ok(OpenOptions::new().create(true).append(true).open(std::env::var("ICE_LOG")?)?)
}

fn note(text: &str) {
    if let Ok(mut out) = log() {
        let _ = writeln!(out, "{text}");
    }
}

struct Adapter {
    child: Child,
    tx: SyncSender<Vec<u8>>,
    rx: Receiver<Result<Reply>>,
}

impl Adapter {
    fn start() -> Result<Self> {
        let mut cmd = Process::new(std::env::var_os("ICE_BRIDGE").context("missing bridge")?);
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            cmd.creation_flags(0x08000000);
        }
        let mut child = cmd.stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(log()?).spawn()?;
        let mut input = child.stdin.take().context("missing input")?;
        let mut output = BufReader::new(child.stdout.take().context("missing output")?);
        let (tx, requests) = sync_channel::<Vec<u8>>(1);
        let (answers, rx) = sync_channel(1);
        std::thread::spawn(move || {
            while let Ok(packet) = requests.recv() {
                let result = (|| {
                    input.write_all(&packet)?;
                    input.flush()?;
                    protocol::read_reply(&mut output, 0)
                })();
                let failed = result.is_err();
                if answers.send(result).is_err() || failed { break; }
            }
        });
        Ok(Self { child, tx, rx })
    }

    fn decide(&self, packet: Vec<u8>) -> Result<Reply> {
        self.tx.try_send(packet).map_err(|_| anyhow::anyhow!("adapter offline"))?;
        self.rx.recv_timeout(Duration::from_secs(12)).context("opponent timed out")?
    }
}

impl Drop for Adapter {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

struct Opponent {
    owner: InternedId,
    adapter: Adapter,
    sent: u64,
    last: Option<u64>,
    map: view::ExplorationMap,
    terrain: view::TerrainMemory,
    rules: public_rules::Published,
    commit: bool,
}

impl Opponent {
    fn new(sim: &Simulation) -> Result<Self> {
        let human = sim.session().current_house().context("no local player")?;
        let slots = sim.session().start_slot_houses();
        let [left, right] = [0, 6].map(|n| slots.get(&n).copied());
        let (left, right) = (left.context("missing start 0")?, right.context("missing start 6")?);
        ensure!(left != right && (left == human || right == human), "wrong start positions");
        let owner = if human == left { right } else { left };
        ensure!(sim.houses().get(&owner).is_some_and(|h| h.is_human() && !h.multiplay_passive()),
                "opponent belongs to native AI");
        let adapter = Adapter::start()?;
        note("Iraq opponent connected");
        Ok(Self { owner, adapter, sent: 0, last: None, map: view::ExplorationMap::capture(sim),
            terrain: Default::default(), rules: Default::default(), commit: false })
    }

    fn tick(&mut self, sim: &mut Simulation, rules: &RuleSet, submit: bool) -> Result<()> {
        let frame = sim.session().tick();
        if self.last == Some(frame) { return Ok(()); }
        let first = self.last.is_none();
        self.last = Some(frame);
        let owner = self.owner;
        let mut commands = Vec::new();
        if std::mem::take(&mut self.commit) && let Some(record) = sim.encode_plan_commit_record(owner) {
            commands.push(CommandEnvelope::new(owner, frame + 1, Command::PlanningRecord { record }));
        }
        if first || frame.is_multiple_of(16) {
            let checks = Checks { sim, rules, owner };
            let ext = Extensions { superweapons: true, undeploy: true, terrain_gems: true,
                harvest_cargo: true, map_objects: true, transport_cargo: true, unit_state: true,
                observations: true, player_roster: true, own_veterancy: true, map_knowledge: true,
                public_visuals: true, strategic_movement: true, native_paths: true, ..Default::default() };
            let view = view::observe_map(&checks, self.sent, ext, Some(&mut self.terrain), &self.map);
            ensure!(!view.overflow, "observation overflow");
            let mut packet = Vec::new();
            self.rules.write_new(&mut packet, 0, &checks, &view.orders, false)?;
            protocol::write_view(&mut packet, 0, &view.tsv)?;
            let orders = match self.adapter.decide(packet)? {
                Reply::Wait => Vec::new(),
                Reply::Batch { seq, orders } => {
                    ensure!(seq == self.sent + orders.len() as u64, "invalid sequence");
                    self.sent = seq;
                    orders
                }
                _ => anyhow::bail!("unsupported reply"),
            };
            ensure!(crate::batch_shape_valid(&orders, 128), "invalid order batch");
            let mut paths = actions::paths::Batch::default();
            let planned: Vec<_> = orders.iter().filter(|o| o.kind.path()).map(|o| o.subject).collect();
            let capacity = planned.is_empty() || sim.planning_selection_has_capacity(owner, &planned);
            for order in &orders {
                if !view.offers(order) { continue; }
                if matches!(order.kind.scope(), Scope::Target | Scope::TransportTarget)
                    && !view.own.iter().any(|o| o.id == order.arg1)
                    && !view.contacts.contains(&order.arg1) { continue; }
                let command = if order.kind.path() {
                    if !capacity { continue; }
                    paths.prepare(&checks, ext, order, commands.len()).flatten()
                } else {
                    checks.validate_with(order, ext)
                };
                if let Some(command) = command {
                    commands.push(CommandEnvelope::new(owner, frame + 1, command));
                }
            }
            self.commit = paths.stage(owner, frame + 1, &mut commands, &mut Default::default());
            if first || frame.is_multiple_of(256) || (frame < 512 && !orders.is_empty()) {
                let own: Vec<_> = view.own.iter().map(|o| o.code).take(24).collect();
                let kinds: Vec<_> = orders.iter().map(|o| o.kind.name()).collect();
                note(&format!("tick={frame} orders={} queued={} own={own:?} actions={kinds:?}", self.sent, commands.len()));
            }
        }
        for &category in MOBILE_LANES {
            if factory(sim, owner, category).is_some_and(|f| f.complete_object().is_some()) {
                commands.push(CommandEnvelope::new(owner, frame + 1, Command::PlaceProducedMobile { category }));
            }
        }
        if submit { for command in commands { sim.queue_command(command); } }
        Ok(())
    }
}

thread_local! {
    static SESSION: RefCell<Option<(u64, Option<Opponent>)>> = const { RefCell::new(None) };
}

pub fn tick(generation: u64, sim: &mut Simulation, rules: &RuleSet, submit: bool) -> bool {
    SESSION.with_borrow_mut(|slot| {
        if slot.as_ref().is_none_or(|s| s.0 != generation) {
            *slot = Some((generation, match Opponent::new(sim) {
                Ok(bot) => Some(bot),
                Err(err) => { note(&format!("ERROR {err:#}")); None }
            }));
        }
        if let Some((_, Some(bot))) = slot
            && let Err(err) = bot.tick(sim, rules, submit) {
            note(&format!("ERROR {err:#}"));
            *slot = Some((generation, None));
        }
        matches!(slot, Some((_, Some(_))))
    })
}
