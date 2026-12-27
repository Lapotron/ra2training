//! Opt-in projector in the private Arena host. Static lattice indices come
//! from VERA, and are discarded on an engine terrain mutation or a new game.
use crate::actions::Checks;
use std::{cell::RefCell, time::Instant};
use vera20k_core::{map::cell_index::NativeCellIdentity as Id, sim::vision::cell_shroud_lattice};

#[derive(Default)]
struct Projection {
    mode: String,
    key: Option<(usize,u64,u16,u16)>,
    slots: Vec<[u32;2]>,
    result: Vec<u8>,
    delta: crate::incremental::Delta,
    shape: Vec<(u16,u16,u8,u8)>,
    calls: u64,
    maps: u64,
    cells: u64,
    elapsed_ns: u128,
}

thread_local! { static STATE: RefCell<Projection> = RefCell::default(); }

pub fn reset() {
    let mode = std::env::var("SUPERAI_ARENA_VIEW").unwrap_or_default();
    assert!(matches!(mode.as_str(), ""|"stock"|"cuda"|"check"|"cached"|"delta"|"audit"));
    STATE.with_borrow_mut(|s| *s = Projection { mode, ..Default::default() });
}

pub fn finish() {
    STATE.with_borrow_mut(|s| {
        if s.calls > 0 {
            eprintln!("arenaSight mode={} calls={} rebuilds={} cells={} elapsedNs={}",
                      s.mode,s.calls,s.maps,s.cells,s.elapsed_ns);
            if matches!(s.mode.as_str(),"delta"|"audit") {
                eprintln!("sightDelta visits={} unchanged={}",s.delta.visits,s.delta.hits);
            }
            if matches!(s.mode.as_str(),"cuda"|"check") { arena_sight::release(); }
        }
    });
}

// Output is in grid.iter order, never mapped to a different viewer. An
// unavailable viewer or disabled mode goes through the original projector.
pub fn project(checks: &Checks, destination: &mut Vec<u8>) {
    STATE.with_borrow_mut(|s| {
        if s.mode.is_empty() || s.mode == "stock" { return; }
        let t = Instant::now();
        let Some(terrain) = checks.sim.resolved_terrain() else {return};
        let Some(plane) = checks.sim.fog().by_owner().get(&checks.owner) else {return};
        let flags = plane.cell_flags();
        let (width,height) = (plane.width(),plane.height());
        if flags.is_empty() {return}
        assert_eq!(flags.len(),width as usize * height as usize);
        let key = (std::ptr::from_ref(terrain) as usize,terrain.mutation_epoch(),width,height);
        // A terrain mutation often changes occupation only. The native
        // lattice depends on packed cell coordinates, level and slope.
        let refresh = s.key != Some(key) && (s.key.is_none_or(|old|
            old.0!=key.0 || old.2!=width || old.3!=height) ||
            terrain.iter().map(|c|(c.rx,c.ry,c.level,c.slope_type)).ne(s.shape.iter().copied()));
        s.key=Some(key);
        if refresh {
            s.shape.clear();
            s.shape.extend(terrain.iter().map(|c|(c.rx,c.ry,c.level,c.slope_type)));
            let idx = |slot| {
                if let Some(Id::Real(i)) = slot {
                    let c = &terrain.cells()[i];
                    if c.rx < width && c.ry < height {
                        return c.ry as u32 * width as u32 + c.rx as u32;
                    }
                }
                u32::MAX
            };
            s.slots.clear();
            s.slots.extend(terrain.iter().map(|c| {
                let (first,next) = cell_shroud_lattice(terrain,(c.rx,c.ry));
                [idx(Some(first)),idx(next)]
            }));
            s.maps += 1;
        }
        if s.slots.is_empty() {return}
        s.result.resize(s.slots.len(),0);
        let fog = checks.sim.session().game_options().fog_of_war;
        if matches!(s.mode.as_str(),"delta"|"audit") {
            s.delta.update(&s.slots,flags,fog,refresh,&mut s.result);
        } else if s.mode == "cached" {
            let sample = |i: u32| {
                let f = flags.get(i as usize).copied().unwrap_or_default();
                (f & 1) | (u8::from(f & (if fog {2} else {1}) != 0 && f & 0x44 == 0) << 1)
            };
            for (&[a,b],dst) in s.slots.iter().zip(&mut s.result) { *dst = sample(a)|sample(b); }
        } else {
            arena_sight::classify(&s.slots,flags,fog,refresh,&mut s.result);
        }
        s.elapsed_ns += t.elapsed().as_nanos();
        s.calls += 1;
        s.cells += s.slots.len() as u64;
        if matches!(s.mode.as_str(),"check"|"audit") {
            for (cell, &actual) in terrain.iter().zip(&s.result) {
                let cpu = crate::contacts::ground_sight(checks.sim,checks.owner,cell.rx,cell.ry);
                let expected = u8::from(cpu.explored) | (u8::from(cpu.visible)<<1);
                assert_eq!(actual,expected,"visible cell mismatch at {},{}",cell.rx,cell.ry);
            }
        }
        destination.extend_from_slice(&s.result);
    });
}
