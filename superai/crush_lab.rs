// Paired, unranked VERA20K drills. Only observable pre-order geometry goes to the student.
use ra_arena_vera::{config::MatchConfig, contacts::in_world, launch};
use std::{env, path::Path};
use vera20k_core::sim::{
    command::{Command, CommandEnvelope},
    world::{FrameEffects, Simulation, TickLane},
};

fn hp(s: &Simulation, id: u64) -> i32 {
    if !s.entities().get(id).is_some_and(|e| in_world(s, id, e)) {
        return 0;
    }
    s.entities().health(id).map_or(0, |h| h.current().max(0))
}

fn main() {
    let args = env::args().collect::<Vec<_>>();
    let cfg: MatchConfig = serde_json::from_slice(&std::fs::read(&args[2]).unwrap()).unwrap();
    let mut game = launch::launch(Path::new(&args[1]), &cfg).unwrap();
    let rt = &mut game.scene.runtime;
    let clean = rt.simulation.clone();
    let [us, them] = [game.owners[0], game.owners[1]];
    println!("tank,foot,x,y,dx,dy,n,depth,width,stance,method,kills,hp,first,cost,arrived");
    for arg in std::io::stdin().lines() {
        let line = arg.unwrap();
        let a: Vec<_> = line.split_whitespace().collect();
        let num = |i: usize| a[i].parse::<i32>().unwrap();
        let (tank, foot, x, y, dx, dy, n, depth, width, stance) = (
            a[0],
            a[1],
            num(2),
            num(3),
            num(4),
            num(5),
            num(6),
            num(7),
            num(8),
            num(9),
        );
        let cell = |dist: i32, offset: i32| {
            (
                (x + dist * dx - offset * dy) as u16,
                (y + dist * dy + offset * dx) as u16,
            )
        };
        let exit = cell(n + depth, 0);
        let mut pair = Vec::new();
        for method in 0..2 {
            rt.simulation = clean.clone();
            let rules = &rt.resources.rules;
            let Some(t) = rt
                .simulation
                .spawn_object(tank, us, x as u16, y as u16, 0, rules)
            else {
                break;
            };
            let mut enemies = Vec::new();
            let mut cmds = Vec::new();
            for j in 0..depth + width - 1 {
                let (ex, ey) = if j < depth {
                    cell(n + j, 0)
                } else {
                    cell(n, if j == depth { 1 } else { -1 })
                };
                let kind = match (foot, j) {
                    ("SCREEN", 0) => "E1",
                    ("SCREEN", _) => "GGI",
                    _ => foot,
                };
                let Some(e) = rt.simulation.spawn_object(kind, them, ex, ey, 0, rules) else {
                    break;
                };
                enemies.push(e);
                if stance == 1 && matches!(kind, "E1" | "GGI") {
                    cmds.push(CommandEnvelope::new(
                        them,
                        1,
                        Command::ToggleInfantryDeploy { entity_id: e },
                    ));
                } else if stance == 2 {
                    cmds.push(CommandEnvelope::new(
                        them,
                        1,
                        Command::Attack {
                            attacker_id: e,
                            target_id: t,
                        },
                    ));
                }
            }
            if enemies.len() != (depth + width - 1) as usize {
                break;
            }
            let initial = hp(&rt.simulation, t);
            let mut first = 129;
            let mut area = 0.0;
            let mut arrived = false;
            let mut admitted = true;
            for f in 0..144 {
                if f == 16 {
                    let cmd = if method == 1 {
                        Command::Move {
                            entity_id: t,
                            target_rx: exit.0,
                            target_ry: exit.1,
                        }
                    } else {
                        Command::Attack {
                            attacker_id: t,
                            target_id: enemies[0],
                        }
                    };
                    cmds.push(CommandEnvelope::new(us, 17, cmd));
                }
                let mut frame = rt
                    .advance_frame(
                        &cmds,
                        cfg.tick_ms,
                        TickLane::Ordinary,
                        &mut FrameEffects::empty(),
                    )
                    .unwrap();
                if !cmds.is_empty() && frame.take_admitted_commands().len() != cmds.len() {
                    admitted = false;
                    break;
                }
                cmds.clear();
                if f < 16 {
                    continue;
                }
                let s = &rt.simulation;
                if let Some(e) = s.entities().get(t) {
                    arrived |= (e.position.rx(), e.position.ry()) == exit;
                }
                let alive = enemies.iter().filter(|&&id| hp(s, id) > 0).count();
                if alive < enemies.len() {
                    first = first.min(f - 15);
                }
                // Cumulative exposure to surviving infantry plus damage to armor.
                area += alive as f32 + 5.0 * (initial - hp(s, t)) as f32 / initial as f32;
            }
            if !admitted {
                break;
            }
            let kills = enemies
                .iter()
                .filter(|&&id| hp(&rt.simulation, id) == 0)
                .count();
            let health = hp(&rt.simulation, t);
            pair.push(format!(
                "{},{method},{kills},{health},{first},{:.4},{}",
                line.replace(' ', ","),
                area / 128.0,
                arrived as u8
            ));
        }
        if pair.len() == 2 {
            println!("{}\n{}", pair[0], pair[1]);
        }
    }
}
