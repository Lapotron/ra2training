//! Link to the stock Arena Rust implementation and the local CUDA DLL.
mod stock;
mod terrain;
use std::{hint::black_box, path::Path, time::Instant};
use stock::{Graph, ROWS};
use terrain::{Batch, Context};

fn fixtures<'a>(graphs: &[&'a Graph]) -> Batch {
    let mut b = Batch::default();
    pack(&mut b, graphs);
    b
}
fn pack(b: &mut Batch, graphs: &[&Graph]) {
    b.clear();
    for g in graphs {
        b.push_native(&g.classes, &g.adj, g.invalid).unwrap();
    }
}
fn compare(b: &Batch, out: &[u32], graphs: &[&Graph]) {
    for (i, g) in graphs.iter().enumerate() {
        for r in 0..ROWS {
            assert_eq!(
                b.row(out, i, r).unwrap(),
                g.labels(r),
                "{} row {}",
                g.name,
                r
            );
        }
    }
}
fn check(ctx: &mut Context, graphs: &[&Graph]) -> usize {
    let b = fixtures(graphs);
    let mut out = vec![0; b.required()];
    ctx.run(&b, &mut out).unwrap();
    compare(&b, &out, graphs);
    ctx.repeat(5).unwrap();
    out.fill(0);
    ctx.read(&mut out).unwrap();
    compare(&b, &out, graphs);
    out.len()
}
fn generated(n: usize, seed: u32) -> Graph {
    let mut state = seed;
    let mut next = || {
        state = state.wrapping_mul(1664525).wrapping_add(1013904223);
        state >> 8
    };
    let mut classes: Vec<u8> = (0..n).map(|_| (next() % 8) as u8).collect();
    if seed % 3 == 1 {
        classes.fill(0);
    }
    classes[0] = 7;
    let mut adj = vec![vec![]; n];
    for i in 1..n {
        for j in [i - 1, (next() as usize) % n, i] {
            adj[i].push(j as u32);
            adj[j].push(i as u32);
        }
    }
    Graph {
        name: format!("generated-{n}-{seed}"),
        classes,
        adj,
        invalid: if seed % 2 == 0 { 65535 } else { u32::MAX },
    }
}

fn validation(ctx: &mut Context) {
    let mut out = vec![0xdeadbeef; 200];
    for (classes, edges, invalid) in [
        (&[7, 8][..], &[][..], 65535),
        (&[7, 0][..], &[[1, 2]][..], 65535),
        (&[7, 1][..], &[[0, 0]][..], 0),
    ] {
        let mut b = Batch::default();
        b.push(classes, edges, invalid).unwrap();
        assert_eq!(ctx.run(&b, &mut out), Err(-1));
        assert_eq!(ctx.read(&mut out), Err(-3));
        assert!(out.iter().all(|&v| v == 0xdeadbeef));
    }
    let mut b = Batch::default();
    assert_eq!(b.push(&vec![0; 8193], &[], 65535), Err(-2));
    b.push(&[7, 0, 0], &[[1, 2]], 65535).unwrap();
    assert_eq!(ctx.run(&b, &mut out[..38]), Err(-2));
    assert!(out.iter().all(|&v| v == 0xdeadbeef));
    assert_eq!(ctx.repeat(1), Err(-3));
}

fn sample(f: impl FnOnce()) -> f64 {
    let start = Instant::now();
    f();
    start.elapsed().as_secs_f64() * 1e6
}
fn measure(ctx: &mut Context, name: &str, gs: &[&Graph]) {
    let mut b = fixtures(gs);
    let mut output = vec![0; b.required()];
    let (jobs, nodes, edges) = b.dimensions();
    let setup = sample(|| ctx.run(&b, &mut output).unwrap());
    compare(&b, &output, gs);
    let mut times: [Vec<f64>; 4] = std::array::from_fn(|_| Vec::new());
    for trial in 0..55 {
        for j in 0..4 {
            let k = (j + trial) % 4;
            let elapsed = match k {
                0 => sample(|| {
                    for g in gs {
                        black_box(g.rows());
                    }
                }),
                1 => sample(|| ctx.run(&b, &mut output).unwrap()),
                2 => sample(|| {
                    pack(&mut b, gs);
                    ctx.run(&b, &mut output).unwrap();
                }),
                _ => sample(|| ctx.repeat(32).unwrap()) / 32.,
            };
            if trial >= 4 {
                times[k].push(elapsed);
            }
        }
    }
    ctx.read(&mut output).unwrap();
    compare(&b, &output, gs);
    print!("{name},{jobs},{nodes},{edges},{setup:.3}");
    for values in &mut times {
        values.sort_by(f64::total_cmp);
        print!(",{:.3},{:.3}", values[25], values[48]);
    }
    println!();
}

fn main() {
    for row in 0..ROWS {
        assert_eq!(stock::row_mask(row), terrain::mask(row as u32).unwrap());
    }
    let maps = stock::maps(Path::new("../yr"), Path::new("../ini/rulesmd.ini"));
    let mut ctx = Context::new(64, 131072, 400000).unwrap();
    assert!(ctx.repeat(1).is_err());
    validation(&mut ctx);
    let mut total = check(&mut ctx, &maps.iter().collect::<Vec<_>>());
    for g in &maps {
        assert!(!g.edges().is_empty());
        total += check(&mut ctx, &[g]);
    }
    let cases = [
        1, 2, 3, 31, 32, 33, 63, 64, 65, 127, 128, 129, 255, 256, 257, 513, 1025, 4095, 8192,
    ];
    for seed in 1..=4 {
        let stress: Vec<_> = cases.iter().map(|&n| generated(n, seed)).collect();
        total += check(&mut ctx, &stress.iter().collect::<Vec<_>>());
    }
    // Change class bytes with identical counts, verifying replay of a cached graph.
    let mut changed = maps[0].clone();
    total += check(&mut ctx, &[&maps[0]]);
    for round in 0..8 {
        for (i, c) in changed.classes.iter_mut().enumerate().skip(1) {
            *c = (i as u8 + round) % 8;
        }
        total += check(&mut ctx, &[&changed]);
    }
    eprintln!(
        "PASS exact stock Rust BFS vs CUDA on {total} labels twice, including on-device repeats."
    );
    println!(
        "case,games,nodes_incl_dummy,edges,capture_first_us,stock_bfs_us,stock_p95,host_us,host_p95,pack_host_us,pack_host_p95,resident_us,resident_p95"
    );
    for count in [1, 8, 32, 42] {
        measure(&mut ctx, "ice", &vec![&maps[0]; count]);
    }
    for count in [8, 32, 42] {
        let mixed: Vec<_> = (0..count).map(|i| &maps[i % maps.len()]).collect();
        measure(&mut ctx, "mixed", &mixed);
    }
}
