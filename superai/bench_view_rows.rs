//! rustc +1.98.0 --edition 2024 -O bench_view_rows.rs -o runtime/bench-view.exe
//! Synthetic projection microbenchmark. No game or integration traffic.
mod terrain_rows;
use std::{collections::BTreeMap, fmt::{Display, Write}, hint::black_box, time::Instant};
use terrain_rows::{Ground, Stamp};
const N: usize = 4096;

fn sample(i: usize, tick: usize) -> Stamp {
    let k = (i + 23 * tick) % 4200;
    let resource = k % 29 == 0;
    let mut zones = [1; 13];
    zones[5] = -1;
    zones[7] = if k % 131 == 0 && tick % 7 == 0 { 3 } else { 2 };
    Stamp {
        land: if resource {5} else {0},
        marks: if k % 59 == 0 { "\tobject\tTREE01".into() } else { String::new() },
        ground: Some(Ground {
            level: 2, deck: 0, blocked: (k % 61 == 0) as u8, mask: 119,
            ore: if resource { 600 - (tick % 6) as i32 * 25 } else { 0 },
            zones: Some(zones),
        }),
    }
}

fn bench<R: Eq + Display>(convert: impl Fn(Stamp) -> R) -> (f64, Vec<String>) {
    let mut memory = BTreeMap::new();
    let start = Instant::now();
    let mut all = Vec::new();
    for tick in 0..100 {
        let rows: Vec<_> = (0..N).map(|i| {
            let k = (i + 23 * tick) % 4200;
            let cell = ((k % 100) as u16, (k / 100) as u16);
            (cell, convert(black_box(sample(i, tick))))
        }).collect();
        let current: BTreeMap<_,_> = rows.into_iter().collect();
        let mut out = String::new();
        for (&(x, y), row) in &current {
            if memory.get(&(x, y)) != Some(row) { writeln!(out, "t\t{x}\t{y}\t{row}").unwrap(); }
        }
        for &(x,y) in memory.keys() {
            if !current.contains_key(&(x,y)) { writeln!(out,"r\t{x}\t{y}").unwrap(); }
        }
        all.push(out);
        memory = current;
    }
    (start.elapsed().as_secs_f64(), all)
}

fn main() {
    for i in 0..5 {
        let (before, after) = if i % 2 == 0 {
            (bench(|s| s.to_string()), bench(|s| s))
        } else {
            let after = bench(|s| s);
            (bench(|s| s.to_string()), after)
        };
        assert!(before.1 == after.1, "different serialized terrain");
        println!("eager {:.3}s lazy {:.3}s ratio {:.2}", before.0, after.0, before.0/after.0);
    }
}
