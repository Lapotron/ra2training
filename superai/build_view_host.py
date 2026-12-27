"""Build a private CPU view-projection experiment, never used by the live campaign."""
import os
import shutil
import subprocess
import tarfile
from pathlib import Path

import arena
from duel import digest, write

REV = "b91bfb84d40a21e1380522c1d33c61fd32fb5ee2"
STOCK = "8c04c59ce596a0bd887dbf312a2f28138812854ebe5d3e85150358d1e50ff5e4"
DIR = arena.RUNTIME / "view-host" / REV[:12]
MASTER = DIR / "source"
VIEWS = Path("engines/vera/host/src/view.rs")
OBS = VIEWS.with_suffix("") / "observations.rs"
HOST = "ra-arena-vera"


def git(*cmd):
    return subprocess.check_output(["git", *cmd], cwd=arena.ARENA, encoding="utf8").strip()


def snapshot():
    if git("rev-parse", "HEAD") != REV or digest(arena.HOST) != STOCK:
        raise ValueError("Unexpected engine snapshot")
    if MASTER.exists():
        return
    DIR.mkdir(parents=True, exist_ok=True)
    package = DIR / "snapshot.tar"
    git("archive", "--format=tar", "--output", str(package), REV, "Cargo.toml", "Cargo.lock",
        "rust-toolchain.toml", "engines/vera", "third_party/vera20k", "protocol/generated/rust",
        "examples", "tests/protocol")
    with tarfile.open(package) as contents:
        contents.extractall(MASTER, filter="data")
    package.unlink()


def dependencies():
    deps = arena.ARENA / "target/release/deps"
    libraries = {}
    for name in ("anyhow", "ra_arena_live_replay", "serde", "serde_json", "tempfile", "vera20k_core"):
        path, = deps.glob("lib" + name + "-*.rlib")
        libraries[name] = path
    return libraries


def compile_host():
    # Link explicitly to the unmodified release simulation that built the
    # stock player. Only the private observation facade needs rebuilding.
    crate = MASTER / "engines/vera/host"
    env = dict(os.environ, CARGO_MANIFEST_DIR=str(crate), CARGO_PKG_VERSION="0.1.0", RAYON_NUM_THREADS="2")
    args = ["rustc", "+1.98.0", "--edition=2024", "--crate-name", "ra_arena_vera",
            "-C", "opt-level=3", "-C", "codegen-units=3", "-C", "link-arg=/STACK:8388608",
            "-L", "dependency=" + str(arena.ARENA / "target/release/deps")]
    for name, path in dependencies().items():
        args.extend(("--extern", name + "=" + str(path)))
    lib = str(DIR / "libra_arena_vera.rlib")
    def build(*options):
        subprocess.run([*args, *options], cwd=crate, env=env, check=True)
    build("src/lib.rs", "--crate-type=rlib", "-o", lib)
    build("src/main.rs", "--extern", "ra_arena_vera=" + lib, "-o", str(DIR / (HOST + ".exe")))
    tests = str(DIR / "tests.exe")
    build("src/lib.rs", "--test", "-C", "opt-level=1", "-o", tests)
    subprocess.run([tests, "--test-threads=2"], cwd=crate, env=env, check=True)


ROWS = Path(__file__).with_name("terrain_rows.rs")
STAMPS = VIEWS.with_suffix("") / ROWS.name


def change(data, old, new):
    if data.count(old) != 1:
        raise ValueError("Unexpected upstream source near " + old[:64])
    return data.replace(old, new)


def generated():
    v = git("show", f"{REV}:{VIEWS.as_posix()}") + "\n"
    o = git("show", f"{REV}:{OBS.as_posix()}") + "\n"
    # The typed row holds every original dynamic field. Serialize only if
    # the row differs, preserving the upstream ordering and byte caps.
    o = change(o, "(x, y): Cell, row: &mut String) {", "(x, y): Cell) -> super::terrain_rows::Ground {")
    begin = o.index("    write!(", o.index("pub(super) fn terrain"))
    end = o.index("            Z::Normal,", begin)
    kinds = o[end:o.index("        ] {", end)]
    o = o[:begin] + """    let zones = sim.zone_grid().map(|zones| [
""" + kinds + """        ].map(|kind| zones.get_zone_id_native(grid, (x, y), kind, false)
            .unwrap_or(u32::MAX) as i32));
    super::terrain_rows::Ground {
        level: cell.level, deck, blocked: u8::from(blocked), mask, ore, zones,
    }
}
"""
    v = change(v, "mod observations;", "mod observations;\nmod terrain_rows;\nuse terrain_rows::Stamp;")
    v = change(v, "pub type TerrainMemory = BTreeMap<Cell, String>;",
               "pub type TerrainMemory<R = Stamp> = BTreeMap<Cell, R>;")
    v = change(v, "let mut row = land.to_string();", "let mut row = String::new();")
    v = change(v, """        if self.observations {
            observations::terrain(self.checks, cell, &mut row);
        }
        self.cells.push((cell, row));""",
               """        let ground = self.observations.then(|| observations::terrain(self.checks, cell));
        self.cells.push((cell, Stamp { land, marks: row, ground }));""")
    v = change(v, """fn write_terrain_delta(
    writer: &mut Writer,
    memory: &mut TerrainMemory,
    cells: Vec<(Cell, String)>,""", """fn write_terrain_delta<R: fmt::Display + Eq>(
    writer: &mut Writer,
    memory: &mut TerrainMemory<R>,
    cells: Vec<(Cell, R)>,""")
    v = change(v, "let visible: TerrainMemory =", "let visible: TerrainMemory<R> =")
    v = v.replace("Vec<(Cell, String)>", "Vec<(Cell, Stamp)>")
    v = change(v, "|memory: &mut TerrainMemory, cells:", "|memory: &mut TerrainMemory<String>, cells:")
    # Do not recompute the same seat's sight twice on one immutable frame.
    # Use the stock query for every cell, including odd elevations and gaps.
    # A defeated seat never receives a map. Keep the playfield and caps intact.
    v = change(v, """        let Some(ground) = self
            .checks""", """        self.terrain_visible(cell)
    }

    fn terrain_visible(&mut self, cell @ (x, y): Cell) -> bool {
        let Some(ground) = self
            .checks""")
    v = change(v, "fn terrain(&mut self, cell @ (x, y): Cell)", "fn terrain(&mut self, cell: Cell)")
    v = change(v, "checks: &Checks, live_seat: bool) -> bool {",
               "checks: &Checks, live_seat: bool, seen: &[u8]) -> bool {")
    v = change(v, "let sight = crate::contacts::ground_sight(checks.sim, checks.owner, x, y);",
               """let flags = seen.get(y as usize * 512 + x as usize).copied().unwrap_or(0);
                let sight = if flags == 0 {
                    crate::contacts::ground_sight(checks.sim, checks.owner, x, y)
                } else {
                    crate::contacts::GroundSight { explored: flags & 1 != 0, visible: flags & 2 != 0 }
                };""")
    v = change(v, """    if let Some(grid) = sim.resolved_terrain() {
        for c in grid.iter() {
            if p.terrain_full() {
                break;
            }
            p.terrain((c.rx, c.ry));
        }
    }""", """    let mut seen = if map.is_some() && live_seat { vec![0u8; 512*512] } else { Vec::new() };
    if let Some(grid) = sim.resolved_terrain() {
        for c in grid.iter() {
            if p.terrain_full() { break; }
            let (x, y) = (c.rx, c.ry);
            if seen.is_empty() || !in_wire_bounds(x.into(), y.into()) {
                p.terrain((x, y));
                continue;
            }
            let sight = crate::contacts::ground_sight(sim, checks.owner, x, y);
            seen[y as usize * 512 + x as usize] = 4 | u8::from(sight.explored) | (u8::from(sight.visible) << 1);
            if sight.visible && !p.terrain.contains(&(x, y)) && checks.playfield(x.into(), y.into()) {
                p.terrain_visible((x, y));
            }
        }
    }""")
    v = change(v, "map.write(&mut p.writer, checks, live_seat)",
               "map.write(&mut p.writer, checks, live_seat, &seen)")
    return {VIEWS: v.encode(), OBS: o.encode(), STAMPS: ROWS.read_bytes()}


def output():
    return DIR / digest(Path(__file__))[:16] / (HOST + ".exe")


def manifest():
    files = generated()
    for name, data in files.items():
        if (MASTER / name).read_bytes() != data:
            raise ValueError(f"View implementation changed in {name}")
    if digest(arena.HOST) != STOCK or git("rev-parse", "HEAD") != REV:
        raise ValueError("Unexpected upstream engine")
    return dict(source=REV, stock=STOCK, generated={p.as_posix(): digest(MASTER / p) for p in files},
                dependencies={p.name: digest(p) for p in dependencies().values()},
                generator=digest(Path(__file__)), sha256=digest(output()))


def runner():
    import json
    target = output()
    if json.loads((target.parent / "build.json").read_bytes()) != manifest():
        raise ValueError("View host does not match its build record")
    return target


def build():
    snapshot()
    target = output()
    if target.exists():
        return runner()
    for file, data in generated().items():
        (MASTER / file).write_bytes(data)
    compile_host()
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(DIR / target.name, target)
    write(target.parent / "build.json", manifest())
    return runner()


if __name__ == "__main__":
    print(build())

