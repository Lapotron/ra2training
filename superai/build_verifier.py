"""Build a verification-only native binary from the pinned Arena archive on Windows."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tarfile
import tempfile

import arena
from build_view_host import REV
from duel import digest, write

BASE = arena.RUNTIME / "replay-accelerator"
CACHE = arena.ROOT / "verify_knowledge.rs"
BUILD = BASE / "build.json"


def recipe():
    return {p.name: digest(p) for p in (Path(__file__), CACHE)}


def patch_archive(source):
    # Only change record preparation and scheduling in this temporary copy.
    # The independent simulation, state hasher, replay cursor, and adjudication
    # all run the pinned code. Refuse unexpected source layouts.
    sim = source / "third_party/vera20k/src/sim"
    vision = sim / "vision"
    def change(file, before, after, n=1):
        text = file.read_text(encoding="utf-8")
        if text.count(before) != n:
            raise ValueError(f"Unexpected source in {file.name}")
        file.write_text(text.replace(before, after), encoding="utf-8", newline="\n")
    mod = vision / "mod.rs"
    shutil.copyfile(CACHE, vision / CACHE.name)
    change(mod, "mod shroud_knowledge;", "mod shroud_knowledge;\nmod verify_knowledge;")
    for file in (mod, vision / "planes.rs"):
        typ = "verify_knowledge::Knowledge" if file == mod else "super::verify_knowledge::Knowledge"
        change(file, "shroud_knowledge: crate::util::synced::ChunkedVec<ShroudKnowledge>,",
              f"shroud_knowledge: {typ},")
    change(mod, "shroud_knowledge: crate::util::synced::ChunkedVec::filled(",
           "shroud_knowledge: verify_knowledge::Knowledge::filled(")
    text = mod.read_text(encoding="utf-8")
    start = text.index("        crate::util::state_hasher::hash_record_iter(", text.index("pub fn hash_cells("))
    end = text.index("        // The CellClass ground bits", start)
    change(mod, text[start:end], "        self.shroud_knowledge.write_records(hasher);\n")
    world = sim / "world/world_hash.rs"
    change(world, "parallel::alongside(", "schedule_digests(", 2)
    with world.open("a", encoding="utf8") as f:
        f.write("""
fn schedule_digests(first: impl FnOnce() + Send, second: impl FnOnce()) {
    static SERIAL: std::sync::LazyLock<bool> = std::sync::LazyLock::new(||
        std::env::var("ICE_VERIFY_SERIAL").as_deref() == Ok("1"));
    if *SERIAL {
        first();
        second();
    } else {
        parallel::alongside(first, second);
    }
}
""")
    main = source / "engines/vera/host/src/main.rs"
    change(main, "    if verb == \"--version\" {",
           '    anyhow::ensure!(verb == "verify" || verb == "--version", "Verification only");\n'
           '    if verb == "--version" {')


def build():
    rev = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=arena.ARENA, text=True).strip()
    if rev != REV:
        raise RuntimeError("Expected the pinned Arena submodule")
    BASE.mkdir(exist_ok=True, parents=True)
    target = BASE / "target"
    with tempfile.TemporaryDirectory(dir=BASE) as tmp:
        src = Path(tmp) / "src"
        archive = Path(tmp) / "arena.tar"
        subprocess.run(["git", "archive", "--format=tar", "--output", archive, REV,
                        "Cargo.toml", "Cargo.lock", "rust-toolchain.toml", "engines/vera",
                        "third_party/vera20k", "protocol/generated/rust", "examples", "tests/protocol"],
                       cwd=arena.ARENA, check=True)
        with tarfile.open(archive) as tar:
            tar.extractall(src, filter="data")
        patch_archive(src)
        env = dict(os.environ, CARGO_TARGET_DIR=str(target), RUSTFLAGS="-C target-cpu=native",
                   CARGO_PROFILE_RELEASE_CODEGEN_UNITS="16")
        subprocess.run(["cargo.exe", "+1.98.0", "build", "--release", "--offline", "--locked",
                        "--jobs", "8", "-p", "ra-arena-vera", "--bin", "ra-arena-vera"],
                       cwd=src, env=env, check=True)
    built = target / "release/ra-arena-vera.exe"
    sha = digest(built)
    binary = BASE / sha / "verify.exe"
    binary.parent.mkdir(exist_ok=True)
    if not binary.exists():
        shutil.copyfile(built, binary)
    if digest(binary) != sha or subprocess.check_output([binary, "--version"]) != subprocess.check_output([arena.HOST, "--version"]):
        raise ValueError("Incompatible verifier")
    write(BUILD, dict(revision=REV, stock=digest(arena.HOST), sha256=sha,
                      recipe=recipe(), cpu=os.environ.get("PROCESSOR_IDENTIFIER")))
    print(binary, flush=True)


if __name__ == "__main__":
    build()
