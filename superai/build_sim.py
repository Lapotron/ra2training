"""Build an isolated local CPU-specific VERA host. Never edit the Arena checkout."""
import os
from pathlib import Path
import shutil
import subprocess
import tarfile
import tempfile

import arena
from duel import digest,write

TARGET=arena.RUNTIME/"sim-build"
PARALLEL="third_party/vera20k/src/sim/parallel.rs"
ALLOCATOR='#[global_allocator]\nstatic HEAP: mimalloc::MiMalloc = mimalloc::MiMalloc;\n'
SEQUENTIAL="""
// A match worker owns one simulation. With many matches the caller can
// complete short parallel sections before a sleeping helper wakes up.
fn serial_match() -> bool {
    static FLAG: OnceLock<bool> = OnceLock::new();
    *FLAG.get_or_init(|| std::env::var_os("SUPERAI_SERIAL").is_some_and(|v| v=="1"))
}
"""


def change(src, old, new):
    if src.count(old)!=1:
        raise RuntimeError("Unexpected Arena source near "+old[:50])
    return src.replace(old,new)


def build():
    def git(*cmd):
        return subprocess.check_output(["git",*cmd],cwd=arena.ARENA,text=True).strip()
    if git("status","--porcelain"):
        raise RuntimeError("Complete other Arena source work before taking a build snapshot")
    rev=git('rev-parse','HEAD')
    host=digest(arena.HOST)
    TARGET.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=arena.RUNTIME) as d:
        tmp=Path(d)
        folder=tmp/'src'
        package=tmp/'arena.tar'
        subprocess.run(['git','archive','--format=tar','--output',package,rev,'Cargo.toml','Cargo.lock',
                        'rust-toolchain.toml','engines/vera','third_party/vera20k',
                        'protocol/generated/rust','examples','tests/protocol'],cwd=arena.ARENA,check=True)
        with tarfile.open(package) as tar:
            tar.extractall(folder,filter='data')
        parallel=folder/PARALLEL
        src=parallel.read_text(encoding='utf8')
        src=change(src,'let helpers = if PULLING.get() {','let helpers = if serial_match() || PULLING.get() {')
        src=change(src,'    rayon::in_place_scope(|scope| {\n        scope.spawn(move |_| pooled());',
                   '    if serial_match() { pooled(); here(); return; }\n    rayon::in_place_scope(|scope| {\n        scope.spawn(move |_| pooled());')
        src=change(src,'    rayon::spawn(move || drop(value));',
                   '    if serial_match() { drop(value); } else { rayon::spawn(move || drop(value)); }')
        parallel.write_text(src+SEQUENTIAL,encoding='utf8')
        # Preserve the timestamp only for a byte-identical generated source.
        # Otherwise Cargo would rebuild the simulation after every export.
        memo=TARGET/('parallel-'+digest(parallel)+'.rs')
        if not memo.exists():
            shutil.copy2(parallel,memo)
        elif digest(memo)==digest(parallel):
            shutil.copystat(memo,parallel)
        crate=folder/'engines/vera/host'
        cargo=crate/'Cargo.toml'
        cargo.write_text(change(cargo.read_text(), '[dependencies]', '[dependencies]\nmimalloc = "=0.1.52"'),encoding='utf8')
        main=crate/'src/main.rs'
        main.write_text(main.read_text(encoding='utf8')+'\n'+ALLOCATOR,encoding='utf8')
        env=dict(os.environ,CARGO_TARGET_DIR=str(TARGET),RUSTFLAGS='-C target-cpu=native',
                 CARGO_PROFILE_RELEASE_LTO='thin',CARGO_PROFILE_RELEASE_CODEGEN_UNITS='8')
        subprocess.run(['cargo','build','--offline','--release','--jobs','3','-p','ra-arena-vera','--bin','ra-arena-vera'],
                       cwd=folder,env=env,check=True)
        binary=TARGET/'release/ra-arena-vera.exe'
        sha=digest(binary)
        directory=arena.RUNTIME/'sim-host'/sha[:16]
        directory.mkdir(parents=True,exist_ok=True)
        built=directory/binary.name
        if not built.exists():
            shutil.copyfile(binary,built)
        if digest(built)!=sha or host!=digest(arena.HOST) or git('rev-parse','HEAD')!=rev:
            raise RuntimeError("Simulator or checkout changed during build")
        write(directory/'build.json',dict(revision=rev,sha256=sha,stock=host,recipe=digest(__file__),
                                         lock=digest(folder/'Cargo.lock'),cpu=os.environ.get('PROCESSOR_IDENTIFIER')))
        print(built,flush=True)

if __name__=='__main__':
    build()
