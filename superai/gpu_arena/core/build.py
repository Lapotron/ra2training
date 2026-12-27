"""Windows x64 build from an isolated Arena archive. No game is launched."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile

from install import attach, HERE, LAB


ARENA = HERE.parents[2] / "ra-arena"


def digest(file):
    with Path(file).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def git(*command):
    return subprocess.check_output(["git", *command], cwd=ARENA, text=True).strip()


def build():
    rev = git("rev-parse", "HEAD")
    target = LAB / "target"
    out = target / "release"
    out.mkdir(exist_ok=True, parents=True)
    library = out / "vera_sight.dll"
    host = out / "ra-arena-vera.exe"
    subprocess.run(["nvcc", "-std=c++17", "-arch=native", "-O3", "-Xcompiler",
                    "/O2,/utf-8", "--shared", HERE / "sight.cu", "-o", library],
                   cwd=out, check=True)
    # End the test's CUDA context before the offline Rust build starts.
    subprocess.run([sys.executable, "-B", HERE / "check.py", library], check=True)
    with tempfile.TemporaryDirectory(dir=LAB) as temporary:
        work = Path(temporary)
        source = work / "src"
        package = work / "arena.tar"
        git("archive", "--format=tar", "--output", package, rev, "Cargo.toml", "Cargo.lock",
            "rust-toolchain.toml", "engines/vera", "third_party/vera20k", "protocol/generated/rust",
            "examples", "tests/protocol")
        with tarfile.open(package) as archive:
            archive.extractall(source, filter="data")
        attach(source)
        env = dict(os.environ, CARGO_TARGET_DIR=str(target), RUSTFLAGS="-C target-cpu=native",
                   CARGO_PROFILE_RELEASE_CODEGEN_UNITS="16")
        subprocess.run(["cargo", "build", "--offline", "--release", "--jobs", "3",
                        "-p", "ra-arena-vera", "--bin", "ra-arena-vera"],
                       cwd=source, env=env, check=True)
        subprocess.run([host, "--version"], cwd=out, env=dict(env, SUPERAI_GPU_SIGHT="check"), check=True)
        metadata = {
            "revision": rev,
            "cargo_lock": digest(source / "Cargo.lock"),
            "build_inputs": {p.name: digest(p) for p in HERE.iterdir()
                             if p.suffix in {".py", ".rs", ".cu", ".ps1"}},
            "host": digest(host),
            "dll": digest(library),
            "cuda_arch": "native",
            "cpu": os.environ.get("PROCESSOR_IDENTIFIER"),
        }
        (out / "sight-build.json").write_text(json.dumps(metadata, indent=2), encoding="utf8")
    print(host)


if __name__ == "__main__":
    build()
