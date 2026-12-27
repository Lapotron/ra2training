"""Build a pinned private full Arena host with a selectable CUDA sight projector."""
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess

import arena
import build_view_host as base
from duel import digest, write

HERE = Path(__file__).resolve().parent
LIB = Path("engines/vera/host/src/lib.rs")
FILES = [HERE / name for name in ("build.py","build-sight.ps1","sight.cu","sight_bridge.rs","sight_host.rs","incremental.rs")]
DLL = "arena_sight.dll"


def generated():
    files = base.generated()
    root = base.git("show", f"{base.REV}:{LIB.as_posix()}") + "\n"
    root = base.change(root, "mod public_rules;", "mod public_rules;\nmod sight_host;")
    root = base.change(root, "    let exploration = cfg.map_knowledge", "    sight_host::reset();\n    let exploration = cfg.map_knowledge")
    root = base.change(root, "    let frames = sim.session().tick();",
                       "    sight_host::finish();\n    let frames = sim.session().tick();")
    view = files[base.VIEWS].decode()
    view = base.change(view, """        for c in grid.iter() {
            if p.terrain_full() { break; }""", """        let mut projection = Vec::new();
        if !seen.is_empty() { crate::sight_host::project(checks, &mut projection); }
        for (index,c) in grid.iter().enumerate() {
            if p.terrain_full() { break; }""")
    view = base.change(view, """            let sight = crate::contacts::ground_sight(sim, checks.owner, x, y);
            seen[y""", """            let sight = if projection.is_empty() {
                crate::contacts::ground_sight(checks.sim, checks.owner, x, y)
            } else {
                let bits = projection[index];
                crate::contacts::GroundSight { explored: bits & 1 != 0, visible: bits & 2 != 0 }
            };
            seen[y""")
    files.update({base.VIEWS:view.encode(), LIB:root.encode(), LIB.with_name("sight_host.rs"):(HERE/"sight_host.rs").read_bytes()})
    files[LIB] += b"mod incremental;\n"
    files[LIB.with_name("incremental.rs")] = (HERE/"incremental.rs").read_bytes()
    return files


def private():
    spec = importlib.util.spec_from_file_location("_cuda_sight_build", base.__file__)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    sha = hashlib.sha256("".join(map(digest, [*FILES, Path(base.__file__), base.ROWS])).encode())
    module.DIR = arena.RUNTIME / "gpu-arena-view" / sha.hexdigest()[:12]
    module.MASTER = module.DIR / "source"
    module.generated = generated
    module.dependencies = lambda: dict(base.dependencies(), arena_sight=module.DIR / "libarena_sight.rlib")
    # rustc needs the private rlib in its transitive search path for the
    # host's main binary too. Keep it out of Arena's shared dependency tree.
    class BuildProcess:
        check_output = staticmethod(subprocess.check_output)

        @staticmethod
        def run(command, **kwargs):
            if command[0] == "rustc":
                command = [*command, "-L", f"dependency={module.DIR}"]
            return subprocess.run(command, **kwargs)
    module.subprocess = BuildProcess
    return module


def runner():
    builder = private()
    host = builder.runner()
    if json.loads((host.parent / "cuda.json").read_bytes()) != {DLL: digest(host.with_name(DLL)), "host": digest(host)}:
        raise ValueError("Changed CUDA projector")
    return host


def build():
    builder = private()
    target = builder.output()
    if not target.exists():
        builder.DIR.mkdir(parents=True, exist_ok=True)
        generated()
        subprocess.run(["powershell", "-NoProfile", "-ExecutionPolicy","Bypass","-File", HERE / "build-sight.ps1",
                        builder.DIR], check=True)
        builder.build()
        shutil.copyfile(builder.DIR / DLL,target.with_name(DLL))
        write(target.parent / "cuda.json", {DLL: digest(target.with_name(DLL)), "host": digest(target)})
    return runner()


if __name__ == "__main__":
    print(build())
