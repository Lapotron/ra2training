"""Export the active Ice league to a clean Windows x64 machine, without pausing it."""
import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import os
import re
import shutil
import subprocess
import sys
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

ROOT = Path(__file__).resolve().parent
WORK = ROOT.parent
OUTPUT = WORK / "Windows-Transfer"
RUN = ROOT / "runs/ice-pairs"
RUNTIME = ROOT / "runtime"


def sha(path):
    with path.open("rb") as fp:
        return hashlib.file_digest(fp, "sha256").hexdigest()


def check(path, expected):
    if sha(path) != expected.lower():
        raise ValueError(f"Digest mismatch for {path}")


@contextmanager
def archive(path):
    temp = path.with_name(path.name + ".partial")
    print("Writing", path, flush=True)
    with ZipFile(temp, "w", compression=ZIP_DEFLATED, compresslevel=1, strict_timestamps=False) as z:
        yield z
        if len(z.namelist()) != len(set(name.casefold() for name in z.namelist())):
            raise ValueError("Duplicate files")
    temp.replace(path)
    print(path.name, path.stat().st_size, "bytes", flush=True)


def files(folder):
    if not folder.is_dir():
        raise FileNotFoundError(folder)
    for parent, dirs, names in os.walk(folder):
        dirs[:] = sorted(d for d in dirs if d not in ("__pycache__", ".git"))
        for name in sorted(names):
            if not name.endswith((".pyc", ".pyo")):
                yield Path(parent, name)


def redist():
    where = Path(os.environ["ProgramFiles(x86)"]) / "Microsoft Visual Studio/Installer/vswhere.exe"
    vs = Path(subprocess.check_output([where, "-latest", "-products", "*", "-requires",
              "Microsoft.VisualStudio.Component.VC.Tools.x86.x64", "-property", "installationPath"],
              text=True).strip())
    folder = sorted((vs / "VC/Redist/MSVC").glob("*/x64"))[-1]
    for kind in ("CRT", "OpenMP"):
        yield from sorted(folder.glob(f"Microsoft.VC*.{kind}/*.dll"))


def platform_files(z):
    # Create a standalone Python home. A pyvenv.cfg would point back to this PC.
    dest = Path("superai/.venv/Scripts")
    base = Path(sys.base_prefix)
    site = ROOT / ".venv/Lib/site-packages"
    dlls = list(redist())
    if "msvcp140.dll" not in {d.name.lower() for d in dlls}:
        raise FileNotFoundError("Missing x64 redistributable")
    for f in dlls:
        z.write(f, dest / f.name)
    for filename in ("python.exe", "pythonw.exe", "python312.dll", "python3.dll", "LICENSE.txt"):
        z.write(base / filename, dest / filename)
    for d in ("Lib", "DLLs", "tcl"):
        for f in files(base / d):
            rel = f.relative_to(base)
            if rel.parts[:2] != ("Lib", "site-packages"):
                z.write(f, dest / rel)
    for f in files(site):
        rel = f.relative_to(site)
        if rel.parts[:2] == ("torch", "include") or f.suffix.lower() == ".lib":
            continue
        z.write(f, dest / "Lib/site-packages" / rel)
    dotnet = RUNTIME / "dotnet"
    for entry in ("dotnet.exe", "LICENSE.txt", "ThirdPartyNotices.txt", "host", "shared/Microsoft.NETCore.App/8.0.34"):
        child = dotnet / entry
        for f in files(child) if child.is_dir() else [child]:
            z.write(f, f.relative_to(WORK))


def export_base(output):
    output.mkdir(exist_ok=True, parents=True)
    with archive(output / "NVIDIA.zip") as z:
        platform_files(z)
    with archive(output / "Game-data.zip") as z:
        manifest = RUNTIME / "archives.json"
        z.write(manifest, manifest.relative_to(WORK))
        for entry in json.loads(manifest.read_bytes()):
            name = entry["File"]
            if name != Path(name).name:
                raise ValueError("Invalid game archive")
            f = RUNTIME / "yr" / name
            check(f, entry["Hash"])
            z.write(f, f.relative_to(WORK))


def add(z, f):
    if f.is_symlink() or f.is_junction() or f.resolve(strict=True) != f:
        raise ValueError(f"Unexpected link {f}")
    info = ZipInfo.from_file(f, f.relative_to(WORK))
    info.compress_type = ZIP_DEFLATED
    info._compresslevel = 1
    with f.open("rb") as src, z.open(info, "w") as dst:
        shutil.copyfileobj(src, dst, length=1 << 20)


def read(f):
    return json.loads(f.read_bytes())


def snapshot():
    data = (RUN / "state.json").read_bytes()
    state = json.loads(data)
    v = state["version"]
    if not 1 <= v <= 9999 or len(state["history"]) != v or state["history"][-1]["version"] != v:
        raise ValueError("Incomplete Ice journal")
    for ext, key in (("pt","checkpoint_sha256"), ("bin","sha256"), ("book","book_sha256")):
        check(RUN / f"v{v:04}.{ext}", state[key])
    return data


def game_folders(root, version, doc, metrics):
    rows = doc["games"]
    folders = [Path(r["out"]) for r in rows]
    if (doc["metrics"] != metrics or metrics["version"] != version or metrics["verified_games"] != 32
            or len(rows) != 32 or len(set(folders)) != 32 or not all(r["verified"] is True for r in rows)):
        raise ValueError(f"Uncommitted or incomplete round {version}")
    for folder in folders:
        if (folder.parent != root / "games" or not re.fullmatch(fr"{version:04}-\d\d-[0-9a-f]{{6}}", folder.name)
                or folder.resolve(strict=True) != folder):
            raise ValueError(f"Unexpected game directory {folder}")
    return folders


def export_history(output, state, first=1):
    """Only immutable rounds are shared between successive exports."""
    last = state["version"]
    if not 1 <= first <= last:
        raise ValueError("Expected at least one committed round")
    path = output / f"History-{first:04}-{last:04}.zip"
    with archive(path) as z:
        for v in range(first, last+1):
            metrics = state["history"][v-1]
            doc = RUN / f"v{v:04}.json"
            folders = game_folders(RUN, v, read(doc), metrics)
            add(z, doc)
            for ext, key in (("bin","sha256"), ("book","book_sha256")):
                model = doc.with_suffix("." + ext)
                check(model, metrics[key])
                add(z, model)
            for folder in folders:
                for file in files(folder):
                    add(z, file)
            print("Saved round", v, f"({z.fp.tell()//1048576} MiB)", flush=True)
    return path


def export_engine(output):
    import anchor_check
    import arena
    import battle_host
    import paired8
    # Revalidate the original benchmark, executable lineage and optimizer parents
    # here, before discarding the build machines' compiler trees and topology.
    paired8.parent()
    binding = battle_host.binding(0)
    host, expected, _ = battle_host._approved()
    if binding["play"]["host"] != expected:
        raise ValueError("Invalid host")
    with archive(output / "Engine.zip") as z:
        for f in (arena.RUNNER, arena.RUNNER.with_suffix(".dll"), arena.RUNNER.with_suffix(".deps.json"),
                  arena.RUNNER.with_suffix(".runtimeconfig.json"), arena.HOST, arena.VIEWER,
                  arena.VIEWER.with_name("ra-arena-viewer-indexed.exe"), host, host.with_name("build.json"),
                  battle_host.PROOF, arena.PLAYER, RUN / "v0000.bin", RUN / "v0000.book",
                  ROOT / "runs/ice-8m/v0003.bin"):
            add(z, f)
        for actor in (paired8.ACTOR, RUNTIME / "campaign-io/32d343fab0/frontier-io.exe"):
            for f in (actor, actor.with_name("field.json"), actor.with_name("ra_arena_bot.hpp")):
                add(z, f)
        for name in ("ice-rapid", "ice-selfplay"):
            folder = ROOT / "runs" / name
            add(z, folder / "state.json")
            add(z, folder / "v0003.pt")
            for number in ([3] if name == "ice-rapid" else [1,2,3]):
                for ext in ("bin","book","json"):
                    add(z, folder / f"v{number:04}.{ext}")
        for name, digest in anchor_check.SOURCES:
            doc = ROOT / f"runs/{name}/v0003.json"
            check(doc, digest)
            if name != "ice-rapid":
                add(z, doc)
            win, = [g for g in read(doc)["games"] if g["kind"] == "brutal" and g["score"] == 1]
            folder = doc.parent / "games" / Path(win["out"]).name
            for f in files(folder):
                add(z, f)
        for f in files(ROOT / "runs/gem-play/v0016-530400008-5498c638"):
            add(z, f)


def launcher(script):
    return ("\r\n".join((
        "@echo off","setlocal",r'cd /d "%~dp0superai" || exit /b 1',
        r'set "PATH=%CD%\.venv\Scripts;%PATH%"',
        r'".venv\Scripts\python.exe" -E -s -B -u ' + script,
        'set "code=%errorlevel%"','if not "%code%"=="0" if not defined ICE_INSTALL pause',
        'exit /b %code%', ''))).encode("ascii")


def export_current(output, raw, committed):
    import map_memory
    import gem_replays
    state = json.loads(raw)
    v = state["version"]
    marker = dict(source_root=str(ROOT), version=v, committed_ns=committed,
                  checkpoint=state["checkpoint_sha256"])
    scripts = {"Train-Remote": "remote_start.py train %*", "Check-Remote": "remote_start.py check",
               "Train-Map":"map_league.py %*", "Watch-Map":"map_trial.py --practice --watch %*",
               "Recover-Remote": "remote_start.py recover %*", "Monitor": "monitor.py --open --port 8766"}
    with archive(output / "Ice.zip") as z:
        for name, command in scripts.items():
            z.writestr(name + ".cmd", launcher(command))
        z.writestr("Pause.cmd", b'@echo off\r\necho Pause requested>"%~dp0superai\\runs\\ice-pairs\\STOP"\r\n'
                   b'if exist "%~dp0superai\\runs\\ice-map" echo Pause requested>"%~dp0superai\\runs\\ice-map\\STOP"\r\n')
        z.writestr("superai/runtime/windows-transfer.json", json.dumps(marker, indent=2))
        z.writestr("superai/runs/ice-pairs/state.json", raw)
        add(z, RUN / f"v{v:04}.pt")
        controller = RUNTIME / "campaign-io/175547c519"
        for name in ("frontier-io.exe","field.json","ra_arena_bot.hpp"):
            add(z, controller/name)
        memory = map_memory.current()
        if memory is None:
            raise RuntimeError("Missing practice survey")
        add(z,memory)
        journal = (map_memory.ROOT/"current.json").read_bytes()
        if json.loads(journal)["sha256"] != memory.stem:
            raise RuntimeError("Survey advanced during export. Retry.")
        z.writestr("superai/runs/map-memory/current.json",journal)
        for root in sorted((ROOT/"runs/gem-play").glob("v*-*")):
            if not (root/"receipt.json").is_file():
                continue
            receipt = read(root/"receipt.json")
            if receipt.get("mode")=="map" and receipt["version"]<=v and receipt.get("prior"):
                gem_replays.recorded(ROOT/"runs", root.name)
                for part in files(root):
                    if part.name != "viewer.log":
                        add(z, part)
        # Keep the full list of previously allocated evaluation seeds.
        for f in sorted((ROOT / "runs/field-trials").glob("*/plan.json")):
            add(z, f)
        for f in sorted((RUN / "evaluations").glob("v*.json")):
            record = read(f)
            if record["version"] <= v:
                folder = Path(record["root"])
                if folder.parent != ROOT / "runs/field-trials" or not re.fullmatch("[0-9a-f]{10}", folder.name):
                    raise ValueError("Unexpected field-trial directory")
                check(folder / "plan.json", record["plan_sha256"])
                add(z, f)
                for part in files(folder):
                    if part != folder / "plan.json":
                        add(z, part)
        for f in sorted(ROOT.glob("*.py")):
            if not f.name.startswith("test_") and f.name != "remote_pack.py":
                add(z, f)
        for sub in ("agent", "web/vendor"):
            for f in files(ROOT / sub):
                add(z, f)
        for name in ("index.html","style.css","app.js","guide.js"):
            add(z, ROOT / "web" / name)
        for name in ("01-Install.cmd","README.txt"):
            if name.endswith(".txt"):
                z.write(ROOT / "windows" / name, name)
            text = (ROOT / "windows" / name).read_text(encoding="utf-8")
            dest = output / name
            dest.write_text(text, encoding="utf-8", newline="\r\n")


def describe(path):
    with ZipFile(path) as z:
        total = sum(i.file_size for i in z.infolist())
    return dict(name=path.name, bytes=path.stat().st_size, expanded=total, sha256=sha(path))


BASE = ("NVIDIA.zip", "Game-data.zip", "Engine.zip")


def publish(output, history, completed, prior=None):
    journal = RUN / "state.json"
    for _ in range(4):
        committed = journal.stat().st_mtime_ns
        raw = snapshot()
        if journal.stat().st_mtime_ns == committed:
            break
    else:
        raise RuntimeError("Journal changed during export. Retry after this round.")
    state = json.loads(raw)
    v = state["version"]
    if v < completed or (prior and state["history"][completed-1]["sha256"] != prior["policy"]):
        raise ValueError("The source league changed branches")
    if completed < v:
        history.append(export_history(output, state, completed + 1).name)
    export_current(output, raw, committed)
    entries = [describe(output / name) for name in (*BASE, *history, "Ice.zip")]
    manifest = dict(format=1, version=v, exported=datetime.now(timezone.utc).isoformat(),
                    checkpoint=state["checkpoint_sha256"], policy=state["sha256"],
                    games=v * 32, files=entries)
    temp = output / "manifest.tmp"
    temp.write_text(json.dumps(manifest, indent=2), encoding="ascii")
    temp.replace(output / "manifest.json")
    print(f"Ready at {output} / v{v:04} / {v*32} committed games", flush=True)


def refresh(output):
    previous = read(output / "manifest.json")
    completed = 0
    history = []
    for entry in previous["files"]:
        name = entry["name"]
        if name == "Ice.zip":
            continue
        if name not in BASE:
            m = re.fullmatch(r"History-(\d{4})-(\d{4})\.zip", name)
            if not m or int(m[1]) != completed+1 or int(m[2]) < int(m[1]):
                raise ValueError("Broken history sequence")
            completed = int(m[2])
            history.append(name)
        check(output / name, entry["sha256"])
    if completed != previous["version"] or completed < 1:
        raise ValueError("Expected complete history")
    publish(output, history, completed, previous)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    output = args.output.resolve()
    if (output / "manifest.json").is_file():
        refresh(output)
    else:
        if output.exists() and any(output.iterdir()):
            raise FileExistsError("Choose an empty output directory")
        export_base(output)
        export_engine(output)
        publish(output, [], 0)


if __name__ == "__main__":
    main()
