"""Run private CPU and GPU hosts on identical full, recorded Ice training games."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import re
import uuid
import importlib.util

import arena
import benchmark
import campaign_io as io
from duel import digest, write
from gpu_arena import build
import match_slots
import short_game_trial as trial
import sim_host
import terrain_pool
import zone_trial

FIXTURES = ((79,17),(79,7),(79,15))  # Yuri, Iraq and America. Previously committed training only.
ROOT = io.RUNS / "gpu-arena"
MODES = ("stock","check","cuda","cached","delta","audit")


def isolated(original, host, runner, mode, core):
    if original.HOST != arena.HOST:
        raise ValueError("Require stock verifier")
    spec = importlib.util.spec_from_file_location("_private_gpu_experiment", arena.__file__)
    local = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(local)
    local.MAPS = original.MAPS
    local.subprocess = original.subprocess
    local.HOST, local.RUNNER = host, runner
    local.verify_replay = original.verify_replay
    local.verifier = original
    def environment(profile=False):
        env = original._env(profile)
        if core:
            env.update(SUPERAI_GPU_SIGHT={"cuda":"1","check":"check","stock":"0"}[mode])
            env["SUPERAI_GPU_SIGHT_MIN"]="1"
        else:
            env.update(SUPERAI_ARENA_VIEW=mode)
        return env
    local._env = environment
    return local


def profile(out):
    log = (out / "match/engine/round-1.stderr.log").read_text(encoding="utf8")
    pipeline, = [s for s in log.splitlines() if s.startswith("veraPipeline ")]
    sight = [s for s in log.splitlines() if s.startswith("arenaSight ")]
    return dict(pipeline=pipeline, calls=sight, diagnostics=[s for s in log.splitlines()
                if re.search("gpu|cuda|sightDelta",s,re.I)])


PHASES = ("transient", "plane", "restore")


def core_execution(report, mode):
    """Accept an explicit all-zero summary as an idle probe, never as GPU work."""
    lines = [s for s in report["diagnostics"] if s.startswith("gpu_sight ")]
    if report.get("calls") or mode not in ("stock", "check", "cuda"):
        raise RuntimeError("Unexpected core experiment mode or projection activity")
    if mode == "stock":
        if lines:
            raise RuntimeError("CPU control unexpectedly issued CUDA work")
        return {}
    if not lines or not lines[-1].startswith("gpu_sight check="):
        raise RuntimeError("Missing GPU execution record")
    check = "true" if mode == "check" else "false"
    names = ["min", *(phase+key for phase in PHASES for key in ("_batches", "_cells")),
             "skipped_batches", "bytes", "pack_ns", "cuda_roundtrip_ns"]
    pattern = "gpu_sight check=" + check + "".join(f" {k}=([0-9]+)" for k in names)
    summary = re.fullmatch(pattern, lines[-1])
    if not summary:
        raise RuntimeError("Invalid GPU mode or malformed sight counters")
    info = dict(zip(names, map(int, summary.groups())))
    if info["min"] != 1 or info["skipped_batches"]:
        raise RuntimeError("Unexpected sight batch threshold or skipped work")
    first = {}
    for line in lines[:-1]:
        match = re.fullmatch(rf"gpu_sight first_phase=([012]) batch=([0-9]+) check={check} cuda_roundtrip_ns=([0-9]+)", line)
        if not match or PHASES[int(match[1])] in first:
            raise RuntimeError("Invalid or duplicate first sight launch")
        first[PHASES[int(match[1])]] = int(match[2]), int(match[3])
    for phase in PHASES:
        batches, cells = info[phase+"_batches"], info[phase+"_cells"]
        size = first.get(phase, (0, 0))[0]
        if (not batches and (cells or phase in first) or
                batches and (not size or size+batches-1 > cells or batches == 1 and size != cells)):
            raise RuntimeError(f"Inconsistent {phase} launch counts")
    total = sum(info[k+"_cells"] for k in PHASES)
    # Six u32 inputs and one u16 output per entry. Any additional transfer
    # consists of u64 alternate admissions for the restore pass.
    extra = info["bytes"] - 26*total
    elapsed = info["cuda_roundtrip_ns"]
    if (extra < 0 or extra % 8 or (extra and not info["restore_cells"])
            or bool(total) != bool(elapsed) or (not total and info["pack_ns"])
            or sum(t for _, t in first.values()) > elapsed):
        raise RuntimeError("Inconsistent sight transfers or elapsed time")
    return info


def run(modes=MODES, count=1, workers=4, core=None, repeats=1):
    terrain_pool.register()
    setting = sim_host.settings()
    actor = zone_trial.actor()
    transport = zone_trial.active(io.load(io.SELECTED))
    host = core or build.runner()
    runner = arena.RUNNER if core else Path(transport["path"])
    folder = ROOT / uuid.uuid4().hex[:10]
    folder.mkdir(parents=True)
    print("GPU vs CPU on full VERA", folder, flush=True)
    files = [actor, host, runner, runner.with_suffix(".dll"), arena.HOST, arena.RUNTIME/"archives.json",
             host.with_name("vera_sight.dll" if core else build.DLL)]
    pins = {str(p):digest(p) for p in files}
    write(folder / "plan.json",dict(modes=modes, cases=FIXTURES[:count], repeats=repeats, files=pins,
                                     frame_limit=arena.FRAME_LIMIT))

    def play(job):
        idx, repeat, mode = job
        row, model, src = trial.source(*FIXTURES[idx])
        game = folder / f"{row['seed']}-{repeat:02d}-{mode}"
        if row["map"] != "ice" or io.load(src/"duel.json")["maxFrames"] != arena.FRAME_LIMIT:
            raise ValueError("Expected standard Ice at the new frame limit")
        with match_slots.slot() as slot:
            stock = sim_host.runner_for(setting,slot,False)
            local = isolated(stock,host,runner,mode,core)
            actors = trial.setup(row, model, src, game, actor)
            r = local.run(game,*actors,row["map"],row["seed"],row["swap"],profile=True,verify=True,
                          timeout=1800,frames=arena.FRAME_LIMIT)
        if r["fault"] or not r["verified"] or not r.get("nativeBrutalVerified"):
            raise RuntimeError(f"Failed {game}: {r.get('error')}")
        report = profile(game)
        if core:
            report["simulation"] = core_execution(report, mode)
            report["gpu_work"] = bool(report["simulation"].get("bytes"))
        if not core and mode != "stock":
            entry, = report["calls"]
            matches = re.fullmatch(r"arenaSight mode=(\w+) calls=(\d+) rebuilds=(\d+) cells=(\d+) elapsedNs=(\d+)",entry)
            if (not matches or matches[1] != mode or not all(int(n)>0 for n in matches.groups()[1:])):
                raise RuntimeError("Missing projection counters")
        old = arena._results(src)
        if (r["stateHash"] != row["stateHash"] or r["score"] != row["score"]
            or r["frames_played"] != row["frames_played"] or r.get("timingFault")
            or any(r[k] != old[k] for k in ("ordersByKind","ordersSent","winner","gameTimeFrames"))
            or digest(game/"steps.dat") != digest(src/"steps.dat")
            or digest(arena._replay(game)) != digest(arena._replay(src))):
            raise RuntimeError(f"Game diverged from original at {game}")
        result = dict(mode=mode, seed=row["seed"], repeat=repeat, frame_count=r["frames_played"],
                      wall_s=r["wall_s"], report=report, verified=True, stateHash=r["stateHash"],
                      decisions=digest(game/"steps.dat"), evidence=benchmark._evidence(game))
        write(game / "receipt.json",result)
        print(mode, row["seed"], r["frames_played"], r["stateHash"], report, flush=True)
        return result

    jobs = [(i,j,m) for j in range(repeats) for i in range(count) for m in
            (modes if (i+j)%2==0 else modes[::-1])]
    with ThreadPoolExecutor(workers) as pool:
        rows = list(pool.map(play,jobs))
    if any(digest(Path(p)) != h for p,h in pins.items()):
        raise ValueError("An input changed")
    write(folder / "results.json", dict(rows=rows, plan=digest(folder/"plan.json")))
    return folder


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--modes", choices=MODES, nargs="+")
    p.add_argument("--count", type=int, default=1, choices=range(1,4))
    p.add_argument("--workers", type=int, default=4, choices=range(1,13))
    p.add_argument("--repeats", type=int, default=1, choices=range(1,11))
    p.add_argument("--core", type=Path, help="Private full simulation build with sight update kernels")
    args = p.parse_args()
    modes = args.modes or (["stock","check","cuda"] if args.core else MODES)
    if args.core and set(modes)-{"cuda","stock","check"}:
        p.error("Core host supports stock, check and cuda")
    print(run(modes,args.count,args.workers,args.core.resolve(strict=True) if args.core else None,args.repeats))
