"""Private paired Rayon probe on two frozen Ice training games.

No installations or configuration writes. Work is confined to runtime/pool-threads.
"""
from concurrent.futures import ThreadPoolExecutor
import importlib.util
import json
from pathlib import Path
import re
import time
import uuid

import psutil
import arena
import campaign_io as io
from duel import digest, write
import sim_bench
import sim_host
import zone_trial


def private_runner(setting, slot, selection, threads):
    original = sim_host.runner_for(setting, slot, False)
    active = zone_trial.projected(original, Path(selection["path"]), Path(selection["host"]))
    before = sim_host.binding(active)
    if (threads not in (1, 4) or before["play"]["env"]["RAYON_NUM_THREADS"] != "4"
            or before["play"]["env"]["SUPERAI_SERIAL"] != "0"
            or before["verify"]["env"]["RAYON_NUM_THREADS"] != "4"
            or before["play"]["host"] != selection["host_sha"]
            or before["runner"] != selection["runner"] or before["assembly"] != selection["assembly"]):
        raise ValueError("Unexpected active campaign runner")
    # Import a fresh namespace, including its run() globals. Never patch a cached
    # module, mutate the process environment or override the verifier environment.
    spec = importlib.util.spec_from_file_location("_pool_threads", arena.__file__)
    private = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(private)
    for name in ("RUNNER", "HOST", "MAPS", "subprocess", "verifier", "verify_replay"):
        setattr(private, name, getattr(active, name))
    private._env = lambda profile=False: dict(active._env(profile), RAYON_NUM_THREADS=str(threads))
    before["play"]["env"]["RAYON_NUM_THREADS"] = str(threads)
    if sim_host.binding(private) != before:
        raise ValueError("Unexpected private binding")
    return private, before


def paired(root, index, reverse, actor, selection, setting):
    g, src = io.fixture(index)
    if g["map"] != "ice" or index not in io.FIXTURES:
        raise ValueError("Requires a frozen Ice training fixture")
    folder = root / str(g["seed"])

    class Pause:
        @staticmethod
        def is_set():
            return (sim_bench._Paused.is_set() or (io.CAMPAIGN / "STOP").exists()
                    or (root / "STOP").exists())

    def job(threads):
        def play(ready, slot):
            mod, binding = private_runner(setting, slot, selection, threads)
            out = folder / str(threads)
            players = io.players(g, src, out, actor)
            ready.wait()
            if Pause.is_set():
                raise InterruptedError("Probe paused")
            print(g["seed"], "start", threads, slot, flush=True)
            psutil.cpu_percent()
            started = time.time()
            r = mod.run(out, *players, g["map"], g["seed"], g["swap"], timeout=360,
                        cancel=Pause, verify=False, profile=True)
            cpu = psutil.cpu_percent()
            if r["fault"] or r["score"] != g["score"] or r["stateHash"] != g["stateHash"]:
                raise ValueError(f"Unexpected outcome at {out}")
            print(g["seed"], "play", threads, round(r["wall_s"], 2), flush=True)
            # Do not begin replay verification while the opposite arm is playing.
            ready.wait(timeout=240)
            start = time.monotonic()
            if not mod.verify_replay(out, timeout=360, cancel=Pause):
                raise ValueError(f"Stock replay failed at {out}")
            verify_s = time.monotonic() - start
            data = zone_trial.measure(out, g, src, actor, True, True)
            log = (out / "match/engine/round-1.stderr.log").read_text()
            data["advance_ms"] = float(re.search(r"^veraPipeline .*?\badvanceMs=([0-9.]+)", log, re.M)[1])
            if (sim_host.binding(mod) != binding or data["sha"] != selection["actor"]
                    or not 0 < data["advance_ms"] < data["play_ms"]):
                raise ValueError("Probe provenance changed")
            return str(threads), dict(started=started, threads=threads, slot=slot, binding=binding,
                                      wall_s=r["wall_s"], verify_s=verify_s, system_cpu_pct=cpu, data=data)
        return play

    arms = dict(sim_bench.pair(*(job(n) for n in ((1, 4) if reverse else (4, 1)))))
    a, b = arms["4"]["data"], arms["1"]["data"]
    if (any(a[k] != b[k] for k in ("observations", "trajectory", "choice", "sha"))
            or a["files"]["match/replays/round-1.json"] != b["files"]["match/replays/round-1.json"]
            or a["files"]["verify.log"] != b["files"]["verify.log"]):
        raise ValueError("Mismatched action, observation size or verification evidence")
    row = dict(seed=g["seed"], frames=g["frames_played"], stateHash=g["stateHash"], arms=arms)
    write(folder / "pair.json", row)
    print(g["seed"], "stock verified", a["play_ms"] / b["play_ms"], flush=True)
    return row


def run():
    actor = zone_trial.actor()
    selection = io.load(zone_trial.SELECTED)
    if selection != zone_trial.approved(Path(selection["proof"])):
        raise ValueError("Unapproved campaign projection")
    setting = sim_host.settings()
    root = arena.RUNTIME / "pool-threads" / uuid.uuid4().hex[:10]
    root.mkdir(parents=True)
    print(root, "waiting for two spare slots per pair", flush=True)
    with ThreadPoolExecutor(2) as pool:
        futures = [pool.submit(paired, root, i, reverse, actor, selection, setting)
                   for i, reverse in ((5, False), (0, True))]
        rows = [f.result() for f in futures]
    if selection != io.load(zone_trial.SELECTED):
        raise ValueError("Campaign projection changed")
    totals = {}
    for metric in ("play_ms", "advance_ms", "view_ms", "wait_ms"):
        by_arm = {n: sum(r["arms"][n]["data"][metric] for r in rows) for n in ("4", "1")}
        totals[metric] = dict(by_arm, speedup=by_arm["4"] / by_arm["1"])
    write(root / "report.json", dict(selection=selection, pairs=rows, totals=totals))
    print(json.dumps(totals), flush=True)


if __name__ == "__main__":
    psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    run()
