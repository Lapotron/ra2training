"""Opt-in full observations through the validated terrain cache, stock verification.

Use runner(slot_index).run(...) *inside* an existing match_slots reservation.
The only change to play is the isolated Rust host. The Arena assembly, actions,
shroud rules, native opponents and independent replay verifier stay stock.
"""

from functools import lru_cache
import json
from pathlib import Path
import re
from threading import Lock

import arena
import build_v1_runner
import build_view_host
import match_slots
import sim_host
import zone_trial
from duel import RUNS, digest


PROOF = RUNS / "view-trials/b463603187/proof.json"
PROOF_SHA = "006dbfb5a7104c1d0a15f371c36447ea52b744fd643bcc18be152fc1e39ad95a"
RECEIPT = "battle-host.json"
_lock = Lock()


@lru_cache(maxsize=1)
def _approved():
    # Validate the five historical pairs once, before the first worker.
    # Their projected .NET runner and their legacy player are not deployed.
    if digest(PROOF) != PROOF_SHA:
        raise ValueError("Unexpected view benchmark")
    if (arena.RUNTIME / "windows-transfer.json").is_file():
        # The export contains the exact benchmarked binaries. No compiler,
        # previous PC's core numbering or source checkout is needed here.
        host = arena.RUNTIME / "view-host/b91bfb84d40a/39e098e2425a130e/ra-arena-vera.exe"
        build = json.loads(host.with_name("build.json").read_bytes())
        proof = json.loads(PROOF.read_bytes())
        expected = proof["host"]
        if (build["stock"] != build_view_host.STOCK or build["sha256"] != expected
                or digest(host) != expected or len(proof["pairs"]) != 5
                or any(p["candidate"]["binding"]["play"]["host"] != expected for p in proof["pairs"])):
            raise ValueError("Transferred host differs from verified benchmark")
        return host, expected, dict(mode="stock4", verify_mode="stock4", affinity=False)
    build = zone_trial.approved(PROOF)
    if build["sha"] != PROOF_SHA or not build.get("host_sha"):
        raise ValueError("Missing exact view host")
    return Path(build["host"]), build["host_sha"], sim_host.settings()


def _binding(module, expected):
    current = sim_host.binding(module)
    if (module.RUNNER != arena.RUNNER or module.verifier.HOST != arena.HOST
            or current["play"]["host"] != expected
            or current["verify"]["host"] != build_view_host.STOCK
            or current["runner"] != build_v1_runner.STOCK["RaArena.exe"]
            or current["assembly"] != build_v1_runner.STOCK["RaArena.dll"]):
        raise ValueError("Unexpected view, verifier or Arena executable")
    return current


def _profile(out, frames):
    pipe = json.loads((out / "match/pipeline-1.json").read_bytes())
    log = out / "match/engine/round-1.stderr.log"
    with log.open(encoding="utf-8") as stream:
        line = next((s for s in stream if s.startswith("veraPipeline ")), "")
    counters = dict(re.findall(r"([a-zA-Z]+)=([0-9.]+)", line))
    if (pipe.get("learnerViews", 0) or int(counters["frames"]) != frames
            or not 0 < float(counters["viewMs"]) <= float(counters["wallMs"])
            or pipe["botObservationBytes"] <= 0 or pipe["decisions"] <= 0):
        raise ValueError("Missing full-view profile")
    return dict(decisions=pipe["decisions"], observation_bytes=pipe["botObservationBytes"],
                play_ms=pipe["wallMs"], view_ms=float(counters["viewMs"]),
                advance_ms=float(counters["advanceMs"]), wait_ms=float(counters["replyWaitMs"]))


class _Runner:
    def __init__(self, slot, module, expected):
        self.slot = slot
        self.engine = module
        self.expected = expected

    def __getattr__(self, name):
        # In particular, expose the original verifier, not a wrapped copy.
        return getattr(self.engine, name)

    def run(self, out, p1, p2, map_name, seed, swap=False, frames=arena.FRAME_LIMIT,
            profile=True, verify=False, timeout=None, cancel=None):
        if "native-vera" in (p1["bot"], p2["bot"]):
            raise ValueError("Adaptive VERA needs its own host")
        out = Path(out).resolve()
        evidence = out / RECEIPT
        if evidence.exists():
            raise FileExistsError(evidence)
        before = _binding(self, self.expected)
        cfg, _ = arena._config(p1, p2, map_name, seed, swap, frames)
        if cfg["shroud"] is not True or cfg["intervalFrames"] != 16:
            raise ValueError("Unexpected observation rules")
        result = self.engine.run(out, p1, p2, map_name, seed, swap, frames=frames,
                                 profile=profile, verify=verify, timeout=timeout, cancel=cancel)
        if (_binding(self, self.expected) != before
                or json.loads((out / "duel.json").read_bytes()) != cfg):
            raise ValueError("Arena config or executable changed during play")
        if not profile:
            before["play"]["env"]["RA_ARENA_PROFILE"] = "0"
        receipt = dict(schema=1, slot=self.slot, binding=before, proof=PROOF_SHA,
                       config=digest(out / "duel.json"), seed=seed, fault=result["fault"],
                       verified_at_return=result["verified"], frames=result["frames_played"])
        if not result["fault"]:
            manifest = json.loads((out / "match/manifest.json").read_bytes())
            actors = {name: manifest["bots"][name]["sha256"] for name in cfg["bots"]}
            if any(digest(bot["path"]) != actors[name] for name, bot in cfg["bots"].items()):
                raise ValueError("Player does not match the Arena manifest")
            receipt.update(actors=actors, state=result["stateHash"], replay=digest(arena._replay(out)))
            if result["verified"]:
                receipt["verification"] = digest(out / "verify.log")
            if profile:
                receipt["profile"] = _profile(out, result["frames_played"])
        with evidence.open("x", encoding="utf-8") as stream:
            json.dump(receipt, stream, indent=2, allow_nan=False)
        return result


def runner(slot_index):
    """Bind the private view host to the same processor group as stock."""
    if type(slot_index) is not int or slot_index not in range(match_slots.WORKERS):
        raise ValueError("Not an Arena slot")
    with _lock:
        host, expected, settings = _approved()
    stock = sim_host.runner_for(settings, slot_index, training=False)
    return _Runner(slot_index, zone_trial.projected(stock, arena.RUNNER, host), expected)


def binding(slot_index):
    """Pin the profiled worker, including its stock verifier, for a trial plan."""
    engine = runner(slot_index)
    return _binding(engine, engine.expected)
