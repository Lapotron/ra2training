"""Tests for local process isolation, selection and rollback."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import arena
import sim_bench
import sim_duels
import sim_host
from duel import write


def record(mask):
    data = bytearray(56)
    data[4:8] = (56).to_bytes(4, "little")
    data[8] = 3
    data[40:48] = mask.to_bytes(8, "little")
    return data


class SpeedTests(unittest.TestCase):
    def test_balanced_cache_groups(self):
        cpus = tuple(range(32))
        groups = sim_host.parse_cache_groups(record(0xFFFF0000) + record(0xFFFF), cpus)
        self.assertEqual(groups, (cpus[:16], cpus[16:]))
        for bad in [
            b"",
            b"abc",
            record(3),
            record(15) + record(255),
            record(0xFFFF) + record(0xFFFF0000)[:-1],
        ]:
            self.assertFalse(sim_host.parse_cache_groups(bad, cpus))
        self.assertFalse(
            sim_host.parse_cache_groups(record(0xFFFF0000) + record(0xFFFF), cpus[1:])
        )
        multi = record(0xFFFF0000)
        multi[38] = 2
        self.assertFalse(sim_host.parse_cache_groups(multi + record(0xFFFF), cpus))

    def test_environment_isolation(self):
        initial = arena._env()
        exe = Path("fake-host")
        stock = sim_host.local_runner(arena.HOST, "stock4", "stock4", None)
        self.assertEqual(stock.HOST, arena.HOST)
        self.assertEqual(stock._env()["RAYON_NUM_THREADS"], "4")
        for mode, serial, n in [
            ("serial", "1", "1"),
            ("native2", "0", "2"),
            ("native4", "0", "4"),
        ]:
            r = sim_host.local_runner(exe, mode, "stock4")
            self.assertEqual(r.HOST, exe)
            self.assertIs(r.verify_replay, stock.verify_replay)
            self.assertNotEqual(r.bench_verify, r.verify_replay)
            self.assertEqual(r._env()["SUPERAI_SERIAL"], serial)
            self.assertEqual(r._env()["RAYON_NUM_THREADS"], n)
            self.assertEqual(r._env(True)["RA_ARENA_PROFILE"], "1")
        self.assertEqual(arena._env(), initial)
        self.assertIs(sim_host.runner_for(None, 0, True), arena)

    def test_stock_evaluation_and_slot_assignment(self):
        settings = {
            "mode": "native4",
            "sha256": "dummy",
            "affinity": True,
            "verify_mode": "stock4",
        }
        cpus = (tuple(range(4)), tuple(range(4, 8)))
        with (
            patch.object(sim_host, "cache_groups", return_value=cpus),
            patch.object(sim_host, "host_for", return_value=Path("dummy")),
        ):
            for i in range(8):
                r = sim_host.runner_for(settings, i, True)
                v = sim_host.runner_for(settings, i, False)
                self.assertNotEqual(r.HOST, arena.HOST)
                self.assertEqual(v.HOST, arena.HOST)
                self.assertEqual(v.subprocess.cpus, cpus[i % 2])
                self.assertIs(r.verify_replay, v.verify_replay)
                self.assertIsNot(v.subprocess, arena.subprocess)

    def test_gate(self):
        def pair(seed, post):
            def t(d):
                return {
                    "wall_s": d,
                    "advance_s": d / 4,
                    "play_s": d / 2,
                    "verify_s": d / 2,
                }

            return {
                "frames": 100,
                "seed": seed,
                "map": "dune" if seed == 20000075 else "ice",
                "stock": t(1),
                "test": t(post),
            }

        rows = [pair(s, 0.9) for s in sim_duels.SEEDS]
        self.assertTrue(sim_duels.summary(rows)["accepted"])
        self.assertAlmostEqual(sim_duels.summary(rows)["after_fps"], 400 / 3.6)
        with self.assertRaises(ValueError):
            sim_duels.summary(rows[:-1])
        with self.assertRaises(ValueError):
            sim_duels.summary(rows[:3] + [rows[0]])
        self.assertFalse(
            sim_duels.summary([pair(s, 0.99) for s in sim_duels.SEEDS])["accepted"]
        )
        self.assertFalse(
            sim_duels.summary(
                [pair(s, 0.1 if s == 20000075 else 1.01) for s in sim_duels.SEEDS]
            )["accepted"]
        )
        self.assertIn("per-duel", sim_duels.summary(rows)["measure"])
        for bad in [0, -1, float("nan"), float("inf"), 1.5]:
            rows[0]["test"]["verify_s"] = bad
            with self.assertRaises(ValueError):
                sim_duels.summary(rows)

    def test_legacy_allowlist(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "proof.json"
            write(path, {"mode": "stock4", "verify_mode": "stock4"})
            with self.assertRaisesRegex(ValueError, "Unrecognized"):
                sim_host.approved(path)

    def test_launch_binding(self):
        with patch.object(sim_host, "digest", side_effect=str):
            module = sim_host.local_runner(
                Path("native-test.exe"), "serial", "stock4", (3, 7)
            )
            ref = sim_host.binding(module)
            self.assertEqual(ref["verify"]["host"], str(arena.HOST))
            self.assertEqual(ref["play"]["host"], "native-test.exe")
            for k, n in (("play", "1"), ("verify", "4")):
                self.assertEqual(ref[k]["env"]["RAYON_NUM_THREADS"], n)
                self.assertEqual(ref[k]["cpus"], [3, 7])

    def test_execution_evidence(self):
        with (
            TemporaryDirectory() as tmp,
            patch.object(sim_duels.benchmark, "_evidence", return_value={}),
        ):
            out = Path(tmp)
            (out / "match/engine").mkdir(parents=True)
            write(
                out / "match/pipeline-1.json",
                {
                    "wallMs": 2100,
                    "encodeMs": 2,
                    "decideMs": 3,
                    "filterMs": 4,
                    "botObservationBytes": 512,
                },
            )
            log = out / "match/engine/round-1.stderr.log"
            log.write_text("veraPipeline advanceMs=1500 replyWaitMs=200")
            for filename in ("timing.txt", "choice.txt", "steps.dat"):
                (out / filename).touch()
            binding = {"env": {"RAYON_NUM_THREADS": "4"}}
            record = {
                "binding": binding,
                "plan": "planhash",
                "slot": 1,
                "clock_ns": [0, 3_000_000_000, 4_000_000_000],
                "timing": sim_duels.timing_evidence(out),
            }
            write(out / "execution.json", record)
            arm = sim_duels.measurement(out, record)
            self.assertEqual(arm["verify_s"], 1)
            self.assertEqual(arm["play_s"], 2.1)
            sim_duels.check_execution(out, arm, binding, "planhash")
            for result, env, plan in [
                (arm, {}, "planhash"),
                (arm, binding, "different"),
                (dict(arm, wall_s=3.5), binding, "planhash"),
                (dict(arm, verify_s=1.9), binding, "planhash"),
            ]:
                with self.assertRaises(ValueError):
                    sim_duels.check_execution(out, result, env, plan)
            log.write_text("veraPipeline advanceMs=1100 replyWaitMs=200")
            with self.assertRaises(ValueError):
                sim_duels.check_execution(out, arm, binding, "planhash")

    def test_plan_binds_cpu_topology_and_mode(self):
        groups = ((0, 2, 4, 6), (1, 3, 5, 7))
        with (
            patch.object(sim_host, "cache_groups", return_value=groups),
            patch.object(sim_bench, "original", return_value=(Path("."), {})),
            patch.object(sim_host, "digest", side_effect=str),
            patch.object(sim_duels, "digest", side_effect=str),
        ):
            plan = sim_duels.plan(arena.HOST, "stock4", True, "stock4")
            self.assertEqual(plan, json.loads(json.dumps(plan)))
            for i, pair in enumerate(plan["pairs"]):
                self.assertEqual(pair["test"]["play"]["cpus"], list(groups[i % 2]))
                self.assertEqual(pair["stock"]["play"]["cpus"], [])
            self.assertNotEqual(
                plan, sim_duels.plan(arena.HOST, "stock", True, "stock4")
            )

    def test_invalid_modes_and_digest(self):
        with self.assertRaises(ValueError):
            sim_host.local_runner(arena.HOST, "stock", "native2")
        with self.assertRaises(ValueError):
            sim_host.host_for("../candidate")
