"""Scheduling and certification tests independent of the local CPU and game assets."""
from dataclasses import asdict
from pathlib import Path
import os
import struct
from tempfile import TemporaryDirectory
import time
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import intel_sim as ix
import monitor


MACHINE = dict(name="test hybrid CPU", physical=16, fast=8, affinity=list(range(24)))


def sample(plan, seconds):
    return dict(**asdict(plan), games=32, seconds=seconds, frames=86016, proof="a" * 64)


class IntelTrials(TestCase):
    def test_hybrid_and_restricted_process(self):
        # E cores first, then the two siblings of each P core. The order
        # and nonzero efficiency-class IDs should have no special meaning.
        entries = []
        for i in range(24):
            core = i if i < 8 else 8 + (i - 8) // 2
            entries.append(struct.pack("<IIIH5B13x", 32, 0, i, 0, i, core, 0, 0, 2 if i < 8 else 5))
        buf = b"".join(entries)
        self.assertEqual(ix.core_counts(buf, range(24)), (16, 8))
        self.assertEqual(ix.core_counts(buf, [1, 8, 9, 10]), (3, 2))
        with self.assertRaises(ValueError):
            ix.core_counts(buf[:-1], range(24))
        plans = ix.candidates(MACHINE, 32)
        self.assertEqual(plans[0], ix.Plan(32, 2))
        self.assertEqual({p.workers for p in plans}, {8, 16, 24, 32})
        for cap in range(1, 33):
            plans = ix.candidates(MACHINE, cap)
            self.assertEqual(len(plans), len(set(plans)))
            self.assertTrue(all(1 <= p.workers <= cap for p in plans))

    def test_reverse_order_confirmation_and_rejection(self):
        grid = ix.candidates(MACHINE, 32)
        for second, accepted in [(89, True), (96, False)]:
            times = iter([100, 80, 98, 95, 90, 93, 94, second, 100])
            winner, speed, trials = ix.calibrate(grid, lambda p: sample(p, next(times)))
            self.assertEqual(winner, grid[int(accepted)])
            self.assertEqual([r["workers"] for r in trials[-2:]], [16, 32])
            self.assertAlmostEqual(speed, 200/169 if accepted else 1.0)
        best, speed, trials = ix.calibrate(grid, lambda p: sample(p, 100 if p == grid[0] else 96))
        self.assertEqual((best, speed, len(trials)), (grid[0], 1, len(grid)))

    def test_drift_partial_batches_and_invalid_cache(self):
        grid = ix.candidates(MACHINE, 32)
        trials = [sample(p, 90) for p in grid]
        with TemporaryDirectory() as tmp:
            cache = Path(tmp) / "result.json"
            ix.duel.write(cache, dict(key=MACHINE, trials=trials, selected={"workers": 999}))
            self.assertEqual(ix.cached(cache, MACHINE, grid), (grid[0], 1.0))
            self.assertIsNone(ix.cached(cache, dict(MACHINE, affinity=[1, 2]), grid))
            for change in (dict(proof="b"*64), dict(games=31), dict(frames=100),
                           dict(threads=9), dict(seconds=0), dict(seconds=float("nan"))):
                with self.assertRaises(ValueError):
                    ix.assess(grid, [dict(trials[0], **change), *trials[1:]])
            trials[-1]["seconds"] = 60
            ix.duel.write(cache, dict(key=MACHINE, trials=trials))
            self.assertIsNone(ix.cached(cache, MACHINE, grid))

    def test_interruption_respects_stop_and_preserves_runtime(self):
        with TemporaryDirectory() as tmp, patch.dict(os.environ, RAYON_NUM_THREADS="7"):
            root = Path(tmp)
            report = root / "report.json"
            (root / "STOP").touch()
            args = SimpleNamespace(workers=32, out=root)
            with (patch.object(ix, "REPORT", report), patch.object(ix, "cpu", return_value=MACHINE),
                  patch.object(ix.duel, "digest", return_value="x"),
                  patch.object(ix.train, "plan_batch", side_effect=AssertionError("launched games"))):
                ix.configure(args, dict(settings={}), time.monotonic()+60)
            self.assertEqual(os.environ["RAYON_NUM_THREADS"], "7")
            self.assertFalse(report.exists())

    def test_first_run_and_cached_resume(self):
        with TemporaryDirectory() as tmp, patch.dict(os.environ, RAYON_NUM_THREADS="2"):
            root = Path(tmp)
            report = root / "report.json"
            state = dict(version=1, history=[], settings=dict(sha="abc"))
            chosen = ix.Plan(16, 4)

            def measure(args, state, plan, cancel):
                return sample(plan, 80 if plan == chosen else 100)

            with (patch.object(ix, "REPORT", report), patch.object(ix, "cpu", return_value=MACHINE),
                  patch.object(ix.duel, "digest", return_value="x"),
                  patch.object(ix, "measure", side_effect=measure) as run):
                for v in (1, 2):
                    progress = []
                    state["version"] = v
                    args = SimpleNamespace(workers=32, batch=32, out=root, fixed=SimpleNamespace())
                    self.assertEqual(ix.configure(args, state, time.monotonic()+60, progress.append), chosen)
                    self.assertEqual(len(progress), 9 if v == 1 else 0)
                    self.assertEqual(run.call_count, 9)
                    self.assertEqual((args.workers, args.batch), (16, 32))
                    self.assertEqual(os.environ["RAYON_NUM_THREADS"], "4")
                    self.assertTrue(callable(args.fixed.dispatch))
                    self.assertFalse((root / "games").exists())

    def test_order_uses_only_committed_history_and_restores_input(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            meta = dict(version=1, sha256="policy")
            short = dict(enemy_side=9, frames_played=10000, verified=True)
            long = dict(enemy_side=6, mirror={}, frames_played=45000, verified=True)
            ix.duel.write(root / "v0001.json", dict(metrics=meta, games=[short, long]*16))
            estimates = ix.load_estimates(root, dict(history=[meta]))
            self.assertEqual(ix.load_estimates(root, dict(history=[dict(meta, sha256="other")])), {})
            jobs = [(i, None, dict(side=6 if i%2 else 9, args=["--rollout"] if i%2 else []))
                    for i in range(32)]
            order = ix.by_duration(jobs, estimates)
            self.assertEqual(order[:16], list(range(1, 32, 2)))
            fixed = SimpleNamespace(dispatch=lambda _: order)
            args = SimpleNamespace(workers=8, ice_focus=True, batch=32, fixed=fixed)
            with (patch.object(ix.train, "plan_batch", return_value=jobs),
                  patch.object(ix.train, "play_one", side_effect=lambda job: job[0])):
                self.assertEqual(ix.train.new_batch(args, {}, 1, 0), list(range(32)))

    def test_calibration_visible_as_active(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp) / "ice-remote-v0036"
            root.mkdir()
            ix.duel.write(root / "live.json", dict(phase="calibrating", pid=os.getpid(), started=time.time(),
                                                  workers=16, rayon_threads=4))
            with patch.object(monitor, "RUNS", root.parent):
                status = monitor.progress(root)
            self.assertIn(status["phase"], monitor.ACTIVE)
            self.assertEqual((status["workers"], status["rayon_threads"], status["pending"]), (16, 4, []))
