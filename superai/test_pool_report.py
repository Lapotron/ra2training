"""Synthetic receipts only. No dependency on Arena, GPU, or running trainers."""

import json
import os
from pathlib import Path
import tempfile
import unittest

import pool_report as pool


class PoolReportTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.history = []

    def write(self, path, data, stamp=None):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data), encoding="utf-8")
        if stamp is not None:
            os.utime(path, (stamp, stamp))

    def batch(self, version, collect, jobs, workers=None):
        metrics = dict(version=version, collect_s=collect, episodes=len(jobs))
        if workers:
            metrics["workers"] = workers
        rows = []
        for i, (start, end, frames) in enumerate(jobs):
            folder = self.root / "games" / f"{version:04d}-{i:02d}-abcdef"
            seed = version * 10 + i
            row = dict(out=str(folder), seed=seed, map="ice" if not i else "dune", frames_played=frames,
                       wall_s=end - start, stateHash="abcd", status="finished", sale_attempts=["sale"] if i else [])
            self.write(folder / "duel.json", dict(seed=seed), 1700000000 + start)
            self.write(folder / "match/results.jsonl", dict(seed=seed, gameTimeFrames=frames,
                       stateHash="abcd", status="finished"), 1700000000 + end)
            # A delayed verification should never move the simulated game's finish.
            self.write(folder / "result.json", row, 1700000000 + end + (50 if i else 0))
            rows.append(dict(row, army_progress=0))
        self.write(self.root / f"v{version:04d}.json", dict(metrics=metrics, games=rows))
        self.history.append(metrics)
        self.write(self.root / "state.json", dict(version=version, history=self.history))

    def test_collection_denominator_and_tail_windows(self):
        self.batch(52, 12, [(0, 8, 160), (2, 4, 10), (4, 5, 15)])
        report = pool.report(self.root)
        first, = report["batches"]
        self.assertEqual(first["fps"], 185 / 12)
        self.assertEqual(first["mean_concurrency"], 11 / 12)
        self.assertEqual(first["fps_per_busy_game"], 185 / 11)
        self.assertEqual(first["occupancy"], 11 / 96)
        self.assertEqual(first["by_map"]["dune"]["frames"], 25)
        self.assertEqual(first["sale_games"], 2)
        w = first["windows"]
        self.assertEqual(w["q2"]["completed_frames"], 10)
        self.assertEqual(w["q4"]["occupancy"], 1 / 8)
        self.assertEqual(w["drain"]["occupancy"], 5 / 32)
        self.assertEqual(w["drain"]["completed"], 2)
        self.assertEqual(sum(w[k]["game_s"] for k in ("q1", "q2", "q3", "q4")), 11)
        self.assertIn("v52", pool.format_table(report))

    def test_pool_groups_are_weighted_and_ignore_uncommitted_games(self):
        self.batch(52, 12, [(0, 8, 160)])
        self.batch(53, 6, [(1, 6, 60)])
        self.batch(54, 2, [(0, 2, 10)])
        self.batch(55, 8, [(0, 8, 640)], workers=32)
        self.batch(56, 5, [(0, 2, 64)], workers=16)
        self.write(self.root / "v0057.json", {"partial": True})
        a, b, c = pool.report(self.root)["groups"]
        self.assertEqual(a["fps"], 230 / 20)
        self.assertEqual(a["windows"]["drain"]["occupancy"], 1 / 8)
        self.assertEqual((b["workers"], b["fps"]), (32, 80))
        self.assertAlmostEqual(b["fps_change_fraction"], 80 / (230 / 20) - 1)
        self.assertEqual(c["workers"], 16)
        self.assertEqual(len(pool.report(self.root, through=54)["groups"]), 1)

    def test_changed_timestamps_hide_only_the_estimates(self):
        self.batch(52, 12, [(0, 8, 160)])
        os.utime(self.root / "games/0052-00-abcdef/duel.json", (1700043210, 1700043210))
        report = pool.report(self.root)
        self.assertIsNone(report["groups"][0]["windows"])
        self.assertEqual(report["groups"][0]["fps"], 160 / 12)
        self.assertIn("timing unavailable", pool.format_table(report))

    def test_mutated_receipt_or_arena_result_rejected(self):
        self.batch(52, 12, [(0, 8, 160)])
        for rel in ("result.json", "match/results.jsonl"):
            path = self.root / "games/0052-00-abcdef" / rel
            row = json.loads(path.read_text())
            self.write(path, dict(row, stateHash="changed"))
            with self.assertRaises(ValueError):
                pool.report(self.root)
            self.write(path, row)

    def test_unknown_new_pool_and_invalid_times_rejected(self):
        for count in (0, -0.5, float("nan"), float("inf"), True):
            with self.assertRaises(ValueError):
                pool.seconds(count)
        with self.assertRaises(ValueError):
            pool.read_batch(self.root, {"version": 55})

    def test_impossible_time_overlap_does_not_invent_workload(self):
        self.batch(52, 12, [(1, 3, 160), (2, 4, 100)], workers=1)
        result, = pool.report(self.root)["groups"]
        self.assertIsNone(result["windows"])
        self.assertEqual(result["mean_concurrency"], 4 / 12)


if __name__ == "__main__":
    unittest.main()
