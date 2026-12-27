import os
import time
import unittest

import cpu_tune
import fast_train


class OfflineTests(unittest.TestCase):
    def test_ignore_stale_profiles(self):
        report = dict(
            run_dir="runs/offline/foo",
            source_round=2,
            device="cuda",
            fit_games=38,
            holdout_games=14,
            fit_steps=3000,
            holdout_steps=600,
            epochs=2,
            candidates_count=1,
            candidate_decisions=6000,
            train_s=1,
            elapsed_s=2,
            decisions_per_second=6000,
            peak_mib=10,
            improves_proxy=False,
            candidates=[dict(id=0, holdout=dict(loss=0.6, groups={}))],
            selected=0,
            pre_round_holdout=dict(loss=0.5),
        )
        cpu = dict(host="a", seed=3, median_seconds={"2": 4, "4": 3}, preferred=4)
        path = dict(
            sources={"host": "a"},
            hash_verified=True,
            wall_ms=1000,
            path_ms=50,
            seed=3,
            active_mean_searches=1.5,
            frames=300,
        )
        data = fast_train.measurements(report, "b", cpu, path)
        self.assertFalse({"cpu", "path", "run_dir"} & data.keys())
        data = fast_train.measurements(report, "a", cpu, path)
        self.assertEqual(data["cpu"]["preferred"], 4)
        self.assertAlmostEqual(data["path"]["fraction"], 0.05)
        path["hash_verified"] = False
        self.assertNotIn("path", fast_train.measurements(report, "a", cpu, path))

    def test_ready_only_for_new_complete_round(self):
        state = dict(phase="training", pid=os.getpid(), updated=time.time(), round=1)
        self.assertEqual(fast_train.next_round(state, -1), 0)
        state.update(round=2)
        self.assertEqual(fast_train.next_round(state, 1), 2)
        self.assertEqual(fast_train.next_round(state, 2), 0)
        self.assertIsNone(fast_train.next_round(dict(state, phase="comparing"), 1))
        self.assertIsNone(fast_train.next_round(dict(state, updated=1), 1))

    def test_cpu_profile_threshold(self):
        for seconds, expected in [(9.7, 2), (9, 4)]:
            rows = [
                dict(threads=n, elapsed=t) for n, t in [(2, 10), (1, 12), (4, seconds)]
            ]
            self.assertEqual(cpu_tune.recommend(rows)["preferred"], expected)
