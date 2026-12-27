"""Changing concurrency must not skip, repeat or reshuffle the training fixtures."""
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import ice_focus
import train


class BatchTests(unittest.TestCase):
    def setUp(self):
        self.args = SimpleNamespace(
            ice_focus=True, ice_blocks=3, curriculum=True, evolve=False,
            batch=14, demos=24, workers=32, book=None, seed=2000,
            out=Path("unused"), side=6,
        )
        self.state = dict(
            history=[dict(stage="bc", episodes=24)] +
                    [dict(stage="ppo", episodes=14) for _ in range(54)],
            ice_focus=dict(start=42), sha256="pinned",
        )

    def test_resume_across_pool_changes(self):
        self.assertEqual(train.batch_span(self.args, self.state, -1), (0, 24))
        self.assertEqual(train.batch_span(self.args, self.state, 54), (756, 42))
        self.state["history"].append(dict(stage="ppo", episodes=42))
        self.assertEqual(train.batch_span(self.args, self.state, 55), (798, 42))
        self.args.ice_blocks = 1
        self.assertEqual(train.batch_span(self.args, self.state, 55), (798, 14))
        self.state["history"].append(dict(stage="ppo", episodes=13))
        with self.assertRaises(ValueError):
            train.batch_span(self.args, self.state, 56)

    def test_batch_matches_three_old_blocks(self):
        with patch.object(train, "player", side_effect=lambda p, side, **kw: side), \
                patch.object(train, "play_one", side_effect=lambda job: job):
            jobs = train.new_batch(self.args, self.state, 54, 1000)
        self.assertEqual(len(jobs), 42)
        self.assertEqual([j[4] for j in jobs], list(range(102756, 102798)))
        self.assertEqual([(j[3], j[2], j[5]) for j in jobs],
                         [ice_focus.assignment(i - 42) for i in range(756, 798)])
        count = Counter(j[3] for j in jobs)
        self.assertEqual((count["ice"], count["ice-north"]), (24, 6))
        self.assertEqual(set(j[7] for j in jobs), {"pinned"})


if __name__ == "__main__":
    unittest.main()
