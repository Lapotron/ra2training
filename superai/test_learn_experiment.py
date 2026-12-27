"""Offline tests for the opt-in imitation ablation."""

import json
import unittest

import numpy as np
import torch

import league_v2
import learn_experiment as experiment
import learn_v2 as v2
from test_learn_v2 import example


class TestExperiment(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def test_held_out_groups(self):
        games = list(league_v2.fixtures(0, {}))
        groups = []
        for i in (0, 1):
            subset = [r for r in games if experiment.fold(r) == i]
            self.assertEqual(len(subset), 12)
            self.assertEqual(sum(r["map"] == "ice" for r in subset), 6)
            self.assertEqual({r["swap"] for r in subset}, {False, True})
            groups.append({(r["enemy"], r["swap"]) for r in subset})
        self.assertFalse(groups[0].intersection(groups[1]))

    def test_rare_heads_and_forced(self):
        mask = np.zeros((129, 24), dtype=bool)
        mask[:, v2.OFFSETS] = True
        self.assertFalse(experiment.head_weights(mask).any())
        mask[:1, 1] = mask[:8, 9] = mask[:128, 17] = True
        weights = experiment.head_weights(mask)
        np.testing.assert_allclose(weights.sum(0), [1 / 9, 4 / 9, 4 / 9, 0], atol=1e-5)
        self.assertFalse(weights[128].any())
        self.assertFalse(weights[1:, 0].any())

    def test_teacher_only(self):
        for key in ("logp", "value"):
            demo = example(3)
            demo[key][0] = 1
            with self.assertRaisesRegex(ValueError, "teacher"):
                experiment.imitate(v2.Policy(), [demo], "cpu")

    def test_updates_and_forced_exclusion(self):
        episodes = [example(i + 3, i) for i in range(9)]
        model = v2.Policy()
        before = model.out.weight.detach().clone()
        stats = experiment.imitate(model, episodes, "cpu")
        self.assertFalse(torch.equal(model.out.weight, before))
        self.assertEqual(stats["updates"], 24)
        rows = experiment._evaluate(model, episodes, "cpu")
        expected = sum(experiment.opportunities(ep["mask"]).sum() for ep in episodes)
        scores = experiment._summary(rows)
        self.assertEqual(scores["choices"], expected)
        json.dumps(scores, allow_nan=False)


if __name__ == "__main__":
    unittest.main()
