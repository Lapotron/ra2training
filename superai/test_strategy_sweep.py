import os
import unittest

import torch

from gpu_sim.bindings import Simulator, directory
from gpu_sim.export_sweep import render
from gpu_sim.learn import script
from gpu_sim.scenarios import batch
from gpu_sim.strategy_sweep import ARMS, HORIZON, Replay, context, control, fit, roll, summarize


class SelectionTests(unittest.TestCase):
    def test_crossplay_averages_seats_and_excludes_self_when_finding_worst(self):
        from gpu_sim.league_probe import crossplay, K
        result = torch.ones((K, K, 4), dtype=torch.int32)
        result[:, 2] = 2
        league = crossplay(result)
        self.assertEqual(league["worst"][2], 1)
        self.assertEqual(league["leader"], 2)
        self.assertEqual(league["robust"], 2)
        self.assertEqual(league["matrix"][2][2], 0.5)
        result[0, 1, 2] = 0
        with self.assertRaises(ValueError):
            crossplay(result)

    def test_teacher_public_only_and_masks(self):
        public = torch.randint(0, 1001, (130, 46), dtype=torch.int32)
        public[:, 32:] %= 2
        public[:, (32, 37, 40, 43)] = 1
        arm = torch.tensor(ARMS, dtype=torch.int32).repeat_interleave(10, dim=0)
        actual = control(public, arm)
        self.assertTrue(torch.equal(actual[:10], script(public[:10], arm[:10, 1])))
        for choice, mask in zip(actual.split(1, 1), public[:, 32:].split([5, 3, 3, 3], 1)):
            self.assertTrue(mask.gather(1, choice.long()).all().item())
        with self.assertRaises(ValueError):
            control(torch.zeros((130, 48), dtype=torch.int32), arm)
        with self.assertRaises(ValueError):
            context(torch.zeros((130, 48), dtype=torch.int32))

    def test_sparse_context_falls_back_and_export_guards(self):
        x = torch.zeros((3, 46), dtype=torch.int32)
        x[1, 2:4] = torch.tensor([800, 500])
        x[2, 27] = 1000
        tags = context(x)
        self.assertEqual(tags.tolist(), [0, 3, 4])
        scores = torch.zeros((len(ARMS), 3))
        scores[2] = 1
        selector = fit(tags, scores)
        self.assertEqual(selector["by_context"], [2] * 8)
        self.assertIn("Plan choices[8]", render(selector, "abc"))
        selector["by_context"][0] = -1
        with self.assertRaises(ValueError):
            render(selector, "abc")

    def test_paired_uncertainty_clusters_both_seats_and_all_styles(self):
        scores = torch.tensor([[0., 0.] * 6, [1., 0.] * 6])
        rows = summarize(scores, [0, 0])
        self.assertEqual(rows[1]["delta"], 0.5)
        self.assertAlmostEqual(rows[1]["layout_se"], 0.5)

    @unittest.skipUnless((directory() / "battles.dll").is_file(), "Build gpu_sim first")
    def test_frozen_selectors_play_both_seats(self):
        sim = Simulator("cpu", workers=1)
        source = batch(2, 7192, "synthetic", HORIZON)
        ctx, scores, _, frames = roll(sim, source)
        self.assertEqual(scores.shape, (len(ARMS), 12))
        self.assertGreater(frames, 0)
        self.assertEqual(ctx.shape, (12,))
        _, held, _, _ = roll(sim, source, dict(global_arm=0, by_context=[0] * 8))
        self.assertTrue(torch.equal(held[0], held[1]))
        self.assertTrue(torch.equal(held[1], held[2]))

    @unittest.skipUnless(os.getenv("WARP_GRAPH_TEST") == "1", "Opt-in CUDA graph test")
    def test_graph_reset_matches_eager_on_fresh_inputs(self):
        sim = Simulator()
        for policy in [None, dict(global_arm=9, by_context=list(range(8)))]:
            capture = Replay()
            for seed in (820, 821):
                source = batch(5, seed, "synthetic", HORIZON)
                reference = roll(sim, source, policy)
                captured = roll(sim, source, policy, capture)
                for a, b in zip(reference[:-1], captured[:-1]):
                    self.assertTrue(torch.equal(a, b))
                self.assertEqual(reference[-1], captured[-1])


if __name__ == "__main__":
    unittest.main()
