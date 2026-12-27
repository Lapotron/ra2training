"""Terminal-support estimator tests, independent of campaigns and replay files."""

from copy import deepcopy
import json
import unittest

import numpy as np
import torch

import learn_candidate as candidate
import learn_v2 as v2
from test_learn_v2 import annotate, example


class CandidateTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def test_projected_support_and_raw_behavior(self):
        ep = example(140)
        ep["value"][:] = -2
        raw = v2._prepare([ep], "cpu", False)[0][3]
        ((_, _, _, t),), counts = candidate._prepare([ep], "cpu")
        self.assertEqual(counts.tolist(), [139, 140])
        torch.testing.assert_close(t[:, 6], raw[:, 6])
        self.assertTrue((t[:, 2] == -1).all())
        self.assertTrue((t[:, 1] == 0).all())
        self.assertTrue((t[:, 2] - t[:, 3]).abs().le((raw[:, 2] - t[:, 3]).abs()).all())
        np.testing.assert_array_equal(ep["value"], -2)

    def test_in_range_parity(self):
        eps = [example(4, 0), example(193, 1), example(12, 3)]
        eps[1]["value"][:] = np.linspace(-.65, .82, 193)
        old = v2._prepare(eps, "cpu", False)
        new, counts = candidate._prepare(eps, "cpu")
        self.assertEqual(counts.tolist(), [0, 0])
        for before, after in zip(old, new, strict=True):
            torch.testing.assert_close(before[3], after[3], atol=2e-6, rtol=1e-6)

    def test_dense_rewards_rejected(self):
        ep = example(4)
        ep["reward"][0] = 0.001
        with self.assertRaisesRegex(ValueError, "terminal"):
            candidate._prepare([ep], "cpu")

    def _exercise(self, device):
        torch.manual_seed(77)
        model = v2.Policy().to(device)
        with torch.no_grad():
            model.out.weight[24].zero_()
            model.out.bias[24].fill_(1.7)
        opt = torch.optim.Adam(model.parameters(), lr=.0003, fused=device == "cuda")
        anchor = deepcopy(model).requires_grad_(False)
        games = [annotate(model, example(n, n)) for n in [3, 65, 96, 70]]
        stale = dict(games[0], value=games[0]["value"].clip(-1, 1))
        with self.assertRaisesRegex(RuntimeError, "value mismatch"):
            candidate.learn(model, opt, [stale], device)
        torch.testing.assert_close(model.state_dict(), anchor.state_dict(), atol=0, rtol=0)
        out = candidate.learn(model, opt, games, device, anchor=anchor)
        self.assertGreater(out["projected_targets"], 0)
        self.assertEqual(out["projected_baselines"], out["steps"])
        self.assertLess(model.out.bias[24].item(), anchor.out.bias[24].item())
        json.dumps(out, allow_nan=False)

    def test_cpu(self):
        self._exercise("cpu")

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA unavailable")
    def test_cuda(self):
        self._exercise("cuda")


if __name__ == "__main__":
    unittest.main()
