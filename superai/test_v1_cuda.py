"""Masked actor/critic parity, truncated recurrence, and refusal of stale V1 rollouts."""

import unittest
from copy import deepcopy

import numpy as np
import torch

import learner
import v1_cuda


class SegmentedTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def test_detached_boundaries_and_match_isolation(self):
        torch.manual_seed(701)
        gru = torch.nn.GRU(4, 7, batch_first=True).double()
        lengths = [1, 64, 63, 65, 128, 193]
        x = torch.randn(sum(lengths), 4, dtype=torch.float64, requires_grad=True)
        y = v1_cuda.recurrent(gru, x, lengths)
        with torch.no_grad():
            expected = torch.cat([gru(row[None])[0][0] for row in x.split(lengths)])
            torch.testing.assert_close(y, expected, atol=1e-11, rtol=1e-11)
            torch.testing.assert_close(v1_cuda.recurrent(gru, x, lengths), expected)
        # Real final step is the first in the last game's fourth segment.
        # Earlier history influences its value but receives no gradient here.
        y[-1].sum().backward()
        self.assertFalse(x.grad[:-1].any())
        self.assertTrue(x.grad[-1].any())

    def test_masked_ppo_and_value_gradients(self):
        torch.manual_seed(702)
        base = learner.Policy()
        other = deepcopy(base)
        lengths = [1, 137, 65, 64]
        n = sum(lengths)
        x = torch.randn(n, learner.FEATURES)
        x[:, 32:104] = 0
        mask = torch.rand(n, 4, 3) > 0.47
        mask[..., 0] = True
        actions = torch.zeros((n, 4), dtype=torch.int64)
        valid = torch.arange(n) % 5 != 0
        targets = torch.randn(n, 5)
        targets[:, 3], targets[:, 4] = 1, valid
        before = base.packed(x, lengths)
        after = v1_cuda.packed(other, x, lengths)
        torch.testing.assert_close(before, after, atol=3e-6, rtol=2e-5)
        for logits, values in (before, after):
            logits.retain_grad()
            values.retain_grad()
            loss = learner.Learner._loss(logits, values, mask, actions, targets, True)
            loss[0].mean().backward()
            self.assertFalse(logits.grad[~mask].any())
            self.assertFalse(logits.grad[~valid].any())
            self.assertTrue(values.grad[~valid].any())
        for a, b in zip(base.parameters(), other.parameters(), strict=True):
            torch.testing.assert_close(a.grad, b.grad, atol=2e-7, rtol=1e-5)

    def test_stale_check_and_cpu_fallback(self):
        net = v1_cuda.Learner("cpu")
        x = torch.zeros((3, learner.FEATURES))
        mask = torch.ones(3, 4, 3, dtype=torch.bool)
        actions = torch.zeros(3, 4, dtype=torch.int64)
        with torch.no_grad():
            logits, values, _ = net.model(x.unsqueeze(0))
            logp, _ = learner.action_stats(logits[0], mask, actions)
        episode = dict(
            x=x.numpy(),
            mask=mask.numpy(),
            a=actions.numpy(),
            logp=logp.numpy(),
            value=values[0].numpy(),
            reward=np.zeros(3),
            policy_active=np.array([False, False, True]),
        )
        old = deepcopy(net.model.state_dict())
        episode["logp"][0] += 0.2
        with self.assertRaisesRegex(RuntimeError, "logp mismatch"):
            net.ppo([episode], verify=True)
        torch.testing.assert_close(net.model.state_dict(), old, atol=0, rtol=0)
        episode["logp"][0] -= 0.2
        stats = net.ppo([episode], verify=True)
        self.assertEqual(stats["actor_steps"], 1)
        self.assertEqual(stats["steps"], 3)
        self.assertEqual(net.parallel_batches, 0)
        self.assertEqual(net.updates, 3)


if __name__ == "__main__":
    unittest.main()
