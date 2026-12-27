"""Analytic and synthetic checks for the optional posture-to-target head."""

import itertools
import unittest

import torch

import learn_v2 as v2
import posture_experiment as exp


class TestPosture(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def test_exact_entropy_and_kl(self):
        torch.manual_seed(1)
        actor, anchor = torch.randn(2, 24, dtype=torch.float64)
        table, ref = torch.randn(2, 3, 5, dtype=torch.float64)
        # Exhaust all 1, 2, 3, 4 legal choices per head.
        mask = torch.zeros(24, dtype=torch.bool)
        allowed = ((3,), (0, 6), (0, 1, 2), (0, 2, 3, 4))
        for start, commands in zip(v2.OFFSETS, allowed, strict=True):
            mask[[start + i for i in commands]] = True
        a = torch.tensor(list(itertools.product(*allowed)))
        z, old = actor.expand(len(a), -1), anchor.expand(len(a), -1)
        mask = mask.expand(len(a), -1)
        lp, h, kl = exp.joint_stats(z, mask, a, table, old, ref)
        prior, _, _ = exp.joint_stats(old, mask, a, ref, old, ref)
        self.assertAlmostEqual(lp.exp().sum().item(), 1.0, places=10)
        torch.testing.assert_close(h, -(lp.exp() * lp).sum().expand_as(h))
        torch.testing.assert_close(kl, (prior.exp() * (prior - lp)).sum().expand_as(kl))

    def test_zero_table_matches_independent_and_differentiates(self):
        torch.manual_seed(2)
        actor = torch.randn(7, 2, 24, requires_grad=True)
        prior = torch.randn_like(actor)
        table = torch.zeros((3, 5), requires_grad=True)
        mask = torch.rand_like(actor) > .5
        mask[..., v2.OFFSETS] = True
        a = exp.choose(actor, mask, table, greedy=False)
        stats = exp.joint_stats(actor, mask, a, table, prior, table.detach())
        expected = v2.action_stats(actor, mask, a, v2._log_probs(prior, mask))
        for got, want in zip(stats, expected, strict=True):
            torch.testing.assert_close(got, want)
        (stats[0] + stats[1] + stats[2]).sum().backward()
        self.assertTrue(torch.isfinite(actor.grad).all())
        self.assertFalse(actor.grad[~mask].any())
        self.assertTrue(table.grad.abs().sum() > 0)

    def test_choice_and_masks(self):
        mask = torch.ones((3, 24), dtype=torch.bool)
        mask[:, 16:19] = torch.eye(3, dtype=torch.bool)
        mask[:, 22:] = False
        z = torch.zeros(3, 24)
        table = torch.eye(3, 5) * 50
        table[:, -1] = 100
        for greedy in (True, False):
            a = exp.choose(z, mask, table, greedy=greedy)
            torch.testing.assert_close(a[:, 3], torch.arange(3))
        mask[0, 19:] = False
        with self.assertRaisesRegex(ValueError, "no legal command"):
            exp.choose(z, mask, table)

    def test_fit_detects_real_posture_dependence(self):
        p = torch.arange(3).repeat(30)
        shots = exp.Game(1, True, True, False, torch.zeros(90, 5, dtype=torch.double),
                         torch.ones(90, 5, dtype=torch.bool), p, p, torch.ones(90, dtype=torch.double),
                         torch.ones(90, dtype=torch.bool))
        bias, conditioned = exp.fit([shots], False), exp.fit([shots], True)
        scores = exp.evaluate([shots], torch.stack((torch.zeros_like(bias), bias, conditioned)))
        self.assertLess(scores["paired"]["bias"]["nll"]["delta"], 0)
        self.assertEqual(scores["means"]["posture"]["accuracy"], 1.0)

    def test_fixed_partitions(self):
        self.assertFalse(set(exp.FIT).intersection(exp.VALID))
        self.assertEqual(tuple(range(1, 10)), exp.FIT + exp.VALID)
        for n in (0, 10):
            with self.assertRaises(ValueError):
                exp._fixture(n, 0, {}, None)
        with self.assertRaises(ValueError):
            exp._fixture(1, 0, dict(split="transfer"), {})


if __name__ == "__main__":
    unittest.main()
