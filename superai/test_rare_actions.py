import unittest

import torch

import rare_actions as trial


def batch():
    # Only the first building and first two unit decisions offer alternatives.
    legal = torch.zeros(2, 3, 24, dtype=torch.bool)
    legal[0, 0, 1:3] = True
    legal[0, 0, 9] = True
    legal[1, :2, 9:11] = True
    labels = torch.zeros(2, 3, 4, dtype=torch.long)
    labels[0, 0, :2] = torch.tensor([1, 1])
    labels[1, :2, 1] = 1
    return trial.study.Batch(torch.empty(0), legal, labels, [True, False], [1, 2])


class RareTests(unittest.TestCase):
    def test_per_head_frequency_ignores_forced_and_padded(self):
        counts, w = trial.frequencies([batch()])
        self.assertEqual(counts.sum(), 3)
        self.assertEqual(counts[1], 1)
        self.assertEqual(counts[9], 2)
        self.assertEqual(w[1], 2)
        self.assertEqual(w[9], 1)
        self.assertEqual(w[2], 1)

    def test_cap_and_gradient(self):
        b = batch()
        empty = batch()
        empty.legal.zero_()
        counts, table = trial.frequencies([b] + [empty] * 10)
        self.assertEqual(float(table.max()), 10)
        mass, = trial.masses([b], table)
        logits = torch.zeros_like(b.legal, dtype=torch.float, requires_grad=True)
        loss = (mass * trial.nll(logits.masked_fill(~b.legal, -1e9), b.labels)).sum()
        loss.backward()
        self.assertTrue(torch.isfinite(logits.grad).all())
        self.assertEqual(logits.grad[0, 0, 9].item(), 0)
        self.assertEqual(int(logits.grad[:, 2].count_nonzero()), 0)
        self.assertLess(logits.grad[0, 0, 1], 0)
        with self.assertRaises(ValueError):
            trial.masses([empty], table)

    def test_uniform_recovers_reference_and_weighted_scales(self):
        b = batch()
        _, w = trial.frequencies([b])
        logits = torch.randn(b.legal.shape).masked_fill(~b.legal, -1e9)
        per_game = trial.study.macro(*trial.study.game_terms(logits, b.legal, b.labels))
        ref, = trial.masses([b], torch.ones_like(w))
        self.assertTrue(torch.allclose((ref * trial.nll(logits, b.labels)).sum(), per_game.mean()))
        boosted, = trial.masses([b], w)
        self.assertAlmostEqual(float(boosted.sum()), 1)
        self.assertAlmostEqual(float(boosted[0].sum() / boosted[1].sum()), 2)
