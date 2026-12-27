"""Offline checks for causal behavior, loss weighting and fixed splits."""

import math
import unittest

import torch

import transformer_probe as probe


class ProbeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def test_fixed_rounds_and_seed_isolation(self):
        records = [dict(round=n, seed=n * 32 + i, demo=n == 0)
                   for n in range(11) for i in range(14)]
        fit, hold = probe.partition(records)
        self.assertEqual({r["round"] for r in fit}, set(range(1, 7)))
        self.assertEqual({r["round"] for r in hold}, {7, 8, 9})
        with self.assertRaises(ValueError):
            probe.partition(records[:9 * 14])
        hold[0]["seed"] = fit[0]["seed"]
        with self.assertRaises(ValueError):
            probe.partition(records)

    def test_no_current_action_or_effective_input(self):
        first = torch.zeros(5, 4, dtype=torch.long)
        second = first.clone()
        second[2] = 1
        a, b = probe.prior_actions(first), probe.prior_actions(second)
        self.assertEqual(a[0].sum().item(), 0)
        torch.testing.assert_close(a[:3], b[:3])
        self.assertFalse(torch.equal(a[3], b[3]))
        x = torch.ones(5, 4704)
        masked = probe.clean(x)
        self.assertEqual(masked[:, 4676:4702].sum().item(), 0)
        self.assertTrue(torch.equal(masked[:, :4676], x[:, :4676]))
        self.assertTrue(torch.equal(masked[:, 4702:], x[:, 4702:]))

    @torch.no_grad()
    def test_causal_prefix_and_game_boundaries(self):
        x = torch.randn(2, 11, 184)
        changed = x.clone()
        changed[0, 4:] = 77
        changed[1] = -54
        counts = []
        for kind in ("gru", "transformer"):
            net = probe.Sequence(kind).eval()
            counts.append(sum(p.numel() for p in net.parameters()))
            prefix = net(x)[0, :4]
            torch.testing.assert_close(prefix, net(changed)[0, :4])
            torch.testing.assert_close(prefix, net(x[:1, :4])[0])
        self.assertLess(max(counts) / min(counts), 1.01)

    def test_game_macro_ignores_singleton_and_padding(self):
        logits = torch.zeros(3, 3, 24)
        legal = torch.zeros_like(logits, dtype=torch.bool)
        labels = torch.zeros(3, 3, 4, dtype=torch.long)
        legal[0, :, :2] = True
        legal[1, 0, 19:23] = True
        legal[:, :, 16] = True
        logits[..., 2] = 1e3  # large illegal choice
        loss, count = probe.game_terms(logits, legal, labels)
        self.assertEqual(count.sum(-1).tolist(), [3, 1, 0])
        torch.testing.assert_close(probe.macro(loss, count), torch.tensor([math.log(2), math.log(4), 0.]))
        batch = probe.Batch(logits, legal, labels, [False, True, True], [3, 1, 1])
        result, games = probe.evaluate(torch.nn.Identity(), [batch])
        self.assertEqual(probe.count([batch])["scored_games"], 2)
        self.assertEqual(len(games), 2)
        self.assertAlmostEqual(result["game_macro_nll"], (math.log(2) + math.log(4)) / 2, places=6)
        self.assertAlmostEqual(result["ice_brutal_nll"], math.log(4), places=6)
