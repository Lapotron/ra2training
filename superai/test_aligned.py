"""Synthetic CPU-only transfer checks. No game archive, GPU or DLL needed."""

import unittest

import numpy as np
import torch

from gpu_sim import aligned
from gpu_sim import scenarios as sc
from gpu_sim.learn import swapped


def views(source):
    a = source.numpy()
    sides = a[:, 4 : sc.ORE].reshape(-1, 2, sc.SIDE_WORDS)
    units = sides[:, :, 16:].reshape(-1, 2, sc.SLOTS, 8)
    ore = a[:, sc.ORE : -1].reshape(-1, 2, 6, 4)
    return sides, units, ore


class TransferTests(unittest.TestCase):
    def test_deterministic_both_seats(self):
        src = sc.batch(129, 8521, "synthetic", 6144)
        old = src.clone()
        result = aligned.worlds(src)
        self.assertTrue(result.is_contiguous())
        self.assertTrue(torch.equal(src, old))
        self.assertTrue(torch.equal(result, aligned.worlds(src)))
        self.assertTrue(torch.equal(swapped(result), aligned.worlds(swapped(src))))
        self.assertTrue(torch.equal(result[::3], aligned.worlds(src[::3])))
        self.assertTrue(torch.equal(src[:, :4], result[:, :4]))
        self.assertTrue(torch.equal(src[:, -1], result[:, -1]))

    def test_positions_and_ore_unchanged_relative_to_home(self):
        src = sc.batch(327, 8192, "synthetic", 6144)
        before, _, old_ore = views(src)
        # Exercise the common translation for a start near a world edge.
        initial = views(src)
        for pos in (
            before[..., 8:10],
            before[..., 10:12],
            initial[1][..., 2:4],
            old_ore[..., :2],
        ):
            pos[..., 0] -= 40 * sc.CELL
        initial[1][initial[1][..., 0] == 0, 2:4] = 0
        sides, units, ore = views(aligned.worlds(src))
        np.testing.assert_array_equal(before[..., 0], sides[..., 0])
        np.testing.assert_array_equal(ore[..., 2:], old_ore[..., 2:])
        np.testing.assert_array_equal(
            ore[..., :2] - sides[:, :, None, 8:10],
            old_ore[..., :2] - before[:, :, None, 8:10],
        )
        np.testing.assert_array_equal(sides[:, :, 8:10], sides[:, ::-1, 10:12])
        np.testing.assert_array_equal(units[:, :, 0, 2:4], sides[:, :, 8:10])

        def gap(s):
            return np.linalg.norm(s[:, 0, 8:10] - s[:, 1, 8:10], axis=1) / sc.CELL

        np.testing.assert_allclose(gap(sides) - gap(before), 62, atol=0.01)
        for pos in [units[..., 2:4], ore[..., :2]]:
            self.assertTrue(np.all((0 <= pos) & (pos <= 240 * sc.CELL)))

    def test_opening_formation_and_health(self):
        src = sc.batch(513, 2153, "synthetic", 6144)
        _, old, _ = views(src)
        combat = (old[..., 0] >= 2) & (old[..., 0] <= 6)
        drop = combat & (combat.cumsum(axis=-1) > 2)
        old[drop] = 0
        old[drop, 6] = -1
        _, units, _ = views(aligned.worlds(src))
        kinds = units[..., 0]
        self.assertTrue((kinds[..., :3] == [9, 8, 7]).all())
        self.assertTrue((units[..., 6] == -1).all())
        self.assertTrue(((units[..., 1] > 0) == (kinds > 0)).all())
        self.assertTrue((units[..., 1] <= sc.HP[kinds]).all())
        miners = (kinds == 1).sum(-1)
        self.assertTrue(((miners >= 2) & (miners <= 6)).all())
        self.assertTrue((np.isin(kinds, [2, 4, 5, 6]).sum(-1) == 2).all())
        men = (kinds == 3).sum(-1)
        self.assertTrue((men <= 2).all())
        self.assertGreater((men == 0).mean(), 0.70)
        self.assertLess((men == 0).mean(), 0.90)

    def test_feature_and_action_masks(self):
        x = torch.ones(3, 5, 32, requires_grad=True)
        y = aligned.policy_inputs(x)
        self.assertTrue(x.eq(1).all())
        y.sum().backward()
        wanted = torch.ones_like(x)
        wanted[..., [7, 25, 26]] = 0
        self.assertTrue(torch.equal(y, wanted))
        self.assertTrue(torch.equal(x.grad, wanted))
        for dtype in (torch.int32, torch.bool):
            support = torch.ones((33, 4, 5), dtype=dtype)
            support[:, 2, 3:] = 0
            reduced = aligned.action_mask(support)
            self.assertTrue(support[:, 0, 3].all())
            self.assertFalse(reduced[:, 0, 3].any())
            self.assertEqual((support != reduced).sum().item(), 33)

    def test_invalid_layout(self):
        src = sc.batch(1, 10, "synthetic", 128)
        src[:, 0] = 128
        for bad in [src, src.float(), src[:, :-1], src[:0]]:
            with self.assertRaises(ValueError):
                aligned.worlds(bad)
        with self.assertRaises(ValueError):
            aligned.action_mask(torch.zeros(14))
        with self.assertRaises(ValueError):
            aligned.policy_inputs(torch.zeros(48))
