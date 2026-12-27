"""CPU-only input, visibility and split checks for the skirmish simulator."""

import unittest
from itertools import combinations

import numpy as np
import torch

from gpu_sim import scenarios as sc


class Scenarios(unittest.TestCase):
    def check_layout(self, w, frames):
        self.assertTrue(w.is_contiguous())
        self.assertEqual(w.device.type, "cpu")
        self.assertEqual(w.dtype, torch.int32)
        n, words = w.shape
        self.assertEqual(words, 341)
        w = w.numpy()
        sides = w[:, 4:292].reshape(n, 2, 144)
        units = sides[:, :, 16:].reshape(n, 2, 16, 8)
        ore = w[:, 292:-1].reshape(n, 2, 6, 4)
        self.assertTrue((w[:, :2] == 0).all())
        self.assertTrue((w[:, 3] == frames).all())
        self.assertTrue(((w[:, -1] >= 0) & (w[:, -1] <= 3)).all())
        self.assertTrue((sides[:, :, 0] >= 0).all())
        self.assertTrue((sides[:, :, 1:8] == 0).all())
        self.assertTrue((sides[:, :, 8:10] == sides[:, ::-1, 10:12]).all())
        self.assertTrue((units[:, :, 0, 2:4] == sides[:, :, 8:10]).all())
        gap = sides[:, 0, 8:10] - sides[:, 1, 8:10]
        distance = np.linalg.norm(gap, axis=-1) / sc.CELL
        self.assertTrue(((distance >= 21.99) & (distance <= 60.01)).all())
        types = units[:, :, :, 0]
        self.assertTrue((types[:, :, :3] == [9, 8, 7]).all())
        miners = (types == 1).sum(axis=-1)
        army = ((types >= 2) & (types <= 6)).sum(axis=-1)
        self.assertTrue(((1 <= miners) & (miners <= 4)).all())
        self.assertTrue(((2 <= army) & (army <= 6)).all())
        self.assertTrue((units[:, :, :, 6] == -1).all())
        self.assertTrue((units[:, :, :, 1] <= sc.HP[types]).all())
        self.assertTrue(((types > 0) == (units[:, :, :, 1] > 0)).all())
        for xy in [units[types > 0, 2:4], ore[..., :2]]:
            self.assertTrue(((xy >= 4 * sc.CELL) & (xy <= 225 * sc.CELL)).all())
        self.assertTrue((ore[..., :4, 2] > 0).all())
        reach = ore[..., :4, :2] - sides[:, :, None, 8:10]
        self.assertTrue((np.linalg.norm(reach, axis=-1) <= 12 * sc.CELL).all())
        self.assertTrue((ore[..., 2] >= 0).all())
        self.assertTrue(np.isin(ore[..., 3], [0, 1]).all())

    def test_synthetic(self):
        w = sc.batch(1025, 227, "synthetic", 1792)
        self.check_layout(w, 1792)
        self.assertTrue(np.array_equal(w, sc.batch(1025, 227, "synthetic", 1792)))
        self.assertFalse(np.array_equal(w, sc.batch(1025, 228, "synthetic", 1792)))
        self.check_layout(sc.batch(1, 8, "synthetic", 16), 16)

    def test_invalid(self):
        for n, seed, split, frames in [
            (0, 0, "synthetic", 16),
            (2, -1, "train", 16),
            (2, 34, "synthetic", 17),
            (2, 4, "evaluation", 16),
        ]:
            with self.assertRaises(ValueError):
                sc.batch(n, seed, split, frames)

    def test_template_ignores_opposition(self):
        x = np.zeros((42, 4640), dtype=np.float32)
        x[0, 32:35] = [1, -0.55, -0.27]
        x[40, 14], x[40, 8] = 0.33, 0.2
        x[40, 2592:].reshape(2, 32, 32)[0, 9:14, 6:10] = 0.4
        rally = np.array([100, 100])
        before = list(sc._template(x, rally))
        self.assertEqual(len(before), 1)
        for lo, hi in [(17, 26), (29, 32), (288, 544), (1568, 2592)]:
            x[:, lo:hi] = 1
        after = list(sc._template(x, rally))
        np.testing.assert_array_equal(before, after)

    @unittest.skipUnless(
        (sc.CAMPAIGN / "v0030.json").is_file(), "Needs campaign training rounds 13–30"
    )
    def test_separate_sources(self):
        ids = []
        maps = {"train": {"ice"}, "ice": {"ice"}, "test": {"ice-north", "ridge"}}
        for split, expected in maps.items():
            info = sc.provenance(split)
            self.assertEqual(set(info["maps"]), expected)
            self.assertGreaterEqual(info["templates"], info["games"])
            ids.append(set(info["seeds"]))
            self.check_layout(sc.batch(512, 12, split), 4096)
        for a, b in combinations(ids, 2):
            self.assertFalse(a & b)
