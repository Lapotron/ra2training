import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import torch

import duel
import ore_bench as ore


class RegressionTest(unittest.TestCase):
    def test_transient_windows_lock(self):
        with TemporaryDirectory() as tmp:
            p = Path(tmp) / "progress.json"
            duel.write(p, dict(phase="ok"))
            replace = Path.replace
            calls = []

            def transient(source, target):
                calls.append(target)
                if len(calls) == 1:
                    raise PermissionError("another reader")
                return replace(source, target)

            with patch.object(Path, "replace", transient):
                duel.write(p, dict(phase="saved"))
            self.assertIn('"saved"', p.read_text())
            self.assertEqual(list(p.parent.iterdir()), [p])
            self.assertEqual(len(calls), 2)
            with self.assertRaises(ValueError):
                duel.write(p, dict(phase=float("nan")))
            self.assertIn('"saved"', p.read_text())
            self.assertEqual(list(p.parent.iterdir()), [p])

    @unittest.skipUnless(
        ore.LIB.is_file() and torch.cuda.is_available(),
        "Requires built ore_paths.dll and CUDA",
    )
    def test_determinism_and_cost(self):
        rng = np.random.default_rng(29)
        maps = rng.integers(0, 125, size=(70, 32, 32), dtype=np.uint8)
        maps[:, 0, 0] = 138
        maps[0] = 10
        maps[1] = 10
        maps[1, 0, 0] = 138
        maps[2, :, 1] = 0
        maps[3, 18, 20] = 138
        maps[4:10] |= 128
        maps[4:10] = np.maximum(maps[4:10], 129)
        a = np.empty_like(maps, dtype=np.int32)
        b = np.empty_like(a)
        with ore.Paths(len(maps)) as bench:
            bench.call(maps, a, False, 2)
            bench.call(maps, b, True)
            with self.assertRaises(ValueError):
                bench.call(maps[:1], b, True)
        np.testing.assert_array_equal(a, b)
        self.assertTrue((a[0] == ore.UNREACHABLE).all())
        self.assertEqual(a[1, 31, 30], 30 * 14 + 10)
        self.assertEqual(a[2, 0, 3], ore.UNREACHABLE)
        self.assertTrue((a[4:10] == 0).all())
