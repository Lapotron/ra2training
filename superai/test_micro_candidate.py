import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

import micro_candidate as candidate
import micro_learning as ml
from duel import digest


class TacticalCandidateTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(525)
        self.ids = np.repeat(["ice/a", "ice/b", "ice/c", "ice/d"], 60)
        self.a = np.zeros((len(self.ids), 63), dtype="<f4")
        self.a[:, 0] = np.arange(len(self.ids))*16
        self.a[:, 1:49] = rng.random((len(self.ids), 48))
        self.a[:, 49:56] = 1
        for h in range(7):
            self.a[:, 56+h] = self.a[:, 10+6*h] < .35

    def test_group_calibration_and_export(self):
        with patch.object(candidate, "ridge", wraps=candidate.ridge) as solve:
            model, report = candidate.fit(self.a, self.ids)
            self.assertTrue(all(v["fitted"] for v in report.values()))
            # Exactly four training-only calibrations per skill, then one refit.
            for h in range(7):
                for i, call in enumerate(solve.call_args_list[h*5:h*5+5]):
                    used = call.args[2]
                    expected = self.ids if i == 4 else self.ids[self.ids != self.ids[i*60]]
                    np.testing.assert_array_equal(used, expected)
        x = self.a[:, 1:49]
        reference = []
        for h, name in enumerate(ml.HEADS):
            feature, _ = candidate.design(x, h)
            beta = candidate.ridge(feature, self.a[:, 56+h], self.ids)
            reference.append(feature@beta-report[name]["threshold"])
        with tempfile.TemporaryDirectory() as temp:
            raw = Path(temp)/"candidate.micro.bin"
            ml.export(model, raw, [True]*7)
            data = raw.read_bytes()
            self.assertEqual(data[:8], b"RA2MIC01")
            self.assertEqual(len(data), 7204)
            w = np.frombuffer(data[8:], "<f4")
            hidden = np.maximum(0, x@w[:1536].reshape(32, 48).T + w[1536:1568])
            scores = hidden@w[1568:-7].reshape(7, 32).T+w[-7:]
            np.testing.assert_allclose(scores, np.column_stack(reference), atol=2e-5)

    def test_abstains_and_ignores_unobserved(self):
        a = self.a.copy()
        a[:, 49] = 0
        a[:, 56] = 0
        a[120:, 57] = 0  # Two games with positive events are insufficient.
        a[120:, 58] = 0
        a[120:, 51] = 0
        rng = torch.random.get_rng_state()
        model, _ = candidate.fit(a, self.ids)
        self.assertTrue(torch.equal(rng, torch.random.get_rng_state()))
        with torch.no_grad():
            scores = model(torch.from_numpy(a[:, 1:49]))
        self.assertTrue(torch.all(scores[:, :3] == -1000))
        self.assertTrue(torch.all(scores[:, 3:] > -1000))

    def test_threshold_respects_equal_logits(self):
        scores = np.array([-.5, -.5, .9, .9, .9])
        y = np.array([0, 0, 1, 0, 1])
        cut = candidate.margin(scores, y)
        np.testing.assert_array_equal(scores >= cut, [False, False, True, True, True])

    def test_frozen_split_and_trace_validation(self):
        train = next(i for i in range(100) if not ml.split_group(f"ice/{i}"))
        test = next(i for i in range(100) if ml.split_group(f"ice/{i}"))
        report = dict(train_seeds=[f"ice/{train}"], validation_seeds=[f"ice/{test}"],
                      training_rows=120, validation_rows=120)
        with tempfile.TemporaryDirectory() as temp:
            matches = []
            for seed, arr in zip((train, test), np.split(self.a, 2)):
                path = Path(temp)/f"{seed}.dat"
                path.write_bytes(ml.MAGIC+arr.tobytes())
                matches.append((seed, path, digest(path), int(arr[-1, 0])+16))
            first, last = candidate.partition(matches, report)
            np.testing.assert_array_equal(first[0], self.a[:120])
            np.testing.assert_array_equal(last[0], self.a[120:])
            with self.assertRaises(ValueError):
                candidate.partition(matches+matches, report)
            with self.assertRaises(ValueError):
                candidate.partition(matches, dict(report, train_seeds=report["validation_seeds"]))
            path.write_bytes(ml.MAGIC)
            with self.assertRaises(ValueError):
                candidate.partition(matches, report)


if __name__ == "__main__":
    unittest.main()
