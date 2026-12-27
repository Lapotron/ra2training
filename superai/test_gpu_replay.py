"""Offline GPU replay checks. Synthetic inputs only, no Arena processes."""

import tempfile
import unittest
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
from torch import nn

import gpu_replay as gpu
import league_v2
import learn_v2 as v2
from test_learn_v2 import example


def rollout(folder, i, n):
    ep = example(n, i)
    raw = np.column_stack(
        [ep[k] for k in ("x", "mask", "a", "logp", "value", "frame", "effective")]
    )
    path = folder / f"{i}.dat"
    path.write_bytes(v2.ROLLOUT_MAGIC + raw.astype("<f4").tobytes())
    return dict(
        path=path,
        sha=gpu.digest(path),
        steps=n,
        score=float(i % 2),
        demo=i == 0,
        seat=i % 2,
        ice=i % 4 < 2,
    )


class GPUReplayTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def test_no_comparison_or_stale_input(self):
        fixture = next(league_v2.fixtures(1, {}))
        prior = {"name": "previous"}
        row = dict(
            fixture,
            policy=prior,
            role="training",
            round=1,
            trajectory="sha",
            verified=True,
            fault=False,
        )
        self.assertEqual(gpu._identity(row, 1, fixture, prior)["role"], "training")
        for change in (
            dict(verified=False),
            dict(trajectory=""),
            dict(fault=True),
            dict(role="challenger"),
            dict(split="transfer"),
            dict(round=2),
            dict(seed=600_000_000),
            dict(policy={"name": "later"}),
        ):
            with self.assertRaises(ValueError):
                gpu._identity(dict(row, **change), 1, fixture, prior)
        for g in league_v2.comparison():
            with self.assertRaises(ValueError):
                gpu._identity(dict(row, **g), 1, g, prior)

    def test_holdout(self):
        rows = [
            dict(round=n, demo=n == 0, seed=32 * n + i, seat=i % 2, ice=i < 8)
            for n in range(3)
            for i in range(14)
        ]
        fit, held = gpu.split(rows, 2)
        self.assertEqual(len(held), 14)
        self.assertTrue(all(r["round"] < 2 for r in fit))
        for bad in (
            rows[:-1],
            [*rows[:-1], rows[0]],
            [dict(r, seat=0) for r in rows],
            [dict(r, demo=False) for r in rows],
        ):
            with self.assertRaises(ValueError):
                gpu.split(bad, 2)
        self.assertEqual(
            [len(p) for p in gpu._packs([dict(steps=n) for n in (30, 50, 80, 10)], 80)],
            [2, 1, 1],
        )

    def test_untrusted_trajectory_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            record = rollout(Path(temp), 0, 12)
            record["path"].write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "changed trajectory"):
                gpu._encode(None, None, [record], "cpu")

    def test_checkpoint_consistency(self):
        model = v2.Policy()
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "policy.bin"
            torch.save(
                dict(model=model.state_dict(), format=v2.MODEL_MAGIC, round=4),
                path.with_suffix(".pt"),
            )
            v2.export(model, path)
            ref = dict(model=path, sha256=gpu.digest(path))
            torch.testing.assert_close(
                gpu._source(ref, 4).state_dict(), model.state_dict()
            )
            with self.assertRaises(ValueError):
                gpu._source(ref, 5)
            with self.assertRaises(ValueError):
                gpu._source(dict(ref, sha256="wrong"), 4)

    def _exercise(self, device):
        torch.manual_seed(25)
        model = v2.Policy().to(device).eval()
        encoder = deepcopy(model)
        encoder.out = nn.Identity()
        encoder.gru.flatten_parameters()
        with tempfile.TemporaryDirectory() as temp:
            records = [rollout(Path(temp), i, n) for i, n in enumerate([65, 35, 9, 19])]
            cached = [(4, gpu._encode(model, encoder, records, device))]
            design, mask, _, _, _, lp, _, _ = cached[0][1]
            e = v2.read(records[0]["path"], 0)
            with torch.no_grad():
                out = model.packed(torch.as_tensor(e["x"], device=device), [65])
                expected = v2._log_probs(
                    out[:, :24], torch.as_tensor(e["mask"], device=device)
                )
            base = gpu._initial(model, 1)
            torch.testing.assert_close(
                (design[:65] @ base[0].T), out, atol=0.0005, rtol=0.0005
            )
            actual = torch.cat([lp[:65, i, :n] for i, n in enumerate(v2.HEADS)], dim=1)
            torch.testing.assert_close(actual, expected, atol=0.0005, rtol=0.0005)
            self.assertTrue((lp.exp()[~mask] == 0).all())
            many, totals = gpu.train(model, cached, count=3, epochs=2, seed=1)
            single, _ = gpu.train(model, cached, count=1, epochs=2, seed=1)
            self.assertTrue(np.isfinite(totals).all())
            torch.testing.assert_close(single[0], many[0], atol=1e-5, rtol=1e-5)
            self.assertFalse(torch.equal(many[0], many[1]))
            self.assertFalse(torch.equal(base[0], many[0]))
            torch.testing.assert_close(base, gpu._initial(model, 1), atol=0, rtol=0)
            metrics = gpu.evaluate(torch.cat((base, many)), cached)
            self.assertEqual(len(metrics), 4)
            self.assertEqual(
                set(metrics[0]["groups"]), {"ice_0", "ice_6", "other_0", "other_6"}
            )
            self.assertAlmostEqual(metrics[0]["kl"], 0, places=5)

    def test_cpu(self):
        self._exercise("cpu")

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA unavailable")
    def test_cuda(self):
        self._exercise("cuda")


if __name__ == "__main__":
    unittest.main()
