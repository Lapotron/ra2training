"""Offline checks for the Ice v2 actor and learner."""

from copy import deepcopy
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch

import learner
import learn_v2 as v2
import test_ml


def example(n, seed=1):
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((n, v2.FEATURES), dtype=np.float32)
    x[0, 32:544] = 0
    x[1::2, 64:544] = 0
    mask = rng.integers(0, 2, (n, sum(v2.HEADS)), dtype=bool)
    mask[::3] = False
    mask[:, v2.OFFSETS] = True
    z = np.zeros(n, np.float32)
    return dict(
        x=x,
        mask=mask,
        a=np.zeros((n, 4), dtype=np.int64),
        value=z.copy(),
        logp=z.copy(),
        frame=np.arange(n, dtype=np.float32) * 128,
        effective=np.ones((n, 4), dtype=bool),
        reward=np.array([0] * (n - 1) + [(-1) ** seed], dtype=np.float32),
    )


@torch.no_grad()
def annotate(model, ep):
    x, mask, a = (
        torch.as_tensor(ep[k], device=model.out.weight.device)
        for k in ("x", "mask", "a")
    )
    logits, values, _, _ = model(x[None])
    lp, _ = v2.action_stats(logits[0], mask, a)
    return dict(ep, value=values[0].cpu().numpy(), logp=lp.cpu().numpy())


class TestIceLearning(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def test_rollout(self):
        ep = annotate(v2.Policy(), example(5))
        names = ["x", "mask", "a", "logp", "value", "frame", "effective"]
        raw = np.column_stack([ep[k] for k in names]).astype("<f4")
        data = b"RA2TRA02" + raw.tobytes()
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "steps.dat"
            path.write_bytes(data)
            actual = v2.read(path, 0)
            for key in ep:
                np.testing.assert_array_equal(actual[key], ep[key])
            for corrupt in (data[:-1], data + b"A", data[8:], data[:8]):
                path.write_bytes(corrupt)
                with self.assertRaises(ValueError):
                    v2.read(path, 0)
            for idx, value in (
                (0, np.nan),
                (4704, 0),
                (4728, 0.5),
                (4734, 128),
                (4735, 2),
            ):
                bad = raw.copy()
                bad[0, idx] = value
                path.write_bytes(b"RA2TRA02" + bad.tobytes())
                with self.assertRaises(ValueError):
                    v2.read(path, 0)

    def test_advantage_and_balancing(self):
        frames = np.array([0, 16, 32, 64, 128, 128 * 180])
        adv, ret = v2.gae([0] * 5 + [1], np.zeros(6), frames)
        np.testing.assert_allclose(
            adv, 0.995 ** ((frames[-1] - frames) / 128), atol=1e-6
        )
        np.testing.assert_array_equal(ret, adv)
        for *_, targets in v2._prepare([example(8), example(121)], "cpu", False):
            self.assertAlmostEqual(float(targets[:, 4].sum()), 1.0, places=6)
            self.assertAlmostEqual(float(targets[:, 5].sum()), 1.0, places=6)
            self.assertEqual(float(targets[::3, 4].sum()), 0)

    def test_masked_logp(self):
        logits = torch.zeros((2, 24), requires_grad=True)
        mask = torch.zeros((2, 24), dtype=torch.bool)
        mask[:, v2.OFFSETS] = True
        mask[1, -1] = True
        lp, entropy = v2.action_stats(
            logits, mask, torch.zeros((2, 4), dtype=torch.long)
        )
        torch.testing.assert_close(lp, torch.tensor([1.0, 0.5]).log())
        torch.testing.assert_close(entropy, -lp)
        lp.sum().backward()
        self.assertFalse(logits.grad[~mask].any())
        self.assertFalse(logits.grad[0].any())

    def test_warm_start_and_native(self):
        old = learner.Learner("cpu")
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            old.save(root / "old.pt")
            model = v2.warm_start(v2.Policy(), root / "old.pt")
            x = example(137)["x"]
            x[:, 4640:] = 0
            with torch.no_grad():
                _, _, old_h = old.model(torch.from_numpy(x[:, :4640])[None])
                _, _, _, new_h = model(torch.from_numpy(x)[None])
                torch.testing.assert_close(old_h, new_h)
                x = example(137)["x"]
                expected = model.packed(torch.from_numpy(x), [len(x)]).numpy()
            with patch.object(
                test_ml, "PROBE", test_ml.PROBE.replace("model.hpp", "model_v2.hpp")
            ):
                exe = test_ml.build_probe(root)
            weights, inputs, outputs = [root / k for k in ("v2.bin", "x.bin", "y.bin")]
            v2.export(model, weights)
            x.tofile(inputs)
            command = [exe, weights, inputs, outputs]
            subprocess.run(command, check=True)
            actual = np.fromfile(outputs, dtype="<f4").reshape(-1, 26)
            np.testing.assert_allclose(actual, expected, atol=3e-6, rtol=1e-5)
            old.export(weights)
            self.assertEqual(subprocess.run(command).returncode, 2)

    def _exercise(self, device):
        torch.manual_seed(45)
        model = v2.Policy().to(device)
        opt = torch.optim.Adam(model.parameters(), lr=3e-4, fused=device == "cuda")
        eps = [example(n, n) for n in [2, 65, 111, 97, 64, 16, 3, 78, 23]]
        before = np.mean(annotate(model, eps[1])["logp"])
        initial = deepcopy(model.state_dict())
        bench = v2.benchmark(model, eps, device)
        json.dumps(bench, allow_nan=False)
        torch.testing.assert_close(initial, model.state_dict(), rtol=0, atol=0)
        scores = v2.learn(model, opt, eps, device, imitation=True, amp=bench["amp"])
        self.assertGreater(np.mean(annotate(model, eps[1])["logp"]), before)
        json.dumps(scores, allow_nan=False)
        anchor = deepcopy(model).requires_grad_(False)
        eps = [annotate(model, ep) for ep in eps]
        for key in ("value", "logp"):
            stale = [*eps[:-1], dict(eps[-1])]
            stale[-1][key] = stale[-1][key] + 0.03
            with self.assertRaisesRegex(RuntimeError, key + " mismatch"):
                v2.learn(model, opt, stale, device)
            torch.testing.assert_close(
                model.state_dict(), anchor.state_dict(), rtol=0, atol=0
            )
        stats = v2.learn(
            model,
            opt,
            eps,
            device,
            anchor=anchor,
            round_no=1,
            amp=device == "cuda" and torch.cuda.is_bf16_supported(),
        )
        json.dumps(stats, allow_nan=False)
        self.assertGreater(stats["anchor_kl"], 0)
        self.assertEqual(stats["effective"], stats["opportunities"])
        self.assertNotEqual(stats["loss"], scores["loss"])

    def test_cpu(self):
        self._exercise("cpu")

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA unavailable")
    def test_cuda(self):
        self._exercise("cuda")


if __name__ == "__main__":
    unittest.main()
