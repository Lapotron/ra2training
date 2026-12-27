from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch

import learner
import test_ml
from wide_policy import export_width, widened


class WidePolicyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def setUp(self):
        self.addCleanup(torch.set_rng_state, torch.get_rng_state())
        torch.default_generator.manual_seed(8)
        self.base = learner.Policy().eval()

    def test_independent_reproducible_control_and_expansion(self):
        source = self.base.double().requires_grad_(False)
        before = torch.get_rng_state()
        control = widened(source, 256, 1)
        first = widened(source, 512, 2)
        again = widened(source, 512, 2)
        other = widened(source, 512, 3)
        self.assertTrue(torch.equal(before, torch.get_rng_state()))
        for a, b in zip(source.actor_parameters(), control.actor_parameters(), strict=True):
            self.assertTrue(torch.equal(a, b))
            self.assertNotEqual(a.data_ptr(), b.data_ptr())
        for a, b in zip(first.parameters(), again.parameters(), strict=True):
            self.assertTrue(torch.equal(a, b))
            self.assertTrue(a.requires_grad)
            self.assertEqual(a.dtype, torch.float64)
        self.assertFalse(first.training)
        self.assertFalse(torch.equal(first.gru.weight_ih_l0, other.gru.weight_ih_l0))
        with self.assertRaisesRegex(ValueError, "V1 binary"):
            list(first.actor_parameters())

    @torch.no_grad()
    def test_logits_values_and_recurrent_prefix(self):
        x = torch.randn(2, 75, learner.FEATURES)
        logits, value, state = self.base(x)
        for width in (512, 768, 1536):
            with self.subTest(width=width):
                model = widened(self.base, width, 123)
                y, v, h = model(x)
                self.assertEqual(h.shape, (1, 2, width))
                self.assertTrue(h[..., 256:].abs().sum() > 0)
                for actual, expected in ((y, logits), (v, value), (h[..., :256], state)):
                    torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-6)
                _, _, prefix = self.base(x[:, :32])
                initial = torch.nn.functional.pad(prefix, (0, width - 256))
                tail, val, _ = model(x[:, 32:], initial)
                torch.testing.assert_close(tail, logits[:, 32:], atol=1e-6, rtol=1e-6)
                torch.testing.assert_close(val, value[:, 32:], atol=1e-6, rtol=1e-6)

    def test_packed_variable_lengths_and_truncation(self):
        lengths = [2, learner.UNROLL*2 + 3, 9]
        x = torch.randn(sum(lengths), learner.FEATURES, requires_grad=True)
        with torch.no_grad():
            expected = self.base.packed(x, lengths)
        for width in (512, 768, 1536):
            with self.subTest(width=width):
                model = widened(self.base, width, 33)
                out = model.packed(x, lengths)
                torch.testing.assert_close(out, expected, atol=1e-6, rtol=1e-6)
                last = lengths[0] + lengths[1] - 1
                grad = torch.autograd.grad(out[1][last], x)[0]
                self.assertEqual(grad[:last-2].count_nonzero(), 0)
                self.assertTrue(grad[last-2:last+1].abs().sum() > 0)
                self.assertEqual(grad[last+1:].count_nonzero(), 0)

    def test_verified_ppo_learns_new_features(self):
        net = learner.Learner("cpu")
        x = torch.randn(1, 17, learner.FEATURES)
        mask = torch.ones(17, 4, 3, dtype=torch.bool)
        mask[:, 1, 1] = False
        actions = torch.zeros(17, 4, dtype=torch.long)
        with torch.no_grad():
            logits, values, _ = self.base(x)
            logp, _ = learner.action_stats(logits[0], mask, actions)
        episode = dict(x=x[0].numpy(), mask=mask.numpy(), a=actions.numpy(),
                       logp=logp.numpy(), value=values[0].numpy(),
                       reward=np.linspace(0, .2, 17, dtype=np.float32))
        net.model = widened(self.base, 512, 5)
        net.optimizer = torch.optim.Adam(net.model.parameters(), lr=3e-4)
        new_rows = net.model.gru.weight_ih_l0[256:512]
        original = new_rows.detach().clone()
        self.assertEqual(net.model.out.weight[:, 256:].count_nonzero(), 0)
        result = net.ppo([episode], epochs=2, verify=True)
        self.assertEqual(result["updates"], 2)
        self.assertTrue(np.isfinite(result["loss"]))
        self.assertGreater(net.model.out.weight[:, 256:].count_nonzero(), 0)
        self.assertFalse(torch.equal(new_rows, original))
        with torch.no_grad():
            torch.testing.assert_close(self.base(x)[0], logits, atol=0, rtol=0)

    def test_invalid_width_and_source(self):
        for width in (0, 255, 512.0, 1024):
            with self.assertRaises(ValueError):
                widened(self.base, width, 0)
        with self.assertRaises(ValueError):
            widened(widened(self.base, 512, 7), 768, 7)

    def test_export_compatibility_and_atomic_failure(self):
        with TemporaryDirectory() as tmp:
            net = learner.Learner("cpu")
            v1, other = Path(tmp)/"v1.bin", Path(tmp)/"other.bin"
            net.export(v1)
            export_width(widened(net.model, 256, 1), other)
            self.assertEqual(v1.read_bytes(), other.read_bytes())
            broken = widened(self.base, 768, 23)
            with torch.no_grad():
                broken.out.bias[12] = float("nan")
            with self.assertRaises(ValueError):
                export_width(broken, other)
            self.assertEqual(v1.read_bytes(), other.read_bytes())

    @torch.no_grad()
    def test_wide_native_parity_and_header_check(self):
        x = test_ml.example(71)["x"]
        for width in (512, 768, 1536):
            with self.subTest(width=width), TemporaryDirectory() as tmp:
                model = widened(self.base, width, 11)
                # Activate every direction so an accidental V1 slice fails.
                model.gru.weight_hh_l0[:, 256:].uniform_(-.02, .02)
                model.out.weight[:, 256:].uniform_(-.02, .02)
                logits, values, _ = model(torch.from_numpy(x).unsqueeze(0))
                expected = torch.cat([logits.flatten(-2), values.unsqueeze(-1)], -1)[0].numpy()
                root = Path(tmp)
                source = f"#define EXPERIMENTAL_GRU {width}\n" + test_ml.PROBE
                with patch.object(test_ml, "PROBE", source):
                    probe = test_ml.build_probe(root)
                weights, inputs, outputs = (root/k for k in ("model.bin", "x.bin", "y.bin"))
                export_width(model, weights)
                x.tofile(inputs)
                command = [probe, weights, inputs, outputs]
                subprocess.run(command, check=True)
                actual = np.fromfile(outputs, dtype="<f4").reshape(-1, 13)
                np.testing.assert_allclose(actual, expected, atol=3e-6, rtol=1e-5)
                with weights.open("r+b") as stream:
                    header = b"RA2G1536" if width == 1536 else f"RA2GR{width}".encode("ascii")
                    self.assertEqual(stream.read(8), header)
                    stream.seek(0)
                    stream.write(learner.MODEL_MAGIC)
                self.assertEqual(subprocess.run(command).returncode, 2)


if __name__ == "__main__":
    unittest.main()
