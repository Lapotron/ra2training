"""CPU-only tests of the research policy, including a synthetic PPO update."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch

import learner
from structured_policy import FORMAT, HIDDEN, LAYERS, StructuredPolicy, load
import test_ml


class StructuredTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def setUp(self):
        self.addCleanup(torch.set_rng_state, torch.get_rng_state())
        torch.default_generator.manual_seed(43)
        self.parent = learner.Policy().eval()
        self.model = StructuredPolicy(self.parent, 16)

    def enable_residual(self):
        with torch.no_grad():
            self.model.delta.weight.normal_(std=.01)

    @torch.no_grad()
    def test_initial_equal_and_independent(self):
        x = torch.randn(2, 69, learner.FEATURES)
        a, v, h = self.parent(x)
        y, z, hidden = self.model(x)
        self.assertEqual(hidden.shape, (1, 2, 256 + LAYERS*HIDDEN))
        self.assertTrue(hidden[..., 256:].abs().sum() > 0)
        for actual, expected in ((y, a), (z, v), (hidden[..., :256], h)):
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        packed = torch.cat([x[0], x[1, :7]])
        torch.testing.assert_close(self.model.packed(packed, [69, 7]),
                                   self.parent.packed(packed, [69, 7]), rtol=0, atol=0)
        self.assertNotEqual(self.model.base.out.weight.data_ptr(), self.parent.out.weight.data_ptr())
        self.assertTrue(all(p.requires_grad for p in self.model.parameters()))
        self.assertTrue(7_900_000 <= sum(p.numel() for p in self.model.parameters()) <= 8_100_000)

    def test_empty_entities_and_padding(self):
        pool = self.model.pool
        context = torch.randn(3, 128)
        rows = torch.randn(3, 6, 8)
        rows[1] = 0
        padded = torch.cat((rows, torch.zeros(3, 58, 8)), 1)[:, torch.randperm(64)]
        y = pool(rows, context)
        self.assertTrue(y.isfinite().all())
        self.assertEqual(y[1].count_nonzero(), 0)
        self.assertEqual(pool(rows[:, :0], context).count_nonzero(), 0)
        torch.testing.assert_close(y, pool(padded, context))
        self.assertFalse(torch.equal(y[0], pool(rows, context+1)[0]))
        y.square().mean().backward()
        for p in pool.parameters():
            self.assertTrue(p.grad.isfinite().all())
        self.enable_residual()
        x = torch.zeros(1, 3, learner.FEATURES)
        x[0, :, 32:544] = padded.flatten(1)
        other = x.clone()
        other[0, :, 32:544] = padded[:, torch.randperm(64)].flatten(1)
        torch.testing.assert_close(self.model(x), self.model(other))

    @torch.no_grad()
    def test_chunk_continuity_causality_and_reset(self):
        self.enable_residual()
        x = torch.randn(2, 74, learner.FEATURES)
        original = self.model(x)
        altered = x.clone()
        altered[:, 64:] *= -3
        changed = self.model(altered)
        for a, b in zip(original[:2], changed[:2]):
            torch.testing.assert_close(a[:, :64], b[:, :64])
        _, _, hidden = self.model(x[:, :64])
        tail = self.model(x[:, 64:], hidden)
        for a, b in zip(original[:2], tail[:2]):
            torch.testing.assert_close(a[:, 64:], b)
        torch.testing.assert_close(original[2], tail[2])
        self.assertFalse(torch.allclose(tail[0], self.model(x[:, 64:])[0]))
        packed = self.model.packed(torch.cat((x[0], x[1, :9])), [74, 9])
        for seq, output in zip(original[:2], packed):
            torch.testing.assert_close(torch.cat((seq[0], seq[1, :9])), output)

    def test_both_recurrences_detach_at_unroll(self):
        self.enable_residual()
        x = torch.randn(68, learner.FEATURES, requires_grad=True)
        y, v = self.model.packed(x, [2, 66])
        (v[-1] + y[-1].sum()).backward()
        self.assertEqual(x.grad[:-2].count_nonzero(), 0)
        self.assertGreater(x.grad[-2:].count_nonzero(), 0)
        for layer in (self.model.gru, self.model.base.gru):
            self.assertGreater(layer.weight_hh_l0.grad.count_nonzero(), 0)

    def test_ppo_updates_both_paths_and_export_is_blocked(self):
        net = learner.Learner("cpu")
        net.model = self.model
        net.optimizer = torch.optim.Adam(net.model.parameters(), lr=3e-4)
        source = learner.Learner("cpu")
        source.model = self.parent
        ep = test_ml.annotate(source, test_ml.example(18))
        params = (self.model.base.gru.weight_ih_l0, self.model.pool.queries.weight,
                  self.model.map[0].weight, self.model.gru.weight_ih_l1, self.model.delta.weight)
        old = [p.detach().clone() for p in params]
        result = net.ppo([ep], epochs=2, verify=True)
        self.assertEqual(result["updates"], 2)
        for p, initial in zip(params, old):
            self.assertTrue(p.isfinite().all())
            self.assertFalse(torch.equal(p, initial))
        with TemporaryDirectory() as tmp:
            actor, sample = Path(tmp)/"v1.bin", Path(tmp)/"sample.pt"
            with self.assertRaisesRegex(ValueError, "separate actor format"):
                net.export(actor)
            self.assertFalse(actor.exists())
            torch.save(dict(format=FORMAT, seed=16, model=net.model.state_dict()), sample)
            restored = load(sample)
            x = torch.from_numpy(ep["x"])[None]
            torch.testing.assert_close(restored(x), self.model(x))


if __name__ == "__main__":
    unittest.main()
