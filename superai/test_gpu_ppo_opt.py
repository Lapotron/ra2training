"""Parity and safety gates for the isolated packed recurrent learner."""

from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch

import gpu_ppo_opt as fast
import ice_pilot
import ice_runner
import ice_training
import learn_v2 as v2
from test_learn_v2 import annotate, example


class GPUUpdateTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def test_masks_and_gradient(self):
        torch.manual_seed(88)
        z = torch.randn((6, 3, 24), requires_grad=True)
        gold = z.detach().clone().requires_grad_(True)
        mask = torch.rand_like(z) > .4
        mask[0] = False
        mask[..., v2.OFFSETS] = True
        a = torch.zeros(6, 3, 4, dtype=torch.long)
        ref = v2._log_probs(torch.randn_like(z), mask)
        old = v2.action_stats(gold, mask, a, ref)
        new = fast.action_stats(z, mask, a, ref)
        torch.testing.assert_close(old, new)
        sum(x.sum() for x in old).backward()
        sum(x.sum() for x in new).backward()
        torch.testing.assert_close(gold.grad, z.grad)
        self.assertFalse(z.grad[~mask].any())
        self.assertFalse(z.grad[0].any())

    def test_segment_boundaries(self):
        torch.manual_seed(31)
        gru = torch.nn.GRU(12, 18, batch_first=True).double()
        lengths = [1, 64, 65, 191, 127, 248]
        x = torch.randn(sum(lengths), 12, dtype=torch.double, requires_grad=True)
        y = fast.recurrent(gru, x, lengths)
        groups = x.split(lengths)
        # Single-game reference, including the frames after the first gradient boundary.
        expected = torch.cat([gru(g[None])[0][0] for g in groups])
        torch.testing.assert_close(y, expected, atol=1e-10, rtol=1e-10)
        with torch.no_grad():
            torch.testing.assert_close(fast.recurrent(gru, x, lengths), expected)
        y[1 + 64 + 64].sum().backward()
        self.assertFalse(x.grad[:129].any())
        self.assertTrue(x.grad[129].any())
        self.assertFalse(x.grad[130:].any())

    def test_truncated_gradient_matches_reference(self):
        torch.manual_seed(27)
        a = v2.Policy()
        b = fast.Policy()
        b.load_state_dict(a.state_dict())
        lengths = [63, 64, 1, 137, 65]
        x = torch.randn(sum(lengths), v2.FEATURES)
        before = a.packed(x, lengths)
        after = b.packed(x, lengths)
        torch.testing.assert_close(before, after, atol=3e-6, rtol=2e-5)
        before.square().mean().backward()
        after.square().mean().backward()
        for p, q in zip(a.parameters(), b.parameters(), strict=True):
            torch.testing.assert_close(p.grad, q.grad, atol=1e-7, rtol=1e-5)

    def test_stale_rejection(self):
        model = fast.Policy()
        old = deepcopy(model.state_dict())
        e = annotate(model, example(78))
        e["logp"][10] += 0.12
        with self.assertRaisesRegex(RuntimeError, "logp mismatch"):
            fast.learn(model, torch.optim.Adam(model.parameters()), [e], "cpu")
        torch.testing.assert_close(old, model.state_dict(), atol=0, rtol=0)

    def test_round_guard(self):
        for ids in ([], [1, 1], [0], [10]):
            with self.assertRaises(ValueError):
                fast.benchmark(ids, 1)

    def test_opt_in_and_resume_pinning(self):
        old = dict(progress={})
        self.assertIs(ice_training._backend(old), v2)
        self.assertFalse(ice_pilot.configure_parallel_ppo(old))
        self.assertFalse(old["progress"]["parallel_ppo"])
        self.assertTrue(ice_pilot.configure_parallel_ppo(old, True))
        self.assertEqual(set(old["ppo_hashes"]), {"gpu_ppo_opt.py", "learn_v2.py"})
        resumed = deepcopy(old)
        self.assertFalse(ice_pilot.configure_parallel_ppo(resumed))
        self.assertTrue(resumed["progress"]["parallel_ppo"])
        self.assertIs(ice_training._backend(resumed), fast)
        resumed["ppo_hashes"]["gpu_ppo_opt.py"] = "stale"
        with self.assertRaisesRegex(ValueError, "Pinned PPO"):
            ice_training._backend(resumed)
        self.assertTrue(ice_pilot.configure_parallel_ppo(resumed, False))
        self.assertIs(ice_training._backend(resumed), v2)
        self.assertNotIn("ppo_hashes", resumed)

    def test_restore_legacy_checkpoint_with_parallel_backend(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            model = v2.Policy()
            optimizer = ice_training.adam(model)
            for p in model.parameters():
                p.grad = torch.full_like(p, 1e-5)
            optimizer.step()
            pt, binary, exe = root / "trial.pt", root / "trial.bin", root / "stub.exe"
            rng = torch.get_rng_state()
            torch.save(dict(format=v2.MODEL_MAGIC, model=model.state_dict(),
                            anchor=model.state_dict(), optimizer=optimizer.state_dict(),
                            round=2, rng=rng), pt)
            v2.export(model, binary)
            binary.with_suffix(".book").write_text("test fixture")
            exe.write_bytes(b"unused")
            state = dict(progress=dict(round=2), checkpoint=ice_runner.digest(pt),
                         latest=ice_runner.snapshot(exe, binary))
            ice_pilot.configure_parallel_ppo(state, True)
            resumed, opt, anchor = ice_training.restore(state, "cpu")
            self.assertIsInstance(resumed, fast.Policy)
            self.assertIsInstance(anchor, fast.Policy)
            torch.testing.assert_close(torch.get_rng_state(), rng)
            torch.testing.assert_close(resumed.state_dict(), model.state_dict())
            torch.testing.assert_close(opt.state_dict()["state"], optimizer.state_dict()["state"])
            v2.export(resumed, root / "resumed.bin")
            self.assertEqual(binary.read_bytes(), (root / "resumed.bin").read_bytes())

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA unavailable")
    def test_cuda_from_identical_snapshot(self):
        torch.manual_seed(159)
        policy = v2.Policy()
        ep = [annotate(policy, example(n, n)) for n in (3, 26, 68, 143, 137, 63)]
        adam = torch.optim.Adam(policy.parameters(), lr=3e-4, fused=True)
        for warm in (False, True):
            if warm:
                for p in policy.parameters():
                    p.grad = torch.full_like(p, 1e-5)
                adam.step()
                ep = [annotate(policy, e) for e in ep]
            data = dict(model=policy.state_dict(), anchor=policy.state_dict(), rng=torch.get_rng_state(),
                        optimizer=adam.state_dict())
            stock = fast._run(data, ep, 1, False, False)
            with patch.object(v2, "learn", wraps=v2.learn) as stock_path:
                opt = fast._run(data, ep, 1, True, False)
                self.assertEqual(stock_path.called, not warm)
            result = fast.compare(stock, opt)
            self.assertTrue(result["parity"], result)


if __name__ == "__main__":
    unittest.main()
