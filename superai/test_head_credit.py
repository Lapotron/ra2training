"""Synthetic controller-credit tests. No matches or real rollout files."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch

import head_credit
import learner


@torch.no_grad()
def episode(net, n=6):
    rng = np.random.default_rng(n)
    x = rng.normal(size=(n, learner.FEATURES)).astype(np.float32)
    x[:, 0] = np.arange(n) * 128 / 30000
    mask = np.ones((n, 4, 3), dtype=bool)
    mask[::2, 2, 2] = False
    a = rng.integers(2, size=(n, 4))
    logits, value, _ = net.model(torch.as_tensor(x, device=net.device).unsqueeze(0))
    logp, _ = learner.action_stats(logits[0], torch.as_tensor(mask, device=net.device),
                                    torch.as_tensor(a, device=net.device))
    reward = np.zeros(n, dtype=np.float32)
    reward[-1] = 1
    return dict(x=x, mask=mask, a=a, logp=logp.cpu().numpy(), reward=reward,
                value=value[0].cpu().numpy(), head_active=np.ones((n, 4), dtype=bool))


class HeadCreditTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def test_all_active_matches_verified_ppo(self):
        original, test = (learner.Learner(device="cpu", seed=11) for _ in range(2))
        samples = [episode(original, n) for n in (4, 67)]
        plain = original.ppo(samples, epochs=2, verify=True)
        stats = head_credit.fit(test, samples, epochs=2)
        self.assertEqual({k: stats[k] for k in plain}, plain)
        self.assertEqual(stats["head_counts"], [71]*4)
        for a, b in zip(original.model.parameters(), test.model.parameters(), strict=True):
            torch.testing.assert_close(a, b, rtol=0, atol=0)

    def test_inactive_heads_excluded_from_logp_entropy_and_ratio(self):
        net = learner.Learner("cpu")
        ep = episode(net, 5)
        ep["head_active"][:, [1, 3]] = False
        ep["head_active"][2] = False
        ep["policy_active"] = np.array([False, True, True, True, True])
        saved = {k: v.copy() for k, v in ep.items()}
        (out,), heads = head_credit._project(net, [ep])
        for k in saved:
            np.testing.assert_array_equal(saved[k], ep[k])
        np.testing.assert_array_equal(out["policy_active"], [False, True, False, True, True])
        game = learner._prepare(out, ppo=True)
        self.assertEqual(learner._normalize_actor([game]), 3)
        x, mask, actions, targets = map(torch.from_numpy, game)
        self.assertTrue(torch.all(mask[~heads].sum(-1) == 1))
        raw, values, _ = net.model(x.unsqueeze(0))
        raw = raw[0].detach()
        q = raw.masked_fill(~torch.from_numpy(ep["mask"]), -torch.inf).softmax(-1)
        selected = q.gather(-1, actions.unsqueeze(-1)).squeeze(-1)
        expected_logp = (selected.log()*torch.from_numpy(heads)).sum(-1)
        expected_entropy = (torch.special.entr(q).sum(-1)*torch.from_numpy(heads)).sum(-1)
        torch.testing.assert_close(targets[:, 0], expected_logp)
        # Large changes to an excluded head must leave the ratio exactly one.
        raw[~heads] = torch.tensor([500., 0., -500.])
        logits = raw.requires_grad_()
        loss = net._loss(logits, values[0].detach(), mask, actions, targets, True)
        torch.testing.assert_close(loss[3], expected_entropy)
        torch.testing.assert_close(loss[4], torch.zeros_like(loss[4]), atol=1e-6, rtol=0)
        self.assertEqual(float(loss[5].sum()), 0)
        loss[0].sum().backward()
        self.assertEqual(float(logits.grad[~heads].abs().sum()), 0)
        self.assertGreater(float(logits.grad[heads].abs().sum()), 0)

    def test_zero_influence_keeps_the_critic(self):
        net = learner.Learner("cpu")
        ep = episode(net)
        ep["head_active"][:] = False
        stats = head_credit.fit(net, [ep], epochs=1)
        self.assertEqual(stats["actor_steps"], 0)
        self.assertEqual(stats["scripted_steps"], 6)
        self.assertEqual(stats["active_heads"], 0)
        self.assertEqual(stats["scripted_heads"], 24)
        for name in ("policy_loss", "entropy", "approx_kl", "clip_fraction"):
            self.assertEqual(stats[name], 0)
        self.assertGreater(stats["value_loss"], 0)
        grad = net.model.out.weight.grad.abs()
        self.assertEqual(float(grad[:12].sum()), 0)
        self.assertGreater(float(grad[12].sum()), 0)

    def test_reject_invalid_inputs(self):
        net = learner.Learner("cpu")
        ep = episode(net)
        for bad in (None, np.ones((6, 4)), np.ones((6, 5), bool), np.ones((5, 4), bool)):
            with self.assertRaises(ValueError):
                head_credit.fit(net, [dict(ep, head_active=bad)])
        for bad in (dict(a=ep["a"]+.25), dict(x=ep["x"][:-1]), dict(mask=ep["mask"]*2)):
            with self.assertRaises(ValueError):
                head_credit.fit(net, [dict(ep, **bad)])
        ep["a"][0, 2] = 2
        ep["head_active"][0, 2] = False
        with self.assertRaises(ValueError):
            head_credit.fit(net, [ep])
        self.assertEqual(net.updates, 0)

    def test_ignored_action_or_stale_trajectory_rejected_before_update(self):
        net = learner.Learner("cpu")
        with torch.no_grad():
            net.model.out.bias[:3].copy_(torch.tensor([0., 2., -2.]))
        good = episode(net, 3)
        for key in ("a", "value", "logp"):
            bad = episode(net, 4)
            bad["head_active"][:] = False
            if key == "a":
                bad[key][0, 0] = 1 - bad[key][0, 0]
            else:
                bad[key][0] += 1
            rng = net.rng.get_state().clone()
            with self.assertRaisesRegex(RuntimeError, "Behavior policy"):
                head_credit.fit(net, [good]*learner.BATCH_GAMES + [bad], epochs=1)
            self.assertEqual(net.updates, 0)
            self.assertTrue(torch.equal(net.rng.get_state(), rng))

    def _resume(self, device):
        net = learner.Learner("cpu", seed=7)
        net.ppo([episode(net, 4)], epochs=1, verify=True)
        games = [episode(net, n) for n in (3, 7, 4, 5, 3, 5, 7, 66, 9)]
        for ep in games:
            ep["head_active"][::2, 1:] = False
            ep["head_active"][1::2] = False
        with TemporaryDirectory() as d:
            path = Path(d) / "resume.pt"
            net.save(path)
            loaded = learner.Learner(device).load(path)
        stats = head_credit.fit(loaded, games, epochs=1)
        json.dumps(stats, allow_nan=False)
        self.assertEqual(stats["updates"], 3)
        count = sum((len(g["x"])+1)//2 for g in games)
        self.assertEqual(stats["head_counts"], [count, 0, 0, 0])
        self.assertEqual(stats["actor_steps"], count)
        self.assertEqual(stats["active_heads"], count)
        self.assertEqual(float(loaded.model.out.weight.grad[3:12].abs().sum()), 0)

    def test_resume_cpu(self):
        self._resume("cpu")

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA unavailable")
    def test_resume_cuda(self):
        self._resume("cuda")


if __name__ == "__main__":
    unittest.main()
