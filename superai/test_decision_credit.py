import unittest

import numpy as np
import torch

import decision_credit
import learner


def game(n=10):
    masks = np.ones((n, 4, 3), bool)
    masks[:, 2, 1:] = False
    masks[:, 3, (0, 2)] = False
    return dict(
        x=np.zeros((n, learner.FEATURES), np.float32),
        mask=masks,
        a=masks.argmax(-1),
        reward=np.linspace(0.1, 1, n),
        value=np.zeros(n),
        logp=np.zeros(n),
    )


class Influence(unittest.TestCase):
    row = dict(kind="brutal", opening="R591", context=3)

    def test_keep_first_possible_contact_and_recovery(self):
        for col in [14, 17, 18, 21, 22]:
            ep = game()
            ep["x"][5, col] = 0.1
            decision_credit.apply(self.row, ep)
            self.assertEqual(ep["policy_active"].tolist(), [False] * 4 + [True] * 6)
        ep = game()
        ep["mask"][3, 3, 0] = True
        decision_credit.apply(self.row, ep)
        self.assertEqual(ep["policy_active"].tolist(), [False] * 2 + [True] * 8)

    def test_near_unchanged(self):
        for row in [
            dict(self.row, context=2),
            dict(self.row, opening="DDEEE"),
            dict(kind="demo0"),
        ]:
            ep = game()
            decision_credit.apply(row, ep)
            self.assertTrue(ep["policy_active"].all())

    def test_loss_and_targets(self):
        ep = game()
        ep["x"][6, 14] = 0.33
        original = learner._prepare(ep, True)[-1]
        decision_credit.apply(self.row, ep)
        prepared = learner._prepare(ep, True)
        self.assertEqual(learner._normalize_actor([prepared]), 5)
        x, mask, actions, t = [torch.from_numpy(col) for col in prepared]
        np.testing.assert_allclose(original[:, 2:4], t[:, 2:4])
        self.assertAlmostEqual(t[5:, 1].mean().item(), 0, places=5)
        self.assertAlmostEqual(t[5:, 1].std(unbiased=False).item(), 1, places=5)
        logits = torch.linspace(-1, 1, 120).view(10, 4, 3).requires_grad_()
        values = torch.zeros(10, requires_grad=True)
        loss = learner.Learner._loss(logits, values, mask, actions, t, True)
        loss[0].sum().backward()
        self.assertEqual(logits.grad[:5].abs().sum(), 0)
        self.assertGreater(logits.grad[5:].abs().sum(), 0)
        self.assertTrue(values.grad.ne(0).all())
        self.assertEqual(loss[3][:5].sum(), 0)

    def test_masked_behavior_still_checked(self):
        net = learner.Learner("cpu")
        ep = game()
        decision_credit.apply(self.row, ep)
        with self.assertRaisesRegex(RuntimeError, "Behavior policy logp"):
            net.ppo([ep], epochs=1, verify=True)
        self.assertEqual(net.updates, 0)
        ep["policy_active"] = np.full(10, 1.5)
        with self.assertRaises(ValueError):
            learner._prepare(ep, True)

    def test_critic_only(self):
        ep = game()
        ep["policy_active"] = np.zeros(len(ep["x"]))
        prepared = learner._prepare(ep, True)
        self.assertEqual(learner._normalize_actor([prepared]), 0)
        self.assertFalse(prepared[-1][:, 1].any())
        self.assertTrue(prepared[-1][:, 2].all())
