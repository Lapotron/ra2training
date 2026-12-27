import unittest

import torch

from unit_policy import Agent, Units


class PolicyTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(1)
        torch.set_num_threads(2)
        self.bot = Agent().eval()
        self.x = torch.randn((2, 5, 4728))
        self.mask = torch.ones((2, 5, 24), dtype=torch.bool)
        self.a = torch.zeros((2, 5, 4), dtype=torch.long)

    def test_actions_depend_only_on_allowed_prefix(self):
        before = self.bot(self.x, self.mask, self.a)[0]
        self.a[:, :, 1] = 3
        self.a[:, :, 3] = 1
        torch.testing.assert_close(before, self.bot(self.x, self.mask, self.a)[0])
        self.a[:, :, 2] = 1
        after = self.bot(self.x, self.mask, self.a)[0]
        torch.testing.assert_close(before[:, :, :19], after[:, :, :19])
        self.assertFalse(torch.equal(after[:, :, 19:], before[:, :, 19:]))
        self.x[:, 3:] = 1e3
        torch.testing.assert_close(
            after[:, :3], self.bot(self.x, self.mask, self.a)[0][:, :3]
        )

    def test_online_equals_batched(self):
        from transformer_probe import clean, prior_actions

        self.mask[..., 0] = False
        self.mask[..., 16] = False
        obs = self.x[..., :4704].contiguous()
        a = h = None
        seq = []
        for i in range(obs.size(1)):
            a, lp, h = self.bot.act(obs[:, i], self.mask[:, i], a, h)
            self.assertTrue(torch.isfinite(lp).all())
            self.assertTrue((a[:, 0] != 0).all() and (a[:, 2] != 0).all())
            seq.append(a)
        acts = torch.stack(seq, 1)
        batch = torch.stack(
            [torch.cat((clean(o), prior_actions(z)), -1) for o, z in zip(obs, acts)]
        )
        _, actions, _ = self.bot(batch, self.mask)
        torch.testing.assert_close(actions, acts)
        with self.assertRaises(ValueError):
            self.bot.act(obs[:, 0], self.mask[:, 0] & False)

    def test_roster_permutation_and_empty(self):
        encoder = Units(True)
        rows = torch.randn(4, 64, 8)
        rows[0] = 0
        rows[:, 18:] = 0
        y = encoder(rows)
        self.assertTrue(torch.isfinite(y).all())
        torch.testing.assert_close(
            y, encoder(rows[:, torch.randperm(64)]), atol=2e-6, rtol=2e-5
        )
        rows[:, 18:, 1:] = 400
        torch.testing.assert_close(y, encoder(rows))
