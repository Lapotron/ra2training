"""Small CPU tests for the offline value replay study."""
import unittest
from unittest.mock import patch
from types import SimpleNamespace

import numpy as np
import torch

import value_replay as lab


class TestValueReplay(unittest.TestCase):
    def test_regularized_step_reduces_error_and_caps_rms(self):
        h = torch.tensor([[1.,1.],[-1.,1.],[0.,1.]])
        data = (h, torch.tensor([1.,-1.,0.]), torch.zeros(3))
        step = lab.correction(data, .01)
        self.assertLess(lab.measure(data,step), lab.measure(data))
        self.assertAlmostEqual(float((h @ step).square().mean().sqrt()), .08, places=6)
        self.assertTrue(torch.equal(data[2],torch.zeros(3)))
        for ridge in (0., -1., float("inf"), float("nan")):
            with self.assertRaises(ValueError):
                lab.correction(data,ridge)

    def test_collect_preserves_seat_boundaries_and_removes_hooks(self):
        out = torch.nn.Linear(1536,13)
        def packed(x, lengths):
            self.assertEqual(lengths, [2,1])
            return None, out(x)[:,-1]
        model = SimpleNamespace(out=out,packed=packed)
        net = SimpleNamespace(device="cpu",model=model)
        rows = [dict(x=np.full((n,1536),i,np.float32),reward=np.array(rewards,np.float32))
                for i,(n,rewards) in enumerate([(2,[0.,1.]),(1,[-1.])])]
        h, target, v = lab.encode(net,rows)
        self.assertEqual(h.shape,(3,1537))
        self.assertTrue(torch.equal(h[:,-1],torch.ones(3)))
        self.assertTrue(torch.equal(h[:,0],torch.tensor([0.,0.,1.])))
        self.assertTrue(torch.equal(target,torch.tensor([lab.learner.GAMMA,1.,-1.])))
        self.assertFalse(v.requires_grad)
        self.assertFalse(out._forward_pre_hooks)
        with patch.object(model,"packed",side_effect=RuntimeError):
            with self.assertRaises(RuntimeError):
                lab.encode(net,rows)
        self.assertFalse(out._forward_pre_hooks)

    def test_invalid_round_cannot_be_used(self):
        with patch.object(lab.credit_study,"read_round",return_value=("model",[],[])):
            with self.assertRaises(ValueError):
                lab.verified(None,5)
