"""The cheap production experiment must not train or select on future matches."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

import composition_study as lab


class TestCompositionStudy(unittest.TestCase):
    def test_weak_labels_require_armor_and_visible_evidence(self):
        x=np.zeros((6,32),np.float32)
        x[1:,13]=.2
        x[[0,2,3],19]=.1
        x[[3,4],20]=.2
        x[5,20]=.1
        self.assertEqual(lab.advice(x).tolist(), [0,0,1,1,2,0])

    def test_unchanged_teacher_controls_and_divergence(self):
        h=torch.eye(3)
        y=torch.arange(3)
        logits=torch.zeros((3,3))
        step, scale=lab.fit((h,logits,y))
        report=lab.measure((h,logits,y),step)
        self.assertEqual(report["abstain"]["changed"],0)
        self.assertGreater(scale,0)
        self.assertEqual(report["abstain"]["kl"],0)
        for key in ("air","infantry"):
            self.assertLessEqual(report[key]["kl"],lab.retention.BUDGET)
            self.assertGreater(report[key]["after"],report[key]["before"])
        self.assertTrue(torch.equal(logits,torch.zeros_like(logits)))
        with self.assertRaises(ValueError):
            lab.fit((h[:2],logits[:2],y[:2]))

    def test_reject_overlapping_windows_or_seeds_before_loading_model(self):
        with patch.object(lab.lab,"seeds",return_value={12}):
            with self.assertRaises(ValueError):
                lab.study(None,1,4,4,6)
            with self.assertRaises(ValueError):
                lab.study(None,1,4,5,6)
            with self.assertRaises(ValueError):
                lab.study(None,1,4,games=SimpleNamespace(seed=11,seeds=2))
