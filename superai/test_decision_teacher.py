"""Check demonstration alignment, transfer and model drift without launching games."""

import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch

import decision_teacher as teacher
import pilot_replays


class MinerTeacher(unittest.TestCase):
    def setUp(self):
        root=self.enterContext(TemporaryDirectory())
        self.root=Path(root)
        self.ep=dict(x=np.zeros((2,4640)),a=np.full((2,4),2),
                     head_active=np.ones((2,4),bool),mask=np.ones((2,4,3),bool))
        self.ep["x"][:,[8,13]]=.2
        self.rows=[dict(frame=i*16,decision=2,unit_request="HARV" if i==8 else "",
                        vehicle="",request="",miners=3 if i>=12 else 2,free=1700,radar=0,
                        tanks=2,refs=1,factories=1,power=15,committed=0) for i in range(16)]

    def labels(self, rows):
        with (self.root/"cash.csv").open("w",newline="") as f:
            writer=csv.DictWriter(f,fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)
        return teacher.examples(self.root,self.ep,256).tolist()

    def test_first_completed_purchase(self):
        self.assertEqual(self.labels(self.rows),[False,True])
        for change in (dict(tanks=1),dict(power=100),dict(committed=900),dict(free=1650),
                       dict(request="NAPOWR"),dict(radar=1),dict(vehicle="HARV")):
            copy=list(self.rows)
            copy[8]=dict(copy[8],**change)
            self.assertFalse(any(self.labels(copy)))
        self.assertFalse(any(self.labels([dict(r,miners=2) for r in self.rows])))
        replacement=list(self.rows)
        replacement[3]=dict(replacement[3],miners=3)
        self.assertFalse(any(self.labels(replacement)))
        self.ep["head_active"][1,0]=False
        self.assertFalse(any(self.labels(self.rows)))

    def test_bad_clock_and_mid_window(self):
        copy=list(self.rows)
        copy[8]=dict(copy[8],unit_request="")
        copy[9]=dict(copy[9],unit_request="HARV")
        self.assertFalse(any(self.labels(copy)))
        with self.assertRaises(ValueError):
            self.labels(self.rows[1:])
        with self.assertRaises(ValueError):
            self.labels([dict(r,decision=1) for r in self.rows])

    def test_supervision_preserves_relative_growth_and_tech_logits(self):
        x=torch.eye(7)
        x=torch.cat((x[:1],x))
        initial=torch.tensor([[.3]*7, [.1]*7, [.2]*7])
        hit=torch.arange(len(x))<2
        fitted=teacher.solve(x,hit,initial)
        report=teacher.score(x,hit,initial,fitted)
        self.assertEqual((report["before"],report["after"],report["other_changes"]),(0,2,0))
        self.assertLess(report["other_kl"],teacher.TRUST)
        torch.testing.assert_close(fitted[1]-fitted[2],initial[1]-initial[2])
        with self.assertRaises(ValueError):
            teacher.solve(x,~torch.ones_like(hit),initial)

    def test_teacher_replay_keys(self):
        key="decision-fc5a8d5683-teacher_463102500_student"
        self.assertRegex(key,"^"+pilot_replays.KEY+"$")
        for bad in ("../"+key,key.replace("teacher","collect"),key.replace("student","gae95")):
            with self.assertRaises(ValueError):
                pilot_replays.recorded(bad)


if __name__=="__main__":
    unittest.main()
