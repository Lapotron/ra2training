"""Offline fixtures only. No game, replay, actor or optimizer execution."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import gem_trial as g


class GemProbe(unittest.TestCase):
    def setUp(self):
        self.folder = Path(self.enterContext(TemporaryDirectory()))
        self.cash = self.folder / "cash.csv"
        self.gems = self.folder / "gems.csv"
        self.cash.write_text("frame,credits,miners,refs,tanks\n0,10000,0,0,0\n16,8000,1,1,0\n32,8450,3,2,1\n")
        self.gems.write_text(",".join(g.HEADER)+"\n0,0,0,0,0,0,0,0,0,0,0,0\n"
                             "16,10,0,0,1,0,0,1,0,3,0,75\n32,8,2,1,0,1,1,0,2,0,100,0\n")

    def test_callback_deltas_not_double_counted(self):
        data = g.metrics(self.folder,48)
        self.assertEqual((data["gem_pickups"],data["ore_pickups"],data["pickup_value"]),(2,3,175))
        self.assertEqual((data["visible_peak"],data["visible_callbacks"],data["reachable_callbacks"]),(10,2,1))
        self.assertEqual((data["observed_credit_rises"],data["net_cash_change"]),(450,-1550))
        self.assertEqual((data["third_miner"],data["miner_samples"],data["miners"]),(32,4,3))
        self.gems.unlink()
        self.assertNotIn("pickup_value",g.metrics(self.folder,48,reference=True))

    def test_corrupt_or_incomplete_log(self):
        data=self.gems.read_text()
        for other in (data.replace("100,0","99,0"), data.replace("16,10","32,10"),
                      data.replace("visible","unknown"), data.replace("32,8","32,-8"),
                      data+"48,0,0,0,0,0,0,0,0,0,0,0\n",data[:data.index("32,")]):
            self.gems.write_text(other)
            with self.assertRaises(ValueError):
                g.metrics(self.folder,48)
        self.gems.write_text(data)
        self.cash.write_text(self.cash.read_text().replace("16,8000","16,"))
        with self.assertRaises(ValueError):
            g.metrics(self.folder,48)

    def test_both_starts_fresh_seeds_only(self):
        cases=g.fixtures(476400000,2,6)
        self.assertEqual([(c["seed"],c["swap"]) for c in cases],
                         [(476400000,False),(476400000,True),(476400001,False),(476400001,True)])
        for args in ((476500000,1,6),(476499999,2,6),(476400000,5,6),(476400000,1,1)):
            with self.assertRaises(ValueError):
                g.fixtures(*args)
        with patch.object(g,"ROOT",self.folder),patch.object(g.duel,"RUNS",self.folder):
            g.fresh(cases)
            (self.folder/"trial").mkdir()
            g.duel.write(self.folder/"trial/plan.json",dict(fixtures=cases))
            with self.assertRaises(ValueError):
                g.fresh(cases)

    def test_probe_limits_before_executing_anything(self):
        for params in (dict(frames=50000),dict(workers=5),dict(minutes=0)):
            with self.assertRaises(ValueError):
                g.run(self.folder/"missing.exe",476400000,**params)

    def test_ice_holdout_does_not_change_training_room(self):
        original=g.arena.MAPS["ice"]
        with patch.dict(g.arena.MAPS):
            self.assertEqual(g.ice_room([0,6]),"ice")
            key=g.ice_room([1,5])
            self.assertEqual(g.arena.MAPS[key],(original[0],(1,5),original[2]))
            self.assertEqual(g.arena.MAPS["ice"],original)
            for starts in ([0,0], [1,8], [-1,5], [0], [True,4], None):
                with self.assertRaises(ValueError):
                    g.ice_room(starts)

    def test_reference_parity_and_full_horizon_required(self):
        actors={m:dict(sha="old" if m=="reference" else "new") for m in ("base","gem","reference")}
        plan=dict(mechanics_only=True,fixtures=g.fixtures(476400000,1,6),actors=actors,frame_limit=8192)
        rows=[]
        for case in plan["fixtures"]:
            for mode in actors:
                data=g.metrics(self.folder,48,reference=mode=="reference")
                if mode=="gem":
                    data["pickup_value"]+=25
                rows.append(dict(**case,mode=mode,verified=True,frames=8192,weights=g.WEIGHTS,book=g.BOOK,
                                 actor=actors[mode]["sha"],metrics=data,state="a",evidence=dict.fromkeys(g.ARTIFACTS,"x")))
        result=g.summarize(plan,rows)
        self.assertTrue(result["reference_parity"])
        self.assertEqual((result["verified_probes"],result["delta"]["pickup_value"]),(6,50))
        self.assertNotIn("score",result)
        for row,change in ((2,dict(state="b")),(1,dict(frames=8100)),(3,dict(actor="old")),
                           (2,dict(verified=False)),(4,dict(swap=False))):
            bad=deepcopy(rows)
            bad[row].update(change)
            with self.assertRaises(ValueError):
                g.summarize(plan,bad)
        with self.assertRaises(ValueError):
            g.summarize(plan,rows[:-1])
        rows[2]["evidence"]["steps.dat"]="other"
        with self.assertRaises(ValueError):
            g.summarize(plan,rows)
