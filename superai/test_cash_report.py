"""Synthetic own-view production records, no engine processes."""
import csv
import json
from pathlib import Path
import struct
from tempfile import TemporaryDirectory
import unittest

import cash_report as cr


class CashReportTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def log(self, *items):
        p = self.root/"cash.csv"
        defaults = dict(frame=0, credits=100, power=50, refs=1, factories=1, miners=4, tanks=2,
                        construction="", progress=0, vehicle="", vehicle_progress=0,
                        request="", committed=0, equivalent=-1)
        with p.open("w",newline="") as stream:
            w = csv.DictWriter(stream, fieldnames=list(defaults))
            w.writeheader()
            for i, fields in enumerate(items):
                w.writerow(defaults | {"frame":i*16} | fields)
        return p

    def test_exact_callback_credit_and_flat_progress(self):
        pending = dict(construction="NAREFN", progress=45, vehicle="HTNK", vehicle_progress=24)
        self.log(dict(request=cr.REF, credits=910),pending,pending,pending,
                 dict(pending,progress=49),dict(pending,progress=100),dict(pending,progress=100),
                 dict(refs=2,credits=250))
        r = cr.summarize(self.root)
        e, = r["events"]
        self.assertTrue(e["confirmed"])
        self.assertEqual((e["sample_age"],e["credits"],e["kind"]),(0,910,"additional"))
        self.assertEqual((e["low_samples"],e["followup_samples"],e["placed_at"]),(6,7,112))
        self.assertEqual(e["longest_low_flat_frames"],32)
        self.assertEqual(r["construction_low_flat_frames"],32)
        self.assertEqual(r["vehicle_longest_low_flat_frames"],80)

    def test_rejected_order_does_not_count_as_earlier_building(self):
        first = dict(factories=0,request=cr.FACTORY)
        p = self.log(first,first,dict(factories=0,construction=cr.FACTORY),
                     {},first,dict(factories=0,construction=cr.FACTORY))
        r = cr.summarize(p)
        self.assertEqual(r["confirmed_requests"],{cr.FACTORY:2})
        attempt, start, later = r["events"]
        self.assertFalse(attempt["confirmed"])
        self.assertEqual((start["kind"],start["placed_at"]),("first",48))
        self.assertEqual((later["kind"],later["placed_at"]),("replacement",None))

    def test_gaps_and_truncation(self):
        with self.assertRaises(ValueError):
            cr.cash(self.log({},dict(frame=32)))
        p = self.root/"steps.dat"
        p.write_bytes(b"RA2TRA01bad")
        with self.assertRaises(ValueError):
            cr._observations(p, [100,100],128)

    def test_recorded_uses_dynamic_type_ids_and_observation_before_request(self):
        folder=self.root
        for loc in ("engine","replays"):
            (folder/"match"/loc).mkdir(parents=True)
        meta=dict(seed=22,map="XMP32S8.MAP")
        (folder/"duel.json").write_text(json.dumps(dict(meta, rally=[100,100])))
        (folder/"match/engine/round-1.json").write_text(json.dumps(
            dict(meta,seats=[dict(side=6)],intervalFrames=16)))
        (folder/"match/results.jsonl").write_text(json.dumps(dict(seed=22,
            nativeBrutalVerified=True,bots=dict(p1="Learner"),winner="p1",
            gameTimeFrames=3584,stateHash="af")))
        ticks=[]
        for t,code in ((369,540),(1633,551),(1921,544),(3185,545)):
            ticks.append(dict(tick=t,commands=[dict(owner=0,payload=dict(
                PlaceReadyBuilding=dict(type_id=code,rx=code-500,ry=20)))]))
        for tick,code in ((385,551),(1937,545),(3281,551)):
            ticks.append(dict(tick=tick,commands=[dict(owner=0,payload=dict(
                QueueProduction=dict(type_id=code)))]))
        ticks.append(dict(tick=3584,commands=[]))
        (folder/"match/replays/round-1.json").write_text(json.dumps(dict(
            header=dict(seed=22,map_name=meta["map"]),ending=dict(state_hash=175),
            ticks=sorted(ticks,key=lambda x:x["tick"]))))
        with (folder/"steps.dat").open("wb") as stream:
            stream.write(b"RA2TRA01")
            for frame in range(0,3584,128):
                x=[0.]*4658
                x[0],x[1]=frame/30000, (1350 if frame<=3200 else 0)/5000
                x[8],x[14]=.1*(frame>=1920),.33*(frame>=3200)
                if frame>=1664:
                    x[32:37]=[1,-.49,-.8,1,1]
                    x[9]=.1
                if frame>=3200:
                    x[40:45]=[1,-.55,-.8,1,1]
                    x[9]=.2
                stream.write(struct.pack("<4658f",*x))
        r=cr.summarize(folder)
        extra=r["events"][-1]
        self.assertEqual((extra["item"],extra["kind"],extra["existing"]),(cr.REF,"additional",1))
        self.assertEqual((extra["credits"],extra["sample_age"],extra["low_samples"]),(1350,80,2))


if __name__ == "__main__":
    unittest.main()
