"""Coordinator telemetry must be current, internally consistent and public."""
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import time
import unittest
from unittest.mock import patch

import monitor


class PoolMonitorTests(unittest.TestCase):
    def setUp(self):
        runs = Path(self.enterContext(TemporaryDirectory())).resolve()
        self.enterContext(patch.object(monitor,"RUNS",runs))
        self.folder = runs/"ice-remote-tactics"
        self.folder.mkdir()
        self.path = self.folder/"pool.json"
        now = time.time()
        self.live = dict(started=now-900, pid=os.getpid(), current=5, phase="collecting", batch=32,
                         hidden=1536, parameters=7847173)
        self.snapshot = dict(schema=1, active=True, updated=now, pid=os.getpid(), round=5, total=32,
                             pending=11, leased=15, verifying=2, done=4,
                             workers={"box-3":dict(leased=7,verifying=1,done=3),
                                      "PC.1_A":dict(leased=8,verifying=1,done=1)})
        (self.folder/"state.json").write_text(json.dumps(dict(version=4,history=[])))

    def progress(self, **kwargs):
        live = dict(self.live,**kwargs)
        (self.folder/"live.json").write_text(json.dumps(live))
        with patch.object(monitor.pause_control,"running",return_value=True):
            return monitor.progress(self.folder)

    def publish(self, **changes):
        self.path.write_text(json.dumps(dict(self.snapshot,**changes)))
        return self.progress().get("pool")

    def test_allowlist_drops_private_fields(self):
        self.snapshot["workers"]["box-3"]["ticket"] = "private"
        result = self.publish(join_code="private",host="private",leases=["private"])
        self.assertEqual(set(result),{"round","updated","stale","total","pending","leased",
                                     "verifying","done","workers"})
        self.assertFalse(result["stale"])
        self.assertEqual(result["workers"]["box-3"],dict(leased=7,verifying=1,done=3))
        self.assertNotIn("private",json.dumps(result))
        with patch.object(monitor.pause_control,"running",return_value=True):
            self.assertEqual(monitor.snapshot()["runs"][0]["pool"],result)

    def test_round_lifetime_and_heartbeat(self):
        self.assertNotIn("pool",self.progress())
        self.assertTrue(self.publish(updated=time.time()-120)["stale"])
        for row in (dict(active=False),dict(updated=time.time()-750),dict(updated=time.time()+15),
                    dict(updated=float("nan")),dict(pid=1),dict(round=4),dict(total=33),dict(schema=2)):
            self.assertIsNone(self.publish(**row))
        self.assertIsNotNone(self.publish())
        for phase in ("paused","learning","stopped","interrupted","starting"):
            self.assertNotIn("pool",self.progress(phase=phase))
        with patch.object(monitor.pause_control,"running",return_value=False):
            self.assertNotIn("pool",monitor.progress(self.folder))

    def test_missing_or_damaged_snapshot_is_ignored(self):
        for raw in ("","{","null","[]","1"," "*65537):
            self.path.write_text(raw)
            self.assertNotIn("pool",self.progress())
        combined = dict(leased=15,verifying=2,done=4)
        for row in (dict(workers={"<img>":combined}),dict(workers={"w"*65:combined}),
                    dict(workers={"bad":dict(combined,done=3)}),dict(workers={}),dict(workers=[]),
                    dict(active=1),dict(leased=True),dict(verifying=-1),dict(done=1.5),
                    dict(workers={"pc":dict(combined,leased="15")})):
            self.assertIsNone(self.publish(**row))
        wait = self.publish(workers={},pending=32,leased=0,verifying=0,done=0)
        self.assertEqual(wait["pending"],32)


if __name__=="__main__":
    unittest.main()
