"""Exercise the actual loopback HTTP handler on an isolated remote league."""
from http.client import HTTPConnection
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import threading
import time
import unittest
from unittest.mock import patch

import monitor
import pause_control as pc


class PauseTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory())).resolve()
        self.enterContext(patch.object(monitor, "RUNS", self.root))
        self.enterContext(patch.object(monitor, "LOCAL_OUT", None))
        self.run = self.root / "ice-remote-v0047"
        self.run.mkdir()
        self.journal = self.run / "state.json"
        self.journal.write_text(json.dumps(dict(version=0, history=[], settings=dict(
            hidden=1536, parameters=7847173, experiment="remote-ice-v1", batch=32))))
        self.live = dict(phase="collecting", pid=os.getpid(), started=time.time(),
                         pause_id="a"*32, workers=32, current=1, goal=3)
        self.save()
        self.server = self.enterContext(monitor.MonitorServer(("127.0.0.1", 0), monitor.Handler))
        with patch.object(monitor.threading, "Thread"):
            self.server.stream = monitor.Stream()
        worker = threading.Thread(target=self.server.serve_forever, args=(0.02,), daemon=True)
        worker.start()
        self.addCleanup(worker.join, 2)
        self.addCleanup(self.server.shutdown)
        self.pause = pc.marker(self.run, self.live["pause_id"])

    def save(self, **changes):
        self.live.update(changes)
        (self.run / "live.json").write_text(json.dumps(self.live))
        if hasattr(self, "server"):
            self.server.stream.updated = 0

    def post(self, action="pause", source="training-remote47", token=None, origin=None, header="training"):
        port = self.server.server_port
        conn = HTTPConnection("127.0.0.1", port, timeout=3)
        try:
            token = token or self.live["pause_id"]
            conn.request("POST", f"/api/training/{source}/{token}/{action}", headers={
                "X-SuperAI": header, "Origin": origin or f"http://127.0.0.1:{port}"})
            response = conn.getresponse()
            response.read()
            return response.status
        finally:
            conn.close()

    def status(self):
        return json.loads(self.server.stream.get())["runs"][0]["control"]

    def test_pause_cancel_and_resume_at_checkpoint(self):
        before = self.journal.read_bytes()
        self.assertEqual(self.status()["state"], "running")
        self.assertEqual(self.post(), 204)
        self.assertEqual(self.post(), 204)
        self.assertEqual(self.status()["state"], "pending")
        self.assertEqual(self.post("resume"), 204)
        self.assertFalse(self.pause.exists())
        self.assertEqual(self.post(), 204)
        def acknowledge(phase, current):
            self.save(phase=phase, current=current)
            self.assertEqual(self.status()["state"], "paused")
            self.assertEqual(self.post("resume"), 204)
            self.assertEqual(self.status()["state"], "resuming")
        pc.wait_at_checkpoint(self.run, self.live["pause_id"], time.monotonic()+2, acknowledge, 2)
        self.assertEqual(self.live["phase"], "paused")
        self.assertFalse(self.pause.exists())
        self.assertEqual(before, self.journal.read_bytes())

    def test_other_runs_stale_sessions_and_origins(self):
        self.assertEqual(self.post(origin="http://example.org"), 403)
        self.assertEqual(self.post(header="watch"), 403)
        self.assertEqual(self.post(source="unknown"), 409)
        self.assertEqual(self.post(token="b"*32), 409)
        self.save(phase="complete")
        self.assertEqual(self.post(), 409)
        self.save(phase="collecting", started=0)
        self.assertEqual(self.post(), 409)
        self.assertFalse(self.pause.exists())
        self.assertFalse((self.run/"STOP").exists())

    def test_stop_and_deadline_take_precedence(self):
        self.assertEqual(self.post(), 204)
        with patch.object(pc.time, "sleep", side_effect=AssertionError("past deadline")):
            pc.wait_at_checkpoint(self.run, self.live["pause_id"], 0, lambda *_: None, 1)
            (self.run/"STOP").write_text("manual")
            pc.wait_at_checkpoint(self.run, self.live["pause_id"], time.monotonic()+4, lambda *_: None, 1)
        self.assertEqual(self.post("resume"), 409)
        self.assertEqual((self.run/"STOP").read_text(), "manual")

    def test_existing_trainer_can_finish_and_stop(self):
        del self.live["pause_id"]
        self.save()
        info = self.status()
        self.assertTrue(info["legacy"])
        self.assertEqual(self.post(token=info["id"]), 204)
        self.assertEqual(self.status()["state"], "stopping")
        self.assertEqual(self.post("resume", token=info["id"]), 409)
        self.assertTrue((self.run/"STOP").exists())

    def test_never_remove_unrecognized_file(self):
        self.pause.write_text("unrelated")
        self.assertEqual(self.post("resume"), 409)
        self.assertEqual(self.pause.read_text(), "unrelated")
