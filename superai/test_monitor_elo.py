"""The read-only ratings endpoint is independent from the live training poll."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import ice_elo
import monitor
import test_monitor_wide


class RatingsAPI(unittest.TestCase):
    def setUp(self):
        self.runs = Path(self.enterContext(TemporaryDirectory())).resolve()
        self.enterContext(patch.object(monitor, "RUNS", self.runs))
        self.root = self.runs / "ice-pairs"
        self.root.mkdir()
        settings = dict(hidden=1536, parameters=7847173)
        (self.root / "state.json").write_text(json.dumps(dict(version=0, history=[], settings=settings)))

    def request(self, path="/api/ice-pairs/elo"):
        req = test_monitor_wide.WideReplays.request(path)
        monitor.Handler.do_GET(req)
        return req

    def test_read_only_fixed_branch_and_json(self):
        report = dict(rated_games=6,pairs=3,skipped_mirrors=16,invalid_pairs=0,latest=1,updated=1798310123,
                      rows=[dict(label="Paired v0000",country="Iraq",style="standard",rating=1512.0,
                                 games=6,pairs=3,wins=5,draws=0,losses=1,pool=1,role="learner",provisional=True)],
                      unrated="Paired v0001")
        with patch.object(ice_elo, "snapshot", return_value=report) as lookup:
            monitor.progress(self.root)
            lookup.assert_not_called()
            req = self.request("/api/ice-pairs/elo?root=../ice-rapid")
            req.send_response.assert_called_once_with(200)
            self.assertEqual(json.loads(req.wfile.getvalue()),report)
            lookup.assert_called_once_with(self.root)
            self.request("/api/ice-rapid/elo").send_error.assert_called_once_with(404)
            lookup.assert_called_once_with(self.root)

    def test_errors_do_not_block_retries_or_expose_details(self):
        for value in (OSError("private path"),{"rows":[float("nan")]},{"rows":None}):
            with patch.object(ice_elo,"snapshot",side_effect=[value]):
                req=self.request()
                req.send_error.assert_called_once_with(503)
                self.assertEqual(req.wfile.getvalue(),b"")
                self.assertEqual(monitor.progress(self.root)["version"],0)
        with monitor._ELO_LOCK:
            self.request().send_error.assert_called_once_with(429)
        current=json.loads(self.request().wfile.getvalue())
        self.assertEqual((current["latest"],current["rated_games"],current["rows"]),(0,0,[]))
