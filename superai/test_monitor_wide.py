"""Status and chart data for the isolated GRU 1536 run."""
import json
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import monitor


class WideStatus(unittest.TestCase):
    def test_windows_denied_port_falls_back_to_loopback(self):
        with patch.object(monitor, "MonitorServer", side_effect=[PermissionError(10013, "denied"), 42]) as bind, \
             patch.object(monitor, "HTTPConnection") as client:
            client.return_value.request.side_effect = ConnectionRefusedError(10061, "refused")
            self.assertEqual(monitor.bind_monitor(8766, reopen=True), 42)
            bind.assert_called_with(("127.0.0.1", 0), monitor.Handler)
            client.return_value.close.assert_called_once()

    def test_existing_monitor_reopens_without_another_listener(self):
        with patch.object(monitor, "MonitorServer", side_effect=OSError(10048, "busy")) as bind, \
             patch.object(monitor, "existing_monitor", return_value=True):
            self.assertIsNone(monitor.bind_monitor(8766, reopen=True))
            bind.assert_called_once()

    def test_direct_view_skips_stream_and_catalog(self):
        with TemporaryDirectory() as path, patch.object(monitor, "RUNS", Path(path).resolve()):
            root = monitor.RUNS / "ice-remote-v0036"
            game = root / "games/0002-00-abcdef"
            game.mkdir(parents=True)
            (root / "state.json").write_text('{"version":1}')
            (root / "live.json").write_text(json.dumps(dict(
                phase="collecting", current=2, workers=32, device="cuda", started=monitor.time.time(),
                pid=monitor.psutil.Process().pid)))
            (game / "duel.json").write_text("{}")
            (game / "steps.dat").write_bytes(bytes(8 + 4658 * 4 * 5))
            req = WideReplays.request("/live")
            monitor.Handler.do_GET(req)
            req.send_response.assert_called_once_with(200)
            html = req.wfile.getvalue().decode()
            for text in ("ice-remote-v0036", "Checkpoint v0001", "32 workers", "Playing", "<td>5</td>"):
                self.assertIn(text, html)
            self.assertNotIn("<script", html)

    def test_nonfinite_hardware_values_do_not_break_json(self):
        with patch.object(monitor.subprocess, "check_output", return_value="GPU, 4, 8, 4096, NaN, inf"):
            data = monitor.machine()
            self.assertEqual(data["gpu"], 4)
            self.assertNotIn("temp", data)
            self.assertNotIn("power", data)
            json.dumps(data, allow_nan=False)

    def test_standalone_league_appears_after_monitor_started(self):
        with TemporaryDirectory() as path, patch.object(monitor, "RUNS", Path(path)):
            self.assertEqual(monitor.snapshot({})["runs"], [])
            folder = Path(path) / "local-ice" / "league"
            folder.mkdir(parents=True)
            settings = dict(hidden=1536, parameters=7847173, experiment="local-ice-v1")
            (folder / "state.json").write_text(json.dumps(dict(version=0, settings=settings, history=[])))
            proc = monitor.psutil.Process()
            live = dict(pid=proc.pid, started=proc.create_time(), current=1, phase="collecting",
                        device="cuda", workers=14, batch=14)
            (folder / "live.json").write_text(json.dumps(live))
            game = folder / "games/0001-00-abcdef"
            game.mkdir(parents=True)
            cfg = dict(map="XMP32S8.MAP", seed=12, lineup=[
                dict(bot="Learner", side=6, waypoint=0),
                dict(bot="native-brutal", side=6, waypoint=6)])
            (game / "duel.json").write_text(json.dumps(cfg))
            run, = monitor.snapshot({})["runs"]
            self.assertTrue(run["wide"])
            self.assertEqual((run["name"],run["phase"],run["batch"]), ("local-ice","collecting",14))
            self.assertEqual(run["pending"][0]["seed"],12)
            self.assertEqual(monitor.training_root("training-local"), folder)
            self.assertEqual(monitor.training_page("training-local", 0)["rows"], [])
            settings["experiment"] = "other"
            (folder / "state.json").write_text(json.dumps(dict(version=0, settings=settings, history=[])))
            self.assertEqual(monitor.snapshot({})["runs"], [])
            with self.assertRaises(ValueError):
                monitor.training_root("training-local")

    def test_workloads_stay_separate(self):
        with TemporaryDirectory() as path, patch.object(monitor, "RUNS", Path(path)):
            old, new = (Path(path)/name for name in ("campaign", "ice-8m"))
            old.mkdir()
            new.mkdir()
            (old/"state.json").write_text(json.dumps(dict(version=87, history=[])))
            history=[dict(version=i, stage="ppo", episodes=3, collect_s=10, learn_s=2,
                          ice_games=3, ice_wins=2, resumed=(i==2)) for i in (1,2)]
            settings=dict(hidden=1536,parameters=7847173)
            (new/"state.json").write_text(json.dumps(dict(version=2,settings=settings,history=history)))
            batch=[dict(map="ice",score=1,frames_played=3000),
                   dict(map="ice",score=.5,frames_played=4000),
                   dict(map="ice-north",score=1,frames_played=5000)]
            for i in (1,2):
                (new/f"v{i:04}.json").write_text(json.dumps(dict(games=batch)))
            wide, legacy = monitor.snapshot()["runs"]
            self.assertTrue(wide["wide"])
            self.assertEqual((wide["name"],wide["parameters"],wide["hidden"]),("ice-8m",7847173,1536))
            self.assertEqual((legacy["name"],legacy["version"],legacy["history"]),("campaign",87,[]))
            first, second = wide["history"]
            self.assertEqual((first["ice_wins"],first["ice_games"],first["ice_draws"]),(1,2,1))
            self.assertEqual((first["frames"],first["fps"]),(12000,1200))
            self.assertNotIn("fps", second)

    def test_live_metadata_and_misnamed_run(self):
        with TemporaryDirectory() as path:
            root=Path(path)/"ice-8m"
            root.mkdir()
            (root/"live.json").write_text(json.dumps(dict(phase="stopped",hidden=1536,parameters=7847173)))
            self.assertTrue(monitor.progress(root)["wide"])
            (root/"state.json").write_text(json.dumps(dict(settings=dict(hidden=256,parameters=327173))))
            self.assertFalse(monitor.progress(root)["wide"])


class WideReplays(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        paths = patch.object(monitor, "RUNS", self.root)
        paths.start()
        self.addCleanup(paths.stop)
        self.wide = self.root / "ice-8m"
        self.wide.mkdir()
        (self.root / "campaign").mkdir()
        settings = dict(hidden=1536, parameters=7847173)
        (self.wide / "state.json").write_text(json.dumps(dict(version=0, settings=settings, history=[])))

    @staticmethod
    def request(path):
        return SimpleNamespace(
            path=path, headers={"Host":"localhost:9", "Origin":"http://localhost:9", "X-SuperAI":"watch"},
            server=SimpleNamespace(server_port=9, viewer_lock=Lock(), viewer=None),
            send_error=Mock(), send_response=Mock(), send_header=Mock(), end_headers=Mock(), wfile=BytesIO())

    def test_namespace_applies_to_listing_watch_and_units(self):
        key = "0001-01-abc123"
        for source, root, prefix in (("training", self.root / "campaign", ""),
                                     ("training-8m", self.wide, "ice-8m/")):
            request = self.request("/api/training-replays/" + prefix + "1")
            page = {"rows":[{"source":"training", "id":key}]}
            with patch.object(monitor.training_replays, "games", return_value=page) as games:
                monitor.Handler.do_GET(request)
                games.assert_called_once_with(root, 1)
                self.assertEqual(json.loads(request.wfile.getvalue())["rows"][0]["source"], source)
            folder = root / "games" / key
            receipt = (folder, dict(verified=True))
            with patch.object(monitor.training_replays, "recorded", return_value=receipt) as recorded, \
                    patch("replay_viewer.watch") as watch:
                request = self.request(f"/watch/{source}/{key}")
                monitor.Handler.do_POST(request)
                request.send_response.assert_called_once_with(204)
                recorded.assert_called_once_with(root, key, verify=True)
                watch.assert_called_once_with(folder)
                recorded.reset_mock()
                with patch.object(monitor, "_unit_preflight"), patch.object(monitor, "_recording"):
                    self.assertEqual(monitor._unit_receipt(source, key), receipt)
                    recorded.assert_called_once_with(root, key)

    def test_no_fallback_or_unknown_root(self):
        self.assertEqual(monitor.training_page("training-8m", 0)["rows"], [])
        with self.assertRaises(ValueError):
            monitor.training_root("../campaign")
        (self.wide / "state.json").write_text(json.dumps(dict(settings=dict(hidden=256, parameters=327173))))
        with self.assertRaises(ValueError):
            monitor.training_root("training-8m")
        for path in ("/api/training-replays/../1", "/api/training-replays/ice-8m/../1",
                     "/api/training-replays/other/1"):
            request = self.request(path)
            monitor.Handler.do_GET(request)
            request.send_error.assert_called_once_with(404)


if __name__=="__main__":
    unittest.main()
