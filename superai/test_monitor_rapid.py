"""Ice Rapid telemetry, replay namespaces and simulated HTTP requests."""
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import monitor
import test_monitor_wide as wide


HEADER = b"frame,infested,repair,isolate,finish,drone,capture,control\r\n"


class RapidTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        runs = Path(temp.name).resolve()
        patcher = patch.object(monitor, "RUNS", runs)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.root = runs / "ice-rapid"
        self.root.mkdir()
        self.settings = dict(hidden=1536, parameters=7847173, source_run="ice-battle",
                             source_version=4, inference="cuda", view_cache=True)
        self.state = dict(version=0, history=[], settings=self.settings)
        (self.root / "state.json").write_text(json.dumps(self.state))

    def test_sparse_callback_totals(self):
        log = self.root / "micro.csv"
        self.assertIsNone(monitor.micro_events(log))
        log.write_bytes(HEADER)
        self.assertEqual(monitor.micro_events(log)["records"], 0)
        log.write_bytes(HEADER + b"0,1,0,1,0,0,1,0\r\n48,1,1,0,0,0,0,0\r\n64,0,0,0,0,2,0,1")
        first = monitor.micro_events(log)
        self.assertEqual(first, dict(frame=48, records=2, infested=2, repair=1,
                                     isolate=1, finish=0, drone=0, capture=1, control=0))
        with log.open("ab") as stream:
            stream.write(b"\r\n")
        total = monitor.micro_events(log)
        self.assertEqual((total["frame"], total["control"], total["drone"]), (64, 1, 2))
        self.assertEqual(monitor.micro_events(log), total)

    def test_invalid_reports_unavailable(self):
        log = self.root / "micro.csv"
        line = b"16,1,0,0,0,0,0,0\n"
        for payload in (line, HEADER+line+line, HEADER+b"32,1,1\n", HEADER+line.replace(b"16",b"17"),
                        HEADER+line.replace(b"16",b"60000"), HEADER+line.replace(b",1", b",-1"),
                        HEADER+b"x"*(256 << 10)):
            log.write_bytes(payload)
            self.assertIsNone(monitor.micro_events(log))

    def test_selection_history_and_live_events(self):
        battle = self.root.parent / "ice-battle"
        battle.mkdir()
        (battle / "state.json").write_text(json.dumps(self.state))
        stats = dict(calls=10, batch_sizes={"2": 5}, games=3, service_s=.4, server_cpu_s=.2)
        row = dict(version=1, stage="ppo", episodes=1, collect_s=2, inference_stats=stats)
        self.state.update(version=1, history=[row])
        (self.root / "state.json").write_text(json.dumps(self.state))
        (self.root / "v0001.json").write_text(json.dumps(dict(metrics=row,
            games=[dict(map="ice", frames_played=1234, score=1, transport=None)])))
        game = self.root / "games" / "0002-00-abc123"
        game.mkdir(parents=True)
        (game / "duel.json").write_text(json.dumps(dict(seed=123, map="XMP32S8.MAP",
            lineup=[dict(bot="Learner", waypoint=0), dict(bot="native-brutal", side=6)])))
        (game / "micro.csv").write_bytes(HEADER + b"48,1,0,0,1,0,0,0\n")
        (game / "distress.csv").write_bytes(b"48,1,0,1,0,3,2,1,1\n")
        run, archived = monitor.snapshot()["runs"]
        self.assertTrue(run["wide"])
        self.assertEqual((run["name"], archived["name"]), ("ice-rapid", "ice-battle"))
        for key, value in self.settings.items():
            self.assertEqual(run[key], value)
        self.assertEqual(run["history"][0]["inference_stats"], stats)
        self.assertEqual(run["history"][0]["fps"], 617)
        self.assertEqual(run["pending"][0]["micro_events"]["finish"], 1)
        self.assertEqual(run["pending"][0]["miner_events"]["escorts"], 1)
        self.assertNotIn("inference", archived)

    def test_replay_routes_stay_under_the_selected_run(self):
        key = "0001-01-abc123"
        request = wide.WideReplays.request
        listing = request("/api/training-replays/ice-rapid/1")
        with patch.object(monitor.training_replays, "games", return_value={"rows":[dict(id=key)]}) as games:
            monitor.Handler.do_GET(listing)
            games.assert_called_once_with(self.root, 1)
            self.assertEqual(json.loads(listing.wfile.getvalue())["rows"][0]["source"], "training-rapid")
        folder = self.root / "games" / key
        receipt = (folder, dict(verified=True))
        with patch.object(monitor.training_replays, "recorded", return_value=receipt) as recorded, \
                patch("replay_viewer.watch") as watch:
            post = request("/watch/training-rapid/" + key)
            monitor.Handler.do_POST(post)
            recorded.assert_called_once_with(self.root, key, verify=True)
            watch.assert_called_once_with(folder)
            recorded.reset_mock()
            with patch.object(monitor, "_unit_preflight"), patch.object(monitor, "_recording"):
                self.assertEqual(monitor._unit_receipt("training-rapid", key), receipt)
                recorded.assert_called_once_with(self.root, key)
        bad = request("/api/training-replays/ice-rapid/../1")
        monitor.Handler.do_GET(bad)
        bad.send_error.assert_called_once_with(404)
        self.settings["hidden"] = 256
        (self.root / "state.json").write_text(json.dumps(self.state))
        with self.assertRaises(ValueError):
            monitor.training_root("training-rapid")

    def test_replay_annotations_require_matching_log_and_counts(self):
        key = "0001-01-abc123"
        folder = self.root / "games" / key
        folder.mkdir(parents=True)
        row = dict(id=key, seed=1122, frames_played=64)
        log = HEADER + b"16,1,0,0,0,2,0,0\r\n32,1,1,0,0,0,0,0\r\n"
        totals = dict.fromkeys(monitor.MICRO_FIELDS, 0)
        totals.update(infested=2, drone=2, repair=1)
        result = dict(seed=1122, telemetry=dict(micro=hashlib.sha256(log).hexdigest()), micro_events=totals)
        path = folder / "micro.csv"
        path.write_bytes(log)
        (folder / "result.json").write_text(json.dumps(result))
        with patch.object(monitor.training_replays, "games", return_value={"rows":[row]}):
            def events():
                page = monitor.training_page("training-rapid", 1)
                self.assertEqual(page["rows"][0]["id"], key)
                return page["rows"][0]["micro_events"]
            self.assertEqual(events(), dict(totals, records=2, frame=32))
            path.write_bytes(log.replace(b"16,", b"0,"))
            self.assertIsNone(events())
            path.write_bytes(log)
            totals["drone"] = 1
            (folder / "result.json").write_text(json.dumps(result))
            self.assertIsNone(events())
            path.unlink()
            self.assertIsNone(events())


if __name__ == "__main__":
    unittest.main()
