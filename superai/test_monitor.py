"""Exercise telemetry on a fake run, even before the first checkpoint exists."""

import json
import hashlib
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import time
import unittest
from unittest.mock import patch
import monitor
from benchmark import _evidence


class MonitorTests(unittest.TestCase):
    def test_live_dashboard_does_not_wait_for_old_replays(self):
        with TemporaryDirectory() as base, patch.object(monitor,"RUNS",Path(base)), \
                patch.object(monitor.threading,"Thread"), \
                patch.object(monitor,"archive_status",side_effect=AssertionError("synchronous archive scan")):
            stream=monitor.Stream()
            first=json.loads(stream.get())
            self.assertFalse(first["archive_ready"])
            self.assertEqual(first["league"],[])
            self.assertEqual(first["runs"],[])
            stream.archive["league"]=[{"id":1}]
            stream.archive_ready=True
            stream.updated=0
            self.assertEqual(json.loads(stream.get())["league"],[{"id":1}])
            self.assertFalse(monitor.MonitorServer.allow_reuse_address)

    def test_frame_limits(self):
        with TemporaryDirectory() as base, patch.object(monitor, "RUNS", Path(base).resolve()):
            data = monitor.snapshot()
            self.assertEqual((data["frame_limit"], data["legacy_limit"]), (60000, 50000))

    def test_search_requires_attached_selection_and_complete_panels(self):
        with TemporaryDirectory() as base, patch.object(monitor, "RUNS", Path(base).resolve()):
            root = monitor.RUNS / "gpu-sim" / "strategy-1798291272101053600"
            root.mkdir(parents=True)
            def group(split, n, wide):
                return dict(split=split, layouts=128, games=n * 768, seconds=1.5, aligned=wide,
                            results=[dict(wins=501, draws=200, losses=67) for _ in range(n)])
            raw = json.dumps(dict(config=dict(labels=["teacher", "global", "contextual"],
                                              arms=[1, 2], horizon=12288, device="cuda:0"),
                                  train=group("train", 2, True))).encode()
            key = hashlib.sha256(raw).hexdigest()
            cfg = root / "selection.json"
            report = root / "results.json"
            cfg.write_bytes(raw)
            def update(verify):
                report.write_text(json.dumps(dict(selection=verify, holdouts=dict(
                    ice=group("ice", 3, True), transfer=group("test", 3, True),
                    short=group("test", 3, False)))))
            update(key)
            info = monitor.gpu_research()["search"]
            self.assertEqual(info["games"], 11 * 768)
            self.assertEqual(info["seconds"], 6.0)
            self.assertEqual(info["scores"]["ice"]["selected"]["wins"], 501)
            update("mismatch")
            self.assertIsNone(monitor.gpu_research())
            update(key)
            report.write_text(report.read_text().replace('"losses": 67', '"losses": 0'))
            self.assertIsNone(monitor.gpu_research())

    def test_gpu_research_uses_latest_complete_non_smoke_and_revalidates_changes(self):
        with TemporaryDirectory() as base, patch.object(monitor, "RUNS", Path(base).resolve()):
            root = monitor.RUNS / "gpu-sim"
            root.mkdir()
            self.assertIsNone(monitor.gpu_research())

            def pilot(number, batch):
                folder = root / f"pilot-{number}"
                folder.mkdir()
                cfg = json.dumps(dict(bc=1, rounds=2, worlds=batch, evaluate=24)).encode()
                (folder / "config.json").write_bytes(cfg)
                (folder / "current.pt").write_bytes(b"opaque")
                history = [dict(stage=stage, update=i, worlds=batch, wins=batch, draws=0, losses=0)
                           for i, stage in enumerate(("imitation", "ppo", "ppo"), 1)]
                (folder / "history.json").write_text(json.dumps(history))
                result = dict(ppo=dict(wins=40, draws=1, losses=7), teacher=dict(wins=20, draws=5, losses=23))
                report = dict(scope="reduced ground skirmishes only", scores=dict(ice=result, test=result),
                              config=hashlib.sha256(cfg).hexdigest(), checkpoint=hashlib.sha256(b"opaque").hexdigest())
                (folder / "evaluation.json").write_text(json.dumps(report))
                return folder

            pilot(1798288258667398300, 512)
            chosen = pilot(1798288258667398301, 1024)
            pilot(1798288258667398302, 256)  # Legacy smoke
            (pilot(1798288258667398303, 4096) / "evaluation.json").write_text("{")
            bench = root / "bench-1798288089957888000.json"
            row = dict(batch=8, steps=16, median_ms=dict(cpu=1, cuda=2),
                       raw_ms=dict(cpu=[1], cuda=[2]), resident_speedup=0.5)
            bench.write_text(json.dumps(dict(workers=8, rows=[row])))
            info = monitor.gpu_research()
            self.assertEqual(info["pilot"]["trials"], 3072)
            self.assertEqual(info["pilot"]["pairs"], 24)
            self.assertEqual(info["pilot"]["scores"]["test"]["teacher"]["wins"], 20)
            self.assertEqual(info["bench"], dict(workers=8, rows=[dict(batch=8, cpu_ms=1, gpu_ms=2)]))
            (chosen / "current.pt").write_bytes(b"changed")
            self.assertEqual(monitor.gpu_research()["pilot"]["trials"], 1536)
            row["resident_speedup"] = 99
            bench.write_text(json.dumps(dict(workers=8, rows=[row])))
            self.assertNotIn("bench", monitor.gpu_research())

    def test_recording_date_and_cached_evidence(self):
        with TemporaryDirectory() as root:
            base = Path(root) / "ice-v2/games"
            for key, stamp in (("first", 1700000000), ("last", 1700000100)):
                match = base / key
                for name in monitor.SEALED_FILES:
                    file = match / name
                    file.parent.mkdir(parents=True, exist_ok=True)
                    file.write_text(key)
                os.utime(match / monitor.REPLAY, (stamp, stamp))
                row = dict(map="ice", enemy="baseline", seed=7, swap=False, verified=True,
                           score=1, frames_played=10, evidence=_evidence(match))
                (match / "result.json").write_text(json.dumps(row))
            with patch("benchmark._evidence", wraps=_evidence) as check:
                rows = monitor.ice_games(Path(root))
                self.assertEqual([r["id"] for r in rows], ["last", "first"])
                self.assertEqual(rows[0]["recorded_at"], 1700000100)
                (base / "first/viewer.log").write_text("reopened")
                (base / "first/result.json").touch()
                self.assertEqual(monitor.ice_games(Path(root)), rows)
                self.assertEqual(check.call_count, 2)
                (base / "last" / monitor.REPLAY).write_text("changed")
                self.assertEqual(monitor.ice_games(Path(root)), rows[1:])
                (base / "first" / monitor.REPLAY).unlink()
                self.assertEqual(monitor.ice_games(Path(root)), [])

    def test_surrender_requires_active_proof_and_sale(self):
        with TemporaryDirectory() as root, patch.object(monitor, "RUNS", Path(root)):
            proof = Path(root) / "short-game" / "fbbff0d049" / "proof.json"
            folder = proof.parent / "610188"
            folder.mkdir(parents=True)
            sold = dict(seed=610188, sales=["24512 NAFLAK NAFLAK"], winner="p2", end=24556)
            control = dict(seed=610211, sales=[], winner="p2", end=47682)
            proof.write_text(json.dumps(dict(games=[sold, control])))
            (folder / "receipt.json").write_text(json.dumps(sold))
            cfg = dict(proof=str(proof), proof_hash=hashlib.sha256(proof.read_bytes()).hexdigest())
            src = dict(map="ice", swap=False, enemy_side=7, seed=610188)
            trial = monitor.short_game_trial
            with (patch.object(trial, "active", return_value=cfg) as active,
                  patch.object(trial, "PANEL", [(14, 6), (16, 1)]),
                  patch.object(trial, "source", return_value=(src, None, None)),
                  patch.object(monitor, "_recording", return_value=1700000000)):
                rows = monitor._approved_sales()
                self.assertEqual([r["id"] for r in rows], ["fbbff0d049-610188"])
                self.assertEqual(rows[0]["sale_frame"], 24512)
                self.assertEqual(monitor.surrender_replay(rows[0]["id"]), folder)
                for key in ("fbbff0d049-610211", "../610188", "fbbff0d049/610188"):
                    with self.assertRaises(ValueError):
                        monitor.surrender_replay(key)
                (folder / "receipt.json").write_text("{}")
                with self.assertRaises(ValueError):
                    monitor.surrender_replay(rows[0]["id"])
                active.return_value = None
                self.assertEqual(monitor._approved_sales(), [])

    def test_tech_uses_hashed_own_seat_only(self):
        with TemporaryDirectory() as root:
            folder = Path(root)
            raw = dict(seed=18, stateHash="aa", bots={"p1": "baseline", "p2": "Iraq"},
                       seenBuildingTypes=[["NAIRON"], ["NATECH", "NANRCT"]],
                       seenUnitTypes=[["V3"], ["APOC"]])
            path = folder / "match/results.jsonl"
            path.parent.mkdir()
            path.write_text(json.dumps(raw))
            row = dict(seed=18, stateHash="aa", p1_seat="p2",
                       evidence={"match/results.jsonl": hashlib.sha256(path.read_bytes()).hexdigest()})
            self.assertEqual(monitor.own_tech(folder, row), ["NATECH", "NANRCT", "APOC"])
            self.assertEqual(monitor.own_tech(folder, dict(row, p1_seat="p1")), [])
            path.write_text(json.dumps(dict(raw, seenUnitTypes=[[], ["V3"]])))
            self.assertEqual(monitor.own_tech(folder, row), [])

    def test_trial_guard_rejects_bad_keys_and_unpaired_games(self):
        with TemporaryDirectory() as root, patch("sim_bench.original") as original:
            runs = Path(root)
            for bad in ("../76c7d2958b-20000323", "76c7d2958b/20000323", "76c7d2958b-20000323/",
                        "76c7d2958b-20000323.json", "C:76c7d2958b-20000323", "76c7d2958B-20000323",
                        "76c7d2958b-00000001", "76c7d2958b-20000323"):
                with self.assertRaises(ValueError):
                    monitor.trial_replay(runs, bad)
            original.assert_not_called()
            folder = runs / "squad-trials" / "76c7d2958b" / "20000323"
            folder.mkdir(parents=True)
            row = dict(role="trial", split="trial", map="ice", enemy="brutal-america", seed=20000323,
                       verified=True, nativeBrutalVerified=True, out=str(folder), score=0, swap=True,
                       frames_played=100, trajectory="x", evidence={"match/replays/round-1.json": "x"})
            (folder / "result.json").write_text(json.dumps(row))
            original.side_effect = ValueError("No training counterpart")
            with patch("ice_runner.OUT", runs / "ice-v2"), self.assertRaisesRegex(ValueError, "counterpart"):
                monitor.trial_replay(runs, "76c7d2958b-20000323")
            original.assert_called_once_with(20000323)

    def test_run_lifecycle(self):
        with TemporaryDirectory() as root, patch.object(monitor, "RUNS", Path(root)):
            self.assertEqual(monitor.snapshot()["runs"], [])
            run = Path(root) / "test"
            folder = run / "games" / "0000-03-run"
            folder.mkdir(parents=True)
            live = dict(
                phase="collecting", started=time.time() - 1, pid=os.getpid(), current=0, batch=4, demos=6
            )
            (run / "live.json").write_text(json.dumps(live))
            config = dict(
                map="PCOFDUNE.MAP", seed=2, lineup=[dict(bot="Learner"), dict(bot="native-medium")]
            )
            (folder / "duel.json").write_text(json.dumps(config))
            (folder / "steps.dat").write_bytes(bytes(8 + 4658 * 4 + 200))
            data = monitor.snapshot()["runs"][0]
            self.assertEqual(data["phase"], "collecting")
            self.assertEqual(data["batch"], 6)
            self.assertEqual(data["pending"][0]["steps"], 1)
            self.assertNotIn(str(run), json.dumps(data))
            (folder / "result.json").write_text('{"score":0}')
            self.assertTrue(monitor.progress(run)["pending"][0]["done"])
            (run / "live.json").write_text(json.dumps(dict(live, phase="stopped")))
            self.assertEqual(monitor.progress(run)["pending"], [])

    def test_static_allowlist(self):
        for url, (rel, _) in monitor.PUBLIC.items():
            self.assertTrue((monitor.ROOT / "web" / rel).is_file(), url)
        self.assertNotIn("/runs/pilot/v0000.pt", monitor.PUBLIC)
        self.assertNotIn("/../runtime/archives.json", monitor.PUBLIC)

    def test_v2_snapshot(self):
        with TemporaryDirectory() as root, patch.object(monitor, "RUNS", Path(root)):
            run = Path(root) / "ice-v2"
            match = run / "games" / "first-pair"
            match.mkdir(parents=True)
            (run / "state.json").write_text('{"version":"independent journal"}')
            progress = run / "progress.json"
            now = time.time()
            data = dict(phase="training", updated=now, started=now, pid=os.getpid(),
                        history=[], private=str(run), workers=8)
            progress.write_text(json.dumps(data))
            cfg = {"map": "XMP32S8.MAP", "lineup": [{"bot": "Iraq"}, {"bot": "native-medium"}], "seed": 17}
            (match / "duel.json").write_text(json.dumps(cfg))
            (match / "steps.dat").write_bytes(bytes(8 + 3 * monitor.V2_RECORD_BYTES + 1))
            state = monitor.snapshot()
            self.assertEqual(state["runs"], [])
            self.assertEqual(state["v2"]["phase"], "training")
            self.assertNotIn(str(run), json.dumps(state))
            self.assertEqual(state["v2"]["pending"][0]["steps"], 3)
            (run / "STOP").touch()
            self.assertEqual(monitor.ice_status()["phase"], "pausing")
            progress.write_text(json.dumps(dict(data, updated=1)))
            self.assertEqual(monitor.ice_status()["phase"], "interrupted")
            progress.write_text(json.dumps(dict(data, phase="retained")))
            self.assertEqual(monitor.ice_status()["phase"], "retained")

    def test_v2_verified_replays_and_changed_evidence(self):
        with TemporaryDirectory() as root:
            runs = Path(root)
            base = runs / "ice-v2" / "games"
            for role in ("incumbent", "challenger", "failed"):
                match = base / (role + "-7_0")
                for name in ("duel.json", "match/results.jsonl", "match/manifest.json",
                             "match/engine/round-1.json", "match/replays/round-1.json", "verify.log"):
                    path = match / name
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_text(role)
                row = dict(role=role, map="ice", enemy="brutal-america", seed=7, swap=False,
                           verified=True, nativeBrutalVerified=role != "failed", score=1, frames_played=10,
                           evidence=_evidence(match), private=str(runs))
                (match / "result.json").write_text(json.dumps(row))
            games = monitor.ice_games(runs)
            self.assertEqual({g["id"] for g in games}, {"incumbent-7_0", "challenger-7_0"})
            self.assertNotIn("private", games[0])
            for row in games:
                self.assertEqual(monitor.ice_replay(runs, row["id"]), base / row["id"])
            (base / "challenger-7_0" / "match/replays/round-1.json").write_text("changed")
            for bad in ("challenger-7_0", "failed-7_0", "../incumbent-7_0", "extra/..", "C:"):
                with self.assertRaises(ValueError):
                    monitor.ice_replay(runs, bad)
