"""Synthetic paired self-play rounds. No Arena processes or viewer launches."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import monitor
import test_monitor_wide
from test_training_replays import save
import training_replays as tr


class SelfplayMonitor(unittest.TestCase):
    def setUp(self):
        runs = Path(self.enterContext(TemporaryDirectory())).resolve()
        self.enterContext(patch.object(monitor, "RUNS", runs))
        self.root = runs / "ice-selfplay"
        self.rapid = runs / "ice-rapid"
        self.root.mkdir()
        self.rapid.mkdir()
        self.model = self.root / "v0001.bin"
        self.model.write_bytes(b"current")
        (self.root / "v0000.bin").write_bytes(b"earlier")
        (self.rapid / "v0002.bin").write_bytes(b"rapid")
        self.rows = []
        for index, (run, version, winner) in enumerate((
                (self.rapid, 2, "p1"), (self.rapid, 2, "p2"),
                (self.root, 1, None), (self.root, 0, "p1"))):
            self.make_game(index, run, version, winner)
        self.settings = dict(hidden=1536, parameters=7847173, source_run="ice-rapid",
                             source_version=3, selfplay=True, player="e"*64)
        self.metrics = dict(stage="ppo", version=2, episodes=len(self.rows), collect_s=10, train_score=0)
        save(self.root / "state.json", dict(version=2, history=[self.metrics], settings=self.settings))
        save(self.rapid / "state.json", dict(version=0, history=[], settings=dict(hidden=1536, parameters=7847173)))
        self.commit()

    def make_game(self, i, branch, version, winner):
        f = self.root / "games" / f"0002-{i:02}-aabbcc"
        seed = 7310000+i//2
        swap = bool(i%2)
        enemy = branch / f"v{version:04}.bin"
        actor = "e"*64
        frames = 120 if winner else 50000
        status = "finished" if winner else "timeout"
        learner = dict(bot="Learner", side=6, args=["--model", str(self.model), "--rollout", str(f/"steps.dat")])
        snapshot = dict(bot="Snapshot", side=6, args=["--model", str(enemy)])
        duel, seat = tr.arena._config(learner, snapshot, "ice", seed, swap, 50000)
        save(f / "duel.json", duel)
        seats = [dict(name=p["bot"], side=6, startWaypoint=p["waypoint"]) for p in duel["lineup"]]
        save(f / tr.CONFIG, dict(seed=seed, map="XMP32S8.MAP", maxFrames=50000, mapSha256="3"*64, seats=seats))
        save(f / tr.MANIFEST, dict(mapSha256="3"*64, bots={p["name"]: dict(sha256=actor) for p in seats},
             roundHashes={"1": {"rulesHash": "000000000000000d"}}))
        save(f / tr.RESULT, dict(seed=seed, winner=winner, stateHash="0123456789abcdef",
             bots=dict(p1=seats[0]["name"],p2=seats[1]["name"]), waypoints=dict(p1=0,p2=6),
             timingMode="lockstep", gameTimeFrames=frames, status=status,
             reason="VERA victory" if winner else "maxFrames reached"))
        save(f / tr.REPLAY, dict(header=dict(seed=seed, map_name="XMP32S8.MAP", rules_hash=13),
             startup=dict(map_sha256="3"*64), ticks=[], ending=dict(state_hash=0x0123456789abcdef)))
        (f / "steps.dat").write_bytes(b"RA2TRA01" + bytes(4658 * 4))
        stock = dict(status=status, winners=[winner] if winner else [], rulesHash="000000000000000d", mapSha256="3"*64)
        (f / "verify.log").write_text("verified stock " + json.dumps(stock) +
            f"\nverified hashes=123 final_tick={frames} hash=0123456789abcdef\n")
        logs = dict(replay=tr.benchmark._sha(f/tr.REPLAY), verification=tr.benchmark._sha(f/"verify.log"),
                    steps=tr.benchmark._sha(f/"steps.dat"))
        self.rows.append(dict(status=status, score=.5 if winner is None else float(winner == seat),
            frames_played=frames, enemy="Snapshot", enemy_side=6, kind="selfplay", seed=seed, swap=swap, map="ice",
            stateHash="0123456789abcdef", policy=tr.benchmark._sha(self.model), enemy_policy=tr.benchmark._sha(enemy),
            verified=True, out=str(f), reader=dict(sha=actor), seat=seat, enemy_run=branch.name, enemy_version=version,
            replay=logs["replay"], verification=logs["verification"], telemetry=logs))

    def commit(self):
        for g in self.rows:
            save(Path(g["out"])/"result.json", g)
        save(self.root/"v0002.json", dict(metrics=self.metrics, games=self.rows))

    def test_selfplay_is_separate_and_draws_count_for_score_only(self):
        run, rapid = monitor.snapshot()["runs"]
        self.assertEqual((run["name"],run["wide"],run["source_version"]),("ice-selfplay",True,3))
        self.assertEqual(rapid["history"], [])
        h, = run["history"]
        self.assertEqual((h["ice_games"],h["ice_wins"],h["ice_draws"],h["train_score"]),(4,2,1,.625))
        self.assertEqual([(s["enemy"],s["games"]) for s in h["snapshots"]],
                         [("Rapid v0002",2),("Current v0001",1),("Earlier v0000",1)])
        self.assertEqual(monitor._snapshot_scores([dict(self.rows[0],kind="brutal")],1), [])
        cfg = json.loads((Path(self.rows[0]["out"])/"duel.json").read_bytes())
        self.assertEqual(monitor._pending_snapshot(cfg, self.root, 1), "Rapid v0002")

    def test_verifying_is_distinct_from_playing_and_finished(self):
        save(self.root / "state.json", dict(version=1, history=[], settings=self.settings))
        for g in self.rows[:2]:
            (Path(g["out"])/"result.json").unlink()
        (Path(self.rows[0]["out"])/"verify.log").unlink()
        status = monitor.progress(self.root)
        self.assertEqual([(g["done"],g["verifying"]) for g in status["pending"]],
                         [(False,False),(False,True),(True,False),(True,False)])

    def test_both_seats_listing_and_launch(self):
        req = test_monitor_wide.WideReplays.request("/api/training-replays/ice-selfplay/0")
        monitor.Handler.do_GET(req)
        page = json.loads(req.wfile.getvalue())
        self.assertEqual((len(page["rows"]),page["missing"]),(4,0))
        for r in page["rows"]:
            self.assertEqual(r["source"],"training-selfplay")
            self.assertTrue(r["verified"])
            folder, proof = tr.recorded(self.root,r["id"])
            self.assertEqual(proof["p1_seat"],"p2" if r["swap"] else "p1")
            self.assertEqual(r["waypoint"],6 if r["swap"] else 0)
            self.assertEqual(r["score"],self.rows[int(r["id"][5:7])]["score"])
        with patch("replay_viewer.watch") as watch, patch.object(tr.arena, "verify_replay") as verify:
            req = test_monitor_wide.WideReplays.request("/watch/training-selfplay/"+r["id"])
            monitor.Handler.do_POST(req)
            req.send_response.assert_called_once_with(204)
            watch.assert_called_once_with(folder)
            verify.assert_not_called()
        self.assertFalse((folder/tr.PROOF).exists())

    def test_receipts_fail_closed_and_cache_invalidates(self):
        self.assertEqual(tr.games(self.root, 2)["missing"],0)
        (self.rapid/"v0002.bin").write_bytes(b"replacement")
        (Path(self.rows[2]["out"])/"verify.log").unlink()
        with (Path(self.rows[3]["out"])/tr.REPLAY).open("ab") as f:
            f.write(b" ")
        self.assertEqual(tr.games(self.root, 2)["missing"],4)
        with patch.object(tr.arena, "verify_replay") as verify:
            for g in self.rows:
                with self.assertRaises(ValueError):
                    tr.recorded(self.root,Path(g["out"]).name,verify=True)
            verify.assert_not_called()

    def test_mislabeled_games_cannot_cross_collections(self):
        self.rows[0]["enemy_run"]="../ice-rapid"
        self.rows[1]["seat"]="p1"
        self.rows[2]["enemy_version"]=2
        self.rows[3]["kind"]="brutal"
        self.commit()
        self.assertEqual(tr.games(self.root, 2)["missing"],4)
