"""Paired training counts one score per physical match. Fixtures never launch a process."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import monitor
import test_monitor_selfplay
import test_monitor_wide
from test_training_replays import save
import training_replays as tr


class PairedMonitor(unittest.TestCase):
    make_game = test_monitor_selfplay.SelfplayMonitor.make_game
    commit = test_monitor_selfplay.SelfplayMonitor.commit

    def setUp(self):
        runs = Path(self.enterContext(TemporaryDirectory())).resolve()
        self.enterContext(patch.object(monitor, "RUNS", runs))
        self.root = runs / "ice-pairs"
        parent = runs / "ice-selfplay"
        rapid = runs / "ice-rapid"
        for folder in (self.root, parent, rapid):
            folder.mkdir()
        self.model = self.root / "v0001.bin"
        self.model.write_bytes(b"learner")
        (self.root / "v0000.bin").write_bytes(b"older")
        (parent / "v0003.bin").write_bytes(b"parent")
        (rapid / "v0002.bin").write_bytes(b"rapid")
        self.rows = []
        for i, (branch, version, winner) in enumerate([
                (self.root,1,"p1"), (self.root,1,"p1"), (parent,3,"p2"),
                (self.root,0,None), (rapid,2,"p1")]):
            self.make_game(i, branch, version, winner)
            row = self.rows[-1]
            folder = Path(row["out"])
            duel = json.loads((folder / "duel.json").read_bytes())
            bots = duel["bots"]
            p, q = bots["Learner"]["args"], bots["Snapshot"]["args"]
            (folder / "sample.book").write_bytes(b"book")
            for args in (p, q):
                args.extend(["--book", str(folder / "sample.book")])
            (folder / "influence.csv").write_bytes(b"learner influence")
            p.extend(["--influence", str(folder / "influence.csv")])
            row["telemetry"]["influence"] = tr.benchmark._sha(folder / "influence.csv")
            row.update(style="standard", enemy_style="cover")
            q.append("--human-cover")
            if i < 2:
                row["style"] = "bunker" if i == 0 else "tech"
                p.append("--human-" + row["style"])
                q += ["--rollout", str(folder / "mirror.dat"), "--influence", str(folder / "mirror-influence.csv")]
                (folder / "mirror.dat").write_bytes(b"mirror")
                (folder / "mirror-influence.csv").write_bytes(b"mirror influence")
                row["mirror"] = dict(steps=tr.benchmark._sha(folder / "mirror.dat"),
                    influence=tr.benchmark._sha(folder / "mirror-influence.csv"),
                    score=1-row["score"], seat="p1" if i else "p2", actor_steps=1, head_counts=[1,0,0,0], decisions=1)
            save(folder / "duel.json",duel)
        self.settings = dict(hidden=1536, parameters=7847173, source_run="ice-selfplay",
            source_version=3, selfplay=True, player="e"*64, battle_actor=bots["Learner"]["path"],
            book=tr.benchmark._sha(folder / "sample.book"))
        self.metrics = dict(stage="ppo", version=2, episodes=5, trajectories=7, collect_s=10)
        save(self.root / "state.json", dict(version=2, history=[self.metrics], settings=self.settings))
        save(parent / "state.json", dict(version=3, history=[], settings=dict(hidden=1536, parameters=7847173)))
        self.commit()

    def test_no_duplicate_results_and_both_seats(self):
        paired, original = monitor.snapshot()["runs"]
        self.assertEqual((paired["name"], original["name"]), ("ice-pairs","ice-selfplay"))
        h, = paired["history"]
        self.assertEqual((h["trajectories"],h["episodes"],h["ice_games"],h["ice_wins"],h["ice_draws"]),(7,5,5,2,1))
        self.assertEqual(h["train_score"],.5)
        self.assertEqual(h["frames"],sum(r["frames_played"] for r in self.rows))
        self.assertEqual([(r["enemy"],r["games"]) for r in h["snapshots"]],[
            ("Current v0001",2),("Self-play v0003",1),("Earlier v0000",1),("Rapid v0002",1)])
        req = test_monitor_wide.WideReplays.request("/api/training-replays/ice-pairs/0")
        monitor.Handler.do_GET(req)
        page = json.loads(req.wfile.getvalue())
        self.assertEqual((len(page["rows"]),page["missing"]),(5,0))
        for row in page["rows"]:
            i = int(row["id"][5:7])
            self.assertEqual((row["source"],row["mirror"]),("training-pairs",i<2))
            folder = Path(self.rows[i]["out"])
            cfg = json.loads((folder / "duel.json").read_bytes())
            self.assertEqual(monitor._pending_snapshot(cfg,self.root,1),row["enemy"])
            self.assertEqual(monitor._pending_styles(cfg),dict(style=row["style"],enemy_style=row["enemy_style"]))
        with patch("replay_viewer.watch") as watch:
            req = test_monitor_wide.WideReplays.request("/watch/training-pairs/"+row["id"])
            monitor.Handler.do_POST(req)
            watch.assert_called_once_with(folder)

    def test_strict_branch_boundaries(self):
        for run, version, branch in [
                ("ice-pairs",0,"ice-selfplay"), ("ice-pairs",2,"ice-pairs"),
                ("ice-selfplay",0,"ice-pairs"), ("ice-selfplay",4,"ice-pairs"),
                ("ice-rapid",4,"ice-pairs"), ("../ice-pairs",0,"ice-pairs")]:
            with self.assertRaises(ValueError):
                tr.snapshot_label(run,version,1,branch)
        self.assertEqual(monitor._snapshot_scores([self.rows[0]],1), [])

    def test_cached_telemetry_must_match(self):
        self.assertEqual(tr.games(self.root,2)["missing"],0)
        for row,name in zip(self.rows,["mirror.dat","mirror-influence.csv","influence.csv","sample.book"]):
            (Path(row["out"])/name).write_bytes(b"changed")
            with self.assertRaises(ValueError):
                tr.recorded(self.root,Path(row["out"]).name,verify=True)
        self.assertEqual(tr.games(self.root,2)["missing"],4)

    def test_forged_mirrors_and_mislabeled_styles_rejected(self):
        self.rows[0]["mirror"]["score"] = self.rows[0]["score"]
        self.rows[1]["mirror"]["seat"] = self.rows[1]["seat"]
        self.rows[2]["mirror"] = self.rows[1]["mirror"]
        self.rows[3]["style"] = "bunker"
        self.rows[4]["enemy_style"] = "tech"
        self.commit()
        self.assertEqual(tr.games(self.root,2)["missing"],5)
