"""Local fixtures for a joined, timed paired session. No process or match launches."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import monitor
import test_monitor_pairs
from test_training_replays import save
import training_replays as tr


class SessionClock(unittest.TestCase):
    def setUp(self):
        runs = Path(self.enterContext(TemporaryDirectory())).resolve()
        self.enterContext(patch.object(monitor, "RUNS", runs))
        self.root = runs / "ice-pairs"
        self.path = self.root / "session8h.json"
        save(self.root/"state.json", dict(version=3, history=[], settings=dict(hidden=1536,parameters=7847173)))
        self.now = 1800000000
        self.enterContext(patch.object(monitor.time,"time",return_value=self.now))
        self.process = self.enterContext(patch.object(monitor.psutil,"Process"))
        self.process.return_value.create_time.return_value = self.now-101
        self.process.return_value.is_running.return_value = True
        self.row = dict(pid=123, started=self.now-3600, created=self.now-100, end=self.now+7*3600,
                        updated=self.now-30, phase="joining", version=3, next_check=self.now+1800, evaluations=[])

    def status(self, **updates):
        save(self.path,dict(self.row,**updates))
        return monitor.progress(self.root)["session8h"]

    def test_wrapper_joins_earlier_round_then_evaluates(self):
        save(self.root/"live.json",dict(phase="collecting",pid=654,started=self.now-3600,goal=1))
        self.process.return_value.create_time.return_value=self.now-3602
        self.assertTrue(self.status()["active"])
        self.assertEqual(monitor.progress(self.root)["phase"],"collecting")
        save(self.root/"live.json",dict(phase="complete",pid=654,started=self.now-3600,goal=1))
        self.process.return_value.create_time.return_value=self.now-101
        self.assertEqual(self.status(phase="evaluating")["phase"],"evaluating")
        save(self.root/"live.json",dict(phase="learning",pid=123,started=self.now-40,goal=4))
        result = self.status(phase="training")
        self.assertTrue(result["active"])
        self.assertEqual(monitor.progress(self.root)["phase"],"learning")
        self.status(phase="evaluating")
        self.assertEqual(monitor.progress(self.root)["phase"],"evaluating")
        self.assertEqual(monitor.progress(self.root)["pending"],[])
        self.assertEqual(result["next_check"],self.now+1800)
        self.assertEqual(result["end"]-result["started"],8*3600)

    def test_inactive_never_counts_down(self):
        for phase in ("stopped","failed","complete"):
            result=self.status(phase=phase)
            self.assertFalse(result["active"])
            self.assertIsNone(result["next_check"])
        self.assertEqual(self.status(end=self.now)["phase"],"expired")
        self.assertEqual(self.status(updated=self.now-96)["phase"],"interrupted")
        self.process.return_value.create_time.return_value=self.now-10
        self.assertFalse(self.status()["active"])
        self.process.return_value.is_running.return_value=False
        self.assertFalse(self.status()["active"])
        self.process.side_effect=monitor.psutil.NoSuchProcess(123)
        self.assertFalse(self.status()["active"])

    def test_latest_complete_brutal_comparison_is_separate(self):
        result=dict(version=3, base_wdl=[1,2,1], candidate_wdl=[3,0,1], better_same_worse=[2,2,0])
        rows=[dict(result,version=2),result,dict(result,version=4,candidate_wdl=[2,0,0])]
        session=self.status(phase="complete",evaluations=rows, next_check=None)
        self.assertEqual(session["latest"],result)
        self.assertEqual(monitor.progress(self.root)["history"],[])
        self.assertIsNone(self.status(evaluations=[dict(result,base_wdl=[True,2,1])])["latest"])
        self.path.write_text('{"phase":')
        self.assertNotIn("session8h",monitor.progress(self.root))


class HistoricalCountries(unittest.TestCase):
    setUp = test_monitor_pairs.PairedMonitor.setUp
    make_game = test_monitor_pairs.PairedMonitor.make_game
    commit = test_monitor_pairs.PairedMonitor.commit

    def country(self, i, side, standard=True):
        row = self.rows[i]
        row["enemy_side"] = side
        folder = Path(row["out"])
        engine = json.loads((folder / tr.CONFIG).read_bytes())
        duel = json.loads((folder / "duel.json").read_bytes())
        index = 0 if row["swap"] else 1
        engine["seats"][index]["side"] = side
        duel["lineup"][index]["side"] = side
        if standard:
            row["enemy_style"] = "standard"
            duel["bots"]["Snapshot"]["args"].remove("--human-cover")
        save(folder/tr.CONFIG,engine)
        save(folder/"duel.json",duel)
        return duel

    def test_standard_allied_yuri_and_soviet_styles_on_both_seats(self):
        self.country(2,2)
        swap=self.country(3,9)
        self.country(4,8,False)
        self.commit()
        self.assertEqual(monitor._pending_snapshot(swap,self.root,1),"Yuri · Earlier v0000")
        page=monitor.training_page("training-pairs",2)
        self.assertEqual(page["missing"],0)
        opponents={r["enemy"] for r in page["rows"]}
        self.assertEqual(opponents,{"Current v0001","France · Self-play v0003","Yuri · Earlier v0000","Russia · Rapid v0002"})
        history,=monitor.progress(self.root)["history"]
        self.assertEqual(opponents,{s["enemy"] for s in history["snapshots"]})
        self.assertEqual((history["ice_games"],history["trajectories"]),(5,7))

    def test_prohibited_or_unmatched_sides(self):
        self.country(0,2)  # current-policy mirror
        self.country(2,1)  # Korea
        self.country(3,9,False)  # unsupported Soviet style
        self.rows[4]["enemy_side"]=5  # contradicted by both configs
        self.commit()
        self.assertEqual(tr.games(self.root,2)["missing"],4)
        with self.assertRaises(ValueError):
            tr.snapshot_label("ice-selfplay",1,2,"ice-selfplay",2)
        with self.assertRaises(ValueError):
            tr.snapshot_label("ice-selfplay",1,0,"ice-pairs",2)
