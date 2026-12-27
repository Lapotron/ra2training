"""Small fixtures for paired Ice comparisons."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import field_trial as f
import paired_eval as periodic


def stub(mode,case,score):
    return dict(mode=mode,case=case,score=score,state=10,frames=1024,verified=True,
                seed=100+case,side=6,swap=bool(case%2),weights="net",book="book",
                snapshots={},lab=None,plants=None,APOC=0,factory_or_yard_focus_frames=0)


class TestFieldTrial(unittest.TestCase):
    def test_periodic_schedule(self):
        rows = f.paired_fixtures(476200000)
        self.assertEqual([x["seed"] for x in rows], list(range(476200000, 476200012)))
        self.assertEqual([x["side"] for x in rows], [0, 0, 6, 6, 9, 9, 4, 4, 8, 8, 9, 9])
        self.assertEqual([x["swap"] for x in rows], [False, True]*6)
        for seed in (400000000-1, 499999989, True):
            with self.assertRaises(ValueError):
                f.paired_fixtures(seed)
        with patch.object(f.ice_only, "assignment", return_value=("ice", 1, False)):
            with self.assertRaises(ValueError):
                f.paired_fixtures(476200000)

    def test_stop_timeout_and_repeated_seeds_do_not_launch(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(f, "run") as run, \
                patch.object(periodic.paired8, "OUT", Path(tmp)), patch.object(f.duel, "RUNS", Path(tmp)):
            stop = Path(tmp)/"STOP"
            stop.touch()
            with self.assertRaises(InterruptedError):
                periodic.evaluate(1, 476200000, 1e20)
            stop.unlink()
            with self.assertRaises(TimeoutError):
                periodic.evaluate(1, 476200000, -1)
            root = Path(tmp)/"field-trials"/"other"
            root.mkdir(parents=True)
            f.duel.write(root/"plan.json", {"fixtures": [dict(seed=476200008)]})
            with self.assertRaisesRegex(ValueError, "already scheduled"):
                periodic.evaluate(1, 476200000, 1e20)
            run.assert_not_called()

    def test_periodic_receipt_needs_both_audits(self):
        p = periodic.paired8
        with tempfile.TemporaryDirectory() as tmp, patch.object(p, "OUT", Path(tmp)), \
                patch.object(f.duel, "RUNS", Path(tmp)), patch.object(f, "run") as run, \
                patch.object(periodic.habit_check, "audit") as audit:
            # Stub the worker and the independently tested receipt checker.
            # No matches, weights, GPU or training folders are used.
            trial = Path(tmp)/"trial"
            trial.mkdir()
            run.return_value = trial
            model = p.OUT/"v0002.bin"
            f.duel.write(trial/"plan.json", dict(fixtures=f.paired_fixtures(476200000),
                         models={"paired": str(model)}, weights=p.PARENT_SHA, frame_limit=60000,
                         model_hashes={"paired": "candidate"}))
            results = dict(base=dict(wdl=[1,0,11]), paired=dict(wdl=[1,1,10]))
            proof = dict(plan_sha256="digest", results=results, verified_games=23)
            f.duel.write(trial/"outcomes.json", proof)
            with self.assertRaisesRegex(ValueError, "game count"):
                periodic.evaluate(2, 476200000, 1e20)
            audit.assert_not_called()
            f.duel.write(trial/"outcomes.json", dict(proof, verified_games=24))
            audit.side_effect = ValueError("Changed telemetry")
            with self.assertRaisesRegex(ValueError, "Changed telemetry"):
                periodic.evaluate(2, 476200000, 1e20)
            self.assertFalse((p.OUT/"evaluations").exists())
            audit.side_effect = None
            audit.return_value = dict(pairs=12, base_wdl=[1,0,11], candidate_wdl=[1,1,10],
                                      outcome=dict(higher=1,same=11,lower=0), alerts=[])
            rec = periodic.evaluate(2, 476200000, 1e20)
            audit.assert_called_with(trial, "paired")
            run.assert_called_with(p.ACTOR, ["base","paired"], 476200000, 12, 24, 0,
                                   challenger=model, deadline=1e20)
            self.assertEqual(rec["better_same_worse"], [1,11,0])
            self.assertEqual(rec["sha256"], f.duel.digest(rec["path"]))
            self.assertEqual(p.read(Path(rec["path"]))["habits"], audit.return_value)
            self.assertFalse(rec["automatic_promotion"])

    def test_cancellation_uses_the_worker_event_protocol(self):
        with tempfile.TemporaryDirectory() as d:
            model=Path(d)/"v0003.bin"
            event=f.TrialStop(None,model)
            self.assertFalse(event.is_set())
            self.assertTrue(f.TrialStop(-1,None).is_set())
            (model.parent/"STOP").touch()
            with self.assertRaises(InterruptedError):
                with f.match_slots.slot(cancel=event):
                    self.fail("A stopped trial cannot take a match slot")

    def test_matched(self):
        modes=["base","tech"]
        rows=[stub("tech",1,0),stub("tech",0,1),stub("base",0,.5),stub("base",1,0)]
        report=f.report(rows,modes,2)
        self.assertEqual(report["tech"]["paired_better_same_worse"],[1,1,0])
        self.assertEqual(report["tech"]["wdl"],[1,0,1])
        with self.assertRaises(ValueError):
            f.report(rows[1:],modes,2)
        with self.assertRaises(ValueError):
            f.report(rows+[rows[0]],modes,2)
        for k in ("seed","side","swap","book","weights","verified"):
            with self.assertRaises(ValueError):
                f.report([dict(rows[0],**{k:None}),*rows[1:]],modes,2)

    def test_identity_control(self):
        rows=[stub("base",0,0),stub("control",0,0)]
        rows[1]["state"]=99
        with self.assertRaises(ValueError):
            f.report(rows,["base","control"],1)

    def test_snapshots_and_requests(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            (root/"cash.csv").write_text(
                "frame,credits,miners,tanks,refs,lab,plants,radar,unit_request\n"
                "0,10000,0,0,0,0,0,0,\n6144,24,3,0,1,1,0,1,APOC\n6160,200,3,0,1,1,0,1,\n")
            (root/"squad.csv").write_text(
                "frame,target_type,target,current,in_range\n"
                "12,NAWEAP,a,c,1\n32,NACNST,a,a,0\n52,NAWEAP,b,b,1\n52,NAWEAP,b,b,1\n")
            m=f.metrics(root)
            self.assertEqual((m["APOC"],m["lab"],m["factory_or_yard_focus_frames"]),(1,6144,1))
            self.assertEqual(m["snapshots"]["6144"]["tanks"],0)
            self.assertNotIn("8192",m["snapshots"])
            header="frame,buy_bunker,recruit,bunkers,occupants,garrison\n"
            path=root/"bunker.csv"
            path.write_text(header+"5408,0,0,1,5,0\n5424,0,0,1,5,")
            partial=f.metrics(root)["bunker"]
            self.assertFalse(partial["valid_rows"])
            self.assertNotIn("peak_occupants",partial)
            path.write_text(header+"5408,0,0,1,5,0\n")
            self.assertEqual(f.metrics(root)["bunker"]["peak_occupants"],5)
