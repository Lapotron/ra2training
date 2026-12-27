import hashlib
import json
from pathlib import Path
import unittest
from unittest.mock import patch

import habit_check as check


CASH = (b"frame,miners,tanks,refs,factories,credits,committed,free,lab\n"
        b"0,3,2,1,1,800,700,100,0\n16,3,2,1,1,700,710,-10,0\n")
SQUAD = (b"frame,tank,core,ready,current,target,target_type,in_range\n"
         b"0,u0,2,2,e1,e1,HTNK,1\n0,u1,2,2,e1,e1,HTNK,1\n"
         b"16,u0,2,2,e1,e3,GACNST,1\n16,u1,2,2,e1,e1,HTNK,1\n")


def evidence(cash=CASH, squad=SQUAD):
    return dict(score=1, frames=25, telemetry={"cash": hashlib.sha256(cash).hexdigest(),
                                             "squad": hashlib.sha256(squad).hexdigest()})


def game(frames=18000, score=.5, miners=3, ready=3, lab=None):
    rows = [dict(miners=miners, tanks=3, ready=ready, refs=2, factories=1, free=200,
                 lab=int(lab is not None and frame >= lab)) for frame in range(0, frames, 16)]
    return dict(frames=frames, score=score, rows=rows)


class HabitCheckTests(unittest.TestCase):
    def test_digest_required_before_using_rows(self):
        with self.assertRaisesRegex(ValueError, "cash trace"):
            check.traces(CASH.replace(b"800", b"701"), SQUAD, evidence())
        with self.assertRaisesRegex(ValueError, "squad trace"):
            check.traces(CASH, SQUAD.replace(b"e1", b"e2"), evidence())
        with self.assertRaisesRegex(ValueError, "Missing"):
            check.traces(CASH, SQUAD, {"frames": 25})

    def test_roster_and_contact_are_callback_local(self):
        rows = check.traces(CASH, SQUAD, evidence())["rows"]
        self.assertTrue(rows[0]["group"])
        self.assertFalse(rows[1].get("group"))
        self.assertFalse(rows[1].get("objective"))
        for changed in (SQUAD.replace(b"u1", b"u0"), SQUAD.rsplit(b"\n", 2)[0]):
            with self.assertRaisesRegex(ValueError, "roster"):
                check.traces(CASH, changed, evidence(squad=changed))
        cash = CASH.replace(b"16,", b"32,")
        with self.assertRaisesRegex(ValueError, "economy"):
            check.traces(cash, SQUAD, evidence(cash))

    def test_early_win_and_later_lab_are_censored(self):
        fast = game(8192, 1)
        late = game(20000, 0, lab=12000)
        late["rows"][700]["group"] = True
        result = check.summarize([(late, fast), (game(6100, 0), game(6100, .5))])
        snap = result["checkpoints"]["8192"]
        self.assertEqual((snap["paired_live"], snap["censored"]), (0, 2))
        self.assertEqual(snap["defeats_by_frame"]["candidate"], 0)
        self.assertEqual(snap["defeats_by_frame"]["base"], 1)
        self.assertEqual(result["lab_observed"]["base"], 0)
        self.assertEqual(result["group_contact"]["base"], 0)
        self.assertEqual(result["victories"]["gained"], 1)
        self.assertEqual(result["first_lab_frame"]["pairs"], 0)
        self.assertEqual(result["alerts"], [])

    def test_paired_deltas_and_severe_alerts(self):
        pairs = [(game(score=1, lab=7600), game(14000, 0, miners=2, ready=1, lab=8000))]*3
        neutral = (game(), game())
        self.assertFalse(check.summarize(pairs+[neutral]*4)["alerts"])
        report = check.summarize(pairs+[neutral]*5)
        self.assertEqual(report["first_lab_frame"]["median_change"], 400)
        self.assertEqual(report["checkpoints"]["8192"]["protected"]["lost"], 3)
        self.assertEqual(report["checkpoints"]["15000"]["censored"], 3)
        self.assertEqual(report["three_ready_pct"]["lower"], 3)
        self.assertEqual(report["outcome"]["mean_change"], -.375)
        self.assertEqual(len(report["alerts"]), 4)
        self.assertFalse(report["automatic_promotion"])
        self.assertNotIn('"seed"', json.dumps(report, allow_nan=False))

    def test_longer_losses_never_count_as_victories(self):
        result = check.summarize([(game(8000, 0), game(49000, 0))]*12)
        self.assertEqual(result["outcome"]["same"], 12)
        self.assertEqual(result["victories"]["gained"], 0)
        self.assertEqual(result["outcome"]["mean_change"], 0)

    def test_refuses_unverified_outcomes_and_duplicate_fixtures(self):
        plan = dict(flags={"base": [], "selfplay": []}, fixtures=[dict(case=0, seed=12)])
        with patch.object(check, "read", return_value=plan), patch.object(check, "identity"), \
                patch.object(check.trial, "audit_scores", side_effect=ValueError("Bad replay")) as audit:
            with self.assertRaisesRegex(ValueError, "Bad replay"):
                check.audit(Path.cwd())
            audit.assert_called_once()
            plan["fixtures"].append(dict(case=1, seed=12))
            with self.assertRaisesRegex(ValueError, "Invalid pairing"):
                check.audit(Path.cwd())

    def test_rejects_extra_strategy_flags_before_accepting_telemetry(self):
        folder = Path.cwd()
        expected = {"bots": {"Learner": {"args": ["--sample"]}}}
        changed = {"bots": {"Learner": {"args": ["--sample", "--field-squads"]}}}
        with patch.object(check, "_config", return_value=expected), \
                patch.object(check, "read", side_effect=[{}, {}, changed]):
            with self.assertRaisesRegex(ValueError, "Changed strategy"):
                check.game(folder, {}, {"case": 0}, "selfplay", 1)

    def test_rejects_changed_model(self):
        plan = dict(flags={"base": [], "selfplay": []}, models={"selfplay": str(Path(__file__))},
                    actors={"selfplay": dict(hidden=1536, actor="actor", sha="bound")},
                    model_hashes={"selfplay": "original"})
        with patch.object(check, "read", return_value={"settings": {}}), \
                patch.object(check.duel, "digest", side_effect=["bound", "changed"]):
            with self.assertRaisesRegex(ValueError, "policy"):
                check.identity(plan, "selfplay")


if __name__ == "__main__":
    unittest.main()
