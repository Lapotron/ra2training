"""No game processes or checkpoints needed to check the paired study."""
import json
import unittest

import paired_outcomes as lab


def pair(seed, armor=0., support=1., side=0, swap=False):
    x = {k:0 for k in lab.FIELDS}
    x.update(frame=2048, credits=1000, free=-100, tanks=2, miners=2, enemy_air=1)
    def game(score, cash):
        return dict(score=score, frames=60000 if score==.5 else 10000,
                    horizon=dict(x, frame=x["frame"]+lab.HORIZON, credits=cash))
    return dict(seed=seed, side=side, swap=swap, verified=True, before=x,
                armor=game(armor,900), support=game(support,1400))


class TestPairedOutcomes(unittest.TestCase):
    def test_terminal_difference_controls_learning(self):
        # Support has more money in every horizon. Only W/D/L changes the fit.
        for a,b,chosen in ((1.,0.,"armor"),(0.,1.,"support")):
            fit = [pair(i,a,b) for i in (1,2,3)]
            held = [pair(4,1.,0.),pair(4,1.,0.,swap=True)]
            r = lab.analyze(fit+held,[4])
            self.assertFalse(r["automatic_promotion"])
            self.assertEqual(r["policy"][chosen], 2)
            self.assertEqual(r["train"]["seeds"], 3)
            self.assertEqual(r["held_out"]["seeds"], 1)
            self.assertEqual(r["policy"]["mean_gain_vs_armor"], -1. if chosen=="support" else 0.)
            self.assertEqual(r["policy"]["wdl"],[0,0,2] if chosen=="support" else [2,0,0])
            self.assertEqual(r["held_out"]["horizon"]["mean_changes"]["credits"],
                             dict(armor=-100,support=400,support_minus_armor=500))
            json.dumps(r,allow_nan=False)

    def test_holdout_freezes_fit_and_metadata_does_not_drive_choices(self):
        fit = [pair(i) for i in (1,2,3)]
        first = lab.analyze(fit+[pair(4)],[4])
        changed = pair(8,1.,0.,side=9,swap=True)
        changed["before"].update(frame=1600, future_score=1)
        for k in ("armor","support"):
            changed[k]["horizon"]["frame"] = 1600+lab.HORIZON
        second = lab.analyze(fit+[changed],[8])
        self.assertEqual(first["model"],second["model"])
        for key in ("estimated_gain","sensitivity_range","choice"):
            self.assertEqual(first["predictions"][0][key],second["predictions"][0][key])

    def test_ties_and_repeated_seeds_do_not_create_evidence(self):
        rows = [pair(1,side=i) for i in (0,6,9)] + [pair(2),pair(3,0.,0.),pair(4,.5,1.)]
        r = lab.analyze(rows,[4])
        self.assertEqual(r["train"]["informative_seeds"],2)
        self.assertIsNone(r["model"]["weights"])
        self.assertEqual(r["policy"]["abstained"],1)
        self.assertEqual(r["policy"]["wdl"],[0,1,0])
        self.assertEqual(r["policy"]["mean_gain_vs_armor"],0)
        self.assertEqual(r["held_out"]["mean_support_minus_armor"],.5)
        self.assertEqual(r["predictions"][0]["reason"],"too_few_informative_seeds")
        a = lab.analyze([pair(i) for i in (1,2,3)],[4])
        b = lab.analyze([pair(i) for i in (1,2,3)]+[pair(2,side=6)],[4])
        self.assertEqual(a["model"],b["model"])

    def test_unstable_leave_one_seed_out_support_abstains(self):
        r = lab.analyze([pair(1),pair(2),pair(3,1.,0.),pair(4)],[4])
        self.assertGreater(r["predictions"][0]["estimated_gain"],lab.MARGIN)
        self.assertEqual(r["predictions"][0]["choice"],"abstain")
        self.assertEqual(r["predictions"][0]["action"],"armor")

    def test_missed_horizon_excluded_only_from_horizon_stats(self):
        p = pair(2)
        del p["armor"]["horizon"]
        p["armor"]["frames"] = 4096
        p["support"]["horizon"]["credits"] = 99999
        r = lab.analyze([pair(1),p],[2])
        self.assertEqual(r["total"]["support_better"],2)
        self.assertEqual(r["total"]["horizon"]["matched"],1)
        self.assertEqual(r["held_out"]["horizon"]["mean_changes"],{})
        self.assertEqual(r["total"]["horizon"]["mean_changes"]["credits"]["support"],400)

    def test_tank_substitution_and_hp_are_diagnostic_only(self):
        rows = [pair(i) for i in (1,2,3,4)]
        control = lab.analyze(rows,[4])
        for p in rows:
            p["before"].update(tracks=1,armor_hp=1200,track_hp=140)
            p["armor"]["horizon"].update(tracks=1,tanks=3,armor_hp=1600,track_hp=120)
            p["support"]["horizon"].update(tracks=2,tanks=2,armor_hp=1100,track_hp=230)
        r = lab.analyze(rows,[4])
        self.assertEqual(r["model"],control["model"])
        self.assertEqual(r["predictions"],control["predictions"])
        delta = r["held_out"]["horizon"]["mean_changes"]
        self.assertEqual(delta["armor_hp"]["support"],-100)
        self.assertEqual(delta["track_hp"]["support_minus_armor"],110)
        self.assertEqual(delta["vehicles"],dict(armor=1,support=1,support_minus_armor=0))
        for key in ("tracks","armor_hp","track_hp"):
            for view in (p["before"], p["armor"]["horizon"], p["support"]["horizon"]):
                old, view[key] = view[key], -1
                with self.assertRaises(ValueError):
                    lab.analyze(rows,[4])
                view[key] = old

    def test_bad_evidence_and_empty_splits(self):
        self.assertIsNone(lab.analyze([],[1])["policy"]["mean_score"])
        with self.assertRaises(ValueError):
            lab.analyze([pair(1)],[])
        with self.assertRaises(ValueError):
            lab.analyze([pair(1),pair(1)],[2])
        for bad in (lambda p:p.update(verified=False),
                    lambda p:p["before"].update(tanks=-1),
                    lambda p:p["armor"].update(score=True),
                    lambda p:p["support"].update(score=.5),
                    lambda p:p["armor"]["horizon"].update(frame=4000),
                    lambda p:p["armor"].update(frames=4096)):
            p = pair(1)
            bad(p)
            with self.assertRaises(ValueError):
                lab.analyze([p],[2])
