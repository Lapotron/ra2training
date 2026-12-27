"""Regression cases for the command influence experiment. No Arena processes."""

import tempfile
from pathlib import Path
import unittest

import numpy as np

import arena
import decision_study as study
import decision_trial as trial
import ice8
import ice_credit
import learner
import pilot_replays


class DecisionTrial(unittest.TestCase):
    def test_disjoint_standard_ice_both_starts(self):
        seen = set()
        for block in (0, 1, 99):
            for stage, n in [("collect", 12), ("screen", 6)]:
                group = trial.fixtures(stage, block)
                self.assertEqual(len(group), n)
                for i in range(0, n, 6):
                    self.assertEqual({(g["side"]//5 if g["side"]!=9 else 2, g["swap"])
                                      for g in group[i:i+6]}, {(a,b) for a in range(3) for b in (0,1)})
                for g in group:
                    self.assertEqual((g["map"], g["kind"]), ("ice", "brutal"))
                    self.assertIn(g["side"], (0, 4, 6, 7, 8, 9))
                    self.assertNotIn(g["seed"], seen)
                    seen.add(g["seed"])
        for block in (True, -1, 100):
            with self.assertRaises(ValueError):
                trial.fixtures("collect", block)
        with self.assertRaises(ValueError):
            trial.fixtures("qualification", 0)

    def test_controller_only_changes_one_flag(self):
        self.assertEqual(trial.FLAGS, ice8.FLAGS)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            model = root/"policy.bin"
            model.touch()
            for stage in ("collect", "screen"):
                models, flags = trial.variants(root, stage)
                self.assertEqual(models["base"], models["control"])
                self.assertEqual(flags["control"], [*flags["base"], "--decision-policy"])
                self.assertEqual(set(flags), {"base","control"} if stage=="collect"
                                 else {"base","control","gae95","gae98"})
                g = trial.fixtures(stage, 0)[1]
                for mode in flags:
                    seats = trial.players(root, g, model, root/"actor", flags[mode], stage=="screen")
                    args = seats[0]["args"]
                    self.assertEqual("--sample" in args, stage=="collect")
                    self.assertEqual("--decision-policy" in args, mode!="base")
                    self.assertEqual(args[args.index("--influence")+1], str(root/"influence.csv"))
                    if "--sample" in args:
                        self.assertEqual(int(args[args.index("--seed")+1]), g["seed"] ^ 0x39A40DB3)
                    cfg, _ = arena._config(*seats, "ice", g["seed"], g["swap"], arena.FRAME_LIMIT)
                    self.assertTrue(cfg["shroud"] and cfg["shortGame"])
                    self.assertEqual(cfg["maxFrames"], 60000)
                    self.assertEqual([p["waypoint"] for p in cfg["lineup"]], [6,0])

    @staticmethod
    def episode(n):
        x = np.zeros((n,learner.FEATURES),np.float32)
        x[:,0] = np.arange(n)*128/30000
        mask = np.ones((n,4,3),bool)
        zeros = np.zeros(n,np.float32)
        ep = dict(x=x,mask=mask,a=np.zeros((n,4),int),value=zeros.copy(),logp=zeros.copy(),
                  reward=zeros.copy(),head_active=np.zeros((n,4),bool))
        ep["reward"][-1] = -1
        return ep

    def test_lambda_experiment_does_not_change_default(self):
        ep = self.episode(51)
        original = learner._prepare(ep, True)[-1]
        self.assertAlmostEqual(float(original[0,1]), -(.999*.95)**50)
        for lam in (0, .95, .98, 1):
            prepared = learner._prepare(dict(ep,gae_lambda=lam), True)[-1]
            self.assertAlmostEqual(float(prepared[0,1]), -(.999*lam)**50)
            self.assertEqual(prepared[-1,1], -1)
        for lam in (float("inf"), float("nan"), True, -.1, 1.1, "0.98"):
            with self.assertRaises(ValueError):
                learner._prepare(dict(ep,gae_lambda=lam), True)
        np.testing.assert_array_equal(original, learner._prepare(ep, True)[-1])

    def test_reward_conservation_and_head_counts(self):
        ep = self.episode(391)
        ep["x"][10:,8] = .4
        ep["x"][15:,14] = .33
        ep["x"][65:180,13] = .8
        ep["head_active"][[20,90],0] = True
        ep["head_active"][90,2] = True
        ice_credit.shape(dict(kind="brutal",context=5), ep, learner.GAMMA)
        self.assertAlmostEqual(float(ep["reward"] @ (learner.GAMMA**np.arange(391))),
                               -learner.GAMMA**390, places=5)
        metrics = study.activity([ep])
        self.assertEqual(metrics["by_head"], [2,0,1,0])
        self.assertEqual((metrics["affected"],metrics["early_affected"]),(2,1))

    def test_replay_namespace(self):
        key = "decision-b82bd5ae39-screen_463100502_gae98"
        self.assertRegex(key, "^"+pilot_replays.KEY+"$")
        for bad in ("../"+key, key.replace("screen","export"), key[:-2]+"99", key.replace("_","/")):
            with self.assertRaises(ValueError):
                pilot_replays.recorded(bad)


if __name__ == "__main__":
    unittest.main()
