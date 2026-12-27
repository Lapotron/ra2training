import unittest
from unittest.mock import patch
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

import league_check
import league_delta
from duel import digest
from learner import Learner
import monitor
import practice_league
import terrain_pool


class LeagueCheck(unittest.TestCase):
    def test_delta_inference_matches_training_export(self):
        model = Learner(device="cpu")
        with TemporaryDirectory() as temp:
            path = Path(temp) / "policy.bin"
            model.export(path)
            other = league_delta.read_actor(path, digest(path))
            self.assertTrue(all(torch.equal(a,b) for a,b in
                zip(other.actor_parameters(), model.model.actor_parameters(), strict=True)))
            with self.assertRaises(ValueError):
                league_delta.read_actor(path, "stale")

    def test_delta_counts_joint_changes_once(self):
        rows = torch.tensor([[True,False,False,True],[False,False,False,False]])
        report = league_delta.stats(rows, 1)
        self.assertEqual(report["changed"],1)
        self.assertEqual(report["per_head"], dict(economy=1, composition=0, target=0, posture=1))

    def test_all_check_seeds_separate_both_sides(self):
        fixtures = league_check.schedule()
        self.assertEqual(len(fixtures), 10)
        for left, right in zip(fixtures[::2], fixtures[1::2], strict=True):
            self.assertFalse(left["swap"])
            self.assertTrue(right["swap"])
            self.assertEqual(left, dict(right, swap=False))
        self.assertEqual(len({g["seed"] for g in fixtures}), 5)
        self.assertEqual({g["kind"] for g in fixtures}, {"brutal"})
        self.assertEqual({g["side"] for g in fixtures if g["map"]=="ice"}, {0,6,9})
        self.assertEqual(sum(g["map"] in terrain_pool.TRANSFER_MAPS for g in fixtures),4)
        for seed in (440_100_000,440_200_000):
            train = practice_league.schedule(0,seed_base=seed)
            self.assertFalse({g["seed"] for g in fixtures} & {r["seed"] for r in train})

    def test_outcomes_are_paired(self):
        pairs=[{"parent":{"score":a},"candidate":{"score":b}} for a,b in ((1,.5),(0,0),(1,1),(0,1))]
        s=league_check.compare(pairs)
        self.assertEqual((s["improved"],s["worse"],s["unchanged"]), (1,1,2))
        self.assertEqual(s["candidate"], dict(wins=2,draws=1,losses=1))

    def test_replay_key_only_accepts_local_names(self):
        for key in ("../other_train-01","test_train-../01","test_parent-444","xx_candidate--2"):
            with self.assertRaises(ValueError):
                monitor._unit_receipt("league", key)

    def test_invalid_result_never_admitted(self):
        g=league_check.schedule()[0]
        with patch.object(monitor, "_unit_file", side_effect=AssertionError("Unexpected artifact access")):
            for row in (dict(game=g,verified=False),dict(game=dict(g,seed=15),verified=True)):
                with self.assertRaises(ValueError):
                    monitor._league_entry("one","parent",0,dict(games=[g]),row)


if __name__ == "__main__":
    unittest.main()
