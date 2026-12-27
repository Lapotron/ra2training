import unittest
from collections import Counter

import league_pilot
import practice_league


class SmallCohort(unittest.TestCase):
    def test_fresh_league_runs_only_play_standard_ice(self):
        for full, size in ((True,42), (False,8)):
            games = league_pilot.training_schedule(440400000, full=full, exclude_korea=True)
            self.assertEqual(len(games), size)
            self.assertEqual({g["map"] for g in games}, {"ice"})
            self.assertEqual(sum(g["swap"] for g in games), size//2)
        legacy = league_pilot.training_schedule(440400000, full=True, exclude_korea=True, archived=True)
        self.assertGreater(len({g["map"] for g in legacy}), 1)

    def test_mixed_ice_roles_before_play(self):
        for exclude in (True, False):
            plan = practice_league.schedule(0, exclude_korea=exclude, seed_base=440200000)
            games = league_pilot.small_cohort(plan)
            self.assertEqual(len({g["seed"] for g in games}), 8)
            self.assertEqual(sum(g["swap"] for g in games), 4)
            self.assertEqual({g["map"] for g in games}, {"ice"})
            self.assertEqual(Counter(g["kind"] for g in games),
                             Counter(self=1, past=1, script=1, easy=1, medium=1, brutal=3))
            self.assertEqual({g["side"] for g in games if g["kind"] == "brutal"}, {0, 6, 9})
            if exclude:
                self.assertNotIn(1, {g["side"] for g in games})

    def test_reject_missing_difficulty_or_faction(self):
        with self.assertRaises(ValueError):
            league_pilot.small_cohort(practice_league.schedule(1))
        with self.assertRaises(ValueError):
            league_pilot.small_cohort([g for g in practice_league.schedule(0)
                                       if not (g["kind"] == "brutal" and g["side"] == 9)])

    def test_refuse_names_outside_pilot(self):
        for label in ("", "../campaign", "/x", "a.b"):
            with self.assertRaises(ValueError):
                league_pilot.run(None, label)


if __name__ == "__main__":
    unittest.main()
