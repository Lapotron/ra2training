"""No live or training inputs are required for paired-report tests."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import generalization as report
import league_v2 as league


def row(g, role, score):
    return dict(g, role=role, score=score, fault=False, verified=True, nativeBrutalVerified=True)


class GeneralizationTests(unittest.TestCase):
    def setUp(self):
        self.games = [g for g in league.comparison() if g["split"] in report.SPLITS]

    def indexed(self, role, scores):
        return report._index([row(g, role, s) for g, s in zip(self.games, scores) if s is not None],
                             self.games, role)

    def test_missing_pair_and_mirrored_seed(self):
        rows = dict(incumbent=self.indexed("incumbent", [0, 0.5, 1, 1]),
                    challenger=self.indexed("challenger", [1, 0, 0, None]))
        partial = report.summarize(self.games[:4], rows)
        self.assertEqual(partial["matched"], 3)
        self.assertEqual(partial["missing_pairs"], 1)
        self.assertEqual(partial["win_delta"], 0)
        self.assertEqual(partial["verified"]["incumbent"]["wins"], 2)
        self.assertEqual(partial["paired"]["incumbent"]["wins"], 1)
        self.assertEqual(partial["paired"]["incumbent"]["draws"], 1)
        self.assertEqual(partial["complete_seeds"], 1)
        self.assertEqual(partial["complete_seed_delta"], 0.5)
        self.assertIsNone(partial["complete_seed_delta_ci95"])
        rows["challenger"] = self.indexed("challenger", [1, 0, 0, 0])
        complete = report.summarize(self.games[:4], rows)
        self.assertEqual(complete["win_delta"], -1)
        self.assertEqual(complete["complete_seeds"], 2)
        self.assertEqual(complete["complete_seed_delta"], -.25)
        self.assertEqual(complete["complete_seed_delta_ci95"], [-1, .5])

    def test_zero_pairs_and_small_samples(self):
        rows = dict(incumbent=self.indexed("incumbent", [1]), challenger={})
        result = report.summarize(self.games[:1], rows, True)
        self.assertIsNone(result["win_delta"])
        self.assertIsNone(result["win_rate_delta"])
        self.assertIsNone(result["verified"]["challenger"]["win_rate_ci95"])
        lo, hi = result["verified"]["incumbent"]["win_rate_ci95"]
        self.assertAlmostEqual(lo, .20655, places=4)
        self.assertAlmostEqual(hi, 1)

    def test_waypoints_and_family(self):
        rows = dict(incumbent={}, challenger={})
        with patch.object(report, "_read", return_value=(self.games, rows, {}, "comparing")):
            result = report.report()
        self.assertEqual(result["total"]["scheduled"], 60)
        self.assertEqual(result["total"]["scheduled_seeds"], 30)
        self.assertEqual(len(result["by_start_family"]), 42)
        self.assertEqual({d["waypoint"] for d in result["by_start_family"] if d["map"] == "ice-cross"}, {4, 7})
        self.assertEqual({d["family"] for d in result["by_start_family"]}, {"Allied", "Soviet", "Yuri"})
        self.assertEqual(sum(d["scheduled"] for d in result["by_start_family"]), 60)

    def test_reject_wrong_game_and_unverified(self):
        good = row(self.games[0], "challenger", 1)
        for records in ([good, good], [dict(good, role="training")], [dict(good, swap=1, map="dune")],
                        [dict(good, fault=True)], [dict(good, nativeBrutalVerified=False)],
                        [dict(good, verified=False)], [dict(good, score=2)]):
            with self.assertRaises(ValueError):
                report._index(records, self.games, "challenger")

    def test_no_prefetch_scores_during_training(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "state.json").write_text('{"stage":"pilot"}')
            with self.assertRaisesRegex(ValueError, "not started"):
                report._read(root)


if __name__ == "__main__":
    unittest.main()
