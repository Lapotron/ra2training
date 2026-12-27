"""Exercise curriculum, evidence checks and promotion without launching Arena."""

from collections import Counter
from copy import deepcopy
import unittest

import ice_focus
import league_v2 as league
import terrain_pool


BOOK = "RA2OPEN2 38 DEEDDDDDDEE DDDEEE BDDEDEE R595 R480 R230\n"


class TestLeague(unittest.TestCase):
    def test_curriculum(self):
        demos = list(league.fixtures(0, {}))
        self.assertEqual(len(demos), 24)
        self.assertEqual(sum(g["enemy"].startswith("brutal-") for g in demos), 12)
        self.assertEqual(sum(g["enemy"] == "native-medium" for g in demos), 6)
        self.assertEqual(sum(g["enemy"] == "baseline" for g in demos), 6)
        used = set()
        enemies = Counter()
        perf = dict(ares=[100, 50], baseline=[100, 0])
        for n in range(1, 100):
            games = list(league.fixtures(n, perf))
            self.assertEqual(games, list(league.fixtures(n, perf)))
            self.assertEqual(len(games), 14)
            self.assertGreaterEqual(
                sum(g["enemy"].startswith("brutal-") for g in games), 6
            )
            counts = Counter(g["map"] for g in games)
            self.assertEqual((counts["ice"], counts["ice-north"]), (8, 2))
            for i, g in enumerate(games):
                self.assertEqual(
                    (g["map"], g["enemy_side"], g["swap"]),
                    ice_focus.assignment((n - 1) * 14 + i),
                )
                self.assertEqual(g["seed"], 20_000_000 + n * 32 + i)
                self.assertNotIn(g["seed"], used)
                used.add(g["seed"])
                self.assertNotIn(g["map"], terrain_pool.TRANSFER_MAPS)
                self.assertNotIn(g["enemy_side"], (2, 5))
                if g["enemy"] == "frozen":
                    self.assertEqual(g["enemy_side"], 6)
                enemies[g["enemy"]] += 1
        self.assertNotIn("vanguard", enemies)
        self.assertGreater(enemies["frozen"], 0)
        self.assertGreater(enemies["ares"], enemies["baseline"])

    def test_book(self):
        self.assertEqual(league.opening_book(BOOK, []), BOOK)
        sampled = [league.opening_book(BOOK, [], seed=i) for i in range(10)]
        self.assertEqual(sampled[0], league.opening_book(BOOK, [], seed=0))
        self.assertGreater(len(set(sampled)), 1)
        win = dict(context=4, seed=42, score=1, swap=True, opening="R341")
        other = dict(win, seed=43, swap=False)
        for insufficient in (
            [win],
            [win, dict(other, seed=42)],
            [win, dict(other, swap=True)],
            [dict(win, score=0.5), dict(other, score=0)],
            [win, dict(other, context=3)],
        ):
            self.assertEqual(league.opening_book(BOOK, insufficient), BOOK)
        self.assertEqual(
            league.opening_book(BOOK, [win, other]), BOOK.replace("R480", "R341")
        )
        for bad in (dict(win, split="transfer"), dict(win, enemy="ares")):
            with self.assertRaises(ValueError):
                league.opening_book(BOOK, [bad])

    def setUp(self):
        self.plan = list(league.comparison(4))
        rows = [
            dict(
                g,
                verified=True,
                fault=False,
                score=0,
                nativeBrutalVerified=g["split"] != "script",
            )
            for g in self.plan
        ]
        self.results = {"incumbent": rows, "challenger": deepcopy(rows)}
        for i in [0, 1, 2]:
            self.results["challenger"][i]["score"] = 1

    def check(self, expected, reason=None):
        promoted, message, ci = league.promotion(self.plan, self.results)
        self.assertIs(promoted, expected, message)
        if reason:
            self.assertIn(reason, message)
        return ci

    def test_paired_comparison(self):
        self.assertEqual(
            Counter(g["split"] for g in self.plan),
            {"ice": 24, "transfer": 24, "familiar": 12, "script": 12},
        )
        self.assertEqual(len({g["seed"] for g in self.plan}), 36)
        for a, b in zip(self.plan[::2], self.plan[1::2], strict=True):
            self.assertEqual(dict(a, swap=True), b)
            self.assertFalse(a["swap"])
        self.results["incumbent"].reverse()
        self.assertEqual(
            league.report(self.plan, self.results)["challenger"]["ice"],
            dict(wins=3, draws=0, losses=21, completed=24, scheduled=24),
        )
        ci = self.check(True)
        self.assertEqual(ci["script"], [0, 0])
        self.assertLessEqual(ci["ice"][0], 3 / 24)
        self.assertGreaterEqual(ci["ice"][1], 3 / 24)

    def test_invalid_evidence(self):
        rows = self.results["challenger"]
        good = rows.pop()
        self.check(False, "Incomplete")
        rows.append(rows[0])
        self.check(False, "duplicate")
        rows[-1] = good
        original = rows[0]
        for bad in (
            dict(score=-1),
            dict(fault=True),
            dict(verified=False),
            dict(map="dune"),
            dict(nativeBrutalVerified=False),
        ):
            rows[0] = dict(original, **bad)
            self.check(False)
        rows[0] = original
        self.plan.pop()
        self.check(False)

    def test_ice_and_regressions(self):
        c, b = self.results["challenger"], self.results["incumbent"]
        c[1]["score"] = 0.5
        self.check(False, "three extra")
        c[4]["score"] = 1
        self.check(False, "both starts")
        c[1]["score"] = c[6]["score"] = 1
        c[2]["score"] = c[4]["score"] = 0
        self.check(False, "two factions")
        c[2]["score"] = 1
        b[24]["score"] = b[48]["score"] = 1
        self.check(True)
        b[25]["score"] = 1
        self.check(False, "Transfer results")
        c[30]["score"] = 1
        self.check(False, "Transfer map")
        b[25]["score"] = 0
        b[49]["score"] = 1
        self.check(False, "Familiar")


if __name__ == "__main__":
    unittest.main()
