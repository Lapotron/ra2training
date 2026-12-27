"""Focused checks for the v0063 difficulty experiment. Never starts Arena."""

import copy
import json
import unittest
from unittest.mock import patch

import difficulty_probe as dp


def result(level="medium", winner="p1"):
    return dict(
        nativeAiProof=dict(
            nonPassiveHouses=2,
            human=False,
            commandDriven=False,
            difficulty=dp.DIFFICULTIES[level],
        ),
        nativeBrutalVerified=level == "brutal",
        winner=winner,
        winners=None,
        status="finished",
        reason="VERA victory",
        gameTimeFrames=1234,
        stateHash="123456789abcdef0",
        timingMode="lockstep",
    )


class TestDifficultyProbe(unittest.TestCase):
    def test_exact_seed_and_country_pairs(self):
        rows = dp.fixtures()
        self.assertEqual(len(rows), 6)
        for i, country in enumerate([0, 6, 9]):
            subset = [r for r in rows if r["side"] == country]
            self.assertEqual({r["seed"] for r in subset}, {700006320 + i})
            self.assertEqual({r["swap"] for r in subset}, {True, False})
            for g in subset:
                cfg = dp.config(g, "easy")
                self.assertEqual(cfg["map"], "XMP32S8.MAP")
                self.assertEqual(cfg["maxFrames"], 60000)
                self.assertEqual(dp.config(g, "easy", 50000)["maxFrames"], 50000)
                with self.assertRaises(ValueError):
                    dp.config(g, "easy", 51000)
                self.assertEqual(cfg["scenarioSeed"], g["seed"])
                self.assertEqual(
                    cfg["lineup"][0],
                    {
                        "bot": "Iraq",
                        "side": 6,
                        "waypoint": 6 if g["swap"] else 0,
                    },
                )
                self.assertEqual(cfg["lineup"][1]["waypoint"], 0 if g["swap"] else 6)
                self.assertEqual(cfg["lineup"][1]["side"], country)
                for level in ("medium", "brutal"):
                    cfg["lineup"][1]["bot"] = "native-" + level
                    self.assertEqual(cfg, dp.config(g, level))

    def test_expected_ai_proof(self):
        for level, alias in [("easy", "easy"), ("medium", "normal"), ("brutal", "hard")]:
            row = result(level)
            self.assertEqual(row["nativeAiProof"]["difficulty"], alias)
            self.assertEqual(dp.check_adjudication(row, level, 60000), 1.0)
            row["nativeBrutalVerified"] = level != "brutal"
            with self.assertRaises(ValueError):
                dp.check_adjudication(row, level, 60000)
        for update in [
            dict(difficulty="medium"),
            dict(difficulty="hard"),
            dict(human=True),
            dict(commandDriven=True),
            dict(nonPassiveHouses=3),
        ]:
            row = result()
            row["nativeAiProof"].update(update)
            with self.assertRaises(ValueError):
                dp.check_adjudication(row, "medium", 60000)

    def test_only_intact_terminal_games_count(self):
        loss = result(winner="p2")
        self.assertEqual(dp.check_adjudication(loss, "medium", 60000), 0)
        draw = dict(
            result(winner=None), status="timeout", reason="maxFrames reached", gameTimeFrames=60000
        )
        self.assertEqual(dp.check_adjudication(draw, "medium", 60000), 0.5)
        for changes in [
            dict(winner="p1"),
            dict(reason="fault"),
            dict(gameTimeFrames=59999),
            dict(timingFault=True),
            dict(stateHash=""),
            dict(error="aborted"),
            dict(faults=["timing"]),
            dict(status="invalid"),
            dict(winners=["p2"]),
        ]:
            with self.assertRaises(ValueError):
                dp.check_adjudication(dict(draw, **changes), "medium", 60000)

    def test_only_difficulty_can_change(self):
        old = dict(
            seats=[
                dict(name="Iraq", side=6, startWaypoint=6),
                dict(name="native-brutal", nativeAi=True, side=9, startWaypoint=0),
            ],
            maxFrames=60000,
        )
        updated = copy.deepcopy(old)
        updated["seats"][1].update(name="native-medium", difficulty="normal")
        dp.check_engine(updated, old, "medium")
        for changes in [dict(difficulty="easy"), dict(startWaypoint=6), dict(side=0)]:
            altered = copy.deepcopy(updated)
            altered["seats"][1].update(changes)
            with self.assertRaises(ValueError):
                dp.check_engine(altered, old, "medium")
        with self.assertRaises(ValueError):
            dp.check_engine(dict(updated, maxFrames=40000), old, "medium")

    def test_replay_hash_and_proof(self):
        row = result()
        proof = dict(status="finished", winners=["p1"], mapSha256=dp.ICE_HASH, rulesHash=dp.RULES_HASH)
        log = (
            "verified stock "
            + json.dumps(proof)
            + "\nverified hashes=1235 final_tick=1234 hash="
            + row["stateHash"]
        )
        dp.check_log(log, row)
        for bad in [
            log[:-1],
            log + "\n" + log,
            log.replace("1235", "1236"),
            log.replace("p1", "p2"),
            log.replace(dp.ICE_HASH, "0" * 64),
        ]:
            with self.assertRaises(ValueError):
                dp.check_log(bad, row)

    def test_no_excess_concurrency(self):
        with patch.object(dp, "pin") as pin:
            for workers in (0, 13, 32):
                with self.assertRaises(ValueError):
                    dp.run(workers)
            pin.assert_not_called()

    def test_report_grouping(self):
        rows = [
            dict(
                level="easy",
                outcome="W",
                country="Iraq",
                our_start=6,
                frames=1800,
                status="finished",
                wall_s=60,
            ),
            dict(
                level="easy",
                outcome="L",
                country="Iraq",
                our_start=0,
                frames=6000,
                status="finished",
                wall_s=100,
            ),
            dict(
                level="easy",
                outcome="D",
                country="Yuri",
                our_start=0,
                frames=60000,
                status="timeout",
                wall_s=500,
            ),
        ]
        totals = dp.summary(rows)["easy"]
        self.assertEqual(totals["total"], dict(W=1, D=1, L=1))
        self.assertEqual(totals["by_country"]["Iraq"], dict(W=1, D=0, L=1))
        self.assertEqual(totals["by_start"]["0"], dict(W=0, D=1, L=1))
        self.assertEqual(totals["timeout_draws"], 1)
        self.assertEqual(totals["median_wall_s"], 100)


if __name__ == "__main__":
    unittest.main()
