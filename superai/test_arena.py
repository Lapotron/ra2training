"""Synthetic scheduling, scoring and replay checks. No game processes or assets."""

import argparse
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

if __package__:
    from . import arena, benchmark
else:
    import arena
    import benchmark


class ArenaTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def test_mirrored_seats(self):
        player = dict(bot="player", side=6)
        for name, expected in (("native-brutal", "p1"), ("external", "p2"), ("player", "p2")):
            rival = dict(bot=name, side=9, exe=self.root / "bot.exe", args=["arg 1"])
            cfg, seat = arena._config(player, rival, "ice", 477, True, 60000)
            self.assertEqual(seat, expected)
            self.assertEqual(cfg["lineup"][int(seat[-1]) - 1], dict(bot="player", side=6, waypoint=6))
            if expected == "p2":
                other = cfg["bots"][cfg["lineup"][0]["bot"]]
                self.assertEqual(other["path"], str(rival["exe"]))
                self.assertEqual(other["args"], ["arg 1"])

    def test_end_states(self):
        def run_case(index, status, reason, winner, n, expected):
            out = self.root / str(index)
            row = dict(
                seed=32,
                status=status,
                reason=reason,
                winner=winner,
                gameTimeFrames=n,
                stateHash="ff",
                bots={"p1": "enemy", "p2": "main"},
                waypoints={"p1": 0, "p2": 1},
            )

            def fake(*args, **kwargs):
                replay = arena._replay(out)
                replay.parent.mkdir(parents=True)
                replay.write_text("{}")
                (out / "match/results.jsonl").write_text(json.dumps(row))
                return 2 if status == "timeout" else 0

            with patch.object(arena, "_execute", fake):
                result = arena.run(
                    out, dict(bot="main", side=0), dict(bot="enemy", side=6), "dune", 32, swap=True
                )
            self.assertEqual(result["score"], expected)
            self.assertEqual(result["fault"], expected is None)

        run_case(1, "finished", "victory", "p2", 600, 1)
        run_case(2, "finished", "victory", "p1", 600, 0)
        run_case(3, "timeout", "maxFrames reached", None, 50000, 0.5)
        run_case(6, "timeout", "maxFrames reached", None, 60000, None)
        run_case(7, "finished", "victory", "p2", 50001, None)
        run_case(4, "timeout", "VERA matchSeconds reached", None, 4000, None)
        run_case(5, "forfeit", "Bot failed", "p2", 100, None)

    def test_schedule_and_target(self):
        games = list(benchmark.schedule(False, False))
        self.assertEqual(len(games), 96)
        self.assertEqual(len({g["id"] for g in games}), 96)
        quick = list(benchmark.schedule(True, False))
        self.assertEqual(len(quick), 8)
        self.assertTrue({g["seed"] for g in games}.isdisjoint(g["seed"] for g in quick))
        rows = {
            g["id"]: dict(**g, status="finished", score=1, fault=False, verified=True) for g in games
        }
        summary = benchmark.summarize(games, rows, False)
        self.assertTrue(summary["target_met"])
        self.assertEqual(summary["primary"]["pairs"], 48)
        for r in rows.values():
            if r["enemy"] == "brutal-yuri" and r["swap"]:
                r["score"] = 0.5
        summary = benchmark.summarize(games, rows, False)
        self.assertFalse(summary["target_met"])  # Exactly 50% wins, despite a score of 75%.
        self.assertEqual(summary["by_opponent"]["brutal-yuri"]["paired_score_ci95"], [0.75, 0.75])

    def test_resume(self):
        game = self.root / "game"
        game.mkdir()
        runner = self.root / "runner.exe"
        for p in (runner, runner.with_suffix(".dll"), game / "synthetic"):
            p.write_bytes(b"data")
        args = argparse.Namespace(
            out=self.root, side=6, baseline=0, quick=True, sparring=False, model="script", workers=2
        )
        with (
            patch.multiple(arena, GAME=game, PLAYER=runner, RUNNER=runner, HOST=runner),
            patch.object(
                arena, "run", return_value=dict(status="invalid", fault=True, verified=False)
            ) as run,
            redirect_stdout(io.StringIO()),
        ):
            first = benchmark.evaluate(args)
            second = benchmark.evaluate(args)
            self.assertEqual(first, second)
            self.assertEqual(run.call_count, 8)
            self.assertEqual(second["primary"]["faults"], 8)
            self.assertIsNone(second["primary"]["score"])
            runner.write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "Inputs"):
                benchmark.evaluate(args)


if __name__ == "__main__":
    unittest.main()
