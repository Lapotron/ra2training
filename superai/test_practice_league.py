"""Schedule and SDK argument checks using only temporary V1 fixtures. No process launches."""

from collections import Counter
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import arena
import practice_league as league
import terrain_pool


class ScheduleTests(unittest.TestCase):
    def test_mirrors_diversity_and_curriculum(self):
        all_seeds = set()
        for n, counts in enumerate([(6, 12, 6), (0, 12, 12), (0, 6, 18), (0, 0, 24), (0, 0, 24)]):
            with self.subTest(n=n):
                games = league.schedule(n)
                self.assertEqual(games, league.schedule(n))
                self.assertEqual([g["index"] for g in games], list(range(42)))
                seeds = {g["seed"] for g in games}
                self.assertEqual(len(seeds), 21)
                self.assertFalse(all_seeds & seeds)
                all_seeds.update(seeds)
                for a, b in zip(games[::2], games[1::2], strict=True):
                    self.assertFalse(a["swap"])
                    self.assertEqual(dict(a, index=a["index"]+1, swap=True), b)
                maps = Counter(g["map"] for g in games)
                self.assertEqual(set(maps), set(terrain_pool.TRAIN_MAPS))
                self.assertFalse(set(maps).intersection(terrain_pool.TRANSFER_MAPS))
                self.assertEqual((maps["ice"], maps["ice-north"]), (24, 6))
                kinds = Counter(g["kind"] for g in games)
                self.assertEqual(tuple(kinds[k] for k in league.NATIVE), counts)
                self.assertEqual([kinds[k] for k in league.LOCAL], [6, 6, 6])
                self.assertEqual(Counter(g["style"] for g in games if g["kind"] == "script"),
                                 {0: 2, 1: 2, 2: 2})
                for sides in league.COUNTRIES:
                    faction = [g for g in games if g["side"] in sides]
                    self.assertEqual(len(faction), 14)
                    self.assertEqual(sum(g["map"] == "ice" for g in faction), 8)
                    self.assertEqual(sum(g["map"] == "ice-north" for g in faction), 2)
                    self.assertEqual(Counter(g["kind"] for g in faction),
                                     {k: c//3 for k, c in kinds.items()})
                    self.assertTrue(any(g["map"] == "ice" and g["kind"] == "brutal" for g in faction))
                self.assertTrue(any(g["kind"] == "self" and g["side"] == 6 for g in games))

    def test_country_filter_preserves_scenario_pairs(self):
        for n in range(6):
            default = league.schedule(n)
            hard = league.schedule(n, exclude_korea=True)
            self.assertIn(1, {g["side"] for g in default if g["map"] == "ice"})
            self.assertFalse({2, 3, 5} & {g["side"] for g in default})
            self.assertFalse({1, 2, 3, 5} & {g["side"] for g in hard})
            self.assertEqual(default, [dict(g, side=d["side"]) for d, g in zip(default, hard, strict=True)])

    def test_invalid_seeds(self):
        for n in (-1, 1.5, True, 99_999_999):
            with self.assertRaises(ValueError):
                league.schedule(n)
        for base in (0, -1, 2_147_483_628):
            with self.assertRaises(ValueError):
                league.schedule(0, seed_base=base)


class RequestTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict(arena.MAPS))
        terrain_pool.register()
        self.root = Path(self.enterContext(TemporaryDirectory())).resolve()
        self.actor = self.root / "actor.exe"
        self.actor.write_bytes(b"placeholder, never executed")
        self.history = [self.checkpoint(1), self.checkpoint(2)]
        self.current = self.checkpoint(3)
        self.inputs = dict(model=self.current, book=self.current.with_suffix(".book"),
                           actor=self.actor, history=self.history)

    def checkpoint(self, version):
        p = self.root / f"v{version:04}.bin"
        with p.open("wb") as f:
            f.write(b"RA2GRU01")
            f.truncate(1_308_700)
        p.with_suffix(".book").write_text(f"RA2OPEN2 38 DDDEEE DDDDEEEE DEDDEEE R604 R751 R33{version}\n")
        return p

    def test_real_arena_configuration_for_every_fixture(self):
        used = set()
        for g in league.schedule(0):
            folder = self.root / f"game-{g['index']}"
            p1, p2 = league.players(g, folder, **self.inputs, report_choice=True)
            self.assertFalse(folder.exists())
            cfg, seat = arena._config(p1, p2, g["map"], g["seed"], g["swap"], 60_000)
            self.assertEqual(cfg["lineup"][int(seat[1])-1], dict(
                bot="Learner", side=6, waypoint=arena.MAPS[g["map"]][1][int(g["swap"])]))
            self.assertEqual(cfg["scenarioSeed"], g["seed"])
            self.assertEqual(p2["side"], g["side"])
            self.assertEqual(p1["args"], ["--model", str(self.current), "--sample", "--seed", str(g["seed"]),
                "--rollout", str(folder / "steps.dat"), "--book", str(self.inputs["book"]),
                "--choice", str(folder / "choice.txt")])
            if g["kind"] in league.NATIVE:
                self.assertEqual(p2, dict(bot="native-"+g["kind"], side=g["side"]))
                continue
            self.assertEqual(str(self.actor), p2["exe"])
            args = p2["args"]
            self.assertFalse({"--choice", "--rollout", "--short-game", "--field-log"} & set(args))
            if g["kind"] == "script":
                self.assertEqual(args, ["--style", str(g["style"])])
                continue
            selected = Path(args[args.index("--model")+1])
            self.assertEqual(Path(args[args.index("--book")+1]), selected.with_suffix(".book"))
            if g["kind"] == "self":
                self.assertEqual(selected, self.current)
                self.assertIn("--sample", args)
                self.assertNotEqual(int(args[args.index("--seed")+1]), g["seed"])
            else:
                self.assertIn(selected, self.history)
                self.assertNotIn("--sample", args)
                used.add(selected)
        self.assertEqual(used, set(self.history))

    def test_invalid_or_unavailable_frozen_inputs(self):
        g = next(g for g in league.schedule(0) if g["kind"] == "past")
        for history in ([], [self.current], [self.checkpoint(4)], [self.history[0]]*2):
            with self.assertRaises(ValueError):
                league.opponent(g, **dict(self.inputs, history=history))
        for invalid in (dict(side=3), dict(map="ice-cross"), dict(kind="unknown")):
            with self.assertRaises(ValueError):
                league.opponent(dict(g, **invalid), **self.inputs)
        self.history[0].with_suffix(".book").unlink()
        with self.assertRaises(FileNotFoundError):
            league.opponent(g, **dict(self.inputs, history=self.history[:1]))
        self.current.write_bytes(b"RA2GRU02")
        with self.assertRaises(ValueError):
            league.players(g, self.root / "new", **self.inputs)

    def test_preview_is_read_only(self):
        args = ["practice_league", "--round", "1", "--exclude-korea", "--requests",
                "--model", str(self.current), "--actor", str(self.actor), "--history", *map(str, self.history)]
        before = sorted(self.root.iterdir())
        out = StringIO()
        with patch.object(sys, "argv", args), redirect_stdout(out), patch.object(arena, "run") as run:
            league.main()
            run.assert_not_called()
        preview = json.loads(out.getvalue())
        self.assertTrue(preview["training_only"])
        self.assertEqual(len(preview["games"]), 42)
        self.assertNotIn(1, {g["side"] for g in preview["games"]})
        self.assertEqual(set(preview["sha256"]), set(map(str, before)))
        self.assertEqual(sorted(self.root.iterdir()), before)


if __name__ == "__main__":
    unittest.main()
