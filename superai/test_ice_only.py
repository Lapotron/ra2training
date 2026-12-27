"""No processes or matches. Check the schedule, transition and job construction."""
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import unittest

import arena
import campaign
import challenge
import ice_only
import train


class IceOnlyTests(unittest.TestCase):
    def setUp(self):
        self.state = dict(
            settings=dict(seed=510000), version=2, sha256="frozen", ice_focus=dict(start=14),
            history=[dict(stage="bc", episodes=24, version=0),
                     dict(stage="ppo", episodes=14, version=1),
                     dict(stage="ppo", episodes=42, version=2)],
        )
        self.mode = self.state["ice_only"] = ice_only.plan(self.state)

    def test_full_schedule(self):
        self.assertEqual(arena.MAPS["ice"][:2], ("XMP32S8.MAP", (0, 6)))
        seen = set()
        for block in range(9):
            jobs = [ice_only.fixture(self.mode, 56 + block * 42 + i) for i in range(42)]
            self.assertEqual({m for m, *_ in jobs}, {"ice"})
            self.assertEqual({s for _, s, *_ in jobs}, {0, 4, 6, 7, 8, 9})
            factions = Counter((2 if s == 9 else int(s >= 5), seat) for _, s, seat, _ in jobs)
            self.assertEqual(factions, {(f, seat): 7 for f in range(3) for seat in (False, True)})
            seen.update(seed for *_, seed in jobs)
        self.assertEqual(seen, set(range(610056, 610056 + 42 * 9)))
        self.assertFalse(seen & {g["seed"] for g in campaign.development(3)})
        self.assertFalse(seen & {g["seed"] for g in challenge.schedule(103, True)})
        with self.assertRaises(ValueError):
            ice_only.fixture(self.mode, 55)
        with self.assertRaises(ValueError):
            ice_only.fixture(self.mode, 700000000)
        with patch.dict(arena.MAPS, ice=("XMP32S8.MAP", (1, 2), (100, 100))):
            with self.assertRaises(ValueError):
                ice_only.plan(self.state)

    def test_resume_and_tampering(self):
        self.assertEqual((self.mode["version"], self.mode["start"], self.mode["seed"]), (3, 56, 610056))
        self.state["version"] += 1
        self.state["history"].append(dict(stage="ppo", version=3, episodes=42, ice_games=42,
                                         ice_only_sha256=self.mode["sha256"]))
        self.assertEqual(ice_only.plan(self.state), self.mode)
        for edit in (dict(version=2), dict(sha256="tampered"), dict(start=42), dict(seed=1234)):
            with patch.dict(self.mode, edit), self.assertRaises(ValueError):
                ice_only.plan(self.state)
        with patch.dict(self.state["history"][-1], ice_games=41), self.assertRaises(ValueError):
            ice_only.plan(self.state)
        with self.assertRaises(ValueError):
            ice_only.plan({k: v for k, v in self.state.items() if k != "ice_only"})

    def test_jobs_and_rejection_before_learning(self):
        args = SimpleNamespace(ice_focus=True, ice_only=True, ice_blocks=3, curriculum=True, evolve=False,
                               batch=14, workers=2, book=None, seed=510000, out=Path("unused"), side=6)
        with patch.object(train, "player", side_effect=lambda p, side, **kw: (p, side)), \
                patch.object(train, "play_one", side_effect=lambda job: job):
            jobs = train.new_batch(args, self.state, 2, 1000)
        self.assertEqual(len(jobs), 42)
        rows = [dict(enemy=j[2][0], enemy_side=j[2][1], map=j[3], seed=j[4], swap=j[5], kind=j[6])
                for j in jobs]
        ice_only.validate(self.mode, 56, rows)
        for edit in (dict(map="ice-north"), dict(enemy_side=1), dict(seed=700000000),
                     dict(swap=True), dict(enemy="native-medium")):
            with patch.dict(rows[0], edit), self.assertRaises(ValueError):
                ice_only.validate(self.mode, 56, rows)


if __name__ == "__main__":
    unittest.main()
