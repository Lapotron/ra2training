import json
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import short_game_trial as trial
import train
from duel import digest


class ShortGameTests(unittest.TestCase):
    def setUp(self):
        folder = self.enterContext(tempfile.TemporaryDirectory())
        self.root = Path(folder)
        self.actor = self.root / "frontier-io.exe"
        self.actor.write_bytes(b"training")
        self.sha = digest(self.actor)
        self.cfg = {"actor": str(self.actor), "sha": self.sha, "proof": str(self.root / "proof.json")}
        path = self.root / "match/manifest.json"
        path.parent.mkdir()
        path.write_text(json.dumps({"bots": {"Learner": {"sha256": self.sha}}}))
        self.job = (self.root, {"reader": self.cfg, "exe": self.actor},
                    {"bot": "native-brutal", "side": 6}, "ice", 42, False, "brutal",
                    "actor", time.monotonic() + 300)
        row = dict(fault=False, score=0, verified=False, frames_played=500,
                   nativeBrutalVerified=True, status="finished", wall_s=1)
        self.enterContext(patch.object(train.match_slots, "run", return_value=row))
        self.enterContext(patch.object(train.match_slots, "slot"))
        self.enterContext(patch.object(train, "read_steps", return_value={}))
        self.verify = self.enterContext(patch.object(train.arena, "verify_replay", return_value=True))
        self.sale = self.root / "sales.txt"

    def test_shortened_game_needs_verifier(self):
        self.sale.write_text("480 NAPOWR\n")
        self.verify.return_value = False
        with self.assertRaisesRegex(RuntimeError, "verification failed"):
            train.play_one(self.job)
        self.verify.return_value = True
        row, _ = train.play_one(self.job)
        self.assertEqual(row["score"], 0)
        self.assertTrue(row["verified"])
        self.assertEqual(row["sale_attempts"], ["480 NAPOWR"])

    def test_ordinary_game_uses_original_score(self):
        row, _ = train.play_one(self.job)
        self.verify.assert_not_called()
        self.assertFalse(row["verified"])
        self.assertEqual(row["sale_attempts"], [])

    def test_changed_actor(self):
        self.actor.write_bytes(b"different")
        with self.assertRaisesRegex(RuntimeError, "actor changed"):
            train.play_one(self.job)

    def test_selection_is_campaign_only(self):
        self.assertIsNone(trial.active(self.root, trial.io.BASE))
        self.assertIsNone(trial.active(trial.io.CAMPAIGN, self.actor))
        selector = self.root / "selection.json"
        selector.write_text(json.dumps(self.cfg))
        with patch.object(trial.io, "SELECTED", selector), patch.object(trial, "approved", return_value={}):
            with self.assertRaisesRegex(ValueError, "selection"):
                trial.active(trial.io.CAMPAIGN, trial.io.BASE)
