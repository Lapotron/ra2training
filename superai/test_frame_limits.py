"""Regression tests for the switch to 60k and pre-existing self-play leagues."""
import unittest

import arena
import paired8
import selfplay8
import train
from duel import digest


class ResumeTests(unittest.TestCase):
    def test_paired_only_allows_the_reviewed_upgrade(self):
        old = dict(frame_limit=50000, selfplay=True, player="same",
                   trainer_sha="9876c15b29c21e8022811edefe6b321f65d0c4f07ec7ef9665393751fc537b02",
                   verifier_sha="5e23899c292caf5d98b7f1aa2088883e53a756811a5ccb6cba827ce1814eb657")
        new = dict(old, frame_limit=60000, trainer_sha=digest(paired8.__file__),
                   verifier_sha=digest(selfplay8.__file__))
        self.assertTrue(train.resume_compatible(old, new))
        self.assertEqual(old["frame_limit"], 50000)
        for key in ("player", "trainer_sha", "verifier_sha"):
            self.assertFalse(train.resume_compatible(old, dict(new, **{key: "changed"})))

    def test_remote_upgrade_preserves_other_settings(self):
        old = dict(frame_limit=50000, selfplay=True, experiment="remote-ice-v1",
                   trainer_sha="same", seed=7)
        new = dict(old, frame_limit=arena.FRAME_LIMIT)
        self.assertTrue(train.resume_compatible(old, new))
        self.assertTrue(train.resume_compatible(new, new))
        self.assertFalse(train.resume_compatible(new, old))
        self.assertFalse(train.resume_compatible(old, dict(new, seed=8)))
        self.assertFalse(train.resume_compatible(old, dict(new, frame_limit=55000)))
        self.assertFalse(train.resume_compatible(dict(old, selfplay=False), dict(new, selfplay=False)))
