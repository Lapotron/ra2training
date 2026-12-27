"""Validate probe-only process bindings without launching Arena or a match."""

import os
from unittest import TestCase
from unittest.mock import patch

import arena
import pool_threads
import sim_host


class ThreadProbeTests(TestCase):
    def setUp(self):
        self.setting = dict(mode="stock4", verify_mode="stock4", affinity=False)
        self.selection = dict(path=str(arena.RUNNER), host=str(arena.HOST),
                              host_sha="stub", runner="stub", assembly="stub")

    @patch.object(sim_host, "digest", return_value="stub")
    def test_candidate_does_not_change_cached_runner_or_verifier(self, _):
        active = sim_host.runner_for(self.setting, 0, False)
        before = dict(os.environ)
        variant, bindings = pool_threads.private_runner(self.setting, 0, self.selection, 1)
        baseline, original = pool_threads.private_runner(self.setting, 1, self.selection, 4)
        self.assertEqual(variant._env(True)["RAYON_NUM_THREADS"], "1")
        self.assertEqual(variant._env(True)["SUPERAI_SERIAL"], "0")
        for mod in (active, baseline, variant.verifier):
            self.assertEqual(mod._env(True)["RAYON_NUM_THREADS"], "4")
        self.assertIs(variant.verify_replay, active.verify_replay)
        self.assertIs(variant.run.__globals__["_env"], variant._env)
        self.assertEqual(bindings["verify"], original["verify"])
        self.assertEqual(before, dict(os.environ))

    @patch.object(sim_host, "digest", return_value="stub")
    def test_reject_non_pinned_and_unplanned_settings(self, _):
        for selection, threads in ((dict(self.selection, host_sha="changed"), 1),
                                   (dict(self.selection, assembly="changed"), 1),
                                   (self.selection, 2)):
            with self.assertRaises(ValueError):
                pool_threads.private_runner(self.setting, 0, selection, threads)
