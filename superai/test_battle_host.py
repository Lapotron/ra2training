"""No process launches. Exercise private host bindings and receipt checks."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import arena
import battle_host as host
from duel import digest


class ViewHost(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.out = Path(temp.name)
        exe = self.out / "player.exe"
        exe.write_bytes(b"test player")
        self.player = dict(bot="Learner", side=6, exe=exe)
        self.foe = dict(bot="native-brutal", side=0)
        self.cfg, _ = arena._config(self.player, self.foe, "ice", 23, True, arena.FRAME_LIMIT)
        self.play = Mock(side_effect=self.record)
        self.module = SimpleNamespace(run=self.play, RUNNER=arena.RUNNER, verifier=arena)
        self.binding = dict(play=dict(host="cache", env={"RA_ARENA_PROFILE":"1"}),
                            verify=dict(host=host.build_view_host.STOCK),
                            runner=host.build_v1_runner.STOCK["RaArena.exe"],
                            assembly=host.build_v1_runner.STOCK["RaArena.dll"])
        mocked = patch.object(host.sim_host, "binding", return_value=self.binding)
        self.bind = mocked.start()
        self.addCleanup(mocked.stop)

    def record(self, out, *args, **kwargs):
        (out / "duel.json").write_text(json.dumps(self.cfg))
        match = out / "match"
        (match / "replays").mkdir(parents=True)
        (match / "engine").mkdir()
        (match / "replays/round-1.json").write_text("{}")
        bots = dict(Learner=dict(sha256=digest(self.player["exe"])))
        (match / "manifest.json").write_text(json.dumps(dict(bots=bots)))
        (match / "pipeline-1.json").write_text(json.dumps(dict(
            wallMs=100, decisions=2, botObservationBytes=1024)))
        (match / "engine/round-1.stderr.log").write_text(
            "veraPipeline frames=30 wallMs=80 advanceMs=43 viewMs=15 replyWaitMs=14\n")
        if kwargs["verify"]:
            (out / "verify.log").write_text("mock verification")
        return dict(fault=False, verified=kwargs["verify"], frames_played=30, stateHash="state")

    def invoke(self, verify=True):
        return host._Runner(1, self.module, "cache").run(
            self.out, self.player, self.foe, "ice", 23, True, profile=True, verify=verify)

    def test_provenance_and_no_overwrite(self):
        self.assertTrue(self.invoke()["verified"])
        manifest = json.loads((self.out / host.RECEIPT).read_bytes())
        self.assertEqual(manifest["slot"], 1)
        self.assertEqual(manifest["actors"]["Learner"], digest(self.player["exe"]))
        self.assertEqual(manifest["replay"], digest(arena._replay(self.out)))
        self.assertEqual(manifest["verification"], digest(self.out / "verify.log"))
        self.assertEqual(manifest["profile"]["view_ms"], 15)
        self.assertEqual(manifest["binding"], self.binding)
        with self.assertRaises(FileExistsError):
            self.invoke()
        self.play.assert_called_once()

    def test_no_false_verification_or_reduced_view(self):
        self.invoke(False)
        manifest = json.loads((self.out / host.RECEIPT).read_bytes())
        self.assertNotIn("verification", manifest)
        self.assertFalse(manifest["verified_at_return"])
        profile = self.out / "match/pipeline-1.json"
        profile.write_text(json.dumps(dict(json.loads(profile.read_bytes()), learnerViews=2)))
        with self.assertRaises(ValueError):
            host._profile(self.out, 30)

    def test_reject_unreviewed_binding(self):
        for slot in (False, -1, host.match_slots.WORKERS):
            with self.assertRaises(ValueError):
                host.runner(slot)
        self.binding["verify"]["host"] = "cache"
        with self.assertRaises(ValueError):
            self.invoke()
        self.play.assert_not_called()

    def test_preserve_visibility(self):
        self.cfg["shroud"] = False
        with self.assertRaisesRegex(ValueError, "changed during play"):
            self.invoke()
        self.assertFalse((self.out / host.RECEIPT).exists())

    def test_projection_uses_stock_assembly_and_verifier(self):
        stock = Mock(HOST=arena.HOST, _env=arena._env,
                     subprocess=arena.subprocess, verify_replay=arena.verify_replay)
        cached = self.out / "cached.exe"
        with patch.object(host, "_approved", return_value=(cached, "cache", {})), \
                patch.object(host.sim_host, "runner_for", return_value=stock):
            worker = host.runner(1)
            self.assertIs(worker.verifier, stock)
            self.assertIs(worker.verify_replay, arena.verify_replay)
            self.assertEqual(worker.RUNNER, arena.RUNNER)
            self.assertEqual(worker.HOST, cached)
            self.assertNotEqual(arena.HOST, cached)


if __name__ == "__main__":
    unittest.main()
