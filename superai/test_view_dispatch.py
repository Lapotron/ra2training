"""Exercise private projection dispatch without launching Arena or the learner."""

from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

import arena
import sim_host
import zone_trial as zone


class ProjectionTests(TestCase):
    def test_isolated_verifier_and_worker(self):
        host, runner = arena.HOST, arena.RUNNER
        engine = sim_host.local_runner(host, "stock4", "stock4", tuple(range(4)))
        net, rust = Path("local.exe"), Path("private.exe")
        a = zone.projected(engine, net)
        b = zone.projected(engine, net, rust)
        self.assertIsNot(a, b)
        self.assertEqual((a.HOST, b.HOST, a.RUNNER, b.RUNNER), (host, rust, net, net))
        for arm in (a, b):
            self.assertIs(arm.verifier, engine)
            self.assertIs(arm.verify_replay, engine.verify_replay)
            self.assertIs(arm.subprocess, engine.subprocess)
            self.assertEqual(arm._env(True), engine._env(True))
        self.assertEqual((arena.HOST, arena.RUNNER), (host, runner))
        self.assertEqual((engine.HOST, engine.RUNNER), (host, runner))
        with self.assertRaises(ValueError):
            zone.projected(b, net)

    def test_no_implicit_enablement(self):
        with patch.object(zone, "approved") as verify:
            self.assertIsNone(zone.active(None))
            self.assertIsNone(zone.active({"sha": "unrecognized"}))
            verify.assert_not_called()
        with (
            patch.object(zone, "SELECTED", Mock(exists=Mock(return_value=True))),
            patch.object(zone.io, "load", return_value={"proof": "test", "host": "changed"}),
            patch.object(zone, "approved", return_value={"proof": "test", "host": "valid"}),
            self.assertRaises(ValueError),
        ):
            zone.active({"sha": zone.build.READER})

    def test_dispatch_rejects_changed_outputs_and_missing_projection(self):
        selection = dict(actor=zone.build.READER, path="runner.exe", runner="runner",
                         assembly="assembly", host="host.exe", host_sha="host")
        player = dict(reader={"sha": zone.build.READER}, transport=selection,
                      side=6, args=["--rollout", "steps.dat"])
        outputs = {"runner.exe": "runner", "runner.dll": "assembly", "host.exe": "host"}
        profile = {"decisions": 4, "learnerViews": 4}
        engine = SimpleNamespace(run=Mock(return_value={"fault": False}))

        def run():
            return zone.run(Path("fixture"), player, {}, "ice", 42, False,
                            timeout=10, profile=True)

        with (
            patch.object(zone.match_slots, "slot", side_effect=lambda: nullcontext(3)),
            patch.object(sim_host, "settings", return_value=None),
            patch.object(zone, "projected", return_value=engine) as bind,
            patch.object(zone.io, "load", return_value=profile),
            patch.object(zone, "digest", side_effect=lambda p: outputs[p.name]),
        ):
            self.assertFalse(run()["fault"])
            bind.assert_called_once_with(arena, Path("runner.exe"), Path("host.exe"))
            for name, expected in outputs.items():
                outputs[name] = "changed"
                with self.assertRaises(ValueError):
                    run()
                outputs[name] = expected
            profile["learnerViews"] = 3
            with self.assertRaises(ValueError):
                run()
            player["side"] = 0
            engine.run.reset_mock()
            with self.assertRaises(ValueError):
                run()
            engine.run.assert_not_called()
