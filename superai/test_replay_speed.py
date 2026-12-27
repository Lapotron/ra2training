"""Offline checks for replay scheduling, correctness gates and fallback."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import arena
import duel
import monitor
import replay_speed as speed


class TestReplaySpeed(unittest.TestCase):
    def setUp(self):
        self.folder = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.binary = self.folder / "verify.exe"
        self.binary.write_bytes(b"private verifier")
        self.stock = self.folder / "arena.exe"
        self.stock.write_bytes(b"reference")
        self.enterContext(patch.object(arena, "HOST", self.stock))
        self.enterContext(patch.object(speed, "ACTIVE", self.folder/"active.json"))

    def test_winner_must_repeat_and_clear_margin(self):
        def best(parallel, serial=(92.,90.)):
            return speed.choose(dict(stock=[100.,100.], parallel=parallel, serial=serial))[0]
        self.assertEqual(best([80.,85.]), "parallel")
        self.assertEqual(best([70.,101.]), "serial")
        self.assertEqual(best([96.,97.], [107.,103.]), "stock")
        with self.assertRaises(ValueError):
            best([80.])
        with self.assertRaises(ValueError):
            best([80.,float("nan")])

    def test_changed_binary_uses_stock(self):
        runner = speed.VerifiedRunner(self.binary, "parallel")
        self.binary.write_bytes(b"different")
        with patch.object(arena, "verify_replay", return_value=True) as verify:
            ok, mode = runner(self.folder, 12, None)
            self.assertTrue(ok)
            self.assertEqual(mode["mode"], "stock")
            self.assertEqual(verify.call_count, 1)
            self.assertFalse(verify.call_args.kwargs)

    def test_fallback_is_permanent_and_respects_deadline(self):
        runner = speed.VerifiedRunner(self.binary, "serial")
        with patch.object(arena, "verify_replay", side_effect=[False,True,False]) as verify:
            ok, mode = runner(self.folder, 15, None)
            self.assertTrue(ok)
            self.assertEqual(mode["mode"], "stock")
            self.assertTrue(verify.call_args_list[0].kwargs["serial"])
            self.assertLessEqual(verify.call_args.args[1], 15)
            self.assertFalse(runner(self.folder, 15, None)[0])
            self.assertEqual(verify.call_count, 3)
            self.assertFalse(verify.call_args.kwargs)
        runner = speed.VerifiedRunner(self.binary, "parallel")
        with patch.object(arena, "verify_replay", return_value=False) as verify:
            self.assertFalse(runner(self.folder, 0, None)[0])
            self.assertEqual(verify.call_count, 1)

    def test_cancellation_never_queues_another_replay(self):
        runner = speed.VerifiedRunner(self.binary, "parallel")
        with patch.object(arena, "verify_replay", side_effect=InterruptedError) as verify:
            with self.assertRaises(InterruptedError):
                runner(self.folder, 10, None)
            self.assertEqual(verify.call_count, 1)

    def test_real_config_results_and_frame_are_required(self):
        path = self.folder
        (path/"match").mkdir()
        duel.write(path/"match/results.jsonl", dict(status="finished", winner="p1",
                                                    gameTimeFrames=800, stateHash="5"*16))
        duel.write(path/"match/manifest.json", dict(mapSha256="map", roundHashes={"1":{"rulesHash":"r"}}))
        record = 'verified stock {"mapSha256":"map","rulesHash":"r","status":"finished","winners":["p1"]}\n'
        record += "verified hashes=801 final_tick=800 hash=" + "5"*16
        log = path/"trial.log"
        log.write_text(record)
        (path/"verify.log").write_text("existing evidence")
        with patch.object(arena, "_execute", return_value=0) as execute:
            self.assertTrue(arena.verify_replay(path, binary=self.binary, serial=True, log=log))
            cmd = execute.call_args.args[0]
            self.assertEqual(cmd[:2], [self.binary, "verify"])
            self.assertEqual(cmd[-2:], ["--config",path/"match/engine/round-1.json"])
            self.assertTrue(execute.call_args.kwargs["verifier_serial"])
            for key in ("p1", "map", "800", "801", "5"*16):
                log.write_text(record.replace(key, "bad"))
                self.assertFalse(arena.verify_replay(path, binary=self.binary, log=log))
        with patch.object(arena, "_execute", side_effect=InterruptedError):
            with self.assertRaises(InterruptedError):
                speed.VerifiedRunner(self.binary, "parallel")(path, 20, None)
        self.assertEqual((path/"verify.log").read_text(), "existing evidence")

    def test_no_installation_unless_locally_approved(self):
        self.assertIsNone(speed.approved())
        self.enterContext(patch.dict(speed.os.environ, {"ICE_VERIFY_STOCK":"0"}))
        build = self.folder/"build.json"
        build.write_text("metadata")
        self.enterContext(patch.object(speed.build, "BUILD", build))
        proof = ['verified stock {"mapSha256":"x","rulesHash":"r","status":"finished","winners":["p1"]}',
                 'verified hashes=601 final_tick=600 hash=0123456789abcdef']
        report = dict(build=duel.digest(build), version=1, negative_tick=257, games=4, frames=2400,
                      receipts={str(i):proof for i in range(4)}, rayon=arena._env()["RAYON_NUM_THREADS"],
                      selected="serial", timings=dict(stock=[9,8], parallel=[10,10], serial=[5,6]))
        duel.write(speed.ACTIVE, report)
        with patch.object(speed, "checked_build", return_value=self.binary):
            self.assertTrue(speed.approved().serial)
            with patch.dict(speed.os.environ, {"ICE_VERIFY_STOCK":"1"}):
                self.assertIsNone(speed.approved())
            duel.write(speed.ACTIVE,dict(report,frames=2600))
            self.assertIsNone(speed.approved())
            duel.write(speed.ACTIVE,report)
            build.write_text("new version")
            self.assertIsNone(speed.approved())

    def test_monitor_elapsed_and_completed(self):
        self.assertFalse(monitor._verification_status(self.folder,{})["verifying"])
        (self.folder/"verify.log").touch()
        running = monitor._verification_status(self.folder,{})
        self.assertTrue(running["verifying"])
        self.assertGreaterEqual(running["verify_s"], 0.)
        self.assertEqual(monitor._verification_status(self.folder, dict(verify_s=3.5)),
                         dict(verifying=False, verify_s=3.5))
