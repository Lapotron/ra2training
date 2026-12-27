"""Synthetic archives and mocked processes only."""

import contextlib
import hashlib
import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from subprocess import CompletedProcess
from unittest.mock import patch

import record_human as h


def archive(**overrides):
    block = dict(size=1, raw=7, sha256="0" * 64)
    index = dict(mode="Skirmish", map_name="XMP32S8.MAP", records=901, interval=900, version=1,
                 layout=1, minutes=[dict(state_hash=5, world=block)], map=block, journal=block)
    index.update(overrides)
    data = json.dumps(index).encode()
    return b"VERAREP\x01" + len(data).to_bytes(4, "little") + hashlib.sha256(data).digest() + data + b"abc"


class RecorderTests(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory())) / "test space"
        self.enterContext(patch.multiple(h, HUMAN=root / "human", GAME=root / "yr", VERA=root / "vera"))
        h.GAME.mkdir(parents=True)
        (h.GAME / "ra2md.mix").touch()
        self.exe = h.VERA / "target/fast/vera20k.exe"
        self.exe.parent.mkdir(parents=True)
        self.exe.touch()
        self.path = h.HUMAN / "session/replays/a.vrep"
        self.path.parent.mkdir(parents=True)
        self.path.write_bytes(archive())
        self.run_client = self.enterContext(patch.object(h.subprocess, "run"))
        self.slot = self.enterContext(patch.object(
            h.match_slots, "slot", autospec=True, side_effect=lambda **kw: contextlib.nullcontext()
        ))
        self.enterContext(patch("builtins.print"))

    def test_only_checkouts_own_binary_or_direct(self):
        ns = hashlib.sha256(os.fsencode(h.VERA.resolve())).hexdigest()[:16]
        target = h.VERA / "target/owned-worktrees"
        for name in ("other", ns):
            exe = target / name / "fast/vera20k.exe"
            exe.parent.mkdir(parents=True)
            exe.touch()
            self.assertEqual(h.client(), self.exe if name == "other" else exe)

    def test_fresh_session_and_index(self):
        def launch(args, cwd):
            self.assertEqual(args, [self.exe, "--ra2-dir", h.GAME, "--settings-dir", cwd])
            self.assertIn("CompressReplays=no", (cwd / "VERA.INI").read_text())
            (cwd / "replays/a.vrep").write_bytes(archive())
            (cwd / "replays/b.vrep").write_bytes(b"unfinished")
            return CompletedProcess(args, 0)
        self.run_client.side_effect = launch
        for _ in range(2):
            self.assertEqual(h.main(["--record"]), 0)
        self.slot.assert_called_with(retry_s=0.03)
        indexes = list(h.HUMAN.glob("*/index.json"))
        self.assertEqual(len(indexes), 2)
        for index in indexes:
            data = json.loads(index.read_bytes())
            self.assertEqual(data["status"], "unverified")
            self.assertIn("error", data["recordings"][1])
            self.assertEqual(data["recordings"][0]["records"], 901)
            self.assertEqual((index.parent / "replays/a.vrep").read_bytes(), archive())

    def test_corruption(self):
        good = archive()
        for bad in (b"?" + good[1:], good[:12] + bytes(32) + good[44:], good[:-1], good + b"?",
                    archive(records=1), archive(interval=0), archive(minutes=["oops"])):
            self.path.write_bytes(bad)
            with self.assertRaises(ValueError):
                h.verify(self.path)
        self.run_client.assert_not_called()

    def test_reject_outside_collection(self):
        outside = h.HUMAN.parent / "x.vrep"
        outside.write_bytes(archive())
        with self.assertRaises(ValueError):
            h.verify(outside)
        self.run_client.assert_not_called()

    def test_launch_requires_explicit_request(self):
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            h.main([])
        self.run_client.assert_not_called()

    def test_changed_file_during_verification(self):
        def mutate(*args, **kwargs):
            self.path.write_bytes(archive()[:-1] + b"x")
            receipt = dict(checked_hashes=3, ticks=901, final_tick=900, final_state_hash=42)
            return CompletedProcess([], 0, json.dumps(receipt).encode(), b"")
        self.run_client.side_effect = mutate
        with self.assertRaisesRegex(ValueError, "changed file"):
            h.verify(self.path)
        self.assertFalse(list(self.path.parent.parent.glob("verified-*.json")))

    def test_native_receipt_only(self):
        receipt = dict(checked_hashes=3, ticks=901, final_tick=900, final_state_hash=42)
        checks = self.path.parent.parent
        for code, response in ((0, {}), (1, receipt), (0, dict(receipt, ticks=900))):
            self.run_client.return_value = CompletedProcess([], code, json.dumps(response).encode(), b"")
            with self.assertRaises(ValueError):
                h.verify(self.path)
            self.assertFalse(list(checks.glob("verified-*.json")))
        self.run_client.return_value = CompletedProcess([], 0, json.dumps(receipt).encode(), b"")
        self.assertEqual(h.main(["--verify", str(self.path)]), 0)
        saved = json.loads(next(checks.glob("verified-*.json")).read_bytes())
        self.assertEqual(saved["replay_sha256"], h.digest(self.path))
        self.assertEqual(saved["receipt"], receipt)
        self.assertEqual(self.slot.call_count, 4)
        self.assertEqual(self.run_client.call_args.args[0], [self.exe, "--replay-verify", self.path,
                         "--ra2-dir", h.GAME, "--settings-dir", checks])
