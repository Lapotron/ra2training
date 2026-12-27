"""Exercise the Windows byte locks in a private directory, never the live pool."""

import contextlib
import threading
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import arena
import match_slots
import sim_bench


class SlotTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.object(match_slots, "WORKERS", 8))
        tmp = self.enterContext(TemporaryDirectory())
        self.enterContext(patch.object(arena, "RUNTIME", Path(tmp)))
        self.enterContext(patch.object(sim_bench.ice_runner, "OUT", Path(tmp)))
        self.pause = Path(tmp) / "STOP"

    def busy(self, count):
        active = [match_slots.slot() for _ in range(count)]
        held = [self.enterContext(lock) for lock in active]
        self.assertEqual(held, list(range(count)))

    def test_last_free_slot_returns_to_training_during_backoff(self):
        self.busy(7)

        def backoff(_):
            with match_slots.slot() as index:
                self.assertEqual(index, 7)
                self.pause.touch()

        with (
            patch.object(match_slots.time, "sleep", backoff),
            self.assertRaises(InterruptedError),
        ):
            sim_bench.pair(self.fail, self.fail)

    def test_grace_period_does_not_block_training(self):
        self.busy(6)
        seen = []

        def backoff(_):
            with match_slots.slot() as a, match_slots.slot() as b:
                seen.extend([a, b])

        def runner(barrier, index):
            barrier.wait()
            with match_slots._probe_pair() as spare:
                self.assertIsNone(spare)
            return index

        with patch.object(match_slots.time, "sleep", backoff):
            self.assertEqual(set(sim_bench.pair(runner, runner)), {6, 7})
        self.assertEqual(seen, [6, 7])
        with match_slots.slot() as a, match_slots.slot() as b:
            self.assertEqual((a, b), (6, 7))

    def test_noncontiguous_slots_and_failure_release(self):
        with contextlib.ExitStack() as holding:
            # Keep the even slots occupied after releasing odd slots.
            with contextlib.ExitStack() as odds:
                for i in range(8):
                    (odds if i % 2 else holding).enter_context(match_slots.slot())
            with (
                patch.object(match_slots.time, "sleep"),
                self.assertRaises(ValueError),
                match_slots.spare_pair(threading.Event()) as pair,
            ):
                self.assertEqual(pair, (7, 5))
                raise ValueError("sample failure")
            with match_slots._probe_pair() as pair:
                self.assertEqual(pair, (7, 5))

    def test_stop_while_pool_full(self):
        self.busy(8)
        with (
            patch.object(match_slots.time, "sleep", lambda _: self.pause.touch()),
            self.assertRaises(InterruptedError),
        ):
            sim_bench.pair(self.fail, self.fail)


class FullPoolTests(unittest.TestCase):
    def test_global_capacity_and_release(self):
        self.assertEqual(match_slots.WORKERS, 32)
        with TemporaryDirectory() as tmp, patch.object(arena,"RUNTIME",Path(tmp)):
            with contextlib.ExitStack() as slots:
                self.assertEqual([slots.enter_context(match_slots.slot()) for _ in range(32)],list(range(32)))
                cancel = threading.Event()
                with patch.object(match_slots.time, "sleep", lambda _: cancel.set()), self.assertRaises(InterruptedError):
                    with match_slots.slot(cancel):
                        self.fail("33rd match should wait")
            with match_slots.slot() as index:
                self.assertEqual(index, 0)
