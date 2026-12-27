"""Integration checks without launching game processes."""

from pathlib import Path
import time
import unittest
from unittest.mock import patch
from tempfile import TemporaryDirectory

import ice_training as train
import ice_runner as runner
import league_v2 as league
import match_slots
import terrain_pool


class PipelineTests(unittest.TestCase):
    def setUp(self):
        terrain_pool.register()

    def test_spare_slots(self):
        import ice_schedule
        from threading import Event

        started = Event()

        def later(job, cancel):
            started.set()
            cancel.wait(5)
            raise InterruptedError()

        with (
            TemporaryDirectory() as tmp,
            patch.object(ice_schedule, "OUT", Path(tmp)),
            patch.object(ice_schedule, "match", later),
        ):
            state = dict(
                progress=dict(started=time.time(), round=1),
                incumbent=dict(name="v0012"),
            )
            spare = ice_schedule.SpareSlots(state)
            try:
                spare.fill(ice_schedule.WORKERS)
                self.assertFalse(spare.running)
                spare.fill(ice_schedule.WORKERS - 1)
                self.assertTrue(started.wait(1))
                self.assertEqual(len(spare.running), 1)
                spare.fill(2)
                self.assertEqual(len(spare.running), 2)
                g = next(league.comparison())
                first = ice_schedule.benchmark_task(g, state, "incumbent")
                state["progress"]["round"] = 99
                self.assertEqual(
                    ice_schedule.benchmark_task(g, state, "incumbent"), first
                )
            finally:
                spare.close()

    def test_slot_bound(self):
        import contextlib
        import threading

        with (
            TemporaryDirectory() as tmp,
            patch.object(match_slots.arena, "RUNTIME", Path(tmp)),
        ):
            with contextlib.ExitStack() as stack:
                for i in range(match_slots.WORKERS):
                    stack.enter_context(match_slots.slot())
                cancel = threading.Event()
                alarm = threading.Timer(0.1, cancel.set)
                alarm.start()
                try:
                    with self.assertRaises(InterruptedError):
                        stack.enter_context(match_slots.slot(cancel))
                finally:
                    alarm.cancel()
            with match_slots.slot():
                pass

    def test_deadline_preserves_order_and_cancels(self):
        def play(g, cancel):
            if g["n"] == 1:
                cancel.wait(2)
                if cancel.is_set():
                    raise InterruptedError()
            return g

        tasks = [
            dict(n=i, map=m, role="training", enemy="brutal-iraq")
            for i, m in enumerate(("dune", "ice", "ice-north"))
        ]
        with patch.object(runner, "match", play):
            finished = runner.collect(tasks, lambda _: None, time.time() + 0.15)
        self.assertEqual([g["n"] for g in finished], [0, 2])

    def test_no_partial_learning(self):
        with self.assertRaises(ValueError):
            train.update(
                dict(progress=dict(round=0)), (None, None, None), [{}] * 13, 0, "cpu"
            )

    def test_qualification_gate(self):
        def games(tasks, show):
            rows = [
                dict(g, verified=True, fault=False, nativeBrutalVerified=True, score=1)
                for g in tasks
            ]
            if draw:
                rows[-1]["score"] = 0.5
            show(rows)
            return rows

        with (
            patch.object(train, "collect", games),
            patch.object(train, "write"),
            patch.object(train, "commit"),
            patch.object(train, "publish"),
        ):
            state = dict(
                progress=dict(round=3), stage="screen", latest=dict(name="test")
            )
            draw = False
            train.evaluate(state)
            self.assertEqual(state["stage"], "qualify")
            draw = True
            train.evaluate(state)
            self.assertEqual(state["stage"], "continued")
            self.assertNotIn("champion", state)
            draw = False
            state["stage"] = "qualify"
            train.evaluate(state)
            self.assertEqual(state["stage"], "passed")

    def test_snapshot_and_book_pinning(self):
        with TemporaryDirectory() as tmp:
            exe = Path(tmp) / "player.exe"
            model = Path(tmp) / "player.bin"
            book = model.with_suffix(".book")
            for a in (exe, model, book):
                a.write_bytes(b"fixture")
            ref = runner.snapshot(exe, model)
            self.assertEqual(runner.frozen(ref)["side"], 6)
            book.write_bytes(b"different")
            with self.assertRaises(RuntimeError):
                runner.frozen(ref)

    def test_partial_comparison_keeps_incumbent(self):
        p = dict(round=2, deadline=1)
        state = dict(
            progress=p, stage="comparison", incumbent={"name": "v0012"}, latest={}
        )
        with (
            patch.object(train, "collect", return_value=[]),
            patch.object(train, "write"),
            patch.object(train, "commit"),
            patch.object(train, "publish"),
            patch.object(train, "reason_to_pause", return_value=None),
        ):
            train.compare(state)
        self.assertEqual(state["stage"], "retained")
        self.assertFalse(p["promoted"])

    def test_matching_start_ids(self):
        tasks = list(league.fixtures(3, {}))
        data = [
            dict(g, score=int(g["swap"]), profile={}, frames_played=32) for g in tasks
        ]
        info = train.summarize(
            3, data, dict(effective=[0] * 4, opportunities=[0] * 4), 1, 1
        )
        self.assertEqual(info["starts"]["0"]["wins"], 0)
        self.assertEqual(info["starts"]["6"]["wins"], info["starts"]["6"]["games"])
        self.assertEqual(info["ice_games"], 8)
