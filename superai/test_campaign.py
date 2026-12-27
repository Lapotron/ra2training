import json
from pathlib import Path
from tempfile import TemporaryDirectory
import threading
from http.client import HTTPConnection
from http.server import ThreadingHTTPServer
import unittest
from unittest.mock import patch, Mock

import adapt
import campaign
import catalog
import challenge
import ice_focus
import ice_credit
import monitor
import terrain_pool as terrain
import numpy as np


class ScheduleTests(unittest.TestCase):
    def test_new_openings_are_available_only_for_long_distances(self):
        with patch.object(adapt, "LONG", adapt.LONG):
            old = set(adapt.LONG)
            ice_credit.enable_early_waves()
            ice_credit.enable_early_waves()
            self.assertEqual(len(set(adapt.LONG)), len(adapt.LONG))
            self.assertLess(old, set(adapt.LONG))
            for i in range(6):
                self.assertEqual("R230" in adapt.arms(i), i >= 3)
                self.assertEqual("R341" in adapt.arms(i), i >= 3)

    def test_ice_schedule(self):
        from collections import Counter

        for cycle in range(5):
            jobs = [ice_focus.assignment(cycle * 42 + i) for i in range(42)]
            rooms = Counter(m for m, _, _ in jobs)
            self.assertEqual((rooms["ice"], rooms["ice-north"]), (24, 6))
            for room, n in (("ice", 4), ("ice-north", 1)):
                seats = Counter((2 if s == 9 else int(s >= 5), swap) for m, s, swap in jobs if m == room)
                self.assertEqual(len(seats), 6)
                self.assertEqual(set(seats.values()), {n})
            self.assertFalse(set(rooms) & set(terrain.TRANSFER_MAPS))
            self.assertFalse({s for m, s, swap in jobs} & {2, 5})
        self.assertEqual({ice_focus.assignment(i)[0] for i in range(210)}, set(terrain.TRAIN_MAPS))
        self.assertGreater(
            campaign.ranking(dict(map_wins={"ice": 1}, wins=8, draws=0)),
            campaign.ranking(dict(map_wins={"ice": 0}, wins=12, draws=0)),
        )

    def test_reward_preserves_return(self):
        for outcome in (-1, 0, 1):
            x = np.random.default_rng(3).random((260, 32), dtype=np.float32)
            x[:, 0] = np.arange(260) * 128 / 30000
            ep = dict(x=x, reward=np.zeros(len(x), dtype=np.float32))
            ep["reward"][-1] = outcome
            row = dict(kind="brutal", context=4, score=(outcome + 1) / 2)
            gamma = 0.999
            ice_credit.shape(row, ep, gamma)
            self.assertAlmostEqual(
                ep["reward"] @ gamma ** np.arange(len(x)), outcome * gamma ** (len(x) - 1), places=5
            )
            self.assertGreater(row["army_progress"], 0)
            self.assertLessEqual(row["army_progress"], 1)
            self.assertEqual(row["score"], (outcome + 1) / 2)

    def test_training_spans_seats_and_factions(self):
        terrain.register()
        for cycle in range(6):
            tasks = [terrain.assignment(i + cycle * 42) for i in range(42)]
            self.assertFalse({s for _, s, _ in tasks}.intersection({2, 5}))
            combos = {(m, 2 if s == 9 else int(s >= 5), swap) for m, s, swap in tasks}
            self.assertEqual(
                combos,
                {(m, f, swap) for m in terrain.TRAIN_MAPS for f in range(3) for swap in (False, True)},
            )

    def test_no_seed_reuse(self):
        schedules = [
            list(campaign.development(3)),
            list(campaign.development(6)),
            list(challenge.schedule(1, False)),
            list(challenge.schedule(103, True)),
            list(challenge.schedule(106, True)),
        ]
        seen = set()
        for rows, n in zip(schedules, (18, 18, 42, 96, 96), strict=True):
            pairs = {(r["seed"], r["swap"]) for r in rows}
            self.assertEqual(len(pairs), n)
            self.assertFalse(pairs & seen)
            self.assertTrue(all(seed > 610_000 for seed, _ in pairs))
            seen.update(pairs)

    def test_clean_sweep_only(self):
        for full in (True, False):
            games = list(challenge.schedule(103, full))
            records = {
                g["id"]: dict(g, score=1, verified=True, fault=False, status="finished") for g in games
            }
            self.assertEqual(challenge.summary(games, records, full)["perfect"], full)
            row = records[games[-1]["id"]]
            for state in [dict(score=0), dict(score=0.5), dict(verified=False), dict(fault=True)]:
                with patch.dict(row, state):
                    self.assertFalse(challenge.summary(games, records, full)["perfect"])
            records.pop(games[-1]["id"])
            self.assertIsNone(challenge.summary(games, records, full)["perfect"])

    def test_actor_choice_and_reward(self):
        with TemporaryDirectory() as root:
            d = Path(root)
            parent = d / "first.book"
            parent.write_text("RA2OPEN1 38 DDDEEE R591")
            state = adapt.init(parent)
            book = d / "sample.book"
            adapt.export(state, book, 351)
            sample = book.read_bytes()
            adapt.export(state, book, 351)
            self.assertEqual(sample, book.read_bytes())
            for i, side in enumerate((0, 6, 9, 1, 8, 9)):
                token = book.read_text().split()[i + 2]
                (d / "choice.txt").write_text(f"{i} {token}")
                self.assertEqual(adapt.selected(d, side), dict(context=i, opening=token))
                with self.assertRaises(ValueError):
                    adapt.selected(d, 9 if side != 9 else 6)
            adapt.update(state, [dict(kind="brutal", context=3, opening="R351", score=1)] * 5)
            adapt.export(state, book)
            self.assertEqual(book.read_text().split()[2:], ["DDDEEE"] * 3 + ["R351", "R591", "R591"])
            with self.assertRaises(ValueError):
                adapt.update(state, [dict(kind="test", context=3, opening="R351", score=1)])

    def test_replay_catalog(self):
        with TemporaryDirectory() as root:
            d = Path(root)
            key = "700000321-0"
            out = catalog.folder(d, key)
            self.assertEqual(out, d / "campaign" / "development" / "v0003")
            out.mkdir(parents=True)
            r = dict(
                game=dict(side=6, map="ice", seed=700000321, swap=False),
                verified=True,
                nativeBrutalVerified=True,
            )
            (out / f"{key}.json").write_text(json.dumps(r))
            self.assertEqual(next(catalog.records(out))["enemy"], "brutal-iraq")
            for g in challenge.schedule(103, True):
                self.assertEqual(catalog.folder(d, g["id"]), d / "campaign" / "tests" / "event-103")
            with self.assertRaises(ValueError):
                catalog.folder(d, "../700000321-0")

    def test_only_open_verified_local_replays(self):
        with ThreadingHTTPServer(("127.0.0.1", 0), monitor.Handler) as server:
            server.viewer = None
            server.viewer_lock = threading.Lock()
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()

            def request(path, origin=None):
                addr = f"127.0.0.1:{server.server_port}"
                conn = HTTPConnection(addr, timeout=3)
                conn.request(
                    "POST", path, headers={"X-SuperAI": "watch", "Origin": origin or "http://" + addr}
                )
                code = conn.getresponse().status
                conn.close()
                return code

            try:
                key = "/watch/transfer/1000010000-0"
                with (
                    patch("showcase.recorded", return_value=Path("game")) as validate,
                    patch(
                        "replay_viewer.watch", return_value=Mock(poll=Mock(return_value=None))
                    ) as launch,
                ):
                    self.assertEqual(request(key, "http://elsewhere"), 403)
                    self.assertEqual(request("/watch/transfer/../0"), 404)
                    self.assertEqual(request("/watch/highlight/610065-0"), 404)
                    self.assertEqual(request("/watch/qualification/1000010000-0"), 404)
                    self.assertEqual(request(key), 204)
                    self.assertEqual(request(key), 409)
                    validate.assert_called_once_with(monitor.RUNS / "transfer", "1000010000-0")
                    launch.assert_called_once_with(Path("game"))
                    server.viewer = None
                    with patch("showcase.ice_win", return_value=Path("ice-game")):
                        self.assertEqual(request("/watch/highlight/610065-1"), 204)
                        launch.assert_called_with(Path("ice-game"))
            finally:
                server.shutdown()
                thread.join()
