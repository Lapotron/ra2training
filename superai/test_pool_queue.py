"""Exercise pool accounting without sockets, game data or sleeping."""
from concurrent.futures import ThreadPoolExecutor
import json
import threading
from unittest import TestCase

from pool_queue import LeaseQueue


class TestLeaseQueue(TestCase):
    def setUp(self):
        self.now = 100
        self.spec = {"job": "game-07", "fixture": {"sides": [6, 9]}}
        self.queue = LeaseQueue([self.spec], 10, clock=lambda: self.now)

    def test_rejection_and_retry_preserve_original_descriptor(self):
        q = self.queue
        self.spec["fixture"]["sides"].clear()
        first = q.claim("Tower")
        first["spec"]["fixture"]["sides"][0] = 0
        ticket = first["ticket"]
        self.assertIsNone(q.claim("Other"))
        self.assertFalse(q.finish("Tower", ticket, True))
        reserved = q.begin("Tower", ticket)
        self.assertEqual(reserved["fixture"]["sides"], [6, 9])
        reserved["fixture"]["sides"].pop()
        self.now += 10000
        self.assertEqual(q.status()["verifying"], 1)
        self.assertIsNone(q.claim("Other"))
        self.assertIsNone(q.begin("Tower", ticket))
        self.assertFalse(q.renew("Tower", ticket))
        self.assertFalse(q.release("Tower", ticket))
        self.assertFalse(q.finish("Other", ticket, True))
        with self.assertRaises(ValueError):
            q.finish("Tower", ticket, "false")
        self.assertTrue(q.finish("Tower", ticket, False))
        self.assertFalse(q.finish("Tower", ticket, True))
        second = q.claim("Tower")
        self.assertNotEqual(ticket, second["ticket"])
        self.assertEqual(second["spec"]["fixture"]["sides"], [6, 9])
        self.assertIsNone(q.begin("Tower", ticket))
        self.assertEqual(q.begin("Tower", second["ticket"]), second["spec"])
        self.assertTrue(q.finish("Tower", second["ticket"], True))
        self.assertFalse(q.finish("Tower", second["ticket"], False))
        self.assertIsNone(q.claim("Tower"))
        self.assertEqual(q.status()["done"], 1)

    def test_identity_and_expiration_at_exact_deadline(self):
        q = self.queue
        t = q.claim("A")["ticket"]
        for worker, ticket in (("a", t), ("A", t+"!"), ("B", []), ("A", None)):
            self.assertFalse(q.renew(worker, ticket))
            self.assertFalse(q.release(worker, ticket))
            self.assertIsNone(q.begin(worker, ticket))
        self.now += 10
        self.assertFalse(q.renew("A", t))
        other = q.claim("A")["ticket"]
        self.assertNotEqual(t, other)
        self.assertFalse(q.release("A", t))
        self.assertIsNone(q.begin("A", t))
        self.assertTrue(q.release("A", other))
        self.assertFalse(q.release("A", other))
        self.assertEqual(q.status()["pending"], 1)
        self.assertIsNone(q.begin("A", other))

    def test_renewal_keeps_later_leases_reclaimable(self):
        q = LeaseQueue([{"job": "0"}, {"job": "1"}], 5, clock=lambda: self.now)
        a = q.claim("a")["ticket"]
        self.now += 1
        b = q.claim("b")["ticket"]
        self.now += 3
        self.assertTrue(q.renew("a", a))
        self.now += 2
        self.assertEqual(q.status()["pending"], 1)
        self.assertIsNone(q.begin("b", b))
        self.assertEqual(q.claim("c")["spec"]["job"], "1")
        self.now += 3
        self.assertIsNone(q.begin("a", a))
        self.assertEqual(q.claim("d")["spec"]["job"], "0")

    def test_public_summary_and_bounded_worker_count(self):
        q = LeaseQueue([{"job": f"private-{i}"} for i in range(4)])
        for i in range(250):
            worker = f"slot-{i}"
            self.assertTrue(q.release(worker, q.claim(worker)["ticket"]))
        self.assertEqual(q.status()["workers"], {})
        tickets = [q.claim(w)["ticket"] for w in ("a", "a", "b", "b")]
        self.assertIsNotNone(q.begin("a", tickets[0]))
        self.assertTrue(q.finish("a", tickets[0], True))
        self.assertIsNotNone(q.begin("b", tickets[2]))
        for i in range(250):
            self.assertIsNone(q.claim(f"slot-{i}"))
        state = q.status()
        self.assertEqual(state, dict(total=4, pending=0, leased=2, verifying=1, done=1, workers={
            "a": dict(leased=1, verifying=0, done=1),
            "b": dict(leased=1, verifying=1, done=0)}))
        for token in [*tickets, "private-"]:
            self.assertNotIn(token, json.dumps(state))
        state["workers"]["a"]["done"] = 77
        self.assertEqual(q.status()["workers"]["a"]["done"], 1)

    def test_local_writer_survives_sleep_without_blocking_remote_expiry(self):
        q = LeaseQueue([{"job":"a"},{"job":"b"}],10,clock=lambda:self.now)
        own = q.claim("host",local=True)
        other = q.claim("pc")
        self.now += 3600
        self.assertEqual(q.claim("pc2")["spec"],other["spec"])
        self.assertIsNone(q.claim("third"))
        self.assertEqual(q.status()["leased"],2)
        self.assertEqual(q.begin("host",own["ticket"]),own["spec"])
        self.assertEqual(q.started(own["ticket"]),100)
        self.assertTrue(q.finish("host",own["ticket"],True))

    def test_bad_inputs(self):
        for rows in ([{}], [None], [{"job": " "}], [{"job": 1}], [self.spec, self.spec]):
            with self.assertRaises(ValueError):
                LeaseQueue(rows)
        for seconds in (0, -1, True, "30", float("inf"), float("nan")):
            with self.assertRaises(ValueError):
                LeaseQueue([], seconds)
        for worker in ("", "a"*65, "_worker", "../node", "A/B", "A B", "B\n", "A\\B", "ä", None):
            with self.assertRaises(ValueError):
                self.queue.claim(worker)
        self.assertEqual(self.queue.claim("node-2.lab_1")["spec"], self.spec)
        self.assertIsNone(LeaseQueue([]).claim("W"))

    def test_racing_claims_uploads_and_completions(self):
        q = self.queue
        size = 12
        barrier = threading.Barrier(size, timeout=15)
        with ThreadPoolExecutor(size) as pool:
            def race(action):
                def attempt(i):
                    barrier.wait()
                    return action(i)
                return list(pool.map(attempt, range(size)))
            claims = race(lambda i: q.claim(f"w{i}"))
            self.assertEqual(sum(map(bool, claims)), 1)
            index = next(i for i, result in enumerate(claims) if result)
            worker = f"w{index}"
            ticket = claims[index]["ticket"]
            self.assertEqual(sum(map(bool, race(lambda _: q.begin(worker, ticket)))), 1)
            self.assertEqual(sum(race(lambda _: q.finish(worker, ticket, True))), 1)
        self.assertEqual(q.status()["done"], 1)
        self.assertIsNone(q.claim(worker))
