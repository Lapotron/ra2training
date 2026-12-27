"""Offline tests only. No verifier, worker slots or live matches required."""
import copy
import json
import unittest
from unittest.mock import patch

import gem_wallet as gw


class WalletTests(unittest.TestCase):
    result = dict(status="timeout", winners=[], mapSha256="ab", rulesHash="cd")
    state = "0123456789abcdef"

    def setUp(self):
        self.snap = dict(frame=8192, players={
            "p1":dict(credits=125, stats=dict(spent=15400)),
            "p2":dict(credits=2000, stats=dict(spent=32000))})
        self.lines = ["verified stock "+json.dumps(self.result),
                      "SNAPSHOT "+json.dumps(self.snap),
                      "verified hashes=8192 final_tick=8192 hash="+self.state]

    def read(self, lines):
        return gw.wallet("\n".join(lines), self.result, 8192, self.state, 10000)

    def test_spending_included_once(self):
        self.assertEqual(self.read(self.lines), dict(credits=125, spent=15400, net_receipts=5525))

    def test_ice_holdout_and_legacy_starts(self):
        self.assertEqual(gw.waypoints({}, {"swap":False}), [0, 6])
        self.assertEqual(gw.waypoints({"starts":[1, 5]}, {"swap":True}), [5, 1])
        for wrong in ([1,1], [1,8], [1], [True,0]):
            with self.assertRaises(ValueError):
                gw.waypoints({"starts":wrong}, {"swap":False})

    def test_incomplete_or_different_stock_proof(self):
        for lines in [self.lines[:2], self.lines[1:], self.lines+self.lines[1:2],
                      [self.lines[0],self.lines[2]]]:
            with self.assertRaises(ValueError):
                self.read(lines)
        for src, dst in [("hashes=8192","hashes=8191"),("tick=8192","tick=8193"),
                         (self.state, "1234"),("timeout","finished"),("ab\"","ba\"")]:
            with self.subTest(change=src), self.assertRaises(ValueError):
                self.read([s.replace(src,dst) for s in self.lines])

    def test_wrong_tick_player_or_spending(self):
        for change in ("frame","p1","spent"):
            snap = copy.deepcopy(self.snap)
            if change == "frame":
                snap["frame"] -= 16
            elif change == "p1":
                del snap["players"]["p1"]
            else:
                snap["players"]["p1"]["stats"]["spent"] = True
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.read([self.lines[0], "SNAPSHOT "+json.dumps(snap), self.lines[2]])


class RecordedCaseTests(unittest.TestCase):
    root = gw.trial.ROOT/"2e1482efa6"

    def setUp(self):
        if not (self.root/"plan.json").is_file():
            self.skipTest("The local gem trial is optional")
        self.plan = gw.trial.read(self.root/"plan.json")

    def test_sampled_pair_and_mirrored_start(self):
        with patch.object(gw, "review") as review:
            review.side_effect = [
                dict(credits=200, spent=15000, net_receipts=5200),
                dict(credits=50, spent=15300, net_receipts=5350)]
            row, = gw.compare(self.root/"01")["rows"]
        self.assertTrue(row["swap"])
        self.assertEqual(row["delta"], dict(credits=-150, spent=300, net_receipts=150))
        self.assertEqual([call.args[3] for call in review.call_args_list], ["base","gem"])

    def test_refuse_receipt_drift_before_review(self):
        folder = self.root/"00/gem"
        read = gw.trial.read
        for name, key, bad in [("evidence.json","seed",0), ("battle-host.json","state","0"),
                               ("battle-host.json","actors",{}), ("match/results.jsonl","bots",{})]:
            def changed(path):
                data = read(path)
                if path == folder/name:
                    data[key] = bad
                return data
            with self.subTest(key=key), patch.object(gw.trial, "read", changed), \
                    patch.object(gw.arena, "_results", lambda f: changed(f/"match/results.jsonl")), \
                    self.assertRaises(ValueError):
                gw.inspect(folder,self.plan,self.plan["fixtures"][0],"gem")


if __name__ == "__main__":
    unittest.main()
