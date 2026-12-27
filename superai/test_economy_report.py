"""Synthetic own-seat roster, action mask and isolated trial checks."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

import economy_report as audit
import learn_v2


def records():
    data = np.zeros((5, learn_v2.RECORD), dtype="<f4")
    frames = np.array([0, 4864, 8000, 12032, 12544])
    data[:, 0] = frames / 30000
    data[:, 4734] = frames
    data[:, 1] = np.array([10000, 200, 120, 199, 170]) / 5000
    data[:, 8] = [0, .3, .4, .1, 0]
    data[:, 4652] = [0, 1/3, 2/3, 1/3, 0]
    data[:, 4653] = [0, 0, 1, 1, 0]
    data[:, 15] = [0, 0, 0, 1, 0]
    data[:, 17:26] = 9  # conspicuous enemy data should never enter the audit
    data[:, 4704 + learn_v2.OFFSETS] = 1
    data[1, 4709] = data[2, 4710] = 1
    data[1, 4704] = 0
    data[1:3, 4728] = [5, 6]
    data[1, 4735] = 1
    return learn_v2.ROLLOUT_MAGIC + data.tobytes()


class EconomyTests(unittest.TestCase):
    def test_trial_and_timing(self):
        row = dict(seed=20_000_123, enemy="native-medium", swap=True, verified=True,
                   score=0, frames_played=15000, map="ice")
        with TemporaryDirectory() as name:
            folder = Path(name)
            result = folder / "result.json"
            result.write_text(json.dumps(row))
            data = folder / "steps.dat"
            data.write_bytes(records())
            group = audit.report(folder)["groups"]["ice_other_start_6"]
            self.assertEqual(group["medians"][4800]["miners"], 3)
            self.assertEqual(group["medians"][8000]["refineries"], 2)
            self.assertEqual(group["median_first_frame"]["lab"], 12032)
            self.assertEqual(group["median_decision_fraction_under_200"], .6)
            self.assertEqual(group["steps"]["building_choice"], 1)
            self.assertEqual(group["actions"]["lab"], dict(offered=1, optional=1, selected=1, issued=0))
            self.assertEqual(group["actions"]["radar"], dict(offered=1, optional=0, selected=1, issued=1))
            self.assertEqual(group["games_observed"]["fell_with_refinery"], 1)
            self.assertEqual(group["games_observed"]["lost_all_miners"], 0)
            self.assertEqual(group["arena_ownership_games"], 0)

    def test_reject_faults_leakage_bad_data(self):
        row = dict(seed=20_000_008, enemy="brutal-yuri", swap=False, score=1,
                   verified=True, frames_played=15000, map="ice")
        with TemporaryDirectory() as name:
            folder = Path(name)
            path = folder / "result.json"
            data = folder / "steps.dat"
            data.write_bytes(records())
            for bad in (dict(split="transfer"), dict(verified=False), dict(fault=True), dict(map="ice-cross"),
                        dict(seed=600_000_000), dict(frames_played=12000), dict(trajectory="tampered")):
                path.write_text(json.dumps(dict(row, **bad)))
                with self.assertRaises(ValueError):
                    audit.report(folder)
            path.write_text(json.dumps(row))
            for malformed in (records()[:-1], b"RA2TRA01" + records()[8:]):
                data.write_bytes(malformed)
                with self.assertRaises(ValueError):
                    audit.report(folder)


if __name__ == "__main__":
    unittest.main()
