import json
import unittest

import numpy as np

from ice_diagnose import ICE, ice_orders, summarize


def command(frame, code, cell=None, owner=0):
    action = {"type_id": code}
    if cell:
        action.update(rx=cell[0], ry=cell[1])
    kind = "PlaceReadyBuilding" if cell else "QueueProduction"
    return dict(owner=owner, execute_tick=frame, payload={kind: action})


def example():
    orders = [command(1, 231), command(65, 231, (40, 80)),
              command(129, 237), command(257, 237, (41, 81)),
              command(385, 129), command(385, 237),
              command(449, 131, owner=1), command(513, 237, (40, 80)),
              command(641, 237, (47, 85)), command(705, 131)]
    return json.dumps(dict(map_sha256=ICE, commands=orders), separators=(",", ":")).encode()


class IceDiagnosis(unittest.TestCase):
    def test_placed_retry_and_simultaneous_orders(self):
        units = np.zeros((7, 4, 8))
        for i, (first, a, b) in enumerate(((1,40,80), (3,41,81), (6,47,85))):
            units[first:, i, :5] = [1, a / 100 - 1, b / 100 - 1, 0, 1]
        self.assertEqual(ice_orders(example(), units),
                         dict(refinery_attempts=3, refineries_seen=2, before_ref2=1, double_lane=1,
                              second_ref_order=641, first_tank_order=705))
        units[6, 2, 0] = -1
        self.assertIsNone(ice_orders(example(), units)["second_ref_order"])

    def test_other_maps_rejected(self):
        with self.assertRaisesRegex(ValueError, "Unrecognized Ice"):
            ice_orders(example().replace(ICE.encode(), b"other"))

    def test_missing_observations_do_not_count_as_zero(self):
        rows = [dict(score=0, verified=False, first_lab=None),
                dict(score=.5, verified=True, first_lab=15104)]
        info = summarize(rows)
        self.assertEqual(info["fields"]["first_lab"]["n"], 1)
        self.assertEqual((info["draws"], info["losses"], info["replay_verified"]), (1, 1, 1))


if __name__ == "__main__":
    unittest.main()
