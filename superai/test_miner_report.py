"""Synthetic miner logs only. No Arena process or game data needed."""
import csv
import json
from pathlib import Path
import struct
from tempfile import TemporaryDirectory
import unittest

from miner_report import summarize


HEADER = ("tick,frame,truck,x,y,cargo,mission,moving,dest_x,dest_y,unchanged,action,"
          "goal_x,goal_y,ore,gems,offers,refineries,delivered").split(",")


def truck(tick, serial=1, **values):
    row = dict(tick=tick, frame=tick*16, truck=serial, x=31, y=45, cargo=0,
               mission="Harvest", moving=0, dest_x=-1, dest_y=-1, unchanged=tick,
               action=0, goal_x=-1, goal_y=-1, ore=-1, gems=-1, offers=0, refineries=1, delivered=0)
    return dict(row, **values)


class MinerReportTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)

    def steps(self, *samples):
        with (self.folder / "steps.dat").open("wb") as stream:
            stream.write(b"RA2TRA01")
            for frame, balance in samples:
                stream.write(struct.pack("<ff", frame/30000, balance/5000))
                stream.write(bytes((4658-2)*4))

    def report(self, rows):
        with (self.folder / "miners.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, HEADER)
            writer.writeheader()
            writer.writerows(rows)
        result = summarize(self.folder)
        json.dumps(result, allow_nan=False)
        return result

    def test_no_miners_or_cash(self):
        r = self.report([])
        self.assertEqual((r["samples"], r["ticks"], r["peak_miners"]), (0, 0, 0))
        for field in ("idle_fraction", "early_idle_fraction", "near_empty_fraction", "mean_cargo",
                      "first_unload", "third_unload", "credits", "last_miner_frame"):
            self.assertIsNone(r[field])

    def test_tracks_idle_motion_and_dock(self):
        rows = []
        for i in range(12):
            rows.extend([truck(i, 1, moving=1), truck(i, 2, cargo=14, mission="Enter"),
                         truck(i, 3, cargo=3, mission="Unload"), truck(i, 4, cargo=i),
                         truck(i, 5, cargo=-1), truck(i, 6, x=15+i)])
        r = self.report(rows)
        self.assertEqual((r["samples"], r["ticks"], r["peak_miners"], r["cargo_samples"]),
                         (72, 12, 6, 60))
        self.assertEqual((r["dock_wait_samples"], r["unloading_samples"]), (12, 12))
        self.assertEqual((r["moving_samples"], r["changed_cell_samples"]), (12, 11))
        self.assertEqual((r["idle_samples"], r["idle_miner_frames"], r["longest_idle_frames"]),
                         (4, 64, 64))
        self.assertAlmostEqual(r["early_idle_fraction"], 4/60)
        self.assertEqual(r["peak_cargo"], 14)

    def test_dock_cargo_gaps_and_new_serial_break_continuity(self):
        rows = [truck(i) for i in range(8)]
        rows += [truck(8, mission="Enter", cargo=10), truck(9, mission="Unload", cargo=10),
                 truck(10, delivered=10)]
        rows += [truck(i) for i in range(11, 17)]
        rows += [truck(i, 2) for i in range(17, 23)]
        rows += [truck(i, 2) for i in range(25, 33)]
        r = self.report(rows)
        self.assertEqual(r["idle_samples"], 0)
        self.assertEqual(r["peak_miners"], 1)
        self.assertEqual(r["deliveries"], 1)
        self.assertEqual(r["bales"], 10)
        self.assertIsNone(r["first_unload"]["credits"])

    def test_orders_do_not_imply_harvest_or_income(self):
        rows = [truck(1, action=1, ore=100, gems=0), truck(2, action=1, ore=350, gems=1),
                truck(3, action=1), truck(4, action=2, gems=1),
                truck(5, action=3, cargo=35), truck(6, action=4)]
        r = self.report(rows)
        self.assertEqual([r[k] for k in ("harvest_orders", "ore_orders", "gem_orders",
                                         "unclassified_harvest_orders")], [3, 1, 1, 1])
        self.assertEqual([r[k] for k in ("movement_orders", "stage_orders", "return_orders",
                                         "evade_orders")], [3, 1, 1, 1])
        self.assertEqual((r["deliveries"], r["bales"]), (0, 0))

    def test_delivery_credits_as_of_and_windows(self):
        self.steps((0, 7500), (128, 300), (8192, 99), (12032, 100), (12160, 0))
        rows = [truck(7, delivered=20), truck(512, 1, delivered=40), truck(512, 2, delivered=21),
                truck(752, delivered=19), truck(753, delivered=8)]
        r = self.report(rows)
        self.assertEqual(r["first_unload"], dict(frame=112, tick=7, bales=20, credits_frame=0, credits=7500))
        self.assertEqual(r["third_unload"], dict(frame=8192, tick=512, bales=21, credits_frame=8192, credits=99))
        self.assertEqual((r["deliveries"], r["bales"]), (5, 108))
        a, b = r["by_8192"], r["by_12032"]
        self.assertEqual((a["deliveries"], a["bales"], a["peak_miners"]), (3, 81, 2))
        self.assertEqual((b["deliveries"], b["bales"], b["cash_samples"]), (4, 100, 4))
        self.assertEqual((a["near_empty_samples"], b["near_empty_samples"], r["near_empty_samples"]),
                         (1, 1, 2))
        self.assertEqual(b["near_empty_fraction"], .25)

    def test_duration_uses_actual_intervals_and_sums_concurrent_trucks(self):
        r = self.report([truck(t, s, frame=20*t) for t in range(11) for s in (1, 2)])
        self.assertEqual(r["idle_samples"], 6)
        self.assertEqual(r["idle_miner_frames"], 120)
        self.assertEqual(r["longest_idle_frames"], 60)

    def test_late_observations_and_no_backfill(self):
        self.steps((12416, 900))
        r = self.report([truck(763, delivered=12)])
        self.assertIsNone(r["first_unload"]["credits"])
        self.assertIsNone(r["by_12032"]["credits"])
        self.assertEqual(r["by_12032"]["samples"], 0)

    def test_invalid_logs(self):
        for rows in ([truck(0), truck(0)], [truck(3), truck(2)], [truck(0, action=5)],
                     [truck(0), truck(0, 2, frame=5)], [truck(0, delivered=-1)]):
            with self.assertRaises(ValueError):
                self.report(rows)
        (self.folder / "steps.dat").write_bytes(b"RA2TRA01" + bytes(17))
        with self.assertRaises(ValueError):
            self.report([])
        self.steps()
        (self.folder / "miners.csv").write_text("wrong,header\n")
        with self.assertRaisesRegex(ValueError, "miners.csv"):
            summarize(self.folder)


if __name__ == "__main__":
    unittest.main()
