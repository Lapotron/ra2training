"""Read-only tests using compact, sealed synthetic replay fixtures."""
import hashlib
from io import BytesIO
import json
from pathlib import Path
import struct
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import monitor


class UnitReplayTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        patched = patch.object(monitor, "RUNS", self.root)
        patched.start()
        self.addCleanup(patched.stop)
        self.key = "700000300-1"
        base = self.root / "campaign/development/v0003"
        self.receipt = base / (self.key + ".json")
        self.folder = base / self.key / "deadc0ffee"
        for name in monitor.SEALED_FILES:
            artifact = self.folder / name
            artifact.parent.mkdir(parents=True, exist_ok=True)
            artifact.write_bytes(b"{}")
        self.row = dict(game=dict(seed=700000300, swap=True), verified=True,
                        nativeBrutalVerified=True, folder=str(self.folder.relative_to(base)),
                        stateHash="00000000000000ff")
        self.raw = dict(seed=700000300, stateHash=self.row["stateHash"], gameTimeFrames=320,
                        bots={"p1": "Iraq", "p2": "native-brutal"}, waypoints={"p1": 6, "p2": 0},
                        seenUnitTypes=[["E2", "HARV", "HTNK", "SMCV"], ["SPY"]],
                        seenBuildingTypes=[["NAPOWR", "NAHAND", "NAREFN", "NAWEAP"], ["GAPILE"]],
                        ordersByKind=[dict(produce=7, place=4), dict(produce=1)])
        owners = dict(start_slot_houses={"0": 1, "6": 14})
        humans = [dict(name="Iraq", raw_slot_index=0, slot=dict(start_position={"Position": 6}))]
        startup = dict(map_sha256="1098b6556114e5a6da206efc9090852cca4c96c2b683a399cd05aae75a416fa7",
                       blueprint=dict(humans=humans, admitted=owners))
        rows = [dict(owner=1, kills=97, losses=42, built=88), dict(owner=14, kills=4, losses=3, built=6)]
        ending = dict(state_hash=255, terminal_score_snapshot=dict(rows=rows))
        commands = [dict(owner=owner, execute_tick=2, payload=dict(QueueProduction=dict(type_id=code)))
                    for owner, code in [(1, 129)] + [(14, i) for i in [231, 237, 233, 236, 131, 131, 130]]]
        self.replay = dict(header=dict(seed=700000300, version=7), startup=startup,
                           ticks=[dict(tick=2, commands=commands)], ending=ending)
        self.seal()

    def seal(self):
        (self.folder / monitor.REPLAY).write_text(json.dumps(self.replay, separators=(",", ":")))
        (self.folder / "match/results.jsonl").write_text(json.dumps(self.raw))
        self.row["evidence"] = {name: hashlib.sha256((self.folder / name).read_bytes()).hexdigest()
                                for name in monitor.SEALED_FILES}
        self.receipt.write_text(json.dumps(self.row))

    def details(self):
        return monitor.replay_units("development", self.key)

    def test_last_observation_ignores_a_partial_record(self):
        record = bytearray(4658 * 4)
        struct.pack_into("<16f", record, 0, 128 / 30000, 0.5, 0.2, 0.35, 0.5,
                         0, 0, 0, 0.4, 1.3, 0.2, 0.6, 0.8, 0.5, 0.66, 1)
        trajectory = self.folder / "steps.dat"
        trajectory.write_bytes(b"RA2TRA01" + bytes(len(record)) + record + b"partial")
        self.assertEqual(monitor.observation(trajectory, 2),
                         dict(frame=128, cash=2500, power=-150, queues=2, miners=4,
                              buildings=13, aircraft=2, infantry=6, armor=5, factories=2, lab=True))
        self.assertIsNone(monitor.observation(trajectory, 0))
        self.assertIsNone(monitor.observation(trajectory, 3))
        struct.pack_into("<f", record, 0, float("nan"))
        trajectory.write_bytes(b"RA2TRA01" + record)
        self.assertIsNone(monitor.observation(trajectory, 1))
        trajectory.write_bytes(b"RA2TRA02" + record)
        self.assertIsNone(monitor.observation(trajectory, 1))

    def test_requests_are_distinct_from_owned_types_and_terminal_totals(self):
        result = self.details()
        self.assertEqual(result["totals"], dict(built=6, kills=4, losses=3, queued=7, placed=4, miners=0))
        units = {r["code"]: r for r in result["units"]}
        self.assertNotIn("SPY", units)
        self.assertFalse(units["APOC"]["seen"])
        self.assertEqual(units["HTNK"]["queued"], 2)
        self.assertEqual(units["HARV"]["queued"], 0)
        self.assertTrue(units["HARV"]["seen"])
        self.assertIsNone(units["HARV"]["peak"])
        self.assertIsNone(result["samples"])
        self.assertNotIn("GAPILE", [r["code"] for r in result["buildings"]])

    def test_unrecognized_registry_has_no_guessed_queue_counts(self):
        self.replay["startup"]["map_sha256"] = "5" * 64
        self.seal()
        result = self.details()
        self.assertEqual(result["totals"]["queued"], 7)
        self.assertIsNone(result["totals"]["miners"])
        self.assertTrue(all(r["seen"] and r["queued"] is None for r in result["units"] + result["buildings"]))

    def test_second_seat_and_swapped_waypoint_remain_distinct(self):
        self.row["p1_seat"] = "p2"
        self.raw.update(bots={"p1": "opponent", "p2": "Iraq"}, waypoints={"p1": 0, "p2": 6})
        for field in ("seenUnitTypes", "seenBuildingTypes", "ordersByKind"):
            self.raw[field].reverse()
        self.replay["startup"]["blueprint"]["humans"][0]["raw_slot_index"] = 1
        self.seal()
        result = self.details()
        self.assertEqual(result["seat"], "p2")
        self.assertEqual(result["totals"]["kills"], 4)
        self.assertEqual(result["totals"]["miners"], 0)
        self.assertNotIn("SPY", {r["code"] for r in result["units"]})

    def test_oversized_file_and_malformed_route_rejected_before_verification(self):
        with patch.object(monitor, "_UNIT_LIMIT", 20), patch.object(monitor, "_recording") as verifier:
            with self.assertRaises(ValueError):
                self.details()
            verifier.assert_not_called()
        request = Mock(headers={"Host": "localhost:8766"}, path="/api/units/ice-v2/%2e%2e")
        request.server.server_port = 8766
        monitor.Handler.do_GET(request)
        request.send_error.assert_called_once_with(404)

    def test_friendly_sample_peaks_do_not_guess_mixed_armor(self):
        self.raw["seenUnitTypes"][0].append("APOC")
        data = bytearray(b"RA2TRA01")
        for frame in (0, 128, 256):
            sample = bytearray(4658 * 4)
            struct.pack_into("<f", sample, 0, frame / 30000)
            struct.pack_into("<7f", sample, 8 * 4, frame / 1280, .4, 0, .1, 0, .3, .33)
            data.extend(sample)
        trajectory = self.folder / "steps.dat"
        trajectory.write_bytes(data)
        self.row["trajectory"] = hashlib.sha256(data).hexdigest()
        self.seal()
        result = self.details()
        self.assertEqual(result["samples"], dict(count=3, interval_frames=128, miners=2, armor=3,
                                                 buildings=4, infantry=1, factories=1))
        peaks = {r["code"]: r["peak"] for r in result["units"] + result["buildings"]}
        self.assertEqual((peaks["HARV"], peaks["NAWEAP"]), (2, 1))
        self.assertIsNone(peaks["HTNK"])
        self.assertIsNone(peaks["APOC"])
        trajectory.write_bytes(b"altered")
        with self.assertRaises(ValueError):
            self.details()

    def test_admission_rejects_path_escape_changed_replay_and_mismatched_seed(self):
        for source, key in (("transfer", self.key), ("ice-v2", "../files"), ("field-trials", "/absolute"),
                            ("development", "700000300-1/../x"), ("unsupported", self.key)):
            with self.assertRaises(ValueError):
                monitor.replay_units(source, key)
        (self.folder / monitor.REPLAY).write_bytes(b"changed")
        with self.assertRaises(ValueError):
            self.details()
        self.raw["seed"] += 1
        self.seal()
        with self.assertRaises(ValueError):
            self.details()
        self.row["folder"] = "../../elsewhere"
        self.seal()
        with self.assertRaises(ValueError):
            self.details()

    def test_endpoint_is_read_only_and_uses_local_host_guard(self):
        request = Mock(headers={"Host": "localhost:8766"}, wfile=BytesIO(),
                       path="/api/units/development/" + self.key)
        request.server.server_port = 8766
        monitor.Handler.do_GET(request)
        request.send_response.assert_called_once_with(200)
        self.assertEqual(json.loads(request.wfile.getvalue())["id"], self.key)
        request.headers["Host"] = "invalid.example"
        monitor.Handler.do_GET(request)
        request.send_error.assert_called_once_with(403)


if __name__ == "__main__":
    unittest.main()
