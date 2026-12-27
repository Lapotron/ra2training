"""Offline tests of the eight-player fixture and its replay receipts."""

import json
import unittest
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import ice_team as team


class TeamTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.enterContext(patch.object(team, "ROOT", self.root))
        exe, model = self.root / "player.exe", self.root / "test.bin"
        for path in exe, model, model.with_suffix(".book"):
            path.write_bytes(path.name.encode())
        self.enterContext(patch.object(team.arena, "HOST", exe))
        self.ref = team.ice_runner.snapshot(exe, model)
        self.key = f"ice7-7-{team.BASE + 3}-a90bc771"
        self.out = self.root / self.key
        (self.out / "match/engine").mkdir(parents=True)
        (self.out / "match/replays").mkdir()
        self.cfg = team.config(self.ref, 7, 3)
        self.engine = dict(
            team.STOCK,
            map=team.ICE,
            mapSha256="b" * 64,
            seed=team.BASE + 3,
            maxFrames=team.arena.FRAME_LIMIT,
            bases=True,
            stockMode=1,
            maxOrdersPerStep=128,
            seats=[],
        )
        for i, row in enumerate(self.cfg["lineup"]):
            seat = {
                "name": f"native-brutal-{i}" if i else row["bot"],
                "side": row["side"],
                "startWaypoint": row["waypoint"],
                "team": row["team"],
            }
            if i:
                seat["nativeAi"] = True
            self.engine["seats"].append(seat)
        self.raw = {
            "id": 1,
            "ranked": False,
            "seed": team.BASE + 3,
            "gameTimeFrames": 8721,
            "nativeBrutalVerified": True,
            "nativeAiProof": dict(team.PROOF),
            "timingMode": "lockstep",
            "stateHash": "0123456789abcdef",
            "status": "finished",
            "winner": None,
            "winners": ["p2", "p4"],
        }
        for source, dest in (
            ("team", "teams"),
            ("waypoint", "waypoints"),
            ("bot", "bots"),
        ):
            self.raw[dest] = {
                f"p{i}": seat[source] for i, seat in enumerate(self.cfg["lineup"], 1)
            }

    def validate(self):
        return team.validate(self.cfg, self.engine, self.raw)

    def save_fixture(self):
        write = team.write
        manifest = {
            "map": team.ICE,
            "mapSha256": self.engine["mapSha256"],
            "mode": "headless",
            "timingMode": "lockstep",
            "settings": {"lineup": self.cfg["lineup"]},
            "skirmishProofs": {
                "1": {"nativeBrutalVerified": True, "nativeAiProof": team.PROOF}
            },
            "roundHashes": {"1": {"rulesHash": "a" * 16}},
            "bots": {
                "Iraq": {"name": "Iraq", "kind": "exe", "sha256": self.ref["actor"]}
            },
        }
        write(self.out / "duel.json", self.cfg)
        write(self.out / "match/manifest.json", manifest)
        write(self.out / "match/engine/round-1.json", self.engine)
        write(self.out / "match/results.jsonl", self.raw)
        write(team.arena._replay(self.out), {"test": True})
        stock = {
            "status": self.raw["status"],
            "winners": self.validate(),
            "rulesHash": "a" * 16,
            "mapSha256": self.engine["mapSha256"],
        }
        n = self.raw["gameTimeFrames"]
        (self.out / "verify.log").write_text(
            f"verified stock {json.dumps(stock)}\n"
            f"verified hashes={n} final_tick={n} hash={self.raw['stateHash']}\n"
        )

    def test_fixed_rotation(self):
        for start in range(8):
            cfg = team.config(self.ref, start, 3)
            self.assertEqual(cfg["maxFrames"], 50000)
            self.assertEqual(cfg["seed"], team.BASE + 3)
            self.assertEqual(
                [s["waypoint"] for s in cfg["lineup"]],
                [(start + i) % 8 for i in range(8)],
            )
            self.assertEqual([s["team"] for s in cfg["lineup"]], [0] + [1] * 7)
            self.assertEqual(
                [s["side"] for s in cfg["lineup"]], [6, 0, 6, 9, 1, 8, 9, 4]
            )
        for start, repeat in ((-1, 3), (8, 0), (True, 2), (3, -1), (0, 1000)):
            with self.assertRaises(ValueError):
                team.config(self.ref, start, repeat)

    def test_archived_draw_uses_original_limit(self):
        self.cfg = team.config(self.ref, 7, 3, 60000)
        self.engine["maxFrames"] = 60000
        self.raw.update(winners=None, status="timeout", reason="maxFrames reached",
                        gameTimeFrames=60000)
        self.save_fixture()
        team.seal(self.out, self.ref, self.ref["actor"])
        self.assertEqual(team.recorded(self.key), self.out)
        self.raw["gameTimeFrames"] = 50000
        with self.assertRaises(ValueError):
            self.validate()
        self.engine["maxFrames"] = self.cfg["maxFrames"] = 50000
        self.assertEqual(self.validate(), [])
        self.raw["gameTimeFrames"] = 60000
        with self.assertRaises(ValueError):
            self.validate()
        with self.assertRaises(ValueError):
            team.config(self.ref, 7, 3, 55000)

    def test_surviving_team_or_individual(self):
        for lone, team_win, score in (
            ("p1", None, 1.0),
            ("p8", None, 0.0),
            (None, ["p2", "p6"], 0.0),
            (None, [f"p{i}" for i in range(2, 9)], 0.0),
            (None, None, 0.5),
        ):
            self.raw.update(winner=lone, winners=team_win)
            self.save_fixture()
            self.assertEqual(team.readback(self.out, self.cfg)["score"], score)

    def test_reject_mixed_outcomes(self):
        for winners in (["p1", "p2"], ["p2", "p2"], ["p9", "p6"], ["p1"], "p1", []):
            self.raw.update(winners=winners)
            with self.assertRaises(ValueError):
                self.validate()
        self.raw.update(winner="p1", winners=["p2", "p3"])
        with self.assertRaises(ValueError):
            self.validate()

    def test_reject_ffa_even_if_all_artifacts_agree(self):
        for i in range(8):
            self.cfg["lineup"][i]["team"] = i
            self.engine["seats"][i]["team"] = i
        for teams in (None, {f"p{i + 1}": i for i in range(8)}):
            self.raw.update(teams=teams, winner="p1", winners=None)
            with self.assertRaises(ValueError):
                self.validate()

    def test_native_proof_and_difficulty(self):
        # Stock VERA omits the hard difficulty from individual native seats.
        self.validate()
        self.engine["seats"][1]["difficulty"] = "hard"
        self.validate()
        for key, value in (
            ("difficulty", "medium"),
            ("side", 6),
            ("nativeAi", False),
            ("team", 0),
            ("startWaypoint", 7),
        ):
            engine = deepcopy(self.engine)
            engine["seats"][1][key] = value
            with self.assertRaises(ValueError):
                team.validate(self.cfg, engine, self.raw)
        self.raw["nativeAiProof"]["nonPassiveHouses"] = 2
        with self.assertRaises(ValueError):
            self.validate()

    def test_smoke_is_not_published(self):
        self.engine["maxFrames"] = self.cfg["maxFrames"] = 128
        self.raw.update(winners=None, status="timeout", reason="maxFrames reached")
        with self.assertRaises(ValueError):
            self.validate()
        self.raw["gameTimeFrames"] = 128
        self.save_fixture()
        team.seal(self.out, self.ref, self.ref["actor"])
        self.assertTrue((self.out / "smoke.json").is_file())
        self.assertFalse((self.out / "result.json").exists())
        (self.out / "smoke.json").rename(self.out / "result.json")
        with self.assertRaises(ValueError):
            team.recorded(self.key)

    def test_watch_requires_verified_unchanged_evidence(self):
        self.save_fixture()
        row = team.seal(self.out, self.ref, self.ref["actor"])
        self.assertEqual(team.recorded(self.key), self.out)
        self.assertEqual(row["role"], "exhibition")
        with self.assertRaises(ValueError):
            team.recorded("../" + self.key)
        team.write(self.out / "result.json", dict(row, score=1.0))
        with self.assertRaises(ValueError):
            team.recorded(self.key)
        team.write(self.out / "result.json", row)
        team.arena._replay(self.out).write_text("changed")
        with self.assertRaises(ValueError):
            team.recorded(self.key)

    def test_reject_stock_proof_mismatch(self):
        self.save_fixture()
        log = self.out / "verify.log"
        log.write_text(log.read_text().replace("p2", "p3"))
        with self.assertRaises(ValueError):
            team.readback(self.out, self.cfg)


if __name__ == "__main__":
    unittest.main()
