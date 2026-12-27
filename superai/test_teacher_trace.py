"""Offline only. Exercise the public trace boundary without an engine."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from contextlib import contextmanager
from unittest.mock import MagicMock, patch

import teacher_trace as t


def step():
    action = {"id": "a2_1", "kind": "produce", "type": "HARV", "category": "vehicle"}
    view = {
        "tick": 2,
        "frame": 32,
        "actions": [
            {"id": "wait", "kind": "wait"},
            action,
            dict(action, id="a2_2", type="HTNK"),
        ],
        "units": [{"id": "u1", "capabilities": ["march"]}],
        "buildings": [],
        "enemies": [{"id": "e1"}],
        "neutralBuildings": [],
    }
    return {
        "type": "step",
        "step": 2,
        "frame": 32,
        "observation": view,
        "reply": ["a2_1"],
        "outcomes": [
            {"id": "a2_1", "kind": "produce", "type": "HARV", "status": "admitted"}
        ],
    }


class TeacherTests(unittest.TestCase):
    def test_verification_uses_the_same_slot_and_fails_closed(self):
        events = []

        @contextmanager
        def slot(*, retry_s):
            events.append(("enter", retry_s))
            try:
                yield 0
            finally:
                events.append("exit")

        def run(*_args):
            events.append("run")
            return 2

        def verify(_out):
            events.append("verify")
            return False

        fake = {"sourceSha256": t.FIXED, "binarySha256": "00"}
        with (
            patch("builtins.print"),
            patch.object(t, "ROOT", MagicMock()),
            patch.object(t, "load", return_value=fake),
            patch.object(t, "digest", return_value="00"),
            patch.object(t.match_slots, "slot", slot),
            patch.object(t.arena, "_execute", run),
            patch.object(t.arena, "_results", return_value={"status": "finished"}),
            patch.object(t.arena, "verify_replay", verify),
            self.assertRaisesRegex(RuntimeError, "Verification failed"),
        ):
            t.collect()
        self.assertEqual(events, [("enter", 0.02), "run", "verify", "exit"])

    def test_public_production(self):
        row = step()
        row["observation"]["actions"][1]["internalId"] = 37
        row["observation"]["private"] = "omit"
        self.assertEqual(
            list(t.orders(row)),
            [
                {
                    "id": "a2_1",
                    "kind": "produce",
                    "type": "HARV",
                    "category": "vehicle",
                    "offeredTypes": ["HARV", "HTNK"],
                }
            ],
        )

    def test_unique_receipt(self):
        for field in ("outcomes", "reply"):
            row = step()
            row[field] *= 2
            self.assertEqual(list(t.orders(row)), [])
        for state in ("rejected", "unknown", "invalidated"):
            row = step()
            row["outcomes"][0]["status"] = state
            self.assertEqual(list(t.orders(row)), [])

    def test_unmatched_type_or_token(self):
        row = step()
        row["outcomes"][0]["type"] = "HTNK"
        self.assertEqual(list(t.orders(row)), [])
        row = step()
        row["reply"] = ["a2_2"]
        self.assertEqual(list(t.orders(row)), [])
        row = step()
        row["observation"]["actions"].append(row["observation"]["actions"][-1])
        with self.assertRaises(ValueError):
            list(t.orders(row))

    def test_public_target_only(self):
        row = step()
        row["observation"]["actions"][1] = {
            "id": "a2_1",
            "kind": "attack",
            "unit": "u1",
            "target": "e1",
        }
        row["outcomes"] = [{"id": "a2_1", "kind": "attack", "status": "admitted"}]
        self.assertEqual(next(iter(t.orders(row)))["target"], "e1")
        row["observation"]["enemies"] = []
        self.assertEqual(list(t.orders(row)), [])

    def test_request_bounds_and_capability(self):
        for token, valid in (
            ("r:2:march:u1:5:8", True),
            ("r:2:march:u9:5:8", False),
            ("r:2:march:u1:512:8", False),
            ("r:1:march:u1:5:8", False),
            ("r:2:attack_march:u1:5:8", False),
        ):
            row = step()
            row["reply"] = [token]
            row["outcomes"] = [
                {"id": token, "kind": token.split(":")[2], "status": "admitted"}
            ]
            self.assertEqual(bool(list(t.orders(row))), valid)

    def test_faults_and_clock(self):
        for change in (
            {"frame": 64},
            {"late": True},
            {"fault": "crashed"},
            {"incomplete": True},
        ):
            with self.assertRaises(ValueError):
                list(t.orders(dict(step(), **change)))

    def test_training_room(self):
        cfg = t.config(t.SEED)
        self.assertEqual(cfg["maxFrames"], 60000)
        self.assertEqual(t.config(t.SEED, 50000)["maxFrames"], 50000)
        for limit in (128, 55000, 50000.0):
            with self.assertRaises(ValueError):
                t.config(t.SEED, limit)
        self.assertEqual(
            cfg["lineup"],
            [
                {"bot": t.NAME, "side": 6, "waypoint": 0},
                {"bot": "native-brutal", "side": 0, "waypoint": 6},
            ],
        )
        self.assertTrue(cfg["shroud"])
        self.assertEqual(cfg["bots"][t.NAME]["kind"], "cpp")
        self.assertEqual(cfg["trace"], "own")
        with self.assertRaises(ValueError):
            t.config(600000000)

    def test_teacher_draw_is_bound_to_original_record(self):
        seed = t.SEED
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            stage = root / "teacher"
            stage.mkdir()
            (root / "match/engine").mkdir(parents=True)

            def write(name, data):
                (root / name).write_text(json.dumps(data), encoding="utf8")

            (stage / "bot.exe").write_bytes(b"test")
            sha = t.digest(stage / "bot.exe")
            write("teacher/build.json", dict(sourceSha256=t.FIXED, binarySha256=sha))
            bot = dict(kind="cpp", sourceSha256=t.FIXED, sha256=sha,
                       receiptSha256=t.digest(stage / "build.json"))
            room = dict(seed=seed, mapSha256="map", map="XMP32S8.MAP", seats=[
                dict(name=t.NAME, side=6, color=0, startWaypoint=0),
                dict(name="native-brutal", side=0, color=1, startWaypoint=6, nativeAi=True),
            ])
            raw = dict(seed=seed, status="timeout", reason="maxFrames reached", winner=None,
                       bots=dict(p1=t.NAME, p2="native-brutal"), waypoints=dict(p1=0, p2=6),
                       nativeBrutalVerified=True, ranked=False, timingMode="lockstep",
                       nativeAiProof=dict(nonPassiveHouses=2, human=False, difficulty="hard",
                                          commandDriven=False), traceFiles=[t.TRACE], stateHash="ab")
            verdict = dict(status="timeout", winners=[], mapSha256="map", rulesHash="r")
            with patch.object(t, "STAGE", stage):
                for limit in (50000, 60000):
                    cfg = t.config(seed, limit)
                    write("duel.json", cfg)
                    settings = dict(cfg, lineup=[dict(p, team=None) for p in cfg["lineup"]])
                    write("match/manifest.json", dict(settings=settings, bots={t.NAME: bot},
                          mapSha256="map", roundHashes={"1": {"rulesHash": "r"}}))
                    write("match/engine/round-1.json", dict(room, maxFrames=limit))
                    write("match/results.jsonl", dict(raw, gameTimeFrames=limit))
                    (root / "verify.log").write_text(
                        f"verified stock {json.dumps(verdict)}\n"
                        f"verified hashes={limit} final_tick={limit} hash=ab\n")
                    self.assertEqual(t.check_match(root, seed)[0]["gameTimeFrames"], limit)
                    write("match/engine/round-1.json", dict(room, maxFrames=110000 - limit))
                    with self.assertRaisesRegex(ValueError, "Invalid teacher provenance"):
                        t.check_match(root, seed)


if __name__ == "__main__":
    unittest.main()
