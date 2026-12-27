"""Synthetic campaign fixtures. No games, match slots or verifier processes."""

from contextlib import nullcontext
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import training_replays as tr


def save(path, data):
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_text(json.dumps(data, separators=(",", ":")), encoding="utf-8")


class TrainingReplays(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.key = "0064-29-efe8da"
        self.folder = f = self.root / "games" / self.key
        self.model = self.root / "v0063.bin"
        self.model.write_bytes(b"frozen")
        self.path = self.root / "v0064.json"
        self.row = dict(status="finished", score=1, frames_played=100, enemy="native-brutal",
                        enemy_side=0, kind="brutal", seed=611163, swap=True, map="ice",
                        stateHash="0123456789abcdef", policy=tr.benchmark._sha(self.model),
                        verified=False, out=str(f))
        self.metrics = dict(version=64, episodes=1, stage="ppo", sha256="1" * 64)
        save(self.root / "state.json", dict(version=64, history=[self.metrics]))
        self.commit()
        starts = dict(p1=6, p2=0)
        save(f / tr.RESULT, dict(seed=611163, winner="p1", stateHash=self.row["stateHash"],
             bots=dict(p1="Learner", p2="native-brutal"), waypoints=starts, gameTimeFrames=100,
             timingMode="lockstep", status="finished", nativeBrutalVerified=True,
             nativeAiProof=dict(nonPassiveHouses=2, human=False, commandDriven=False, difficulty="hard")))
        save(f / tr.CONFIG, dict(seed=611163, map="XMP32S8.MAP", maxFrames=60000, mapSha256="3" * 64, seats=[
            dict(name="Learner", side=6, startWaypoint=6),
            dict(name="native-brutal", side=0, startWaypoint=0, nativeAi=True)]))
        save(f / tr.MANIFEST, dict(mapSha256="3" * 64, roundHashes={"1": {"rulesHash": "000000000000000d"}}))
        save(f / "duel.json", dict(seed=611163, map="XMP32S8.MAP", maxFrames=60000, bots=dict(Learner=dict(
            args=["--model", str(self.model), "--rollout", str(f / "steps.dat")]))))
        self.replay = dict(header=dict(seed=611163, map_name="XMP32S8.MAP", rules_hash=13),
                           startup=dict(map_sha256="3" * 64), ticks=[],
                           ending=dict(state_hash=int(self.row["stateHash"], 16)))
        save(f / tr.REPLAY, self.replay)
        (f / "steps.dat").write_bytes(b"RA2TRA01" + bytes(4658 * 4))
        self.log = "verified stock " + json.dumps(dict(
            status="finished", winners=["p1"], rulesHash="000000000000000d", mapSha256="3" * 64
        )) + "\nverified hashes=101 final_tick=100 hash=0123456789abcdef\n"
        self.slot = self.enterContext(patch.object(tr.match_slots, "slot", return_value=nullcontext()))
        self.verify = self.enterContext(patch.object(tr.arena, "verify_replay", side_effect=self.stock))

    def stock(self, attempt, timeout):
        self.assertNotEqual(attempt, self.folder)
        for name in (tr.CONFIG, tr.MANIFEST, tr.RESULT, tr.REPLAY):
            self.assertEqual((attempt / name).read_bytes(), (self.folder / name).read_bytes())
        (attempt / "verify.log").write_text(self.log, encoding="utf-8")
        return True

    def commit(self):
        save(self.path, dict(metrics=self.metrics, games=[dict(self.row, army_progress=.25)]))
        save(self.folder / "result.json", self.row)

    def test_read_only_listing(self):
        save(self.root / "v0065.json", dict(metrics=dict(version=65), games=[]))
        data = tr.games(self.root, 0)
        self.assertEqual((64, 64, [64], 0), tuple(data[k] for k in ("round", "latest", "versions", "missing")))
        row, = data["rows"]
        self.assertEqual(row, dict(source="training", id=self.key, version=63, round=64, map="ice",
            score=1, frames_played=100, enemy="brutal-america", seed=611163, swap=True, waypoint=6,
            recorded_at=(self.folder / tr.REPLAY).stat().st_mtime_ns / 1e9, verified=False, frame_limit=60000))
        row["verified"] = True
        self.assertFalse(tr.games(self.root, 64)["rows"][0]["verified"])
        with self.assertRaises(ValueError):
            tr.recorded(self.root, self.key)
        with self.assertRaises(ValueError):
            tr.games(self.root, 65)
        for n in (-1, True, 1.2, "64"):
            with self.assertRaises(ValueError):
                tr.games(self.root, n)
        self.verify.assert_not_called()
        self.slot.assert_not_called()
        self.assertFalse((self.folder / tr.PROOF).exists())

    def test_current_and_legacy_draws(self):
        for limit in (50000, 60000):
            with self.subTest(limit=limit):
                for name in ("duel.json", tr.CONFIG):
                    path = self.folder / name
                    save(path, dict(tr._read(path), maxFrames=limit))
                raw = dict(tr._read(self.folder / tr.RESULT), status="timeout", winner=None,
                           reason="maxFrames reached", gameTimeFrames=limit)
                save(self.folder / tr.RESULT, raw)
                self.row.update(status="timeout", score=.5, frames_played=limit)
                self.commit()
                log = self.log.replace('"finished"', '"timeout"').replace('["p1"]', '[]')
                log = log.replace("hashes=101 final_tick=100", f"hashes={limit} final_tick={limit}")
                (self.folder / "verify.log").write_text(log, encoding="utf-8")
                row, = tr.games(self.root, 64)["rows"]
                self.assertEqual((.5, limit, True), (row["score"], row["frame_limit"], row["verified"]))
                self.assertEqual(tr.recorded(self.root, self.key)[0], self.folder)
        self.verify.assert_not_called()

    def test_mismatched_or_premature_timeout(self):
        raw = dict(status="timeout", winner=None, reason="maxFrames reached", gameTimeFrames=50000)
        for configured, actual, update in (
            (60000, 50000, {}), (60000, 60000, {}), (50000, 50000, dict(gameTimeFrames=50001)),
            (50000, 50000, dict(winner="p2")), (50000, 50000, dict(reason="other")),
            (51000, 51000, dict(gameTimeFrames=51000)),
        ):
            with self.assertRaises(ValueError):
                tr.recorded_limit(dict(maxFrames=configured), dict(maxFrames=actual), dict(raw, **update))

    def test_seal_once(self):
        before = {p: p.read_bytes() for p in (self.path, self.folder / "result.json", self.root / "state.json")}
        folder, proof = tr.recorded(self.root, self.key, verify=True)
        self.assertEqual(folder, self.folder)
        self.assertTrue(proof["verified"])
        self.assertEqual(proof["evidence"], tr.benchmark._evidence(folder))
        self.assertEqual(proof["trajectory"], tr.benchmark._sha(folder / "steps.dat"))
        self.assertEqual(proof["seed"], self.row["seed"])
        self.assertEqual(proof["stateHash"], self.row["stateHash"])
        self.assertEqual(tr.recorded(self.root, self.key, verify=True), (folder, proof))
        self.assertTrue(tr.games(self.root, 64)["rows"][0]["verified"])
        self.assertEqual(tr.recorded(self.root, self.key), (folder, proof))
        self.verify.assert_called_once()
        self.slot.assert_called_once()
        for p, contents in before.items():
            self.assertEqual(contents, p.read_bytes())
        (folder / "steps.dat").write_bytes(b"edited")
        with self.assertRaises(ValueError):
            tr.recorded(self.root, self.key, verify=True)
        self.assertEqual(tr.games(self.root, 64)["missing"], 1)
        self.verify.assert_called_once()

    def test_preverified(self):
        self.row["verified"] = True
        self.commit()
        (self.folder / "verify.log").write_text(self.log, encoding="utf-8")
        self.assertTrue(tr.games(self.root, 64)["rows"][0]["verified"])
        _, proof = tr.recorded(self.root, self.key)
        self.assertFalse((self.folder / tr.PROOF).exists())
        save(self.root / "highlights/611163.json", dict(proof, trajectory="changed"))
        with self.assertRaises(ValueError):
            tr.recorded(self.root, self.key, verify=True)
        self.verify.assert_not_called()

    def test_failed_or_existing_verification(self):
        self.verify.side_effect = lambda *args, **kwargs: False
        with self.assertRaises(ValueError):
            tr.recorded(self.root, self.key, verify=True)
        log = self.folder / "verify.log"
        self.assertFalse(log.exists())
        self.assertFalse((self.folder / tr.PROOF).exists())
        log.write_bytes(b"prior failed verification\n")
        with self.assertRaises(ValueError):
            tr.recorded(self.root, self.key, verify=True)
        self.assertEqual(log.read_bytes(), b"prior failed verification\n")
        self.verify.assert_called_once()

    def test_mismatch(self):
        tr.games(self.root, 64)
        save(self.folder / tr.REPLAY, dict(self.replay, ending={"state_hash": 1}))
        self.assertEqual(tr.games(self.root, 64)["missing"], 1)
        with self.assertRaises(ValueError):
            tr.recorded(self.root, self.key, verify=True)
        save(self.folder / tr.REPLAY, self.replay)
        save(self.folder / "result.json", dict(self.row, score=0))
        self.assertEqual(tr.games(self.root, 64)["missing"], 1)
        self.commit()
        self.model.write_bytes(b"wrong checkpoint")
        self.assertEqual(tr.games(self.root, 64)["missing"], 1)
        self.verify.assert_not_called()

    def test_path_and_membership(self):
        for key in ("../" + self.key, "0064-42-deadbe", "0063-29-efe8da", self.key + "/..", "0000-00-aaaaaa"):
            with self.assertRaises(ValueError):
                tr.recorded(self.root, key, verify=True)
        self.row["out"] = str(self.root / "orphan" / self.key)
        self.commit()
        self.assertEqual(tr.games(self.root, 64)["missing"], 1)
        with self.assertRaises(ValueError):
            tr.recorded(self.root, self.key, verify=True)
        self.verify.assert_not_called()


if __name__ == "__main__":
    unittest.main()
