"""Synthetic sealed recordings. No Arena, viewer or actor process is launched."""

from contextlib import ExitStack
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import arena
import benchmark
import field_replays as replay
import field_trials as trial
from duel import digest
import monitor


class TrialReplays(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        base = Path(stack.enter_context(TemporaryDirectory())).resolve()
        stack.enter_context(patch.multiple(arena, RUNTIME=base / "runtime", HOST=base / "arena.exe",
                                           RUNNER=base / "runner.exe"))
        stack.enter_context(patch.multiple(trial, ROOT=base / "trials", MODEL=base / "v0024.bin",
                                           BOOK=base / "v0024.book"))
        self.root = trial.ROOT / "practice-0-squad"
        self.key = "practice-0-squad_830000000-0"
        self.folder = self.root / "830000000-0"
        self.actor = arena.RUNTIME / "campaign-io/1111111111/frontier-io.exe"
        self.plan = dict(panel="practice", event=0, games=trial.schedule(0, "practice"),
                         actor=str(self.actor), book=str(trial.BOOK))
        for p in replay._inputs(self.plan):
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(b"placeholder")
        self.plan["files"] = {str(p): digest(p) for p in replay._inputs(self.plan)}
        self.folder.mkdir(parents=True)
        (self.root / "plan.json").write_text(json.dumps(self.plan))
        for name in replay.ARTIFACTS:
            path = self.folder / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"placeholder")
        game = self.plan["games"][0]
        cfg, _ = arena._config(*trial.setup(game, self.folder, self.actor, trial.BOOK),
                               game["map"], game["seed"], game["swap"], 60000)
        self.save("duel.json", cfg)
        self.save("match/engine/round-1.json", dict(maxFrames=60000))
        self.save("match/results.jsonl", dict(seed=game["seed"], status="finished", timingMode="lockstep",
                  winner="p2", nativeBrutalVerified=True, stateHash="abcdef0123456789", gameTimeFrames=160,
                  bots=dict(p1="Iraq", p2="native-brutal"), seenUnitTypes=[["APOC"], ["V3"]],
                  seenBuildingTypes=[["NATECH"], []]))
        self.save("match/manifest.json", dict(bots={"Iraq": {"sha256": digest(self.actor)}},
                  mapSha256="map", roundHashes={"1": {"rulesHash": "rules"}}))
        verdict = dict(status="finished", winners=["p2"], rulesHash="rules", mapSha256="map")
        (self.folder / "verify.log").write_text("verified stock " + json.dumps(verdict)
            + "\nverified hashes=161 final_tick=160 hash=abcdef0123456789\n")
        self.row = dict(verified=True, score=0., frames=160, stateHash="abcdef0123456789",
                        trajectory=digest(self.folder / "steps.dat"), choice="placeholder",
                        evidence=benchmark._evidence(self.folder), game=game)
        self.save("receipt.json", self.row)

    def save(self, name, obj):
        (self.folder / name).write_text(json.dumps(obj))

    def test_verified_only_and_change_after_listing(self):
        rows = replay.games(monitor.own_tech)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["id"], self.key)
        self.assertEqual(rows[0]["frame_limit"], 60000)
        self.assertEqual(rows[0]["tech"], ["NATECH", "APOC"])
        self.assertNotIn(str(trial.ROOT), json.dumps(rows))
        self.assertEqual(replay.recorded(self.key), self.folder)
        (self.folder / replay.REPLAY).write_bytes(b"tampered replay")
        self.assertEqual(replay.games(monitor.own_tech), [])
        with self.assertRaises(ValueError):
            replay.recorded(self.key)

    def test_new_limit_draw(self):
        (self.root / "plan.json").write_text(json.dumps(dict(self.plan, limit=50000)))
        self.save("duel.json", dict(trial.load(self.folder / "duel.json"), maxFrames=50000))
        self.save("match/engine/round-1.json", dict(maxFrames=50000))
        raw = dict(trial.load(self.folder / "match/results.jsonl"), status="timeout", winner=None,
                   reason="maxFrames reached", gameTimeFrames=50000)
        self.save("match/results.jsonl", raw)
        verdict = dict(status="timeout", winners=[], rulesHash="rules", mapSha256="map")
        (self.folder / "verify.log").write_text("verified stock " + json.dumps(verdict)
            + "\nverified hashes=50000 final_tick=50000 hash=abcdef0123456789\n")
        self.save("receipt.json", dict(self.row, score=.5, frames=50000, evidence=benchmark._evidence(self.folder)))
        self.assertEqual(replay.recorded(self.key), self.folder)
        row, = replay.games(monitor.own_tech)
        self.assertEqual((row["frame_limit"], row["score"]), (50000, .5))

    def test_bad_keys_unverified_and_unsafe_actor(self):
        for bad in ("../" + self.key, self.key + "/../", "practice-0-squad_830000099-1",
                    "practice-0-squad/830000000-0", self.key + ".exe"):
            with self.assertRaises(ValueError):
                replay.recorded(bad)
        self.save("receipt.json", dict(self.row, verified=False))
        with self.assertRaises(ValueError):
            replay.recorded(self.key)
        self.save("receipt.json", self.row)
        (self.root / "plan.json").write_text(json.dumps(dict(self.plan, actor="../other.exe")))
        with self.assertRaises(ValueError):
            replay.recorded(self.key)

    def test_no_status_scan(self):
        with patch.object(monitor, "RUNS", trial.ROOT), patch.object(replay, "games") as fetch:
            monitor.snapshot()
            fetch.assert_not_called()
