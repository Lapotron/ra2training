"""Offline checks for the influence CSV, action binding and pilot verification."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

import arena
from duel import digest, read_steps
import league_check as check
import league_pilot as pilot
import prospect_lab as prospect


class CreditIntegration(unittest.TestCase):
    def setUp(self):
        self.folder = Path(self.enterContext(TemporaryDirectory())).resolve()
        self.trace = self.folder / "influence.csv"
        self.miner = self.folder / "miners.csv"
        self.miner.write_text("tick,frame\n0,0\n")
        self.header = "tick,frame,a0,a1,a2,a3,active"
        self.bits = [0, 1, 1, 1, 5, 5, 5, 13, 0, 2]
        data = np.zeros((2, 4658), dtype="<f4")
        data[1, 0] = 128/30000
        data[:, 4640:4652] = 1
        data[:, 4652:4656] = [[0, 1, 2, 1], [2, 0, 1, 0]]
        path = self.folder / "steps.dat"
        path.write_bytes(b"RA2TRA01" + data.tobytes())
        self.ep = read_steps(path, 1)
        self.rows = [[i, i*16, *self.ep["a"][i//8], bits] for i, bits in enumerate(self.bits)]
        self.save(self.rows)

    def save(self, rows):
        self.trace.write_text(self.header+"\n"+"".join(",".join(map(str, r))+"\n" for r in rows))

    def test_complete_and_partial_windows(self):
        for frames in (145, 153, 160):
            flags = pilot.read_influence(self.trace, self.ep, frames)
            self.assertEqual(flags.dtype, np.bool_)
            self.assertEqual(flags.tolist(), [[True, False, True, True], [False, True, False, False]])
        self.save(self.rows[:8])
        single = {key: val[:1] for key, val in self.ep.items()}
        self.assertEqual(pilot.read_influence(self.trace, single, 128).tolist(), [[True, False, True, True]])

    def test_tick_frame_action_and_mask_mismatches(self):
        for tick, column, bad in [(1, 0, 2), (2, 1, 256), (3, 2, 2), (8, 5, 2),
                                  (2, 6, 2), (3, 6, -1), (7, 6, 16), (4, 6, "3.0")]:
            with self.subTest(tick=tick, column=column, bad=bad):
                changed = [r.copy() for r in self.rows]
                changed[tick][column] = bad
                self.save(changed)
                with self.assertRaises(ValueError):
                    pilot.read_influence(self.trace, self.ep, 153)

    def test_changed_decision_history_or_length(self):
        for frames in (0, 127, 144, 161, 260):
            with self.assertRaises(ValueError):
                pilot.read_influence(self.trace, self.ep, frames)
        self.ep["x"][1, 0] = 130/30000
        with self.assertRaises(ValueError):
            pilot.read_influence(self.trace, self.ep, 153)
        self.ep["x"][1, 0] = 128/30000
        self.ep["mask"][1, 1] = [True, False, False]
        with self.assertRaises(ValueError):
            pilot.read_influence(self.trace, self.ep, 153)

    def test_flags_and_teacher_isolation(self):
        for kind in ("self", "script", "past", "easy", "medium", "brutal"):
            learner, other = pilot.credit_players(dict(kind=kind), self.folder, (dict(args=[]), dict(args=[])))
            self.assertEqual(other["args"], list(pilot.CONTROL_ARGS) if kind == "self" else [])
            self.assertEqual(learner["args"], ["--ore-policy", "--policy-control",
                "--miner-log", str(self.miner), "--influence", str(self.trace)])
            self.assertEqual(pilot.trace_digests(self.folder, learner["args"]),
                             dict(miners=digest(self.miner), influence=digest(self.trace)))
        self.assertEqual(pilot.trace_digests(self.folder, []), {})
        with self.assertRaises(ValueError):
            pilot.trace_digests(self.folder, ["--miner-log", str(self.trace)])

    def test_miner_only_and_trace_receipts(self):
        # External mirrored players put the learner in p2.
        f = self.folder
        g = dict(kind="self", map="ice", seed=440300010, swap=True)
        exe = f / "actor.exe"
        exe.write_bytes(b"not executed")
        (f / "match/engine").mkdir(parents=True)
        (f / "match/replays").mkdir()
        (f / "match/engine/round-1.json").write_text("{}")
        (f / "match/replays/round-1.json").write_text("{}")
        bots = {name: {"sha256": digest(exe)} for name in ("Learner", "Mirror")}
        (f / "match/manifest.json").write_text(json.dumps(dict(bots=bots)))
        state = "a"*16
        (f / "verify.log").write_text("verified hashes=154 final_tick=153 hash="+state)
        result = dict(score=1, stateHash=state, verified=True, frames_played=153)
        raw = dict(winner="p2", seed=g["seed"], gameTimeFrames=153, stateHash=state,
                   bots=dict(p1="Mirror", p2="Learner"), status="finished", timingMode="lockstep")
        (f / "match/results.jsonl").write_text(json.dumps(raw))
        for with_influence in (False, True):
            args = ["--miner-log", str(self.miner)]
            if with_influence:
                args += ["--influence", str(self.trace)]
            pair = (dict(bot="Learner", side=6, exe=exe, args=args), dict(bot="Mirror", side=6, exe=exe))
            cfg, _ = arena._config(*pair, "ice", g["seed"], True, 153)
            (f / "duel.json").write_text(json.dumps(cfg))
            with patch.object(arena, "run") as no_game:
                receipt = pilot.verify(f, g, pair, result, limit=153)
                self.assertEqual(receipt["miners"], digest(self.miner))
                self.assertEqual("influence" in receipt, with_influence)
                self.assertEqual(receipt, pilot.verify(f, g, pair, receipt, limit=153))
                path = self.trace if with_influence else self.miner
                path.write_text(path.read_text()+"\n")
                with self.assertRaisesRegex(ValueError, "Changed controller trace"):
                    pilot.verify(f, g, pair, receipt, limit=153)
                no_game.assert_not_called()


class PlannedLimits(unittest.TestCase):
    class StopBeforeMatch(Exception):
        pass

    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory())).resolve()
        self.actor = self.root / "frontier-io.exe"
        self.enterContext(patch.dict(arena.MAPS))
        self.launch = self.enterContext(patch.object(pilot.match_slots, "run", side_effect=self.StopBeforeMatch))
        for mod in (pilot, check, prospect):
            self.enterContext(patch.object(mod, "RUNS", self.root))
            self.enterContext(patch.object(mod, "model", side_effect=lambda n: self.root / f"v{n:04}.bin"))
            self.enterContext(patch.object(mod, "digest", return_value="test"))
        self.enterContext(patch.object(pilot.practice_league, "players", return_value=(
            dict(args=[]), dict(args=[]))))
        for mod in (check, prospect):
            self.enterContext(patch.object(mod, "player", side_effect=lambda *a, **kw: dict(args=[])))

    def test_frame_limit_selection(self):
        self.assertEqual(arena.FRAME_LIMIT, 50_000)
        self.assertEqual(pilot.plan_limit(None), 50_000)
        self.assertEqual(pilot.plan_limit({"games": []}), 60_000)
        self.assertEqual(pilot.plan_limit({"limit": 60_000}), 60_000)
        self.assertEqual(pilot.plan_limit({"limit": 50_000}), 50_000)
        for invalid in (None, "50000", 0, 50000.0, 50_001):
            with self.assertRaises(ValueError):
                pilot.plan_limit({"limit": invalid})

    def test_new_pilot_and_new_check_of_old_checkpoint(self):
        with self.assertRaises(self.StopBeforeMatch):
            pilot.run(self.actor, "pilot", workers=1, credit=True)
        folder = self.root / "league-pilot/pilot"
        plan = pilot.load(folder / "plan.json")
        self.assertEqual(plan.pop("limit"), 50_000)
        self.assertTrue(plan["credit"])
        self.assertTrue(all(g["seed"] // 1000 == 440300 for g in plan["games"]))
        self.assertEqual(self.launch.call_args.kwargs["frames"], 50_000)
        # Reconstruct a pre-limit plan. The brand-new check has its own cap.
        pilot.write(folder / "plan.json", plan)
        pilot.write(folder / "result.json", dict(files={
            name: "test" for name in ("plan.json", "candidate.bin", "candidate.pt")}))
        self.launch.reset_mock()
        with self.assertRaises(self.StopBeforeMatch):
            check.run("pilot", workers=1, credit=True)
        self.assertEqual(pilot.load(folder / "check/plan.json")["limit"], 50_000)
        self.assertEqual(self.launch.call_args.kwargs["frames"], 50_000)
        for request in self.launch.call_args_list:
            self.assertIn("--ore-policy", request.args[1]["args"])
            self.assertIn("--policy-control", request.args[1]["args"])
            self.assertNotIn("--influence", request.args[1]["args"])
        self.assertNotIn("limit", pilot.load(folder / "plan.json"))

    def test_prospect_complete_and_short_diagnostics(self):
        for label, full, frames in (("full", True, 50_000), ("opening", False, 12_288)):
            with self.assertRaises(self.StopBeforeMatch):
                prospect.run(self.actor, label, ["base"], workers=1, complete=full)
            plan = pilot.load(self.root / "prospect" / label / "plan.json")
            self.assertEqual(plan["limit"], frames)
            self.assertEqual(self.launch.call_args.kwargs["frames"], frames)


if __name__ == "__main__":
    unittest.main()
