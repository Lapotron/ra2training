"""Isolated diagnostics with a mocked viewer. No games, viewer or HTTP server."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import threading
import unittest
from unittest.mock import Mock, patch
import json

import arena
from duel import digest, write
import formation_replays as registry
import formation_trial as trial
import monitor


class FormationReplays(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        base = Path(temp.name).resolve()
        self.enterContext(patch.multiple(arena, RUNTIME=base/"runtime", HOST=base/"host.exe", RUNNER=base/"run.exe"))
        self.enterContext(patch.object(trial, "ROOT", base/"runs/squad-guard"))
        self.enterContext(patch.object(monitor, "RUNS", base/"runs"))
        self.key = "0123456789_611781_combined"
        self.root = trial.ROOT/"0123456789"
        self.folder = f = self.root/"611781-combined"
        actor = arena.RUNTIME/"campaign-io/aabbccddee/frontier-io.exe"
        files = (actor, arena.HOST, arena.RUNNER, arena.RUNNER.with_suffix(".dll"), arena.RUNTIME/"archives.json")
        for path in files:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"fixture")
        for name in registry.ARTIFACTS:
            path = f/name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"fixture")
        info = dict(seed=611781, version=79, index=17, opening=digest(f/"choice.txt"))
        g = dict(enemy_side=9, swap=True, seed=611781)
        src, model = base/"source", base/"model.bin"
        model.write_bytes(b"fixture")
        self.enterContext(patch.object(trial, "fixture", return_value=(g,model,src,info)))
        plan = dict(actor=str(actor), cases=[info], modes={"combined":trial.FLAGS["combined"]},
                    files={str(p):digest(p) for p in files}, limit=50000)
        write(self.root/"plan.json",plan)
        learner, enemy = trial.original.setup(g, model, src, f, actor)
        learner["args"].extend(["--squad-log", str(f/"tanks.csv"), *trial.FLAGS["combined"]])
        cfg,_ = arena._config(learner, enemy, "ice", 611781, True, 50000)
        write(f/"duel.json", cfg)
        write(f/registry.tr.CONFIG, dict(seed=611781, map=cfg["map"], maxFrames=50000, mapSha256="map",
              seats=[dict(side=6,startWaypoint=6),dict(side=9,startWaypoint=0,nativeAi=True)]))
        write(f/registry.tr.MANIFEST, dict(bots={"Learner":{"sha256":digest(actor)}},mapSha256="map",
                                              roundHashes={"1":{"rulesHash":"rule"}}))
        write(f/registry.tr.RESULT, dict(seed=611781, bots=dict(p1="Learner",p2="native-brutal"),
              nativeBrutalVerified=True, timingMode="lockstep", stateHash="1234567890abcdef",
              nativeAiProof=dict(nonPassiveHouses=2,human=False,commandDriven=False,difficulty="hard"),
              winner="p2", status="finished", gameTimeFrames=160, seenBuildingTypes=[["NATECH"],[]],
              seenUnitTypes=[["APOC"],["V3"]]))
        proof = dict(status="finished",winners=["p2"],mapSha256="map",rulesHash="rule")
        (f/"verify.log").write_text("verified stock "+json.dumps(proof)+
                                    "\nverified hashes=161 final_tick=160 hash=1234567890abcdef\n")
        self.row = dict(seed=611781, mode="combined", verified=True, side=9, swap=True, score=0, frames=160,
                        hash="1234567890abcdef", plan=digest(self.root/"plan.json"),
                        trajectory=digest(f/"steps.dat"), tanks=digest(f/"tanks.csv"),
                        evidence=registry.tr.benchmark._evidence(f))
        write(f/"receipt.json", self.row)

    def test_verified_route_only(self):
        row, = registry.games(monitor.own_tech)
        self.assertEqual((row["id"],row["panel"],row["tech"]), (self.key,"squad",["NATECH","APOC"]))
        self.assertNotIn(str(self.root),json.dumps(row))
        self.assertEqual(monitor._unit_receipt("squad-guard",self.key)[0], self.folder)
        server = SimpleNamespace(server_port=9, viewer=None, viewer_lock=threading.Lock())
        req = SimpleNamespace(headers={"Host":"localhost:9","Origin":"http://localhost:9","X-SuperAI":"watch"},
                              path="/watch/squad-guard/"+self.key, server=server,
                              send_error=Mock(), send_response=Mock(), end_headers=Mock())
        with patch("replay_viewer.watch",return_value=None) as watch:
            monitor.Handler.do_POST(req)
            req.send_response.assert_called_once_with(204)
            watch.assert_called_once_with(self.folder)
            (self.folder/registry.tr.REPLAY).write_bytes(b"changed replay")
            monitor.Handler.do_POST(req)
            req.send_error.assert_called_once_with(422)
            watch.assert_called_once()
        self.assertEqual(registry.games(monitor.own_tech), [])

    def test_invalid_selection_and_evidence(self):
        for key in (self.key+"/..","../"+self.key,self.key.replace("combined","unknown")):
            with self.assertRaises(ValueError):
                registry.recorded(key)
        for changes in (dict(verified=False),dict(plan="edited"),dict(seed=611780),dict(tanks="edited")):
            write(self.folder/"receipt.json",dict(self.row,**changes))
            with self.assertRaises(ValueError):
                registry.recorded(self.key)
        write(self.folder/"receipt.json",self.row)
        write(self.root/"results.json",dict(rows=[],plan=self.row["plan"]))
        with self.assertRaises(ValueError):
            registry.recorded(self.key)
        write(self.root/"plan.json",dict(actor="../untrusted.exe"))
        with self.assertRaises(ValueError):
            registry.recorded(self.key)


if __name__ == "__main__":
    unittest.main()
