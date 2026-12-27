"""Unit tests for the read-only policy retention diagnostic. No matches."""

import json
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

import anchor_check as anchor


class Scores(unittest.TestCase):
    def setUp(self):
        self.a = torch.zeros(2,4,3,dtype=torch.double)
        self.b = self.a.clone()
        self.mask = torch.ones_like(self.a,dtype=torch.bool)
        self.active = torch.zeros(2,4,dtype=torch.bool)

    def compare(self):
        return anchor.drift(self.a,self.b,self.mask,self.active)

    def test_support_direction_weighting_and_inactive_changes(self):
        # An arbitrarily large logit for an unavailable command has no mass.
        self.mask[0,0,1] = False
        self.a[0,0,0] = math.log(4)
        self.b[0,0,2] = math.log(3)
        self.a[0,0,1] = self.b[0,0,1] = 4000
        self.b[1,3,1] = 4000  # no historical influence
        self.active[0,0] = self.active[:,1] = True
        report = self.compare()
        expected = .8*math.log(.8/.25) + .2*math.log(.2/.75)
        self.assertAlmostEqual(report["heads"]["economy"]["kl_nats"],expected)
        self.assertEqual(report["heads"]["economy"]["matches"],0)
        self.assertIsNone(report["heads"]["posture"]["agreement"])
        self.assertIsNone(report["heads"]["posture"]["kl_nats"])
        self.assertAlmostEqual(report["overall"]["kl_nats"],expected/3)
        self.assertAlmostEqual(report["overall"]["agreement"],2/3)
        self.assertEqual(report["active_decisions"],2)
        json.dumps(report,allow_nan=False)

    def test_reject_invalid_evidence(self):
        self.mask[1,3,:] = False
        with self.assertRaises(ValueError):
            self.compare()
        self.mask[1,3,0] = self.active[1,3] = True
        with self.assertRaises(ValueError):
            self.compare()
        self.active[1,3] = False
        self.b[1,3,2] = float("nan")
        with self.assertRaises(ValueError):
            self.compare()

    def test_full_history_including_inactive_steps_resets_between_games(self):
        class Probe(torch.nn.Module):
            def __init__(self, scale):
                super().__init__()
                self.scale = scale

            def forward(self, x, hidden=None):
                if hidden is not None or x.shape[0] != 1:
                    raise RuntimeError("Hidden state crossed a game boundary")
                values = x[:,:,0].cumsum(1)*self.scale
                return values[:,:,None,None].expand(-1,-1,4,3), None, None

        def game(seq):
            x = np.zeros((len(seq),anchor.learner.FEATURES),np.float32)
            x[:,0] = seq
            return dict(x=x, head_active=np.zeros((len(seq),4),bool))

        games = [game([2,3,90]), game([7])]
        self.assertEqual(anchor._predict(Probe(1),games)[:,0,0].tolist(),[2,5,95,7])
        self.assertEqual(anchor._predict(Probe(3),games)[:,0,0].tolist(),[6,15,285,21])
        games[0]["x"][2,0] = -20
        self.assertEqual(anchor._predict(Probe(1),games)[:,0,0].tolist(),[2,5,-15,7])
        games[0]["x"][1,1] = np.inf
        with self.assertRaises(ValueError):
            anchor._predict(Probe(1),games)


class Receipts(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = p = Path(temp.name)
        (p/"match").mkdir()
        self.row = dict(score=1, verified=True, status="finished", kind="brutal", map="ice",
                        seed=71, enemy="native-brutal", enemy_side=4, frames_played=16,
                        stateHash="0123456789abcdef", frame_limit=50000, head_counts=[1,0,1,0],
                        actor_steps=1)
        result = dict(seed=71, stateHash=self.row["stateHash"], winner="p1", status="finished",
                      timingMode="lockstep", gameTimeFrames=16, bots=dict(p1="Learner",p2="native-brutal"),
                      nativeBrutalVerified=True, nativeAiProof=dict(nonPassiveHouses=2, human=False,
                                                                    commandDriven=False, difficulty="hard"))
        (p/"match/results.jsonl").write_text(json.dumps(result))
        cfg = dict(map="XMP32S8.MAP", shroud=True, lineup=[{"side":6},{"side":4}], seed=71, maxFrames=50000)
        (p/"duel.json").write_text(json.dumps(cfg))
        stock = dict(mapSha256=anchor.difficulty_probe.ICE_HASH,rulesHash=anchor.difficulty_probe.RULES_HASH,
                     status="finished",winners=["p1"])
        (p/"verify.log").write_text("verified stock "+json.dumps(stock)+
                                    "\nverified hashes=17 final_tick=16 hash=0123456789abcdef\n")
        sample = np.zeros(4658,"<f4")
        sample[4640:4652] = 1
        (p/"steps.dat").write_bytes(b"RA2TRA01"+sample.tobytes())
        (p/"influence.csv").write_text("tick,frame,a0,a1,a2,a3,active\n0,0,0,0,0,0,5\n")
        self.row["telemetry"] = dict(steps=anchor.duel.digest(p/"steps.dat"),
                                     influence=anchor.duel.digest(p/"influence.csv"))
        (p/"result.json").write_text(json.dumps(self.row))

    def test_no_behavior_or_outcome_data_survives(self):
        episode = anchor._episode(self.folder,self.row)
        self.assertEqual(set(episode),{"x","mask","head_active"})
        self.assertTrue(episode["x"].flags.owndata)
        self.assertEqual(episode["head_active"].tolist(),[[True,False,True,False]])
        for key,value in [("verified",False),("score",.5),("enemy","Snapshot")]:
            with self.assertRaises(ValueError):
                anchor._episode(self.folder,dict(self.row,**{key:value}))

    def test_changed_trace_or_manifest_rejected(self):
        file = self.folder/"steps.dat"
        data = bytearray(file.read_bytes())
        data[-4:] = np.float32(1.5).tobytes()  # valid float, mismatched hash
        file.write_bytes(data)
        with self.assertRaises(ValueError):
            anchor._episode(self.folder,self.row)
        with self.assertRaises(ValueError):
            anchor._read(self.folder/"result.json","0"*64)

    def test_changed_proof_or_influence_rejected(self):
        file = self.folder/"influence.csv"
        original = file.read_bytes()
        file.write_bytes(original.replace(b",5",b",4"))
        with self.assertRaises(ValueError):
            anchor._episode(self.folder,self.row)
        file.write_bytes(original)
        (self.folder/"verify.log").write_text("")
        with self.assertRaises(ValueError):
            anchor._episode(self.folder,self.row)

    @patch.object(anchor,"WIDTH",256)
    def test_learner_and_export_agree_and_reject_tampering(self):
        binary = self.folder/"v0001.bin"
        pt = binary.with_suffix(".pt")
        model = anchor.learner.Policy()
        anchor.wide_policy.export_width(model,binary)
        torch.save(dict(format=anchor.wide_policy.HEADERS[256],model=model.state_dict()),pt)
        meta = dict(version=1,hidden=256,sha256=anchor.duel.digest(binary))
        state = dict(version=1,history=[meta],checkpoint_sha256=anchor.duel.digest(pt))
        (self.folder/"state.json").write_text(json.dumps(state))
        binary.with_suffix(".json").write_text(json.dumps(dict(metrics=meta)))
        with patch.object(anchor,"history",return_value=[anchor._episode(self.folder,self.row)]):
            report = anchor.compare(binary,pt)
        self.assertEqual(report["overall"],dict(count=2,matches=2,agreement=1.0,kl_nats=0))
        for file in (pt,binary):
            file.write_bytes(file.read_bytes()+b"x")
            with self.assertRaises(ValueError):
                anchor._network(file)


if __name__ == "__main__":
    unittest.main()
