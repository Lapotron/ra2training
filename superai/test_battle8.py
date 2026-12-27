"""The battle run must preserve verified controller credit and replay separation."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch

import battle8
from duel import digest
import learner
import monitor
from test_head_credit import episode


class BattleTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory())).resolve()
        self.actor = self.root/"actor.exe"
        self.actor.write_bytes(b"offline fixture")
        (self.root/"field.json").write_text(json.dumps(dict(
            flags=["/DEXPERIMENTAL_GRU=1536"], hashes=[dict(Path=str(self.actor),Hash=digest(self.actor))])))
        self.source = self.root/"v0003.bin"
        self.source.write_bytes(b"source")
        self.source.with_suffix(".pt").write_bytes(b"checkpoint")
        self.source.with_suffix(".book").write_bytes(b"RA2OPEN2 38 A B C D E F\n")
        self.fixed = battle8.BattleIce(self.actor,self.source)
        self.seat = dict(args=["--sample","--seed","123"])
        self.fixed.prepare(self.seat,self.root/"sample.book",123)

    def test_prepare_preserves_seed_isolation_and_native_settings(self):
        args = self.seat["args"]
        self.assertTrue(self.seat["verify_outcomes"])
        self.assertIs(self.seat["record_episode"],battle8.attach_trace)
        self.assertEqual(int(args[args.index("--seed")+1]),123 ^ 0x39A40DB3)
        for flag in battle8.FLAGS:
            self.assertEqual(args.count(flag),1)
        self.assertNotIn("--opening-student",args)
        for flag,name in battle8.LOGS:
            self.assertEqual(Path(args[args.index(flag)+1]),self.root/name)
        with patch.object(battle8,"PARENT",self.source):
            settings=self.fixed.settings()
        self.assertEqual(settings["source_version"],3)
        self.assertEqual(settings["source_run"],"ice-8m")
        self.assertEqual(settings["battle_actor"],str(self.actor))
        self.assertEqual(settings["controller"],battle8.BattleIce.credit)

    def test_record_evidence_and_reject_bad_trace_or_result(self):
        row=dict(kind="brutal",enemy="native-brutal",map="ice",seed=123,score=0,
                 frames_played=16,stateHash="1234567890abcdef",verified=False)
        raw=dict(nativeAiProof=dict(nonPassiveHouses=2,human=False,commandDriven=False,difficulty="hard"),
                 nativeBrutalVerified=True,timingMode="lockstep",status="finished",winner="p2",
                 stateHash=row["stateHash"],gameTimeFrames=16,seed=123,
                 bots={"p1":"Learner","p2":"native-brutal"})
        cfg=dict(shroud=True,map="XMP32S8.MAP",maxFrames=50000,bots={"Learner":dict(args=self.seat["args"])})
        (self.root/"duel.json").write_text(json.dumps(cfg))
        for name in ("distress.csv","cash.csv","squad.csv","steps.dat"):
            (self.root/name).write_bytes(b"fixture")
        trace=self.root/"influence.csv"
        valid="tick,frame,a0,a1,a2,a3,active\n0,0,0,1,0,2,10\n"
        trace.write_text(valid)
        ep=dict(a=np.array([[0,1,0,2]]),mask=np.ones((1,4,3),bool),x=np.zeros((1,1)))
        with patch.object(battle8.arena,"_results",return_value=raw):
            battle8.attach_trace(self.root,row,ep)
            self.assertEqual(row["head_counts"],[0,1,0,1])
            self.assertEqual(row["actor_steps"],1)
            self.assertEqual(row["telemetry"]["influence"],digest(trace))
            self.assertEqual(ep["head_active"].tolist(),[[False,True,False,True]])
            with self.assertRaises(ValueError):
                battle8.attach_trace(self.root,dict(row,seed=124),ep)
            trace.write_text(valid.replace(",2,10",",1,10"))
            with self.assertRaises(ValueError):
                battle8.attach_trace(self.root,row,ep)

    def test_fit_keeps_composition_and_checks_all_four_actions(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        self.addCleanup(torch.set_rng_state, torch.get_rng_state())
        net=learner.Learner("cpu")
        ep=episode(net,8)
        ep["head_active"][:]=False
        ep["head_active"][1:5,1]=True
        ep["policy_active"]=ep["head_active"].any(1)
        old=net.model.out.weight.detach()[3:6].clone()
        fake=ep["logp"].copy()
        fake[-1]+=1
        with self.assertRaisesRegex(RuntimeError,"Behavior policy"):
            self.fixed.fit(net,[dict(ep,logp=fake)])
        self.assertEqual(net.updates,0)
        result=self.fixed.fit(net,[ep])
        self.assertEqual(result["head_counts"],[0,4,0,0])
        self.assertEqual(result["influence_fraction"],.5)
        self.assertFalse(torch.equal(old,net.model.out.weight[3:6]))
        with self.assertRaises(ValueError):
            self.fixed.fit(net,[dict(ep,policy_active=np.ones(8))])

    def test_monitor_distinguishes_collections(self):
        for name in ("ice-8m","ice-battle"):
            path=self.root/name
            path.mkdir()
            (path/"state.json").write_text(json.dumps(dict(
                version=0,history=[],settings=dict(hidden=1536,parameters=7847173))))
        with patch.object(monitor,"RUNS",self.root):
            self.assertEqual(monitor.training_root("training-battle"),self.root/"ice-battle")
            self.assertEqual(monitor.training_root("training-8m"),self.root/"ice-8m")
            self.assertTrue(monitor.progress(self.root/"ice-battle")["wide"])
            self.assertEqual(monitor.training_page("training-battle",0)["rows"],[])


if __name__=="__main__":
    unittest.main()
