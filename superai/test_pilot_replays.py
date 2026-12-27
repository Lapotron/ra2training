"""Synthetic stock trial receipts. No game, HTTP server or viewer is launched."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import arena
from duel import digest, player, write
import monitor
import pilot_replays as reg
import training_replays as tr


class PilotReplays(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.base = p = Path(temp.name).resolve()
        self.enterContext(patch.multiple(arena, RUNTIME=p/"runtime",HOST=p/"host.exe",RUNNER=p/"run.exe"))
        self.enterContext(patch.object(reg,"RUNS",p/"runs"))
        self.enterContext(patch.object(monitor,"RUNS",p/"runs"))
        self.parent = reg.RUNS/"campaign/v0087.bin"
        self.model(self.parent)
        self.pins = [self.parent.with_suffix(".book"),arena.HOST,arena.RUNNER,
                     arena.RUNNER.with_suffix(".dll"),arena.RUNTIME/"archives.json"]
        for path in self.pins:
            self.put(path)
        self.game = dict(seed=461300000,kind="brutal",map="ice",side=6,swap=True)

    @staticmethod
    def put(path):
        path.parent.mkdir(parents=True,exist_ok=True)
        path.write_bytes(b"fixture")
        return path

    def model(self,path,width=256):
        magic,params=reg.WIDTHS[width]
        path.parent.mkdir(parents=True,exist_ok=True)
        with path.open("wb") as f:
            f.write(magic)
            f.truncate(8+4*params)
        return path

    def actor(self,n):
        return self.put(arena.RUNTIME/"campaign-io"/f"{n:010x}"/"frontier-io.exe")

    def setup_run(self,wide=False):
        root=reg.RUNS/"economy/123456789a"
        files=list(self.pins)
        flags=reg.COMMON+["--miner-guard"]
        if wide:
            source=reg.RUNS/"capacity/0123456789"
            root=source/"matches/123456789a"
            trials=[]
            self.actors,self.models,self.flags={},{},{}
            for n,w in enumerate(reg.WIDTHS):
                m=f"w{w}"
                self.flags[m]=flags+["--economy-policy"]
                model=self.models[m]=self.model(source/(m+".bin"),w)
                self.actors[m]=self.actor(n)
                files.extend([model,self.actors[m]])
                trials.append(dict(seed=3101,width=w,parameters=reg.WIDTHS[w][1],binary=digest(model),
                                   checkpoint=digest(self.put(model.with_suffix(".pt")))))
            metrics=source/"metrics.json"
            write(metrics,dict(widths=list(reg.WIDTHS),trials=trials,parent=digest(self.parent),match_seed=3101))
            files.append(metrics)
            plan=dict(greedy=True,actors={m:str(p) for m,p in self.actors.items()},match_seed=3101)
            self.event="capacity-0123456789-123456789a"
        else:
            self.flags=dict(base=flags,expert=flags+["--economy-expert"],student=flags+["--economy-policy"])
            student=self.model(reg.RUNS/"economy/123456789b/imitation/candidate.bin")
            actor=self.actor(0)
            self.actors=dict.fromkeys(self.flags,actor)
            self.models=dict(base=self.parent,expert=self.parent,student=student)
            files.extend([actor,self.parent,self.put(self.parent.with_suffix(".pt")),student])
            plan=dict(actor=str(actor))
            self.event="economy-123456789a"
        self.root=root
        root.mkdir(parents=True,exist_ok=True)
        self.plan=dict(plan,version=87,fixtures=[self.game],seeds=[self.game["seed"]],modes=self.flags,
                       limit=50000,files={str(f):digest(f) for f in files})
        write(root/"plan.json",self.plan)

    def fixture(self,mode):
        wide=mode.startswith("w")
        seed=self.game["seed"]
        f=self.root/f"{seed}-{mode}"
        for name in reg.FILES:
            self.put(f/name)
        actor=self.actors[mode]
        bot=player(self.models[mode],6,name="Learner",seed=None if wide else seed,rollout=f/"steps.dat")
        bot["exe"]=actor
        bot["args"]+=["--book",str(self.pins[0]),"--short-game",str(f/"sales.txt")]
        if not wide:
            bot["args"]+=["--cash-log",str(self.put(f/"cash.csv"))]
        bot["args"]+=self.flags[mode]
        if not wide:
            bot["args"]+=["--distress-log",str(self.put(f/"distress.csv"))]
        cfg,_=arena._config(bot,player("native-brutal",6),"ice",seed,True,50000)
        write(f/"duel.json",cfg)
        write(f/tr.CONFIG,dict(seed=seed,map=cfg["map"],maxFrames=50000,mapSha256="map",
                               seats=[dict(side=6,startWaypoint=6),dict(side=6,startWaypoint=0,nativeAi=True)]))
        write(f/tr.MANIFEST,dict(bots={"Learner":{"sha256":digest(actor)}},mapSha256="map",
                                 roundHashes={"1":{"rulesHash":"rule"}}))
        state="1234567890abcdef"
        write(f/tr.RESULT,dict(seed=seed,bots=dict(p1="Learner",p2="native-brutal"),nativeBrutalVerified=True,
              timingMode="lockstep",stateHash=state,
              nativeAiProof=dict(nonPassiveHouses=2,human=False,commandDriven=False,difficulty="hard"),
              winner="p2",status="finished",gameTimeFrames=160,seenBuildingTypes=[["NATECH"],[]],
              seenUnitTypes=[["APOC"],["V3"]]))
        proof=dict(status="finished",winners=["p2"],mapSha256="map",rulesHash="rule")
        (f/"verify.log").write_text("verified stock "+json.dumps(proof)+
                                    "\nverified hashes=161 final_tick=160 hash="+state+"\n")
        receipt=dict(mode=mode,seed=seed,side=6,swap=True,score=0,frames=160,hash=state,verified=True,
                     trajectory=digest(f/"steps.dat"),plan=digest(self.root/"plan.json"),
                     evidence=tr.benchmark._evidence(f))
        if not wide:
            receipt.update(cash=digest(f/"cash.csv"),distress=digest(f/"distress.csv"))
        write(f/"receipt.json",receipt)
        return f,receipt

    def test_matched_budget_roles_and_receipts(self):
        self.setup_run()
        fixtures=[self.fixture(m) for m in self.flags]
        write(self.root/"results.json",dict(plan=digest(self.root/"plan.json"),rows=[r for _,r in fixtures]))
        rows=reg.games(monitor.own_tech)
        self.assertEqual({r["role"] for r in rows},{"economy-base","economy-expert","economy-student"})
        self.assertNotIn(str(self.root),json.dumps(rows))
        for r in rows:
            self.assertEqual((r["params"],r["tech"]),(327173,["NATECH","APOC"]))
            self.assertEqual(monitor._unit_receipt(r["source"],r["id"])[0].name,"461300000-"+r["mode"])
        f,receipt=fixtures[-1]
        key=self.event+"_461300000_student"
        for changes in (dict(verified=False),dict(plan="changed"),dict(mode="base"),dict(score=1)):
            write(f/"receipt.json",dict(receipt,**changes))
            with self.assertRaises(ValueError):
                reg.recorded(key)
        write(f/"receipt.json",receipt)
        (f/"distress.csv").write_text("edited")
        self.assertEqual(len(reg.games(monitor.own_tech)),2)
        write(self.root/"results.json",dict(rows=[],plan=receipt["plan"]))
        self.assertEqual(reg.games(monitor.own_tech),[])

    def test_width_viewer_revalidates_and_never_runs_actor(self):
        self.setup_run(True)
        f,_=self.fixture("w1536")
        r,=reg.games(monitor.own_tech)
        self.assertEqual((r["params"],r["width"],r["panel"]),(7847173,1536,"capacity"))
        req=SimpleNamespace(headers={"Host":"localhost:9","Origin":"http://localhost:9","X-SuperAI":"watch"},
                            path="/watch/pilot-trials/"+r["id"],
                            server=SimpleNamespace(server_port=9,viewer=None,viewer_lock=threading.Lock()),
                            send_error=Mock(),send_response=Mock(),end_headers=Mock())
        with patch("replay_viewer.watch",return_value=None) as watch:
            monitor.Handler.do_POST(req)
            req.send_response.assert_called_once_with(204)
            watch.assert_called_once_with(f)
            (f/tr.REPLAY).write_bytes(b"changed")
            monitor.Handler.do_POST(req)
            req.send_error.assert_called_once_with(422)
            watch.assert_called_once()
        self.assertEqual(reg.games(monitor.own_tech),[])

    def test_width_metadata_and_model_and_path_rejection(self):
        self.setup_run(True)
        self.fixture("w256")
        key=self.event+"_461300000_w256"
        for bad in ("../"+key,key+"/..",key[:-3]+"999",key.replace("w256","base")):
            with self.assertRaises(ValueError):
                reg.recorded(bad)
        pt=self.models["w256"].with_suffix(".pt")
        pt.write_bytes(b"other")
        with self.assertRaises(ValueError):
            reg.recorded(key)
        self.put(pt)
        self.models["w256"].write_bytes(b"not a model")
        self.assertEqual(reg.games(monitor.own_tech),[])
        self.plan["actors"]["w256"]=str(self.base/"untrusted.exe")
        write(self.root/"plan.json",self.plan)
        with self.assertRaises(ValueError):
            reg.recorded(key)


if __name__=="__main__":
    unittest.main()
