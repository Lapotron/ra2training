"""No live matches or campaign writes. Exercise the paired self-play bindings."""
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import arena
import battle8
import duel
import field_trial
import selfplay_eval
import selfplay8 as s
import train


class SelfPlayTests(unittest.TestCase):
    def setUp(self):
        self.root=Path(self.enterContext(TemporaryDirectory())).resolve()
        self.enterContext(patch.object(s,"OUT",self.root/"ice-selfplay"))
        self.enterContext(patch.object(s.rapid8,"OUT",self.root/"ice-rapid"))
        self.frozen={}
        self.state=dict(version=0,history=[])
        for i in (1,2,3):
            p=train.policy_path(s.rapid8.OUT,i)
            p.parent.mkdir(exist_ok=True)
            p.write_bytes(bytes([i]))
            self.frozen[i]=s.digest(p)
        self.state["sha256"]=self.frozen[3]
        actor=self.root/"dummy.exe"
        actor.write_bytes(b"actor")
        self.actor=actor
        self.fixed=s.SelfIce.__new__(s.SelfIce)
        self.fixed.prior=self.frozen
        self.fixed.reader={"actor":str(actor),"sha":s.digest(actor)}
        self.fixed.book=b"RA2OPEN2 38 A B C D E F\n"
        s.OUT.mkdir()
        p=train.policy_path(s.OUT,0)
        p.write_bytes(bytes([3]))
        for item in (p,*s.rapid8.OUT.glob("*.bin")):
            self.fixed.copy_book(item.with_suffix(".book"))
        self.fixed.book_sha=s.digest(p.with_suffix(".book"))

    def test_pairs(self):
        prev=set()
        for v in (0,1,2,7):
            rows=[s.fixture(v,i+v*s.BATCH) for i in range(s.BATCH)]
            seeds=[r["seed"] for r in rows]
            self.assertFalse(prev.intersection(seeds))
            prev.update(seeds)
            self.assertEqual(set(Counter(seeds).values()),{2})
            self.assertEqual(sum(r["enemy_run"]==s.OUT.name and r["enemy_version"]==v for r in rows),16)
            for left,right in zip(rows[::2],rows[1::2],strict=True):
                self.assertFalse(left["swap"])
                self.assertEqual(dict(left,swap=True),right)
                if left["enemy_run"]==s.OUT.name:
                    self.assertLessEqual(left["enemy_version"],v)
        with self.assertRaises(ValueError):
            s.fixture(1,0)

    def test_setup_and_config(self):
        for i in (0,1,2,3):
            folder=self.root/str(i)
            folder.mkdir()
            p=duel.player(train.policy_path(s.OUT,0),6,name="Learner",seed=1,rollout=folder/"steps.dat")
            p["exe"]=self.actor
            self.fixed.prepare(p,folder/"sample.book",1)
            p["args"].extend(["--book",str(folder/"sample.book"),"--short-game",str(folder/"sales.txt")])
            q,seed,reverse=self.fixed.selfplay_opponent(p,folder,self.state,0,i)
            cfg,seat=arena._config(p,q,"ice",seed,reverse,50000)
            self.assertTrue(cfg["shroud"])
            self.assertEqual(cfg["lineup"][int(reverse)]["bot"],"Learner")
            self.assertEqual(cfg["lineup"][int(reverse)]["waypoint"],6*int(reverse))
            self.assertEqual(seat,"p2" if reverse else "p1")
            for player,mix in ((p,s.LEARNER),(q,s.OTHER)):
                args=player["args"]
                self.assertEqual(int(args[args.index("--seed")+1]),seed^mix)
                self.assertTrue(all(args.count(flag)==1 for flag in s.FLAGS))
            self.assertNotIn("--rollout",q["args"])
            self.assertNotIn("--influence",q["args"])
            self.assertNotEqual(p["args"][-1],q["args"][-1])
            self.assertIs(p["match_runner"],s.checked_match)

    def test_reject_stale_snapshot(self):
        train.policy_path(s.OUT,0).write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError,"Changed self-play"):
            self.fixed.selfplay_opponent({},self.root,self.state,0,0)

    def test_only_verified_ordered_games(self):
        records=[]
        for i in range(s.BATCH):
            g=s.fixture(0,i)
            records.append(dict(g,verified=True,policy=self.frozen[3],seat="p2" if g["swap"] else "p1",
                                enemy_policy=self.fixed.expected(self.state,g),score=float(i%2)))
        check=lambda rs:self.fixed.validate_selfplay(self.state,0,0,rs)
        check(records)
        self.assertEqual(self.fixed.teach(None,None,records)["selfplay_wdl"],
                         {"mirror":[8,0,8],"history":[8,0,8]})
        for key,v in (("swap",True),("seat","p2"),("score",None),("verified",False),
                      ("enemy_policy","wrong"),("policy","old"),("seed",42),("kind","brutal")):
            with self.assertRaises(ValueError):
                check([dict(records[0],**{key:v}),*records[1:]])
        with self.assertRaises(ValueError):
            check(records[:-1])

    def test_collect_requires_stock_verifier(self):
        with patch.object(s.rapid8,"cached_match") as call:
            s.checked_match("game",verify=False)
            self.assertTrue(call.call_args.kwargs["verify"])

    def test_selfplay_preserves_native_path(self):
        self.assertFalse(hasattr(battle8.BattleIce,"selfplay_opponent"))
        with self.assertRaises(ValueError):
            s.ice_only.validate(dict(seed=100,start=0),0,[s.fixture(0,0)])

    def test_evaluation_requires_completed_unchanged_pilot(self):
        live=dict(started=1234,goal=3,current=3,budget_s=1000,phase="collecting")
        check=lambda row:selfplay_eval.evaluation_window(row,1234,3,1444,False)
        self.assertFalse(check(live))
        live["phase"]="complete"
        self.assertTrue(check(live))
        for params in (dict(started=1240),dict(goal=4),dict(phase="failed"),dict(phase="stopped")):
            with self.assertRaises(InterruptedError):
                check(dict(live,**params))
        for now,stop in ((2234,False),(1235,True)):
            with self.assertRaises(InterruptedError):
                selfplay_eval.evaluation_window(live,1234,3,now,stop)

    def test_paired_eval_compares_only_the_pinned_models(self):
        rows=[dict(mode=m,weights=w,book="book",verified=True,case=0,seed=9,side=6,swap=False,
                   frames=1000,snapshots={},lab=None,plants=None,APOC=0,factory_or_yard_focus_frames=0,
                   score=float(m=="selfplay")) for m,w in (("base","original"),("selfplay","new"))]
        models=dict(base="original",selfplay="new")
        report=field_trial.report(rows,list(models),1,model_hashes=models)
        self.assertEqual(report["selfplay"]["paired_better_same_worse"],[1,0,0])
        for k,v in (("weights","wrong"),("book","other"),("seed",10),("verified",False)):
            with self.assertRaises(ValueError):
                field_trial.report([rows[0],dict(rows[1],**{k:v})],list(models),1,model_hashes=models)
