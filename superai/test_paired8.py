"""Fixtures for paired training, forgetting safeguards and session limits."""
from collections import Counter
from contextlib import redirect_stdout
import io
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import numpy as np
import torch

import country_league as league
import paired8 as p
import paired_session as session
import retention
import stall_cost


class PairSchedule(TestCase):
    def test_recovery_preserves_active_budget_and_due_comparison(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            start=session.time.time()-19000
            p.duel.write(root/"state.json",dict(version=15))
            prior=dict(started=start,end=start+28800,pid=1,version=2,updated=start+500,
                       next_check=start+7200,evaluations=[],evaluation_errors=[],phase="stopped")
            p.duel.write(root/"league-1.json",prior)
            p.duel.write(root/"live.json",dict(pid=2,started=start+500,updated=start+6840,budget_s=28300))
            (root/"session8h.json").write_bytes(b"\x00"*321)
            job=session.Session(root,480,16,128,None)
            with patch.object(session.psutil,"boot_time",return_value=start+7500):
                job.recover()
            self.assertAlmostEqual(job.end-job.started,21300,places=4)
            self.assertEqual(job.checks[0],job.started)
            self.assertEqual([round(t-job.started) for t in job.checks],[0,6900,14100,20400])
            self.assertEqual(job.record["version"],15)
            self.assertTrue(next(root.glob("interruption-*/session8h.json")).exists())
            job.publish(phase="training")
            self.assertEqual(p.read(root/"session8h-backup.json"),p.read(job.path))
            with patch.object(session.psutil,"boot_time",return_value=start-50):
                with self.assertRaises(ValueError):
                    job.recover()

    def test_recovery_rejects_stop_and_mismatched_budget(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            start=session.time.time()-19000
            p.duel.write(root/"state.json",dict(version=2))
            p.duel.write(root/"live.json",dict(pid=2,started=start+300,updated=start+500,budget_s=200))
            p.duel.write(root/"session8h.json",dict(started=start,end=start+28800,phase="training",version=2))
            job=session.Session(root,480,16,128,None)
            with patch.object(session.psutil,"boot_time",return_value=start+1000):
                with self.assertRaises(ValueError):
                    job.recover()
                job.stop.touch()
                with self.assertRaises(InterruptedError):
                    job.recover()

    def test_different_seeds_for_mirrors_and_paired_historical_starts(self):
        seen=set()
        for v in range(128):
            games=[league.fixture(v,32*v+i) for i in range(32)]
            self.assertTrue(all(g["map"]=="ice" for g in games))
            self.assertEqual(sum(g["swap"] for g in games),16)
            self.assertEqual(sum(g["style"]=="standard" for g in games)>=24,True)
            current=[g for g in games if p.mirror(g,v)]
            self.assertEqual(len({g["seed"] for g in current}),16)
            self.assertTrue(all(g["enemy_side"]==6 for g in current))
            old=games[16:]
            self.assertEqual(Counter(g["enemy_side"] for g in old),{s:2 for s in league.COUNTRIES})
            for a,b in zip(old[::2],old[1::2]):
                self.assertEqual(dict(a,swap=True),b)
            now={g["seed"] for g in games}
            self.assertEqual(len(now),24)
            self.assertFalse(seen & now)
            seen.update(now)

    def test_no_stale_seats_or_duplicate_training_examples(self):
        for module,check in [(p,p.validate),(league,league.validate_batch)]:
            rows=[]
            for i in range(32):
                g=module.fixture(1,32+i)
                dual=p.mirror(g,1)
                row=dict(g,seat="p2" if g["swap"] else "p1",verified=True,policy="new",
                         enemy_policy="new" if dual else "old",score=.5,frames_played=137,
                         telemetry=dict(steps=str(i)))
                if dual:
                    row["mirror"]=dict(seat="p1" if g["swap"] else "p2",decisions=2,
                                       steps="m"+str(i),score=.5)
                rows.append(row)
            audit=lambda rs:check(rs,1,32,"new",lambda g:"new" if p.mirror(g,1) else "old")
            audit(rows)
            for key,value in [("seat","invalid"),("score",0.),("steps","1"),("decisions",1)]:
                with self.assertRaises(ValueError):
                    audit([dict(rows[0],mirror=dict(rows[0]["mirror"],**{key:value})),*rows[1:]])
            for key,value in [("enemy_side",1),("mirror",rows[0]["mirror"]),("policy","old"),
                              ("verified",False),("seed",0)]:
                with self.assertRaises(ValueError):
                    audit([*rows[:-1],dict(rows[-1],**{key:value})])

    def test_hours_and_reserve(self):
        p.budget(128,480,32)
        for args in ((129,480,32),(128,481,32),(128,480,33),(0,480,32),(1,0,32)):
            with self.assertRaises(ValueError):
                p.budget(*args)
        self.assertEqual(session.schedule(0,28800),[7200,14400,21600,27900])
        self.assertEqual(session.schedule(0,1800),[])
        self.assertEqual(p.PairedIce.round_reserve({"history":[dict(collect_s=459,learn_s=6)]}),480)

    def test_join_counts_the_pilot_and_honors_pause(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            p.duel.write(root/"state.json",dict(version=1))
            live=dict(pid=50,started=session.time.time()-300,phase="complete",current=1,goal=1)
            p.duel.write(root/"live.json",live)
            job=session.Session(root,480,32,128,50)
            self.assertLess(job.deadline-session.time.monotonic(),28501)
            self.assertEqual(job.end,live["started"]+8*3600)
            job.join()
            job.stop.touch()
            with self.assertRaises(InterruptedError):
                job.join()
            job.stop.unlink()
            p.duel.write(job.live,dict(live,pid=51))
            with self.assertRaises(InterruptedError):
                job.join()

    def test_no_reused_evaluation_seeds(self):
        with TemporaryDirectory() as tmp, patch.object(p.duel,"RUNS",Path(tmp)):
            d=Path(tmp)/"field-trials"/"test"
            d.mkdir(parents=True)
            p.duel.write(d/"plan.json",dict(fixtures=[dict(seed=476200011)]))
            self.assertEqual(session.fresh_seed(476200000),476200100)
            legacy=d.parent/"legacy"
            legacy.mkdir()
            p.duel.write(legacy/"plan.json",dict(games=[dict(seed=476200107)]))
            self.assertEqual(session.fresh_seed(476200000),476200200)

    def test_handoff_keeps_deadline_and_comparison_history(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            p.duel.write(root/"state.json",dict(version=2))
            job=session.Session(root,480,32,128,None)
            start=session.time.time()-7300
            old=dict(pid=7,started=start,end=start+28800,evaluations=[{"version":1}],
                     evaluation_errors=[],next_check=start+14400)
            job.retain_window(old)
            self.assertEqual(job.end,old["end"])
            self.assertEqual(job.checks,[start+14400,start+21600,start+27900])
            self.assertEqual(job.record["evaluations"],old["evaluations"])
            with self.assertRaises(ValueError):
                job.retain_window(dict(old,end=start+28801))


class StallTest(TestCase):
    def windows(self, perturb=None, active=True, length=20):
        rows=[]
        for i in range(length):
            r=[str(i*16),"advance",f"u{i}","5","4","95","0","-1","-1","","0","march","","","","","3","3"]
            if perturb is not None:
                perturb(r,i)
            rows.append(r)
        steps=(length+7)//8
        return stall_cost.stalls(rows,np.zeros((steps,4),int),np.full((steps,4),active,bool),16*length)

    def test_stalled_unengaged_cell_only_once(self):
        self.assertEqual(self.windows(),(1,[1]))
        self.assertEqual(self.windows(active=False),(1,[]))
        for col,value in ((1,"defend"),(1,"assemble"),(1,"regroup"),(5,"10"),(6,"1"),(9,"x"),
                          (10,"1"),(11,"attack"),(11,"continue"),(12,"target")):
            self.assertEqual(self.windows(lambda r,i:r.__setitem__(col,value)),(0,[]))
        self.assertEqual(self.windows(lambda r,i:r.__setitem__(3,str(i))),(0,[]))

    def test_bounded_reward_does_not_mutate_recorded_outcome(self):
        ep={"reward":np.array([0.,0.,1.])}
        result=stall_cost.apply(ep,dict(windows=[1],cost=.002))
        self.assertAlmostEqual(result["reward"].sum(),.998)
        self.assertEqual(float(ep["reward"].sum()),1.)
        for windows in ([0],[1,1],[3],list(range(1,7))):
            with self.assertRaises(ValueError):
                stall_cost.apply(ep,dict(windows=windows,cost=.002*len(windows)))


class GuardTest(TestCase):
    def test_legal_active_choices_only(self):
        x=torch.zeros(3,4,3)
        mask=torch.ones_like(x,dtype=torch.bool)
        mask[...,2]=False
        heads=torch.ones(3,4,dtype=torch.bool)
        heads[0]=False
        a=retention.legal_logp(x,mask)
        x[...,2]=100
        x[0,0,1]=100
        self.assertEqual(retention.drift(a,retention.legal_logp(x,mask),heads),[0]*4)
        x[1:,1,0]=2
        self.assertGreater(retention.drift(a,retention.legal_logp(x,mask),heads)[1],.2)
        self.assertFalse(retention.within([float("nan"),0,0,0],[.01]*4))

    def test_retry_from_identical_parent_and_no_overshoot(self):
        group=dict(lr=.02)
        mock=SimpleNamespace(optimizer=SimpleNamespace(param_groups=[group]),state=0)
        guard=SimpleNamespace(check=lambda net:[net.state]*4,caps=[.011]*4,active=torch.ones(3,4))
        attempts=[]
        def fit(net,examples):
            self.assertEqual(net.state,0)
            attempts.append(group["lr"])
            net.state+=group["lr"]
            return {}
        def restore():
            mock.state=0
            group["lr"]=.02
        with redirect_stdout(io.StringIO()):
            metrics=retention.guarded_fit(mock,fit,[],guard,restore)
            self.assertEqual(metrics["retention"]["accepted_scale"],.5)
            self.assertEqual((group["lr"],attempts),(.02,[.02,.01]))
            restore()
            guard.caps=[0]*4
            with self.assertRaises(RuntimeError):
                retention.guarded_fit(mock,fit,[],guard,restore)
            self.assertEqual(mock.state,0)
            self.assertEqual(group["lr"],.02)
