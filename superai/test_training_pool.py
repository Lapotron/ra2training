"""Pool coordination and trust boundary tests. No training or live network exposure."""
from concurrent.futures import ThreadPoolExecutor
import copy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import time
import unittest
from unittest.mock import patch
import uuid

import contribute
import duel
import pool_games
import training_pool as tp


class TrainingPoolTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(self.enterContext(TemporaryDirectory())).resolve()
        self.actor = self.tmp/"frontier-io.exe"
        self.actor.write_bytes(b"dummy never executed")
        self.net = self.tmp/"v0001.bin"
        self.net.write_bytes(b"RA2G1536sample")
        self.book = self.net.with_suffix(".book")
        self.book.write_bytes(b"RA2OPEN2 38 DDDEEE DDDEEE DDDEEE R591 R591 R591")
        self.state = dict(version=1,sha256=duel.digest(self.net),book_sha256=duel.digest(self.book),
                          settings=dict(player=duel.digest(self.actor)))
        self.spec = dict(schema=1,job=uuid.uuid4().hex,version=1,seed=12001,swap=True,side=6,
                         style="cover",other="tech",actor=duel.digest(self.actor),
                         policy=duel.digest(self.net),opponent=duel.digest(self.net),book=duel.digest(self.book))

    def fixture(self,mirror=True):
        rival = self.net
        spec = self.spec.copy()
        if not mirror:
            rival = self.tmp/"v0000.bin"
            rival.write_bytes(b"previous policy")
            spec.update(opponent=duel.digest(rival),side=9,other="standard")
        p,q = pool_games.players(spec,self.actor,self.tmp,self.net,rival)
        return spec,p,q

    def test_no_custom_commands_or_seed_types(self):
        for extra in (dict(seed=True),dict(sha="x"),dict(style="--model"),
                      dict(version=-1),dict(side=1),dict(policy="../other"),
                      dict(actor=None),dict(opponent="d"*64)):
            with self.assertRaises(ValueError):
                pool_games.validate(dict(self.spec,**extra))

    def test_options_are_reconstructed_and_mirror_is_exclusive(self):
        (self.tmp/"sample.book").write_bytes(self.book.read_bytes())
        for mirror in (False,True):
            spec,p,q = self.fixture(mirror)
            self.assertEqual("--rollout" in q["args"],mirror)
            self.assertEqual("--influence" in q["args"],mirror)
            job=(self.tmp,p,q,"ice",spec["seed"],spec["swap"],"selfplay",spec["policy"],0)
            self.assertEqual(pool_games.describe(job,1,spec["job"],{}),spec)
            p["args"].append("--sample")
            with self.assertRaises(ValueError):
                pool_games.describe(job,1,spec["job"],{})

    def test_remote_paths_ignored_only_when_pinned(self):
        spec,p,q = self.fixture(False)
        cfg = pool_games.config(p,q,spec)
        remote = copy.deepcopy(cfg)
        for name,key in (("Learner","policy"),("Snapshot","opponent")):
            bot = remote["bots"][name]
            bot["path"] = "D:/trusted/frontier-io.exe"
            bot["args"][1] = "D:/cache/"+spec[key]+".bin"
        ok = copy.deepcopy(remote)
        pool_games.check_paths(ok,cfg,spec)
        self.assertEqual(ok,cfg)
        for changed in ("book","seed","binary","shroud"):
            alt = copy.deepcopy(remote)
            args=alt["bots"]["Learner"]["args"]
            if changed=="book":
                args[args.index("--book")+1] = "other.file"
            if changed=="seed":
                args[args.index("--seed")+1] = "42"
            if changed=="binary":
                args[1] = "D:/cache/"+spec["opponent"]+".bin"
            if changed=="shroud":
                alt["shroud"] = False
            with self.assertRaises(ValueError):
                pool_games.check_paths(alt,cfg,spec)

    def test_coordinator_only_serves_journal_network_and_book(self):
        server=tp.Coordinator(self.actor,1)
        server.publish(self.tmp,self.state)
        for file in (self.net,self.book):
            meta,blob=server.handle("network",dict(sha256=duel.digest(file)),b"")
            self.assertTrue(meta["found"])
            self.assertEqual(blob,file.read_bytes())
        obj,blob=server.handle("network",dict(sha256=self.spec["actor"]),b"")
        self.assertFalse(obj["found"])
        self.assertFalse(blob)
        self.net.write_bytes(b"oops")
        with self.assertRaises(ValueError):
            server.publish(self.tmp,self.state)
        with self.assertRaises(ValueError):
            server.handle("network",dict(sha256=self.spec["policy"]),b"")

    def test_committed_weights_remain_during_download(self):
        server=tp.Coordinator(self.actor,1)
        server.publish(self.tmp,self.state)
        prev=self.state["sha256"]
        for i in (2,3):
            path=self.tmp/f"v{i:04d}.bin"
            path.write_bytes(bytes([i]))
            path.with_suffix(".book").write_bytes(self.book.read_bytes())
            server.publish(self.tmp,dict(self.state,version=i,sha256=duel.digest(path)))
            response,_=server.handle("network",dict(sha256=prev),b"")
            self.assertEqual(response["found"],i==2)

    def test_ice_config_excludes_alternate_settings(self):
        spec,p,q=self.fixture()
        cfg=pool_games.config(p,q,spec)
        engine=pool_games.expected_engine(cfg)
        stage=self.tmp
        (stage/"match/engine").mkdir(parents=True)
        def write(file,data):
            duel.write(stage/"match"/file,data)
        write("results.jsonl",dict(waypoints=dict(p1=0,p2=6),bots=dict(p1="Snapshot",p2="Learner"),
              seed=spec["seed"],timingMode="lockstep",status="finished",winner="p1",gameTimeFrames=800))
        settings=dict(cfg,lineup=[dict(x,team=None) for x in cfg["lineup"]])
        write("manifest.json",dict(mapSha256=engine["mapSha256"],settings=settings,
              bots={k:dict(sha256=spec["actor"]) for k in cfg["bots"]},
              roundHashes={"1":dict(rulesHash="77cfab55410f7e53")}))
        write("engine/round-1.json",engine)
        self.assertEqual(pool_games.check_result(stage,spec,cfg)["score"],0.)
        for change in (dict(seed=4), dict(allowPowerToggle=True),dict(mapKnowledge=False),
                       dict(observations=False),dict(tickMs=21),dict(stockLayer={}),dict(extra=True)):
            write("engine/round-1.json",dict(engine,**change))
            with self.assertRaises(ValueError):
                pool_games.check_result(stage,spec,cfg)

    def test_single_and_both_seats_checked_before_admission(self):
        from unittest.mock import Mock
        import torch
        server=tp.Coordinator(self.actor,1)
        server.net=Mock(device=torch.device("cpu"))
        muted=dict(x=[[1.]],mask=[[True]],a=[0])
        server.check_behavior(muted)
        self.assertEqual(len(server.net._verify.call_args.args[0]),1)
        server.check_behavior(dict(muted,mirror=muted))
        self.assertEqual(len(server.net._verify.call_args.args[0]),2)
        server.net._verify.side_effect=RuntimeError
        with self.assertRaises(RuntimeError):
            server.check_behavior(muted)

    def test_coordinator_controls_receipt_and_retries(self):
        server=tp.Coordinator(self.actor,1)
        server.publish(self.tmp,self.state)
        rows=[object(),object()]
        def desc(job,v,uid,files):
            return dict(self.spec,job=uid)
        with patch.object(pool_games,"describe",side_effect=desc), ThreadPoolExecutor(1) as checks:
            batch=tp.Batch(rows,1,None,checks,time.monotonic()+60)
            server.current=batch
            who=dict(worker="pc1",actor=server.actor_sha,schema=1)
            def ask(route,meta,blob=b""):
                return server.handle(route,meta,blob)[0]
            self.assertIn("error",ask("lease",dict(who,actor="f"*64)))
            first=ask("lease",who)["assignment"]
            ticket=dict(who,ticket=first["ticket"])
            self.assertTrue(ask("renew",ticket)["ok"])
            self.assertFalse(ask("result",dict(ticket,worker="pc2"),b"x")["ok"])
            with patch.object(pool_games,"accept",side_effect=ValueError):
                self.assertTrue(ask("result",ticket,b"x")["ok"])
                checks.submit(lambda: None).result()
            self.assertEqual(batch.queue.status()["pending"],2)
            self.assertEqual(ask("lease",who)["error"],"rejected")
            self.assertFalse(ask("result",ticket,b"x")["ok"])
            self.assertEqual(batch.results,{})
            other=dict(who,worker="pc2")
            claim=ask("lease",other)["assignment"]
            ok=dict(other,ticket=claim["ticket"])
            with patch.object(pool_games,"accept",return_value=("row","episode")) as verify:
                self.assertTrue(ask("result",ok,b"blob")["ok"])
                checks.submit(lambda: None).result()
                self.assertFalse(ask("result",ok,b"blob")["ok"])
                verify.assert_called_once()
            self.assertEqual(batch.queue.status()["done"],1)
            self.assertEqual(batch.results[claim["spec"]["job"]],("row","episode"))
            server.current=None
            self.assertFalse(ask("renew",ok)["ok"])

    def test_batch_restores_plan_order_after_reverse_completion(self):
        jobs=list(range(3))
        def desc(job,v,uid,files):
            return dict(self.spec,job=uid)
        with patch.object(pool_games,"describe",side_effect=desc), ThreadPoolExecutor(1) as checks:
            batch=tp.Batch(jobs,1,None,checks,time.monotonic()+10)
            first=batch.queue.claim("pc")
            batch.queue.begin("pc",first["ticket"])
            def local(job):
                if job==2:
                    batch.complete("pc",first["ticket"],first["spec"]["job"],(0,0))
                return (job,job)
            with patch.object(tp.train,"play_one",side_effect=local):
                self.assertEqual(batch.run(self.tmp,1,1),[(0,0),(1,1),(2,2)])
            self.assertFalse(json.loads((self.tmp/"pool.json").read_bytes())["active"])

    def test_sync_only_over_loopback_and_corrupt_cache_repair(self):
        net=self.net
        net.write_bytes(b"RA2G1536"+bytes(31388700-8))
        self.state.update(sha256=duel.digest(net))
        root=self.tmp/"private"
        with tp.host(self.actor,"127.0.0.1",0,root=root,grace=0) as server:
            server.publish(self.tmp,self.state)
            client=contribute.Client(root/"invite","test-pc",self.tmp/"helper")
            client.run(1,2,sync_only=True)
            pointer=json.loads((client.root/"latest.json").read_bytes())
            self.assertEqual(pointer,server.latest)
            self.assertFalse(client.actor.exists())
            local=client.cache/(pointer["policy"]+".bin")
            self.assertEqual(duel.digest(local),self.state["sha256"])
            local.write_bytes(b"damaged")
            self.assertEqual(duel.digest(client.get(pointer["policy"],"bin")),pointer["policy"])
            client.install()
            self.assertEqual(duel.digest(client.actor),duel.digest(self.actor))
            client.source.write_bytes(b"not the approved actor")
            with self.assertRaises(ValueError):
                client.install()
