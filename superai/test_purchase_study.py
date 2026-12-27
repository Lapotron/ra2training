"""Synthetic paired trials. No actor, game installation, GPU or network required."""
import csv
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import purchase_study as lab


def _encode(value):
    return json.dumps(value).encode()


class TestPurchases(TestCase):
    def setUp(self):
        root = Path(self.enterContext(TemporaryDirectory())).resolve()
        self.enterContext(patch.object(lab.arena,"RUNTIME",root))
        self.enterContext(patch.object(lab.duel,"RUNS",root/"runs"))
        self.out = root/"purchase-lab"/"study"
        self.out.mkdir(parents=True)
        self.actor = self.out.parent/"probe-123.exe"
        self.policy = root/"runs/ice-pairs/v0047.bin"
        self.book = self.policy.with_suffix(".book")
        self.policy.parent.mkdir(parents=True)
        self.info = dict(seed=41,seeds=3,cutoff=42,workers=2)
        for key, path in (("actor",self.actor),("policy",self.policy),("book",self.book)):
            path.write_bytes(key.encode())
            self.info[key] = lab.duel.digest(path)
        self.enterContext(patch.dict(lab.fight_ice.RELEASES,
            v0047={"policy":self.info["policy"],"ice-8m.book":self.info["book"]}))
        lab.duel.write(self.out/"inputs.json",self.info)
        self.fixtures = ((41,0,False,0),(41,0,False,1))

    def make(self, arm, *, frames=3184, mutate=None):
        folder = self.out/str(arm)
        player = lab.duel.player(self.policy,6,name="Learner")
        player["exe"] = self.actor
        player["args"].extend(["--book",str(self.book),*lab.selfplay8.FLAGS,"--cash-log",
                               str(folder/"cash.csv"),"--pair-min","2","--pair-arm",str(arm)])
        cfg, _ = lab.arena._config(player,lab.duel.player("native-brutal",0),"ice",41,False,60000)
        engine = dict(cfg,mapSha256=lab.fight_ice.MAP_SHA,seats=[
            dict(name="Learner",side=6,startWaypoint=0),
            dict(name="native-brutal",side=0,startWaypoint=6,nativeAi=True)])
        seats = [dict(name="Learner",side=6,waypoint=0),
                 dict(name="native-brutal",side=0,waypoint=6,difficulty="hard")]
        manifest = dict(rounds=[dict(gameId=2,seed=41,seats=seats)],
                        bots={"Learner":{"sha256":self.info["actor"]}},
                        map=cfg["map"],mapSha256=lab.fight_ice.MAP_SHA,
                        roundHashes={"1":dict(rulesHash="abcd",effectiveMode=dict(techLevel=10,shroud=True))},
                        settings=dict(cfg,lineup=[dict(s,team=None) for s in cfg["lineup"]]))
        winner = "p1" if arm == 0 else "p2"
        final = 101+arm
        raw = dict(seed=41,gameId=2,gameTimeFrames=frames,stateHash=f"{final:016x}",status="finished",
                   winner=winner,faults=None,timingFault=None,winners=None,nativeBrutalVerified=True,
                   nativeAiProof=dict(difficulty="hard",human=False,commandDriven=False),
                   waypoints=dict(p1=0,p2=6),bots=dict(p1="Learner",p2="native-brutal"))
        start = dict(map_sha256=lab.fight_ice.MAP_SHA,blueprint=dict(admitted=dict(seed=41),
            humans=[dict(name="Learner",slot=dict(country=6,start_position=dict(Position=0)))],
            opponents=[dict(country=0,start_position=dict(Position=6),difficulty="Hard")]))
        ticks = [dict(tick=i,state_hash=i+arm*int(i>80),commands=[]) for i in range(1,frames+1)]
        for index, code in enumerate([231,237,233,131,131,145 if arm else 131]):
            ticks[index*16]["commands"] = [lab._queue(code,1+index*16)]
        ticks[80]["commands"].append(dict(owner=0,execute_tick=81,payload=dict(Stop=dict(entity_id=29))))
        ticks.append(dict(tick=frames,state_hash=final,commands=[],arena_score_tail=True))
        replay = dict(header=dict(seed=41,map_name=cfg["map"],version=7,rules_hash=0xabcd),
                      startup=start,ticks=ticks,ending=dict(state_hash=final))
        records = []
        for f in range(0,frames,16):
            rec = dict.fromkeys(lab.HEADER,0)
            rec.update(frame=f,decision_frame=80 if f>=80 else -1,base_support=0 if f>=80 else -1,
                       tanks=2,credits=2200,free=2200,armor_hp=190,vehicle="",unit_request="")
            if f==80:
                rec["unit_request"] = lab.VEHICLES[arm]
            if f==96:
                rec["vehicle"] = lab.VEHICLES[arm]
            if f==3152:
                rec.update(tracks=arm,track_hp=65*arm)
            records.append(rec)
        if mutate:
            mutate(manifest,ticks,records)
        stream = io.StringIO()
        writer = csv.DictWriter(stream,fieldnames=lab.HEADER)
        writer.writeheader()
        writer.writerows(records)
        proof = dict(mapSha256=lab.fight_ice.MAP_SHA,rulesHash="abcd",status="finished",winners=[winner])
        log = (f"verified stock {json.dumps(proof)}\n"
               f"verified hashes={frames+1} final_tick={frames} hash={raw['stateHash']}\n")
        content = (stream.getvalue().encode(),_encode(replay),_encode(cfg),_encode(engine),
                   _encode(raw),_encode(manifest),log.encode())
        for name, data in zip(lab.EVIDENCE,content,strict=True):
            dest = folder/name
            dest.parent.mkdir(exist_ok=True,parents=True)
            dest.write_bytes(data)
        lab.duel.write(folder/"game.json",dict(seed=41,side=0,swap=False,arm=arm,verified=True,threshold=2,
            frames=frames,score=1.-arm,hashes={k:lab.duel.digest(folder/k) for k in lab.EVIDENCE}))

    def test_checked_pair_and_report(self):
        self.make(0)
        self.make(1)
        with patch.object(lab.evaluate_tactics,"fixtures",return_value=self.fixtures):
            report = lab.analyze(self.out)
        self.assertEqual(report["included"],1)
        self.assertEqual(report["total"]["armor_wdl"],[1,0,0])
        self.assertEqual(report["holdout_seeds"],[42,43])
        self.assertEqual(report["pairs_sha256"],lab.duel.digest(self.out/"pairs.json"))
        pair, = json.loads((self.out/"pairs.json").read_bytes())
        self.assertEqual(pair["before"]["frame"],80)
        self.assertEqual(pair["support"]["horizon"]["frame"],3152)
        self.assertEqual(pair["support"]["horizon"]["track_hp"],65)
        self.assertEqual(pair["armor"]["horizon"]["armor_hp"],190)

    def test_early_loss_is_counted_without_a_late_snapshot(self):
        self.make(0)
        self.make(1,frames=413)
        pair = lab.load_pair(self.out,0)
        self.assertIsNone(pair["support"]["horizon"])
        self.assertEqual(pair["support"]["score"],0.)

    def test_economy_inventory_and_intent_frequencies(self):
        def growth(manifest, ticks, records):
            for index in (8,9,10):
                records[index].update(tanks=3,miners=2,decision=1)
            records[16].update(miners=2,tanks=1,decision=2)
            records[24].update(miners=2,tanks=2,decision=2)
            for index in (32,33):
                records[index].update(miners=3,tanks=3,radar=1,lab=1,plants=1)
        def fixed(manifest, ticks, records):
            records[8].update(miners=2,tanks=2,decision=0)
            records[16].update(miners=2,tanks=2,decision=0,request="NATECH")
        self.make(0,mutate=growth)
        self.make(1,mutate=fixed)
        with patch.object(lab.evaluate_tactics,"fixtures",return_value=self.fixtures):
            economy = lab.analyze(self.out)["economy"]
        totals = economy["total"]
        self.assertEqual(totals["games"],2)
        self.assertEqual(totals["reached"],dict(third_miner=1,radar=1,lab=1,plant=1))
        self.assertEqual(totals["callback_intents"],dict(default=2,growth=3,technology=1))
        self.assertEqual(totals["decision_intents"],dict(default=2,growth=1,technology=1))
        self.assertEqual(economy["armor"]["reached"]["plant"],1)
        self.assertEqual(economy["support"]["reached"]["lab"],0)
        with self.assertRaisesRegex(ValueError,"Unknown economy intent"):
            lab._economy([dict(miners=2,radar=0,lab=0,plants=0,tanks=2,decision=-1,frame=0)])

    def test_evidence_changes_fail_the_study(self):
        self.make(0)
        self.make(1,mutate=lambda m,t,r: m["rounds"][0]["seats"][1].update(waypoint=1))
        with self.assertRaisesRegex(ValueError,"waypoint"):
            lab.load_pair(self.out,0)
        (self.out/"1/verify.log").write_bytes(b"replaced")
        with self.assertRaisesRegex(ValueError,"Changed verify"):
            lab.load_pair(self.out,0)
        self.policy.write_bytes(b"new checkpoint")
        with self.assertRaisesRegex(ValueError,"Changed policy"):
            lab.load_pair(self.out,0)

    def test_require_exact_prefix_and_one_changed_production(self):
        self.make(0)
        for change, reason in (
            (lambda m,t,r: t[15].update(state_hash=991), "different_replay_prefix"),
            (lambda m,t,r: t[15].update(commands=[lab._queue(131,16)]),"different_replay_prefix"),
            (lambda m,t,r: r[5].update(enemy_air=4),"different_observation_prefix"),
            (lambda m,t,r: t[80]["commands"].pop(), "not_one_rhino"),
            (lambda m,t,r: t[80]["commands"][0].update(owner=1),"not_one_rhino"),
            (lambda m,t,r: t[80]["commands"][0].update(execute_tick=82),"not_one_rhino"),
            (lambda m,t,r: r[5].update(unit_request="HTNK"),"wrong_vehicle"),
            (lambda m,t,r: r[6].update(vehicle=""),"unconfirmed_production")):
            with self.subTest(reason=reason):
                self.make(1,mutate=change)
                with self.assertRaisesRegex(lab.Excluded,reason):
                    lab.load_pair(self.out,0)

    def test_no_incomplete_panel_or_mixed_prefix_training(self):
        self.make(0)
        with patch.object(lab.evaluate_tactics,"fixtures",return_value=self.fixtures):
            with self.assertRaisesRegex(ValueError,"Wait for every"):
                lab.analyze(self.out)
            self.assertFalse((self.out/"report.json").exists())
            self.make(1,mutate=lambda m,t,r: r[4].update(credits=42))
            report = lab.analyze(self.out)
        self.assertEqual(report["included"],0)
        self.assertEqual(report["economy"]["total"]["games"],0)
        self.assertEqual(report["exclusion_counts"],{"different_observation_prefix":1})
