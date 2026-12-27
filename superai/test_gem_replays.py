import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

import gem_replays as g


class GemReplays(TestCase):
    def setUp(self):
        self.root=Path(self.enterContext(TemporaryDirectory())).resolve()
        self.key="v0016-530400008-abcd0123"
        self.folder=self.root/"gem-play"/self.key
        for name in g.FILES:
            f=self.folder/name
            f.parent.mkdir(parents=True,exist_ok=True)
            f.write_bytes(b"sample")
        seed=530400008
        (self.folder/"gems.csv").write_text("frame,gem_pickups\n"+"".join(
            f"{i},{int(i<1280)}\n" for i in range(0,3000,16)),encoding="ascii")
        self.dump("match/results.jsonl",dict(seed=seed,winner="p2",bots={"p1":"Learner","p2":"native-brutal"},
            stateHash="b",nativeBrutalVerified=True,gameTimeFrames=3000,faults=[],timingFault=False))
        self.dump("duel.json",dict(seed=seed,map="XMP32S8.MAP",gameMode="yr:battle",rules="full",shroud=True,
            superweapons=True,maxFrames=50000,bots={"Learner":dict(args=["--gem-policy","--gem-scout"])},
            lineup=[dict(bot="Learner",side=6,waypoint=0),dict(bot="native-brutal",side=6,waypoint=6)]))
        self.dump("battle-host.json",dict(verified_at_return=True,fault=False,seed=seed,state="b",frames=3000,
            config=self.digest("duel.json"),replay=self.digest("match/replays/round-1.json"),
            verification=self.digest("verify.log"),actors={"Learner":"actor"}))
        self.row=dict(seed=seed,version=16,actor="actor",enemy=6,verified=True,frames=3000,score=0.,
                      state="b",swap=False,observed={"gem_pickups":80},
                      evidence={f:self.digest(f) for f in g.FILES})
        self.dump("receipt.json",self.row)

    def dump(self,name,data):
        (self.folder/name).write_text(json.dumps(data),encoding="utf-8")

    def digest(self,name):
        return g.hashlib.sha256((self.folder/name).read_bytes()).hexdigest()

    def test_recheck_at_playback(self):
        item,=g.games(self.root)
        self.assertEqual((item["gem_pickups"],item["source"],item["waypoint"]),(80,"gem-play",0))
        self.assertEqual(g.recorded(self.root,self.key),self.folder)
        (self.folder/"match/replays/round-1.json").write_bytes(b"changed")
        with self.assertRaises(ValueError):
            g.recorded(self.root,self.key)
        self.assertEqual(list(g.games(self.root)),[])

    def test_missing_evidence_and_changed_adjudication(self):
        for updates in (dict(score=1.),dict(evidence={}),dict(verified=False),dict(enemy=0),dict(swap=True),
                        dict(observed={"gem_pickups":99})):
            self.dump("receipt.json",dict(self.row,**updates))
            with self.assertRaises(ValueError):
                g.recorded(self.root,self.key)
        with self.assertRaises(ValueError):
            g.recorded(self.root,"../"+self.key)
