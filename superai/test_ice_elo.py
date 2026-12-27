from dataclasses import replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import ice_elo as elo


class TestIceElo(TestCase):
    def setUp(self):
        self.a=elo.Player("ice-pairs",1,6,"standard","aa")
        self.b=elo.Player("ice-selfplay",1,4,"standard","bb")

    def pair(self,seed,scores,a=None,b=None,version=2):
        return [elo.Result(version,seed,bool(i),a or self.a,b or self.b,x,f"{seed}/{i}")
                for i,x in enumerate(scores)]

    def test_paired_rate_and_no_double_count(self):
        self.assertAlmostEqual(elo.expected(1900,1500),10/11)
        for scores,change in [((1.,1.),12),((0.,1.),0),((.5,.5),0),((1.,.5),6)]:
            result=elo.rate(self.pair(123,scores),latest=2)
            byrole={x["role"]:x for x in result["rows"]}
            self.assertEqual(byrole["learner"]["rating"],1500+change)
            self.assertEqual(byrole["opponent"]["rating"],1500-change)
            self.assertEqual(result["pairs"],1)
            self.assertEqual(result["rated_games"],2)
            self.assertEqual(result["unrated"],"Paired v0002")
            self.assertTrue(all(r["provisional"] for r in result["rows"]))

    def test_drop_mirror_duplicate_missing_or_mismatched_start(self):
        x,y=self.pair(20,[1.,0.])
        for bad in ([x],[x,x],[x,y,x],[x,replace(y,proof=x.proof)],
                    [x,replace(y,score=.2)],[x,replace(y,version=3)],
                    [x,replace(y,opponent=replace(self.b,side=0))],
                    [x,replace(y,learner=replace(self.a,style="tech"))]):
            out=elo.rate(bad,latest=2)
            self.assertEqual((out["invalid_pairs"],out["rated_games"],out["rows"]),(1,0,[]))
        mirror=self.pair(31,(1.,1.),b=replace(self.b,digest=self.a.digest))
        result=elo.rate(mirror,latest=2)
        self.assertEqual((result["skipped_mirrors"],result["pairs"]),(2,0))

    def test_start_split_only_counts_complete_pairs_in_waypoint_order(self):
        games=self.pair(101,[0.,1.])+self.pair(102,[.5,1.])+self.pair(103,[1.,1.])[:1]
        report=elo.rate(reversed(games),latest=3)
        self.assertEqual(report["learner_starts"],[
            dict(waypoint=0,wins=0,draws=1,losses=1,games=2),
            dict(waypoint=6,wins=2,draws=0,losses=0,games=2)])
        self.assertEqual(report["invalid_pairs"],1)

    def test_batch_invariance_and_no_cross_pool_rank(self):
        games=self.pair(101,[1.,.5])+self.pair(102,[1.,1.])
        games+=self.pair(103,[0.,1.],replace(self.a,style="tech"),replace(self.b,side=0))
        out=elo.rate(games,latest=2)
        self.assertEqual(out,elo.rate(reversed(games),latest=2))
        self.assertEqual(len(out["rows"]),4)
        self.assertEqual({r["pool"] for r in out["rows"]},{1,2})
        self.assertEqual(max(r["rating"] for r in out["rows"]),1518.)
        self.assertEqual(sum(r["rating"] for r in out["rows"]),6000.)

    def test_pair_threshold_and_new_round_expectation(self):
        rows=[r for i in range(12) for r in self.pair(i,[1.,1.],version=2+i)]
        report=elo.rate(rows,latest=13)
        self.assertFalse(report["rows"][0]["provisional"])
        self.assertLess(report["rows"][0]["rating"],1500+12*12)
        self.assertTrue(elo.rate(rows[:-2],latest=12)["rows"][0]["provisional"])

    def test_missing_receipt_invalidates_both_starts(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp)/"ice-pairs"
            root.mkdir()
            (root/"state.json").write_text(json.dumps(dict(version=1,settings={})))
            games=[dict(policy="a",enemy_policy="b",seed=10,swap=bool(x),score=1.,
                        style="standard",enemy_run="ice-selfplay",enemy_version=1,enemy_side=6,
                        enemy_style="cover",replay=str(x)) for x in range(2)]
            key=elo.tr._stamp(root/"state.json")
            entries=(None,)*(len(elo.tr.FILES)+3)+(key,)
            with patch.object(elo.tr,"_round",return_value=({},games)),                  patch.object(elo.tr,"_paths",return_value=(None,None,None,entries)),                  patch.object(elo,"_verified",side_effect=[True,ValueError("lost evidence")]):
                out=elo.audit(root)
            self.assertEqual((out["invalid_pairs"],out["rated_games"]),(1,0))
