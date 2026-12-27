"""Contracts for the survey, independent map training and rating streams."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import hashlib

import map_memory as memory
import map_league as league
import training_replays as tr
import ice_elo as elo


class MapTests(unittest.TestCase):
    def setUp(self):
        self.root=Path(self.enterContext(TemporaryDirectory())).resolve()

    def survey(self,name,rows):
        file = self.root/name
        file.write_text(memory.MAGIC+"\n"+rows,encoding="ascii")
        return file

    def test_multiple_maps_reversed_sightings_and_dedup(self):
        a=self.survey("a","11 90 110 10 90 3 0\n11 90 110 11 91 0 2\n")
        b=self.survey("b","11 90 110 11 91 0 0\n12 90 110 11 91 1 1\n")
        data,n=memory.merge([a,b])
        self.assertEqual(n,3)
        self.assertEqual(memory.merge([b,a,a]),(data,n))
        self.assertIn(b"11 90 110 11 91 0 2",data)
        with self.assertRaises(ValueError):
            memory.merge([a,self.survey("c","11 90 110 11 91 2 2\n")])

    def test_reject_bad_survey_or_missing_proof(self):
        for raw in ("0 90 110 11 91 0 1","1 90 110 512 0 1 2","1 90 110 2 3 16 1","1 90 110 2 3 0 3"):
            with self.assertRaises(ValueError):
                memory.merge([self.survey("bad",raw)])
        with self.assertRaises(FileNotFoundError):
            memory.remember([self.root],self.root/"profiles")
        self.assertIsNone(memory.current(self.root/"profiles"))

    def test_trust_verified_player_observations_only(self):
        file=self.survey("map.survey","11 90 110 10 90 3 0\n")
        cfg=dict(shroud=True,bots=dict(Learner=dict(args=["--map-policy","--map-survey",str(file)])))
        (self.root/"duel.json").write_text(json.dumps(cfg))
        (self.root/"verify.log").write_text("sample")
        proof=dict(verified_at_return=True,fault=None,config=memory.digest(self.root/"duel.json"),
                   verification=memory.digest(self.root/"verify.log"),state="x",actors=dict(Learner="A"),seed=45)
        (self.root/"battle-host.json").write_text(json.dumps(proof))
        receipt=dict(verified=True,mode="map",state="x",actor="A",seed=45,survey=memory.digest(file))
        (self.root/"receipt.json").write_text(json.dumps(receipt))
        root=self.root/"profiles"
        first=memory.remember([self.root],root)
        self.assertEqual(first,memory.current(root))
        self.assertEqual(first.stem,hashlib.sha256(first.read_bytes()).hexdigest())
        file.write_text("changed")
        with self.assertRaises(ValueError):
            memory.remember([self.root],root)
        self.assertEqual(first,memory.current(root))
        first.write_text("changed")
        with self.assertRaises(ValueError):
            memory.current(root)

    def test_balanced_skill_and_no_seed_overlap(self):
        all_seeds=set()
        for v in range(10):
            cases=[league.fixture(v,i) for i in range(v*32,v*32+32)]
            seeds={g["seed"] for g in cases}
            self.assertFalse(all_seeds & seeds)
            all_seeds.update(seeds)
            self.assertEqual(len(seeds),24)
            self.assertEqual(sum(g["surveyed"] for g in cases),16)
            self.assertEqual(sum(g["surveyed"] for g in cases[:16]),8)
            self.assertEqual({g["enemy_side"] for g in cases[16:]},set(league.country.COUNTRIES))
            for i in range(16,32,2):
                a,b=cases[i:i+2]
                self.assertFalse(a["swap"])
                self.assertEqual(dict(a,swap=True),b)
                self.assertTrue(tr.snapshot_label(a["enemy_run"],a["enemy_version"],v,"ice-map",a["enemy_side"]))
            self.assertEqual({g["map"] for g in cases},{"ice"})

    def test_new_branch_never_combines_ratings(self):
        root=self.root/"ice-map"
        root.mkdir()
        self.assertEqual(elo.audit(root)["unrated"],"Map v0000")
        self.assertEqual(elo.audit(root)["rated_games"],0)
        with self.assertRaises(ValueError):
            tr.snapshot_label("ice-map",1,1,"ice-pairs")


if __name__=="__main__":
    unittest.main()
