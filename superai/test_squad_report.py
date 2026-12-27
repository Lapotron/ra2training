"""Synthetic player-visible fixtures. No actors, matches or replay launches."""
import json
from pathlib import Path
import struct
from tempfile import TemporaryDirectory
import unittest

import squad_report as report


def attack(actor, target, owner=0):
    return dict(owner=owner, payload=dict(Attack=dict(attacker_id=actor, target_id=target)))


class SquadTests(unittest.TestCase):
    def test_formation_and_truncation(self):
        data = report.formation([
            (0, (1, 1), 0, [], [], True),
            (128, (1, 1), 1, [(17, 1)], [], True),
            (256, (1, 1), 3, [(17, 1), (2, 1), (2, 3)], [(24, 1)], False),
            (384, (1, 1), 3, [(17, 1), (23, 1), (29, 1)], [(40, 1)], True),
            (512, (1, 1), 4, [(55, 1)], [(55, 1)], True),
        ])
        self.assertEqual(data["samples"], 5)
        self.assertEqual((data["peak"], data["largest_group"]), (4, 3))
        self.assertEqual((data["with_tanks"],data["complete_tanks"],data["complete_foes"]), (4,3,2))
        self.assertEqual(data["first_contact"], dict(frame=256, roster=3, near=1,
                                                    largest_group=1, complete_foes=False))
        self.assertEqual(data["away"], dict(observations=5, alone=2, split=1, grouped_3plus=3))
        self.assertEqual(data["first_away"], 128)
        self.assertEqual(data["first_three_away"], 384)
        self.assertEqual(data["farthest"], 28)

    def test_stationary_defense_does_not_advance(self):
        data = report.formation([(0,(5, 5),2,[(5, 5),(6, 6)],[(9,9)],True)])
        self.assertIsNone(data["first_away"])
        self.assertEqual(data["away"]["observations"], 0)
        self.assertEqual(data["contact"]["observations"], 2)
        self.assertEqual(data["first_contact"]["frame"], 0)

    def test_last_direct_order_one_vote_per_actor_and_tick(self):
        result = report.replay_orders([
            dict(tick=73, commands=[attack(3,5), attack(3,5), attack(4,5,1)]),
            dict(tick=89, commands=[attack(4,5), attack(8,3), dict(owner=0,payload={"Move":{}})]),
            dict(tick=105, commands=[attack(3,7), attack(3,5), attack(4,5), attack(6,5)]),
        ])
        self.assertEqual(result, dict(first=73, orders=6, ticks=3, multi_ticks=2,
                                     shared_ticks=1, shared_orders=3, peak_same_target=3))

    def test_tank_focus_and_continuation(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "tanks.csv"
            path.write_text("frame,tank,x,y,command,current,target\n"
                            "128,HTNK,1,1,attack,,a\n"
                            "128,APOC,3,1,continue,a,a\n"
                            "144,HTNK,1,1,attack,,b\n"
                            "144,HTNK,13,1,attack,,b\n"
                            "160,HTNK,1,1,continue,a,b\n"
                            "160,APOC,3,1,attack_march,,a\n")
            metrics = report.tank_orders(path)
            self.assertEqual(metrics["issued"]["shared_ticks"], 1)
            self.assertEqual(metrics["targeting"]["shared_ticks"], 2)
            self.assertEqual(metrics["directed"]["split"], 2)
            self.assertEqual(metrics["callbacks"], 3)

    def test_real_layout_and_hash_guard(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            info = dict(seed=123, map="XMP32S8.MAP")
            def save(path, data):
                file = folder/path
                file.parent.mkdir(parents=True, exist_ok=True)
                file.write_text(json.dumps(data))
            save("duel.json", dict(info, rally=[100,100]))
            save("match/engine/round-1.json", dict(info, seats=[
                dict(side=6, name="Learner", startWaypoint=6),
                dict(side=0, nativeAi=True, startWaypoint=0)], maxFrames=50000, intervalFrames=16))
            save("match/results.jsonl", dict(seed=123, winner="p2", nativeBrutalVerified=True,
                faults=None, timingFault=False, bots=dict(p1="Learner",p2="native-brutal"),
                stateHash="1a", gameTimeFrames=225))
            replay = dict(header=dict(seed=123,map_name=info["map"]),ending=dict(state_hash=26),ticks=[])
            save("match/replays/round-1.json", replay)
            first, second = [0.0]*4658,[0.0]*4658
            first[32] = 1  # MCV at (100,100)
            second[0] = 128/30000
            second[13] = .1
            second[32:40] = [1,.2,0,1,0,0,0,1]
            second[17:20] = [.1,.1,.1]
            second[288:312] = [-1,.2,0,1,0,1,0,0, -1,.2,0,1,1,0,0,0, -1,.2,0,1,0,0,1,0]
            path = folder/"steps.dat"
            path.write_bytes(b"RA2TRA01"+struct.pack("<9316f",*first,*second))
            summary = report.summarize(folder)
            self.assertEqual(summary["start"], 6)
            self.assertEqual(summary["formation"]["farthest"],20)
            self.assertIsNone(summary["formation"]["first_contact"])
            save("match/replays/round-1.json", dict(replay,ending=dict(state_hash=28)))
            with self.assertRaises(ValueError):
                report.summarize(folder)
            save("match/replays/round-1.json",replay)
            path.write_bytes(path.read_bytes()[:-1])
            with self.assertRaises(ValueError):
                report.summarize(folder)


if __name__ == "__main__":
    unittest.main()
