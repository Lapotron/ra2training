"""Synthetic v7 fixtures. No player files or VERA installation required."""
import struct
import unittest

import human_ice as h


def record(code,owner=0):
    r=bytearray(111)
    r[0],r[2]=code,owner
    return r


def envelope(r,t=1):
    return dict(owner=r[2],execute_tick=t-1,payload={"SynchronizedRecord":{"record":list(r)}})


def attack(actor,target,t=1):
    r=record(4)
    struct.pack_into("<iBBBiB",r,7,actor,52,1,0,target,52)
    return envelope(r,t)


class TestHuman(unittest.TestCase):
    def test_registry(self):
        types=h.registries("[BuildingTypes]\n0=A\n3=B ; comment\n;4=C\n56=a\n58=D\n[VehicleTypes]\n1=V")
        self.assertEqual(types[7],["A","B","D"])
        self.assertEqual(h.selector(types,40,0),"V")
        for i in (-1,3):
            with self.assertRaises(ValueError):
                h.selector(types,7,i)

    def test_selector_and_mobile(self):
        produce=record(14)
        struct.pack_into("<ii",produce,7,7,0)
        place=record(11)
        struct.pack_into("<iiIhh",place,7,6,0,0,18,19)
        auto=record(11)
        struct.pack_into("<ii",auto,7,1,-1)
        cancel=bytearray(produce)
        cancel[0]=46
        data=dict(ticks=[dict(tick=1,commands=[envelope(r) for r in [produce,place,auto,cancel,record(14,14)]])])
        events,summary=h.collect(data,0,{7:["NATECH"]})
        self.assertEqual(summary["produce_requests"],{"NATECH":1})
        self.assertEqual(summary["placement_attempts"],{"NATECH":1})
        self.assertEqual((events[1]["x"],events[1]["y"]),(18,19))
        self.assertEqual((events[2]["action"],events[2]["type"]),("release","vehicle"))
        self.assertEqual(events[3]["action"],"cancel_all")
        self.assertEqual(summary["commands"],4)

    def test_commands(self):
        plan=record(55)
        plan[11:14]=bytes((4,2,1))
        struct.pack_into("<iB",plan,15,10,52)
        struct.pack_into("<ii",plan,31,99,2)
        data=dict(ticks=[dict(tick=1,commands=[attack(99,10),attack(2,10),attack(2,10),envelope(plan)]),
                         dict(tick=2,commands=[attack(2,11,2),attack(99,11,2),attack(77,12,2)])])
        events,s=h.collect(data,0,{})
        self.assertEqual(s["group_commands"]["attack"],dict(ordinary_batches=3,actors=5,multiple=2,four_or_more=0))
        self.assertEqual([e["actors"] for e in events],[2,2,2,1])
        self.assertEqual((s["repeated_party_attacks"],s["repeated_party_targets"]),(2,2))
        self.assertTrue(all(set(e).issubset(h.COLUMNS) for e in events))
        self.assertNotIn("99",str(events))

    def test_corrupt_envelope(self):
        for r in (record(14,14),record(14)[:-1]):
            cmd=envelope(r)
            cmd["owner"]=0
            with self.assertRaises(ValueError):
                h.collect(dict(ticks=[dict(tick=1,commands=[cmd])]),0,{})

    def test_receipt(self):
        data=dict(ticks=[dict(tick=1),dict(tick=1,state_hash=4)],
                  ending=dict(state_hash=4,terminal_score_snapshot={}))
        ok=dict(ticks=2,checked_hashes=1,final_tick=1,final_state_hash=4,terminal_score_snapshot={})
        h.check(data,ok)
        for key in ok:
            with self.assertRaises(ValueError):
                h.check(data,dict(ok,**{key:13}))

    def test_seat_identity_and_routing(self):
        slot=dict(country=6,country_random=False,start_position={"Position":6})
        options={k:True for k in ("shroud","short_game","crates","super_weapons","ally_change_allowed",
                                  "fog_of_war","starting_credits","unit_count")}
        opponent=dict(country=8,raw_slot_index=7,start_position={"Position":0},difficulty="Hard")
        b=dict(kind="skirmish",mode={"class":"Battle"},humans=[dict(slot=slot)],local_player_index=0,
               opponents=[opponent],original_ai_slots=[7],options=options,personal_rules={"building_production_queue":True},
               admitted=dict(view={"current_house":11},start_slot_houses={"6":11,"0":12}))
        rows=[dict(owner=12,survived=False),dict(owner=11,country=1,survived=True,kills=31,losses=12,built=28)]
        data=dict(ticks=[dict(tick=102)],ending={"terminal_score_snapshot":{"rows":rows}},
                  header=dict(version=7,map_name="XMP32S8.MAP",rules_hash=h.BATTLE_RULES,tick_hz=45,seed=2),
                  startup=dict(version=6,map_sha256=h.ICE_SHA,blueprint=b))
        s=h.scenario(data)
        self.assertEqual((s["owner"],s["start"],s["country"],s["won"]),(11,6,6,True))
        self.assertFalse(s["benchmark_eligible"])
        options["shroud"]=False
        with self.assertRaises(ValueError):
            h.scenario(data)
        options["shroud"]=True
        data["header"]["rules_hash"]=0
        with self.assertRaises(ValueError):
            h.scenario(data)
