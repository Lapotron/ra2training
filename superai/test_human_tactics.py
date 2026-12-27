"""Offline link tests with synthetic owner commands."""
import unittest
from struct import pack_into

from human_tactics import transport_sequence, regroup_sequences


def command(frame, source, mission, destination=0, owner=0, planned=False):
    record = bytearray(111)
    record[0], record[2] = (9 if mission is None else 4), owner
    pack_into("<iB", record, 7, source, 52)
    if mission is not None:
        record[12] = mission
        record[29] = int(planned)
        pack_into("<iB", record, 14 if mission == 1 else 19, destination, 11 if mission == 2 else 52)
    return {"tick": frame, "commands": [{"owner": owner,
            "payload": {"SynchronizedRecord": {"record": list(record)}}}]}


def journey():
    return [command(5, 117, 7, 208), command(9, 208, 2, 101005),
            command(10, 208, 1, 309), command(11, 208, 2, 100005),
            command(12, 208, None), command(15, 117, 8, 309)]


class TacticsTests(unittest.TestCase):
    @staticmethod
    def party(frame, mission, ids, target=900, **kwargs):
        records=[command(frame, actor, mission, target, **kwargs)["commands"][0] for actor in ids]
        return dict(tick=frame, commands=records)

    def test_full_regroup_after_partial_return(self):
        party=range(370,375)
        ticks=[self.party(3,7,[10]),self.party(10,1,party),self.party(11,2,party),
               self.party(12,2,party),self.party(15,7,party),self.party(16,1,range(370,374)),
               self.party(20,1,range(369,377))]
        self.assertEqual(regroup_sequences(dict(ticks=ticks),0),[
            dict(size=5,attack=10,move=12,enter=15,prior_enters=1,
                 next_attack=20,returning=5,next_size=8)])

    def test_regroup_requires_own_continuous_party_and_one_object(self):
        party=range(370,375)
        a=self.party(10,1,party)
        m=self.party(11,2,party)
        e=self.party(15,7,party)
        for orders in ([a,e], [a,m,self.party(15,7,party,owner=1)], [a,self.party(11,2,party,planned=True),e],
                       [a,m,self.party(13,1,[371]),e], [a,m,self.party(15,7,range(371,376))],
                       [a,m,self.party(15,7,party,370)], [a,m,self.party(15,7,[370,371]),self.party(15,7,[372,373,374],901)]):
            self.assertFalse(regroup_sequences(dict(ticks=orders),0))
        self.assertIsNone(regroup_sequences(dict(ticks=[a,m,e]),0)[0]["next_attack"])

    def test_links_and_exports_only_frames(self):
        ticks = journey()
        ticks.insert(2, command(9, 404, 8, 701))
        self.assertEqual(transport_sequence(dict(ticks=ticks), 0),
                         dict(enter=5, moves=[9, 11], attack=10, deploy=12, capture=15))

    def test_requires_matching_actors_targets_and_current_commands(self):
        for index, other in [(0, command(5, 117, 7, 888)), (1, command(9, 208, 2, 222, planned=True)),
                             (2, command(10, 208, 1, 809)), (2, command(10, 218, 1, 309)),
                             (4, command(12, 218, None)), (5, command(15, 777, 8, 309)),
                             (5, command(15, 117, 8, 309, owner=1))]:
            with self.subTest(index=index, command=other):
                ticks = journey()
                ticks[index] = other
                self.assertIsNone(transport_sequence(dict(ticks=ticks), 0))

    def test_partial_and_interrupted_orders(self):
        self.assertIsNone(transport_sequence(dict(ticks=journey()[:-1]), 0))
        for index, order in [(2, command(9, 117, 1, 209)), (5, command(13, 208, 1, 206))]:
            ticks = journey()
            ticks.insert(index, order)
            self.assertIsNone(transport_sequence(dict(ticks=ticks), 0))


if __name__ == "__main__":
    unittest.main()
