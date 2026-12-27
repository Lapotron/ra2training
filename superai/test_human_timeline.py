"""Offline chapter tests on fabricated command labels."""
import unittest
from unittest.mock import patch

from human_timeline import defense_sequence, group_chapters


def placement(frame, kind, x, y):
    return dict(frame=frame, action="place", type=kind, x=x, y=y)


class TimelineTests(unittest.TestCase):
    def test_defense_chapters_follow_orders_and_coordinates(self):
        events = [placement(30, "NAPOWR", 10, 20), placement(80, "NAWALL", 12, 20),
                  placement(85, "NAWEAP", 16, 18), placement(88, "NAWALL", 18, 15),
                  placement(95, "NABNKR", 20, 16), placement(150, "TESLA", 60, 20),
                  placement(185, "NAREFN", 63, 24)]
        self.assertEqual(defense_sequence(events),
                         dict(walls=[80], bunker=95, tesla=150, refinery=185, power=30,
                              distance=50, gap=5.0))
        self.assertIsNone(defense_sequence(events[:1]+events[2:]))  # only a late wall
        self.assertIsNone(defense_sequence(events[:-1]))
        self.assertIsNone(defense_sequence(events[:-1]+[placement(185, "NAREFN", 70, 55)]))
        events[-1]["action"]="produce"
        self.assertIsNone(defense_sequence(events))

    @patch("human_tactics.regroup_sequences")
    def test_return_link_requires_all_actors_and_direct_order(self, find):
        row=dict(size=9, attack=12, move=None, enter=34, returning=9,
                 next_attack=90, next_size=15, other="not public")
        find.return_value=[row]
        events=[dict(frame=12, action="attack", actors=9),
                dict(frame=34, action="enter", actors=9),
                dict(frame=90, action="attack", actors=15)]
        basic = dict(size=9, attack=12, enter=34)
        self.assertEqual(group_chapters({}, 0, events), [dict(basic,next_attack=90,next_size=15)])
        row["returning"]=8
        self.assertEqual(group_chapters({}, 0, events), [basic])
        row["returning"]=9
        events[-1]["planned"]=1
        self.assertEqual(group_chapters({}, 0, events), [basic])
        events[0]["planned"]=1
        self.assertEqual(group_chapters({}, 0, events), [])


if __name__=="__main__":
    unittest.main()
