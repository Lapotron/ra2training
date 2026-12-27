from pathlib import Path
import unittest
from league_pilot import COLUMN_ARGS, SQUAD_ARGS, squad_players
from squad_compare import tally


def tank(frame, actor, x, target="", kind="HTNK"):
    return dict(frame=str(frame), tank=actor, x=str(x), y="40", command="attack" if target else "continue",
                target=target, target_type=kind)


class FormationChecks(unittest.TestCase):
    def test_cutoff_and_focus_are_local(self):
        rows=[tank(16,"a",60,"foe","MGTK"),tank(16,"b",62,"foe","MGTK"),
              tank(16,"c",74,"other"),tank(32,"a",61,"foe"),tank(48,"d",75)]
        r=tally(rows,(40,40),48)
        self.assertEqual((r["forward"],r["isolated"],r["split"]), (4,2,1))
        self.assertEqual((r["focus_ticks"],r["focus_orders"],r["mirage_orders"]), (1,2,2))
        self.assertEqual((r["multi_attack_ticks"],r["supported_attacks"]), (1,2))

    def test_alias_reuse(self):
        rows=[tank(16,"a",60,"foe"),tank(32,"b",62,"foe")]
        self.assertEqual(tally(rows,(40,40),48)["focus_ticks"],0)
        with self.assertRaises(ValueError):
            tally(rows[::-1],(40,40),48)
        with self.assertRaises(ValueError):
            tally([rows[0]]*2,(40,40),48)

    def test_squad_policy_mirrored_only_for_self_play(self):
        for kind in ("self","past","script","brutal","easy","medium"):
            p,q = squad_players(dict(kind=kind),Path("case"),(dict(args=[]),dict(args=[])))
            self.assertEqual(p["args"][:-2],list(SQUAD_ARGS))
            self.assertEqual(q["args"][:-2],list(SQUAD_ARGS) if kind=="self" else [])
            if kind=="self":
                self.assertNotEqual(p["args"][-1],q["args"][-1])
            else:
                self.assertFalse(q["args"])

    def test_column_leaves_vehicle_production_with_the_policy(self):
        p,q=squad_players(dict(kind="self"), Path("case"), (dict(args=[]),dict(args=[])), COLUMN_ARGS)
        for seat in (p,q):
            self.assertNotIn("--tank-priority",seat["args"])
            self.assertIn("--squads",seat["args"])
            self.assertIn("--contact-guard",seat["args"])
        with self.assertRaises(ValueError):
            squad_players(dict(kind="self"), Path("case"), (dict(args=[]),dict(args=[])), ["--other"])
