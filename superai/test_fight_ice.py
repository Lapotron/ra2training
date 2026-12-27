"""Check offline challenge settings and VERA's native match outcomes."""
from configparser import ConfigParser
import unittest

import fight_ice


class ChallengeTest(unittest.TestCase):
    def test_opposite_starts_and_full_tech(self):
        for reverse in (False, True):
            ini = ConfigParser()
            ini.read_string(fight_ice.scenario(0, reverse, 1234, 2))
            settings = ini["Settings"]
            self.assertEqual(settings.getint("Side"), 0)
            self.assertEqual(ini.getint("HouseCountries", "Multi2"), 6)
            self.assertEqual(settings.getint("TechLevel"), 10)
            self.assertEqual(settings.getint("Credits"), 10000)
            self.assertTrue(settings.getboolean("Superweapons"))
            self.assertFalse(settings.getboolean("OfflineCheats"))
            seats = [ini.getint("SpawnLocations", k) for k in ("Multi1", "Multi2")]
            self.assertEqual(seats, [6, 0] if reverse else [0, 6])

    def test_early_quits_decisive_results_and_draw(self):
        for result, code, frame in (("quit", 0, 59999), ("won", 10, 60000),
                                    ("lost", 11, 7880), ("draw", 12, 60000)):
            raw = dict(mode="single", result=result, exit_code=code, frames=frame)
            self.assertEqual(fight_ice.verdict(raw, code)["result"], result)
            with self.assertRaises(ValueError):
                fight_ice.verdict(raw, code + 1)

    def test_invalid_results(self):
        for result, code, frame in (("draw", 12, 59999), ("quit", 0, 60000),
                                    ("lost", 0, 100), ("disconnected", 13, 100)):
            with self.assertRaises(ValueError):
                fight_ice.verdict(dict(mode="single", result=result, exit_code=code, frames=frame), code)
