from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import ice_elo
import monitor
import remote_selfplay as rs


class RemoteSchedule(TestCase):
    def test_seeds_countries_and_seats(self):
        used = set()
        for version in range(128):
            games = [rs.fixture(version, version * 32 + i) for i in range(32)]
            seeds = {g["seed"] for g in games}
            self.assertFalse(used & seeds)
            used.update(seeds)
            self.assertEqual(len(seeds), 24 if version else 32)
            mirrors = games[:16] if version else games
            self.assertTrue(all(g["enemy_version"] == version and g["enemy_side"] == 6 for g in mirrors))
            self.assertEqual(sum(g["swap"] for g in mirrors), len(mirrors) // 2)
            if version:
                self.assertEqual({g["enemy_side"] for g in games[16:]}, {0,2,3,4,5,7,8,9})
                for a, b in zip(games[16::2], games[17::2]):
                    self.assertFalse(a["swap"])
                    self.assertEqual(dict(a, swap=True), b)
                    self.assertTrue(0 <= a["enemy_version"] < version)
        with self.assertRaises(ValueError):
            rs.fixture(1, 31)

    def test_only_verified_current_seats_supply_learning_data(self):
        fixed = rs.RemoteLeague.__new__(rs.RemoteLeague)
        for version in (0, 1):
            sha = "new" if version else fixed.initial_policy
            state = dict(version=version, sha256=sha, history=[dict(sha256=sha)] if version else [])
            start = version * 32
            rows = []
            for i in range(start, start + 32):
                g = rs.fixture(version, i)
                row = dict(g, verified=True, policy=sha, enemy_policy=fixed.expected(state, g),
                           seat="p2" if g["swap"] else "p1", telemetry=dict(steps=str(i)),
                           score=1, frames_played=129)
                if g["enemy_version"] == version:
                    row["mirror"] = dict(steps=f"other-{i}", decisions=2, score=0,
                                         seat="p1" if g["swap"] else "p2")
                rows.append(row)
            fixed.validate_selfplay(state, version, start, rows)
            self.assertEqual(sum("mirror" in r for r in rows), 16 if version else 32)
            self.assertEqual(sum(r["games"] for r in monitor._snapshot_scores(rows, version, "ice-remote")), 32)
            for change in [dict(verified=False), dict(telemetry=rows[0]["telemetry"]),
                           dict(mirror=rows[0]["mirror"]), dict(enemy_policy="tampered")]:
                with self.assertRaises(ValueError):
                    fixed.validate_selfplay(state, version, start, rows[:-1] + [dict(rows[-1], **change)])

    def test_dashboard_and_empty_rating(self):
        with TemporaryDirectory() as tmp, patch.object(monitor, "RUNS", Path(tmp).resolve()):
            root = monitor.RUNS / "ice-remote"
            root.mkdir()
            settings = dict(hidden=1536, parameters=7847173, experiment="remote-ice-v1")
            rs.duel.write(root / "state.json", dict(version=0, history=[], settings=settings))
            self.assertEqual(monitor.training_root("training-remote"), root)
            self.assertEqual(monitor.TRAINING_PREFIXES[root.name], "training-remote")
            self.assertTrue(monitor.progress(root)["wide"])
            report = ice_elo.audit(root)
            self.assertEqual(report["unrated"], "Remote v0000")
            self.assertEqual(report["rated_games"], 0)
