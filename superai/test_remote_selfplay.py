from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import ice_elo
import monitor
import remote_selfplay as rs


class RemoteSchedule(TestCase):
    def test_default_launch_uses_32_workers_and_separate_history(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            self.assertEqual(rs.OUT.name, "ice-remote-v0036")
            old = root / "ice-remote"
            old.mkdir()
            rs.duel.write(old / "state.json", dict(version=2, history=[], settings=dict(hidden=1536, parameters=7847173)))
            fixed = rs.RemoteLeague.__new__(rs.RemoteLeague)
            fixed.parent = "99da084ad4a84bec7df69a1503bdc88921092ceca65a3dba5a33e7a3ac30df90"
            fixed.book_sha = "fa79e67b68167e925c538012558325c31fc3af7bdba295d0932fb62ceec2009c"
            with (patch.object(rs.arena, "RUNTIME", root), patch.object(rs.duel, "RUNS", root),
                  patch.object(rs, "OUT", root / rs.OUT.name), patch.object(monitor, "RUNS", root),
                  patch("sys.argv", ["remote_selfplay.py", "--actor", __file__]),
                  patch.object(rs.torch.cuda, "is_available", return_value=True),
                  patch.object(rs.torch, "set_num_threads"), patch.object(rs.shutil, "disk_usage") as disk,
                  patch.object(rs, "RemoteLeague", return_value=fixed), patch.object(rs.train, "train") as train):
                disk.return_value.free = 50 * 2**30
                rs.main()
                args = train.call_args.args[0]
                self.assertEqual((args.workers, args.batch, args.minutes), (32, 32, 480))
                self.assertEqual(args.init, root / "hf-v0036/ice-8m.pt")
                self.assertFalse(args.resume)
                self.assertEqual(monitor.training_root("training-remote"), old)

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
            self.assertEqual(sum(r["games"] for r in monitor._snapshot_scores(rows, version, "ice-remote-v0036")), 32)
            for change in [dict(verified=False), dict(telemetry=rows[0]["telemetry"]),
                           dict(mirror=rows[0]["mirror"]), dict(enemy_policy="tampered")]:
                with self.assertRaises(ValueError):
                    fixed.validate_selfplay(state, version, start, rows[:-1] + [dict(rows[-1], **change)])

    def test_dashboard_and_empty_rating(self):
        with TemporaryDirectory() as tmp, patch.object(monitor, "RUNS", Path(tmp).resolve()):
            root = monitor.RUNS / "ice-remote-v0036"
            root.mkdir()
            settings = dict(hidden=1536, parameters=7847173, experiment="remote-ice-v1")
            rs.duel.write(root / "state.json", dict(version=0, history=[], settings=settings))
            self.assertEqual(monitor.training_root("training-remote36"), root)
            self.assertEqual(monitor.TRAINING_PREFIXES[root.name], "training-remote36")
            self.assertTrue(monitor.progress(root)["wide"])
            report = ice_elo.audit(root)
            self.assertEqual(report["unrated"], "Remote36 v0000")
            self.assertEqual(report["rated_games"], 0)
