from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch
import csv
import train_crush
import crush_drills

import checkpoint_sync as sync
import evaluate_tactics as evaluation
import monitor
import published_selfplay as pub
import tactical_league
import training_replays


class Tactics(TestCase):
    def setUp(self):
        base = Path(self.enterContext(TemporaryDirectory())).resolve()
        self.root = base/"ice-remote-v0047"
        self.source = base/"tactics-seed"/sync.MODEL
        self.root.mkdir()
        spec = pub.RELEASES["v0047"]
        self.state = dict(initial_checkpoint=spec[sync.MODEL], sha256=spec["policy"],
                          settings=dict(experiment="remote-ice-v1", selfplay=True, verify_every_game=True,
                                        side=6, parameters=7847173, batch=32, parent=spec[sync.MODEL],
                                        initial_policy=spec["policy"], book=sync.digest(Path(__file__))),
                          version=0, history=[])
        self.enterContext(patch.object(tactical_league, "TacticalLeague", side_effect=lambda actor, source:
            SimpleNamespace(parent=sync.digest(source), book_sha=sync.digest(source.with_suffix(".book")))))
        self.check = self.enterContext(patch.object(sync, "check_historical"))

    def commit(self):
        v = self.state["version"]+1
        stem = self.root/f"v{v:04d}"
        stem.with_suffix(".bin").write_bytes(f"actor-{v}".encode())
        stem.with_suffix(".book").write_bytes(Path(__file__).read_bytes())
        stem.with_suffix(".pt").write_bytes(f"weights-{v}".encode())
        row = dict(version=v, stage="ppo", episodes=32, ice_games=32, verified_games=32,
                   trajectories=64 if v==1 else 48, sha256=sync.digest(stem.with_suffix(".bin")),
                   book_sha256=self.state["settings"]["book"], updates=1044+v*18)
        games = [dict(verified=True, kind="selfplay", map="ice", policy=self.state["sha256"]) for _ in range(32)]
        stem.with_suffix(".json").write_bytes(sync.encoded(dict(metrics=row, games=games)))
        self.state["history"].append(row)
        self.state.update(version=v, sha256=row["sha256"], book_sha256=row["book_sha256"],
                          checkpoint_sha256=sync.digest(stem.with_suffix(".pt")))
        (self.root/"state.json").write_bytes(sync.encoded(self.state))

    def test_latest_complete_round_is_pinned_once(self):
        self.commit()
        self.commit()
        fixed, spec, meta = pub.tactical_source(None, self.root, self.source, False)
        self.assertEqual((meta["version"], spec["updates"]), (2,1080))
        self.assertEqual(fixed.initial_policy, self.state["sha256"])
        self.commit()
        self.assertEqual(pub.tactical_source(None, self.root, self.source, True)[2], meta)
        self.assertEqual(self.source.read_bytes(), b"weights-2")
        self.check.assert_called_once()
        self.source.write_bytes(b"bad")
        with self.assertRaises(ValueError):
            pub.tactical_source(None, self.root, self.source, True)

    def test_broken_parent_and_missing_pins_cannot_silently_reseed(self):
        with self.assertRaises(ValueError):
            pub.tactical_source(None, self.root, self.source, False)
        self.commit()
        with self.assertRaises(ValueError):
            pub.tactical_source(None, self.root, self.source, True)
        (self.root/"v0001.pt").write_bytes(b"changed")
        with self.assertRaises(sync.SyncError):
            pub.tactical_source(None, self.root, self.source, False)
        self.assertFalse(self.source.exists())

    def test_training_pairs_are_strict_and_guards_are_separate(self):
        root = self.source.parent
        folder = root/"0"
        folder.mkdir(parents=True)
        line = next(crush_drills.fixtures(0)).split()
        fields = "tank foot x y dx dy n depth width stance method kills hp first cost arrived".split()
        attack = line + [0, 0, 350, 129, 1., 0]
        move = line + [1, 1, 380, 35, .5, 1]
        def read(rows):
            with (folder/"paired.csv").open("w", newline="") as f:
                csv.writer(f).writerows([fields, *rows])
            with patch.object(train_crush, "ROOT", root):
                return list(train_crush.examples(0))
        self.assertEqual(read([attack, move])[0][1:], (.5, 1, 30))
        for bad in ([move, attack], [attack], [attack, move]*2, [attack, attack]):
            with self.assertRaises(ValueError):
                read(bad)
        self.assertTrue(set(crush_drills.guard_fixtures(0)).isdisjoint(crush_drills.fixtures(0)))

    def test_monitor_and_replay_discovery(self):
        name = "ice-remote-tactics"
        self.assertIn(name, sync.LEAGUES)
        self.assertEqual(monitor.TRAINING_PREFIXES[name], "training-tactics")
        self.assertIn(name, training_replays.PAIRED_RUNS)

    def test_no_partial_or_unverified_panels(self):
        rows = [dict(seed=s, side=side, swap=swap, variant=variant,
                     verified=True, score=.5 if variant else 0.)
                for s,side,swap,variant in evaluation.fixtures(123,16)]
        self.assertEqual(len(rows), 192)
        self.assertEqual(evaluation.report(rows)["total"]["improved"], 96)
        for bad in (rows[:-1], rows+[rows[0]], [dict(rows[0], verified=False), *rows[1:]]):
            with self.assertRaises(ValueError):
                evaluation.report(bad)
