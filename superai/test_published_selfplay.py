from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import checkpoint_sync
import ice_elo
import monitor
import published_selfplay as pub


class PublishedLeague(TestCase):
    def test_pinned_start_and_resume_are_separate(self):
        previous = pub.league.OUT, pub.league.SEED
        with TemporaryDirectory() as tmp, patch.object(monitor, "RUNS", Path(tmp).resolve()):
            for version, spec in pub.RELEASES.items():
                root = monitor.RUNS / ("ice-remote-" + version)
                source = monitor.RUNS / ("hf-" + version) / "ice-8m.pt"
                args = SimpleNamespace(version=version, no_monitor=True, minutes=480, workers=32, rounds=128)
                actor = Path(__file__)
                fixed = SimpleNamespace(parent=spec["ice-8m.pt"], initial_policy=spec["policy"])
                def exercise(config):
                    self.assertEqual(pub.league.OUT, root)
                    self.assertEqual(config.seed, spec["seed"])
                    self.assertEqual(pub.league.fixture(0, 0)["enemy_run"], root.name)
                    self.assertEqual((config.batch, config.workers, config.minutes), (32, 32, 480))
                    self.assertEqual(config.init, None if config.resume else source)
                    self.assertEqual(config.out, root)
                with (patch.object(pub, "prepare", return_value=fixed),
                      patch.object(pub.ice_start, "check") as check,
                      patch.object(pub.train, "train", side_effect=exercise) as trainer):
                    pub.start(args, actor, root, source)
                    self.assertFalse(trainer.call_args.args[0].resume)
                    root.mkdir()
                    settings = dict(experiment="remote-ice-v1", hidden=1536, parameters=7847173,
                                    initial_policy=spec["policy"])
                    state = dict(version=0, settings=settings, initial_checkpoint=fixed.parent, history=[])
                    pub.duel.write(root / "state.json", state)
                    pub.start(args, actor, root, source)
                    self.assertTrue(trainer.call_args.args[0].resume)
                    check.assert_called_once_with(actor, source, "cuda", spec["seed"])
                    self.assertEqual((pub.league.OUT, pub.league.SEED), previous)
                    self.assertIn(root.name, checkpoint_sync.LEAGUES)
                    self.assertEqual(monitor.training_root(monitor.TRAINING_PREFIXES[root.name]), root)
                    self.assertTrue(monitor.progress(root)["wide"])
                    self.assertEqual(ice_elo.audit(root)["rated_games"], 0)
                    pub.duel.write(root / "state.json", dict(state, initial_checkpoint="different"))
                    with self.assertRaises(ValueError):
                        pub.start(args, actor, root, source)
                    self.assertEqual(trainer.call_count, 2)
