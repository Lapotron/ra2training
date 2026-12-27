"""Frame limits and plan immutability, with a stub engine and no games."""
from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import field_trials as trial


class FieldTrialLimits(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name).resolve()
        model, self.actor, self.book = root / 'model.bin', root / 'actor.exe', root / 'book'
        self.engine = Mock()
        self.engine.run.side_effect = RuntimeError('stopped at launch')
        self.enterContext(patch.multiple(trial, ROOT=root, MODEL=model, BOOK=self.book,
                                       register=Mock(), setup=Mock(return_value=({}, {})),
                                       digest=Mock(return_value='fixed')))
        self.enterContext(patch.object(trial.match_slots, 'slot', return_value=nullcontext(0)))
        self.enterContext(patch.multiple(trial.sim_host, settings=Mock(return_value=None),
                                       runner_for=Mock(return_value=self.engine)))
        self.games = trial.schedule(0, 'practice')[:1]
        self.enterContext(patch.object(trial, 'schedule', return_value=self.games))
        trial.write(model.with_suffix('.json'), {'metrics': {'sha256': 'fixed', 'book_sha256': 'fixed'}})
        self.root = root / 'practice-0-test'
        self.path = self.root / 'plan.json'

    def launch(self):
        trial.run(self.actor, 'test', 'practice', workers=1, book=self.book)

    def test_fresh_and_resumed_launch_explicit_60k(self):
        for _ in range(2):
            with self.assertRaisesRegex(RuntimeError, 'stopped at launch'):
                self.launch()
            self.assertEqual(self.engine.run.call_args.kwargs['frames'], 60000)
            self.assertEqual(trial.load(self.path)['limit'], 60000)
        self.assertEqual(self.engine.run.call_count, 2)

    def test_old_receipts_keep_their_limit_and_cannot_mix(self):
        with self.assertRaisesRegex(RuntimeError, 'stopped at launch'):
            self.launch()
        plan = trial.load(self.path)
        self.assertEqual(trial._limit({}), 60000)
        plan['limit'] = 50000
        trial.write(self.path, plan)
        before = self.path.read_bytes()
        self.assertEqual(trial._limit(plan), 50000)
        self.engine.reset_mock()
        with self.assertRaisesRegex(ValueError, 'new field trial label'):
            self.launch()
        folder = self.root / trial.label(self.games[0])
        folder.mkdir()
        trial.write(folder / 'receipt.json', {'score': 1})
        with patch.object(trial, 'validate', return_value={'score': 1}) as validate:
            self.launch()
        self.assertEqual(validate.call_args.args[2], plan)
        self.assertEqual(self.path.read_bytes(), before)
        self.engine.run.assert_not_called()

    def test_unsupported_limits_fail(self):
        for limit in (128, 50100, 60000.0, '50000', None):
            with self.assertRaises(ValueError):
                trial._limit({'limit': limit})


if __name__ == '__main__':
    unittest.main()
