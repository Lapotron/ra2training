"""Only synthetic CPU episodes and temporary files. No campaign or game loads."""
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch

import economy_teacher as et
import learner


@torch.no_grad()
def episode(net, n=5):
    x = np.random.default_rng(n).normal(0, .1, (n, learner.FEATURES)).astype("f")
    x[:, 0] = np.arange(n)*128/30000
    x[:, 1] = .5
    mask = np.ones((n, 4, 3), dtype=bool)
    mask[:, 2, 0] = False
    actions = np.tile([0, 1, 2, 1], (n, 1))
    logits, values, _ = net.model(torch.from_numpy(x).unsqueeze(0))
    logp, _ = learner.action_stats(logits[0], torch.from_numpy(mask), torch.from_numpy(actions))
    return dict(x=x, mask=mask, a=actions, value=values[0].numpy(), logp=logp.numpy(),
                expert=np.resize([1, 2, -1], n), equivalent=np.resize([2, 6, -1], n))


def cash(ep, path, frames, corrupt=None):
    with path.open("w", newline="") as f:
        out = csv.writer(f)
        out.writerow(et.COLUMNS)
        for tick in range((frames+15)//16):
            row = dict.fromkeys(et.COLUMNS, "0")
            i = tick//8
            row.update(frame=tick*16, credits=2500, decision=ep["a"][i, 0],
                       expert=ep["expert"][i] if not tick%8 else 0,
                       equivalent=ep["equivalent"][i] if not tick%8 else 1)
            if corrupt and tick == corrupt[0]:
                row[corrupt[1]] = corrupt[2]
            out.writerow(row[k] for k in et.COLUMNS)


class EconomyTeacherTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.model = self.root/"v0087.pt"
        self.output = self.root/"imitation"
        self.net = learner.Learner("cpu", seed=47)
        self.net.save(self.model)
        self.net.export(self.model.with_suffix(".bin"))

    def test_partial_final_window_and_no_future_labels(self):
        ep = episode(self.net)
        trace = self.root/"cash.csv"
        cash(ep, trace, 549)
        labels, groups = et.load_labels(trace, ep, 549)
        np.testing.assert_array_equal(labels, ep["expert"])
        np.testing.assert_array_equal(groups, ep["equivalent"])
        for frames in (529, 561):
            with self.assertRaises(ValueError):
                et.load_labels(trace, ep, frames)

    def test_reject_stale_frames_credits_or_sampled_choice(self):
        ep = episode(self.net)
        trace = self.root/"cash.csv"
        for corruption in [(3, "frame", 32), (8, "credits", 2300), (12, "decision", 1)]:
            cash(ep, trace, 549, corruption)
            with self.assertRaises(ValueError):
                et.load_labels(trace, ep, 549)
        ep["x"][1, 0] += .1
        with self.assertRaisesRegex(ValueError, "clock"):
            et.load_labels(trace, ep, 549)

    def test_cannot_teach_unsupported_or_indistinguishable_commands(self):
        ep = episode(self.net, 1)
        for label, group in [(1, 4), (1, -1), (-1, 2), (1, 7), (0, 0), (3, 8), (1.5, 2)]:
            with self.assertRaises(ValueError):
                et._targets(ep, [label], [group])
        ep["mask"][0, 0, 2] = False
        for group in (3, 6):
            with self.assertRaises(ValueError):
                et._targets(ep, [1], [group])

    def test_marginal_likelihood_does_not_choose_between_equivalent_orders(self):
        logp = torch.tensor([[.1,.2,.7], [.1,.6,.3]]).log()
        group = torch.tensor([[False,True,True]]*2)
        torch.testing.assert_close(et._nll(logp, group), -torch.full((2,), .9).log())

    def test_fit_only_economy_and_preserve_original_and_output(self):
        episodes = [episode(self.net, n) for n in (5, 67)]
        prior = et.digest(self.model)
        stats = et.fit(self.model, episodes, self.output, epochs=10)
        self.assertEqual(et.digest(self.model), prior)
        self.assertEqual(stats["labeled"], 49)
        self.assertEqual(stats["leave_one_game_out"]["n"], 49)
        self.assertLess(stats["after"]["nll"], stats["before"]["nll"])
        self.assertLessEqual(stats["mean_kl"], et.KL_BUDGET)
        self.assertEqual(stats, json.loads((self.output/"stats.json").read_text()))
        candidate = et._behavior(self.output/"candidate.pt")
        for name, tensor in self.net.model.state_dict().items():
            current = candidate.model.state_dict()[name]
            if name.startswith("out."):
                self.assertFalse(torch.equal(current[:3], tensor[:3]))
                current, tensor = current[3:], tensor[3:]
            self.assertTrue(torch.equal(current, tensor), name)
        with self.assertRaisesRegex(ValueError, "new candidate"):
            et.fit(self.model, episodes, self.output)

    def test_no_controllable_rows_yields_no_candidate(self):
        ep = episode(self.net)
        ep["expert"].fill(-1)
        ep["equivalent"].fill(-1)
        with self.assertRaisesRegex(ValueError, "controllable"):
            et.fit(self.model, [ep], self.output)
        self.assertFalse(self.output.exists())

    def test_verify_unlabeled_heads_and_unlabeled_values(self):
        for field in ("logp", "value"):
            ep = episode(self.net)
            ep[field][2] += 1
            with self.assertRaisesRegex(RuntimeError, "Behavior policy"):
                et.fit(self.model, [ep], self.output)
            self.assertFalse(self.output.exists())
        self.model.with_suffix(".bin").write_bytes(b"wrong model")
        with self.assertRaisesRegex(ValueError, "deployed actor"):
            et.fit(self.model, [episode(self.net)], self.output)

    def test_refuse_incomplete_and_changed_disk_data(self):
        root = self.root/"economy"/"demo"
        root.mkdir(parents=True)
        pt = self.root/"campaign"/"v0087.pt"
        pt.parent.mkdir()
        self.net.save(pt)
        self.net.export(pt.with_suffix(".bin"))
        files = {str(p): et.digest(p) for p in pt.parent.iterdir()}
        plan = dict(version=87, seeds=[123], files=files, modes={"expert":["--economy-expert"]})
        et.write(root/"plan.json", plan)
        pin = et.digest(root/"plan.json")
        with patch.object(et, "RUNS", self.root):
            et.write(root/"results.json", dict(rows=[], plan=pin))
            with self.assertRaisesRegex(ValueError, "Missing"):
                et.verified(root)
            game = root/"123-expert"
            game.mkdir()
            rec = dict(seed=123, mode="expert", verified=False)
            et.write(game/"receipt.json", rec)
            et.write(root/"results.json", dict(rows=[rec], plan=pin))
            with self.assertRaisesRegex(ValueError, "Unverified"):
                et.verified(root)
            pt.with_suffix(".bin").write_bytes(b"stale")
            with self.assertRaisesRegex(ValueError, "model inputs"):
                et.verified(root)
