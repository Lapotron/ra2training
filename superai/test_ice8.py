"""Exercise the Ice 8M entry point with temporary files and no Arena processes."""

from collections import Counter
from contextlib import nullcontext, redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from duel import digest
import ice8
import ice_only
import test_ml
import train
import v1_cuda


BOOK = b"RA2OPEN2 38 DEEDDDDDDEE DDDDEEEE DEDDEEE R604 R595 R591\n"


class Ice8Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        cls.addClassCleanup(torch.set_rng_state, torch.get_rng_state())
        torch.set_num_threads(1)
        cls.parent = v1_cuda.Learner("cpu", seed=31000)
        cls.parent.bc([test_ml.example(5), test_ml.example(7, 2)], epochs=1)

    def setUp(self):
        self.addCleanup(torch.set_num_threads, 1)
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.out = self.root/"ice-8m"
        self.source = self.root/"campaign"/"v0093.bin"
        self.source.parent.mkdir()
        self.parent.save(self.source.with_suffix(".pt"))
        self.parent.export(self.source)
        self.source.with_suffix(".book").write_bytes(BOOK)
        self.actor = self.root/"frontier-io.exe"
        self.actor.write_bytes(b"test actor, never executed")
        self.manifest = self.root/"field.json"
        self.manifest.write_text(json.dumps(dict(flags=["/DEXPERIMENTAL_GRU=1536"],
            hashes=[dict(Path=str(self.actor), Hash=digest(self.actor).upper())])))
        self.fixed = ice8.FixedIce(self.actor, self.source)
        # Even if a fixture is misconfigured, never start an Arena process.
        guard = patch.object(train.match_slots, "run", side_effect=AssertionError("unexpected match"))
        guard.start()
        self.addCleanup(guard.stop)

    def args(self, resume=False):
        with (patch.object(ice8, "OUT", self.out), patch.object(ice8.arena, "RUNTIME", self.root),
              patch.object(ice8.campaign, "trainer", return_value=None),
              patch.object(ice8.league_pilot, "model", return_value=self.source) as model,
              patch.object(train, "train") as start, redirect_stdout(StringIO())):
            ice8.run(self.actor, 1, 5, 1, resume)
            model.assert_called_once_with(93)
            start.assert_called_once()
            return start.call_args.args[0]

    def test_parent_parity_and_fresh_optimizer(self):
        net = ice8.IceLearner("cpu", seed=5810000)
        rng = net.rng.get_state()
        net.warm_start(self.source.with_suffix(".pt"))
        self.assertTrue(self.parent.optimizer.state)
        self.assertFalse(net.optimizer.state)
        self.assertEqual((net.seed, net.updates), (5810000, 0))
        self.assertTrue(torch.equal(net.rng.get_state(), rng))
        self.assertEqual(net.optimizer.param_groups[0]["lr"], 2e-4)
        self.assertEqual({id(p) for p in net.optimizer.param_groups[0]["params"]},
                         {id(p) for p in net.model.parameters()})
        self.assertEqual(net.model.gru.hidden_size, 1536)
        self.assertEqual(sum(p.numel() for p in net.model.parameters()), 7_847_173)
        x = torch.from_numpy(test_ml.example(70)["x"])
        with torch.no_grad():
            expected = self.parent.model.packed(x, [67, 3])
        # Exercise the segmented training branch, which is controlled by grad mode.
        actual = v1_cuda.packed(net.model, x, [67, 3])
        torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-5)
        net.export(self.root/"wide.bin")
        self.assertEqual((self.root/"wide.bin").stat().st_size, 31_388_700)
        with (self.root/"wide.bin").open("rb") as fp:
            self.assertEqual(fp.read(8), b"RA2G1536")
        with self.assertRaisesRegex(ValueError, "checkpoint format"):
            net.load(self.source.with_suffix(".pt"))

    def test_resume_restores_moments_rng_and_next_update(self):
        net = ice8.IceLearner("cpu", seed=2137)
        net.warm_start(self.source.with_suffix(".pt"))
        episodes = [test_ml.example(4+i, i+1) for i in range(3)]
        net.ppo([test_ml.annotate(net, ep) for ep in episodes], epochs=1, verify=True)
        path = self.root/"snapshot.pt"
        net.save(path)
        with self.assertRaisesRegex(ValueError, "checkpoint format"):
            v1_cuda.Learner("cpu").load(path)
        restored = ice8.IceLearner("cpu", seed=55).load(path)
        self.assertEqual(restored.seed, 2137)
        self.assertEqual(restored.updates, 1)
        self.assertTrue(torch.equal(restored.rng.get_state(), net.rng.get_state()))
        self.assertEqual(restored.optimizer.param_groups[0]["lr"], 2e-4)
        for a, b in zip(net.model.parameters(), restored.model.parameters(), strict=True):
            self.assertTrue(torch.equal(a, b))
            for key in ("step", "exp_avg", "exp_avg_sq"):
                self.assertTrue(torch.equal(net.optimizer.state[a][key], restored.optimizer.state[b][key]))
        data = [test_ml.annotate(net, ep) for ep in episodes]
        self.assertEqual(net.ppo(data, epochs=1, verify=True), restored.ppo(data, epochs=1, verify=True))
        self.assertTrue(torch.equal(restored.rng.get_state(), net.rng.get_state()))
        for a, b in zip(net.model.parameters(), restored.model.parameters(), strict=True):
            self.assertTrue(torch.equal(a, b))

    def test_budget_excludes_composition_after_full_behavior_verification(self):
        net = ice8.IceLearner("cpu", seed=2110)
        net.warm_start(self.source.with_suffix(".pt"))
        data = [test_ml.annotate(net, test_ml.example(9, 55))]
        net.ppo(data, epochs=1, verify=True)
        params = list(net.model.out.parameters())
        old = [p.detach().clone() for p in params]
        data = [test_ml.annotate(net, test_ml.example(9, 66))]
        bad = dict(data[0], logp=data[0]["logp"].copy())
        bad["logp"][3] -= 1.
        stale = net.optimizer.state[params[0]]["exp_avg"].clone()
        with self.assertRaisesRegex(RuntimeError, "mismatch"):
            self.fixed.fit(net, [bad])
        torch.testing.assert_close(stale, net.optimizer.state[params[0]]["exp_avg"], rtol=0, atol=0)
        stats = self.fixed.fit(net, data)
        self.assertEqual(stats["head_counts"][1], 0)
        self.assertGreater(sum(stats["head_counts"]), 0)
        for previous, p in zip(old, params, strict=True):
            torch.testing.assert_close(p[3:6], previous[3:6], rtol=0, atol=0)
            self.assertFalse(net.optimizer.state[p]["exp_avg"][3:6].any())
            self.assertFalse(net.optimizer.state[p]["exp_avg_sq"][3:6].any())
        self.assertFalse(torch.equal(params[0], old[0]))

    def test_entrypoint_schedule_and_actor_arguments(self):
        self.assertNotEqual(ice8.OUT.resolve(), ice8.campaign.OUT.resolve())
        self.assertEqual(ice8.OUT.name, "ice-8m")
        args = self.args()
        self.assertEqual((args.device, args.side, args.init), ("cuda", 6, self.source.with_suffix(".pt")))
        self.assertTrue(args.curriculum and args.ice_only and args.ice_focus)
        self.assertIs(args.fixed.learner, ice8.IceLearner)
        self.out.mkdir()
        train.policy_path(self.out, 0).write_bytes(b"synthetic actor weights")
        state = dict(settings=dict(seed=args.seed), version=0, history=[], sha256="pinned",
                     ice_focus=dict(start=0))
        state["ice_only"] = ice_only.plan(state)
        with patch.object(train, "play_one", lambda job: job):
            jobs = train.new_batch(args, state, 0, time.monotonic()+300)
        self.assertEqual(len(jobs), 42)
        self.assertEqual([j[4] for j in jobs], list(range(5910000, 5910042)))
        factions = Counter()
        for out, seat, enemy, map_name, seed, swap, kind, policy, _ in jobs:
            self.assertEqual((map_name, kind, enemy["bot"], policy), ("ice", "brutal", "native-brutal", "pinned"))
            factions[(2 if enemy["side"] == 9 else int(enemy["side"] >= 5), swap)] += 1
            self.assertTrue(out.is_relative_to(self.out))
            self.assertEqual((out/"sample.book").read_bytes(), BOOK)
            self.assertEqual(seat["reader"], self.fixed.reader)
            self.assertEqual(seat["exe"], self.actor)
            self.assertTrue(seat["verify_outcomes"])
            flags = seat["args"]
            for flag in ("--squads", "--contact-guard", "--miner-guard", "--economy-policy", "--sample"):
                self.assertEqual(flags.count(flag), 1)
            self.assertNotIn("--economy-expert", flags)
            self.assertEqual(flags[flags.index("--seed")+1], str(seed ^ 0x39A40DB3))
            for option, path in (("--model", train.policy_path(self.out, 0)), ("--rollout", out/"steps.dat"),
                                 ("--choice", out/"choice.txt"), ("--short-game", out/"sales.txt"),
                                 ("--book", out/"sample.book")):
                self.assertEqual(Path(flags[flags.index(option)+1]), path)
        self.assertEqual(factions, {(f, seat): 7 for f in range(3) for seat in (False, True)})

    def test_replay_check_is_required_for_wins_and_draws(self):
        out = self.root/"fixture"
        (out/"match").mkdir(parents=True)
        (out/"match"/"manifest.json").write_text(json.dumps({"bots":{"Learner":{"sha256":digest(self.actor)}}}))
        seat = dict(exe=self.actor, reader=self.fixed.reader, args=["--seed", "1"])
        self.fixed.prepare(seat, out/"sample.book", 1)
        (out/"choice.txt").write_text("3 R604")
        job = (out, seat, dict(bot="native-brutal", side=0), "ice", 1, False, "brutal", "id", time.monotonic()+60)
        for score in (.5, 1.):
            response = dict(score=score, fault=False, nativeBrutalVerified=True, verified=False,
                            frames_played=123, wall_s=1., status="finished")
            with (patch.object(train.match_slots, "run", return_value=response),
                  patch.object(train.match_slots, "slot", return_value=nullcontext()),
                  patch.object(train.arena, "verify_replay", return_value=False) as check,
                  patch.object(train, "read_steps") as steps):
                with self.assertRaisesRegex(RuntimeError, "verification failed"):
                    train.play_one(job)
                check.assert_called_once()
                steps.assert_not_called()

    def isolate_training(self):
        host = self.root/"host"
        host.write_bytes(b"fixture")
        (self.root/"archives.json").write_text("{}")
        for guard in (patch.object(train.arena, "RUNTIME", self.root), patch.object(train.arena, "HOST", host),
                      patch.object(train.terrain_pool, "register"), patch.object(train.Monitor, "poll"),
                      patch.object(train.ice_credit, "enable_early_waves"),
                      patch.object(train.shutil, "disk_usage", return_value=SimpleNamespace(free=100 << 30)),
                      redirect_stdout(StringIO())):
            self.enterContext(guard)

    def test_standalone_ice_start_and_resume(self):
        import ice_start
        self.isolate_training()
        (self.root / "ice-actor.txt").write_text(str(self.actor), encoding="utf-8-sig")
        original_batch = train.new_batch
        args = ["ice_start.py", "--device", "cpu", "--out", str(self.out), "--workers", "1"]

        def batch(options, state, version, deadline):
            model = ice_start.StarterLearner("cpu").load(self.out / "league" / f"v{version:04}.pt")

            def play(job):
                folder, p, enemy, name, seed, swap, kind, policy, _ = job
                side = enemy["side"]
                context = 3 + (2 if side == 9 else int(side >= 5))
                row = dict(kind=kind, enemy=enemy["bot"], enemy_side=side, map=name, seed=seed,
                           policy=policy, swap=swap, frames_played=512, score=seed % 2, verified=True,
                           reader=p["reader"], sale_attempts=[], context=context,
                           opening=(folder / "sample.book").read_text().split()[2+context])
                return row, test_ml.annotate(model, test_ml.example(4, seed))

            with patch.object(train, "play_one", play):
                return original_batch(options, state, version, deadline)

        with patch.object(train, "new_batch", batch):
            for version in (1, 2):
                with patch("sys.argv", args + (["--resume"] if version == 2 else [])):
                    ice_start.main()
                state = json.loads((self.out / "league/state.json").read_bytes())
                self.assertEqual(state["version"], version)
                self.assertEqual(state["settings"]["parameters"], 7_847_173)
                self.assertNotIn("source_version", state["settings"])
                self.assertEqual(state["history"][-1]["ice_games"], 14)
            self.assertGreater(state["history"][1]["updates"], state["history"][0]["updates"])
        self.assertFalse((self.root / "ice-pairs").exists())

    def test_complete_synthetic_round_commits_only_to_ice8(self):
        self.isolate_training()
        original = {p: digest(p) for p in self.source.parent.iterdir()}

        def rollout(job):
            out, seat, enemy, name, seed, swap, kind, policy, _ = job
            side = enemy["side"]
            context = 3 + (2 if side == 9 else int(side >= 5))
            score = (seed % 3) / 2
            row = dict(kind=kind, enemy=enemy["bot"], enemy_side=side, map=name, seed=seed,
                       policy=policy, swap=swap, frames_played=512, score=score, verified=bool(score),
                       reader=seat["reader"], sale_attempts=[], context=context,
                       opening=(out/"sample.book").read_text().split()[2+context])
            episode = test_ml.example(4, seed)
            episode["reward"][-1] = score * 2 - 1
            return row, test_ml.annotate(self.parent, episode)

        args = self.args()
        args.device = "cpu"
        with (patch.object(train, "play_one", rollout),
              patch.object(train.adapt, "update", side_effect=AssertionError("book changed")),
              patch.object(train.adapt, "export", side_effect=AssertionError("book resampled"))):
            train.train(args)
        state = json.loads((self.out/"state.json").read_text())
        self.assertEqual(state["version"], 1)
        self.assertEqual({p: digest(p) for p in self.source.parent.iterdir()}, original)
        self.assertNotIn("openings", state)
        one, = state["history"]
        self.assertEqual((one["hidden"], one["parameters"]), (1536, 7_847_173))
        self.assertEqual((one["episodes"], one["ice_wins"], one["ice_draws"], one["verified_games"]),
                         (42, 14, 14, 28))
        self.assertEqual(one["stage"], "ppo")
        self.assertEqual(train.batch_span(args, state, 1), (42, 42))
        self.assertEqual(ice_only.fixture(ice_only.plan(state), 42)[-1], 5910042)
        self.assertEqual((self.out/"v0001.book").read_bytes(), BOOK)
        for key, suffix in (("book_sha256", "book"), ("sha256", "bin"), ("checkpoint_sha256", "pt")):
            self.assertEqual(state[key], digest(self.out/f"v0001.{suffix}"))
        self.assertNotEqual(digest(self.out/"v0000.bin"), state["sha256"])
        restored = ice8.IceLearner("cpu").load(self.out/"v0001.pt")
        restored.export(self.root/"restored.bin")
        self.assertEqual(digest(self.root/"restored.bin"), state["sha256"])

    def test_incomplete_batch_preserves_frozen_journal(self):
        self.isolate_training()
        with patch.object(train, "new_batch", return_value=[None]*41) as batch:
            new = self.args()
            new.device = "cpu"
            train.train(new)
            journal = self.out/"state.json"
            state = json.loads(journal.read_text())
            self.assertEqual((state["version"], state["history"]), (0, []))
            self.assertEqual(state["settings"]["parent"], digest(self.source.with_suffix(".pt")))
            self.assertEqual((self.out/"v0000.book").read_bytes(), BOOK)
            self.assertNotIn("openings", state)
            self.assertFalse((self.out/"v0001.pt").exists())
            with self.assertRaisesRegex(ValueError, "--resume"):
                self.args()
            resumed = self.args(True)
            self.assertIsNone(resumed.init)
            resumed.device = "cpu"
            train.train(resumed)
            self.assertEqual(batch.call_count, 2)
            self.assertEqual(json.loads(journal.read_text()), state)
            (self.out/"v0000.book").write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "Changed checkpoint"):
                train.train(resumed)

    def test_manifest_rejects_wrong_width_or_actor(self):
        raw = self.manifest.read_bytes()
        self.manifest.write_bytes(raw.replace(b"1536", b"768"))
        with self.assertRaises(ValueError):
            ice8.FixedIce(self.actor, self.source)
        self.manifest.write_bytes(raw)
        self.actor.write_bytes(b"changed")
        with self.assertRaises(ValueError):
            ice8.FixedIce(self.actor, self.source)


if __name__ == "__main__":
    unittest.main()
