"""Exercise the compiled skirmish backends with small, archive-free worlds."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from gpu_sim.bindings import HEADS, PATCHES, SLOTS, TYPES, WORDS, Simulator, directory
from gpu_sim.learn import Player, batches, script, swapped
from gpu_sim.scenarios import CELL, HP, ORE, SIDE_WORDS, batch


class WorldPreparation(unittest.TestCase):
    def test_prefetched_starts_and_resume_match_serial(self):
        args = SimpleNamespace(bc=2, rounds=2, worlds=8, seed=73, aligned=True)
        sim = SimpleNamespace(device=torch.device("cpu"), prepare=lambda x: x)

        def synthetic(n, seed, split, frames):
            self.assertEqual(split, "train")
            return batch(n, seed, "synthetic", frames)

        with patch("gpu_sim.learn.batch", side_effect=synthetic):
            rng = torch.get_rng_state()
            serial = [x for i, t, x in batches(args, 0, sim, False)]
            for start in (0, 1, 3, 4):
                saved = list(batches(args, start, sim, True))
                self.assertEqual(len(saved), len(serial) - start)
                for i, _, x in saved:
                    self.assertTrue(torch.equal(x, serial[i]))
            self.assertTrue(torch.equal(rng, torch.get_rng_state()))


def sides(w):
    return w[:, 4:ORE].view(len(w), 2, SIDE_WORDS)


def units(w):
    return sides(w)[:, :, 16:].view(len(w), 2, SLOTS, 8)


def patches(w):
    return w[:, ORE:-1].view(len(w), PATCHES, 4)


def unit(kind, x, y):
    t = TYPES.index(kind)
    return torch.tensor([t, HP[t], x * CELL, y * CELL, 0, 0, -1, 0], dtype=torch.int32)


def fixture(n):
    # Asymmetric starts. Seat zero has all actions, seat one only the defaults.
    w = torch.zeros(n, WORDS, dtype=torch.int32)
    w[:, 2:4] = torch.tensor([13, 4096])
    w[:, -1] = 1
    sides(w)[:, :, 0] = 3500
    units(w)[..., 6] = -1
    for seat, x in enumerate([20, 100]):
        sides(w)[:, seat, 8:12] = CELL * torch.tensor([x, 30, 120 - x, 30])
        units(w)[:, seat, 0] = unit("NACNST", x, 30)
    units(w)[:, 0, 1] = unit("NAREFN", 20, 30)
    units(w)[:, 0, 2] = unit("NAWEAP", 20, 30)
    units(w)[:, 0, 3] = unit("HARV", 23, 31)
    units(w)[:, 0, 4] = unit("HTNK", 20, 30)
    return w


def holds(w):
    return w.new_zeros(len(w), 2, len(HEADS))


@unittest.skipUnless((directory() / "battles.dll").exists(), "Build gpu_sim first")
class Skirmish(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.sim = Simulator("cpu", workers=2)

    def test_rules_and_buffer_guards(self):
        self.assertEqual(self.sim.check_rules(), dict(units=9, hits=81, ranges=54))
        w = fixture(1)
        units(w)[0, 0, 3, 6] = PATCHES
        with self.assertRaises(ValueError):
            self.sim.prepare(w)
        state = self.sim.prepare(fixture(1))
        with self.assertRaisesRegex(ValueError, "overlap"):
            self.sim.step(state, holds(state), out=state[:, :96].view(1, 2, 48))
        with self.assertRaises(ValueError):
            self.sim.step(state, holds(state).long())

    @torch.no_grad()
    def test_observe_swap_masks_and_policy_inputs(self):
        start = fixture(4)
        start[1, -1] = 0
        units(start)[2, 0, 1, 1] = 0  # no refinery
        units(start)[3, 0, 5:] = unit("HTNK", 20, 30)  # full
        state = self.sim.prepare(start)
        obs = self.sim.step(state, holds(state), 0)
        torch.testing.assert_close(state, start)
        torch.testing.assert_close(obs, self.sim.step(state, holds(state), 0))
        other = swapped(start)
        torch.testing.assert_close(swapped(other), start)
        mirror = self.sim.step(self.sim.prepare(other), holds(other), 0)
        torch.testing.assert_close(mirror, obs.flip(1))
        self.assertEqual(obs[0, 0, 32:46].tolist(), [1] * sum(HEADS))
        self.assertEqual(obs[1, 0, 32:37].tolist(), [1, 1, 1, 1, 0])
        self.assertEqual(obs[2, 0, 32:37].tolist(), [1, 0, 1, 1, 1])
        self.assertEqual(obs[2, 0, 43:46].tolist(), [1, 0, 0])
        self.assertEqual(obs[3, 0, 32:37].tolist(), [1, 0, 0, 0, 0])
        self.assertEqual(obs[0, 1, 32:46].nonzero().flatten().tolist(), [0, 5, 8, 11])
        with torch.random.fork_rng(devices=[]):
            player = Player().eval()
        logits, value = player(obs)
        edited = obs.clone()
        edited[..., 46:] = torch.tensor([2000, 2])
        torch.testing.assert_close(player(edited), (logits, value), atol=0, rtol=0)
        offset = 32
        for head, width in enumerate(HEADS):
            legal = logits[..., head, :] > -1e7
            self.assertTrue(
                torch.equal(
                    legal[..., :width], obs[..., offset : offset + width].bool()
                )
            )
            self.assertFalse(legal[..., width:].any())
            offset += width
        commands = holds(start)
        commands[:, 0, 0] = torch.tensor([-1, 4, 1, 2])
        commands[:, 1] = 2
        self.sim.step(state, commands, 8)
        reference = self.sim.prepare(start)
        self.sim.step(reference, holds(start), 8)
        torch.testing.assert_close(state, reference)

    def test_visibility_and_contact_boundary(self):
        w = fixture(4)
        sides(w)[1:, 1, 0] = 9000
        w[1:, -1] = 3
        units(w)[1:, 1, 1] = unit("APOC", 100, 30)
        patches(w)[1:, 0] = torch.tensor([99 * CELL, 30 * CELL, 90, 1])
        units(w)[2:, 1, 1] = unit("APOC", 35, 31)
        units(w)[2, 1, 1, 2] += 1  # one lepton outside our miner's sight
        state = self.sim.prepare(w)
        obs = self.sim.step(state, holds(w), 0)
        self.assertEqual(obs[:, 0, 17].tolist(), [0, 0, 0, 125])
        torch.testing.assert_close(obs[0, 0, :46], obs[2, 0, :46])
        for ticks in (0, 8):
            obs = self.sim.step(state, holds(w), ticks)
            torch.testing.assert_close(obs[0, 0, :46], obs[1, 0, :46])
            torch.testing.assert_close(sides(state)[0, 0], sides(state)[1, 0])

    def test_factory_action_mapping_and_single_order(self):
        state = self.sim.prepare(fixture(5))
        cmd = holds(state)
        cmd[:, 0, 0] = torch.arange(5)
        obs = self.sim.step(state, cmd, 1)
        expected = ["EMPTY", "HARV", "HTNK", "E2", "APOC"]
        self.assertEqual(
            sides(state)[:, 0, 1].tolist(), [TYPES.index(t) for t in expected]
        )
        self.assertFalse(obs[1:, 0, 33:37].any())
        # The infantry finishes well before the end of this decision.
        self.sim.step(state, cmd, 32)
        self.assertEqual(sides(state)[:, 0, 15].tolist(), [0, 0, 0, 1, 0])
        self.assertEqual(sides(state)[3, 0, 1].item(), 0)

    def test_posture_and_target_selection(self):
        w = fixture(6)
        units(w)[:3, 0, 4, 2] = 24 * CELL
        units(w)[3:, 0, 3, 1] = 0  # isolate one friendly gun
        for slot, kind in enumerate(("HTNK", "HARV", "NAWEAP"), 1):
            units(w)[3:, 1, slot] = unit(kind, 24, 30)
        state = self.sim.prepare(w)
        cmd = holds(w)
        cmd[:3, 0, 1] = torch.arange(3)
        cmd[3:, 0, 2] = torch.arange(3)
        self.sim.step(state, cmd, 1)
        defend, push, withdraw = units(state)[:3, 0, 4, 2].tolist()
        self.assertEqual(defend, 24 * CELL)
        self.assertGreater(push, defend)
        self.assertLess(withdraw, defend)
        hit = units(state)[3:, 1, 1:4, 1] < units(w)[3:, 1, 1:4, 1]
        torch.testing.assert_close(hit, torch.eye(3, dtype=torch.bool))

    def test_mining_modes_choose_nearest_richest_or_safe_patch(self):
        w = fixture(3)
        units(w)[:, 1, 1] = unit("HTNK", 29, 31)
        for slot, x in enumerate((24, 27, 18)):
            patches(w)[:, slot] = torch.tensor([x * CELL, 31 * CELL, 40, int(x == 27)])
        state = self.sim.prepare(w)
        cmd = holds(w)
        cmd[:, 0, 3] = torch.arange(3)
        self.sim.step(state, cmd, 1)
        self.assertEqual(units(state)[:, 0, 3, 6].tolist(), [0, 1, 2])

    def test_dry_patch_retarget_partial_delivery_once(self):
        w = fixture(2)
        units(w)[:, 0, 3, 6] = 0
        patches(w)[:, 0] = torch.tensor([23 * CELL, 31 * CELL, 0, 0])
        patches(w)[:, 1] = torch.tensor([24 * CELL, 31 * CELL, 1, 0])
        patches(w)[1, 1, 3] = 1
        state = self.sim.prepare(w)
        self.sim.step(state, holds(w), 1)
        self.assertEqual(units(state)[:, 0, 3, 6].tolist(), [1, 1])
        for _ in range(2):
            self.sim.step(state, holds(w), 12)
            self.assertEqual(patches(state)[:, 1, 2].tolist(), [0, 0])
            self.assertEqual(sides(state)[:, 0, 5].tolist(), [25, 50])
            self.assertEqual(sides(state)[:, 0, 13].tolist(), [1, 1])
            self.assertEqual(units(state)[:, 0, 3, 5:7].tolist(), [[0, -1]] * 2)

    def test_terminal_absorbing_no_repeat_reward(self):
        w = fixture(3)
        units(w)[0, 1, 0, 1] = 0
        units(w)[1, 0, :3, 1] = 0
        w[:, 3] = 16
        state = self.sim.prepare(w)
        obs = self.sim.step(state, holds(w))
        self.assertEqual(obs[:, 0, 47].tolist(), [1, 2, 3])
        self.assertEqual(obs[..., 46].tolist(), [[2000, -2000], [-2000, 2000], [0, 0]])
        saved = state.clone()
        again = self.sim.step(state, holds(w) + 1)
        torch.testing.assert_close(state, saved)
        self.assertFalse(again[..., 46].any())
        self.assertTrue((again[..., 32:46].sum(-1) == len(HEADS)).all())

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA unavailable")
    def test_both_cuda_kernels_match_cpu(self):
        start = batch(65, 211, "synthetic", frames=4096)
        style = torch.arange(len(start) * 2, dtype=torch.int32).view(-1, 2) % 3
        for local in (False, True):
            with self.subTest(local=local), torch.cuda.stream(torch.cuda.Stream()):
                gpu = Simulator("cuda", local=local)
                self.assertEqual(gpu.check_rules(), self.sim.check_rules())
                cpu_state, gpu_state = self.sim.prepare(start), gpu.prepare(start)
                cmd = holds(start)
                for ticks in [0, 1, 7, 32] + [8] * 28:
                    obs = self.sim.step(cpu_state, cmd, ticks)
                    result = gpu.step(gpu_state, cmd.to(gpu.device), ticks)
                    torch.testing.assert_close(result.cpu(), obs, atol=0, rtol=0)
                    torch.testing.assert_close(
                        gpu_state.cpu(), cpu_state, atol=0, rtol=0
                    )
                    cmd = script(obs[..., :46], style)
                self.assertTrue(cpu_state[:, 1].all())


if __name__ == "__main__":
    unittest.main()
