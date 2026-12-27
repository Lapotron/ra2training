"""Exercise the device-side rollout queue on randomized local skirmishes."""

import os
import unittest

import torch

from gpu_sim import resident
from gpu_sim.bindings import Simulator, WORDS
from gpu_sim.scenarios import batch


class QueueGuards(unittest.TestCase):
    def test_bad_tile_rejected_before_cuda(self):
        for width, tile in ((1, 0), (1, 13), (1, 7), (0, 8), (388, 8)):
            with self.assertRaisesRegex(ValueError, "complete grid"):
                resident.measure(None, range(8), width, tile)

    def test_plan_pairing(self):
        a, b = resident.ARMS[:2]
        grid = resident.table((a, b), 3, "cpu")
        self.assertEqual(grid[0].tolist(), [list(a)] * 6 + [list(b)] * 6)
        self.assertEqual(grid[1].tolist(), ([list(a)] * 3 + [list(b)] * 3) * 2)


@unittest.skipUnless(os.environ.get("WARP_GRAPH_TEST") == "1" and torch.cuda.is_available(),
                     "requires local CUDA simulator and WARP_GRAPH_TEST=1")
class CudaRollouts(unittest.TestCase):
    def setUp(self):
        self.sim = Simulator("cuda")
        self.fast = resident.Resident(self.sim)
        self.host = batch(5, 447, "synthetic", resident.HORIZON)

    def test_compaction_partial_warps_and_terminal_tiles(self):
        arms = resident.ARMS[::3]
        checked = resident.validate(self.sim, self.fast, self.host, arms)
        self.assertEqual(checked, 11 * len(arms)**2 * 5 * WORDS)

    def test_queue_cannot_continue_an_unrelated_batch(self):
        dev = self.sim.device
        state = self.sim.prepare(self.host)
        plan = resident.table(resident.ARMS[:1], len(state), dev)
        self.fast.step(state, plan, 1, compact=True)
        with self.assertRaisesRegex(ValueError, "another simulation"):
            self.fast.step(state.clone(), plan, 1, compact=True, reset=False)
        with self.assertRaisesRegex(ValueError, "another simulation"):
            self.fast.step(state, plan.clone(), 1, compact=True, reset=False)
        with self.assertRaisesRegex(ValueError, "Overlapping"):
            self.fast.step(state, state.flatten()[:plan.numel()].view_as(plan), 1)
        self.fast.step(state, plan, 1)
        with self.assertRaisesRegex(ValueError, "another simulation"):
            self.fast.step(state, plan, 1, compact=True, reset=False)


if __name__ == "__main__":
    unittest.main()
