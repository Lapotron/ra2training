"""Synthetic graph checks. Set WARP_GRAPH_TEST=1 to run on the local CUDA simulator."""

import os
import unittest
from unittest.mock import Mock, patch

import torch

from gpu_sim import graphs, learn
from gpu_sim.bindings import Simulator
from gpu_sim.scenarios import batch


class GraphGuards(unittest.TestCase):
    def test_cpu_capture_and_out_of_bounds_inputs_refused(self):
        with self.assertRaisesRegex(ValueError, "CUDA worlds"):
            graphs.Graphs(Mock(), None, None, torch.empty(2, 341), False, 1)
        for n, repeats, epochs in ((0, 1, 1), (256, 0, 1), (1, 1, 6)):
            with self.assertRaisesRegex(ValueError, "benchmark size"):
                graphs.run(n, repeats, False, epochs, 0)
        captured = Mock(source={"source": "old"})
        with patch.object(graphs, "receipt", return_value={"source": "new"}):
            with self.assertRaisesRegex(ValueError, "sources changed"):
                graphs.Graphs.check_sources(captured)


@unittest.skipUnless(
    os.environ.get("WARP_GRAPH_TEST") == "1" and torch.cuda.is_available(),
    "requires local GPU simulator and WARP_GRAPH_TEST=1",
)
class CUDAParity(unittest.TestCase):
    def test_replay_randomized_rollouts_both_phases(self):
        for bc in (True, False):
            result = graphs.run(47, 2, bc, 1, 281)
            self.assertTrue(result["exact"])
            self.assertEqual(result["preset"], "synthetic")

    def test_reject_stale_rollout_and_model(self):
        sim = Simulator("cuda")
        torch.manual_seed(2394)
        m = learn.Player().to(sim.device)
        opt = torch.optim.Adam(m.parameters(), lr=0.00075, fused=True)
        worlds = sim.prepare(batch(32, 641, "synthetic", learn.FRAMES))
        with self.assertRaisesRegex(ValueError, "Warm up"):
            graphs.Graphs(sim, m, opt, worlds, False, 1)
        data, _ = learn.collect(sim, worlds.clone(), m, False)
        learn.update(m, opt, data, False, 1)
        graph = graphs.Graphs(sim, m, opt, worlds, False, 1)
        with self.assertRaisesRegex(RuntimeError, "fresh"):
            graph.update()
        with self.assertRaisesRegex(ValueError, "layout"):
            graph.collect(worlds[:8])
        graph.collect(worlds)
        with self.assertRaisesRegex(RuntimeError, "current update"):
            graph.collect(worlds)
        graph.update()
        with self.assertRaisesRegex(RuntimeError, "fresh"):
            graph.update()
        opt.param_groups[0]["lr"] *= 2
        with self.assertRaisesRegex(RuntimeError, "changed"):
            graph.collect(worlds)
