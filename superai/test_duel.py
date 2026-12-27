"""Trajectory boundary tests, including an actual SDK handshake and C++ policy."""

import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import unittest

import numpy as np

import arena
from duel import read_steps


class TrajectoryTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.file = Path(tmp.name) / "steps.dat"

    def test_invalid_and_masked_action(self):
        for body in [b"", b"RA2TRA01", b"RA2TRA01x", b"RA2TRA01" + bytes(4658 * 4)]:
            self.file.write_bytes(body)
            with self.assertRaises(ValueError):
                read_steps(self.file, 1)
        row = np.zeros(4658, dtype="<f4")
        row[4640:4652] = 1
        row[4640] = 0
        self.file.write_bytes(b"RA2TRA01" + row.tobytes())
        with self.assertRaises(ValueError):
            read_steps(self.file, 1)

    @unittest.skipUnless(arena.PLAYER.exists(), "build the C++ actor first")
    def test_real_actor_logs_and_probability(self):
        from train import rollout_check
        from learner import Learner

        model = self.file.with_suffix(".bin")
        net = Learner(device="cpu", seed=23)
        net.export(model)
        fixture = json.loads((arena.ARENA / "tests/protocol/view4.json").read_text())
        request = "BOOT\n" + "".join(
            json.dumps({**fixture, "tick": i, "frame": i * 16}) + "\n" for i in range(17)
        )
        p = subprocess.run(
            [arena.PLAYER, "--model", model, "--seed", "105", "--sample", "--rollout", self.file],
            input=request,
            capture_output=True,
            text=True,
            check=True,
            timeout=15,
        )
        frames = list(map(json.loads, p.stdout.splitlines()))
        self.assertEqual(frames[0]["protocolVersion"], 2)
        self.assertEqual([r["tick"] for r in frames[1:]], list(range(17)))
        ep = read_steps(self.file, 0)
        self.assertEqual(ep["x"].shape, (3, 4640))
        self.assertEqual(ep["reward"].tolist(), [0, 0, -1])
        self.assertFalse(ep["mask"][:, 2, 1].any())  # No miner contact.
        rollout_check(net, ep)
        ep["logp"][0] -= 0.1
        with self.assertRaises(RuntimeError):
            rollout_check(net, ep)


if __name__ == "__main__":
    unittest.main()
