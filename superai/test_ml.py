"""Synthetic learning and native policy parity tests. No game files required."""

import os
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch

from learner import FEATURES, Learner, action_stats, gae


ROOT = Path(__file__).resolve().parent
RUNTIME = ROOT / "runtime"
PROBE = r"""
#include "model.hpp"
int main(int argc, char** argv) {
    if (argc != 4) return 1;
    try {
        Model model;
        model.load(argv[1]);
        std::ifstream src(argv[2], std::ios::binary);
        std::ofstream dst(argv[3], std::ios::binary);
        std::array<float, Model::feature_count> x;
        while (src.read(reinterpret_cast<char*>(x.data()), sizeof(x))) {
            auto y = model.forward(x.data());
            dst.write(reinterpret_cast<const char*>(y.data()), sizeof(y));
        }
        return !src.eof() || src.gcount() || !dst;
    } catch (const std::exception&) {
        return 2;
    }
}
"""


def build_probe(directory):
    source, exe = directory / "probe.cpp", directory / "probe.exe"
    source.write_text(PROBE, encoding="utf-8")
    include = str(ROOT / "agent")
    env = os.environ.copy()
    if os.name == "nt":
        if not shutil.which("cl.exe"):
            vswhere = (
                Path(os.environ["ProgramFiles(x86)"]) / "Microsoft Visual Studio/Installer/vswhere.exe"
            )
            tools = subprocess.check_output(
                [
                    vswhere,
                    "-latest",
                    "-products",
                    "*",
                    "-requires",
                    "Microsoft.VisualStudio.Component.VC.Tools.x86.x64",
                    "-property",
                    "installationPath",
                ],
                text=True,
            ).strip()
            variables = subprocess.check_output(
                ["cmd.exe", "/d", "/c", "vcvars64.bat >nul && set"],
                cwd=Path(tools) / "VC/Auxiliary/Build",
                text=True,
                errors="replace",
            )
            for line in variables.splitlines():
                name, delim, value = line.partition("=")
                if delim and name:
                    env[name.upper()] = value
        compiler = shutil.which("cl.exe", path=env["PATH"])
        command = [
            compiler,
            "/nologo",
            "/std:c++20",
            "/O2",
            "/EHsc",
            "/W4",
            "/permissive-",
            "/I" + include,
            source,
        ]
    else:
        command = ["c++", "-std=c++20", "-O2", "-I" + include, source, "-o", exe]
    subprocess.run(command, env=env, cwd=directory, check=True)
    return exe


def example(length, seed=1):
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((length, FEATURES), dtype=np.float32)
    x[0, 32:544] = 0  # No entities.
    x[1::2, 48:544] = 0  # Two entities.
    mask = np.ones((length, 4, 3), dtype=bool)
    mask[:, 0, 2] = False
    mask[::2, 1, 1:] = False
    reward = np.zeros(length, dtype=np.float32)
    reward[-1] = 1 if seed % 2 else -1
    return {"x": x, "mask": mask, "a": np.zeros((length, 4), dtype=np.int64), "reward": reward}


@torch.no_grad()
def annotate(learner, episode):
    x, mask, a = (torch.as_tensor(episode[k], device=learner.device) for k in ("x", "mask", "a"))
    logits, values, _ = learner.model(x.unsqueeze(0))
    logp, _ = action_stats(logits[0], mask, a)
    return dict(episode, value=values[0].cpu().numpy(), logp=logp.cpu().numpy())


class LearningTests(unittest.TestCase):
    @unittest.skipUnless(torch.cuda.is_available(), "needs CUDA")
    def test_long_cpu_behavior_matches_cuda_and_rejects_changes(self):
        cpu = Learner("cpu", seed=121)
        gpu = Learner("cuda", seed=121)
        gpu.model.load_state_dict(cpu.model.state_dict())
        game = annotate(cpu, example(469))
        original = torch.backends.cudnn.allow_tf32
        observed = []
        handle = gpu.model.conv1.register_forward_pre_hook(
            lambda *_: observed.append(torch.backends.cudnn.allow_tf32)
        )
        self.addCleanup(handle.remove)
        bad = dict(game, logp=game["logp"].copy())
        bad["logp"][225] += 0.05
        with self.assertRaisesRegex(RuntimeError, "stale"):
            gpu.ppo([bad], epochs=1, verify=True)
        self.assertEqual(gpu.updates, 0)
        self.assertEqual(torch.backends.cudnn.allow_tf32, original)
        self.assertEqual(gpu.ppo([game], epochs=1, verify=True)["steps"], 469)
        self.assertTrue(observed)
        self.assertFalse(any(observed))
        self.assertEqual(torch.backends.cudnn.allow_tf32, original)

    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)
        RUNTIME.mkdir(exist_ok=True)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def test_gae_terminal(self):
        values = np.array([0.5, 0.25, 0.75], dtype=np.float32)
        adv, returns = gae([0, 1, -1], values, gamma=0.9, lam=0.8)
        np.testing.assert_allclose(adv, [-0.1562, 0.165, -1.75], atol=1e-6)
        np.testing.assert_allclose(returns, [0.3438, 0.415, -1], atol=1e-6)

    def test_legal_probabilities(self):
        logits = torch.tensor([[200.0, 0.0, 0.0]] * 4, requires_grad=True)
        mask = torch.tensor([[False, True, True]] + [[False, True, False]] * 3)
        logp, entropy = action_stats(logits, mask, torch.ones(4, dtype=torch.long))
        self.assertAlmostEqual(logp.item(), -np.log(2), places=6)
        self.assertAlmostEqual(entropy.item(), np.log(2), places=6)
        (logp + entropy).backward()
        self.assertTrue(torch.isfinite(logits.grad).all())
        self.assertTrue((logits.grad[~mask] == 0).all())

    def test_reject_corrupt_rollouts(self):
        learner = Learner("cpu")
        game = example(3)
        game["mask"][0, 0] = False
        with self.assertRaisesRegex(ValueError, "illegal"):
            learner.bc([game])
        game = example(3)
        game["x"][1, 2] = np.nan
        with self.assertRaisesRegex(ValueError, "invalid x"):
            learner.bc([game])
        self.assertEqual(learner.updates, 0)

    def test_training_and_resume(self):
        learner = Learner("cpu")
        games = [example(72), example(7, seed=2)]
        before = annotate(learner, games[0])["logp"].mean()
        scores = learner.bc(games, epochs=3)
        self.assertEqual(scores["steps"], 79)
        annotated = [annotate(learner, ep) for ep in games]
        self.assertGreater(annotated[0]["logp"].mean(), before)
        with TemporaryDirectory(dir=RUNTIME) as tmp:
            path = Path(tmp) / "snapshot.pt"
            learner.save(path)
            restored = Learner("cpu", seed=123).load(path)
        self.assertEqual(restored.updates, 3)
        self.assertTrue(torch.equal(learner.rng.get_state(), restored.rng.get_state()))
        head = learner.model.out.weight.detach().clone()
        scores = learner.ppo(annotated, epochs=1)
        self.assertAlmostEqual(scores["approx_kl"], 0.0, places=6)
        self.assertEqual(scores["clip_fraction"], 0)
        self.assertTrue(np.isfinite(list(scores.values())).all())
        self.assertFalse(torch.equal(head, learner.model.out.weight))
        self.assertEqual(scores, restored.ppo(annotated, epochs=1))
        for live, resumed in zip(learner.model.parameters(), restored.model.parameters(), strict=True):
            torch.testing.assert_close(live, resumed, rtol=0, atol=0)
        # An intentionally stale policy exercises ratio clipping.
        stale = dict(annotated[0], logp=annotated[0]["logp"] - 1)
        self.assertGreater(learner.ppo([stale], epochs=1)["clip_fraction"], 0.9)

    def test_native_parity(self):
        learner = Learner("cpu", seed=102)
        learner.bc([example(16)], epochs=2)
        x = example(80, seed=18)["x"]
        with torch.no_grad():
            logits, values, _ = learner.model(torch.from_numpy(x).unsqueeze(0))
            expected = torch.cat([logits.flatten(-2), values.unsqueeze(-1)], -1)[0].numpy()
        with TemporaryDirectory(dir=RUNTIME) as tmp:
            directory = Path(tmp)
            exe = build_probe(directory)
            weights, inputs, outputs = (directory / k for k in ("policy.bin", "x.bin", "y.bin"))
            learner.export(weights)
            x.tofile(inputs)
            command = [exe, weights, inputs, outputs]
            subprocess.run(command, check=True)
            actual = np.fromfile(outputs, dtype="<f4").reshape(-1, 13)
            np.testing.assert_allclose(actual, expected, atol=3e-6, rtol=1e-5)
            weights.write_bytes(weights.read_bytes()[:-4])
            self.assertEqual(subprocess.run(command).returncode, 2)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA unavailable")
    def test_cuda_update(self):
        learner = Learner("cuda")
        games = [example(68), example(4, seed=2)]
        learner.bc(games, epochs=1)
        result = learner.ppo([annotate(learner, ep) for ep in games], epochs=1)
        self.assertTrue(np.isfinite(list(result.values())).all())
        self.assertEqual(result["updates"], 2)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA unavailable")
    def test_packed_gpu_parity_and_stale_rejection(self):
        ref = Learner("cuda", seed=7, accelerated=False)
        fast = Learner("cuda", seed=7)
        games = [annotate(ref, example(n, n + 1)) for n in [1, 65, 123, 3, 64, 137, 29, 51, 70]]
        bad = [*games[:-1], dict(games[-1], value=games[-1]["value"] + 0.05)]
        with self.assertRaisesRegex(RuntimeError, "value mismatch"):
            fast.ppo(bad, epochs=1, verify=True)
        self.assertEqual(fast.updates, 0)
        a = ref.ppo(games, epochs=1, verify=True)
        b = fast.ppo(games, epochs=1, verify=True)
        for key in ("loss", "policy_loss", "value_loss", "approx_kl", "entropy"):
            self.assertAlmostEqual(a[key], b[key], places=5)
        for p, q in zip(ref.model.parameters(), fast.model.parameters(), strict=True):
            torch.testing.assert_close(p, q, atol=5e-5, rtol=1e-5)
        with TemporaryDirectory(dir=RUNTIME) as tmp:
            path = Path(tmp) / "packed.pt"
            fast.save(path)
            cpu = Learner("cpu").load(path)
            self.assertEqual(cpu.bc([example(3)], epochs=1)["updates"], 3)


if __name__ == "__main__":
    unittest.main()
