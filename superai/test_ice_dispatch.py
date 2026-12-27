"""Offline tests. No actor, engine or training process is started."""
from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import ice_dispatch as dispatch


class DispatchTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.version = dispatch.WINDOW + 1
        self.indices = list(range(42))
        self.history = []
        self.state = dict(settings=dict(side=6, seed=510000), history=self.history,
                          ice_only=dict(version=self.version + 1))
        for v in range(1, self.version + 1):
            self.commit(v)
        self.jobs = self.fixtures(self.version)

    def fixtures(self, frozen):
        return [(self.root / "unused", {"side": 6}, {"bot": "native-brutal", "side": (0, 6, 9)[i // 2 % 3]},
                 "ice", 610000 + frozen * 42 + i, bool(i % 2), "brutal", str(frozen), None)
                for i in self.indices]

    def commit(self, v):
        meta = dict(stage="ppo", version=v, workers=32, sha256=str(v), episodes=42,
                    first_game_index=(v - 1) * 42, collect_s=13, frame_limit=50000)
        self.history.append(meta)
        games = []
        for job in self.fixtures(v - 1):
            side, swap = job[2]["side"], job[5]
            duration = 1 + side + int(swap)
            games.append(dict(policy=job[7], kind="brutal", enemy="native-brutal",
                              seed=job[4], status="finished", stateHash="abcd", map="ice",
                              frames_played=duration * 1000, verified=False,
                              wall_s=duration, enemy_side=side, swap=swap))
        self.state.update(version=v, sha256=str(v))
        (self.root / "state.json").write_text(json.dumps(self.state))
        (self.root / f"v{v:04d}.json").write_text(json.dumps(dict(metrics=meta, games=games)))

    def order(self):
        return dispatch.order(self.root, self.version, self.jobs, 32)

    def test_stable_indices_no_current_artifacts(self):
        seen = []
        read = dispatch._read

        def track(path):
            seen.append(path.name)
            return read(path)

        before = deepcopy(self.jobs)
        (self.root / f"v{self.version + 1:04d}.json").write_text("must never read me")
        with patch.object(dispatch, "_read", track):
            indices = self.order()
        self.assertEqual(seen, ["state.json"] + [f"v{i:04d}.json" for i in range(2, self.version + 1)])
        self.assertEqual(indices, sorted(self.indices, key=lambda i: -(i % 6)))
        self.assertEqual(self.jobs, before)
        self.assertEqual(self.order(), indices)
        completed = {i: self.jobs[i] for i in reversed(indices)}
        self.assertEqual([completed[i] for i in self.indices], before)

    def test_foreign_jobs_and_worker_limits_preserve_original(self):
        for workers in (0, 1, 33, 42):
            self.assertEqual(dispatch.order(self.root, self.version, self.jobs, workers), self.indices)
        base = self.jobs[0]
        for k, v in ((6, "development"), (7, "another-policy"), (4, 441300000)):
            self.jobs[0] = (*base[:k], v, *base[k+1:])
            self.assertEqual(self.order(), self.indices)
        self.jobs[0] = (*base[:3], "dune", *base[4:])
        self.assertEqual(self.order(), self.indices[1:] + [0])

    def test_inconsistent_or_missing_commit_falls_back(self):
        p = self.root / "v0012.json"
        original = dispatch._read(p)
        for key, value in (("kind", "qualification"), ("status", "forfeit"),
                           ("policy", "unknown"), ("seed", 999999999)):
            altered = deepcopy(original)
            altered["games"][0][key] = value
            p.write_text(json.dumps(altered))
            self.assertEqual(self.order(), self.indices)
        original["games"].pop()
        p.write_text(json.dumps(original))
        self.assertEqual(self.order(), self.indices)
        p.unlink()
        self.assertEqual(self.order(), self.indices)

    def test_forward_simulation(self):
        self.commit(self.version + 1)
        [row] = dispatch.compare(self.root)
        self.assertEqual(row["version"], self.version + 1)
        self.assertEqual(row["play_s"], row["including_checks_s"])
        self.assertEqual(row["play_s"]["lower_bound"], 11)
        self.assertLess(row["play_s"]["proposed"], row["play_s"]["original"])
        self.assertEqual(dispatch._span([2] * 42, self.indices), 4)


if __name__ == "__main__":
    unittest.main()
