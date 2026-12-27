"""Offline tests for publishing only committed remote Ice checkpoints."""
import hashlib
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import checkpoint_sync as sync


class Hub:
    """Exercise commit & readback semantics without writing any real Hub files."""
    def __init__(self):
        self.commits = [{"ice-8m.pt": b"published root"}]
        self.lose_response = False
        self.race = False

    @property
    def head(self):
        return str(len(self.commits) - 1)

    def repo_info(self, repo, expand):
        assert repo == sync.REPO
        return SimpleNamespace(sha=self.head)

    def get_paths_info(self, repo, paths, revision):
        files = self.commits[int(revision)]
        return [
            SimpleNamespace(path=p, size=len(files[p]), lfs=(
                SimpleNamespace(sha256=hashlib.sha256(files[p]).hexdigest()) if p.endswith(".pt") else None))
            for p in paths if p in files
        ]

    def hf_hub_download(self, repo, path, revision, cache_dir):
        file = cache_dir / "download"
        file.write_bytes(self.commits[int(revision)][path])
        return file

    def create_commit(self, repo, operations, parent_commit, commit_message):
        if self.race:
            self.commits.append(dict(self.commits[-1], unrelated=b"other trainer"))
            self.race = False
        if parent_commit != self.head:
            raise ConnectionError("parent changed")
        files = self.commits[-1].copy()
        assert len(operations) == 4
        for op in operations:
            source = op.path_or_fileobj
            assert op.path_in_repo.startswith("remote/")
            files[op.path_in_repo] = source if isinstance(source, bytes) else Path(source).read_bytes()
        self.commits.append(files)
        if self.lose_response:
            self.lose_response = False
            raise ConnectionError("connection lost after commit")
        return SimpleNamespace(oid=self.head)


class CheckpointSync(unittest.TestCase):
    def setUp(self):
        base = Path(self.enterContext(TemporaryDirectory())).resolve()
        self.root = base / "runs" / "ice-remote-v0036"
        self.root.mkdir(parents=True)
        self.enterContext(patch.object(sync, "ROOT", base))
        self.enterContext(patch.dict(sys.modules, {
            "huggingface_hub": SimpleNamespace(CommitOperationAdd=SimpleNamespace)}))
        self.enterContext(patch("builtins.print"))
        self.api = Hub()
        settings = dict(experiment="remote-ice-v1", selfplay=True, verify_every_game=True, side=6,
                        parameters=7847173, batch=32, initial_policy="a"*64, parent="b"*64,
                        book=hashlib.sha256(b"opening").hexdigest(), battle_actor="private path")
        self.state = dict(settings=settings, initial_checkpoint=settings["parent"], history=[],
                          version=0, sha256=settings["initial_policy"])
        self.save()

    def save(self):
        (self.root / "state.json").write_bytes(sync.encoded(self.state))

    def advance(self, commit=True):
        n = self.state["version"] + 1
        path = self.root / f"v{n:04d}"
        for suffix, content in [(".book", b"opening"), (".pt", f"checkpoint {n}".encode()),
                                (".bin", f"binary {n}".encode())]:
            path.with_suffix(suffix).write_bytes(content)
        metrics = dict(stage="ppo", episodes=32, version=n, verified_games=32, ice_games=32,
                       trajectories=64 if n == 1 else 48, updates=n*18,
                       sha256=sync.digest(path.with_suffix(".bin")), book_sha256=self.state["settings"]["book"])
        games = [dict(verified=True, kind="selfplay", map="ice", policy=self.state["sha256"],
                      out="private path", seed=i) for i in range(32)]
        path.with_suffix(".json").write_bytes(sync.encoded(dict(metrics=metrics, games=games)))
        if commit:
            self.state["history"].append(metrics)
            self.state.update(version=n, sha256=metrics["sha256"], book_sha256=metrics["book_sha256"],
                              checkpoint_sha256=sync.digest(path.with_suffix(".pt")))
            self.save()

    def test_wait_for_commit_and_never_upload_private_data(self):
        self.advance(commit=False)
        sync.sync(self.root, self.api)
        self.assertEqual(self.api.head, "0")
        self.advance()
        sync.sync(self.root, self.api)
        sync.sync(self.root, self.api)
        self.assertEqual(self.api.head, "1")
        files = self.api.commits[-1]
        self.assertEqual(files.pop("ice-8m.pt"), b"published root")
        self.assertEqual({p.split("/")[-1] for p in files},
                         {"latest.json", "ice-8m.pt", "ice-8m.book", "checkpoint.json"})
        self.assertNotIn(b"private path", b"".join(files.values()))

    def test_start_at_newest_then_catch_up_with_historical_check(self):
        self.advance()
        self.advance()
        sync.sync(self.root, self.api)
        self.assertFalse(any("v0001/" in p for p in self.api.commits[-1]))
        self.advance()
        self.advance()
        with patch.object(sync, "check_historical") as historical:
            sync.sync(self.root, self.api)
            historical.assert_called_once()
        self.assertEqual(self.api.head, "3")
        self.assertEqual(json.loads((self.root / sync.CURSOR).read_bytes())["last"], 4)

    def test_conflict_and_disconnected_upload_are_idempotent(self):
        self.advance()
        self.api.race = True
        with self.assertRaises(ConnectionError):
            sync.sync(self.root, self.api)
        self.api.lose_response = True
        with self.assertRaises(ConnectionError):
            sync.sync(self.root, self.api)
        self.assertEqual(json.loads((self.root / sync.CURSOR).read_bytes())["last"], 0)
        sync.sync(self.root, self.api)
        self.assertEqual(self.api.head, "2")
        self.assertIn("unrelated", self.api.commits[-1])
        self.assertEqual(json.loads((self.root / sync.CURSOR).read_bytes())["last"], 1)

    def test_bad_receipt_or_hash_never_reaches_hub(self):
        self.advance()
        for suffix in (".pt", ".book", ".bin", ".json"):
            file = self.root / ("v0001" + suffix)
            original = file.read_bytes()
            if suffix == ".json":
                receipt = json.loads(original)
                receipt["games"][0]["verified"] = False
                file.write_bytes(sync.encoded(receipt))
            else:
                file.write_bytes(b"changed")
            with self.assertRaises(sync.SyncError):
                sync.sync(self.root, self.api)
            file.write_bytes(original)
        self.assertEqual(self.api.head, "0")

    def test_changed_remote_or_rewound_league_cannot_overwrite(self):
        self.advance()
        sync.sync(self.root, self.api)
        self.advance()
        files = self.api.commits[-1]
        latest = next(k for k in files if k.endswith("latest.json"))
        files[latest] = b"foreign version"
        with self.assertRaises(sync.SyncError):
            sync.sync(self.root, self.api)
        self.state.update(version=0, history=[])
        self.save()
        with self.assertRaises(sync.SyncError):
            sync.sync(self.root, self.api)
        self.assertEqual(self.api.head, "1")

    def test_dry_run_and_explicit_league_selection(self):
        self.advance()
        self.assertEqual(sync.select_run(None), self.root)
        self.assertIn("Verified locally", sync.sync(self.root, None, dry_run=True))
        self.assertFalse((self.root / sync.CURSOR).exists())
        other = self.root.with_name("ice-remote-v0041")
        other.mkdir()
        (other / "state.json").write_text("{}")
        with self.assertRaises(sync.SyncError):
            sync.select_run(None)
        self.assertEqual(sync.select_run(other.name), other)
