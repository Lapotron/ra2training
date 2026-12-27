"""Portable checkpoint safety and evidence handling, no live games."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import arena
import remote_pack as pack
import remote_start as start
import training_replays as tr


class Portable(unittest.TestCase):
    def setUp(self):
        self.work = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.source = self.work / "From PC/superai"
        self.root = self.work / "Elsewhere/superai"
        self.run = self.root / "runs/ice-pairs"
        self.runtime = self.root / "runtime"
        self.runtime.mkdir(parents=True)
        self.run.mkdir(parents=True)
        self.marker = self.runtime / "windows-transfer.json"
        self.journal = self.run / "state.json"

    def test_capacity_limits(self):
        for threads, gib, slots in [(64,64,32),(18,32,16),(24,8,8),(4,4,1),(32,3,0)]:
            self.assertEqual(start.workers(threads, gib<<30),slots)

    def test_controller_relocation_is_narrow_retryable_and_hash_checked(self):
        ready = self.runtime / "remote-ready.json"
        self.enterContext(patch.multiple(start, ROOT=self.root, RUN=self.run, RUNTIME=self.runtime,
                                         MARKER=self.marker, READY=ready))
        start.save(self.marker, dict(source_root=str(self.source), version=7, checkpoint="abc",
                                    committed_ns=1700000000000000000))
        for i, actor in enumerate(start.ACTORS):
            relative = Path("runtime/campaign-io") / actor / "frontier-io.exe"
            exe = self.root / relative
            exe.parent.mkdir(parents=True)
            exe.write_bytes(b"trained")
            start.save(exe.with_name("field.json"),
                       dict(hashes=[dict(Path=str(self.source / relative), Hash=start.sha(exe))]))
            if i == 0:
                state = dict(version=7, checkpoint_sha256="abc", settings=dict(
                    player=start.sha(exe), battle_actor=str(self.source / relative)))
                start.save(self.journal, state)
                intended = exe
        exe.write_bytes(b"changed")
        with self.assertRaises(ValueError):
            start.relocate()
        self.assertEqual(start.read(self.journal), state)
        exe.write_bytes(b"trained")
        start.relocate()
        start.relocate()
        current = start.read(self.journal)
        self.assertEqual(current["settings"]["battle_actor"],str(intended))
        self.assertEqual(self.journal.stat().st_mtime_ns,1700000000000000000)
        self.assertEqual(start.read(self.run / "live.json")["phase"],"idle")

    def test_inspection_maps_only_the_original_tree(self):
        self.enterContext(patch.multiple(arena, RUNTIME=self.runtime, ROOT=self.root))
        self.addCleanup(tr._original_root.cache_clear)
        tr._original_root.cache_clear()
        start.save(self.marker, dict(source_root=str(self.source)))
        self.assertEqual(tr._local(self.source / "runs/ice-pairs"),self.run)
        outside = self.source.parent / "other/a"
        self.assertEqual(tr._local(outside),outside)
        self.assertEqual(tr._local(self.run),self.run)
        with self.assertRaises(ValueError):
            tr._local(self.source / "../outsider")

    def test_only_complete_rounds_are_allowed(self):
        rows = []
        metrics = dict(version=1,verified_games=32)
        for i in range(32):
            folder = self.run / f"games/0001-{i:02}-123abc"
            folder.mkdir(parents=True)
            rows.append(dict(verified=True,out=str(folder)))
        doc = dict(games=rows,metrics=metrics)
        self.assertEqual(len(pack.game_folders(self.run,1,doc,metrics)),32)
        for bad in (rows[:-1], rows[:-1]+[rows[0]], rows[:-1]+[dict(rows[-1],verified=False)],
                    rows[:-1]+[dict(rows[-1],out=str(self.run.parent / "0001-31-123abc"))]):
            with self.assertRaises(ValueError):
                pack.game_folders(self.run,1,dict(doc,games=bad),metrics)

    def test_incomplete_refresh_keeps_the_previous_export(self):
        path = self.work / "Ice.zip"
        path.write_bytes(b"old")
        with self.assertRaisesRegex(ValueError,"Duplicate files"):
            with pack.archive(path) as z:
                z.writestr("aa","first")
                z.writestr("AA","second")
        self.assertEqual(path.read_bytes(),b"old")

    def test_refresh_rejects_a_gap_or_damaged_static_package(self):
        manifest = self.work / "manifest.json"
        start.save(manifest,dict(version=2,files=[dict(name="History-0002-0002.zip",sha256="abc")]))
        with self.assertRaisesRegex(ValueError,"history sequence"):
            pack.refresh(self.work)
        start.save(manifest,dict(version=2,files=[dict(name="NVIDIA.zip",sha256="abc")]))
        (self.work / "NVIDIA.zip").write_bytes(b"partial")
        with self.assertRaisesRegex(ValueError,"Digest mismatch"):
            pack.refresh(self.work)


if __name__ == "__main__":
    unittest.main()
