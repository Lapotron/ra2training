"""File transfer only. No game assets, network, models or live training required."""
import io
from pathlib import Path
import stat
import tempfile
import unittest
from unittest.mock import patch
import warnings
import zipfile

import pool_bundle as bundle


class TestPoolBundle(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.source = root/"game"
        self.destination = root/"empty"
        self.destination.mkdir()
        self.populate(bundle.REQUIRED)

    def populate(self, names):
        for name in names:
            path = self.source/name
            path.parent.mkdir(exist_ok=True, parents=True)
            path.write_bytes((name+"\n").encode()*15)

    def archive(self, *extra, omit=(), compression=zipfile.ZIP_DEFLATED):
        with io.BytesIO() as raw, warnings.catch_warnings():
            warnings.simplefilter("ignore",UserWarning)
            with zipfile.ZipFile(raw,"w",compression=compression) as z:
                for name in sorted(bundle.REQUIRED.difference(omit)):
                    z.writestr(name,b"data")
                for item in extra:
                    z.writestr(item,b"untrusted")
            return raw.getvalue()

    def assert_files(self, expected, dual):
        data = bundle.pack(self.source,dual)
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            self.assertEqual(set(z.namelist()),expected)
            self.assertTrue(all(m.compress_type==zipfile.ZIP_DEFLATED for m in z.infolist()))
        bundle.unpack(data,self.destination,dual)
        files = {f.relative_to(self.destination).as_posix() for f in self.destination.rglob("*")
                 if f.is_file()}
        self.assertEqual(files,expected)
        for name in expected:
            self.assertEqual((self.destination/name).read_bytes(),(self.source/name).read_bytes())

    def test_historical_seat_can_sell_and_results_are_local(self):
        self.populate(("verify.log", "result.json", "battle-host.json", "player.exe", "actor.bin",
                       "checkpoint.pt", "mirror-sales.txt"))
        self.assert_files(bundle.REQUIRED|{"mirror-sales.txt"},False)

    def test_mirror_round_trip(self):
        self.populate(bundle.MIRROR | bundle.OPTIONAL)
        self.assert_files(bundle.REQUIRED | bundle.MIRROR | bundle.OPTIONAL, True)

    def test_missing_or_wrong_seats(self):
        with self.assertRaises(ValueError):
            bundle.pack(self.source,True)
        with self.assertRaises(ValueError):
            bundle.unpack(bundle.pack(self.source,False),self.destination,True)
        self.populate(bundle.MIRROR)
        with self.assertRaises(ValueError):
            bundle.pack(self.source,False)
        with self.assertRaises(ValueError):
            bundle.unpack(bundle.pack(self.source,True),self.destination,False)
        with self.assertRaises(ValueError):
            bundle.unpack(self.archive("sales.txt",omit={"steps.dat"}),self.destination,False)
        self.assertFalse(any(self.destination.iterdir()))

    def test_only_exact_unlinked_deflated_file_names(self):
        link = zipfile.ZipInfo("sales.txt")
        link.compress_type = zipfile.ZIP_DEFLATED
        link.external_attr = (stat.S_IFLNK | 0o777) << 16
        for item in ("../sales.txt","match/../sales.txt","/sales.txt","C:/sales.txt",
                     "MATCH/manifest.json","steps.dat:extra","duel.json","player.exe",
                     "verify.log","battle-host.json","result.json", "match/", link):
            with self.subTest(name=item),self.assertRaises(ValueError):
                bundle.unpack(self.archive(item),self.destination,False)
        with self.assertRaises(ValueError):
            bundle.unpack(self.archive(compression=zipfile.ZIP_STORED),self.destination,False)
        self.assertFalse(any(self.destination.iterdir()))

    def test_existing_files_are_untouched(self):
        data = bundle.pack(self.source,False)
        dest = self.destination/"duel.json"
        dest.write_bytes(b"pinned")
        with self.assertRaises(ValueError):
            bundle.unpack(data,self.destination,False)
        self.assertEqual(dest.read_bytes(),b"pinned")
        self.assertEqual(list(self.destination.iterdir()),[dest])

    def test_linked_source_is_rejected(self):
        (self.source/"sales.txt").hardlink_to(self.source/"duel.json")
        with self.assertRaises(ValueError):
            bundle.pack(self.source,False)

    def test_size_limits_and_bad_zip(self):
        data = bundle.pack(self.source,False)
        total = sum((self.source/f).stat().st_size for f in bundle.REQUIRED)
        for key, limit in (("MAX_PACKED",len(data)-1), ("MAX_UNPACKED",total-1)):
            with self.subTest(bound=key),patch.object(bundle,key,limit):
                with self.assertRaises(ValueError):
                    bundle.pack(self.source,False)
                with self.assertRaises(ValueError):
                    bundle.unpack(data,self.destination,False)
        for bad in (b"", data[:-1], data+b"tail", data.replace(b"PK\x01\x02",b"xxxx",1)):
            with self.assertRaises(ValueError):
                bundle.unpack(bad,self.destination,False)
        self.assertFalse(any(self.destination.iterdir()))
