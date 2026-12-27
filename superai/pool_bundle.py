"""Transfer one Ice self-play game's evidence between trusted training PCs.

Only the collector's inputs and traces travel. Verification, scoring and the
local receipt are the coordinator's job. Unpack only into a private, empty
staging directory and discard it on failure. No archive path is extracted.
"""
import io
import os
from pathlib import Path
import stat
import struct
import zipfile
import zlib


MAX_PACKED = 64 * 1024 * 1024
MAX_UNPACKED = 160 * 1024 * 1024
REQUIRED = frozenset((
    "match/manifest.json", "match/engine/round-1.json", "match/results.jsonl",
    "match/replays/round-1.json", "duel.json", "sample.book", "choice.txt",
    "steps.dat", "influence.csv", "cash.csv", "distress.csv", "squad.csv",
))
MIRROR = frozenset(("mirror.dat", "mirror-influence.csv", "mirror-squad.csv"))
# Even a historical opponent can sell a building.
OPTIONAL = frozenset(("sales.txt", "mirror-sales.txt", "match/engine/round-1.stderr.log"))
_DIRS = ("match", "match/engine", "match/replays")
_END = struct.Struct("<4s4H2IH")
_LOCAL_HEADER_BYTES = 30  # Classic ZIP local file header, before name and extra fields.


def _required(dual):
    if type(dual) is not bool:
        raise ValueError("Expected a boolean mirror flag")
    return REQUIRED | MIRROR if dual else REQUIRED


def _directory(path):
    info = path.lstat()
    if not stat.S_ISDIR(info.st_mode) or _reparse(info):
        raise ValueError("Expected a real directory")


def _reparse(info):
    return getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT


class _Buffer(io.BytesIO):
    def write(self, data):
        if self.tell() + len(data) > MAX_PACKED:
            raise ValueError("Packed game exceeds the transfer limit")
        return super().write(data)


def _copy(source, target, size):
    while size:
        block = source.read(min(1024*1024, size))
        if not block:
            raise ValueError("Truncated game file")
        target.write(block)
        size -= len(block)
    if source.read(1):
        raise ValueError("Game file size changed")


def pack(folder: Path, dual: bool) -> bytes:
    """Read a fixed allowlist. Never recurse over a worker directory."""
    required = _required(dual)
    _directory(folder)
    for sub in _DIRS:
        _directory(folder/sub)
    files, total = {}, 0
    for name in sorted(REQUIRED | MIRROR | OPTIONAL):
        try:
            info = (folder/name).lstat()
        except FileNotFoundError:
            if name in required:
                raise ValueError("Incomplete game evidence") from None
            continue
        if (name not in required | OPTIONAL or not stat.S_ISREG(info.st_mode)
                or _reparse(info) or info.st_nlink != 1):
            raise ValueError("Unexpected mirror or linked game evidence")
        total += info.st_size
        if total > MAX_UNPACKED:
            raise ValueError("Game evidence exceeds the transfer limit")
        files[name] = info
    with _Buffer() as buf:
        with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED, compresslevel=1, allowZip64=False) as z:
            for name, info in files.items():
                with (folder/name).open("rb") as source, z.open(name, "w") as target:
                    if not os.path.samestat(info, os.fstat(source.fileno())):
                        raise ValueError("Game evidence changed while packing")
                    _copy(source, target, info.st_size)
        return buf.getvalue()


def _count(data):
    # Check the small, single-disk directory before ZipFile allocates entries.
    # This wire format requires no preamble, ZIP64, comments or metadata.
    if not isinstance(data, bytes) or not _END.size <= len(data) <= MAX_PACKED:
        raise ValueError("Invalid game bundle size")
    magic, disk, start, entries, count, size, offset, comment = _END.unpack_from(data, len(data)-_END.size)
    if (magic != b"PK\x05\x06" or disk or start or comment or entries != count
            or data[-_END.size-20:-_END.size-16] == b"PK\x06\x07"  # ZIP64 locator
            or not len(REQUIRED) <= count <= len(REQUIRED | MIRROR | OPTIONAL)
            or size > 256*count or offset + size + _END.size != len(data)):
        raise ValueError("Invalid game bundle directory")
    return count


def _members(z, count, required):
    names = set()
    total = offset = 0
    for f in z.infolist():
        name = f.orig_filename  # Before Windows slash and NUL normalization.
        if (name not in required | OPTIONAL or f.filename != name or name in names
                or f.header_offset != offset
                or f.compress_type != zipfile.ZIP_DEFLATED or f.flag_bits or f.extra or f.comment
                or stat.S_IFMT(f.external_attr >> 16) not in (0, stat.S_IFREG)
                or f.external_attr & (stat.FILE_ATTRIBUTE_DIRECTORY | stat.FILE_ATTRIBUTE_REPARSE_POINT)):
            raise ValueError("Unexpected game bundle entry")
        names.add(name)
        # No embedded preamble, gaps, local extra fields, or trailing payloads.
        offset += _LOCAL_HEADER_BYTES + len(name) + f.compress_size
        total += f.file_size
        if total > MAX_UNPACKED:
            raise ValueError("Unpacked game exceeds the transfer limit")
    if len(names) != count or not required <= names or offset != z.start_dir:
        raise ValueError("Incomplete game bundle")
    return sorted(names)


def unpack(data: bytes, folder: Path, dual: bool) -> None:
    """Accept only worker evidence. Never reuse files or trust ZIP permissions."""
    required = _required(dual)
    count = _count(data)
    _directory(folder)
    if any(folder.iterdir()):
        raise ValueError("Expected an empty staging directory")
    try:
        with zipfile.ZipFile(io.BytesIO(data), "r") as z:
            names = _members(z, count, required)
            for sub in _DIRS:
                (folder/sub).mkdir()
            for name in names:
                with z.open(name) as source, (folder/name).open("xb") as target:
                    _copy(source, target, z.getinfo(name).file_size)
    except (zipfile.BadZipFile, zlib.error, EOFError, NotImplementedError, struct.error) as exc:
        raise ValueError("Corrupt game bundle") from exc
