"""Check the exact CUDA ABI over sparse, duplicated and large synthetic lists."""
import ctypes as c
import itertools
from collections import Counter
from pathlib import Path
import sys


def check(library):
    dll = c.CDLL(str(Path(library).resolve()))
    launch = dll.vera_sight_project
    u32, u64, u16 = c.c_uint32, c.c_uint64, c.c_uint16
    launch.argtypes = [c.POINTER(u32), u32, c.POINTER(u64), u32, u32, c.POINTER(u16)]
    launch.restype = c.c_int
    values = (0, 1, 2, 0x7fffffff, 0x80000000, 0xffffffff)
    records = [(i % 203, *row) for i, row in enumerate(
        itertools.product(values, values, values, values, range(8)))]
    records += [(0xffffffff, 0x80000000, 0x80000000, 0, 0, 7)]
    checked = 0
    for count in (0, 1, 255, 256, 257, len(records), 3):
        data = records[:count]
        inputs = (u32 * (count * 6))(*itertools.chain.from_iterable(data))
        out = (u16 * count)()
        for restore, sorted_ids in ((False, []), (True, []), (True, [0, 0, 2, 3, 3, 8, 0xffffffff])):
            alternate = (u64 * len(sorted_ids))(*sorted_ids)
            overlaps = Counter(sorted_ids)
            status = launch(inputs, count, alternate, len(alternate), restore, out)
            if status:
                raise RuntimeError(f"CUDA failed with status {status}")
            for actual, row in zip(out, data):
                index, local, allied, gap, friendly, flags = row
                opened, pending, transient = flags & 1, flags & 2, flags & 4
                expected = 0
                if not restore or local + allied > overlaps[index]:
                    expected = 256
                    if opened:
                        expected |= 1
                    if opened and (local or allied or transient):
                        expected |= 2
                    if c.c_int32(gap).value > 0:
                        expected |= 64 if opened else 68
                    if c.c_int32(friendly).value > 0:
                        expected |= 8
                    if local:
                        expected |= 16
                    if pending:
                        expected |= 32
                    if allied:
                        expected |= 128
                if actual != expected:
                    raise AssertionError((row, restore, actual, expected))
                checked += 1
    print(f"CUDA sight passed {checked} flag and admission comparisons")


if __name__ == "__main__":
    check(sys.argv[1])
