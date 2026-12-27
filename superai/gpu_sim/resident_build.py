"""Source and binary check for the separate cross-play kernel."""
import argparse
import hashlib
import json

from .bindings import HERE, ROOT, digest, sources


def inputs():
    return sources() | {name: digest(HERE / name) for name in
                        ("resident.cu", "resident_build.py", "build-resident.ps1")}


def directory():
    key = hashlib.sha256(json.dumps(inputs(), sort_keys=True).encode()).hexdigest()
    return ROOT / "runtime" / "gpu-resident" / key[:16]


def checked(seal=None):
    root = directory()
    path = root / "resident.dll"
    receipt = root / "build.json"
    if path.resolve(strict=True) != path or receipt.resolve() != receipt:
        raise ValueError("Redirected build")
    record = dict(files=inputs(), dll=digest(path))
    if seal is not None:
        if seal != str(root):
            raise ValueError("Changed input during build")
        with receipt.open("x", encoding="utf-8") as file:
            json.dump(record, file, indent=2)
    if record != json.loads(receipt.read_bytes()) or directory() != root:
        raise ValueError("Mismatched resident kernel")
    return path, record


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seal")
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if args.verify or args.seal:
        checked(args.seal)
    else:
        print(directory())
