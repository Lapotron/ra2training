"""Source-addressed CUDA learner build. This module never imports PyTorch."""
import argparse
import hashlib
import json

from .bindings import HERE, ROOT, digest

RECIPE = ("learner.cu", "build-learner.ps1", "learner_build.py")
BASE = ROOT / "runtime" / "gpu-learner"


def sources():
    return {name: digest(HERE / name) for name in RECIPE}


def directory():
    key = hashlib.sha256(json.dumps(sources(), sort_keys=True).encode()).hexdigest()
    target = BASE / key[:16]
    if target.resolve() != target:
        raise ValueError("Redirected CUDA learner directory")
    return target


def _record(root):
    binary = root / "learner.dll"
    if binary.resolve(strict=True) != binary:
        raise ValueError("Redirected CUDA learner DLL")
    return dict(files=sources(), dll=digest(binary))


def checked():
    root = directory()
    manifest = root / "build.json"
    if not manifest.is_file():
        raise FileNotFoundError("Run gpu_sim/build-learner.ps1 before using --fused")
    if manifest.resolve(strict=True) != manifest:
        raise ValueError("Redirected CUDA learner manifest")
    value = json.loads(manifest.read_bytes())
    if value != _record(root) or directory() != root:
        raise ValueError("Learner build no longer matches its source or binary")
    return root / "learner.dll", value


def seal(path):
    root = directory()
    if str(root) != path:
        raise ValueError("CUDA learner sources changed during compilation")
    record = _record(root)
    with (root / "build.json").open("x", encoding="utf-8") as handle:
        json.dump(record, handle, indent=2)
    checked()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seal")
    parser.add_argument("--verify", action="store_true")
    options = parser.parse_args()
    if options.seal:
        seal(options.seal)
    elif options.verify:
        print(checked()[0])
    else:
        print(directory())
