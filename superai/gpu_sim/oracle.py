"""Regenerate the VERA CPU reference without starting matches or modifying the engine."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import subprocess

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
ARENA = ROOT.parent / "ra-arena"
LIB = ARENA / "target/release/deps"
RULES = ROOT / "runtime/ini/rulesmd.ini"
KERNEL = ARENA / "third_party/vera20k/src/sim/combat/damage/kernel.rs"
ORACLE = HERE / "oracle.json"
REV = "b91bfb84d40a21e1380522c1d33c61fd32fb5ee2"


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def native():
    rev = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ARENA, text=True).strip()
    if rev != REV:
        raise ValueError("Engine revision changed")
    libs = {}
    for name in ("vera20k_core", "vera20k_sim_production"):
        path, = LIB.glob("lib" + name + "-*.rlib")
        libs[name] = path
    program = ROOT / "runtime/warp-oracle/oracle.exe"
    program.parent.mkdir(exist_ok=True, parents=True)
    args = ["rustc", "+1.98.0", "--edition=2024", "-L", "dependency=" + str(LIB)]
    for name, path in libs.items():
        args += ["--extern", f"{name}={path}"]
    subprocess.run([*args, HERE / "oracle.rs", "-o", program], cwd=ROOT, check=True)
    output = subprocess.check_output([program], cwd=ROOT, text=True)
    inputs = dict(rules=digest(RULES), kernel=digest(KERNEL), probe=digest(HERE / "oracle.rs"),
                  **{name: digest(path) for name, path in libs.items()})
    return output, inputs


def decode(lines, inputs):
    units = {}
    materials = {}
    for line in lines.splitlines():
        tag, name, *args = line.split()
        if tag == "M":
            materials[name] = int(args[0])
        elif tag == "U":
            hp, cost, duration, rate, build, speed, kind, armor, storage = args
            units[name] = dict(hp=int(hp), cost=int(cost), duration=int(duration),
                               rate=int(rate), build=int(build), speed=int(speed),
                               armor_name=kind, armor=int(armor), storage=int(storage),
                               weapon=None, warhead=None, range=0, damage=0, rof=0, burst=0,
                               modifiers={}, direct={}, in_range=[])
        elif tag == "W":
            weapon, warhead, reach, damage, rof, burst = args
            units[name].update(weapon=weapon, warhead=warhead, range=int(reach),
                               damage=int(damage), rof=int(rof), burst=int(burst))
        elif tag == "H":
            armor, verse, hit = args
            units[name]["modifiers"][armor] = float(verse)
            units[name]["direct"][armor] = int(hit)
        elif tag == "R":
            units[name]["in_range"].append(list(map(int, args)))
        else:
            raise ValueError(line)
    for u in units.values():
        if u["build"] != u["rate"] * 54:
            raise ValueError("Factory cadence changed")
        if u["weapon"] and (len(u["direct"]) != 11 or not u["range"] or not u["damage"]):
            raise ValueError("Incomplete gun")
        u["hits"] = {code: u["direct"][v["armor_name"]] if u["weapon"] else 0
                     for code, v in units.items()}
    if len(units) != 9 or set(materials) != {"ore", "gems"}:
        raise ValueError("Incomplete probe")
    return dict(arena_commit=REV, sha256=inputs, materials=materials, units=units)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="Rebuild the fixture")
    opts = parser.parse_args()
    result = decode(*native())
    if opts.write:
        ORACLE.write_text(json.dumps(result, indent=2) + "\n", encoding="utf8", newline="\n")
    if json.loads(ORACLE.read_bytes()) != result:
        raise SystemExit("Reference differs from checked fixture")
    print("Verified 9 unit types, 66 warhead/armor pairs and 54 range probes")
