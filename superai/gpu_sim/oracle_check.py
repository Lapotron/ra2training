"""Offline conformance of C++/CUDA host functions to the linked VERA probe."""

import json
import subprocess

if __package__:
    from . import oracle
else:
    import oracle


def main():
    data = oracle.decode(*oracle.native())
    if json.loads(oracle.ORACLE.read_bytes()) != data:
        raise ValueError("Frozen VERA input or reference changed")
    root = oracle.ROOT / "runtime/warp-oracle"
    command = r"""
$ErrorActionPreference='Stop'
if (!(Get-Command cl.exe -ErrorAction SilentlyContinue)) {
    $vs=& "${Env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe" -latest -products '*' -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
    & "$vs\Common7\Tools\Launch-VsDevShell.ps1" -Arch amd64 -HostArch amd64 -SkipAutomaticLocation
}
cl.exe /nologo /std:c++20 /O2 /EHsc /utf-8 /permissive- /W4 ../../gpu_sim/oracle_check.cpp /Fe:compare.exe
exit $LASTEXITCODE
"""
    subprocess.run(["powershell.exe", "-NoProfile", "-Command", command], cwd=root, check=True)
    codes = "HARV HTNK E2 MTNK LTNK APOC NAREFN NAWEAP NACNST".split()
    quantities = "hp cost duration rate speed range damage rof".split()
    units, materials = data["units"], data["materials"]
    expected = [[materials["ore"], materials["gems"], units["HARV"]["storage"]]]
    queries, booleans = [], []
    for i, name in enumerate(codes, 1):
        u = units[name]
        expected.append([u[k] for k in quantities] + [u["hits"][other] for other in codes])
        for dx, dy, _, accepted in u["in_range"]:
            queries.append(f"{i} {dx} {dy}\n")
            booleans.append([accepted])
    result = subprocess.check_output([root / "compare.exe"], input="".join(queries), text=True)
    rows = [list(map(int, line.split())) for line in result.splitlines()]
    for i, (want, got) in enumerate(zip(expected + booleans, rows, strict=True)):
        if want != got:
            raise ValueError(f"Reference mismatch on row {i}. VERA {want}, host {got}")
    print("Linked VERA vs shared C++ functions passed on 9 stat rows, 81 hits, 54 ranges and ore values")


if __name__ == "__main__":
    main()
