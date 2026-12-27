"""Build a private, opt-in .NET observation experiment. Run with Python 3.12.

No matches or deployment. Set RUNNER = runner() on an isolated Arena module
for a paired local trial. Keep the host and independent stock verifier pinned.
"""

from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import tempfile

import arena

BASE = arena.RUNTIME / "v1-runner"
DOTNET = arena.RUNTIME / "dotnet/dotnet.exe"
SOURCE = "c3f1ec31fc72a0dbea3ff1e524d5a6b49dec33ed2d7def97dcbb690ce8d022f6"
PLAYER = "3e961a5e750a83f771dacbb6c928e865aae69baa48f0e86f34f05a9c1b7988bc"
READER = "c920bdec98dc9299a96ce0ab1d1e4c5a102251ae89bf402217f93762617a4bcf"
STOCK = {
    "RaArena.exe": "29da40bb888bb7662c1f60ea635613f2913c5bbee1c18f6e8c5cf890da0d402f",
    "RaArena.dll": "8f5c9935ac770e1d0f5165414de0c76f8bc31783a3bdd4c6d5b8ba24fe880fbb",
}
BUILD = Path("dotnet/Arena/bin/Release/net8.0")

# These are the two reviewed V1 binaries. V2, other seats, evaluation,
# traces and unrecognized V1 builds keep the full stock projection.
PROJECTION = r"""
namespace RaArena;

internal sealed class LearnerTerrain
{
    internal static bool Eligible(ArenaConfig cfg, RoundSeat? seat, BotSpec spec, string? digest) =>
        cfg is { TrustedBots: true, Trace: "none", Rules: "full", GameMode: "yr:battle" } &&
        seat is { Name: "Learner", Side: 6, Native: false } &&
        spec.Kind == "exe" && spec.Args?.Contains("--rollout") == true &&
        digest is "__PLAYER__" or "__READER__";

    // TerrainMirror replaces an immutable record on each changed cell.
    // Reuse a sanitized record only on the very same object at this index.
    // Keep just the previous visible sample and never reuse a hidden cell.
    private TerrainCell[] previous = [];
    private TerrainCell[] filtered = [];

    internal NativeView WithoutZones(NativeView source)
    {
        var cells = source.Terrain;
        var next = new TerrainCell[cells.Length];
        for (int i = 0; i < cells.Length; ++i)
            next[i] = cells[i].Zones is null ? cells[i]
                : i < previous.Length && ReferenceEquals(cells[i], previous[i]) ? filtered[i]
                : cells[i] with { Zones = null };
        previous = cells;
        filtered = next;
        return source with { Terrain = next };
    }
}
"""


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def fingerprint(files):
    return sha256(b"".join(k.encode() + b"\0" + sha256(v).digest() for k, v in sorted(files.items()))).hexdigest()


def sources():
    a = arena.ARENA
    d = a / "dotnet"
    paths = [
        *d.glob("Arena/*.cs"), *d.glob("Arena/Backends/*.cs"),
        d / "Arena/Arena.csproj", d / "Arena/packages.lock.json",
        *[d / "Shared" / f for f in ("QualificationTable.cs", "MixedPolicy.cs", "WinX64BotImage.cs")],
        *a.glob("tests/protocol/*.hex"),
        *[a / "tests/protocol" / f for f in ("maps/catalog.json", "scenarios.json", "candidates.json", "view4.json")],
    ]
    files = {p.relative_to(a).as_posix(): p.read_bytes() for p in paths}
    if fingerprint(files) != SOURCE:
        raise ValueError("RA Arena sources changed. Review this private projection before rebuilding.")
    if any(digest(arena.RUNNER.with_name(name)) != h for name, h in STOCK.items()):
        raise ValueError("Stock Arena build changed")
    return files


def generated():
    files = sources()

    def replace(file, old, new):
        key = f"dotnet/Arena/{file}.cs"
        data = files[key]
        if data.count(old.encode()) != 1:
            raise ValueError(f"Unexpected source in {key}")
        files[key] = data.replace(old.encode(), new.encode())

    files["dotnet/Arena/LearnerTerrain.cs"] = PROJECTION.replace("__PLAYER__", PLAYER).replace("__READER__", READER).encode()
    replace("Tournament", "internal MatchInfo? Opening", """private readonly LearnerTerrain?[] _reduced = new LearnerTerrain?[count];
    internal MatchInfo? Opening""")
    replace("Tournament", "_sessions[seat]!.Seat = seat;", """_sessions[seat]!.Seat = seat;
                var prepared = scripts[round.Bots[seat]];
                if (trace is null && timing.Mode == "lockstep" &&
                    LearnerTerrain.Eligible(cfg, round.Seats?[seat], prepared.Spec, prepared.Sha256))
                    _reduced[seat] = new LearnerTerrain();""")
    replace("Tournament", "botView = view.Filter(tick,", """var observation = view;
            if (_reduced[seat] is { } projection)
            {
                observation = projection.WithoutZones(view);
                if (profile is not null) profile.LearnerViews++;
            }
            botView = observation.Filter(tick,""")
    replace("PipelineProfile", "internal int ParsedViews;", "internal int ParsedViews, LearnerViews;")
    replace("PipelineProfile", "round, decisions, ParsedViews,", "round, decisions, ParsedViews, LearnerViews,")
    return files


def manifest(folder):
    files = generated()
    for name, expected in files.items():
        if (folder / name).read_bytes() != expected:
            raise ValueError(f"Changed generated source {name}")
    dst = folder / BUILD
    outputs = {path.name: digest(path) for path in dst.iterdir() if path.is_file()}
    if not {"RaArena.exe", "RaArena.dll", "RaArena.runtimeconfig.json", "RaArena.deps.json"} <= outputs.keys():
        raise ValueError("Incomplete runner")
    return dict(source=SOURCE, generated=fingerprint(files), generator=digest(Path(__file__)),
                actors=[PLAYER, READER], stock=STOCK, outputs=outputs)


def runner():
    """Check provenance and every local output, then return the private apphost."""
    folder = BASE / digest(Path(__file__))[:16]
    if json.loads((folder / "build.json").read_bytes()) != manifest(folder):
        raise ValueError("Local runner no longer matches its build record")
    return folder / BUILD / "RaArena.exe"


def dotnet(cwd, *args):
    env = dict(os.environ, DOTNET_ROOT=str(DOTNET.parent), DOTNET_CLI_TELEMETRY_OPTOUT="1",
               DOTNET_NOLOGO="1", DOTNET_CLI_HOME=str(BASE / "cli"))
    subprocess.run([DOTNET, *args], cwd=cwd, env=env, check=True)


def build():
    dst = BASE / digest(Path(__file__))[:16]
    if dst.exists():
        return runner()
    files = generated()
    BASE.mkdir(parents=True, exist_ok=True)
    temp = Path(tempfile.mkdtemp(dir=BASE, prefix="build-"))
    for name, data in files.items():
        file = temp / name
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_bytes(data)
    dotnet(temp, "build", "dotnet/Arena", "-c", "Release", "-p:RestoreLockedMode=true",
           "-p:NuGetAudit=false", "-p:UseSharedCompilation=false", "-v:q")
    (temp / "build.json").write_text(json.dumps(manifest(temp), indent=2), encoding="utf-8")
    temp.rename(dst)
    return runner()


if __name__ == "__main__":
    print(build())
