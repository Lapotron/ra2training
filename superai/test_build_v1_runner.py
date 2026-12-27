"""Private projection tests. The C# harness uses synthetic data, never a match."""

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import build_v1_runner as v1


HARNESS = r"""
using System.Diagnostics;
using System.Text;
namespace RaArena;

internal static class LearnerTerrainTest
{
    private static void Require(bool value, string message)
    {
        if (!value) throw new Exception(message);
    }

    private static void Rejected(Action parse)
    {
        try { parse(); }
        catch (InvalidDataException) { return; }
        throw new Exception("Invalid terrain accepted");
    }

    public static void Main()
    {
        var cfg = new ArenaConfig { TrustedBots = true, Trace = "none", Rules = "full", GameMode = "yr:battle" };
        var seat = new RoundSeat("Learner", 6, null, 0, false);
        var spec = new BotSpec("exe", "frontier.exe", ["--rollout", "steps.dat"]);
        const string sha = "__READER__";
        Require(LearnerTerrain.Eligible(cfg, seat, spec, "__PLAYER__") &&
                LearnerTerrain.Eligible(cfg, seat, spec, sha), "V1 campaigns");
        Require(!LearnerTerrain.Eligible(cfg, seat, spec, new string('0', 64)) &&
                !LearnerTerrain.Eligible(cfg, seat, spec with { Args = [] }, sha) &&
                !LearnerTerrain.Eligible(cfg, seat with { Name = "Other" }, spec, sha) &&
                !LearnerTerrain.Eligible(cfg, seat with { Side = 0 }, spec, sha) &&
                !LearnerTerrain.Eligible(cfg, seat with { Native = true }, spec, sha) &&
                !LearnerTerrain.Eligible(cfg, seat, spec with { Kind = "cpp" }, sha) &&
                !LearnerTerrain.Eligible(cfg with { Trace = "own" }, seat, spec, sha) &&
                !LearnerTerrain.Eligible(cfg with { TrustedBots = false }, seat, spec, sha), "gate");
        const string header = "VR1\t0\tplaying\t0\nv\t6\n";
        string labels = string.Concat(Enumerable.Repeat("\t731", 13));
        string ground = "t\t10\t10\t5\tgems\tground\t2\t1\t0\t9\t300" + labels + "\n";
        const string enemy = "e\t23\t10\t10\tvehicle\tMTNK\t75\n";
        var src = NativeView.ParseVera(header + ground + enemy, terrainGems:true, observations:true);
        Rejected(() => NativeView.ParseVera(header + enemy, observations:true));
        Rejected(() => NativeView.ParseVera(header + ground + ground, terrainGems:true, observations:true));
        var projection = new LearnerTerrain();
        var stock = src.Filter(0, [10,10], new());
        var reduced = projection.WithoutZones(src).Filter(0, [10,10], new());
        Require(stock.Terrain.Single().Zones![0] == 1 && src.Terrain.Single().Zones![0] == 731, "privacy");
        Require(reduced.Terrain.Single() is { Zones:null, Gems:true, Passable:9, Height:2,
                Obstructed:false, Ore:300, BridgeDeck:1 }, "terrain fields");
        var fallback = stock with { Terrain = stock.Terrain.Select(t => t with { Zones = null }).ToArray() };
        int size = 4096;
        var a = BotSession.EncodeObservation(fallback, null, ref size);
        var b = BotSession.EncodeObservation(reduced, null, ref size);
        Require(a.Span.SequenceEqual(b.Span), "full wire parity with stock zone fallback");
        var prior = projection.WithoutZones(src);
        Require(ReferenceEquals(prior.Terrain[0], reduced.Terrain[0]), "immutable cell reuse");
        var update = src.Terrain[0] with { Ore=0, Obstructed=true, Object="TREE", Overlay="WALL" };
        var next = projection.WithoutZones(src with { Terrain = [update] });
        Require(next.Terrain[0] == (update with { Zones=null }), "dynamic properties");
        Require(projection.WithoutZones(src with { Terrain = [] }).Terrain.Length == 0, "fog");
        Require(!ReferenceEquals(projection.WithoutZones(src).Terrain[0], prior.Terrain[0]), "reveal");
        var many = src with { Terrain = Enumerable.Range(0, 2048).Select(i =>
            src.Terrain[0] with { X=i%64, Y=i/64 }).ToArray() };
        void Measure(bool compact, int iterations)
        {
            long start = Stopwatch.GetTimestamp(), bytes = 0;
            for (int i=0; i<iterations; ++i)
            {
                var filtered = (compact ? projection.WithoutZones(many) : many).Filter(i, [10,10], new());
                bytes += BotSession.EncodeObservation(filtered, null, ref size).Length;
            }
            if (iterations > 10)
                Console.WriteLine($"compact={compact} bytes={bytes} ms={Stopwatch.GetElapsedTime(start).TotalMilliseconds}");
        }
        Measure(false, 10);
        Measure(true, 10);
        Measure(false, 64);
        Measure(true, 64);
    }
}
"""


class RunnerTests(unittest.TestCase):
    def test_only_projection_and_diagnostics_changed(self):
        stock = v1.sources()
        changed = {name for name, data in v1.generated().items() if stock.get(name) != data}
        self.assertEqual(changed, {"dotnet/Arena/LearnerTerrain.cs", "dotnet/Arena/Tournament.cs",
                                   "dotnet/Arena/PipelineProfile.cs"})

    def test_tamper_check(self):
        v1.BASE.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=v1.BASE) as tmp, patch.object(v1, "BASE", Path(tmp)):
            dst = v1.BASE / v1.digest(Path(v1.__file__))[:16]
            for filename, data in v1.generated().items():
                file = dst / filename
                file.parent.mkdir(exist_ok=True, parents=True)
                file.write_bytes(data)
            files = dst / v1.BUILD
            files.mkdir(parents=True)
            for ext in ("dll", "exe", "deps.json", "runtimeconfig.json"):
                (files / f"RaArena.{ext}").write_bytes(b"stub")
            (dst / "build.json").write_text(json.dumps(v1.manifest(dst)))
            self.assertEqual(v1.runner(), files / "RaArena.exe")
            (files / "RaArena.dll").write_bytes(b"changed")
            with self.assertRaises(ValueError):
                v1.runner()
            (dst / "dotnet/Arena/NativeView.cs").write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "source"):
                v1.runner()

    def test_private_synthetic_views(self):
        v1.BASE.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=v1.BASE) as tmp:
            dst = Path(tmp)
            for filename, data in v1.generated().items():
                file = dst / filename
                file.parent.mkdir(exist_ok=True, parents=True)
                file.write_bytes(data)
            code = HARNESS.replace("__PLAYER__", v1.PLAYER).replace("__READER__", v1.READER)
            (dst / "dotnet/Arena/LearnerTerrainTest.cs").write_text(code, encoding="utf-8")
            v1.dotnet(dst, "build", "dotnet/Arena", "-c", "Release", "-p:RestoreLockedMode=true",
                      "-p:NuGetAudit=false", "-p:UseSharedCompilation=false", "-v:q",
                      "-p:StartupObject=RaArena.LearnerTerrainTest")
            v1.dotnet(dst, dst / v1.BUILD / "RaArena.dll")


if __name__ == "__main__":
    unittest.main()
