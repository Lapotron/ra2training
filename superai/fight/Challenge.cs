using System.Globalization;
using System.Text;
using System.Text.Json;

namespace RaArena;

// A local stdin/stdout adapter. It receives only the stock shrouded view of
// the Iraq seat, never the human view, game memory or full replay.
internal static class Challenge
{
    private sealed record RulePacket(PublicTypeRule[] Types, ulong? Prerequisites);

    private static string Required(string name) =>
        Environment.GetEnvironmentVariable(name) ?? throw new InvalidDataException(name);

    public static async Task<int> Main()
    {
        CultureInfo.CurrentCulture = CultureInfo.InvariantCulture;
        Console.InputEncoding = new UTF8Encoding(false, true);
        Console.OutputEncoding = new UTF8Encoding(false);
        try
        {
            var cfg = new ArenaConfig { Rules = "full", GameMode = "yr:battle", IntervalFrames = 16,
                Rally = [100, 100], MaxOrdersPerStep = 128, WorkerMemoryMb = 256, BotMs = 600 };
            var bot = new BotSpec("exe", Required("ICE_ACTOR"), ["--model", Required("ICE_POLICY"),
                "--book", Required("ICE_BOOK"), "--squads", "--contact-guard", "--miner-guard",
                "--economy-policy", "--decision-policy", "--battle-policy", "--drone-policy", "--intercept-policy"]);
            var ct = CancellationToken.None;
            var prepared = await PreparedBot.LoadAsync(bot, ct);
            using var bots = new RoundBots(cfg, new TimingSettings("lockstep", 600, null, 4000, false), 1);
            var options = new GameOptions(10000, 0, true, 10, true, true, true, false, false, true, false);
            bots.Opening = new(1, 0, new("XMP32S8.MAP", 90, 110, "rx-ry", "SNOW"),
                new("yr", "battle", "Battle", 1), 2, "competitor", options, options, "unknown", [], "none", []);
            var failure = await bots.BootAsync(new Round(1, 1, 1, ["Iraq", "Human"]),
                new Dictionary<string, PreparedBot> { ["Iraq"] = prepared }, ct);
            if (failure is not null) throw new InvalidDataException($"Actor startup: {failure.Reason}");
            var mirror = new TerrainMirror();
            var buffer = new StringBuilder();
            int tick = 0, sent = 0;
            while (Console.ReadLine() is { } header)
            {
                RulePacket? rules = null;
                if (header.StartsWith("RULES 0 ", StringComparison.Ordinal))
                {
                    rules = JsonSerializer.Deserialize<RulePacket>(header.AsSpan(8), Program.Json)
                        ?? throw new InvalidDataException("Missing rule packet");
                    header = Console.ReadLine() ?? throw new EndOfStreamException();
                }
                if (header != "VIEW 0") throw new InvalidDataException("Unexpected seat");
                buffer.Clear();
                for (;;)
                {
                    var row = Console.ReadLine() ?? throw new EndOfStreamException();
                    if (row == "END") break;
                    buffer.Append(row).Append('\n');
                    if (buffer.Length > 1048576) throw new InvalidDataException("View too large");
                }
                var view = NativeView.ParseVera(buffer.ToString().AsSpan(), true, mirror, true, true, true, true);
                if (view.Ack != sent) throw new InvalidDataException("Unexpected sequence");
                bots.ProjectRules(0, view, rules?.Types ?? [], rules?.Prerequisites, null, null);
                var decision = await bots.DecideAsync(0, view, tick++, ct);
                if (decision.Error != null) throw new InvalidDataException(decision.Error);
                var commands = decision.Orders.Select(Vr1Orders.Encode).ToArray();
                sent += commands.Length;
                Console.WriteLine(commands.Length == 0 ? Vr1Orders.Wait(0) :
                    Vr1Orders.Reply(view.SdkVersion, 0, sent, commands));
                Console.Out.Flush();
            }
            return 0;
        }
        catch (Exception error)
        {
            Console.Error.WriteLine(error);
            return 1;
        }
    }
}
