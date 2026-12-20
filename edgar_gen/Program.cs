// Lit des graphes de mission (JSONL) et écrit les plans produits par Edgar (JSONL).
// Usage : edgar_gen graphes.jsonl plans.jsonl [plansParGraphe=1] [timeoutSecondes=10] [threads=1]
using System.Diagnostics;
using System.Text.Json;
using System.Text.Json.Nodes;
using Edgar.Geometry;
using Edgar.GraphBasedGenerator.Common;
using Edgar.GraphBasedGenerator.Grid2D;

int Arg(int i, int d) => args.Length > i ? int.Parse(args[i]) : d;
int perGraph = Arg(2, 1), timeout = Arg(3, 10), threads = Arg(4, 1);

var rotations = new List<TransformationGrid2D> { TransformationGrid2D.Identity, TransformationGrid2D.Rotate90 };

RoomDescriptionGrid2D Rooms(params (int w, int h)[] sizes) => new(false, sizes.Select(s =>
    new RoomTemplateGrid2D(PolygonGrid2D.GetRectangle(s.w, s.h), new SimpleDoorModeGrid2D(1, 1),
        allowedTransformations: rotations)).ToList());

var corridor = new RoomDescriptionGrid2D(true, new[] { 2, 4, 6 }.Select(l =>
    new RoomTemplateGrid2D(PolygonGrid2D.GetRectangle(l, 1), new ManualDoorModeGrid2D(new List<DoorGrid2D> {
        new(new Vector2Int(0, 0), new Vector2Int(0, 1)), new(new Vector2Int(l, 0), new Vector2Int(l, 1)) }),
        allowedTransformations: rotations)).ToList());

var byType = new Dictionary<string, RoomDescriptionGrid2D> {
    ["entree"] = Rooms((6, 6), (6, 8)),
    ["combat"] = Rooms((6, 8), (8, 8), (8, 10), (10, 10)),
    ["tresor"] = Rooms((6, 6)),
    ["cle"] = Rooms((6, 6)),
    ["boss"] = Rooms((12, 12), (10, 14)),
};

GraphBasedGeneratorGrid2D<int> Build(JsonNode g)
{
    var level = new LevelDescriptionGrid2D<int> { RoomTemplateRepeatModeOverride = RoomTemplateRepeatMode.AllowRepeat };
    var types = g["types"].AsArray();
    for (int i = 0; i < types.Count; i++) level.AddRoom(i, byType[(string)types[i]]);
    int next = types.Count;
    foreach (var e in g["edges"].AsArray())
    {
        level.AddRoom(next, corridor);
        level.AddConnection((int)e["a"], next);
        level.AddConnection((int)e["b"], next++);
    }
    return new GraphBasedGeneratorGrid2D<int>(level);
}

JsonObject Box(LayoutRoomGrid2D<int> r)
{
    var b = r.Outline.BoundingRectangle;
    return new JsonObject { ["x"] = b.A.X + r.Position.X, ["y"] = b.A.Y + r.Position.Y, ["w"] = b.Width, ["h"] = b.Height };
}

var lines = File.ReadAllLines(args[0]);
var results = new string[lines.Length];
int failed = 0;
Parallel.For(0, lines.Length, new ParallelOptions { MaxDegreeOfParallelism = threads }, i =>
{
    var output = new List<string>();
    for (int k = 0; k < perGraph; k++)
    {
        // Un générateur neuf par plan : chaque plan ne dépend que de sa seed.
        var g = JsonNode.Parse(lines[i]).AsObject();
        int seed = (int)g["seed"] * 1000 + k;
        var watch = Stopwatch.StartNew();
        LayoutGrid2D<int> layout = null;
        string error = null;
        try
        {
            var generator = Build(g);
            using var cts = new CancellationTokenSource(TimeSpan.FromSeconds(timeout));
            generator.SetCancellationToken(cts.Token);
            generator.InjectRandomGenerator(new Random(seed));
            layout = generator.GenerateLayout();
            if (layout == null) error = cts.IsCancellationRequested ? "timeout" : "aucun plan";
        }
        catch (OperationCanceledException) { error = "timeout"; }
        catch (Exception ex) { error = ex.GetType().Name + ": " + ex.Message; }

        g["layout_seed"] = seed;
        g["sample"] = k;
        g["source"] = "edgar";
        g["seconds"] = watch.Elapsed.TotalSeconds;
        g["error"] = error;
        g["rooms"] = layout == null ? null : new JsonArray(layout.Rooms.Where(r => !r.IsCorridor).OrderBy(r => r.Room).Select(r => (JsonNode)Box(r)).ToArray());
        // Les couloirs sont dans le même ordre que `edges`.
        g["corridors"] = layout == null ? null : new JsonArray(layout.Rooms.Where(r => r.IsCorridor).OrderBy(r => r.Room).Select(r => (JsonNode)Box(r)).ToArray());
        if (error != null) Interlocked.Increment(ref failed);
        output.Add(g.ToJsonString());
    }
    results[i] = string.Join("\n", output);
});
File.WriteAllLines(args[1], results);
Console.WriteLine($"{lines.Length * perGraph} plans demandés, {failed} échecs");
