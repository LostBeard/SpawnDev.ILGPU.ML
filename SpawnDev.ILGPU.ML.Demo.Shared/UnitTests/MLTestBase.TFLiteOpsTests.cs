using System.IO.Compression;
using System.Text.Json;
using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.Tensors;
using SpawnDev.ILGPU.ML.TFLite;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.ML.Demo.Shared.UnitTests;

// TensorFlow Lite's operators: a small .tflite file for each operator and option, with what TensorFlow Lite's own interpreter gives for it (tools/gen_tflite_ops.py).
public abstract partial class MLTestBase
{
    private sealed record LiteTensor(int[] Shape, string Type, float[] Values);
    private sealed record LiteCase(string Name, string[] Ops, byte[] Model, LiteTensor[] In, LiteTensor[] Out, double Within, (LiteTensor[] In, LiteTensor[] Out)[] More);
    private static LiteCase[]? _liteCases;

    private async Task<LiteCase[]> LiteCases()
    {
        if (_liteCases != null) return _liteCases;
        var http = GetHttpClient() ?? throw new UnsupportedTestException("HttpClient not available");
        using var zip = new ZipArchive(new MemoryStream(await http.GetByteArrayAsync("references/tflite/tflite_ops.zip"))); using var file = zip.GetEntry("tflite_ops.json")!.Open(); using var all = JsonDocument.Parse(file);
        static LiteTensor[] Tensors(JsonElement e) => e.EnumerateArray().Select(t => new LiteTensor(t.GetProperty("shape").EnumerateArray().Select(d => d.GetInt32()).ToArray(), t.GetProperty("type").GetString()!, t.GetProperty("values").EnumerateArray().Select(v => (float)v.GetDouble()).ToArray())).ToArray();
        return _liteCases = all.RootElement.EnumerateArray().Select(c => new LiteCase(c.GetProperty("name").GetString()!, c.GetProperty("ops").EnumerateArray().Select(o => o.GetString()!).ToArray(), c.GetProperty("model").GetBytesFromBase64(),
            Tensors(c.GetProperty("inputs")), Tensors(c.GetProperty("outputs")), c.TryGetProperty("within", out var w) ? w.GetDouble() : 0,
            c.TryGetProperty("more", out var more) ? more.EnumerateArray().Select(r => (Tensors(r.GetProperty("inputs")), Tensors(r.GetProperty("outputs")))).ToArray() : Array.Empty<(LiteTensor[], LiteTensor[])>())).ToArray();
    }

    private static async Task<string?> RunLiteCase(Accelerator accelerator, LiteCase c)
    {
        var buffers = new List<MemoryBuffer1D<float, Stride1D.Dense>>();
        try
        {
            using var session = InferenceSession.CreateFromTFLite(accelerator, c.Model);
            try
            {
                // every run after the first goes on from what the ones before it left; then the first once more, from the beginning
                var runs = c.More.Prepend((c.In, c.Out)).ToList(); if (c.More.Length > 0) runs.Add((c.In, c.Out));
                for (int r = 0; r < runs.Count; r++)
                {
                    if (r > 0 && r == runs.Count - 1) session.ResetVariables();
                    if (await RunOnce(session, runs[r].Item1, runs[r].Item2) is { } error) return r == 0 ? error : $"run {r + 1} of {runs.Count}: {error}";
                }
                return null;
            }
            finally { await accelerator.SynchronizeAsync(); }
        }
        catch (Exception e) { while (e is AggregateException && e.InnerException != null) e = e.InnerException; return $"{e.GetType().Name}: {e.Message.ReplaceLineEndings(" ")}"; }
        finally { foreach (var b in buffers) b.Dispose(); }

        async Task<string?> RunOnce(InferenceSession session, LiteTensor[] given, LiteTensor[] wanted)
        {
            var inputs = new Dictionary<string, Tensor>();
            for (int k = 0; k < given.Length; k++) { var b = accelerator.Allocate1D(given[k].Values); buffers.Add(b); inputs[$"in{k}"] = new Tensor(b.View, given[k].Shape); }
            var got = await session.RunAsync(inputs); int number = 0;
            foreach (var name in session.OutputNames)
            {
                var want = wanted[number++]; var t = got[name]; if (!t.Shape.SequenceEqual(want.Shape) && !(want.Shape.Length == 0 && t.ElementCount == 1 && t.Shape.Length <= 1)) return $"{name} is [{string.Join(",", t.Shape)}], want [{string.Join(",", want.Shape)}]";
                int n = want.Values.Length; if (n == 0) continue;
                using var copy = accelerator.Allocate1D<float>(n); copy.View.CopyFrom(t.Data.SubView(0, n)); var g = await copy.CopyToHostAsync<float>(0, n);
                double within = c.Within > 0 ? c.Within : want.Type == "float32" ? 1e-6 + 2e-5 * want.Values.Where(float.IsFinite).Select(v => Math.Abs((double)v)).DefaultIfEmpty(0).Max() : 0; int wrong = 0; string? first = null;
                for (int i = 0; i < n; i++) if (!(g[i].Equals(want.Values[i]) || Math.Abs((double)g[i] - want.Values[i]) <= within)) { wrong++; first ??= $"{name}[{i}] is {g[i]}, want {want.Values[i]}"; }
                if (wrong > 0) return $"{first} ({wrong} of {n} differ)";
            }
            if (number != wanted.Length || got.Count != number) return $"{number} outputs of {got.Count}, want {wanted.Length}";
            session.ReturnOutputs(got); return null;
        }
    }

    private async Task<string> LiteOperators(int part, int parts) => await RunTest(async accelerator =>
    {
        var cases = await LiteCases(); var file = OperatingSystem.IsBrowser() ? null : Environment.GetEnvironmentVariable("ONNX_NODE_REPORT"); int run = 0; var wrong = new List<string>(); using var unwritten = new UnwrittenMemory(part);
        for (int k = part; k < cases.Length; k += parts)
        {
            run++; if (await RunLiteCase(accelerator, cases[k]) is not { } error) continue;
            string line = $"{cases[k].Name} <{string.Join(",", cases[k].Ops)}> {error}"; wrong.Add(line); Console.WriteLine("[tflite] " + line); if (!string.IsNullOrEmpty(file)) File.AppendAllText($"{file}-tflite-{part}.txt", line + "\n");
        }
        if (wrong.Count > 0) throw new Exception($"{wrong.Count} of {run} cases: {string.Join(" | ", wrong.Take(6).Select(w => w.Length > 180 ? w[..180] : w))}");
        return $"{run} cases of {cases.SelectMany(c => c.Ops).Distinct().Count()} operators as TensorFlow Lite";
    });

    [TestMethod(Timeout = 600000)] public Task<string> TFLite_Operators_1() => LiteOperators(0, 2);
    [TestMethod(Timeout = 600000)] public Task<string> TFLite_Operators_2() => LiteOperators(1, 2);

    /// <summary>What has no translation is refused by its name, at the load: a custom operator, one of the library's gaps, a code of a newer schema.</summary>
    [TestMethod]
    public async Task TFLite_UnknownOperators_AreRefusedByName() => await RunPureTest(async () =>
    {
        foreach (var (code, custom, word) in new[] { (32, "MyOwn", "CUSTOM:MyOwn"), (15, "", "LSH_PROJECTION"), (30, "", "SKIP_GRAM"), (7000, "", "OP_7000") })
        {
            TFLiteTensor Of(string name) => new() { Name = name, Type = TFLiteTensorType.Float32, Shape = new[] { 2 }, BufferIndex = 0 };
            var model = new TFLiteModel { RawData = new byte[64], Buffers = new[] { new TFLiteBuffer() }, OperatorCodes = new[] { new TFLiteOperatorCode { BuiltinCode = code, CustomCode = custom } },
                Subgraphs = new[] { new TFLiteSubGraph { Tensors = new[] { Of("x"), Of("y") }, Inputs = new[] { 0 }, Outputs = new[] { 1 }, Operators = new[] { new TFLiteOperator { Inputs = new[] { 0 }, Outputs = new[] { 1 } } } } } };
            try { TFLiteLoader.ConvertToModelGraph(model); } catch (NotSupportedException e) when (e.Message.Contains(word) && e.Message.Contains("'y'")) { continue; }
            throw new Exception($"{word} was not refused by name");
        }
        await Task.CompletedTask;
    });
}
