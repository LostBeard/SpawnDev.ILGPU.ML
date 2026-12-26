using System.Collections.Concurrent;
using System.Diagnostics;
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
    private sealed record LiteCase(string Name, string[] Ops, byte[] Model, LiteTensor[] In, LiteTensor[] Out, double Within, (LiteTensor[] In, LiteTensor[] Out)[] More, Dictionary<string, int[]>? Shapes, string[]? Named);
    private static readonly Dictionary<string, LiteCase[]> _liteCases = new();

    private async Task<LiteCase[]> LiteCases(string at = "tflite/tflite_ops")
    {
        if (_liteCases.TryGetValue(at, out var known)) return known;
        var http = GetHttpClient() ?? throw new UnsupportedTestException("HttpClient not available");
        using var zip = new ZipArchive(new MemoryStream(await http.GetByteArrayAsync($"references/{at}.zip"))); using var file = zip.Entries.Single().Open(); using var all = JsonDocument.Parse(file);
        static LiteTensor[] Tensors(JsonElement e) => e.EnumerateArray().Select(t => new LiteTensor(t.GetProperty("shape").EnumerateArray().Select(d => d.GetInt32()).ToArray(), t.GetProperty("type").GetString()!, t.GetProperty("values").EnumerateArray().Select(v => v.ValueKind == JsonValueKind.String ? float.Parse(v.GetString()!, System.Globalization.CultureInfo.InvariantCulture) : (float)v.GetDouble()).ToArray())).ToArray();
        return _liteCases[at] = all.RootElement.EnumerateArray().Select(c => new LiteCase(c.GetProperty("name").GetString()!, c.GetProperty("ops").EnumerateArray().Select(o => o.GetString()!).ToArray(), c.GetProperty("model").GetBytesFromBase64(),
            Tensors(c.GetProperty("inputs")), Tensors(c.GetProperty("outputs")), c.TryGetProperty("within", out var w) ? w.GetDouble() : 0,
            c.TryGetProperty("more", out var more) ? more.EnumerateArray().Select(r => (Tensors(r.GetProperty("inputs")), Tensors(r.GetProperty("outputs")))).ToArray() : Array.Empty<(LiteTensor[], LiteTensor[])>(),
            c.TryGetProperty("shapes", out var s) ? s.EnumerateObject().ToDictionary(o => o.Name, o => o.Value.EnumerateArray().Select(d => d.GetInt32()).ToArray()) : null, c.TryGetProperty("named", out var named) ? named.EnumerateArray().Select(n => n.GetString()!).ToArray() : null)).ToArray();
    }

    private static async Task<string?> RunLiteCase(Accelerator accelerator, LiteCase c, Func<Accelerator, LiteCase, InferenceSession>? load = null)
    {
        var buffers = new List<MemoryBuffer1D<float, Stride1D.Dense>>();
        try
        {
            using var session = load?.Invoke(accelerator, c) ?? InferenceSession.CreateFromTFLite(accelerator, c.Model);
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
                var want = wanted[number++]; var t = got[name]; if (!t.Shape.SequenceEqual(want.Shape) && !(want.Shape.Length == 0 && t.ElementCount == 1 && t.Shape.Length <= 1)) return $"{name} is [{string.Join(",", t.Shape)}], want [{string.Join(",", want.Shape)}], after {string.Join("; ", Enumerable.Range(0, session.NodeCount).TakeLast(14).Select(session.GetNode).Select(n => $"{n.opType}({string.Join(",", n.inputs)})={n.outputs[0]}"))}";
                int n = want.Values.Length; if (n == 0) continue;
                using var copy = accelerator.Allocate1D<float>(n); copy.View.CopyFrom(t.Data.SubView(0, n)); var g = await copy.CopyToHostAsync<float>(0, n);
                double within = c.Within > 0 ? c.Within : want.Type == "float32" ? 1e-6 + 2e-5 * want.Values.Where(float.IsFinite).Select(v => Math.Abs((double)v)).DefaultIfEmpty(0).Max() : 0; int wrong = 0; string? first = null;
                double ulps = c.Within > 0 && want.Type == "float32" ? 4 * 1.2e-7 : 0;      // a case's own limit is an absolute one; a value of 65 cannot be closer than its last places
                for (int i = 0; i < n; i++) if (!(g[i].Equals(want.Values[i]) || Math.Abs((double)g[i] - want.Values[i]) <= within + ulps * Math.Abs((double)want.Values[i]))) { wrong++; first ??= $"{name}[{i}] is {g[i]}, want {want.Values[i]}"; }
                if (wrong > 0) return $"{first} ({wrong} of {n} differ)";
            }
            if (number != wanted.Length || got.Count != number) return $"{number} outputs of {got.Count}, want {wanted.Length}";
            session.ReturnOutputs(got); return null;
        }
    }

    /// <summary>The CPU backend checks every index of a kernel and ends the process at the first one outside its buffer, with all the cases behind it. As long as this lives it is noted instead.</summary>
    private sealed class IndexChecks : TraceListener
    {
        private readonly ConcurrentQueue<string> _seen = new(); private readonly TraceListener[]? _others;
        public IndexChecks() { if (OperatingSystem.IsBrowser()) return; _others = Trace.Listeners.Cast<TraceListener>().ToArray(); Trace.Listeners.Clear(); Trace.Listeners.Add(this); }
        public override void Write(string? message) { }
        public override void WriteLine(string? message) { }
        public override void Fail(string? message, string? detail) => _seen.Enqueue($"{message} {detail}".Trim());
        public string? Take() { int n = _seen.Count; if (!_seen.TryDequeue(out var first)) return null; _seen.Clear(); return $"{first} ({n} times)"; }
        protected override void Dispose(bool disposing) { if (disposing && _others != null) { Trace.Listeners.Clear(); Trace.Listeners.AddRange(_others); } base.Dispose(disposing); }
    }

    private Task<string> LiteOperators(int part, int parts) => CasesOf("TensorFlow Lite", "tflite/tflite_ops", part, parts);

    private async Task<string> CasesOf(string whose, string at, int part, int parts, Func<Accelerator, LiteCase, InferenceSession>? load = null) => await RunTest(async accelerator =>
    {
        var cases = await LiteCases(at); string mark = at[..at.IndexOf('/')]; var file = OperatingSystem.IsBrowser() ? null : Environment.GetEnvironmentVariable("ONNX_NODE_REPORT"); int run = 0; var wrong = new List<string>(); using var unwritten = new UnwrittenMemory(part); using var checks = new IndexChecks();
        for (int k = part; k < cases.Length; k += parts)
        {
            run++; var error = await RunLiteCase(accelerator, cases[k], load); if (checks.Take() is { } outside) error = $"{outside}; {error}"; if (error == null) continue;
            string line = $"{cases[k].Name} <{string.Join(",", cases[k].Ops)}> {error}"; wrong.Add(line); Console.WriteLine($"[{mark}] {line}"); if (!string.IsNullOrEmpty(file)) File.AppendAllText($"{file}-{mark}-{part}.txt", line + "\n");
        }
        if (wrong.Count > 0) throw new Exception($"{wrong.Count} of {run} cases: {string.Join(" | ", wrong.Take(6).Select(w => w.Length > 180 ? w[..180] : w))}");
        return $"{run} cases of {cases.SelectMany(c => c.Ops).Distinct().Count()} operators as {whose}";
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
