using System.IO.Compression;
using System.Runtime.InteropServices;
using System.Text.Json;
using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.Tensors;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.ML.Demo.Shared.UnitTests;

// The ONNX standard's own test of every operator (tools/gen_onnx_node_tests.py packs them): each case is a model of one operator (or its expansion into others) with inputs and the
// outputs the standard's reference gives. node_tests_open.txt lists the cases that do not pass yet, with the reason. The list only gets shorter: a case that fails without being on it
// fails the test, and so does one that is on it and passes. ort_tests.zip holds the same for ONNX Runtime's own operators (tools/gen_ort_node_tests.py), with the outputs ONNX Runtime computes.
public abstract partial class MLTestBase
{
    private const int NodeTestParts = 12;

    private sealed record NodeTensor(string Name, int Type, int[] Shape, int First, int Count);
    private sealed record NodeCase(string Name, string[] Ops, double Rtol, double Atol, byte[] Model, byte[]? Fixed, bool AnyForNaN, (NodeTensor[] In, NodeTensor[] Out)[] Sets);

    private static readonly Dictionary<string, (NodeCase[] Cases, float[] Values)> _nodeCases = new();

    private static async Task<(NodeCase[] Cases, float[] Values)> LoadNodeCases(HttpClient http, string set)
    {
        if (_nodeCases.TryGetValue(set, out var have)) return have;
        using var zip = new ZipArchive(new MemoryStream(await http.GetByteArrayAsync($"references/onnx/{set}.zip")));
        byte[] Read(string name) { using var s = zip.GetEntry(name)!.Open(); var m = new MemoryStream(); s.CopyTo(m); return m.ToArray(); }
        var models = Read("models.bin"); var values = MemoryMarshal.Cast<byte, float>(Read("values.bin")).ToArray(); using var index = JsonDocument.Parse(Read("index.json"));
        byte[]? Model(JsonElement e) => e.ValueKind == JsonValueKind.Null ? null : models.AsSpan(e[0].GetInt32(), e[1].GetInt32()).ToArray();
        NodeTensor[] Tensors(JsonElement e) => e.EnumerateArray().Select(t => new NodeTensor(t[0].GetString()!, t[1].GetInt32(), t[2].EnumerateArray().Select(d => d.GetInt32()).ToArray(), t[3].GetInt32(), t[4].GetInt32())).ToArray();
        var cases = index.RootElement.GetProperty("cases").EnumerateArray().Select(c => new NodeCase(c.GetProperty("name").GetString()!, c.GetProperty("ops").EnumerateArray().Select(o => o.GetString()!).ToArray(),
            c.GetProperty("rtol").GetDouble(), c.GetProperty("atol").GetDouble(), Model(c.GetProperty("model"))!, Model(c.GetProperty("fixed")), c.TryGetProperty("any", out _), c.GetProperty("sets").EnumerateArray().Select(s => (Tensors(s[0]), Tensors(s[1]))).ToArray())).ToArray();
        _nodeCases[set] = (cases, values); return (cases, values);
    }

    // The CPU backend checks every index of a kernel with an assertion, which ends the process: here it is an exception, so that the case is named and the others run.
    private sealed class AssertionsThrow : System.Diagnostics.TraceListener
    {
        public override void Fail(string? message, string? detail) => throw new InvalidOperationException($"assertion in a kernel: {message} {detail}");
        public override void Fail(string? message) => Fail(message, null);
        public override void Write(string? message) { }
        public override void WriteLine(string? message) { }
    }

    /// <summary>What is wrong with a case, or null.</summary>
    private static async Task<string?> RunNodeCase(Accelerator accelerator, NodeCase c, bool constants, float[] values, bool streamed = false, Action<InferenceSession>? look = null)
    {
        try
        {
            var shapes = c.Sets[0].In.ToDictionary(i => i.Name, i => i.Shape);
            using var session = streamed ? await InferenceSession.CreateFromOnnxStreamAsync(accelerator, new MemoryStream(constants ? c.Fixed! : c.Model), inputShapes: shapes, streamThreshold: 1)
                : InferenceSession.CreateFromOnnx(accelerator, constants ? c.Fixed! : c.Model, inputShapes: shapes);
            look?.Invoke(session);
            foreach (var (ins, outs) in c.Sets)
            {
                var buffers = new List<MemoryBuffer1D<float, Stride1D.Dense>>();
                try
                {
                    var inputs = new Dictionary<string, Tensor>();
                    foreach (var i in ins)
                    {
                        if (constants && !session.InputNames.Contains(i.Name)) continue;
                        var b = accelerator.Allocate1D<float>(Math.Max(1, i.Count)); buffers.Add(b); if (i.Count > 0) b.View.SubView(0, i.Count).CopyFromCPU(values.AsSpan(i.First, i.Count).ToArray());
                        inputs[i.Name] = new Tensor(b.View.SubView(0, i.Count), i.Shape);
                    }
                    var got = await session.RunAsync(inputs);
                    foreach (var o in outs)
                    {
                        if (!got.TryGetValue(o.Name, out var t)) return $"no output {o.Name}";
                        if (!t.Shape.SequenceEqual(o.Shape) && !(o.Shape.Length == 0 && t.ElementCount == 1 && t.Shape.Length <= 1)) return $"{o.Name} is [{string.Join(",", t.Shape)}], want [{string.Join(",", o.Shape)}]";
                        if (o.Count == 0) continue;
                        using var copy = accelerator.Allocate1D<float>(o.Count); copy.View.CopyFrom(t.Data.SubView(0, o.Count)); var g = await copy.CopyToHostAsync<float>(0, o.Count);
                        // the reference of a narrow type is computed and rounded in it: fp16 has 11 bits, bfloat16 8
                        double relative = Math.Max(c.Rtol, o.Type == 16 ? 1.0 / 64 : o.Type == 10 ? 1.0 / 512 : 0), absolute = Math.Max(c.Atol, 1e-6); int bad = 0; string? first = null;
                        // every value of a Fourier transform is a sum over the whole signal: its rounding is relative to the largest, not to itself
                        if (c.Ops.Any(op => op is "DFT" or "STFT")) absolute = Math.Max(absolute, 1e-6 * values.AsSpan(o.First, o.Count).ToArray().Max(v => Math.Abs((double)v)));
                        for (int k = 0; k < o.Count; k++)
                        {
                            float x = g[k], want = values[o.First + k];
                            if (x.Equals(want) || c.AnyForNaN && float.IsNaN(want) || Math.Abs((double)x - want) <= absolute + relative * Math.Abs((double)want)) continue;
                            bad++; first ??= $"{o.Name}[{k}] is {x}, want {want}";
                        }
                        if (bad > 0) return $"{first} ({bad} of {o.Count} differ)";
                    }
                }
                finally { await accelerator.SynchronizeAsync(); foreach (var b in buffers) b.Dispose(); }
            }
            return null;
        }
        catch (Exception e) { while (e is AggregateException && e.InnerException != null) e = e.InnerException; return $"{e.GetType().Name}: {e.Message.ReplaceLineEndings(" ")}"; }
    }

    /// <summary>
    /// While it lives, every buffer the pool lends holds what no result may contain: NaN, or a number near the largest (which wins where NaN loses, in a maximum). An operator that leaves a part of its output unwritten, or
    /// reads what nobody wrote, otherwise passes wherever the memory happens to be zero: a product over an empty dimension did on the CPU, and gave garbage on OpenCL.
    /// </summary>
    private sealed class UnwrittenMemory : IDisposable
    {
        private readonly bool _before = BufferPool.PoisonRentedBuffers; private readonly byte _value = BufferPool.PoisonRentByte;
        public UnwrittenMemory(int part) { BufferPool.PoisonRentedBuffers = true; BufferPool.PoisonRentByte = (byte)((part & 1) == 0 ? 0xFF : 0x7F); }
        public void Dispose() { BufferPool.PoisonRentedBuffers = _before; BufferPool.PoisonRentByte = _value; }
    }

    private async Task<string> OnnxNodeTests(int part, string set = "node_tests", int parts = NodeTestParts) => await RunTestWithResult(async accelerator =>
    {
        var http = GetHttpClient() ?? throw new UnsupportedTestException("HttpClient not available");
        var (cases, values) = await LoadNodeCases(http, set); var backend = accelerator.AcceleratorType.ToString(); var open = new HashSet<string>();
        foreach (var line in (await http.GetStringAsync($"references/onnx/{set}_open.txt")).Split('\n'))
        {
            var words = line.Split(' ', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries); if (words.Length == 0 || words[0][0] == '#') continue;
            if (words.Length > 1 && words[1][0] == '@' && !words[1][1..].Split(',').Contains(backend)) continue;      // open on the named backends only
            open.Add(words[0]);
        }
        // every case that fails without being on the list, for whoever works on it: on the console (in a browser PMT_CONSOLE_LOG=[node]), and in the file ONNX_NODE_REPORT names
        var file = OperatingSystem.IsBrowser() ? null : Environment.GetEnvironmentVariable("ONNX_NODE_REPORT");
        void Report(string line) { Console.WriteLine("[node] " + line); if (!string.IsNullOrEmpty(file)) File.AppendAllText($"{file}-{set}-{part + 1:00}.txt", line + "\n"); }
        int run = 0, passed = 0; var wrong = new List<string>(); var listeners = System.Diagnostics.Trace.Listeners.Cast<System.Diagnostics.TraceListener>().ToArray();
        if (!OperatingSystem.IsBrowser()) { System.Diagnostics.Trace.Listeners.Clear(); System.Diagnostics.Trace.Listeners.Add(new AssertionsThrow()); }
        using var unwritten = new UnwrittenMemory(part); using var rows = PinFp32Rows();      // packed products: the operator is tested here, with a tolerance for fp32; the 16-bit kernels are held to float64 by their own tests
        try
        {
            for (int k = part; k < cases.Length; k += parts)
                foreach (bool constants in new[] { false, true })
                {
                    if (constants && cases[k].Fixed == null) continue;
                    string name = cases[k].Name + (constants ? "+constants" : ""); run++; var error = await RunNodeCase(accelerator, cases[k], constants, values); if (error == null) passed++;
                    if (error != null && !open.Contains(name)) { wrong.Add($"{name}: {error}"); Report($"{name} @{backend} <{string.Join(",", cases[k].Ops.Take(6))}> {(error.Length > 260 ? error[..260] : error)}"); }
                    else if (error == null && open.Contains(name)) wrong.Add($"{name} passes now: take it off {set}_open.txt");
                }
        }
        finally { if (!OperatingSystem.IsBrowser()) { System.Diagnostics.Trace.Listeners.Clear(); System.Diagnostics.Trace.Listeners.AddRange(listeners); } }
        if (!string.IsNullOrEmpty(file)) File.AppendAllText($"{file}-{set}-{part + 1:00}.txt", $"DONE {run} cases, {passed} pass\n");
        if (wrong.Count > 0) throw new Exception($"{wrong.Count} of {run} cases: {string.Join(" | ", wrong.Take(5).Select(w => w.Length > 200 ? w[..200] : w))}");
        return $"{passed} of {run} cases pass, {run - passed} are open";
    });

    [TestMethod(Timeout = 600000)] public Task<string> Onnx_NodeTests_01() => OnnxNodeTests(0);
    [TestMethod(Timeout = 600000)] public Task<string> Onnx_NodeTests_02() => OnnxNodeTests(1);
    [TestMethod(Timeout = 600000)] public Task<string> Onnx_NodeTests_03() => OnnxNodeTests(2);
    [TestMethod(Timeout = 600000)] public Task<string> Onnx_NodeTests_04() => OnnxNodeTests(3);
    [TestMethod(Timeout = 600000)] public Task<string> Onnx_NodeTests_05() => OnnxNodeTests(4);
    [TestMethod(Timeout = 600000)] public Task<string> Onnx_NodeTests_06() => OnnxNodeTests(5);
    [TestMethod(Timeout = 600000)] public Task<string> Onnx_NodeTests_07() => OnnxNodeTests(6);
    [TestMethod(Timeout = 600000)] public Task<string> Onnx_NodeTests_08() => OnnxNodeTests(7);
    [TestMethod(Timeout = 600000)] public Task<string> Onnx_NodeTests_09() => OnnxNodeTests(8);
    [TestMethod(Timeout = 600000)] public Task<string> Onnx_NodeTests_10() => OnnxNodeTests(9);
    [TestMethod(Timeout = 600000)] public Task<string> Onnx_NodeTests_11() => OnnxNodeTests(10);
    [TestMethod(Timeout = 600000)] public Task<string> Onnx_NodeTests_12() => OnnxNodeTests(11);
    [TestMethod(Timeout = 600000)] public Task<string> Onnx_RuntimeOperators_1() => OnnxNodeTests(0, "ort_tests", 2);
    [TestMethod(Timeout = 600000)] public Task<string> Onnx_RuntimeOperators_2() => OnnxNodeTests(1, "ort_tests", 2);
}
