using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.GGUF;
using SpawnDev.ILGPU.ML.Kernels;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.ML.Demo.Shared.UnitTests;

public abstract partial class MLTestBase
{
    /// <summary>One row times two or three matrices in one launch (FusedDequantMatMul.ForwardJoinedRow) against a launch a matrix: the same bits where that takes the same kernel, else (small matrices: by themselves in fp32 rows, or cut into other groups) within the rounding.
    /// Outputs that do not fill the last group, matrices of different sizes, and nothing written past an output.</summary>
    [TestMethod(Timeout = 300000)]
    public async Task<string> JoinedRows_MatchALaunchAMatrix() => await RunTestWithResult(async accelerator =>
    {
        if (accelerator.AcceleratorType != AcceleratorType.Cuda) throw new UnsupportedTestException("CUDA joins them");
        using var kernels = new FusedDequantMatMul(accelerator); var random = new Random(5); var notes = new List<string>(); int exact = 0;
        foreach (var (type, K, ns) in new[] { (GGMLType.Q4_K, 2560, new[] { 10240, 10240 }), (GGMLType.Q4_K, 2560, new[] { 2048, 1024, 1024 }), (GGMLType.Q4_K, 1536, new[] { 6144, 6144 }), (GGMLType.Q4_K, 4096, new[] { 4096, 1024, 1028 }), (GGMLType.Q4_K, 3072, new[] { 2300, 1025 }),
            (GGMLType.Q4_0, 2560, new[] { 10240, 10240 }), (GGMLType.Q4_0, 1536, new[] { 2048, 256, 256 }), (GGMLType.Q4_0, 4096, new[] { 4096, 1032, 1028 }),
            (GGMLType.Q8_0, 4096, new[] { 32, 32 }), (GGMLType.Q8_0, 2560, new[] { 36, 256, 4 }) })
        {
            int block = (int)GGMLTypes.TypeSize(type, 256) / (type == GGMLType.Q4_K ? 1 : 8); var row = new float[K]; for (int i = 0; i < K; i++) row[i] = random.NextSingle() * 6 - 3; using var x = accelerator.Allocate1D(row);
            var weights = new List<MemoryBuffer1D<byte, Stride1D.Dense>>(); var together = new List<MemoryBuffer1D<float, Stride1D.Dense>>();
            try
            {
                foreach (int n in ns)
                {
                    var bytes = new byte[(long)n * K / 256 * GGMLTypes.TypeSize(type, 256)]; random.NextBytes(bytes);
                    // the scales as 16-bit floats of an ordinary size: Q4_K's d and dmin lead its block, as Q4_0's d does
                    for (int b = 0; b < bytes.Length; b += block) for (int at = 0; at < (type == GGMLType.Q4_K ? 4 : 2); at += 2) BitConverter.TryWriteBytes(bytes.AsSpan(b + at), (System.Half)(0.001f + 0.01f * random.NextSingle()));
                    weights.Add(accelerator.Allocate1D(bytes)); together.Add(accelerator.Allocate1D(Enumerable.Repeat(-77f, n + 16).ToArray()));
                }
                if (!kernels.ForwardJoinedRow(x.View, weights.Select(w => w.View).ToList(), type, ns, together.Select((o, i) => o.View.SubView(0, ns[i])).ToList(), K)) throw new UnsupportedTestException($"this card does not join {type}");
                string joined = kernels.LastRowsKernel; double worst = 0;
                for (int m = 0; m < ns.Length; m++)
                {
                    using var alone = accelerator.Allocate1D<float>(ns[m]); kernels.Forward(x.View, weights[m].View, alone.View, 1, K, ns[m], type); string by = kernels.LastRowsKernel; await accelerator.SynchronizeAsync();
                    var want = await alone.CopyToHostAsync<float>(0, ns[m]); var got = await together[m].CopyToHostAsync<float>(0, ns[m] + 16); double top = want.Max(v => (double)Math.Abs(v)); bool same = want.AsSpan().SequenceEqual(got.AsSpan(0, ns[m])); if (same) exact++;
                    if (!(top > 0)) throw new Exception("only zeros"); for (int i = 0; i < 16; i++) if (got[ns[m] + i] != -77f) throw new Exception($"{joined}: written past output {m}");
                    for (int i = 0; i < ns[m]; i++) { double off = Math.Abs(got[i] - (double)want[i]) / top; if (!(off < 1e-4)) throw new Exception($"{joined} {type} {K} -> {ns[m]}: [{i}] = {got[i]:G9}, by itself ({by}) {want[i]:G9}"); worst = Math.Max(worst, off); }
                    if (!same && (type == GGMLType.Q4_0 ? ns[m] == ns.Max() || worst > 1e-6 : ns[m] > 1024)) throw new Exception($"{joined} {type} {K} -> {ns[m]}: other bits than by itself ({by}), up to {worst:E1}");
                }
                notes.Add($"{joined} {worst:E1}");
            }
            finally { foreach (var w in weights) w.Dispose(); foreach (var o in together) o.Dispose(); }
        }
        return $"{string.Join("; ", notes)}; {exact} outputs with the same bits";
    });

    /// <summary>One row times matrices of different types in one launch (FusedDequantMatMul.ForwardMixedRow) against a launch a matrix: the four of a Qwen3.5 delta net layer, outputs that do not fill the last group, and nothing written past an output.</summary>
    [TestMethod(Timeout = 120000)]
    public async Task<string> MixedRows_MatchALaunchAMatrix() => await RunTestWithResult(async accelerator =>
    {
        if (accelerator.AcceleratorType != AcceleratorType.Cuda) throw new UnsupportedTestException("CUDA joins them");
        using var kernels = new FusedDequantMatMul(accelerator); var random = new Random(6); var notes = new List<string>();
        foreach (var (K, parts) in new[] { (1024, new[] { (GGMLType.Q5_K, 6144), (GGMLType.Q4_K, 2048), (GGMLType.Q8_0, 16), (GGMLType.Q8_0, 16) }), (1024, new[] { (GGMLType.Q8_0, 20), (GGMLType.Q4_K, 4093), (GGMLType.Q5_K, 501) }), (1536, new[] { (GGMLType.Q4_K, 1500), (GGMLType.Q8_0, 1028) }), (2048, new[] { (GGMLType.Q8_0, 4), (GGMLType.Q5_K, 1030), (GGMLType.Q5_K, 7), (GGMLType.Q4_K, 33) }) })
        {
            var row = new float[K]; for (int i = 0; i < K; i++) row[i] = random.NextSingle() * 6 - 3; using var x = accelerator.Allocate1D(row);
            var weights = new List<MemoryBuffer1D<byte, Stride1D.Dense>>(); var together = new List<MemoryBuffer1D<float, Stride1D.Dense>>();
            try
            {
                foreach (var (type, n) in parts)
                {
                    int block = (int)GGMLTypes.TypeSize(type, 256) / (type == GGMLType.Q8_0 ? 8 : 1); var bytes = new byte[(long)n * K / 256 * GGMLTypes.TypeSize(type, 256)]; random.NextBytes(bytes);
                    for (int b = 0; b < bytes.Length; b += block) for (int at = 0; at < (type == GGMLType.Q8_0 ? 2 : 4); at += 2) BitConverter.TryWriteBytes(bytes.AsSpan(b + at), (System.Half)(0.001f + 0.01f * random.NextSingle()));
                    weights.Add(accelerator.Allocate1D(bytes)); together.Add(accelerator.Allocate1D(Enumerable.Repeat(-77f, n + 16).ToArray()));
                }
                if (!kernels.ForwardMixedRow(x.View, weights.Select(w => w.View).ToList(), parts.Select(p => p.Item1).ToList(), parts.Select(p => p.Item2).ToList(), together.Select((o, i) => o.View.SubView(0, parts[i].Item2)).ToList(), K)) throw new Exception($"{K}: not joined");
                string joined = kernels.LastRowsKernel; double worst = 0;
                for (int m = 0; m < parts.Length; m++)
                {
                    var (type, n) = parts[m]; using var alone = accelerator.Allocate1D<float>(n); kernels.Forward(x.View, weights[m].View, alone.View, 1, K, n, type); string by = kernels.LastRowsKernel; await accelerator.SynchronizeAsync();
                    var want = await alone.CopyToHostAsync<float>(0, n); var got = await together[m].CopyToHostAsync<float>(0, n + 16); double top = want.Max(v => (double)Math.Abs(v));
                    if (!(top > 0)) throw new Exception("only zeros"); for (int i = 0; i < 16; i++) if (got[n + i] != -77f) throw new Exception($"{joined}: written past output {m}");
                    for (int i = 0; i < n; i++) { double off = Math.Abs(got[i] - (double)want[i]) / top; if (!(off < 1e-4)) throw new Exception($"{joined} {type} {K} -> {n}: [{i}] = {got[i]:G9}, by itself ({by}) {want[i]:G9}"); worst = Math.Max(worst, off); }
                }
                notes.Add($"{joined} {worst:E1}");
            }
            finally { foreach (var w in weights) w.Dispose(); foreach (var o in together) o.Dispose(); }
        }
        return string.Join("; ", notes);
    });

    /// <summary>Which products <see cref="StepFusion"/> joins: those of one input with matrices of one type that may be, where the first stood, and none unless asked.</summary>
    [TestMethod]
    public async Task StepFusion_JoinsProductsOfOneInput() => await RunTest(async accelerator =>
    {
        var (plain, plainWeights, _, _, _) = GGUFGraphBuilder.BuildGraph(MakeGemma4Model(withPostNorms: true)); StepFusion.Apply(plain, plainWeights); if (plain.Nodes.Any(n => n.OpType == "MatMulGroup")) throw new Exception("joined without being asked");
        var (graph, weights, _, _, _) = GGUFGraphBuilder.BuildGraph(MakeGemma4Model(withPostNorms: true)); int products = graph.Nodes.Count(n => n.OpType == "MatMul");
        StepFusion.Apply(graph, weights, oneLaunch: _ => GGMLType.Q4_K); var groups = graph.Nodes.Where(n => n.OpType == "MatMulGroup").ToList(); string ops = string.Join(" ", graph.Nodes.Select(n => n.OpType));
        if (groups.Count != 2 || graph.Nodes.Count(n => n.OpType == "MatMul") != products - groups.Sum(g => g.Outputs.Count) || groups.Any(g => g.Inputs.Count != g.Outputs.Count + 1)) throw new Exception($"{groups.Count} groups of {products} products: {ops}");
        var made = new HashSet<string>(graph.Inputs.Select(i => i.Name).Concat(graph.Initializers.Keys));
        foreach (var n in graph.Nodes) { foreach (string i in n.Inputs) if (i != "" && !made.Contains(i)) throw new Exception($"{n.OpType} reads {i} before it is made"); made.UnionWith(n.Outputs); }
        var (mixed, mixedWeights, _, _, _) = GGUFGraphBuilder.BuildGraph(MakeGemma4Model(withPostNorms: true)); StepFusion.Apply(mixed, mixedWeights, oneLaunch: n => n.Contains("gate") ? GGMLType.Q4_0 : n.Contains("ffn_up") ? GGMLType.Q4_K : null);
        if (mixed.Nodes.Any(n => n.OpType == "MatMulGroup")) throw new Exception("matrices of two types were joined");
        // matrices of different types, where asked; those of one type only are not this step's
        GGMLType? Gate(string n) => n.Contains("gate") ? GGMLType.Q5_K : n.Contains("ffn_up") ? GGMLType.Q4_K : null; int Joined(Func<string, GGMLType?> types) { var (g, w, _, _, _) = GGUFGraphBuilder.BuildGraph(MakeGemma4Model(withPostNorms: true)); foreach (var n in g.Nodes.Where(n => n.OpType == "MatMul" && Gate(n.Inputs[1]) != null)) g.Initializers[n.Inputs[1]] = new[] { 1024, 2048 }; StepFusion.Apply(g, w, mixed: types); return g.Nodes.Count(n => n.OpType == "MatMulGroup"); }
        if (Joined(Gate) == 0) throw new Exception("matrices of different types were not joined"); if (Joined(n => Gate(n) != null ? GGMLType.Q4_K : null) != 0) throw new Exception("matrices of one type were joined as mixed");
        await Task.CompletedTask;
    });
}
