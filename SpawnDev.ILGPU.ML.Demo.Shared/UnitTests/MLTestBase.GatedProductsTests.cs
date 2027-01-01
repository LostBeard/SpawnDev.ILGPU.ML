using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.GGUF;
using SpawnDev.ILGPU.ML.Kernels;
using SpawnDev.UnitTesting;
using static SpawnDev.ILGPU.ML.Kernels.FusedDequantMatMul;

namespace SpawnDev.ILGPU.ML.Demo.Shared.UnitTests;

public abstract partial class MLTestBase
{
    /// <summary>
    /// A feed-forward's gate and up products with their activation in one launch (FusedDequantMatMul.ForwardGated) against the two products and the operator's activation: the same bits for every type, activation, tile and tensor core,
    /// with a row past fp16's range, columns that do not fill the last tile, and nothing written past the output.
    /// </summary>
    [TestMethod(Timeout = 300000)]
    public async Task<string> GatedProducts_SameBits() => await RunTestWithResult(async accelerator =>
    {
        if (accelerator.AcceleratorType != AcceleratorType.Cuda) throw new UnsupportedTestException("CUDA joins them");
        var saved = (Packed16, Packed16SmallTiles, Act16, ForceSm75Mma, KqSplitK, EvenTiles, S8SplitK, Rows16, Rows16Half, Rows8); var savedOf8 = Rows8Of8; var random = new Random(11); using var kernels = new FusedDequantMatMul(accelerator); using var element = new ElementWiseKernels(accelerator);
        var activations = new ActivationKernels(accelerator); var used = new SortedDictionary<string, int>(); int products = 0;
        void Set(int? packed, int? small, bool? act, bool turing, bool fragments = true, bool sums16 = false, bool rows8 = false, bool of8 = false) => (Packed16, Packed16SmallTiles, Act16, ForceSm75Mma, Rows16, Rows16Half, Rows8, Rows8Of8) = (packed, small, act, turing, fragments, sums16, rows8, of8);
        try
        {
            KqSplitK = EvenTiles = S8SplitK = false;      // a product cut over K adds its sums up in another order
            foreach (var type in new[] { GGMLType.Q4_K, GGMLType.Q5_K, GGMLType.Q6_K, GGMLType.Q8_0, GGMLType.Q8_0G, GGMLType.Q4_0 })
                foreach (var (K, N) in new[] { (512, 6144), (1536, 3112) })
                {
                    int per = type is GGMLType.Q8_0 or GGMLType.Q8_0G or GGMLType.Q4_0 ? 32 : 256, block = (int)GGMLTypes.TypeSize(type, 256) / (256 / per);      // Q8_0G: made as Q8_0, regrouped below
                    byte[] Matrix()
                    {
                        var bytes = new byte[(long)N * K / per * block]; random.NextBytes(bytes);
                        for (int b = 0; b < bytes.Length; b += block) foreach (int at in type switch { GGMLType.Q6_K => new[] { 208 }, GGMLType.Q4_K or GGMLType.Q5_K => new[] { 0, 2 }, _ => new[] { 0 } }) BitConverter.TryWriteBytes(bytes.AsSpan(b + at), (System.Half)((0.001f + 0.004f * random.NextSingle()) / (type == GGMLType.Q6_K ? 16 : type is GGMLType.Q4_K or GGMLType.Q5_K ? 8 : 1)));
                        return bytes;
                    }
                    using var wg = accelerator.Allocate1D(Matrix()); using var wu = accelerator.Allocate1D(Matrix()); if (type == GGMLType.Q8_0G) { kernels.RepackQ8_0Grouped(wg.View, (long)N * K / 256); kernels.RepackQ8_0Grouped(wu.View, (long)N * K / 256); }
                    foreach (int M in new[] { 20, 133 })
                    {
                        var rows = new float[M * K]; for (int i = 0; i < rows.Length; i++) rows[i] = (random.NextSingle() - .5f) * (i / K == M / 2 ? 400000f : 4f); using var x = accelerator.Allocate1D(rows); int n = M * N;
                        using var g = accelerator.Allocate1D<float>(n); using var u = accelerator.Allocate1D<float>(n); using var a = accelerator.Allocate1D<float>(n);
                        foreach (var (name, set) in new (string, Action)[] { ("inside", () => Set(1, 0, false, false)), ("inside, staged", () => Set(1, 0, false, false, false)), ("inside, fp16 sums", () => Set(1, 0, false, false, true, true)), ("inside, 32 rows", () => Set(1, int.MaxValue, false, false)), ("Turing", () => Set(1, 0, false, true)), ("Turing, 32 rows", () => Set(1, int.MaxValue, false, true)), ("16 bits", () => Set(0, null, true, false)), ("8 bits", () => Set(0, null, true, false, rows8: true)), ("int8 weights", () => Set(0, null, true, false, of8: true)) })
                        {
                            if ((name is "inside, staged" or "inside, fp16 sums") && type != GGMLType.Q6_K || name is "16 bits" or "8 bits" && (type != GGMLType.Q4_K || N % 64 != 0) || name == "int8 weights" && (type is GGMLType.Q4_K or GGMLType.Q5_K || N % 64 != 0) || !name.StartsWith("Turing") && !CudaCaps.TensorCores(accelerator)) continue;
                            set(); kernels.Forward(x.View, wg.View, g.View, M, K, N, type); string by = kernels.LastGemmKernel; kernels.Forward(x.View, wu.View, u.View, M, K, N, type);
                            foreach (int groups in new[] { 5, 97, 301 })      // the plain product shared by other numbers of groups than tiles
                            {
                                using var other = accelerator.Allocate1D<float>(n); (KqSplitK, EvenTiles, ProductGroups) = (true, true, groups); try { kernels.Forward(x.View, wg.View, other.View, M, K, N, type); } finally { (KqSplitK, EvenTiles, ProductGroups) = (false, false, null); }
                                string kernel = kernels.LastGemmKernel; if (!kernel.Contains("-shared")) throw new Exception($"{kernel}: not shared by {groups} groups"); used[kernel] = used.GetValueOrDefault(kernel) + 1; await accelerator.SynchronizeAsync();
                                var whole = await g.CopyToHostAsync<float>(0, n); var got = await other.CopyToHostAsync<float>(0, n);
                                for (int r = 0; r < M; r++)
                                {
                                    float top = 0f; for (int i = r * N; i < r * N + N; i++) top = MathF.Max(top, MathF.Abs(whole[i]));
                                    for (int i = r * N; i < r * N + N; i++) if (!(MathF.Abs(got[i] - whole[i]) <= 2e-5f * top)) throw new Exception($"{kernel} {M} x {K} -> {N}, {groups} groups: [{r}, {i - r * N}] = {got[i]:G9}, whole {whole[i]:G9}, the row's largest {top:G6}");
                                }
                            }
                            foreach (var gate in new[] { GateKind.Silu, GateKind.GeluTanh, GateKind.Gelu })
                            {
                                if (gate == GateKind.Silu) activations.SwiGLU(g.View, u.View, a.View, n); else element.Binary(g.View, u.View, a.View, n, gate == GateKind.Gelu ? ElementWiseKernels.Functions.GatedGelu : ElementWiseKernels.Functions.GatedGeluTanh);
                                using var together = accelerator.Allocate1D(Enumerable.Repeat(-77f, n + 16).ToArray());
                                if (!kernels.ForwardGated(x.View, wg.View, wu.View, type, together.View.SubView(0, n), M, K, N, gate)) throw new Exception($"{name} {type} {M} x {K} -> {N}: not taken");
                                string kernel = kernels.LastGemmKernel; await accelerator.SynchronizeAsync(); var want = await a.CopyToHostAsync<float>(0, n); var got = await together.CopyToHostAsync<float>(0, n + 16);
                                if (kernel != by.Replace(" + ", "-gated + ") + "-gated") throw new Exception($"{kernel} against {by}: not the same kernel"); if (want.Any(v => !float.IsFinite(v)) || want.Count(v => v != 0f) < n / 3) throw new Exception($"{name} {type}: nothing to compare");
                                for (int i = 0; i < n; i++) if (BitConverter.SingleToInt32Bits(got[i]) != BitConverter.SingleToInt32Bits(want[i])) throw new Exception($"{kernel} {gate} {M} x {K} -> {N}: [{i / N}, {i % N}] = {got[i]:G9}, by three launches {want[i]:G9}");
                                for (int i = n; i < n + 16; i++) if (got[i] != -77f) throw new Exception($"{kernel}: written past the output");
                                used[kernel] = used.GetValueOrDefault(kernel) + 1; products++;
                                foreach (int groups in new[] { 7, 211 })
                                {
                                    (KqSplitK, EvenTiles, ProductGroups) = (true, true, groups); try { kernels.ForwardGated(x.View, wg.View, wu.View, type, together.View.SubView(0, n), M, K, N, gate); } finally { (KqSplitK, EvenTiles, ProductGroups) = (false, false, null); }
                                    if (!kernels.LastGemmKernel.Contains("-shared")) throw new Exception($"{kernels.LastGemmKernel}: not shared by {groups} groups"); await accelerator.SynchronizeAsync(); got = await together.CopyToHostAsync<float>(0, n + 16);
                                    for (int r = 0; r < M; r++)
                                    {
                                        float top = 0f; for (int i = r * N; i < r * N + N; i++) top = MathF.Max(top, MathF.Abs(want[i]));
                                        for (int i = r * N; i < r * N + N; i++) if (!(MathF.Abs(got[i] - want[i]) <= 2e-5f * top)) throw new Exception($"{kernels.LastGemmKernel} {gate} {M} x {K} -> {N}, {groups} groups: [{r}, {i - r * N}] = {got[i]:G9}, whole {want[i]:G9}, the row's largest {top:G6}");
                                    }
                                    for (int i = n; i < n + 16; i++) if (got[i] != -77f) throw new Exception($"{kernels.LastGemmKernel}: written past the output"); used[kernels.LastGemmKernel] = used.GetValueOrDefault(kernels.LastGemmKernel) + 1;
                                }
                            }
                        }
                    }
                }
        }
        finally { (Packed16, Packed16SmallTiles, Act16, ForceSm75Mma, KqSplitK, EvenTiles, S8SplitK, Rows16, Rows16Half, Rows8) = saved; Rows8Of8 = savedOf8; }
        return $"{products} products, the same bits: {string.Join(", ", used.Keys)}";
    });

    /// <summary>Which steps <see cref="StepFusion"/> joins to GatedMatMul: a gate and an up product of one type that nobody else reads, with their activation, whether the products were joined before or not.</summary>
    [TestMethod]
    public async Task StepFusion_JoinsGateUpAndActivation() => await RunTest(async accelerator =>
    {
        foreach (bool joined in new[] { false, true })
        {
            var (graph, weights, _, _, _) = GGUFGraphBuilder.BuildGraph(MakeGemma4Model(withPostNorms: true)); int layers = graph.Nodes.Count(n => n.OpType == "Gelu" && n.Inputs[0].Contains("ffn"));
            StepFusion.Apply(graph, weights, oneLaunch: joined ? _ => GGMLType.Q4_K : null, gated: _ => GGMLType.Q4_K); string ops = string.Join(" ", graph.Nodes.Select(n => n.OpType)); var gates = graph.Nodes.Where(n => n.OpType == "GatedMatMul").ToList();
            if (gates.Count == 0 || layers > 0 && gates.Count != layers || gates.Any(g => g.Inputs.Count != 3 || g.Attributes!["activation"].GetString() != "gelu_tanh" || !g.Inputs[1].Contains("gate") || !g.Inputs[2].Contains("up"))) throw new Exception($"{gates.Count} gates, {layers} layers: {ops}");
            var made = new HashSet<string>(graph.Inputs.Select(i => i.Name).Concat(graph.Initializers.Keys));
            foreach (var n in graph.Nodes) { foreach (string i in n.Inputs) if (i != "" && !made.Contains(i)) throw new Exception($"{n.OpType} reads {i} before it is made"); made.UnionWith(n.Outputs); }
        }
        var (mixed, mixedWeights, _, _, _) = GGUFGraphBuilder.BuildGraph(MakeGemma4Model(withPostNorms: true)); StepFusion.Apply(mixed, mixedWeights, gated: n => n.Contains("gate") ? GGMLType.Q4_0 : GGMLType.Q4_K);
        if (mixed.Nodes.Any(n => n.OpType == "GatedMatMul")) throw new Exception("matrices of two types were joined");
        var (watched, watchedWeights, _, _, _) = GGUFGraphBuilder.BuildGraph(MakeGemma4Model(withPostNorms: true)); foreach (var n in watched.Nodes.Where(n => n.OpType == "MatMul" && n.Inputs[1].Contains("ffn_up")).ToList()) watched.Outputs.Add(new Graph.GraphValueInfo { Name = n.Outputs[0], Shape = new[] { 1, -1, 8 } });
        StepFusion.Apply(watched, watchedWeights, gated: _ => GGMLType.Q4_K); if (watched.Nodes.Any(n => n.OpType == "GatedMatMul")) throw new Exception("an output of the graph was joined away");
        await Task.CompletedTask;
    });
}
