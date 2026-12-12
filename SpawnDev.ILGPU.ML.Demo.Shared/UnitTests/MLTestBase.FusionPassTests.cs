using System;
using System.Collections.Generic;
using System.Linq;
using System.Text.Json;
using System.Threading.Tasks;
using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.Graph;
using SpawnDev.ILGPU.ML.Tensors;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.ML.Demo.Shared.UnitTests;

public abstract partial class MLTestBase
{
    /// <summary>
    /// Runs a fixture from references/fusion against its onnxruntime outputs, then checks the compiled operator set.
    /// The three passes these gate change WHAT the engine executes (fewer dispatches) and must not change results.
    /// </summary>
    private async Task FusionFixture(string name, Func<HashSet<string>, string?> checkOps, double tolerance = 1e-5)
    {
        var http = GetHttpClient();
        if (http == null) throw new UnsupportedTestException("HttpClient not available");
        var json = await http.GetStringAsync($"references/fusion/{name}.json");
        var modelBytes = await http.GetByteArrayAsync($"references/fusion/{name}.onnx");
        using var doc = JsonDocument.Parse(json);
        var root = doc.RootElement;
        var shapes = root.GetProperty("inputs").EnumerateObject().ToDictionary(p => p.Name,
            p => p.Value.GetProperty("shape").EnumerateArray().Select(e => e.GetInt32()).ToArray());

        await RunTest(async accelerator =>
        {
            using var session = InferenceSession.CreateFromFile(accelerator, modelBytes, inputShapes: shapes);
            var ops = new HashSet<string>(session.OperatorTypes, StringComparer.Ordinal);
            var opProblem = checkOps(ops);
            if (opProblem != null)
                throw new Exception($"{name}: {opProblem} (compiled ops: {string.Join(", ", ops.OrderBy(o => o))}) on {BackendName}");

            var bufs = new List<MemoryBuffer1D<float, Stride1D.Dense>>();
            try
            {
                var feeds = new Dictionary<string, Tensor>();
                foreach (var p in root.GetProperty("inputs").EnumerateObject())
                {
                    var b = accelerator.Allocate1D(p.Value.GetProperty("data").EnumerateArray().Select(FixtureFloat).ToArray());
                    bufs.Add(b);
                    feeds[p.Name] = new Tensor(b.View, shapes[p.Name]);
                }
                var outs = await session.RunAsync(feeds);
                foreach (var p in root.GetProperty("outputs").EnumerateObject())
                {
                    var expected = p.Value.GetProperty("data").EnumerateArray().Select(FixtureFloat).ToArray();
                    var got = outs[p.Name];
                    if (got.ElementCount != expected.Length)
                        throw new Exception($"{name} {p.Name}: {got.ElementCount} values, ORT has {expected.Length} on {BackendName}");
                    using var host = accelerator.Allocate1D<float>(expected.Length);
                    await host.View.CopyFromAsync(got.Data.SubView(0, expected.Length));
                    await accelerator.SynchronizeAsync();
                    var g = await host.CopyToHostAsync<float>(0, expected.Length);
                    double worst = 0; int at = 0, bad = 0, firstBad = -1;
                    for (int i = 0; i < expected.Length; i++)
                    {
                        double rel = Math.Abs(g[i] - expected[i]) / Math.Max(1.0, Math.Abs(expected[i]));
                        if (!(rel <= worst)) { worst = rel; at = i; }
                        if (!(rel <= tolerance)) { bad++; if (firstBad < 0) firstBad = i; }
                    }
                    if (worst > tolerance)
                        throw new Exception($"{name} {p.Name}: max rel {worst:E2} vs onnxruntime at {at} (ours {g[at]:G6}, ORT {expected[at]:G6}); {bad} of {expected.Length} off, "
                            + $"first at {firstBad} (ours {g[Math.Max(0, firstBad)]:G6}, ORT {expected[Math.Max(0, firstBad)]:G6}) on {BackendName}");
                }
                session.ReturnOutputs(outs);
            }
            finally { foreach (var b in bufs) b.Dispose(); }
        });
    }

    /// <summary>
    /// torch's exact GELU (Div, Erf, Add, Mul, Mul) - and the two other association orders - fuse into Gelu, and the
    /// results match onnxruntime. 60 dispatches per DINOv2 ViT-S forward (Video Depth Anything, DAv3).
    /// </summary>
    [TestMethod(Timeout = 180000)]
    public async Task Fusion_ErfGelu_MatchesOnnxRuntime() => await FusionFixture("erf_gelu",
        ops => ops.Contains("Erf") ? "an Erf survived: FuseErfGelu did not claim every GELU chain" : null);

    /// <summary>
    /// The GroupNorm chain whose InstanceNormalization carries NO attribute dictionary (a node built by the TFLite loader: <c>GraphNode.Attributes</c> null, not
    /// empty) fuses with ONNX's default epsilon 1e-5. The fusion read <c>inorm.Attributes.TryGetValue("epsilon")</c> unguarded: a NullReferenceException out of
    /// GraphOptimizer.Optimize, so the model failed to load. Host-only (the optimizer): runs on the CPU lane.
    /// </summary>
    [TestMethod]
    public async Task Fusion_GroupNorm_InstanceNormWithoutAttributes_UsesDefaultEpsilon() => await RunTest(async accelerator =>
    {
        if (accelerator.AcceleratorType != AcceleratorType.CPU) throw new UnsupportedTestException("host-only check: runs on the CPU lane");
        var graph = new ModelGraph
        {
            Name = "groupnorm_null_attrs",
            Inputs = new() { new() { Name = "x", Shape = new[] { 1, 4, 2, 2 } } },
            Outputs = new() { new() { Name = "y", Shape = new[] { 1, 4, 2, 2 } } },
            Initializers = new() { ["shape_g"] = new[] { 3 }, ["ones"] = new[] { 2 }, ["zeros"] = new[] { 2 }, ["gamma"] = new[] { 4, 1, 1 }, ["beta"] = new[] { 4, 1, 1 } },
            Nodes = new()
            {
                N("Reshape", new[] { "x", "shape_g" }, new[] { "r1" }),
                N("InstanceNormalization", new[] { "r1", "ones", "zeros" }, new[] { "in" }),     // attrs: null
                N("Shape", new[] { "x" }, new[] { "xs" }),
                N("Reshape", new[] { "in", "xs" }, new[] { "r2" }),
                N("Mul", new[] { "r2", "gamma" }, new[] { "m" }),
                N("Add", new[] { "m", "beta" }, new[] { "y" }),
            },
        };
        graph.ConstantData = new() { ["shape_g"] = new[] { 0, 2, -1 } };
        graph.FloatConstantData = new() { ["ones"] = new[] { 1f, 1f }, ["zeros"] = new[] { 0f, 0f } };
        var optimized = GraphOptimizer.Optimize(graph);
        var gn = optimized.Nodes.SingleOrDefault(nd => nd.OpType == "GroupNormalization")
            ?? throw new Exception("not fused: " + string.Join(",", optimized.Nodes.Select(nd => nd.OpType)));
        float eps = gn.Attributes!["epsilon"].GetSingle();
        int groups = gn.Attributes["num_groups"].GetInt32();
        if (eps != 1e-5f || groups != 2 || optimized.Nodes.Any(nd => nd.OpType == "InstanceNormalization"))
            throw new Exception($"fused with epsilon {eps}, {groups} groups: {string.Join(",", optimized.Nodes.Select(nd => nd.OpType))}");
        await Task.CompletedTask;
        return $"fused into GroupNormalization (epsilon {eps}, {groups} groups)";
    });

    /// <summary>torch's GroupNorm export fuses into one GroupNormalization and matches onnxruntime.</summary>
    /// <summary>
    /// Mul(x, Sigmoid(x)) in both operand orders fuses into SiLU (GraphOptimizer.FuseSiLU: the SD 1.5 UNet's 47 activations, two dispatches each); a Sigmoid
    /// whose output has a second consumer stays. Results match onnxruntime (the tails at +-100 and the signed zero included).
    /// </summary>
    [TestMethod(Timeout = 180000)]
    public async Task Fusion_SiLU_MatchesOnnxRuntime() => await FusionFixture("silu",
        ops => !ops.Contains("SiLU") ? "no SiLU: Mul(x, Sigmoid(x)) was not fused"
             : !ops.Contains("Sigmoid") ? "the Sigmoid with a second consumer was fused"
             : GraphOptimizer.LastSiLUFused != 2 ? $"FuseSiLU claimed {GraphOptimizer.LastSiLUFused} pairs, want 2"
             : null);

    /// <summary>
    /// The diffusers / SD UNet attention as torch exports it (per-head Reshape + Transpose of to_q / to_k / to_v, torch's sqrt(1/sqrt(D)) pre-scale, the output
    /// Transpose + Reshape back) becomes one FusedAttention that owns its projections and reads them token-major (GraphOptimizer.FuseAttentionPackedProjections):
    /// a self-attention at head width 40 (the tiled kernels' in-place route) and a cross-attention at width 24 (the unpack fallback), batch 2. Both must fuse,
    /// no Transpose may be left, and the outputs match onnxruntime.
    /// </summary>
    [TestMethod(Timeout = 180000)]
    public async Task Fusion_PackedAttention_MatchesOnnxRuntime() => await FusionFixture("sd_attention",
        ops => GraphOptimizer.LastAttentionPackedFused != 2 ? $"FuseAttentionPackedProjections claimed {GraphOptimizer.LastAttentionPackedFused} modules, want 2"
             : ops.Contains("Transpose") ? "a head Transpose was left in the graph"
             : !ops.Contains("FusedAttention") ? "no FusedAttention"
             : null, tolerance: 1e-4);

    /// <summary>
    /// diffusers' GEGLU as torch exports it (chunk(2) as two Slices with shape-derived bounds, erf-GELU on the second half, Mul) fuses into one GeGLU
    /// (GraphOptimizer.FuseGeGLU: the SD 1.5 UNet's 16 feed-forwards); the same chain whose gelu is also a graph output stays. Matches onnxruntime; bit-identical to
    /// the unfused Gelu + Mul (checked with ML_OPT_SKIP=geglu on the CPU accelerator, 12-12).
    /// </summary>
    [TestMethod(Timeout = 180000)]
    public async Task Fusion_GeGLU_MatchesOnnxRuntime() => await FusionFixture("geglu",
        ops => GraphOptimizer.LastGeGLUFused != 1 ? $"FuseGeGLU claimed {GraphOptimizer.LastGeGLUFused} chains, want 1"
             : !ops.Contains("GeGLU") ? "no GeGLU"
             : !ops.Contains("Gelu") ? "the chain whose gelu is a graph output was fused"
             : null);

    [TestMethod(Timeout = 180000)]
    public async Task Fusion_GroupNorm_MatchesOnnxRuntime() => await FusionFixture("group_norm",
        ops => ops.Contains("InstanceNormalization") || !ops.Contains("GroupNormalization")
            ? "the GroupNorm chain was not fused into GroupNormalization" : null);

    /// <summary>
    /// MatMul + Add(SCALAR) is not a bias (Parakeet's log-mel ends in `MatMul -> Add(0)`): it must stay two nodes and
    /// match onnxruntime, while MatMul + Add(b[N]) in the same graph still fuses into FusedLinear. Before the fix the
    /// scalar path fused and threw "FusedLinear bounds mismatch ... bias=[] buf=1".
    /// </summary>
    [TestMethod(Timeout = 180000)]
    public async Task Fusion_MatMulPlusScalarAdd_IsNotABias_MatchesOnnxRuntime() => await FusionFixture("matmul_scalar_add",
        ops => !ops.Contains("FusedLinear") ? "the real per-column bias no longer fuses into FusedLinear"
             : !ops.Contains("MatMul") || !ops.Contains("Add") ? "the scalar Add was fused into a FusedLinear as if it were a bias" : null);

    /// <summary>
    /// STFT with a 512-sample Hann window, hop 160, on a rank-2 signal (NeMo's log-mel preprocessor): 23 frames x 257 bins,
    /// matching onnxruntime. Before the fixes the window (over the 64-element host-value limit) was dropped and frame_length
    /// fell back to the hop - right shape, 97% wrong values - and the hop folded AFTER shape inference gave a 128-hop frame count.
    /// Tolerance 2e-3, MEASURED not chosen: this kernel is a direct float32 DFT whose twiddle angle reaches ~1,600 rad
    /// (2*pi*k*n/L, k up to 256, n up to 511). CPU, OpenCL and Wasm land under 5e-4; CUDA, WebGPU and WebGL use fast
    /// sin/cos, which lose accuracy at large arguments, and all three measure 8.1e-4 (the kernel's own comment records
    /// why the angle is deliberately not reduced: Kokoro's Nyquist-bin phase). The defects this test exists for are three
    /// orders of magnitude larger: a dropped window was 97% wrong, a 128-hop frame count changes the output SHAPE.
    /// </summary>
    [TestMethod(Timeout = 180000)]
    public async Task Operator_Stft_LongWindow_MatchesOnnxRuntime() => await FusionFixture("stft_long_window", _ => null, tolerance: 2e-3);

    /// <summary>
    /// Tile of a COMPUTED tensor ([1,1,T] repeated [1,T,1], a conformer's relative-position index) matches onnxruntime.
    /// The general N-D Tile used to require the input's values on the host and threw for anything computed.
    /// </summary>
    [TestMethod(Timeout = 180000)]
    public async Task Operator_Tile_OfAComputedTensor_MatchesOnnxRuntime() => await FusionFixture("tile_computed", _ => null);

    /// <summary>
    /// A Transpose that only moves size-1 axes is a reshape: the single-consumer one is handed off zero-copy, the one
    /// of a graph input with two consumers takes TransposeOperator's native-copy path. Both must match onnxruntime.
    /// </summary>
    [TestMethod(Timeout = 180000)]
    public async Task Fusion_TransposeSizeOneAxes_MatchesOnnxRuntime() => await FusionFixture("transpose_view", _ => null);

    /// <summary>
    /// Two operands with the SAME element count but different shapes ([8,1] and [1,8]) broadcast to [8,8] in Add, Sub, Mul, Div, Min and Max,
    /// matching onnxruntime. Sub treated equal counts as equal shapes and subtracted element by element: the Nemotron streaming encoder's
    /// attention mask (Sub of [72,1] and [1,72]) came out wrong, so the model attended where it must not and the word error rate rose from
    /// 5.6% to 7.2% without any error.
    /// </summary>
    [TestMethod(Timeout = 180000)]
    public async Task Operator_BinaryOps_BroadcastOuterPairsOfEqualSize_MatchOnnxRuntime() => await FusionFixture("outer_broadcast", _ => null);
}
