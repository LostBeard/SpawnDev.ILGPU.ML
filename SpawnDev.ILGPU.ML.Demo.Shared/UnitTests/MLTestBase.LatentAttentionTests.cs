using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.GGUF;
using SpawnDev.ILGPU.ML.Kernels;
using SpawnDev.ILGPU.ML.Operators;
using SpawnDev.ILGPU.ML.Tensors;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.ML.Demo.Shared.UnitTests;

public abstract partial class MLTestBase
{
    /// <summary>
    /// The operator HeadLinear (a matrix for each attention head) against a product by hand: one token, a few and a prompt, for a type of every family of kernels and fp32. A few tokens of a type with grouped products run as one launch.
    /// Both ways write what they should and nothing behind it.
    /// </summary>
    [TestMethod]
    public async Task HeadLinear_EachHeadHasItsOwnMatrix() => await RunTest(async accelerator =>
    {
        using var _simt = PinSimtGemm();        // the GEMM with tensor cores rounds its inputs to fp16
        const int Heads = 3, N = 72, Most = 12; const float Untouched = -7f; var routes = new HashSet<string>();
        using var registry = new OperatorRegistry(accelerator) { QuantizedWeightTypes = new Dictionary<string, GGMLType>() }; var op = new HeadLinearOperator(registry); bool grouped = registry.FusedDequant.SupportsExpertsDown(GGMLType.Q4_K, 512, N);
        foreach (var (type, K) in new[] { (GGMLType.F32, 40), (GGMLType.Q8_0, 192), (GGMLType.Q5_0, 128), (GGMLType.Q4_K, 512), (GGMLType.Q6_K, 256) })
        {
            bool raw = type == GGMLType.F32; var rng = new Random(60 + (int)type); byte[]? file = raw ? null : MakeBlocks(type, Heads * N * K, rng); float[] matrices = raw ? RandomFloats(Heads * N * K, 61) : ReferenceDequant(type, file!, Heads * N * K);
            var x = RandomFloats(Most * Heads * K, 62); using var xBuf = accelerator.Allocate1D(x); using var bytes = raw ? null : AllocatePadded(accelerator, file!); using var floats = accelerator.Allocate1D(raw ? matrices : new float[4]);
            ((Dictionary<string, GGMLType>)registry.QuantizedWeightTypes!).Clear(); if (!raw) ((Dictionary<string, GGMLType>)registry.QuantizedWeightTypes!)["w"] = type;
            foreach (int tokens in new[] { 1, 3, Most })
            {
                var pool = new BufferPool(accelerator); using var output = accelerator.Allocate1D(Enumerable.Repeat(Untouched, tokens * Heads * N + 64).ToArray());
                try
                {
                    op.Execute(new OnnxOpContext
                    {
                        Inputs = new Tensor[] { new(xBuf.View.SubView(0, tokens * Heads * K), new[] { 1, tokens, Heads, K }, "x"), new(floats.View, raw ? new[] { K, N, Heads } : new[] { 1, 4 }, "w") },
                        Outputs = new[] { new Tensor(output.View.SubView(0, tokens * Heads * N), new[] { 1, tokens, Heads, N }, "out") }, InputNames = new[] { "x", "w" }, Pool = pool, Registry = registry,
                        Attributes = new Dictionary<string, object> { ["heads"] = (long)Heads, ["out"] = (long)N }, QuantizedWeights = raw ? null : new Dictionary<string, ArrayView1D<byte, Stride1D.Dense>> { ["w"] = bytes!.View },
                    });
                    await accelerator.SynchronizeAsync(); var got = await output.CopyToHostAsync<float>(0, output.Length); var want = new float[tokens * Heads * N]; double size = 0;
                    for (int t = 0; t < tokens; t++) for (int h = 0; h < Heads; h++) for (int n = 0; n < N; n++)
                    {
                        double sum = 0, parts = 0; for (int k = 0; k < K; k++) { double p = (double)x[(t * Heads + h) * K + k] * matrices[(h * N + n) * K + k]; sum += p; parts += p * p; } want[(t * Heads + h) * N + n] = (float)sum; size = Math.Max(size, Math.Sqrt(parts));
                    }
                    // held to the size of the products, as the kernels themselves (TokenRows_MatchTheReference_AndEachTokenAlone): an output whose products cancel keeps their rounding (inputs of 16 bits)
                    for (int i = 0; i < want.Length; i++) if (!(Math.Abs((double)got[i] - want[i]) <= (raw ? 1e-5 : 2e-4) * size)) throw new Exception($"{type}, {tokens} tokens ({op.LastRoute}) @{i}: got {got[i]:R}, want {want[i]:R}, the products' size is {size:E1}"); if (got[want.Length..].Any(v => v != Untouched)) throw new Exception($"{type}, {tokens} tokens: wrote behind the last value");
                    bool one = !raw && tokens <= HeadLinearOperator.FewTokens && registry.FusedDequant.SupportsExpertsDown(type, K, N); if (one != (op.LastRoute == "one-launch")) throw new Exception($"{type}, {tokens} tokens ran {op.LastRoute}"); routes.Add(op.LastRoute);
                }
                finally { await accelerator.SynchronizeAsync(); pool.Dispose(); }
            }
        }
        if (grouped && routes.Count != 2) throw new Exception($"only {string.Join(", ", routes)} ran");
    });

    /// <summary>A model whose keys hold its values has one store for both, of every precision: half the memory, the keys come back for either, and what is passed as values is not looked at.</summary>
    [TestMethod]
    public async Task GGUFDecodeKVCache_OneStoreWhenValuesAreKeys() => await RunTest(async accelerator =>
    {
        const int D = 48, Tokens = 6, Rows = 16; var keys = RandomFloats(Tokens * D, 71); using var k = accelerator.Allocate1D(keys); using var other = accelerator.Allocate1D(Enumerable.Repeat(float.NaN, Tokens * D).ToArray());
        foreach (var precision in new[] { KVCachePrecision.F32, KVCachePrecision.F16, KVCachePrecision.BF16 })
        {
            using var once = new GGUFDecodeKVCache(accelerator, new[] { 1, 1 }, new[] { D, D }, maxSeqLen: Rows, precision: precision, valuesAreKeys: true); using var twice = new GGUFDecodeKVCache(accelerator, new[] { 1, 1 }, new[] { D, D }, maxSeqLen: Rows, precision: precision);
            foreach (int layer in new[] { 0, 1 }) await once.WriteAsync(layer, k.View, layer == 0 ? other.View : k.View, 0, Tokens);
            await twice.WriteAsync(1, k.View, k.View, 0, Tokens); await accelerator.SynchronizeAsync(); int size = precision == KVCachePrecision.F32 ? 4 : 2; long saved = twice.DeviceBytes - once.DeviceBytes;
            if (saved < 2 * Rows * D * size) throw new Exception($"{precision}: one store takes {once.DeviceBytes} bytes, two take {twice.DeviceBytes}");
            using var wanted = accelerator.Allocate1D<float>(Tokens * D); await wanted.View.CopyFromAsync((await twice.PackedKAsync(1, Tokens)).SubView(0, Tokens * D)); var want = await wanted.CopyToHostAsync<float>(0, Tokens * D);
            foreach (int layer in new[] { 0, 1 }) foreach (bool values in new[] { false, true })
            {
                using var read = accelerator.Allocate1D<float>(Tokens * D); await read.View.CopyFromAsync((values ? await once.PackedVAsync(layer, Tokens) : await once.PackedKAsync(layer, Tokens)).SubView(0, Tokens * D)); var got = await read.CopyToHostAsync<float>(0, Tokens * D);
                for (int i = 0; i < got.Length; i++) if (got[i] != want[i]) throw new Exception($"{precision}, block {layer}, {(values ? "values" : "keys")}: value {i} is {got[i]:R}, not {want[i]:R}");
            }
        }
    });

    /// <summary>llama-quantize writes four numbers for every tensor of a file that it cuts or copies: such a file is the same model.</summary>
    [TestMethod]
    public async Task GGUFParser_OnesBehindTheDimensions_SayNothing() => await RunTest(async accelerator =>
    {
        await Task.CompletedTask; var model = GGUFParser.Parse(SerializeGGUF(new() { ("a", new long[] { 4, 1, 1, 1 }, GGMLType.F32, new byte[16]), ("b", new long[] { 4, 3, 1, 1 }, GGMLType.F32, new byte[48]), ("c", new long[] { 1, 1, 1, 1 }, GGMLType.F32, new byte[4]),
            ("d", new long[] { 1, 3, 2, 1 }, GGMLType.F32, new byte[24]), ("e", new long[] { 4, 1 }, GGMLType.F32, new byte[16]) }, new (string, object)[] { ("general.architecture", "llama") }));
        foreach (var (name, want) in new[] { ("a", "4"), ("b", "4,3"), ("c", "1"), ("d", "1,3,2"), ("e", "4,1") })
            if (string.Join(",", model.FindTensor(name)!.Dimensions) is var got && got != want) throw new Exception($"{name} has the dimensions {got}, not {want}");
    });
}
