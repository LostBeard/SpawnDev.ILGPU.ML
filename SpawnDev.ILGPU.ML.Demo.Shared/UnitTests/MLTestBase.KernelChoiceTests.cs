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
    /// <summary>Sets <see cref="FusedDequantMatMul.ShapedRows"/> until it is disposed: a test of another row kernel turns the shaped ones off.</summary>
    protected static IDisposable PinShapedRows(bool? to) => new ShapedRowsScope(to);

    private static IDisposable NoTokenRows() => new TokenRowsScope();
    private sealed class TokenRowsScope : IDisposable
    {
        private readonly bool? _saved = FusedDequantMatMul.TokenRows;
        public TokenRowsScope() => FusedDequantMatMul.TokenRows = false;
        public void Dispose() => FusedDequantMatMul.TokenRows = _saved;
    }

    private sealed class ShapedRowsScope : IDisposable
    {
        private readonly bool? _saved = FusedDequantMatMul.ShapedRows;
        public ShapedRowsScope(bool? to) => FusedDequantMatMul.ShapedRows = to;
        public void Dispose() => FusedDequantMatMul.ShapedRows = _saved;
    }

    /// <summary>
    /// Which kernel one to eight rows take by themselves: the shaped ones on CUDA only for the types and shapes they were measured faster for, for every type once rows must be alike (a model that drafts), and nowhere else by default.
    /// The times are those of an RTX 4070 (2026-12-26), as before / shaped.
    /// </summary>
    [TestMethod(Timeout = 240000)]
    public async Task ShapedRows_TakenWhereFaster() => await RunTest(async accelerator =>
    {
        foreach (var (type, M, K, N, cores, faster, times) in new[]
        {
            (GGMLType.Q6_K, 1, 2048, 151936, true, false, "555 / 898 us"), (GGMLType.Q6_K, 1, 14336, 4096, true, false, "122 / 231 us"), (GGMLType.Q6_K, 1, 256, 8192, true, true, "1.2-1.9"),
            (GGMLType.Q6_K, 2, 256, 16384, true, true, "up to 3.7"), (GGMLType.Q6_K, 8, 256, 16384, true, false, "about 0.25"), (GGMLType.Q6_K, 8, 256, 16384, false, true, "without tensor cores"),
            (GGMLType.Q4_K, 1, 2048, 6144, true, false, "0.92-1.08"), (GGMLType.Q4_K, 1, 1024, 4096, true, true, "1.1-5.7"), (GGMLType.Q4_K, 1, 4096, 1024, true, true, "1.0-1.9"),
            (GGMLType.Q4_K, 4, 1024, 16384, true, false, "0.15-0.9"), (GGMLType.Q4_K, 4, 1024, 16384, false, true, "without tensor cores"), (GGMLType.Q4_K, 4, 2048, 16384, false, false, "without tensor cores"),
            (GGMLType.Q5_K, 1, 4096, 4096, true, true, "1.2-7.9"), (GGMLType.Q5_K, 2, 2048, 2048, true, true, "1.1-4.7"), (GGMLType.Q5_K, 2, 1024, 1024, true, false, "small"), (GGMLType.Q5_K, 4, 4096, 8192, true, false, "0.8-1.0"),
            (GGMLType.Q8_0, 1, 2048, 2048, true, true, "0.9-4.2"), (GGMLType.Q8_0, 4, 2048, 2048, true, true, "0.9-5.7"), (GGMLType.Q8_0, 8, 2048, 1024, true, false, "0.4-1.0"), (GGMLType.Q8_0, 8, 2048, 4096, true, true, "large"),
        })
            if (FusedDequantMatMul.ShapedIsFaster(type, M, K, N, cores) != faster) throw new Exception($"{type}, {M} rows, {K} -> {N} (tensor cores {cores}): shaped {!faster}, measured {times}");

        if (accelerator.AcceleratorType is AcceleratorType.WebGL or AcceleratorType.Wasm) return;      // these have their own kernels
        using var _rows = PinShapedRows(null); using var _wide = PinFp32Rows(); FusedDequantMatMul.EvenRows = FusedDequantMatMul.PackedRows = null;      // against the kernels in fp32; the shapes in 16 bits are Gemv_Shaped16_MatchesFloat64's
        using var _tokens = NoTokenRows();      // the kernels for a few tokens' rows come before this choice since 2026-12-30: TokenRowsTests has them
        using var fused = new FusedDequantMatMul(accelerator);
        bool cuda = accelerator.AcceleratorType == AcceleratorType.Cuda, tensorCores = cuda && FusedDequantMatMul.MmvTensorCores && CudaCaps.TensorCores(accelerator);
        async Task<float[]> Run(GGMLType type, int M, int K, int N, bool shaped, string what)
        {
            var weights = MakeBlocks(type, N * K, new Random(740 + K)); var input = RandomFloats(M * K, seed: 750 + K);
            using var weightBuf = AllocatePadded(accelerator, weights); using var inputBuf = accelerator.Allocate1D(input); using var outBuf = accelerator.Allocate1D<float>(M * N);
            fused.Forward(inputBuf.View, weightBuf.View, outBuf.View, M, K, N, type);
            await accelerator.SynchronizeAsync();
            if (fused.LastRowsKernel.StartsWith("shaped") != shaped) throw new Exception($"{type}, {M} rows, {K} -> {N}, {what}: ran {fused.LastRowsKernel}");
            return await outBuf.CopyToHostAsync<float>(0, M * N);
        }
        foreach (var (type, M, K, N) in new[] { (GGMLType.Q6_K, 1, 2048, 64), (GGMLType.Q6_K, 1, 256, 2048), (GGMLType.Q4_K, 1, 512, 2048), (GGMLType.Q4_K, 1, 2048, 2048), (GGMLType.Q4_K, 1, 2048, 64), (GGMLType.Q4_K, 3, 2048, 64),
            (GGMLType.Q4_0, 1, 256, 2048), (GGMLType.Q4_0, 1, 2048, 64), (GGMLType.Q5_K, 1, 2048, 64), (GGMLType.Q5_K, 3, 2048, 64), (GGMLType.Q8_0, 4, 2048, 64), (GGMLType.Q8_0, 8, 2048, 64) })
            await Run(type, M, K, N, cuda ? FusedDequantMatMul.ShapedIsFaster(type, M, K, N, tensorCores) : accelerator.AcceleratorType == AcceleratorType.WebGPU && M == 1 && type == GGMLType.Q4_0, "by default");
        // a model that checks its own drafts: a token's row must not depend on how many run beside it (promised on CUDA; in the browser the kernels stay those of any model, one row of Q4_0 on the shaped one)
        fused.RowsAlike = true;
        foreach (var type in new[] { GGMLType.Q4_0, GGMLType.Q4_K, GGMLType.Q5_K, GGMLType.Q6_K, GGMLType.Q8_0 })
        {
            var rows = await Run(type, 8, 2048, 64, cuda, "rows alike"); var one = await Run(type, 1, 2048, 64, cuda || accelerator.AcceleratorType == AcceleratorType.WebGPU && type == GGMLType.Q4_0, "rows alike");      // both inputs begin with the same row
            if (cuda) for (int n = 0; n < 64; n++) if (BitConverter.SingleToInt32Bits(rows[n]) != BitConverter.SingleToInt32Bits(one[n])) throw new Exception($"{type}: output {n} is {rows[n]:G9} beside seven rows and {one[n]:G9} alone");
        }
    });

    /// <summary>
    /// The kernels laid out by shape reserve the shared memory of 64, 128 or 256 threads, whichever their group needs (<see cref="FusedDequantMatMul.FittingCells"/>). A size too small would mix the sums of neighbouring threads, so every size gives the bits
    /// of the largest: one row and three, groups of each size.
    /// </summary>
    [TestMethod(Timeout = 240000)]
    public async Task ShapedRows_TheSharedMemoryThatFits_TheSameBits() => await RunTest(async accelerator =>
    {
        if (accelerator.AcceleratorType is AcceleratorType.WebGL or AcceleratorType.Wasm) throw new UnsupportedTestException("these have kernels of their own");
        using var _rows = PinShapedRows(true); using var _tokens = NoTokenRows(); using var fused = new FusedDequantMatMul(accelerator); bool before = FusedDequantMatMul.FittingCells;
        try
        {
            foreach (var type in new[] { GGMLType.Q8_0, GGMLType.Q4_0, GGMLType.Q4_K, GGMLType.Q5_K, GGMLType.Q6_K })
                foreach (var (K, N) in new[] { (256, 1024), (512, 512), (2048, 4096), (2048, 64), (4096, 64), (8192, 64) })      // several sets in a group of 64; one set over one warp and over more; a wide row
                    foreach (int M in new[] { 1, 3 })
                    {
                        using var weight = AllocatePadded(accelerator, MakeBlocks(type, N * K, new Random(900 + K))); using var input = accelerator.Allocate1D(RandomFloats(M * K, seed: 910 + K)); var got = new float[2][];
                        foreach (bool fits in new[] { false, true })
                        {
                            FusedDequantMatMul.FittingCells = fits; using var output = accelerator.Allocate1D<float>(M * N); fused.ForwardRows(input.View, weight.View, output.View, M, K, N, type); await accelerator.SynchronizeAsync();
                            if (!fused.LastRowsKernel.StartsWith("shaped")) throw new Exception($"{type}, {M} rows, {K} -> {N}: ran {fused.LastRowsKernel}");
                            got[fits ? 1 : 0] = await output.CopyToHostAsync<float>(0, M * N);
                        }
                        for (int i = 0; i < M * N; i++) if (BitConverter.SingleToInt32Bits(got[0][i]) != BitConverter.SingleToInt32Bits(got[1][i])) throw new Exception($"{type}, {M} rows, {K} -> {N}, {fused.LastRowsKernel}: output {i} is {got[1][i]:G9}, with the most shared memory {got[0][i]:G9}");
                        if (got[0].All(v => v == 0f)) throw new Exception($"{type}, {M} rows, {K} -> {N}: only zeros");
                    }
        }
        finally { FusedDequantMatMul.FittingCells = before; }
    });

    /// <summary>A written token's attention in a browser: chunks of 16 keys over a store with much room only on chips that launch empty groups for nothing, 64 keys on all others. With 16 everywhere Chrome's software chip wrote a seventh as fast; an
    /// Intel HD 620 gained nothing from them (found by Worf in BrainSpawn's browser tests, 2026-12-31).</summary>
    [TestMethod(Timeout = 60000)]
    public async Task FusedAttention_StepsInABrowser_FinerChunksOnlyWhereTheyGain() => await RunTest(async accelerator =>
    {
        foreach (var (chip, most) in new[] { ("turing", 32768), ("lovelace", 32768), ("swiftshader", 1024), ("gen-9", 1024), ("xe-lpg", 1024), ("apple-9", 1024), ("rdna-3", 1024), ("", 1024), (null, 1024) })
            if (FusedAttentionKernel.ShortKeysInBrowser(chip) != most) throw new Exception($"'{chip}': {FusedAttentionKernel.ShortKeysInBrowser(chip)} keys, expected {most}");
        if (accelerator.Device is not global::SpawnDev.ILGPU.WebGPU.WebGPUILGPUDevice device) return;
        int set = FusedAttentionKernel.ShortStepKeys;
        try
        {
            FusedAttentionKernel.ShortStepKeys = -1; using var fa = new FusedAttentionKernel(accelerator); const int H = 4, D = 64;
            foreach (int room in new[] { 1024, 2048 })
            {
                using var q = accelerator.Allocate1D<float>(H * D); using var k = accelerator.Allocate1D<float>(H * room * D); using var v = accelerator.Allocate1D<float>(H * room * D); using var to = accelerator.Allocate1D<float>(H * D);
                fa.ForwardStrided<float>(q.View, k.View, v.View, to.View, H, H, 1, 100, D, true, int.MaxValue, 99, 0f, room * D, null, 0, true, true, true); await accelerator.SynchronizeAsync();
                int wanted = room <= 1024 || FusedDequantMatMul.PacksByItself(device.NativeDevice.Architecture) ? 16 : 64;
                if (fa.SplitKeysCalls == 0 || fa.LastChunkKeys != wanted) throw new Exception($"'{device.NativeDevice.Architecture}', room for {room}: chunks of {fa.LastChunkKeys} keys, expected {wanted}");
            }
        }
        finally { FusedAttentionKernel.ShortStepKeys = set; }
    });

    /// <summary>Which chips a browser runs packed dot products on by itself: NVIDIA's from Turing on; none that was slower with them, is older or is not known. In Chrome on such a card one row of a large matrix goes that way, a small one does not.</summary>
    [TestMethod(Timeout = 60000)]
    public async Task PackedProducts_OnTheChipsThatGain() => await RunTest(async accelerator =>
    {
        foreach (var (chip, on) in new[] { ("turing", true), ("ampere", true), ("lovelace", true), ("blackwell", true), ("pascal", false), ("gen-9", false), ("gcn-4", false), ("", false), (null, false) })
            if (FusedDequantMatMul.PacksByItself(chip) != on) throw new Exception($"'{chip}': {!on}");
        if (accelerator.Device is not global::SpawnDev.ILGPU.WebGPU.WebGPUILGPUDevice device) return;
        using var _rows = PinShapedRows(null); bool? packed = FusedDequantMatMul.PackedRows, token8 = FusedDequantMatMul.OneTokenIn8Bits; var rounding = FusedDequantMatMul.Rounding; string chipHere = device.NativeDevice.Architecture ?? ""; bool gains = FusedDequantMatMul.PacksByItself(chipHere);
        try
        {
            FusedDequantMatMul.PackedRows = FusedDequantMatMul.OneTokenIn8Bits = null; using var mm = new FusedDequantMatMul(accelerator);
            // as much rounding as llama.cpp (8 bits) or less (16 bits, and Q6_K with its inputs as they are), and small matrices on neither
            foreach (bool like in new[] { true, false })
            foreach (var (type, K, N, large, exact) in new[] { (GGMLType.Q4_K, 2560, 512, true, "packed"), (GGMLType.Q4_K, 1024, 256, false, ""), (GGMLType.Q6_K, 2560, 512, true, ""), (GGMLType.Q5_K, 1024, 6144, true, ""), (GGMLType.Q5_K, 1024, 256, false, ""), (GGMLType.Q4_0, 2048, 1536, true, "q40-packed"), (GGMLType.Q4_0, 1536, 256, false, "") })
            {
                FusedDequantMatMul.Rounding = like ? ProductRounding.LikeLlamaCpp : ProductRounding.Exact;
                var raw = new byte[N * RowBytes(type, K)]; using var w = accelerator.Allocate1D(raw); using var x = accelerator.Allocate1D<float>(K); using var y = accelerator.Allocate1D<float>(N); x.MemSetToZero();
                mm.ForwardRows(x.View, w.View, y.View, 1, K, N, type); await accelerator.SynchronizeAsync(); string ran = mm.LastRowsKernel!; bool eight = ran.Contains("tokens8"), sixteen = ran.Contains("packed") || ran.Contains("tokens16");
                if (eight != (gains && large && like) || sixteen != (gains && large && !like && exact != "") || sixteen && !ran.Contains(exact)) throw new Exception($"{chipHere}, {type} {K} -> {N}, {FusedDequantMatMul.Rounding}: ran {ran}");
            }
        }
        finally { FusedDequantMatMul.PackedRows = packed; FusedDequantMatMul.OneTokenIn8Bits = token8; FusedDequantMatMul.Rounding = rounding; }
    });

    /// <summary>
    /// Kernels that note in a loop that something does not fit (a place outside of the data, a token that differs) and act on it afterwards: Direct3D's shader compiler loses the note when it starts as a constant other than 0 and is
    /// set to 0 (WebGL on Windows, 2026-12-26).
    /// </summary>
    [TestMethod(Timeout = 240000)]
    public async Task Loops_ThatNoteWhatDoesNotFit() => await RunTest(async accelerator =>
    {
        var bad = new List<string>();
        void Same(string what, float[] got, float[] want) { if (!got.AsSpan(0, want.Length).SequenceEqual(want)) bad.Add($"{what}: [{string.Join(" ", got[..want.Length])}], expected [{string.Join(" ", want)}]"); }
        async Task<float[]> Read(ArrayView1D<float, Stride1D.Dense> view) { await accelerator.SynchronizeAsync(); var host = accelerator.Allocate1D<float>(view.Length); host.View.CopyFrom(view); var got = await host.CopyToHostAsync<float>(0, view.Length); host.Dispose(); return got; }

        using (var scatter = new ScatterKernel(accelerator))
            foreach (int updates in new[] { 4, 40 })        // searched for every output element; sorted by place
            {
                // tuples for a [4, 5] matrix; two of the first four name no element
                var tuples = new List<float>(); var values = new List<float>(); var want = new float[20];
                for (int u = 0; u < updates; u++)
                {
                    var (r, c) = u switch { 0 => (1, 2), 1 => (4, 0), 2 => (0, 5), 3 => (3, -1), _ => (u % 6, u % 7) };
                    tuples.Add(r); tuples.Add(c); values.Add(u + 1); if (c < 0) c += 5; if (r < 4 && c < 5) want[r * 5 + c] += u + 1;
                }
                using var at = accelerator.Allocate1D(tuples.ToArray()); using var with = accelerator.Allocate1D(values.ToArray()); using var to = accelerator.Allocate1D(new float[20]);
                scatter.ScatterND(at.View, with.View, to.View, new[] { 4, 5 }, 2, updates, 1, 20, ScatterReduction.Add);
                Same($"ScatterND, {updates} updates", await Read(to.View), want);
                // indices of 2 x n for data of 4 x 5: rows 2 and 3 are named by nobody, and neither is a column outside
                var columns = new float[2 * updates]; var sums = new float[20]; var ones = new float[2 * updates];
                for (int i = 0; i < columns.Length; i++) { int c = i % updates % 7; columns[i] = c; ones[i] = i + 1; if (c < 5) sums[i / updates * 5 + c] += i + 1; }
                using var named = accelerator.Allocate1D(columns); using var added = accelerator.Allocate1D(ones); using var sum = accelerator.Allocate1D(new float[20]);
                scatter.ScatterElements(named.View, added.View, sum.View, new[] { 2, updates }, new[] { 4, 5 }, 1, 20, ScatterReduction.Add);
                Same($"ScatterElements, {updates} a row", await Read(sum.View), sums);
            }

        using (var signal = new SignalKernels(accelerator))
        {
            // 2 x 2 blocks with a step of 2, padding of 1 before each axis: a 4 x 4 picture of 3 x 3 blocks, most elements of a block lie elsewhere
            var blocks = new float[4 * 9]; for (int i = 0; i < blocks.Length; i++) blocks[i] = i + 1;
            var want = new float[16];
            for (int e = 0; e < 4; e++) for (int b = 0; b < 9; b++) { int y = b / 3 * 2 + e / 2 - 1, x = b % 3 * 2 + e % 2 - 1; if (y >= 0 && y < 4 && x >= 0 && x < 4) want[y * 4 + x] += blocks[e * 9 + b]; }
            using var from_ = accelerator.Allocate1D(blocks); using var to = accelerator.Allocate1D(new float[16]);
            signal.SumOfBlocks(from_.View, to.View, 16, new SignalKernels.BlockShape { Rank = 2, Channels = 1, Elements = 4, Blocks = 9, Places = 16 }, new[] { 4, 2, 2, 1, 1, 3, 4, 2, 2, 1, 1, 3 });
            Same("sum of blocks", await Read(to.View), want);
        }

        using var reg = new OperatorRegistry(accelerator); using var pool = new BufferPool(accelerator);
        {
            var data = pool.AllocatePermanent(Enumerable.Range(1, 20).Select(v => (float)v).ToArray(), new[] { 4, 5 }); var at = pool.AllocatePermanent(new float[] { 1, 2, 4, 0, 0, 5, 3, -1 }, new[] { 4, 2 }); var to = pool.Rent(new[] { 4 }, "gathered");
            reg.Resolve("GatherND").Execute(new OnnxOpContext { Inputs = new[] { data, at }, Outputs = new[] { to }, Attributes = new(), Pool = pool, InputNames = new[] { "data", "at" } });
            Same("GatherND, places outside are 0", await Read(to.Data.SubView(0, 4)), new float[] { 8, 0, 0, 20 });
        }
        {
            using var tokens = accelerator.Allocate1D(new float[] { 1, 2, 3, 1, 2, 4, 1, 2, 5, 6, 5, 6, 5, 6, 7, 5 }); using var scores = accelerator.Allocate1D(new float[20]);
            reg.Contrib.ForbidRepeats(tokens.View, scores.View, 2, 8, 10, 3);
            var want = new float[20]; want[3] = want[4] = float.NegativeInfinity;       // "1 2" was followed by 3 and 4; "7 5" by nothing yet
            Same("runs of three tokens", await Read(scores.View), want);
        }
        if (bad.Count > 0) throw new Exception(string.Join("; ", bad));
    });

    /// <summary>Arcsine and arccosine over -1..1 to six digits on every device (Direct3D's own are off by 7e-5), and no number outside.</summary>
    [TestMethod]
    public async Task Arcsine_SixDigitsOnEveryDevice() => await RunTest(async accelerator =>
    {
        var x = new List<float> { 0f, 1f, -1f, 0.5f, -0.5f, 0.02022f, 1e-12f, -1e-6f, 0.99999994f, -0.99999994f }; for (int i = -1000; i <= 1000; i++) x.Add(i / 1000f);
        int inside = x.Count; x.AddRange(new[] { 1.0000001f, -2f, float.NaN });
        using var kernels = new ElementWiseKernels(accelerator); using var input = accelerator.Allocate1D(x.ToArray()); using var output = accelerator.Allocate1D<float>(x.Count);
        double worst = 0; string where = "";
        foreach (bool cosine in new[] { false, true })
        {
            if (cosine) kernels.Acos(input.View, output.View, x.Count); else kernels.Asin(input.View, output.View, x.Count);
            await accelerator.SynchronizeAsync();
            var got = await output.CopyToHostAsync<float>(0, x.Count);
            for (int i = 0; i < x.Count; i++)
            {
                double want = cosine ? Math.Acos(x[i]) : Math.Asin(x[i]), off = Math.Abs(got[i] - want) / Math.Max(Math.Abs(want), 1e-30);
                if (i >= inside) { if (!float.IsNaN(got[i])) throw new Exception($"{(cosine ? "acos" : "asin")}({x[i]}) = {got[i]}"); continue; }
                if (!(off <= worst)) { worst = double.IsNaN(off) ? double.PositiveInfinity : off; where = $"{(cosine ? "acos" : "asin")}({x[i]:G9}) = {got[i]:G9}, not {want:G9}"; }
            }
        }
        if (!(worst <= 1e-6)) throw new Exception($"{worst:E2} off: {where}");
    });
}
