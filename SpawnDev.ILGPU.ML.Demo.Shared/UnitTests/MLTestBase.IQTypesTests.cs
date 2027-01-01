using System.Runtime.InteropServices;
using System.Text.Json;
using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.GGUF;
using SpawnDev.ILGPU.ML.Kernels;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.ML.Demo.Shared.UnitTests;

public abstract partial class MLTestBase
{
    /// <summary>
    /// The GGUF weight types on the kernels of FusedDequantMatMul.IQ.cs (IQ1 to IQ4_XS, Q2_K, Q3_K, Q5_1, the ternary types, Q1_0, Q2_0, NVFP4) on the host, bit for bit what gguf-py decodes random blocks to (test-models/iq_reference.json, tools/gen_iq_tables.py; block scales also negative and subnormal): a whole
    /// tensor, one row and several rows, from memory and from a stream. The experts of Qwen4-35B-A3B UD-Q2_K_XL are nearly all of these types.
    /// </summary>
    [TestMethod]
    public async Task GGUF_IQTypes_DecodeAsGgufPy() => await RunPureTest(async () =>
    {
        var http = GetHttpClient() ?? throw new UnsupportedTestException("HttpClient not available"); var expected = JsonDocument.Parse(await http.GetStringAsync("test-models/iq_reference.json")).RootElement;
        const int K = 512, N = 3, Start = 32; if (expected.EnumerateObject().Count() != QuadTypes.Length) throw new Exception("the reference values and the types are not the same"); var rows = new[] { 2, 0, 2, 1 }; var wrong = new List<string>();   // the data does not start at 0
        foreach (var type in QuadTypes)
        {
            var entry = expected.GetProperty(type.ToString()); var blocks = entry.GetProperty("blocks").GetBytesFromBase64(); var bytes = new byte[Start].Concat(blocks).ToArray();
            var want = MemoryMarshal.Cast<byte, int>(entry.GetProperty("values").GetBytesFromBase64()).ToArray();
            if (want.Length != K * N || GGMLTypes.TypeSize(type, K * N) != blocks.Length) throw new Exception($"{type}: {want.Length} values from {blocks.Length} bytes, the library counts {GGMLTypes.TypeSize(type, K * N)} bytes");
            var tensor = new GGUFTensorInfo { Name = "t", Dimensions = new long[] { K, N }, Type = type, DataOffset = 0 };
            void Same(string what, ReadOnlySpan<int> right, float[]? got)
            {
                var bits = MemoryMarshal.Cast<float, int>(got); int differ = bits.Length == right.Length ? 0 : int.MaxValue, first = -1;
                for (int i = 0; differ < int.MaxValue && i < bits.Length; i++) if (bits[i] != right[i] && differ++ == 0) first = i;
                if (differ > 0) wrong.Add(first < 0 ? $"{type} {what}: {bits.Length} values instead of {right.Length}" : $"{type} {what}: {differ} of {right.Length} differ, value {first} is {got![first]:R}, wanted {BitConverter.Int32BitsToSingle(right[first]):R}");
            }
            foreach (bool stream in new[] { false, true })
            {
                var model = stream ? new GGUFModel { SourceStream = new MemoryStream(bytes), DataStartOffset = Start, Tensors = new[] { tensor } } : new GGUFModel { RawData = bytes, DataStartOffset = Start, Tensors = new[] { tensor } };
                string from = stream ? "from a stream" : "from memory";
                Same($"whole, {from}", want, model.GetTensorFloat32(tensor)); Same($"row 2, {from}", want.AsSpan(2 * K, K), model.GetTensorRowFloat32(tensor, 2));
                var several = await model.GetTensorRowsFloat32Async(tensor, rows); Same($"rows, {from}", rows.SelectMany(r => want.AsSpan(r * K, K).ToArray()).ToArray(), several);
            }
        }
        if (wrong.Count > 0) throw new Exception(string.Join("; ", wrong));
    });

    /// <summary>
    /// [M, K] times a matrix of each of these types on every route of FusedDequantMatMul.IQ.cs: a few rows, tiles, a thread an output (WebGL: partial sums for rows over 1,024 weights), with the code book read from its
    /// buffer and from the group's shared memory. Rows of 3 blocks: with 98 or 110 bytes a block every second row and block begins in the middle of a word. The matrix lies inside other bytes and behind the outputs nothing may
    /// be written. The error is measured against the sum of |terms|.
    /// </summary>
    [TestMethod(Timeout = 600000)]
    public Task FusedDequantMatMul_IQTypes_EveryRoute_MatchesReference() => QuadProducts(QuadTypes[..5]);
    /// <summary>The same for the next six types.</summary>
    [TestMethod(Timeout = 600000)]
    public Task FusedDequantMatMul_IQTypes_EveryRoute_MatchesReference_2() => QuadProducts(QuadTypes[5..11]);
    /// <summary>The same for the last six types.</summary>
    [TestMethod(Timeout = 600000)]
    public Task FusedDequantMatMul_IQTypes_EveryRoute_MatchesReference_3() => QuadProducts(QuadTypes[11..]);
    /// <summary>The types in blocks of 32 weights on the same kernels (<see cref="FusedDequantMatMul.PartsOf32"/>; their experts always take them). With 17 bytes a block (MXFP4) rows and blocks begin at any byte of a word.</summary>
    [TestMethod(Timeout = 600000)]
    public async Task FusedDequantMatMul_BlocksOf32_InParts_MatchReference()
    {
        var was = FusedDequantMatMul.PartsOf32; FusedDequantMatMul.PartsOf32 = true;
        try { await QuadProducts(new[] { GGMLType.Q4_0, GGMLType.Q4_1, GGMLType.Q5_0, GGMLType.IQ4_NL, GGMLType.MXFP4 }, parts: true); } finally { FusedDequantMatMul.PartsOf32 = was; }
    }
    private Task QuadProducts(GGMLType[] types, bool parts = false) => RunTest(async accelerator =>
    {
        if (parts && accelerator.AcceleratorType is AcceleratorType.WebGL or AcceleratorType.Wasm) throw new UnsupportedTestException("no groups here: these types have other kernels");
        using var _simt = PinSimtGemm();     // the exact kernels: Gemm_WrittenOut_EveryType_MatchesFloat64 has the ones on the tensor cores
        using var _old = PinOldTiles();      // Gemm_PromptTiles_HaveTheBitsOfTheTiledKernel has the newer tiles
        bool cpu = accelerator.AcceleratorType == AcceleratorType.CPU, shared = accelerator.AcceleratorType is not (AcceleratorType.WebGL or AcceleratorType.Wasm);
        var was = FusedDequantMatMul.IQTableShared; double worst = 0; int runs = 0; const int Tail = 8, Offset = 768;
        try
        {
            foreach (var type in types)
                foreach (var (K, N) in parts ? new[] { (416, cpu ? 20 : 68), (32, 12) } : cpu ? new[] { (768, 20), (256, 7) } : new[] { (768, 68), (2048, 12), (256, 7) })
                {
                    var rng = new Random(4100 + (int)type + K); int rowBytes = RowBytes(type, K); var matrix = MakeBlocks(type, N * K, rng);
                    var around = new byte[Offset + (matrix.Length + 3) / 4 * 4 + 256]; rng.NextBytes(around); matrix.CopyTo(around, Offset);
                    var weights = ReferenceDequant(type, matrix, N * K); using var weightBuf = AllocatePadded(accelerator, around);
                    foreach (int M in cpu ? new[] { 1, 9 } : new[] { 1, 5, 70 })
                    {
                        // the inputs once at a multiple of 16 bytes and once not: the few-rows kernel reads them four at a time
                        foreach (int shift in M == 5 && !parts ? new[] { 0, 1 } : new[] { 0 })
                        {
                            const int Before = 64; var input = RandomFloats(M * K, seed: 4200 + M); using var inputBuf = accelerator.Allocate1D(new float[Before].Concat(new float[shift]).Concat(input).Concat(new float[4]).ToArray());
                            var want = new double[M * N]; var scale = new double[M * N];
                            for (int m = 0; m < M; m++) for (int n = 0; n < N; n++) for (int k = 0; k < K; k++) { double v = (double)input[m * K + k] * weights[n * K + k]; want[m * N + n] += v; scale[m * N + n] += Math.Abs(v); }
                            foreach (bool inGroup in shared && type is GGMLType.IQ3_XXS or GGMLType.IQ3_S && M <= 8 && shift == 0 ? new[] { false, true } : new[] { false })
                            {
                                FusedDequantMatMul.IQTableShared = inGroup; using var fused = new FusedDequantMatMul(accelerator);
                                using var outBuf = accelerator.Allocate1D(Enumerable.Repeat(-7f, M * N + Tail).ToArray());
                                fused.Forward(inputBuf.View.SubView(Before + shift, M * K), weightBuf.View.SubView(Offset, (matrix.Length + 3) / 4 * 4), outBuf.View.SubView(0, M * N), M, K, N, type);
                                await accelerator.SynchronizeAsync(); var got = await outBuf.CopyToHostAsync<float>(0, M * N + Tail);
                                string route = !shared ? K > FusedDequantMatMul.WebGLSerialKMax && accelerator.AcceleratorType == AcceleratorType.WebGL ? "webgl-chunked" : "iq-each"
                                    : M <= 8 && N % 4 == 0 && shift == 0 ? "iq-rows" : M > 1 && accelerator.MaxGroupSize.X >= 256 ? "iq-tiled" : "iq-each";
                                string what = $"{type}, {M} x {K} -> {N}, shift {shift}, code book in {(inGroup ? "the group" : "a buffer")}";
                                if (fused.LastGemmKernel != route) throw new Exception($"{what}: ran {fused.LastGemmKernel}, expected {route}");
                                for (int i = 0; i < M * N; i++)
                                {
                                    double err = Math.Abs(got[i] - want[i]) / scale[i]; worst = Math.Max(worst, err);
                                    if (!(err <= 1e-6)) throw new Exception($"{what} ({route}): row {i / N}, output {i % N} is {got[i]:G7}, the reference gives {want[i]:G7} ({err:E2} of the sum of |terms|)");
                                }
                                for (int i = M * N; i < got.Length; i++) if (got[i] != -7f) throw new Exception($"{what} ({route}): wrote behind its outputs");
                                runs++;
                            }
                        }
                    }
                }
        }
        finally { FusedDequantMatMul.IQTableShared = was; }
        Console.WriteLine($"[IQProducts] {accelerator.AcceleratorType}: {runs} products, worst {worst:E1} of the sum of |terms|");
    });

    /// <summary>Rows of a table of each of these types gathered on the device equal the host decoder's bit for bit, for repeated, negative and missing rows (zeros) too; and all 16 levels of IQ4_XS come out of its polynomial exactly.</summary>
    [TestMethod(Timeout = 120000)]
    public Task FusedDequantGather_IQTypes_EqualTheHostDecoder() => RunTest(async accelerator =>
    {
        for (int i = 0; i < 16; i++) if (FusedDequantMatMul.Level(i) != FusedDequantMatMul.IQ4NLValue(i)) throw new Exception($"level {i} is {FusedDequantMatMul.Level(i)}, ggml's table has {FusedDequantMatMul.IQ4NLValue(i)}");
        const int K = 768, Rows = 5; var wanted = new[] { 4, 0, 3, 3, -1, 5, 1, 2 }; using var gather = new FusedDequantGather(accelerator); using var indices = accelerator.Allocate1D(wanted.Select(r => (float)r).ToArray());
        foreach (var type in QuadTypes)
        {
            var table = MakeBlocks(type, Rows * K, new Random(4300 + (int)type)); var values = ReferenceDequant(type, table, Rows * K);
            using var tableBuf = AllocatePadded(accelerator, table); using var outBuf = accelerator.Allocate1D<float>(wanted.Length * K);
            gather.GatherAxis0(tableBuf.View, indices.View, outBuf.View, wanted.Length, K, Rows, type);
            await accelerator.SynchronizeAsync(); var got = await outBuf.CopyToHostAsync<float>(0, wanted.Length * K);
            for (int i = 0; i < got.Length; i++)
            {
                int row = wanted[i / K] < 0 ? wanted[i / K] + Rows : wanted[i / K]; float want = row < Rows ? values[row * K + i % K] : 0f;
                if (got[i] != want) throw new Exception($"{type}: row {wanted[i / K]}, value {i % K} is {got[i]:R}, the host decoder gives {want:R}");
            }
        }
    });
}
