using ILGPU;
using ILGPU.Runtime;
using ILGPU.Runtime.Cuda;
using SpawnDev.ILGPU.ML.GGUF;
using F4 = SpawnDev.ILGPU.ML.Kernels.Vec4LoadMatMul.F4;
using U4 = SpawnDev.ILGPU.ML.Trellis2.U4;

namespace SpawnDev.ILGPU.ML.Kernels;

using FV = ArrayView1D<float, Stride1D.Dense>;
using IV = ArrayView1D<int, Stride1D.Dense>;

// Prompts on the tensor cores for the weights no packed kernel reads: written out as fp16 first, then the 16-bit product, as Q8_0 has it. That is every type with a decoder for four weights (IIQ: Q5_0, Q4_1, Q2_K, Q3_K, the IQ types ...),
// Q5_K, and Q8_0 and Q4_0 in rows that are no multiple of 256 values. Small models have such widths (SmolLM2 960, Qwen2.5 0.5B 896, Gemma 3 1B 1152, 270M 640), and since a K-quant needs 256 their files take Q8_0, Q5_0 and Q4_0 there.
// Before, all of these ran on the ordinary cores: SmolLM2 360M read 1,900 to 2,500 tokens a second on an RTX 2060 where llama.cpp reads 11,000 to 16,700 (Lore, 2026-12-29).
public partial class FusedDequantMatMul
{
    /// <summary>A/B: false leaves prompts over these weights on the ordinary cores (env GGUF_WRITTEN_OUT=0).</summary>
    public static bool EnableWrittenOutAll = Environment.GetEnvironmentVariable("GGUF_WRITTEN_OUT") != "0";

    private readonly Dictionary<GGMLType, Action<Index1D, IV, IV, ArrayView<uint>, int>> _asF16 = new();

    private bool TryWrittenOut(FV input, ArrayView1D<byte, Stride1D.Dense> weight, FV output, int M, int K, int N, GGMLType type)
    {
        if (!EnableWrittenOutAll || !EnableMmaGemm || !EnableMmaScratch || ForceTiledGemm || ForceGenericRows || M <= RowsMax || (long)N * K * 2 > MmaScratchMaxWeightBytes || (long)M * K > int.MaxValue) return false;
        if (type != GGMLType.Q5_K && !HasParts(type) || K % Math.Max(32, BlockElements(type)) != 0 || type is GGMLType.Q8_0 or GGMLType.Q4_0 && K % 256 == 0 || type == GGMLType.Q8_0 && !EnableMmaQ8 || type == GGMLType.Q4_0 && !EnableMmaQ4_0) return false;
        bool sm80 = CudaCaps.TensorCores(_accelerator), turing = !sm80 || ForceSm75Mma; if (!sm80 && !CudaCaps.TuringTensorCores(_accelerator) || (((IContiguousArrayView)weight.BaseView).IndexInBytes & 3) != 0) return false;
        long wWords = (long)N * K / 2; var w16 = GrowScratch(ref _scratchW16, wWords);
        if (!_asF16.TryGetValue(type, out var write)) _asF16[type] = write = _accelerator.LoadAutoGroupedStreamKernel(type == GGMLType.Q5_K ? Q5KAsF16Impl : MethodsOf(type).AsF16);
        write((int)(wWords / 2), weight.Cast<byte, int>(), type == GGMLType.Q5_K ? IQTable(GGMLType.IQ4_XS) : IQTable(type), w16.View.BaseView, K);
        LastGemmKernel = $"mma-{type.ToString().ToLowerInvariant()}{(turing ? "-sm75" : "")}-written{F16Product(input, w16, output, M, K, N, turing)}"; return true;
    }

    // output [M, N] = input [M, K], rounded to fp16, times w [N, K], fp16, two values a word; K a multiple of 32. Returns which kernels ran, for LastGemmKernel.
    private string F16Product(FV input, MemoryBuffer1D<uint, Stride1D.Dense> w16, FV output, int M, int K, int N, bool turing)
    {
        if (HalfSums != 0) { HalfSumProduct(input, w16, output, M, K, N, turing); return HalfSums == 2 ? "-half2" : "-half"; }
        long aWords = (long)M * K / 2; var a16 = GrowScratch(ref _scratchA16, aWords);
        var scale = PackRows(input, a16.View.BaseView, M, K); string ran = F16ProductOf(a16, w16, output, M, K, N, turing); ScaleBack(output, scale, M, N); return ran;
    }

    private string F16ProductOf(MemoryBuffer1D<uint, Stride1D.Dense> a16, MemoryBuffer1D<uint, Stride1D.Dense> w16, FV output, int M, int K, int N, bool turing)
    {
        _scratchOnes ??= _accelerator.Allocate1D(new[] { 1f, 1f }); bool v5 = turing ? EnableMmaSm75V5 : EnableMmaV5;
        var a = a16.View.SubView(0, (long)M * K / 2).Cast<uint, U4>(); var w = w16.View.SubView(0, (long)N * K / 2).Cast<uint, U4>();
        if (turing && v5 && UseSm75V7(K))
        {
            (_f16Sm75V7 ??= Load(Trellis2.MmaGemm.KernelF16Sm75PackedV7))(new KernelConfig(V7Tiles(M, N), Trellis2.MmaGemm.V7Threads), a, w, _scratchOnes.View, output, M, K, N); return "-v7";
        }
        var gemm = turing ? v5 ? EnableMmaSm75V6 ? _f16Sm75V5V6 ??= Load(Trellis2.MmaGemm.KernelF16Sm75PackedV6) : _f16Sm75V5 ??= Load(Trellis2.MmaGemm.KernelF16Sm75PackedV5) : _f16Sm75V2 ??= Load(Trellis2.MmaGemm.KernelF16Sm75PackedV2)
            : v5 ? EnableMmaV6 ? _f16V6 ??= Load(Trellis2.MmaGemm.KernelF16PackedV6) : _f16V5 ??= Load(Trellis2.MmaGemm.KernelF16PackedV5) : _f16V4 ??= Load(Trellis2.MmaGemm.KernelF16PackedV4);
        int tiles = (M + Trellis2.MmaGemm.BM - 1) / Trellis2.MmaGemm.BM * ((N + Trellis2.MmaGemm.BN - 1) / Trellis2.MmaGemm.BN);
        gemm(new KernelConfig(tiles, v5 ? Trellis2.MmaGemm.V5Threads : Trellis2.MmaGemm.Threads), a, w, _scratchOnes.View, output, M, K, N); return v5 ? !turing && EnableMmaV6 ? "-v6" : "-v5" : "";

        Action<KernelConfig, ArrayView1D<U4, Stride1D.Dense>, ArrayView1D<U4, Stride1D.Dense>, FV, FV, int, int, int> Load(Action<ArrayView1D<U4, Stride1D.Dense>, ArrayView1D<U4, Stride1D.Dense>, FV, FV, int, int, int> kernel) => _accelerator.LoadStreamKernel(kernel);
    }

    internal static uint Halves(float first, float second)
    {
        CudaAsm.Emit("{ .reg .b16 plo, phi; cvt.rn.f16.f32 plo, %1; cvt.rn.f16.f32 phi, %2; mov.b32 %0, {plo, phi}; }", out uint packed, first, second); return packed;
    }

    // four weights a thread
    private static void AsF16Impl<T>(Index1D i, IV w, IV table, ArrayView<uint> o, int K) where T : struct, IIQ
    {
        int quads = K >> 2, n = i / quads, q = i - n * quads; F4 v = T.Quad(w, table, n * T.RowBytes(K), q); long at = 2L * i; o[at] = Halves(v.A, v.B); o[at + 1] = Halves(v.C, v.D);
    }
    private static void Q5KAsF16Impl(Index1D i, IV w, IV table, ArrayView<uint> o, int K)
    {
        const int code = 11; int quads = K >> 2, n = i / quads, k = 4 * (i - n * quads), row = n * RowBytesOf(code, K); long at = 2L * i;
        o[at] = Halves(DecodeOf(code, w, row, k), DecodeOf(code, w, row, k + 1)); o[at + 1] = Halves(DecodeOf(code, w, row, k + 2), DecodeOf(code, w, row, k + 3));
    }
}
