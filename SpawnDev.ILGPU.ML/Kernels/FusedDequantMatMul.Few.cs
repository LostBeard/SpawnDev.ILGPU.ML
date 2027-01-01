using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.GGUF;

namespace SpawnDev.ILGPU.ML.Kernels;

using FV = ArrayView1D<float, Stride1D.Dense>;
using W16V = ArrayView<W16>;
using FewKernel = Action<KernelConfig, ArrayView<W16>, ArrayView1D<float, Stride1D.Dense>, ArrayView<uint>, ArrayView1D<float, Stride1D.Dense>, ArrayView<W16>, ArrayView1D<float, Stride1D.Dense>, int, int, int, int>;
using FewOfTwo = Action<KernelConfig, ArrayView<W16>, ArrayView1D<float, Stride1D.Dense>, ArrayView<uint>, ArrayView1D<float, Stride1D.Dense>, ArrayView<W16>, ArrayView<W16>, ArrayView1D<float, Stride1D.Dense>, int, int, int, int>;

// The products of 9 to 32 rows over Q4_K, Q4_0 and Q6_K, over the first two up to 64, on kernels that read every weight once (MmaFew). The rows are rounded as for S8Q4KRows, by the same kernels.
public partial class FusedDequantMatMul
{
    /// <summary>A/B: true for all it can take, false for none, null: where it is faster (env GGUF_FEW=1 / 0).</summary>
    internal static bool? Few = Environment.GetEnvironmentVariable("GGUF_FEW") switch { "1" => true, "0" => false, _ => null };
    private readonly Dictionary<(GGMLType Type, int Rows), FewKernel> _few = new();
    private readonly Dictionary<(GGMLType Type, int Rows), FewOfTwo> _fewOfTwo = new();
    private readonly Dictionary<GateKind, Action<Index1D, FV, FV, int>> _fewGate = new();
    private MemoryBuffer1D<uint, Stride1D.Dense>? _fewBoth;

    private static int FewRowsOf(int M) => M <= 16 ? 16 : M <= 24 ? 24 : M <= 32 ? 32 : M <= 48 ? 48 : 64;
    /// <summary>
    /// What it can take and, unless <see cref="Few"/> says so, where it is faster. MEASURED 2027-01-01 (RTX 4070, Benchmark_ShortPromptsFromMemory, us a product with its rounding, the best way before / this; 16, 24 and 32 rows): Q4_K 3072 -> 2 x 8192 gated 87 / 77, 96 / 77, 96 / 77; 4096 -> 2 x 14336 177 / 164, 193 / 176, 198 / 185;
    /// 8192 -> 3072 53 / 43, 59 / 44, 59 / 50; 3072 -> 3072 27 / 21, 32 / 22, 32 / 23; Q6_K 8192 -> 3072 69 / 57, 72 / 59, 72 / 67; 14336 -> 4096 150 / 131, 158 / 134, 158 / 138; 2048 -> 3072 23 / 20, 27 / 21, 28 / 23. Level from 3 to 5 million weights (2560 -> 2048 16 / 18, 21 / 21, 21 / 21), slower below.
    /// 33 to 64 rows, Q4_K only, 48 and 64 rows: 3072 -> 2 x 8192 gated 113 / 96, 125 / 101; 4096 -> 2 x 14336 218 / 206, 236 / 231; 8192 -> 3072 68 / 60, 76 / 69; 3072 -> 3072 38 / 27, 44 / 30; 14336 -> 4096 126 / 146, 142 / 124; 3072 -> 1024 26 / 19, 29 / 23.
    /// Q4_0, whose way before was fp16 inputs in tiles, 16, 24, 32, 48 and 64 rows: 1536 -> 2 x 12288 gated 138 / 61, 138 / 60, 139 / 62, 179 / 104, 188 / 83; 12288 -> 1536 85 / 42, 85 / 40, 85 / 62, 116 / 86, 118 / 81; 1536 -> 2048 22 / 16, 23 / 17, 24 / 16, 29 / 20, 29 / 20; 1536 -> 1024 15 / 14, -, 16 / 15, 23 / 17, 24 / 19; slower below (1536 -> 512 13 / 14, -, 15 / 17, 15 / 15, 15 / 17).
    /// </summary>
    internal static bool FewServes(GGMLType type, int M, int K, int N) => Few != false && ProductGroups == null && M > RowsMax && M <= (type == GGMLType.Q6_K ? 32 : 64) && K % (type == GGMLType.Q6_K ? 256 : 256 * MmaFew.UnitsOf(FewRowsOf(M))) == 0
        && (Few == true || (type == GGMLType.Q4_0 ? (long)K * N >= (M > 32 ? 1_500_000 : 2_000_000) : (long)K * N >= (M > 32 ? 3_000_000 : 6_000_000) && (K <= 10240 || M is <= 32 or > 48)));

    private void FewProduct(GGMLType type, W16V a, FV steps, ArrayView<uint> sums, FV scale, W16V weight, W16V up, FV output, int M, int K, int N, GateKind gate)
    {
        bool six = type == GGMLType.Q6_K; int rows = FewRowsOf(M), split = MmaFew.SplitOf(rows), parts = split > 1 ? 1 : FewParts(six, rows, K), columns = (N + 15) / 16;
        var config = new KernelConfig(gate == GateKind.None ? columns : 2 * columns, 32 * split * parts, SharedMemoryConfig.RequestDynamic<float>(parts * (six ? MmaFew.SharedOfQ6K : MmaFew.SharedOf(rows))));
        if (gate == GateKind.None)
        {
            if (!_few.TryGetValue((type, rows), out var kernel)) _few[(type, rows)] = kernel = _accelerator.LoadStreamKernel<W16V, FV, ArrayView<uint>, FV, W16V, FV, int, int, int, int>((six, rows) switch { (true, 16) => MmaFew.Q6KRows16, (true, 24) => MmaFew.Q6KRows24, (true, _) => MmaFew.Q6KRows32, (_, _) when type == GGMLType.Q4_0 => rows switch { 16 => MmaFew.Q40Rows16, 24 => MmaFew.Q40Rows24, 32 => MmaFew.Q40Rows32, 48 => MmaFew.Q40Rows48, _ => MmaFew.Q40Rows64 }, (_, 16) => MmaFew.Q4KRows16, (_, 24) => MmaFew.Q4KRows24, (_, 32) => MmaFew.Q4KRows32, (_, 48) => MmaFew.Q4KRows48, _ => MmaFew.Q4KRows64 });
            kernel(config, a, steps, sums, scale, weight, output, M, K, N, parts); return;
        }
        // both products in one launch, then their product
        int n = M * N; var both = GrowScratch(ref _fewBoth, 2 * n).View.SubView(0, 2 * n).Cast<uint, float>();
        if (!_fewOfTwo.TryGetValue((type, rows), out var two)) _fewOfTwo[(type, rows)] = two = _accelerator.LoadStreamKernel<W16V, FV, ArrayView<uint>, FV, W16V, W16V, FV, int, int, int, int>(type == GGMLType.Q4_0 ? rows switch { 16 => MmaFew.Q40Rows16OfTwo, 24 => MmaFew.Q40Rows24OfTwo, 32 => MmaFew.Q40Rows32OfTwo, 48 => MmaFew.Q40Rows48OfTwo, _ => MmaFew.Q40Rows64OfTwo } : rows switch { 16 => MmaFew.Q4KRows16OfTwo, 24 => MmaFew.Q4KRows24OfTwo, 32 => MmaFew.Q4KRows32OfTwo, 48 => MmaFew.Q4KRows48OfTwo, _ => MmaFew.Q4KRows64OfTwo });
        two(config, a, steps, sums, scale, weight, up, both, M, K, N, parts);
        if (!_fewGate.TryGetValue(gate, out var times)) _fewGate[gate] = times = gate switch { GateKind.Silu => FewGateOf<Gates.Silu>(), GateKind.GeluTanh => FewGateOf<Gates.GeluTanh>(), _ => FewGateOf<Gates.Gelu>() };
        times(n, both, output, n);
    }

    private Action<Index1D, FV, FV, int> FewGateOf<TG>() where TG : unmanaged, IGate => _accelerator.LoadAutoGroupedStreamKernel<Index1D, FV, FV, int>(FewGateImpl<TG>);
    private static void FewGateImpl<TG>(Index1D i, FV both, FV output, int n) where TG : unmanaged, IGate => output[i] = default(TG).Of(both[i], both[i + n]);

    /// <summary>9 to 64 rows over Q4_0, rounded to 8 bits as llama.cpp rounds them, where <see cref="Rounding"/> allows it and <see cref="FewServes"/> says so; with up and a gate both products and the activation. False, and nothing launched, elsewhere.</summary>
    private bool TryFewOfQ40(FV input, ArrayView1D<byte, Stride1D.Dense> weight, FV output, int M, int K, int N, GGMLType type, ArrayView1D<byte, Stride1D.Dense> up = default, GateKind gate = GateKind.None, bool rest = false)
    {
        if (type != GGMLType.Q4_0 || Rounding != ProductRounding.LikeLlamaCpp || K > Rows8MostK || !FewServes(type, rest ? Math.Max(M, RowsMax + 1) : M, K, N) || !CudaCaps.TensorCores(_accelerator) || !CanShuffle32 || (((IContiguousArrayView)weight.BaseView).IndexInBytes & 15) != 0 || gate != GateKind.None && (((IContiguousArrayView)up.BaseView).IndexInBytes & 15) != 0) return false;
        if (Few != true && !(Rows8Of8 == null && EnableMmaGemm && !ForceSm75Mma && Act16 == null && Packed16 == null && Packed16SmallTiles == null && MmaScratchMinRows == null && HalfSums == 0 && !Rows16Half && !(Int8ActGemv && Int8ActGemm))) return false;
        RoundRows(input, M, K, 64, FewRowsOf(M), 0, out var qs, out var ds, out var z, out var scale);      // the order of the rows for weights that are not paired
        FewProduct(type, qs.BaseView.Cast<W16>(), ds, z, scale, weight.BaseView.Cast<W16>(), gate == GateKind.None ? default : up.BaseView.Cast<W16>(), output, M, K, N, gate); LastGemmKernel = $"mma-s8-q40-rows-few{FewRowsOf(M)}" + (gate != GateKind.None ? "-gated" : ""); return true;
    }

    /// <summary>More rows than that, where some lie behind the last whole tile (<see cref="RestApart"/>): those go here, in a launch of their own, and the whole tiles as they would without them. False, and nothing that counts launched, elsewhere.
    /// MEASURED 2027-01-01 (RTX 4070, Gemma 4 E2B Q4_0, whole prompts, tokens a second, together / apart): 70 tokens 5,764 / 6,323, 90 7,445 / 7,990, 110 and 128 level; 140 8,996 / 10,945, 180 11,151 / 13,277, 192 11,676 / 14,163, 264 13,034 / 14,144, 310 14,954 / 15,867, 400 19,416 / 19,770, 520 23,331 / 23,645.</summary>
    private bool TryRestOfQ40(FV input, ArrayView1D<byte, Stride1D.Dense> weight, FV output, int M, int K, int N, GGMLType type, ArrayView1D<byte, Stride1D.Dense> up = default, GateKind gate = GateKind.None)
    {
        if (type != GGMLType.Q4_0 || M <= 64 || RestApart == false) return false; int whole = M <= 128 ? 64 : M / 128 * 128, rest = M - whole; if (rest == 0 || rest > (M <= 128 ? 32 : 64)) return false; long n = (long)whole * N;
        if (!TryFewOfQ40(input.SubView((long)whole * K, (long)rest * K), weight, output.SubView(n, (long)rest * N), rest, K, N, type, up, gate, rest: true)) return false; string? last = LastGemmKernel;
        if (gate == GateKind.None) Forward(input.SubView(0, (long)whole * K), weight, output.SubView(0, n), whole, K, N, type);
        else if (!ForwardGated(input.SubView(0, (long)whole * K), weight, up, type, output.SubView(0, n), whole, K, N, gate)) return false;
        LastGemmKernel += " + " + last; return true;
    }

    // warps that share K
    private static int FewParts(bool six, int rows, int K) => FewPartsAsked is { } asked ? Math.Min(asked, K >> 9) : !six ? rows == 24 && K > 4096 ? 2 : 1 : rows <= 24 ? 2 : K <= 10240 ? 1 : 4;
    internal static int? FewPartsAsked = int.TryParse(Environment.GetEnvironmentVariable("GGUF_FEW_PARTS"), out int fewParts) ? fewParts : null;
}
