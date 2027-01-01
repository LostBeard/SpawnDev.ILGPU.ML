using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.GGUF;

namespace SpawnDev.ILGPU.ML.Kernels;

using FV = ArrayView1D<float, Stride1D.Dense>;
using W16V = ArrayView<W16>;
using FewKernel = Action<KernelConfig, ArrayView<W16>, ArrayView1D<float, Stride1D.Dense>, ArrayView<uint>, ArrayView1D<float, Stride1D.Dense>, ArrayView<W16>, ArrayView1D<float, Stride1D.Dense>, int, int, int, int>;
using FewOfTwo = Action<KernelConfig, ArrayView<W16>, ArrayView1D<float, Stride1D.Dense>, ArrayView<uint>, ArrayView1D<float, Stride1D.Dense>, ArrayView<W16>, ArrayView<W16>, ArrayView1D<float, Stride1D.Dense>, int, int, int, int>;

// The products of 9 to 32 rows over Q4_K and Q6_K, over Q4_K up to 64, on kernels that read every weight once (MmaFew). The rows are rounded as for S8Q4KRows, by the same kernels.
public partial class FusedDequantMatMul
{
    /// <summary>A/B: true for all it can take, false for none, null: where it is faster (env GGUF_FEW=1 / 0).</summary>
    internal static bool? Few = Environment.GetEnvironmentVariable("GGUF_FEW") switch { "1" => true, "0" => false, _ => null };
    private readonly Dictionary<(GGMLType Type, int Rows), FewKernel> _few = new();
    private readonly Dictionary<int, FewOfTwo> _fewOfTwo = new();
    private readonly Dictionary<GateKind, Action<Index1D, FV, FV, int>> _fewGate = new();
    private MemoryBuffer1D<uint, Stride1D.Dense>? _fewBoth;

    private static int FewRowsOf(int M) => M <= 16 ? 16 : M <= 24 ? 24 : M <= 32 ? 32 : M <= 48 ? 48 : 64;
    /// <summary>
    /// What it can take and, unless <see cref="Few"/> says so, where it is faster. MEASURED 2027-01-01 (RTX 4070, Benchmark_ShortPromptsFromMemory, us a product with its rounding, the best way before / this; 16, 24 and 32 rows): Q4_K 3072 -> 2 x 8192 gated 87 / 77, 96 / 77, 96 / 77; 4096 -> 2 x 14336 177 / 164, 193 / 176, 198 / 185;
    /// 8192 -> 3072 53 / 43, 59 / 44, 59 / 50; 3072 -> 3072 27 / 21, 32 / 22, 32 / 23; Q6_K 8192 -> 3072 69 / 57, 72 / 59, 72 / 67; 14336 -> 4096 150 / 131, 158 / 134, 158 / 138; 2048 -> 3072 23 / 20, 27 / 21, 28 / 23. Level from 3 to 5 million weights (2560 -> 2048 16 / 18, 21 / 21, 21 / 21), slower below.
    /// 33 to 64 rows, Q4_K only, 48 and 64 rows: 3072 -> 2 x 8192 gated 113 / 96, 125 / 101; 4096 -> 2 x 14336 218 / 206, 236 / 231; 8192 -> 3072 68 / 60, 76 / 69; 3072 -> 3072 38 / 27, 44 / 30; 14336 -> 4096 126 / 146, 142 / 124; 3072 -> 1024 26 / 19, 29 / 23.
    /// </summary>
    internal static bool FewServes(GGMLType type, int M, int K, int N) => Few != false && ProductGroups == null && M > RowsMax && M <= (type == GGMLType.Q6_K ? 32 : 64) && K % (type == GGMLType.Q6_K ? 256 : 256 * MmaFew.UnitsOf(FewRowsOf(M))) == 0
        && (Few == true || (long)K * N >= (M > 32 ? 3_000_000 : 6_000_000) && (K <= 10240 || M is <= 32 or > 48));

    private void FewProduct(GGMLType type, W16V a, FV steps, ArrayView<uint> sums, FV scale, W16V weight, W16V up, FV output, int M, int K, int N, GateKind gate)
    {
        bool six = type == GGMLType.Q6_K; int rows = FewRowsOf(M), split = MmaFew.SplitOf(rows), parts = split > 1 ? 1 : FewParts(six, rows, K), columns = (N + 15) / 16;
        var config = new KernelConfig(gate == GateKind.None ? columns : 2 * columns, 32 * split * parts, SharedMemoryConfig.RequestDynamic<float>(parts * (six ? MmaFew.SharedOfQ6K : MmaFew.SharedOf(rows))));
        if (gate == GateKind.None)
        {
            if (!_few.TryGetValue((type, rows), out var kernel)) _few[(type, rows)] = kernel = _accelerator.LoadStreamKernel<W16V, FV, ArrayView<uint>, FV, W16V, FV, int, int, int, int>((six, rows) switch { (true, 16) => MmaFew.Q6KRows16, (true, 24) => MmaFew.Q6KRows24, (true, _) => MmaFew.Q6KRows32, (_, 16) => MmaFew.Q4KRows16, (_, 24) => MmaFew.Q4KRows24, (_, 32) => MmaFew.Q4KRows32, (_, 48) => MmaFew.Q4KRows48, _ => MmaFew.Q4KRows64 });
            kernel(config, a, steps, sums, scale, weight, output, M, K, N, parts); return;
        }
        // both products in one launch, then their product
        int n = M * N; var both = GrowScratch(ref _fewBoth, 2 * n).View.SubView(0, 2 * n).Cast<uint, float>();
        if (!_fewOfTwo.TryGetValue(rows, out var two)) _fewOfTwo[rows] = two = _accelerator.LoadStreamKernel<W16V, FV, ArrayView<uint>, FV, W16V, W16V, FV, int, int, int, int>(rows switch { 16 => MmaFew.Q4KRows16OfTwo, 24 => MmaFew.Q4KRows24OfTwo, 32 => MmaFew.Q4KRows32OfTwo, 48 => MmaFew.Q4KRows48OfTwo, _ => MmaFew.Q4KRows64OfTwo });
        two(config, a, steps, sums, scale, weight, up, both, M, K, N, parts);
        if (!_fewGate.TryGetValue(gate, out var times)) _fewGate[gate] = times = gate switch { GateKind.Silu => FewGateOf<Gates.Silu>(), GateKind.GeluTanh => FewGateOf<Gates.GeluTanh>(), _ => FewGateOf<Gates.Gelu>() };
        times(n, both, output, n);
    }

    private Action<Index1D, FV, FV, int> FewGateOf<TG>() where TG : unmanaged, IGate => _accelerator.LoadAutoGroupedStreamKernel<Index1D, FV, FV, int>(FewGateImpl<TG>);
    private static void FewGateImpl<TG>(Index1D i, FV both, FV output, int n) where TG : unmanaged, IGate => output[i] = default(TG).Of(both[i], both[i + n]);

    // warps that share K
    private static int FewParts(bool six, int rows, int K) => FewPartsAsked is { } asked ? Math.Min(asked, K >> 9) : !six ? rows == 24 && K > 4096 ? 2 : 1 : rows <= 24 ? 2 : K <= 10240 ? 1 : 4;
    internal static int? FewPartsAsked = int.TryParse(Environment.GetEnvironmentVariable("GGUF_FEW_PARTS"), out int fewParts) ? fewParts : null;
}
