using ILGPU;
using ILGPU.Runtime;
using System.Runtime.CompilerServices;
using SpawnDev.ILGPU.ML.GGUF;

namespace SpawnDev.ILGPU.ML.Kernels;

using FV = ArrayView1D<float, Stride1D.Dense>;

public partial class FusedDequantMatMul
{
    /// <summary>
    /// Prompts over Q6_K, Q8_0 and Q4_0 weights with 8-bit inputs on the tensor cores (CUDA sm_80+): the weights are written out as int8 with a scale for 32 of them, the product is <see cref="MmaS8Gemm.S8W8Rows"/>. Q8_0 and Q4_0 lose nothing by it. Q6_K has a scale for
    /// 16 weights: of two such groups the one with the larger scale keeps its values, the other one is rounded to a quarter of that one's step. True for all it can take, false for none, null: where it is faster. Env GGUF_ROWS8_OF8=1 / 0.
    /// </summary>
    internal static bool? Rows8Of8 = Environment.GetEnvironmentVariable("GGUF_ROWS8_OF8") switch { "1" => true, "0" => false, _ => null };
    private static bool Rows8Of8Wanted(GGMLType type, int M, int K, int N) => type is GGMLType.Q6_K or GGMLType.Q8_0 or GGMLType.Q8_0G or GGMLType.Q4_0 && K <= Rows8MostK && K % 256 == 0 && M > RowsMax && (Rows8Of8 ??
        (Rounding == ProductRounding.LikeLlamaCpp && Rows8Of8Faster(M, K, N) && EnableMmaGemm && !ForceSm75Mma && Act16 == null && Packed16 == null && Packed16SmallTiles == null && MmaScratchMinRows == null && HalfSums == 0 && !Rows16Half && !(Int8ActGemv && Int8ActGemm)));

    /// <summary>
    /// Where writing the weights out as int8 pays. MEASURED 2026-12-31 (RTX 4070, us a product with all of it, the exact way / this; 256, 384, 512 and 1,024 rows): Q6_K 9728 -> 2560 314 / 318, 481 / 406, 625 / 502, 1,289 / 878; 2560 -> 2560 95 / 79, 141 / 111,
    /// 189 / 127, 365 / 224; 2560 -> 1024 53 / 56, 69 / 69, 87 / 74, 164 / 127; Q8_0 2560 -> 9728 310 / 324, 498 / 384, 563 / 487, 1,112 / 780; Q4_0 the same 305 / 284, 470 / 341, 570 / 447, 1,090 / 743. At 128 rows the exact way is faster for most; at 256 a matrix of 4M to 8M weights by itself is faster this way, but no model read 256 tokens faster (E2B 15,180 -> 14,830 tokens a second), so the exact way stays there.
    /// </summary>
    internal static bool Rows8Of8Faster(int M, int K, int N) => M > 448 || M > 320 && (long)K * N >= 4_000_000;

    private Action<Index1D, ArrayView<ushort>, ArrayView<uint>, FV, int, int, int>? _writeInt8;
    private readonly Dictionary<(GateKind Gate, bool Small), Action<KernelConfig, ArrayView<W16>, FV, FV, ArrayView<uint>, FV, FV, FV, int, int, int, int>> _s8W8 = new();
    private MemoryBuffer1D<uint, Stride1D.Dense>? _w8B, _w8D;

    private bool TryRows8Of8(FV input, ArrayView1D<byte, Stride1D.Dense> weight, FV output, int M, int K, int N, GGMLType type, ArrayView1D<byte, Stride1D.Dense> up = default, GateKind gate = GateKind.None)
    {
        bool gated = gate != GateKind.None; if (gated && (N % 64 != 0 || (((IContiguousArrayView)up.BaseView).IndexInBytes & 1) != 0)) return false;
        if (!Rows8Of8Wanted(type, M, K, N) || !CudaCaps.TensorCores(_accelerator) || !CanShuffle32 || (M + 127L) * K > int.MaxValue / 2 || (N + 7L) * K * (gated ? 2 : 1) > int.MaxValue || (((IContiguousArrayView)weight.BaseView).IndexInBytes & 1) != 0) return false;
        bool small = M <= 64; int rows = small ? 64 : MmaS8Gemm.BM, down = (M + rows - 1) / rows, steps = K / MmaS8Gemm.BK, tiles = down * (gated ? N / 64 : (N + MmaS8Gemm.BN - 1) / MmaS8Gemm.BN), eights = (N + 7) / 8;
        long values = (long)down * rows * K, sums = (long)down * rows * ((K + 511) >> 9) * 8, one = eights * 2L * K, words = gated ? 2 * one : one;
        var qs = GrowScratch(ref _s8A, values / 4).View.SubView(0, values / 4); var ds = GrowScratch(ref _s8As, values / 32).View.SubView(0, values / 32).Cast<uint, float>(); var z = GrowScratch(ref _s8Az, sums).View.SubView(0, sums).BaseView;
        var scale = GrowScratch(ref _scratchRowScale, M).View.SubView(0, M).Cast<uint, float>();
        (_quantRows8 ??= _accelerator.LoadStreamKernel<FV, ArrayView<uint>, FV, ArrayView<uint>, FV, int, int, int>(QuantizeRows8Impl))(new KernelConfig(down * rows, 256), input.SubView(0, (long)M * K), qs.BaseView, ds, z, scale, M, K, 0);
        var b = GrowScratch(ref _w8B, words).View.SubView(0, words).BaseView; var d = GrowScratch(ref _w8D, words / 8).View.SubView(0, words / 8).Cast<uint, float>();
        _writeInt8 ??= _accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<ushort>, ArrayView<uint>, FV, int, int, int>(WriteInt8Impl); int kind = type switch { GGMLType.Q6_K => 6, GGMLType.Q8_0 => 8, GGMLType.Q8_0G => 9, _ => 4 };
        _writeInt8((int)(one / 2), weight.BaseView.Cast<ushort>(), b.SubView(0, one), d.SubView(0, one / 8), K, N, kind); if (gated) _writeInt8((int)(one / 2), up.BaseView.Cast<ushort>(), b.SubView(one, one), d.SubView(one / 8, one / 8), K, N, kind);
        int groups = EvenTiles ? SharedGroups(down, tiles / down, steps, _accelerator.NumMultiprocessors, small ? Tiles64OfRows8 : Tiles128OfRows8, InStep(M, K)) : tiles; bool shared = groups != tiles; var parts = PartsOf(shared, groups, rows);
        if (!_s8W8.TryGetValue((gate, small), out var kernel)) _s8W8[(gate, small)] = kernel = gate switch
        {
            GateKind.None => Rows8Of8Kernel(small ? MmaS8Gemm.S8W8RowsM64 : MmaS8Gemm.S8W8Rows), GateKind.Silu => Rows8Of8Gated<Gates.Silu>(small), GateKind.GeluTanh => Rows8Of8Gated<Gates.GeluTanh>(small), _ => Rows8Of8Gated<Gates.Gelu>(small),
        };
        kernel(new KernelConfig(groups, small ? MmaS8Gemm.Threads / 2 : MmaS8Gemm.Threads), qs.BaseView.Cast<W16>(), ds, scale, b, d, output, parts, M, K, N, groups);
        if (shared) JoinParts(parts, scale, output, M, N, steps, tiles, groups, rows, 8, gate);
        LastGemmKernel = $"mma-s8-w8-rows-{type}" + (small ? "-m64" : "") + (shared ? "-shared" : "") + (gated ? "-gated" : ""); return true;
    }

    private Action<KernelConfig, ArrayView<W16>, FV, FV, ArrayView<uint>, FV, FV, FV, int, int, int, int> Rows8Of8Kernel(Action<ArrayView<W16>, FV, FV, ArrayView<uint>, FV, FV, FV, int, int, int, int> kernel) => _accelerator.LoadStreamKernel(kernel);
    private Action<KernelConfig, ArrayView<W16>, FV, FV, ArrayView<uint>, FV, FV, FV, int, int, int, int> Rows8Of8Gated<TG>(bool small) where TG : unmanaged, IGate => Rows8Of8Kernel(small ? MmaS8Gemm.S8W8RowsM64SwiGLU<TG> : MmaS8Gemm.S8W8RowsSwiGLU<TG>);

    // A thread the eight weights that a lane of S8W8Rows holds: 8 columns x 32 values in 64 words, lane = column * 4 + t, its two words the values 4 t and 16 + 4 t onward. Columns behind the last: zeros.
    private static void WriteInt8Impl(Index1D index, ArrayView<ushort> w, ArrayView<uint> b, FV d, int K, int N, int kind)
    {
        int i = index, block = i >> 5, blocks = K >> 5, lane = i & 31, t = lane & 3, n = block / blocks * 8 + (lane >> 2), b32 = block % blocks;
        uint first = 0, next = 0; float scale = 0f;
        if (n < N)
        {
            if (kind == 6)
            {
                int run = b32 & 7, part = run & 3, sub = run >> 2; long from = ((long)n * (K >> 8) + (b32 >> 3)) * 105;      // 210 bytes: 128 of low bits, 64 of high bits, 16 scales, a half
                long low = from + sub * 32 + (part & 1) * 16 + t * 2, high = from + 64 + sub * 16 + t * 2;
                int both = w[from + 96 + run], s0 = (sbyte)(both & 0xFF), s1 = (sbyte)(both >> 8), big = Math.Abs(s0) >= Math.Abs(s1) ? s0 : s1; float by = big == 0 ? 0f : 4f / big; scale = HalfBits(w[from + 104]) * big * .25f;
                first = Quarters(w[low] | (uint)w[low + 1] << 16, w[high] | (uint)w[high + 1] << 16, part, by * s0); next = Quarters(w[low + 8] | (uint)w[low + 9] << 16, w[high + 8] | (uint)w[high + 9] << 16, part, by * s1);
            }
            else if (kind >= 8)      // 34 bytes, a half and 32 weights; grouped: 272, eight halves and then the weights of eight
            {
                long group = ((long)n * (K >> 8) + (b32 >> 3)) * 136, from = kind == 9 ? group + (b32 & 7) : ((long)n * blocks + b32) * 17, at = kind == 9 ? group + 8 + (b32 & 7) * 16 + t * 2 : from + 1 + t * 2; scale = HalfBits(w[from]); first = w[at] | (uint)w[at + 1] << 16; next = w[at + 8] | (uint)w[at + 9] << 16;
            }
            else
            {
                long from = ((long)n * blocks + b32) * 9, at = from + 1 + t * 2; scale = HalfBits(w[from]); uint both = w[at] | (uint)w[at + 1] << 16;
                first = LessEight(both & 0x0F0F0F0Fu); next = LessEight(both >> 4 & 0x0F0F0F0Fu);
            }
        }
        b[2L * i] = first; b[2L * i + 1] = next; if (t == 0) d[(long)block * 8 + (lane >> 2)] = scale;
    }

    // four values of Q6_K times by, to the nearest whole number. by = 4 x own scale / larger scale: a half is reached exactly or missed by 1 / 256 and more, so the small addition only sends the halves away from zero
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static uint Quarters(uint low, uint high, int part, float by)
    {
        uint values = (low >> (part >> 1) * 4 & 0x0F0F0F0Fu) | (high >> part * 2 & 0x03030303u) << 4;
        return Quarter(values, by) | Quarter(values >> 8, by) << 8 | Quarter(values >> 16, by) << 16 | Quarter(values >> 24, by) << 24;
    }
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static uint Quarter(uint value, float by) { float v = ((int)(value & 0xFF) - 32) * by; return (uint)IntrinsicMath.Min((int)(v + (v >= 0f ? .5001f : -.5001f)), 127) & 0xFF; }
    // four numbers from 0 to 15 in bytes, less 8 each: the top bit of a byte keeps the subtraction from its neighbour
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static uint LessEight(uint four) => ((four | 0x80808080u) - 0x08080808u) ^ 0x80808080u;
}
