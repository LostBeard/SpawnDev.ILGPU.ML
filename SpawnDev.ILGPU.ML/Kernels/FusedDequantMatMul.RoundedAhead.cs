using ILGPU;
using ILGPU.Algorithms;
using ILGPU.Algorithms.ScanReduceOperations;
using ILGPU.Runtime;
using ILGPU.Runtime.Cuda;
using SpawnDev.ILGPU.ML.GGUF;
using static SpawnDev.ILGPU.ML.Kernels.KernelBits;

namespace SpawnDev.ILGPU.ML.Kernels;

using FV = ArrayView1D<float, Stride1D.Dense>;

// A layer's norm and the rounding of what it wrote, which the product behind it begins with (Rows8Product), were two launches that go through the same rows one after the other. Here the norm rounds too, with the same bits
// (for the tiles of a prompt; the packed products of one token have the same in RoundedRows).
public partial class FusedDequantMatMul
{
    /// <summary>A/B and tests. Env GGUF_ROUND_AHEAD=0.</summary>
    internal static bool RoundAhead = Environment.GetEnvironmentVariable("GGUF_ROUND_AHEAD") != "0";
    /// <summary>More rows than these may go to <see cref="TryRows8Of8"/>, which wants them in another order.</summary>
    private const int RoundAheadMostRows = 320;
    /// <summary>Products that found their input rounded (tests).</summary>
    internal long RoundedAheadUsed { get; private set; }

    // buffers of their own: the others are written by every kernel that rounds
    private MemoryBuffer1D<uint, Stride1D.Dense>? _aheadA, _aheadAs, _aheadAz, _aheadScale;
    private (MemoryBuffer Buffer, long At, int M, int K, int Laid)? _ahead;      // whose rows lie in them; good for one product

    private static int TileOfRows8(int M, bool few) => few && M <= 16 ? 16 : few && M <= 32 ? 32 : few && M <= 48 ? 48 : M <= 64 ? 64 : MmaS8Gemm.BM;

    /// <summary>What is in the buffers belongs to an input that is written again.</summary>
    internal void ForgetRounded() => _ahead = null;

    /// <summary>sum = a + b and its norm, rounded for the product of these rows with a Q4_K matrix of <paramref name="N"/> columns that comes next. False, and nothing launched: that product does not take 8-bit inputs, or the norm has no such kernel.</summary>
    internal bool TryAddNormRounded(NormalizationKernels norm, FV a, FV b, FV sum, FV normed, FV weight, int M, int K, int N, float epsilon)
    {
        _ahead = null;
        if (!RoundAhead || M > RoundAheadMostRows || RoundAll != 0 || K % 256 != 0 || !CudaCaps.TensorCores(_accelerator) || !CanShuffle32 || !Rows8Wanted(M, K, N)) return false;
        int high = TileOfRows8(M, Rows8OfFew), rows = (M + high - 1) / high * high, laid = Math.Max(64, rows); long values = (long)laid * K, sums = (long)laid * ((K + 511) >> 9) * 8;
        if (!norm.TryAddNormRounded(a, b, sum, normed, weight, GrowScratch(ref _aheadA, values / 4).View.SubView(0, values / 4), GrowScratch(ref _aheadAs, values / 32).View.SubView(0, values / 32).Cast<uint, float>(), GrowScratch(ref _aheadAz, sums).View.SubView(0, sums),
            GrowScratch(ref _aheadScale, M).View.SubView(0, M).Cast<uint, float>(), M, rows, K, epsilon)) return false;
        var (buffer, at) = PlaceOf(normed, M * K); _ahead = (buffer, at, M, K, laid); return true;
    }

    private bool TakeRounded(FV input, int M, int K, int laid, ref ArrayView1D<uint, Stride1D.Dense> qs, ref FV ds, ref ArrayView<uint> z, ref FV scale)
    {
        if (_ahead is not { } ahead) return false; var (buffer, at) = PlaceOf(input, M * K); if (!ReferenceEquals(ahead.Buffer, buffer) || ahead.At != at || ahead.M != M || ahead.K != K || ahead.Laid != laid) return false;
        _ahead = null; long values = (long)laid * K, sums = (long)laid * ((K + 511) >> 9) * 8; RoundedAheadUsed++;
        qs = _aheadA!.View.SubView(0, values / 4); ds = _aheadAs!.View.SubView(0, values / 32).Cast<uint, float>(); z = _aheadAz!.View.SubView(0, sums).BaseView; scale = _aheadScale!.View.SubView(0, M).Cast<uint, float>(); return true;
    }

    // The end of a row's rounding, for both kernels that do it: its steps and the negated sums of its blocks (fp16), multiplied by the power of two that brings the row's largest value to between 512 and 1,024 (32 of them stay below 32,768); scale: what undoes it
    [System.Runtime.CompilerServices.MethodImpl(System.Runtime.CompilerServices.MethodImplOptions.AggressiveInlining)]
    internal static void FinishRounding(ArrayView<float> step, ArrayView<int> sums, FV ds, ArrayView<uint> z, FV scale, int m, bool real, int K, long part64, long place)
    {
        int tid = Group.IdxX, threads = Group.Dimension.X, blocks = K >> 5, wide = (K + 511) >> 9;
        float most = 0f; for (int b = tid; b < blocks; b += threads) most = MathF.Max(most, step[b]);
        most = GroupExtensions.AllReduce<float, MaxFloat>(most) * 127f;
        int e = (int)((Interop.FloatAsInt(most) >> 23) & 255); bool scales = e > 20 && e < 250;      // zero, next to nothing, or no number: as it is
        float by = scales ? Interop.IntAsFloat((uint)((254 + 9 - e) << 23)) : 1f; if (tid == 0 && real) scale[m] = scales ? Interop.IntAsFloat((uint)((e - 9) << 23)) : 1f;
        for (int b = tid; b < blocks; b += threads) ds[(part64 * blocks + b) * 64 + (m & 63)] = step[b] * by;
        for (int w = tid; w < wide * 8; w += threads)
        {
            int b0 = 2 * w, b1 = b0 + 1, word = w & 7; float first = b0 < blocks ? -(step[b0] * by * sums[b0]) : 0f, next = b1 < blocks ? -(step[b1] * by * sums[b1]) : 0f;
            z[(part64 * wide + (w >> 3)) * 512 + place + (word & 3) * 4 + 2 * (word >> 2)] = Halves(first, next);
        }
    }
}
