using ILGPU;
using ILGPU.Algorithms;
using ILGPU.Algorithms.ScanReduceOperations;
using ILGPU.Runtime;
using U4 = SpawnDev.ILGPU.ML.Trellis2.U4;

namespace SpawnDev.ILGPU.ML.Kernels;

using FV = ArrayView1D<float, Stride1D.Dense>;

// The tensor cores take a prompt's rows as fp16, which ends at 65,504: a row with a larger number is divided by a power of two first and its outputs are multiplied by it again (both exact). Every other row keeps its bits, so it costs
// a comparison. The largest inputs MEASURED 2026-12-29 with 400 tokens of text lie far below: Qwen3 8B 5,396, Qwen3-VL 4B 3,728, Gemma 4 12B 3,136, the other eight models less; random weights (a tiny LFM2 of the tests) reached 2E9.
public partial class FusedDequantMatMul
{
    private Action<KernelConfig, FV, ArrayView<uint>, FV, int>? _packRows;
    private Action<KernelConfig, FV, FV, FV, int>? _inRange;
    private Action<KernelConfig, FV, FV, int>? _scaleBack;
    private MemoryBuffer1D<uint, Stride1D.Dense>? _scratchInRange;

    // from here on cvt.rn.f16.f32 gives infinity; a row over it is brought to [2^14, 2^15)
    private const float Fp16Ends = 65520f; private const int RangeTop = 14;

    /// <summary>x [M, K] as fp16, two values a word (K even), rows over fp16's range divided by a power of two; returns what each row's outputs have to be multiplied with.</summary>
    private FV PackRows(FV x, ArrayView<uint> o, int M, int K)
    {
        var scale = GrowScratch(ref _scratchRowScale, M).View.SubView(0, M).Cast<uint, float>();
        (_packRows ??= _accelerator.LoadStreamKernel<FV, ArrayView<uint>, FV, int>(PackRowsImpl))(new KernelConfig(M, 256), x.SubView(0, (long)M * K), o, scale, K); return scale;
    }

    /// <summary>The same for the kernels that read fp32 rows and round them themselves, but for those that go over such a tile twice (gen_mma_kquant_gemm.py, kernel_v2): a copy of x with its rows in range.</summary>
    private FV InRange(FV x, int M, int K, out FV scale)
    {
        scale = GrowScratch(ref _scratchRowScale, M).View.SubView(0, M).Cast<uint, float>(); var to = GrowScratch(ref _scratchInRange, (long)M * K).View.SubView(0, (long)M * K).Cast<uint, float>();
        (_inRange ??= _accelerator.LoadStreamKernel<FV, FV, FV, int>(InRangeImpl))(new KernelConfig(M, 256), x.SubView(0, (long)M * K), to, scale, K); return to;
    }

    /// <summary>y [M, N] times its rows' scales; a row with scale 1 is not touched.</summary>
    private void ScaleBack(FV y, FV scale, int M, int N) => (_scaleBack ??= _accelerator.LoadStreamKernel<FV, FV, int>(ScaleBackImpl))(new KernelConfig(M, 256), y.SubView(0, (long)M * N), scale, N);

    // the factor that brings a row whose largest value is `most` into range, and the one that undoes it
    internal static void RangeOf(float most, out float up, out float down)
    {
        int e = (int)((Interop.FloatAsInt(most) >> 23) & 255); bool over = most >= Fp16Ends && e < 255;          // infinity stays infinity
        up = over ? Interop.IntAsFloat((uint)((254 + RangeTop - e) << 23)) : 1f; down = over ? Interop.IntAsFloat((uint)((e - RangeTop) << 23)) : 1f;
    }

    // a group a row: rounded as it is, and once more if it was over the range
    private static void PackRowsImpl(FV x, ArrayView<uint> o, FV scale, int K)
    {
        int m = Grid.IdxX, tid = Group.IdxX, threads = Group.Dimension.X; long row = (long)m * K; float most = 0f;
        for (int i = tid; i < K >> 1; i += threads)
        {
            float a = x[row + 2 * i], b = x[row + 2 * i + 1]; most = MathF.Max(most, MathF.Max(MathF.Abs(a), MathF.Abs(b))); o[(row >> 1) + i] = Halves(a, b);
        }
        if (!Group.BarrierOr(most >= Fp16Ends)) { if (tid == 0) scale[m] = 1f; return; }        // one instruction, where a maximum over the group is several rounds through shared memory
        most = GroupExtensions.AllReduce<float, MaxFloat>(most); RangeOf(most, out float up, out float down); if (tid == 0) scale[m] = down;
        for (int i = tid; i < K >> 1; i += threads) o[(row >> 1) + i] = Halves(x[row + 2 * i] * up, x[row + 2 * i + 1] * up);
    }

    private static void InRangeImpl(FV x, FV o, FV scale, int K)
    {
        int m = Grid.IdxX, tid = Group.IdxX, threads = Group.Dimension.X; long row = (long)m * K; float most = 0f;
        for (int k = tid; k < K; k += threads) { float a = x[row + k]; most = MathF.Max(most, MathF.Abs(a)); o[row + k] = a; }
        if (!Group.BarrierOr(most >= Fp16Ends)) { if (tid == 0) scale[m] = 1f; return; }
        most = GroupExtensions.AllReduce<float, MaxFloat>(most); RangeOf(most, out float up, out float down); if (tid == 0) scale[m] = down;
        for (int k = tid; k < K; k += threads) o[row + k] = x[row + k] * up;
    }

    private static void ScaleBackImpl(FV y, FV scale, int N)
    {
        int m = Grid.IdxX, tid = Group.IdxX, threads = Group.Dimension.X; float by = scale[m]; long row = (long)m * N;
        if (by != 1f) for (int n = tid; n < N; n += threads) y[row + n] *= by;
    }
}
