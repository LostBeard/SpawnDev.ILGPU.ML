using ILGPU;
using ILGPU.Runtime;
using V = ILGPU.Runtime.ArrayView1D<float, ILGPU.Stride1D.Dense>;

namespace SpawnDev.ILGPU.ML.Kernels;

public partial class NormalizationKernels
{
    private Action<KernelConfig, ArrayView<F4>, ArrayView<F4>, ArrayView<F4>, ArrayView<F4>, ArrayView<F4>, ArrayView<uint>, V, ArrayView<uint>, V, int, int, float>? _addNormRounded;

    /// <summary>The wide kernel of <see cref="AddRMSNormFused"/> for <paramref name="M"/> rows, and the rounding of the normed rows to 8 bits as <see cref="FusedDequantMatMul"/>'s prompts over Q4_K matrices have them, in one launch; <paramref name="rows"/>: with the empty ones that fill the last tile. False: it does not take them.</summary>
    internal bool TryAddNormRounded(V a, V b, V sum, V normed, V weight, ArrayView1D<uint, Stride1D.Dense> qs, V ds, ArrayView1D<uint, Stride1D.Dense> z, V scale, int M, int rows, int C, float epsilon)
    {
        if (!WideFits(M, C, a, b, sum, normed, weight)) return false;
        (_addNormRounded ??= _accelerator.LoadStreamKernel<ArrayView<F4>, ArrayView<F4>, ArrayView<F4>, ArrayView<F4>, ArrayView<F4>, ArrayView<uint>, V, ArrayView<uint>, V, int, int, float>(AddNormRoundedImpl))(
            new KernelConfig(rows, C / 4), Fours(a), Fours(b), Fours(sum), Fours(normed), Fours(weight), qs.BaseView, ds, z.BaseView, scale, M, C, epsilon);
        LastAddRmsKernel = "wide-rounded"; return true;
    }

    // WideAddNormImpl, then FusedDequantMatMul.QuantizeRows8Impl (paired) of what it wrote: a block of 32 values belongs to eight threads that lie together in a warp, and a thread's four values are one word of it
    private static void AddNormRoundedImpl(ArrayView<F4> a, ArrayView<F4> b, ArrayView<F4> sum, ArrayView<F4> normed, ArrayView<F4> weight, ArrayView<uint> qs, V ds, ArrayView<uint> z, V scale, int M, int C, float epsilon)
    {
        var squares = SharedMemory.Allocate<float>(64); var step = SharedMemory.Allocate<float>(128); var sums = SharedMemory.Allocate<int>(128);
        int tid = Group.IdxX, m = Grid.IdxX, at = m * (C >> 2) + tid, part64 = m >> 6, place = ((m >> 4) & 3) * 128 + (m & 7) * 16 + ((m >> 3) & 1), block = tid >> 3, word = tid & 7; bool real = m < M; var n = default(F4);
        if (real)
        {
            var w = weight.AsAligned16()[tid]; var v = Both(a.AsAligned16()[at], b.AsAligned16()[at], 1f); sum.AsAligned16()[at] = v;
            n = Normed(v, w, InverseOfPairs(Squares(v), squares, C, epsilon)); normed.AsAligned16()[at] = n;
        }
        float amax = MathF.Max(MathF.Max(MathF.Abs(n.A), MathF.Abs(n.B)), MathF.Max(MathF.Abs(n.C), MathF.Abs(n.D))); for (int off = 4; off > 0; off >>= 1) amax = MathF.Max(amax, Warp.ShuffleXor(amax, off));
        float d = amax / 127f; int q0 = Step(n.A, d), q1 = Step(n.B, d), q2 = Step(n.C, d), q3 = Step(n.D, d), total = q0 + q1 + q2 + q3; for (int off = 4; off > 0; off >>= 1) total += Warp.ShuffleXor(total, off);
        qs[(part64 * (C >> 5) + block) * 512 + place + (word >> 1) * 4 + 2 * (word & 1)] = (uint)(q0 & 0xFF) | (uint)(q1 & 0xFF) << 8 | (uint)(q2 & 0xFF) << 16 | (uint)(q3 & 0xFF) << 24;
        if (word == 0) { step[block] = d; sums[block] = total; }
        Group.Barrier();
        FusedDequantMatMul.FinishRounding(step, sums, ds, z, scale, m, real, C, part64, place);
    }
    private static int Step(float v, float d) { if (!(d > 0f)) return 0; float t = v / d; return (int)(t + (t >= 0f ? .5f : -.5f)); }
}
