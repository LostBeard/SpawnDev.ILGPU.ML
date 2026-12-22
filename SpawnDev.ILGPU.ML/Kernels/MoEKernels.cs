using System;
using ILGPU;
using ILGPU.Runtime;

namespace SpawnDev.ILGPU.ML.Kernels;

/// <summary>
/// MoE (mixture-of-experts) specific GPU kernels. Currently the gpt-oss / OpenAI-MoE activation.
/// The routing (router matmul, top-k, softmax-over-selected, weighted combine) lives in
/// <c>MoEOperator</c>; the per-expert gate/up/down matmuls reuse <c>MatMulKernel</c> /
/// <c>FusedDequantMatMul</c> (so MXFP4 experts decode in-register, no f32 expansion).
/// </summary>
public class MoEKernels
{
    private readonly Accelerator _accelerator;
    public MoEKernels(Accelerator accelerator) { _accelerator = accelerator; }

    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>,
        ArrayView1D<float, Stride1D.Dense>, float, float>? _swiGluOai;

    /// <summary>
    /// gpt-oss SwiGLU-OAI gated activation, EXACT port of ggml ggml_compute_forward_swiglu_oai_f32:
    /// <code>
    ///   xg = min(gate, limit)
    ///   yu = clamp(up, -limit, limit)
    ///   out = (xg / (1 + exp(alpha * -xg))) * (yu + 1)
    /// </code>
    /// gpt-oss uses alpha = 1.702, limit = 7.0. <paramref name="gate"/> and <paramref name="up"/> are the
    /// two halves of the expert hidden (each length <paramref name="count"/>); writes <paramref name="output"/>.
    /// </summary>
    public void SwiGluOai(
        ArrayView1D<float, Stride1D.Dense> gate,
        ArrayView1D<float, Stride1D.Dense> up,
        ArrayView1D<float, Stride1D.Dense> output,
        int count, float alpha, float limit)
    {
        _swiGluOai ??= _accelerator.LoadAutoGroupedStreamKernel<Index1D,
            ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>,
            ArrayView1D<float, Stride1D.Dense>, float, float>(SwiGluOaiImpl);
        _swiGluOai(count, gate, up, output, alpha, limit);
    }

    private static void SwiGluOaiImpl(
        Index1D idx,
        ArrayView1D<float, Stride1D.Dense> gate,
        ArrayView1D<float, Stride1D.Dense> up,
        ArrayView1D<float, Stride1D.Dense> output,
        float alpha, float limit)
    {
        output[idx] = SwiGluOaiOf(gate[idx], up[idx], alpha, limit);
    }

    /// <summary>One value of <see cref="SwiGluOai"/>.</summary>
    internal static float SwiGluOaiOf(float gate, float up, float alpha, float limit)
    {
        float xg = MathF.Min(gate, limit);
        float yu = MathF.Max(-limit, MathF.Min(up, limit));
        float glu = xg / (1f + MathF.Exp(alpha * (-xg)));
        return glu * (yu + 1f);
    }

    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>,
        ArrayView1D<float, Stride1D.Dense>, int, int, int, int>? _combineRows;

    /// <summary>
    /// output[t, :] += the sum of w_j * rows[row_j, :] over the rows that belong to token t: the weighted combine of a batch of experts, which ran on
    /// their tokens' rows back to back. output is [tokens, n], rows [.., n]. The lists are in <paramref name="plan"/> (whole numbers stored as floats, so
    /// one pooled buffer holds the operator's whole plan): at <paramref name="startsAt"/> tokens + 1 list starts, at <paramref name="rowsAt"/> the row
    /// numbers, at <paramref name="weightsAt"/> their weights. A thread writes only its own element, so every backend runs this same kernel.
    /// </summary>
    public void CombineRows(ArrayView1D<float, Stride1D.Dense> plan, ArrayView1D<float, Stride1D.Dense> rows,
        ArrayView1D<float, Stride1D.Dense> output, int tokens, int n, int startsAt, int rowsAt, int weightsAt)
    {
        _combineRows ??= _accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>,
            ArrayView1D<float, Stride1D.Dense>, int, int, int, int>(CombineRowsImpl);
        _combineRows(tokens * n, plan, rows, output, n, startsAt, rowsAt, weightsAt);
    }

    private static void CombineRowsImpl(Index1D i, ArrayView1D<float, Stride1D.Dense> plan, ArrayView1D<float, Stride1D.Dense> rows,
        ArrayView1D<float, Stride1D.Dense> output, int n, int startsAt, int rowsAt, int weightsAt)
    {
        int t = i / n, d = i % n;
        int from = (int)plan[startsAt + t], to = (int)plan[startsAt + t + 1];
        float acc = output[i];
        for (int j = from; j < to; j++)
            acc = float.MultiplyAddEstimate(plan[weightsAt + j], rows[(int)plan[rowsAt + j] * n + d], acc);
        output[i] = acc;
    }
}
