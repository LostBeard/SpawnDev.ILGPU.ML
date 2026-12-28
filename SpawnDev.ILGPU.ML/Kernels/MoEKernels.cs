using System;
using ILGPU;
using ILGPU.Runtime;

namespace SpawnDev.ILGPU.ML.Kernels;

/// <summary>What an expert's gate g and up u (both already times the expert's own number) become, with two numbers alpha and limit.</summary>
public enum ExpertActivation
{
    /// <summary>gpt-oss: SwiGLU with a slope alpha, both held inside limit, and one added to u.</summary>
    SwiGluOai = 0,
    /// <summary>silu(g) * u.</summary>
    Silu = 1,
    /// <summary>gelu(g) * u, the tanh form.</summary>
    Gelu = 2,
    /// <summary>Inkling 2: alpha * tanh(g / alpha) * sigmoid(g) * limit * tanh(u / limit).</summary>
    Situ = 3,
    /// <summary>relu(g) * u. Experts without a gate, relu(u)^2 (Nemotron 3), have their up matrix at both places.</summary>
    Relu = 4,
    /// <summary>gelu(u), the exact form: experts without a gate (nomic-embed-text-v2-moe), whose up matrix stands at both places.</summary>
    GeluUp = 5,
}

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

    /// <summary>One value of an expert's activation.</summary>
    internal static float ActivationOf(int kind, float gate, float up, float alpha, float limit) =>
        kind == (int)ExpertActivation.Silu ? ActivationKernels.SwiGluOf(gate, up) : kind == (int)ExpertActivation.Gelu ? ElementWiseKernels.GatedGeluTanhOf(gate, up, 0f)
        : kind == (int)ExpertActivation.Situ ? InklingKernels.SituOf(gate, up, alpha, limit) : kind == (int)ExpertActivation.Relu ? (gate < 0f ? 0f : gate * up) : kind == (int)ExpertActivation.GeluUp ? ElementWiseKernels.GatedGeluOf(gate, 1f, 0f) : SwiGluOaiOf(gate, up, alpha, limit);

    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>>? _reluSquared;

    /// <summary>output[i] = relu(x[i])^2.</summary>
    public void ReluSquared(ArrayView1D<float, Stride1D.Dense> x, ArrayView1D<float, Stride1D.Dense> output, int count) =>
        (_reluSquared ??= _accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>>(ReluSquaredImpl))(count, x, output);

    private static void ReluSquaredImpl(Index1D i, ArrayView1D<float, Stride1D.Dense> x, ArrayView1D<float, Stride1D.Dense> output) { float v = x[i]; output[i] = v < 0f ? 0f : v * v; }

    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int, int, int, float, float>? _activateRows;

    /// <summary>output[r, :] = activation(f * gate[r, :], f * up[r, :]) for rows of <paramref name="width"/> values, f = plan[<paramref name="factors"/> + r]: rows of several experts, each with its expert's own number.</summary>
    public void ActivateRows(ArrayView1D<float, Stride1D.Dense> gate, ArrayView1D<float, Stride1D.Dense> up, ArrayView1D<float, Stride1D.Dense> output, ArrayView1D<float, Stride1D.Dense> plan,
        int factors, int rows, int width, ExpertActivation activation, float alpha, float limit) =>
        (_activateRows ??= _accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int, int, int, float, float>(ActivateRowsImpl))
            (rows * width, gate, up, output, plan, factors, width, (int)activation, alpha, limit);

    private static void ActivateRowsImpl(Index1D i, ArrayView1D<float, Stride1D.Dense> gate, ArrayView1D<float, Stride1D.Dense> up, ArrayView1D<float, Stride1D.Dense> output, ArrayView1D<float, Stride1D.Dense> plan,
        int factors, int width, int kind, float alpha, float limit)
    {
        float by = plan[factors + i / width];
        output[i] = ActivationOf(kind, gate[i] * by, up[i] * by, alpha, limit);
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
