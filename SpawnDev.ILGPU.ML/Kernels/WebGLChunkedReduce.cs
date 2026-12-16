using ILGPU;
using ILGPU.Runtime;

namespace SpawnDev.ILGPU.ML.Kernels;

/// <summary>
/// WebGL: a long reduction without a long loop in any thread. The reduction kernels give an output element one thread that walks its whole axis (a global
/// average pool over a 320 x 320 map: 102,400 reads). WebGL has no shared memory to split that with, and Apple's driver silently aborts such draws (12-16,
/// ILGPU's WebGL canary: GlobalAvgPoolImpl), after which every draw in the page returns zeros. So the axis is cut into ~sqrt(length) chunks: one thread a
/// chunk, then one an output over the chunks.
/// </summary>
internal sealed class WebGLChunkedReduce(Accelerator accelerator) : IDisposable
{
    public const int Sum = 0, Max = 1, Min = 2, Prod = 3;
    /// <summary>The longest axis one WebGL thread reduces alone.</summary>
    public const int SerialMax = 1024;

    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int, int, int, int, int>? _partial;
    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int, int, float>? _combine;
    private MemoryBuffer1D<float, Stride1D.Dense>? _partials;
    private readonly List<MemoryBuffer1D<float, Stride1D.Dense>> _retired = new();

    /// <summary>Reduces [outer, length, inner] over its middle axis and multiplies by <paramref name="scale"/> (a mean: 1 / length). False: not WebGL, or short
    /// enough for the plain kernel, and nothing was launched.</summary>
    public bool TryReduce(ArrayView1D<float, Stride1D.Dense> input, ArrayView1D<float, Stride1D.Dense> output, int outer, int length, int inner, int op, float scale = 1f)
    {
        if (accelerator.AcceleratorType != AcceleratorType.WebGL || length <= SerialMax) return false;
        int chunk = (int)Math.Ceiling(Math.Sqrt(length)), parts = (length + chunk - 1) / chunk, outputs = outer * inner;
        int need = checked(outputs * parts);
        if (_partials == null || _partials.Length < need)
        {
            if (_partials != null) _retired.Add(_partials);   // queued work may still read it: freed with this
            _partials = accelerator.Allocate1D<float>(need);
        }
        _partial ??= accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int, int, int, int, int>(PartialImpl);
        _combine ??= accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int, int, float>(CombineImpl);
        var partials = _partials.View.SubView(0, need);
        _partial(need, input, partials, length, inner, chunk, parts, op);
        _combine(outputs, partials, output.SubView(0, outputs), parts, op, scale);
        return true;
    }

    private static float Step(float a, float b, int op) => op == Sum ? a + b : op == Max ? MathF.Max(a, b) : op == Min ? MathF.Min(a, b) : a * b;

    private static void PartialImpl(Index1D i, ArrayView1D<float, Stride1D.Dense> input, ArrayView1D<float, Stride1D.Dense> partials, int length, int inner, int chunk, int parts, int op)
    {
        int o = i / parts, start = (i % parts) * chunk, end = IntrinsicMath.Min(start + chunk, length);
        int at = (o / inner) * length * inner + o % inner;
        float v = input[at + start * inner];
        for (int r = start + 1; r < end; r++) v = Step(v, input[at + r * inner], op);
        partials[i] = v;
    }

    private static void CombineImpl(Index1D o, ArrayView1D<float, Stride1D.Dense> partials, ArrayView1D<float, Stride1D.Dense> output, int parts, int op, float scale)
    {
        float v = partials[o * parts];
        for (int c = 1; c < parts; c++) v = Step(v, partials[o * parts + c], op);
        output[o] = v * scale;
    }

    public void Dispose()
    {
        _partials?.Dispose(); _partials = null;
        foreach (var b in _retired) { try { b.Dispose(); } catch { } }
        _retired.Clear();
    }
}
