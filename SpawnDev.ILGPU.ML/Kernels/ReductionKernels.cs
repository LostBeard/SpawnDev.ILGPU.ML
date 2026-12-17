using ILGPU;
using ILGPU.Runtime;

namespace SpawnDev.ILGPU.ML.Kernels;

/// <summary>
/// GPU reduction kernels for sum, mean, max, min along an axis.
///
/// All reductions are decomposed into (outerSize, reduceSize, innerSize) where:
/// - outerSize = product of dims before the reduce axis
/// - reduceSize = size of the reduce axis
/// - innerSize = product of dims after the reduce axis
///
/// One thread per output element (outerSize * innerSize).
/// Sequential reduction over reduceSize — fine for small-to-medium reduce dims.
/// </summary>
public class ReductionKernels : IDisposable
{
    private readonly Accelerator _accelerator;

    /// <summary>Releases the min/max partial-reduction buffers.</summary>
    /// <remarks>
    /// ⚠️ Owners dispose kernels as <c>(kernel as IDisposable)?.Dispose()</c>, which is a silent NO-OP for a class that
    /// does not implement it. Without this the scratch buffers outlived every session that owned this kernel - on
    /// the desktop the GC finalized them eventually, in a browser it did not: SpawnScene's RaCo-ALIKED extractor
    /// left ~10 MB of WebGPU storage behind per create/run/dispose cycle, 500 MB over one run (2026-10-03).
    /// </remarks>
    public void Dispose()
    {
        _chunked.Dispose();
        _maxPartials?.Dispose(); _maxPartials = null;
        _minPartials?.Dispose(); _minPartials = null;
        _maxMinPartials?.Dispose(); _maxMinPartials = null;
    }

    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>,
        int, int, int>? _reduceSumKernel;
    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>,
        int, int, int>? _reduceMeanKernel;
    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>,
        int, int, int>? _reduceMaxKernel;
    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>,
        int, int, int>? _reduceMinKernel;

    // ── whole-tensor (single-output) reduction ──
    //
    // ⚠️ The one-thread-per-output design above is documented as "fine for small-to-medium reduce
    // dims", and a WHOLE-TENSOR reduction is neither: outerSize == innerSize == 1 launches exactly ONE
    // thread to walk every element. DynamicQuantizeLinear does that TWICE per call (min and max), and on
    // ZipVoice's int8 flow-matching decoder it measured **61.2% of all GPU time** - 4,802 ms across 350
    // calls, with the widest feed_forward3 tensors taking ~83 ms EACH. One thread on an RTX 4070.
    //
    // The fix is a two-stage reduction: PartialCount threads each stride through the tensor, then one
    // thread folds the partials. Deliberately no atomics and no shared memory, so it behaves identically
    // on every backend including WebGL (which has no atomics at all).
    //
    // ⚠️ ONLY min and max get this treatment, and that is a correctness decision rather than an
    // oversight: max/min are exactly reassociative, so splitting the traversal cannot change the answer by
    // even one bit - the ZipVoice render was verified BIT-IDENTICAL before and after (max abs diff 0 over
    // 76,544 samples). Sum and Mean are NOT reassociative in floating point, so giving them the same
    // treatment would silently change every existing numeric expectation in the suite. If ReduceSum ever
    // needs this, it needs its own tolerance discussion first.
    private const int PartialCount = 1024;
    private const int TwoStageThreshold = 4096;   // below this, one thread is cheaper than two launches

    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>,
        int, int>? _maxPartialKernel;
    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>,
        int, int>? _minPartialKernel;
    // ⚠️ Allocated in EnsureLoaded (kernel-load time), NEVER per call. A per-call device allocation is
    // what made Conv1D impossible to CUDA-graph-capture - a mid-capture cuMemAlloc is an UNCATCHABLE
    // access violation - and this operator sits inside every quantised graph we would want to capture.
    private MemoryBuffer1D<float, Stride1D.Dense>? _maxPartials;
    private MemoryBuffer1D<float, Stride1D.Dense>? _minPartials;

    private static void MaxPartialImpl(Index1D idx,
        ArrayView1D<float, Stride1D.Dense> input,
        ArrayView1D<float, Stride1D.Dense> partials,
        int count, int stride)
    {
        // A thread with no elements must contribute a value that cannot change the result, so it echoes
        // element 0 rather than a sentinel - a float.MinValue would be indistinguishable from real data on
        // a backend that flushes it, and NaN would poison the fold.
        if (idx >= count) { partials[idx] = input[0]; return; }
        float m = input[idx];
        for (int i = idx + stride; i < count; i += stride)
        {
            float v = input[i];
            if (v > m) m = v;
        }
        partials[idx] = m;
    }

    private static void MinPartialImpl(Index1D idx,
        ArrayView1D<float, Stride1D.Dense> input,
        ArrayView1D<float, Stride1D.Dense> partials,
        int count, int stride)
    {
        if (idx >= count) { partials[idx] = input[0]; return; }
        float m = input[idx];
        for (int i = idx + stride; i < count; i += stride)
        {
            float v = input[i];
            if (v < m) m = v;
        }
        partials[idx] = m;
    }

    public ReductionKernels(Accelerator accelerator) { _accelerator = accelerator; _chunked = new WebGLChunkedReduce(accelerator); }
    private readonly WebGLChunkedReduce _chunked;   // WebGL, long axes

    private static void ReduceSumImpl(Index1D idx,
        ArrayView1D<float, Stride1D.Dense> input,
        ArrayView1D<float, Stride1D.Dense> output,
        int outerSize, int reduceSize, int innerSize)
    {
        int outer = idx / innerSize;
        int inner = idx % innerSize;
        float sum = 0f;
        int baseIdx = outer * reduceSize * innerSize + inner;
        for (int r = 0; r < reduceSize; r++)
            sum += input[baseIdx + r * innerSize];
        output[idx] = sum;
    }

    private static void ReduceMeanImpl(Index1D idx,
        ArrayView1D<float, Stride1D.Dense> input,
        ArrayView1D<float, Stride1D.Dense> output,
        int outerSize, int reduceSize, int innerSize)
    {
        int outer = idx / innerSize;
        int inner = idx % innerSize;
        float sum = 0f;
        int baseIdx = outer * reduceSize * innerSize + inner;
        for (int r = 0; r < reduceSize; r++)
            sum += input[baseIdx + r * innerSize];
        output[idx] = sum / reduceSize;
    }

    private static void ReduceMaxImpl(Index1D idx,
        ArrayView1D<float, Stride1D.Dense> input,
        ArrayView1D<float, Stride1D.Dense> output,
        int outerSize, int reduceSize, int innerSize)
    {
        int outer = idx / innerSize;
        int inner = idx % innerSize;
        int baseIdx = outer * reduceSize * innerSize + inner;
        float max = input[baseIdx];
        for (int r = 1; r < reduceSize; r++)
        {
            float v = input[baseIdx + r * innerSize];
            if (v > max) max = v;
        }
        output[idx] = max;
    }

    private static void ReduceMinImpl(Index1D idx,
        ArrayView1D<float, Stride1D.Dense> input,
        ArrayView1D<float, Stride1D.Dense> output,
        int outerSize, int reduceSize, int innerSize)
    {
        int outer = idx / innerSize;
        int inner = idx % innerSize;
        int baseIdx = outer * reduceSize * innerSize + inner;
        float min = input[baseIdx];
        for (int r = 1; r < reduceSize; r++)
        {
            float v = input[baseIdx + r * innerSize];
            if (v < min) min = v;
        }
        output[idx] = min;
    }

    // ── Public API ──

    public void ReduceSum(ArrayView1D<float, Stride1D.Dense> input,
        ArrayView1D<float, Stride1D.Dense> output,
        int outerSize, int reduceSize, int innerSize)
    {
        EnsureLoaded();
        if (_chunked.TryReduce(input, output, outerSize, reduceSize, innerSize, WebGLChunkedReduce.Sum)) return;
        _reduceSumKernel!(outerSize * innerSize, input, output, outerSize, reduceSize, innerSize);
    }

    public void ReduceMean(ArrayView1D<float, Stride1D.Dense> input,
        ArrayView1D<float, Stride1D.Dense> output,
        int outerSize, int reduceSize, int innerSize)
    {
        EnsureLoaded();
        if (_chunked.TryReduce(input, output, outerSize, reduceSize, innerSize, WebGLChunkedReduce.Sum, 1f / reduceSize)) return;
        _reduceMeanKernel!(outerSize * innerSize, input, output, outerSize, reduceSize, innerSize);
    }

    public void ReduceMax(ArrayView1D<float, Stride1D.Dense> input,
        ArrayView1D<float, Stride1D.Dense> output,
        int outerSize, int reduceSize, int innerSize)
    {
        EnsureLoaded();
        if (_chunked.TryReduce(input, output, outerSize, reduceSize, innerSize, WebGLChunkedReduce.Max)) return;
        // Whole-tensor reduction: one output element means one thread, which is the pathological case
        // this class's own summary warns about. Split it.
        if (outerSize * innerSize == 1 && reduceSize >= TwoStageThreshold)
        {
            var partials = _maxPartials!.View;
            _maxPartialKernel!(PartialCount, input, partials, reduceSize, PartialCount);
            _reduceMaxKernel!(1, partials, output, 1, PartialCount, 1);
            return;
        }
        _reduceMaxKernel!(outerSize * innerSize, input, output, outerSize, reduceSize, innerSize);
    }

    public void ReduceMin(ArrayView1D<float, Stride1D.Dense> input,
        ArrayView1D<float, Stride1D.Dense> output,
        int outerSize, int reduceSize, int innerSize)
    {
        EnsureLoaded();
        if (_chunked.TryReduce(input, output, outerSize, reduceSize, innerSize, WebGLChunkedReduce.Min)) return;
        if (outerSize * innerSize == 1 && reduceSize >= TwoStageThreshold)
        {
            var partials = _minPartials!.View;
            _minPartialKernel!(PartialCount, input, partials, reduceSize, PartialCount);
            _reduceMinKernel!(1, partials, output, 1, PartialCount, 1);
            return;
        }
        _reduceMinKernel!(outerSize * innerSize, input, output, outerSize, reduceSize, innerSize);
    }

    // ── Max and min of a whole tensor at once (DynamicQuantizeLinear) ──
    private const int MaxMinParts = 4096;
    private MemoryBuffer1D<float, Stride1D.Dense>? _maxMinPartials;
    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int, int, int>? _maxMinPartial;
    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int, int>? _maxMinFinal;

    /// <summary>output[0] = max, output[1] = min of input[0 .. count - 1], in two dispatches (one for a small tensor) where ReduceMax and ReduceMin take four.</summary>
    public void MaxMin(ArrayView1D<float, Stride1D.Dense> input, ArrayView1D<float, Stride1D.Dense> output, int count)
    {
        _maxMinFinal ??= _accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int, int>(MaxMinFinalImpl);
        if (count < TwoStageThreshold) { _maxMinFinal(2, input, output, count, 0); return; }
        _maxMinPartial ??= _accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int, int, int>(MaxMinPartialImpl);
        _maxMinPartials ??= _accelerator.Allocate1D<float>(2 * MaxMinParts);
        int parts = Math.Min(MaxMinParts, (int)Math.Ceiling(Math.Sqrt(count)));   // no thread loops for long (Apple's WebGL aborts such draws)
        // a CPU worker reads its part front to back; on a GPU neighbouring threads read neighbouring elements
        _maxMinPartial(2 * parts, input, _maxMinPartials.View, count, parts, _accelerator.AcceleratorType == AcceleratorType.Wasm ? 1 : 0);
        _maxMinFinal(2, _maxMinPartials.View, output, parts, parts);
    }

    // the second half of the threads takes the max of the negated values: the min, negated
    private static void MaxMinPartialImpl(Index1D i, ArrayView1D<float, Stride1D.Dense> input, ArrayView1D<float, Stride1D.Dense> partials, int count, int parts, int contiguous)
    {
        int ii = i, part = ii < parts ? ii : ii - parts, length = (count + parts - 1) / parts;
        float sign = ii < parts ? 1f : -1f, m = float.NegativeInfinity;
        int at = contiguous != 0 ? part * length : part, step = contiguous != 0 ? 1 : parts;
        int n = contiguous != 0 ? IntrinsicMath.Min(length, count - at) : (count - 1 - part) / parts + 1;
        for (int k = 0; k < n; k++)
        {
            m = MathF.Max(m, sign * input[at]);
            at += step;
        }
        partials[ii] = m;
    }

    // over the partials (offset = parts: the minima's half, already negated), or straight over the input (offset 0)
    private static void MaxMinFinalImpl(Index1D i, ArrayView1D<float, Stride1D.Dense> input, ArrayView1D<float, Stride1D.Dense> output, int count, int offset)
    {
        int ii = i, at = ii * offset;
        float outSign = ii == 0 ? 1f : -1f, inSign = offset != 0 ? 1f : outSign, m = float.NegativeInfinity;
        for (int k = 0; k < count; k++) m = MathF.Max(m, inSign * input[at + k]);
        output[ii] = outSign * m;
    }

    // ── ReduceProd ──

    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>,
        int, int, int>? _reduceProdKernel;

    private static void ReduceProdImpl(Index1D idx,
        ArrayView1D<float, Stride1D.Dense> input,
        ArrayView1D<float, Stride1D.Dense> output,
        int outerSize, int reduceSize, int innerSize)
    {
        int outer = idx / innerSize;
        int inner = idx % innerSize;
        int baseIdx = outer * reduceSize * innerSize + inner;
        float prod = 1f;
        for (int r = 0; r < reduceSize; r++)
            prod *= input[baseIdx + r * innerSize];
        output[idx] = prod;
    }

    public void ReduceProd(ArrayView1D<float, Stride1D.Dense> input,
        ArrayView1D<float, Stride1D.Dense> output,
        int outerSize, int reduceSize, int innerSize)
    {
        if (_chunked.TryReduce(input, output, outerSize, reduceSize, innerSize, WebGLChunkedReduce.Prod)) return;
        _reduceProdKernel ??= _accelerator.LoadAutoGroupedStreamKernel<Index1D,
            ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>,
            int, int, int>(ReduceProdImpl);
        _reduceProdKernel(outerSize * innerSize, input, output, outerSize, reduceSize, innerSize);
    }

    private void EnsureLoaded()
    {
        var a = _accelerator;
        _maxPartialKernel ??= a.LoadAutoGroupedStreamKernel<Index1D,
            ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>,
            int, int>(MaxPartialImpl);
        _minPartialKernel ??= a.LoadAutoGroupedStreamKernel<Index1D,
            ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>,
            int, int>(MinPartialImpl);
        // Allocated HERE, with the kernels, so no device allocation can ever happen mid-graph-capture.
        _maxPartials ??= a.Allocate1D<float>(PartialCount);
        _minPartials ??= a.Allocate1D<float>(PartialCount);
        _reduceSumKernel ??= a.LoadAutoGroupedStreamKernel<Index1D,
            ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>,
            int, int, int>(ReduceSumImpl);
        _reduceMeanKernel ??= a.LoadAutoGroupedStreamKernel<Index1D,
            ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>,
            int, int, int>(ReduceMeanImpl);
        _reduceMaxKernel ??= a.LoadAutoGroupedStreamKernel<Index1D,
            ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>,
            int, int, int>(ReduceMaxImpl);
        _reduceMinKernel ??= a.LoadAutoGroupedStreamKernel<Index1D,
            ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>,
            int, int, int>(ReduceMinImpl);
    }
}
