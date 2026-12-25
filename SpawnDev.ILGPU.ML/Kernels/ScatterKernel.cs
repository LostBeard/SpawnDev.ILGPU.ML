using ILGPU;
using ILGPU.Runtime;

namespace SpawnDev.ILGPU.ML.Kernels;

/// <summary>
/// GPU scatter for ONNX <c>ScatterElements</c> and <c>ScatterND</c>, written as a GATHER.
/// </summary>
/// <remarks>
/// ⚠️ Neither operator had a GPU path. Both read their inputs with <c>TryGetInputValues</c>, which returns
/// COMPILE-TIME CONSTANTS ONLY, and when that returned null they copied <c>data</c> to the output and
/// RETURNED - silently discarding every update. ScatterND's own comment called it "fall back to identity".
/// A real model computes its indices and updates at runtime, so that was the only path either ever took:
/// both were no-ops emitting a correctly shaped, plausible tensor. Found by
/// <c>tools/audit-operator-support.cs</c>.
///
/// <para>
/// ⚠️ THESE ARE INVERTED ON PURPOSE. The obvious kernel is one thread per UPDATE writing
/// <c>output[computedIndex]</c>, and it works on CUDA, OpenCL, CPU, WebGPU and Wasm - but NOT on WebGL,
/// where compute is emulated with transform feedback and an invocation can only write its OWN output slot.
/// MEASURED: the scatter-style kernel passed 5 of 6 backends and put an update value on an untouched
/// element on WebGL. Removing the mid-loop early returns did not help, because the problem is the
/// data-dependent WRITE itself, not the branch.
/// </para>
/// <para>
/// So each thread owns one OUTPUT element and SEARCHES for an index that targets it. Every write is to the
/// thread's own slot, which every backend can express, and no backend-specific branching enters the
/// library. Cost: ScatterElements searches only along the index tensor's scatter axis (small - it is the
/// number of updates per row, not the whole tensor); ScatterND searches all update tuples, which is
/// O(numUpdates) per output element.
/// </para>
/// <para>
/// ScatterND with many updates does not search (2026-12-24, all backends but WebGL): each update writes its number at the slice it
/// addresses with an integer <c>Atomic.Max</c>, so the last one stands there whatever the order, and then each output element looks it
/// up. ZipVoice's position table is 57,576 updates into 115,152 elements: 13.3 billion comparisons in one launch, which took longer
/// than Windows lets a GeForce 940MX work on one thing (the driver was reset, 3 of 3) and 17 of 49 s on an Intel HD 620 (measured by Worf).
/// </para>
/// <para>
/// Duplicate indices resolve to the LAST match, matching onnxruntime. ONNX leaves the order unspecified
/// for <c>reduction="none"</c>, so this is within spec and, unlike a racing scatter, it is deterministic.
/// Reductions (add/mul/min/max) are rejected by the operators rather than silently treated as "none".
/// </para>
/// </remarks>
public class ScatterKernel : IDisposable
{
    /// <summary>Highest tensor rank the packed parameter layout supports.</summary>
    public const int MaxRank = 8;

    private readonly Accelerator _accelerator;

    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>,
        ArrayView1D<float, Stride1D.Dense>, ArrayView1D<int, Stride1D.Dense>>? _scatterElementsKernel;
    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>,
        ArrayView1D<float, Stride1D.Dense>, ArrayView1D<int, Stride1D.Dense>>? _scatterNDKernel;

    // One write-once device buffer per distinct params content (see ContentParamBuffers).
    private ContentParamBuffers<int>? _params;

    public ScatterKernel(Accelerator accelerator) => _accelerator = accelerator;

    // ScatterElements params:
    //   [0]=rank [1]=axis [2]=idxAxisLen
    //   [3..]=data dims  [11..]=idx dims  [19..]=data strides  [27..]=idx strides
    private const int EDataDim = 3;
    private const int EIdxDim = EDataDim + MaxRank;
    private const int EDataStride = EIdxDim + MaxRank;
    private const int EIdxStride = EDataStride + MaxRank;
    private const int EParamLen = EIdxStride + MaxRank;

    /// <summary>One thread per OUTPUT element; finds the index entry (if any) that targets it.</summary>
    private static void ScatterElementsImpl(Index1D idx,
        ArrayView1D<float, Stride1D.Dense> indices,
        ArrayView1D<float, Stride1D.Dense> updates,
        ArrayView1D<float, Stride1D.Dense> output,
        ArrayView1D<int, Stride1D.Dense> p)
    {
        int rank = p[0], axis = p[1], idxAxisLen = p[2];

        // Walk the non-axis dims to find where this output element sits in the INDEX tensor. An index
        // tensor may be smaller than data (a subset scatter), so a coordinate outside it means this
        // element can never be targeted.
        int basePos = 0;
        int reachable = 1;
        int axisCoord = 0;
        for (int d = 0; d < rank; d++)
        {
            int coord = (idx / p[EDataStride + d]) % p[EDataDim + d];
            if (d == axis) { axisCoord = coord; continue; }
            if (coord >= p[EIdxDim + d]) reachable = 0;
            else basePos += coord * p[EIdxStride + d];
        }

        float value = output[idx];   // the caller has already copied `data` here
        if (reachable == 1)
        {
            for (int j = 0; j < idxAxisLen; j++)
            {
                int pos = basePos + j * p[EIdxStride + axis];
                int target = (int)indices[pos];
                if (target < 0) target += p[EDataDim + axis];
                if (target == axisCoord) value = updates[pos];   // last match wins, as ORT does
            }
        }
        output[idx] = value;
    }

    /// <summary>ScatterElements along <paramref name="axis"/>. Output must already hold a copy of data.</summary>
    public void ScatterElements(ArrayView1D<float, Stride1D.Dense> indices,
        ArrayView1D<float, Stride1D.Dense> updates,
        ArrayView1D<float, Stride1D.Dense> output,
        int[] indicesShape, int[] dataShape, int axis, int outputCount)
    {
        int rank = Math.Min(dataShape.Length, MaxRank);
        var packed = new int[EParamLen];
        packed[0] = rank;
        packed[1] = axis;
        packed[2] = axis < indicesShape.Length ? indicesShape[axis] : 0;

        for (int d = 0; d < rank; d++)
        {
            packed[EDataDim + d] = dataShape[d];
            packed[EIdxDim + d] = d < indicesShape.Length ? indicesShape[d] : 1;
        }
        int ds = 1, ixs = 1;
        for (int d = rank - 1; d >= 0; d--)
        {
            packed[EDataStride + d] = ds;
            ds *= dataShape[d];
            packed[EIdxStride + d] = ixs;
            ixs *= d < indicesShape.Length ? indicesShape[d] : 1;
        }

        ScatterElementsKernel(outputCount, indices, updates, output, RentParams(packed));
    }

    // ScatterND params: [0]=indexDepth [1]=sliceSize [2]=numUpdates [3..]=data dims covered by the tuple
    private const int NDDimBase = 3;

    /// <summary>One thread per OUTPUT element; scans the update tuples for one addressing it.</summary>
    private static void ScatterNDImpl(Index1D idx,
        ArrayView1D<float, Stride1D.Dense> indices,
        ArrayView1D<float, Stride1D.Dense> updates,
        ArrayView1D<float, Stride1D.Dense> output,
        ArrayView1D<int, Stride1D.Dense> p)
    {
        int depth = p[0], sliceSize = p[1], numUpdates = p[2];

        int flatLeading = idx / sliceSize;   // which slice this element belongs to
        int e = idx - flatLeading * sliceSize;

        float value = output[idx];   // already a copy of `data`
        for (int u = p[NDDimBase + MaxRank]; u < numUpdates; u++)   // this pass's updates: the last one to hit an element wins
        {
            int flatU = 0;
            int ok = 1;
            for (int d = 0; d < depth; d++)
            {
                int dim = p[NDDimBase + d];
                int c = (int)indices[u * depth + d];
                if (c < 0) c += dim;
                if (c < 0 || c >= dim) ok = 0;
                else flatU = flatU * dim + c;
            }
            if (ok == 1 && flatU == flatLeading) value = updates[u * sliceSize + e];
        }
        output[idx] = value;
    }

    /// <summary>ScatterND. Output must already hold a copy of data.</summary>
    public void ScatterND(ArrayView1D<float, Stride1D.Dense> indices,
        ArrayView1D<float, Stride1D.Dense> updates,
        ArrayView1D<float, Stride1D.Dense> output,
        int[] dataShape, int indexDepth, int numUpdates, int sliceSize, int outputCount)
    {
        if (outputCount <= 0 || numUpdates <= 0) return;
        if (_accelerator.AcceleratorType != AcceleratorType.WebGL && numUpdates > MostSearched)
        {
            int slices = 1; for (int d = 0; d < indexDepth; d++) slices *= dataShape[d];
            var last = LastUpdates(slices); var words = new int[NDDimBase + MaxRank]; words[0] = indexDepth; words[1] = sliceSize;
            for (int d = 0; d < indexDepth; d++) words[NDDimBase + d] = dataShape[d];
            var p = RentParams(words);
            (_clear ??= _accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<int, Stride1D.Dense>>(ClearImpl))(slices, last);
            (_mark ??= _accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<int, Stride1D.Dense>, ArrayView1D<int, Stride1D.Dense>>(MarkImpl))(numUpdates, indices, last, p);
            (_take ??= _accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<int, Stride1D.Dense>, int>(TakeImpl))(slices * sliceSize, updates, output, last, sliceSize);
            return;
        }
        var packed = new int[NDDimBase + MaxRank + 1];   // the last: the first update of the pass
        packed[0] = indexDepth;
        packed[1] = sliceSize;
        packed[2] = numUpdates;
        for (int d = 0; d < indexDepth && d < MaxRank; d++)
            packed[NDDimBase + d] = d < dataShape.Length ? dataShape[d] : 1;

        // Every output element walks every update. On WebGL in passes of a bounded length, in order (a later update still wins): Apple's driver silently aborts
        // draws whose threads loop for long, and every draw after it returns zeros (12-16, ZipVoice, found by ILGPU's WebGL canary).
        int step = _accelerator.AcceleratorType == AcceleratorType.WebGL ? Math.Max(1, 1024 / Math.Max(1, indexDepth)) : numUpdates;
        for (int u0 = 0; u0 < numUpdates; u0 += step)
        {
            var pass = (int[])packed.Clone();
            pass[NDDimBase + MaxRank] = u0;
            pass[2] = Math.Min(u0 + step, numUpdates);
            ScatterNDKernel(outputCount, indices, updates, output, RentParams(pass));
        }
    }

    /// <summary>With no more updates than this every output element looks through them: one launch instead of three.</summary>
    internal const int MostSearched = 16;
    private Action<Index1D, ArrayView1D<int, Stride1D.Dense>>? _clear;
    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<int, Stride1D.Dense>, ArrayView1D<int, Stride1D.Dense>>? _mark;
    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<int, Stride1D.Dense>, int>? _take;
    // for each slice the number of its last update, counted from 1. Kept until Dispose, and a smaller one too when a larger is made: launches that use it may still wait
    private readonly List<MemoryBuffer1D<int, Stride1D.Dense>> _last = [];
    private ArrayView1D<int, Stride1D.Dense> LastUpdates(int slices)
    {
        if (_last.Count == 0 || _last[^1].Length < slices) _last.Add(_accelerator.Allocate1D<int>(slices));
        return _last[^1].View.SubView(0, slices);
    }

    /// <summary>Frees the numbers of the last updates. Only when every launch has finished (<see cref="Operators.OperatorRegistry.ReleaseScratch"/>). Returns the bytes freed.</summary>
    internal long ReleaseScratch()
    {
        long freed = 0; foreach (var b in _last) { freed += b.LengthInBytes; b.Dispose(); }
        _last.Clear(); return freed;
    }

    private static void ClearImpl(Index1D i, ArrayView1D<int, Stride1D.Dense> last) => last[i] = 0;

    private static void MarkImpl(Index1D u, ArrayView1D<float, Stride1D.Dense> indices, ArrayView1D<int, Stride1D.Dense> last, ArrayView1D<int, Stride1D.Dense> p)
    {
        int depth = p[0], slice = 0, there = 1;
        for (int d = 0; d < depth; d++)
        {
            int dim = p[NDDimBase + d], c = (int)indices[u * depth + d];
            if (c < 0) c += dim;
            if (c < 0 || c >= dim) there = 0;
            else slice = slice * dim + c;
        }
        if (there == 1) Atomic.Max(ref last[slice], u + 1);
    }

    private static void TakeImpl(Index1D i, ArrayView1D<float, Stride1D.Dense> updates, ArrayView1D<float, Stride1D.Dense> output, ArrayView1D<int, Stride1D.Dense> last, int sliceSize)
    {
        int slice = i / sliceSize, u = last[slice] - 1;
        if (u >= 0) output[i] = updates[u * sliceSize + (i - slice * sliceSize)];
    }

    private ArrayView1D<int, Stride1D.Dense> RentParams(int[] packed)
    {
        if (Graph.GraphExecutor.UseCaptureParamSlots)
        {
            // CUDA-graph capture: a stable per-forward slot, since cuMemAlloc mid-capture is illegal.
            return CaptureParamArena.Shared(_accelerator).RentStableSlot(packed);
        }
        // Never overwritten or freed before Dispose(): the dispatch may still be pending in an un-submitted
        // WebGPU command batch, and freeing a buffer it reads makes the GPU read zeros. (A fresh buffer per call,
        // retired until Dispose(), leaked one buffer per call.)
        return (_params ??= new ContentParamBuffers<int>(_accelerator)).Get(packed);
    }

    // Each kernel loads on its first use. They were all loaded on the first call of any one: MobileNetV2's first run compiled about 30 kernels it never runs
    // (every element-wise kernel for one ReLU, every normalization for one BatchNorm; ColdStart_MobileNetV2_ShaderCompile_SerialVsParallel, 2026-11-25).
    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<int, Stride1D.Dense>> ScatterElementsKernel => _scatterElementsKernel ??= _accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<int, Stride1D.Dense>>(ScatterElementsImpl);
    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<int, Stride1D.Dense>> ScatterNDKernel => _scatterNDKernel ??= _accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<int, Stride1D.Dense>>(ScatterNDImpl);

    public void Dispose()
    {
        _params?.Dispose();
        _params = null;
        ReleaseScratch();
    }
}
