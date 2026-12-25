using ILGPU;
using ILGPU.Algorithms;
using ILGPU.Algorithms.RadixSortOperations;
using ILGPU.Runtime;

namespace SpawnDev.ILGPU.ML.Kernels;

/// <summary>What a scatter does with a value that is there already.</summary>
public enum ScatterReduction
{
    /// <summary>The update replaces it; of several updates for one place the last one stays, as in ONNX Runtime.</summary>
    None,
    /// <summary>Sum.</summary>
    Add,
    /// <summary>Product.</summary>
    Mul,
    /// <summary>The smallest.</summary>
    Min,
    /// <summary>The largest.</summary>
    Max,
    /// <summary>The mean of the value that is there and all its updates; of integers rounded down.</summary>
    Mean,
}

/// <summary>ONNX's ScatterElements and ScatterND on the device. The output already holds a copy of the data.</summary>
/// <remarks>
/// <para>Each thread writes its own output element and looks for the updates that belong there. (The obvious form, one thread per update that writes where the index says, is impossible on WebGL, and
/// float atomics would add up in the order the threads happen to run: another result every time.) Every place takes its updates in the order they stand in, on every backend.</para>
/// <para>A few updates (<see cref="MostSearched"/>) are looked through by every output element. More of them are not: ZipVoice's position table is 57,576 updates into 115,152 elements, 13.3 billion
/// comparisons in one launch, which reset the driver of a GeForce 940MX (2026-12-24, measured by Worf). So each update first writes down which place it belongs to. Without a reduction the number of the
/// last update for each place is found with an integer <c>Atomic.Max</c>; with one, and on WebGL, the updates are sorted by their place (a stable sort) and each output element finds its own by
/// bisection. The work grows with updates plus outputs.</para>
/// </remarks>
public class ScatterKernel(Accelerator accelerator) : IDisposable
{
    /// <summary>Highest tensor rank the packed parameter layout supports.</summary>
    public const int MaxRank = 8;
    /// <summary>With no more updates a place than this every output element looks through them: one launch instead of three or more.</summary>
    internal const int MostSearched = 16;
    /// <summary>The place of an update whose index lies outside: behind every real one.</summary>
    private const int Nowhere = int.MaxValue;
    /// <summary>Counts the updates instead of using their values: for the mean.</summary>
    private const int Count = 6;

    // One write-once device buffer per distinct params content (see ContentParamBuffers).
    private ContentParamBuffers<int>? _params;

    // ScatterElements params: [0]=rank [1]=axis [2]=idxAxisLen [3..]=data dims [11..]=idx dims [19..]=data strides [27..]=idx strides [35]=operation
    private const int EDataDim = 3, EIdxDim = EDataDim + MaxRank, EDataStride = EIdxDim + MaxRank, EIdxStride = EDataStride + MaxRank, EOp = EIdxStride + MaxRank;
    // ScatterND params: [0]=indexDepth [1]=sliceSize [2]=numUpdates [3..]=data dims covered by the tuple [11]=operation
    private const int NDDim = 3, NDOp = NDDim + MaxRank;

    private static float Fold(float a, float b, int op)
        => op == (int)ScatterReduction.None ? b : op == (int)ScatterReduction.Mul ? a * b : op == (int)ScatterReduction.Min ? MathF.Min(a, b) : op == (int)ScatterReduction.Max ? MathF.Max(a, b)
            : op == Count ? a + 1f : a + b;

    /// <summary>ScatterElements along <paramref name="axis"/>. The output must already hold a copy of the data.</summary>
    public void ScatterElements(ArrayView1D<float, Stride1D.Dense> indices, ArrayView1D<float, Stride1D.Dense> updates, ArrayView1D<float, Stride1D.Dense> output,
        int[] indicesShape, int[] dataShape, int axis, int outputCount, ScatterReduction reduction = ScatterReduction.None, bool integers = false)
    {
        int rank = dataShape.Length, count = 1;
        if (rank > MaxRank || indicesShape.Length != rank) throw new NotSupportedException($"ScatterElements: data of rank {rank} and indices of rank {indicesShape.Length} (the same rank, at most {MaxRank})");
        var words = new int[EOp + 1];
        words[0] = rank; words[1] = axis; words[2] = indicesShape[axis];
        for (int d = rank - 1, ds = 1; d >= 0; d--)
        {
            words[EDataDim + d] = dataShape[d]; words[EIdxDim + d] = indicesShape[d];
            words[EDataStride + d] = ds; ds *= dataShape[d];
            words[EIdxStride + d] = count; count *= indicesShape[d];
        }
        if (count == 0 || outputCount == 0) return;
        if (indicesShape[axis] <= MostSearched) InPlace(output, outputCount, reduction, integers, (to, op) =>
        {
            words[EOp] = op;
            (_searchElements ??= accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<int, Stride1D.Dense>>(SearchElementsImpl))
                (outputCount, indices, updates, to, Params(words));
        });
        else ByPlace(updates, output, count, outputCount, 1, outputCount, reduction, integers, (places, order) =>
            (_elementPlaces ??= accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<int, Stride1D.Dense>, ArrayView1D<int, Stride1D.Dense>, ArrayView1D<int, Stride1D.Dense>>(ElementPlacesImpl))
                (count, indices, places, order, Params(words)));
    }

    /// <summary>ScatterND: update u is a slice of <paramref name="sliceSize"/> elements for the place its index tuple names. The output must already hold a copy of the data.</summary>
    public void ScatterND(ArrayView1D<float, Stride1D.Dense> indices, ArrayView1D<float, Stride1D.Dense> updates, ArrayView1D<float, Stride1D.Dense> output,
        int[] dataShape, int indexDepth, int numUpdates, int sliceSize, int outputCount, ScatterReduction reduction = ScatterReduction.None, bool integers = false)
    {
        if (outputCount <= 0 || numUpdates <= 0 || sliceSize <= 0) return;
        if (indexDepth > MaxRank) throw new NotSupportedException($"ScatterND: index tuples of {indexDepth} (at most {MaxRank})");
        var words = new int[NDOp + 1]; int slices = 1;
        words[0] = indexDepth; words[1] = sliceSize; words[2] = numUpdates;
        for (int d = 0; d < indexDepth; d++) { words[NDDim + d] = dataShape[d]; slices *= dataShape[d]; }
        if (numUpdates <= MostSearched) InPlace(output, outputCount, reduction, integers, (to, op) =>
        {
            words[NDOp] = op;
            (_searchND ??= accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<int, Stride1D.Dense>>(SearchNDImpl))
                (outputCount, indices, updates, to, Params(words));
        });
        else ByPlace(updates, output, numUpdates, slices, sliceSize, outputCount, reduction, integers, (places, order) =>
            (_ndPlaces ??= accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<int, Stride1D.Dense>, ArrayView1D<int, Stride1D.Dense>, ArrayView1D<int, Stride1D.Dense>>(NDPlacesImpl))
                (numUpdates, indices, places, order, Params(words)));
    }

    // One pass over the output, or for the mean two (the sum, and beside it the number of values) and the quotient.
    private void InPlace(ArrayView1D<float, Stride1D.Dense> output, int count, ScatterReduction reduction, bool integers, Action<ArrayView1D<float, Stride1D.Dense>, int> pass)
    {
        if (reduction != ScatterReduction.Mean) { pass(output, (int)reduction); return; }
        var counts = Scratch(ref _counts, count);
        (_fill ??= accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<float, Stride1D.Dense>, float>(FillImpl))(count, counts, 1f);
        pass(output, (int)ScatterReduction.Add); pass(counts, Count);
        (_quotient ??= accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int>(QuotientImpl))(count, output, counts, integers ? 1 : 0);
    }

    private void ByPlace(ArrayView1D<float, Stride1D.Dense> updates, ArrayView1D<float, Stride1D.Dense> output, int count, int places, int sliceSize, int outputCount, ScatterReduction reduction, bool integers,
        Action<ArrayView1D<int, Stride1D.Dense>, ArrayView1D<int, Stride1D.Dense>> findPlaces)
    {
        var place = Scratch(ref _places, count); var order = Scratch(ref _order, count);
        findPlaces(place, order);
        if (reduction == ScatterReduction.None && accelerator.AcceleratorType != AcceleratorType.WebGL)
        {
            var last = Scratch(ref _last, places);
            (_clear ??= accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<int, Stride1D.Dense>>(ClearImpl))(places, last);
            (_mark ??= accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<int, Stride1D.Dense>, ArrayView1D<int, Stride1D.Dense>>(MarkImpl))(count, place, last);
            (_take ??= accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<int, Stride1D.Dense>, int>(TakeImpl))(outputCount, updates, output, last, sliceSize);
            return;
        }
        _sort ??= accelerator.CreateRadixSortPairs<int, Stride1D.Dense, int, Stride1D.Dense, AscendingInt32>();
        var temp = Scratch(ref _temp, accelerator.ComputeRadixSortPairsTempStorageSize<int, int, AscendingInt32>(count));
        _sort(accelerator.DefaultStream, place, order, temp.AsContiguous());
        InPlace(output, outputCount, reduction, integers, (to, op) =>
            (_foldSorted ??= accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<int, Stride1D.Dense>, ArrayView1D<int, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int, int, int>(FoldSortedImpl))
                (outputCount, place, order, updates, to, count, sliceSize, op));
    }

    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<int, Stride1D.Dense>>? _searchElements, _searchND;
    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<int, Stride1D.Dense>, ArrayView1D<int, Stride1D.Dense>, ArrayView1D<int, Stride1D.Dense>>? _elementPlaces, _ndPlaces;
    private Action<Index1D, ArrayView1D<int, Stride1D.Dense>>? _clear;
    private Action<Index1D, ArrayView1D<int, Stride1D.Dense>, ArrayView1D<int, Stride1D.Dense>>? _mark;
    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<int, Stride1D.Dense>, int>? _take;
    private Action<Index1D, ArrayView1D<int, Stride1D.Dense>, ArrayView1D<int, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int, int, int>? _foldSorted;
    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, float>? _fill;
    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int>? _quotient;
    private RadixSortPairs<int, Stride1D.Dense, int, Stride1D.Dense>? _sort;

    /// <summary>One thread per output element: goes through the entries along the axis that may name it.</summary>
    private static void SearchElementsImpl(Index1D idx, ArrayView1D<float, Stride1D.Dense> indices, ArrayView1D<float, Stride1D.Dense> updates, ArrayView1D<float, Stride1D.Dense> output, ArrayView1D<int, Stride1D.Dense> p)
    {
        int rank = p[0], axis = p[1], length = p[2], op = p[EOp];
        // where this element's row stands in the index tensor, which may be smaller than the data: what lies outside of it is never named
        int row = 0, reachable = 1, here = 0;
        for (int d = 0; d < rank; d++)
        {
            int coord = (idx / p[EDataStride + d]) % p[EDataDim + d];
            if (d == axis) here = coord;
            else if (coord >= p[EIdxDim + d]) reachable = 0;
            else row += coord * p[EIdxStride + d];
        }
        float value = output[idx];
        if (reachable == 1)
            for (int j = 0; j < length; j++)
            {
                int at = row + j * p[EIdxStride + axis], place = (int)indices[at];
                if (place < 0) place += p[EDataDim + axis];
                if (place == here) value = Fold(value, updates[at], op);
            }
        output[idx] = value;
    }

    private static void ElementPlacesImpl(Index1D u, ArrayView1D<float, Stride1D.Dense> indices, ArrayView1D<int, Stride1D.Dense> places, ArrayView1D<int, Stride1D.Dense> order, ArrayView1D<int, Stride1D.Dense> p)
    {
        int rank = p[0], axis = p[1], place = 0, there = 1;
        for (int d = 0; d < rank; d++)
        {
            int dim = p[EDataDim + d], coord = (u / p[EIdxStride + d]) % p[EIdxDim + d];
            if (d == axis)
            {
                coord = (int)indices[u];
                if (coord < 0) coord += dim;
            }
            if (coord < 0 || coord >= dim) there = 0;
            place += coord * p[EDataStride + d];
        }
        places[u] = there == 1 ? place : Nowhere;
        order[u] = u;
    }

    private static int NDPlace(ArrayView1D<float, Stride1D.Dense> indices, ArrayView1D<int, Stride1D.Dense> p, int u)
    {
        int depth = p[0], place = 0, there = 1;
        for (int d = 0; d < depth; d++)
        {
            int dim = p[NDDim + d], c = (int)indices[u * depth + d];
            if (c < 0) c += dim;
            if (c < 0 || c >= dim) there = 0;
            place = place * dim + c;
        }
        return there == 1 ? place : Nowhere;
    }

    /// <summary>One thread per output element: goes through all updates.</summary>
    private static void SearchNDImpl(Index1D idx, ArrayView1D<float, Stride1D.Dense> indices, ArrayView1D<float, Stride1D.Dense> updates, ArrayView1D<float, Stride1D.Dense> output, ArrayView1D<int, Stride1D.Dense> p)
    {
        int size = p[1], count = p[2], op = p[NDOp], place = idx / size, e = idx - place * size;
        float value = output[idx];
        for (int u = 0; u < count; u++)
            if (NDPlace(indices, p, u) == place) value = Fold(value, updates[u * size + e], op);
        output[idx] = value;
    }

    private static void NDPlacesImpl(Index1D u, ArrayView1D<float, Stride1D.Dense> indices, ArrayView1D<int, Stride1D.Dense> places, ArrayView1D<int, Stride1D.Dense> order, ArrayView1D<int, Stride1D.Dense> p)
    {
        places[u] = NDPlace(indices, p, u);
        order[u] = u;
    }

    private static void ClearImpl(Index1D i, ArrayView1D<int, Stride1D.Dense> last) => last[i] = 0;

    private static void MarkImpl(Index1D u, ArrayView1D<int, Stride1D.Dense> places, ArrayView1D<int, Stride1D.Dense> last)
    {
        int place = places[u];
        if (place != Nowhere) Atomic.Max(ref last[place], u + 1);
    }

    private static void TakeImpl(Index1D i, ArrayView1D<float, Stride1D.Dense> updates, ArrayView1D<float, Stride1D.Dense> output, ArrayView1D<int, Stride1D.Dense> last, int sliceSize)
    {
        int slice = i / sliceSize, u = last[slice] - 1;
        if (u >= 0) output[i] = updates[u * sliceSize + (i - slice * sliceSize)];
    }

    /// <summary>One thread per output element: finds the first of its updates by bisection and takes them in order.</summary>
    private static void FoldSortedImpl(Index1D i, ArrayView1D<int, Stride1D.Dense> places, ArrayView1D<int, Stride1D.Dense> order, ArrayView1D<float, Stride1D.Dense> updates, ArrayView1D<float, Stride1D.Dense> output,
        int count, int sliceSize, int op)
    {
        int place = i / sliceSize, e = i - place * sliceSize, low = 0, high = count;
        while (low < high)
        {
            int middle = low + (high - low) / 2;
            if (places[middle] < place) low = middle + 1; else high = middle;
        }
        float value = output[i];
        for (int at = low; at < count && places[IntrinsicMath.Min(at, count - 1)] == place; at++) value = Fold(value, updates[order[at] * sliceSize + e], op);
        output[i] = value;
    }

    private static void FillImpl(Index1D i, ArrayView1D<float, Stride1D.Dense> to, float value) => to[i] = value;

    private static void QuotientImpl(Index1D i, ArrayView1D<float, Stride1D.Dense> sum, ArrayView1D<float, Stride1D.Dense> count, int integers)
    {
        if (integers == 0) { sum[i] = sum[i] / count[i]; return; }
        int a = (int)sum[i], b = (int)count[i], q = a / b;      // rounded down, computed in integers: a float quotient is not exact everywhere
        sum[i] = q * b > a ? q - 1 : q;
    }

    // Working memory, kept for the next call. A larger one replaces it; ILGPU frees a buffer only after the work queued on it.
    private MemoryBuffer1D<int, Stride1D.Dense>? _places, _order, _last, _temp;
    private MemoryBuffer1D<float, Stride1D.Dense>? _counts;
    private ArrayView1D<T, Stride1D.Dense> Scratch<T>(ref MemoryBuffer1D<T, Stride1D.Dense>? buffer, long length) where T : unmanaged
    {
        if (buffer == null || buffer.Length < length) { buffer?.Dispose(); buffer = accelerator.Allocate1D<T>(length); }
        return buffer.View.SubView(0, length);
    }

    /// <summary>Frees the working memory. Only when every launch has finished (<see cref="Operators.OperatorRegistry.ReleaseScratch"/>). Returns the bytes freed.</summary>
    internal long ReleaseScratch()
    {
        long freed = 0;
        foreach (var b in new MemoryBuffer?[] { _places, _order, _last, _temp, _counts }) if (b != null) { freed += b.LengthInBytes; b.Dispose(); }
        _places = _order = _last = _temp = null; _counts = null;
        return freed;
    }

    private ArrayView1D<int, Stride1D.Dense> Params(int[] words)
        // CUDA-graph capture: a stable per-forward slot, since cuMemAlloc mid-capture is illegal. Else never overwritten or freed before Dispose().
        => Graph.GraphExecutor.UseCaptureParamSlots ? CaptureParamArena.Shared(accelerator).RentStableSlot(words) : (_params ??= new ContentParamBuffers<int>(accelerator)).Get(words);

    /// <summary>Frees the parameters and the working memory.</summary>
    public void Dispose()
    {
        _params?.Dispose();
        _params = null;
        ReleaseScratch();
    }
}
