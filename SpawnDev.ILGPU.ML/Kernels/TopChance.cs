using ILGPU;
using ILGPU.Algorithms;
using ILGPU.Runtime;

namespace SpawnDev.ILGPU.ML.Kernels;

/// <summary>
/// The best value of each row of logits and its softmax probability, without the logits leaving the device: 248,320 values a row cost 1 MB of readback and 2 ms of a host core, this reads 12 bytes a row.
/// Each thread walks one stride of a row (as in <see cref="GpuArgMax"/>, lowest index on ties, no shared memory) and gives its largest value, where it is, and the sum of exp(v - largest) over the stride; two more
/// launches put the strides together, 32 at a time.
/// </summary>
internal sealed class TopChance(Accelerator accelerator) : IDisposable
{
    private const int Strides = 1024;
    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int, int>? _kernel;
    private MemoryBuffer1D<float, Stride1D.Dense>? _parts;

    private static void Impl(Index1D index, ArrayView1D<float, Stride1D.Dense> logits, ArrayView1D<float, Stride1D.Dense> parts, int n, int strides)
    {
        int row = index / strides, p = index - row * strides, at = row * n;
        float best = logits[at + p], sum = 1f; int where = p;
        for (int i = p + strides; i < n; i += strides)
        {
            float v = logits[at + i];
            if (v > best) { sum = sum * XMath.Exp(best - v) + 1f; best = v; where = i; }
            else sum += XMath.Exp(v - best);
        }
        parts[3 * index] = best; parts[3 * index + 1] = where; parts[3 * index + 2] = sum;
    }

    // the best of `per` neighbours at a time, and their sums put together: the lowest index on ties
    private static void CombineImpl(Index1D index, ArrayView1D<float, Stride1D.Dense> from, ArrayView1D<float, Stride1D.Dense> to, int parts, int groups)
    {
        int row = index / groups, first = (index - row * groups) * Per, end = XMath.Min(first + Per, parts), at = 3 * row * parts, best = first;
        for (int p = first + 1; p < end; p++)
        {
            float v = from[at + 3 * p], b = from[at + 3 * best];
            if ((v > b) | ((v == b) & (from[at + 3 * p + 1] < from[at + 3 * best + 1]))) best = p;
        }
        float top = from[at + 3 * best], all = 0f;
        for (int p = first; p < end; p++) all += from[at + 3 * p + 2] * XMath.Exp(from[at + 3 * p] - top);
        to[3 * index] = top; to[3 * index + 1] = from[at + 3 * best + 1]; to[3 * index + 2] = all;
    }
    private const int Per = 32;
    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int, int>? _combine;
    private MemoryBuffer1D<float, Stride1D.Dense>? _middle, _result;

    /// <summary>Queues the work for <paramref name="rows"/> rows of <paramref name="n"/> logits and waits for nothing. <paramref name="result"/> gets three values a row: the largest logit, its index, and 1 / its probability.</summary>
    public void Queue(ArrayView1D<float, Stride1D.Dense> logits, int rows, int n, ArrayView1D<float, Stride1D.Dense> result)
    {
        int strides = Math.Min(Strides, n), count = rows * strides, groups = (strides + Per - 1) / Per;
        _kernel ??= accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int, int>(Impl);
        _combine ??= accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int, int>(CombineImpl);
        // for as many rows as a check step has: a recorded step must not lose its buffers to a longer one
        if (_parts == null || _parts.Length < 3 * count) { _parts?.Dispose(); _parts = accelerator.Allocate1D<float>(3 * Math.Max(count, FusedDequantMatMul.RowsMax * Strides)); }
        if (_middle == null || _middle.Length < 3 * rows * groups) { _middle?.Dispose(); _middle = accelerator.Allocate1D<float>(3 * Math.Max(rows, FusedDequantMatMul.RowsMax) * Per); }
        _kernel(count, logits.SubView(0, (long)rows * n), _parts.View, n, strides);
        _combine(rows * groups, _parts.View, _middle.View, strides, groups);
        _combine(rows, _middle.View, result, groups, 1);
    }

    /// <summary>What <see cref="Queue"/> wrote for one row, read by the host.</summary>
    public static (int Index, double Chance) Of(ReadOnlySpan<float> row) => ((int)row[1], 1.0 / row[2]);

    /// <summary>For each of <paramref name="rows"/> rows of <paramref name="n"/> logits the index of the largest and its probability.</summary>
    public async Task<(int Index, double Chance)[]> TopAsync(ArrayView1D<float, Stride1D.Dense> logits, int rows, int n)
    {
        if (_result == null || _result.Length < 3 * rows) { _result?.Dispose(); _result = accelerator.Allocate1D<float>(3 * Math.Max(rows, FusedDequantMatMul.RowsMax)); }
        Queue(logits, rows, n, _result.View);
        await accelerator.SynchronizeAsync().ConfigureAwait(false);
        var host = await _result.CopyToHostAsync<float>(0, 3 * rows).ConfigureAwait(false);
        return Enumerable.Range(0, rows).Select(r => Of(host.AsSpan(3 * r, 3))).ToArray();
    }

    public void Dispose() { _parts?.Dispose(); _parts = null; _middle?.Dispose(); _middle = null; _result?.Dispose(); _result = null; }
}
