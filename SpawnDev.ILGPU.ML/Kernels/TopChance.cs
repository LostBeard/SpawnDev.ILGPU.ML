using ILGPU;
using ILGPU.Algorithms;
using ILGPU.Runtime;

namespace SpawnDev.ILGPU.ML.Kernels;

/// <summary>
/// The best value of each row of logits and its softmax probability, without the logits leaving the device: 248,320 values a row cost 1 MB of readback and 2 ms of a host core, this reads 12 KB a row.
/// Each thread walks one stride of a row (as in <see cref="GpuArgMax"/>, lowest index on ties, no shared memory) and gives its largest value, where it is, and the sum of exp(v - largest) over the stride; the
/// host puts the strides together.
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

    /// <summary>For each of <paramref name="rows"/> rows of <paramref name="n"/> logits the index of the largest and its probability.</summary>
    public async Task<(int Index, double Chance)[]> TopAsync(ArrayView1D<float, Stride1D.Dense> logits, int rows, int n)
    {
        int strides = Math.Min(Strides, n), count = rows * strides;
        _kernel ??= accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int, int>(Impl);
        if (_parts == null || _parts.Length < 3 * count) { _parts?.Dispose(); _parts = accelerator.Allocate1D<float>(3 * count); }
        _kernel(count, logits.SubView(0, (long)rows * n), _parts.View, n, strides);
        await accelerator.SynchronizeAsync().ConfigureAwait(false);
        var host = await _parts.CopyToHostAsync<float>(0, 3 * count).ConfigureAwait(false);
        var top = new (int, double)[rows];
        for (int r = 0; r < rows; r++)
        {
            int best = 3 * r * strides; double all = 0;
            for (int p = 1; p < strides; p++)
            {
                int q = 3 * (r * strides + p);
                if (host[q] > host[best] || host[q] == host[best] && host[q + 1] < host[best + 1]) best = q;
            }
            for (int p = 0; p < strides; p++) { int q = 3 * (r * strides + p); all += host[q + 2] * Math.Exp(host[q] - host[best]); }
            top[r] = ((int)host[best + 1], 1 / all);
        }
        return top;
    }

    public void Dispose() { _parts?.Dispose(); _parts = null; }
}
