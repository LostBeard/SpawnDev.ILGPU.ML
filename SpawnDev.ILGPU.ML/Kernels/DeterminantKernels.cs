using ILGPU;
using ILGPU.Runtime;

namespace SpawnDev.ILGPU.ML.Kernels;

/// <summary>Determinants of square matrices by elimination with row pivots, all matrices of a batch at once: a pass finds each matrix's pivot, a pass writes the matrices that are left, one row and one column smaller.</summary>
internal sealed class DeterminantKernels(Accelerator accelerator)
{
    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int>? _pivot;
    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int>? _reduce;

    /// <summary><paramref name="result"/> [batch] holds 1 before the first step. The matrices [batch, n, n] are only read; <paramref name="one"/> and <paramref name="other"/> have room for them with n - 1, <paramref name="pivots"/> for the batch.</summary>
    public void Run(ArrayView1D<float, Stride1D.Dense> matrices, ArrayView1D<float, Stride1D.Dense> result, ArrayView1D<float, Stride1D.Dense> one, ArrayView1D<float, Stride1D.Dense> other, ArrayView1D<float, Stride1D.Dense> pivots, int batch, int n)
    {
        _pivot ??= accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int>(PivotImpl);
        _reduce ??= accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int>(ReduceImpl);
        for (var a = matrices; n > 0; n--)
        {
            _pivot(batch, a, pivots, result, n); if (n == 1) break;
            _reduce(checked(batch * (n - 1) * (n - 1)), a, pivots, one, n); (a, one, other) = (one, other, one);
        }
    }

    // the row with the largest number in the first column; it changes places with the first row, which turns the sign
    private static void PivotImpl(Index1D b, ArrayView1D<float, Stride1D.Dense> a, ArrayView1D<float, Stride1D.Dense> pivots, ArrayView1D<float, Stride1D.Dense> result, int n)
    {
        int from = b * n * n, row = 0; float most = MathF.Abs(a[from]);
        for (int r = 1; r < n; r++) { float v = MathF.Abs(a[from + r * n]); if (v > most) { most = v; row = r; } }
        float pivot = a[from + row * n];
        pivots[b] = row; result[b] = result[b] * (row == 0 ? pivot : -pivot);
    }

    private static void ReduceImpl(Index1D i, ArrayView1D<float, Stride1D.Dense> a, ArrayView1D<float, Stride1D.Dense> pivots, ArrayView1D<float, Stride1D.Dense> next, int n)
    {
        int side = n - 1, line = i / side, column = i - line * side, b = line / side, row = line - b * side + 1, from = b * n * n, chosen = (int)pivots[b];
        if (row == chosen) row = 0;
        float pivot = a[from + chosen * n], factor = pivot == 0f ? 0f : a[from + row * n] / pivot;      // a column of zeros: the determinant is 0 already
        next[i] = a[from + row * n + column + 1] - factor * a[from + chosen * n + column + 1];
    }
}
