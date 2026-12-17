using ILGPU;
using ILGPU.Runtime;

namespace SpawnDev.ILGPU.ML.Kernels;

/// <summary>
/// Matrix multiplies for Wasm, where a "thread" is a call on a CPU worker: one thread per row and block of 8 columns, 8 sums in registers, the second matrix read 8
/// neighbours at a time. No groups: the GPU kernels this stands in for share tiles among 256-thread groups, and Wasm has to emulate those groups and their barriers.
/// Every output is the same products in the same order as those kernels', so the results are the same bits. Several stores a thread: not for WebGL.
/// </summary>
internal sealed class WasmGemm(Accelerator accelerator)
{
    /// <summary>False: Wasm takes the GPU routes (A/B and tests).</summary>
    public static bool Enabled { get; set; } = true;

    public static bool Applies(Accelerator accelerator) => Enabled && accelerator.AcceleratorType == AcceleratorType.Wasm;

    private const int Cols = 8;
    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int, int, int>? _gemm;
    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int, int, int, int>? _linear;

    /// <summary>C[batch, M, N] = A[batch, M, K] x B[batch, K, N].</summary>
    public void Multiply(ArrayView1D<float, Stride1D.Dense> A, ArrayView1D<float, Stride1D.Dense> B, ArrayView1D<float, Stride1D.Dense> C, int batch, int M, int K, int N)
    {
        _gemm ??= accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int, int, int>(GemmImpl);
        _gemm(batch * M * ((N + Cols - 1) / Cols), A, B, C, M, K, N);
    }

    /// <summary>C[M, N] = activation(A[M, K] x B[K, N] + bias[N]); <paramref name="activation"/> as <see cref="FusedLinearKernel.FusedActivateSum"/>: 0, 1, 2, 5.</summary>
    public void Linear(ArrayView1D<float, Stride1D.Dense> A, ArrayView1D<float, Stride1D.Dense> B, ArrayView1D<float, Stride1D.Dense> bias, ArrayView1D<float, Stride1D.Dense> C,
        int M, int K, int N, int activation)
    {
        _linear ??= accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>,
            ArrayView1D<float, Stride1D.Dense>, int, int, int, int>(LinearImpl);
        _linear(M * ((N + Cols - 1) / Cols), A, B, bias, C, M, K, N, activation);
    }

    private static void GemmImpl(Index1D i, ArrayView1D<float, Stride1D.Dense> A, ArrayView1D<float, Stride1D.Dense> B, ArrayView1D<float, Stride1D.Dense> C, int M, int K, int N)
    {
        int blocks = (N + Cols - 1) / Cols, ii = i, r = ii / blocks, n0 = (ii - r * blocks) * Cols;
        int batch = r / M, row = r - batch * M;
        int a = (batch * M + row) * K, w = batch * K * N + n0, o = (batch * M + row) * N + n0;
        if (n0 + Cols <= N)
        {
            float c0 = 0f; float c1 = 0f; float c2 = 0f; float c3 = 0f; float c4 = 0f; float c5 = 0f; float c6 = 0f; float c7 = 0f;
            for (int k = 0; k < K; k++)
            {
                float x = A[a + k];
                c0 = float.MultiplyAddEstimate(x, B[w + 0], c0);
                c1 = float.MultiplyAddEstimate(x, B[w + 1], c1);
                c2 = float.MultiplyAddEstimate(x, B[w + 2], c2);
                c3 = float.MultiplyAddEstimate(x, B[w + 3], c3);
                c4 = float.MultiplyAddEstimate(x, B[w + 4], c4);
                c5 = float.MultiplyAddEstimate(x, B[w + 5], c5);
                c6 = float.MultiplyAddEstimate(x, B[w + 6], c6);
                c7 = float.MultiplyAddEstimate(x, B[w + 7], c7);
                w += N;
            }
            C[o + 0] = c0;
            C[o + 1] = c1;
            C[o + 2] = c2;
            C[o + 3] = c3;
            C[o + 4] = c4;
            C[o + 5] = c5;
            C[o + 6] = c6;
            C[o + 7] = c7;
            return;
        }
        for (int j = 0; j < N - n0; j++)
        {
            float c = 0f;
            for (int k = 0; k < K; k++) c = float.MultiplyAddEstimate(A[a + k], B[w + k * N + j], c);
            C[o + j] = c;
        }
    }

    private static void LinearImpl(Index1D i, ArrayView1D<float, Stride1D.Dense> A, ArrayView1D<float, Stride1D.Dense> B, ArrayView1D<float, Stride1D.Dense> bias,
        ArrayView1D<float, Stride1D.Dense> C, int M, int K, int N, int activation)
    {
        int blocks = (N + Cols - 1) / Cols, ii = i, row = ii / blocks, n0 = (ii - row * blocks) * Cols;
        int a = row * K, w = n0, o = row * N + n0;
        if (n0 + Cols <= N)
        {
            float c0 = 0f; float c1 = 0f; float c2 = 0f; float c3 = 0f; float c4 = 0f; float c5 = 0f; float c6 = 0f; float c7 = 0f;
            for (int k = 0; k < K; k++)
            {
                float x = A[a + k];
                c0 = float.MultiplyAddEstimate(x, B[w + 0], c0);
                c1 = float.MultiplyAddEstimate(x, B[w + 1], c1);
                c2 = float.MultiplyAddEstimate(x, B[w + 2], c2);
                c3 = float.MultiplyAddEstimate(x, B[w + 3], c3);
                c4 = float.MultiplyAddEstimate(x, B[w + 4], c4);
                c5 = float.MultiplyAddEstimate(x, B[w + 5], c5);
                c6 = float.MultiplyAddEstimate(x, B[w + 6], c6);
                c7 = float.MultiplyAddEstimate(x, B[w + 7], c7);
                w += N;
            }
            C[o + 0] = FusedLinearKernel.FusedActivateSum(c0 + bias[n0 + 0], activation);
            C[o + 1] = FusedLinearKernel.FusedActivateSum(c1 + bias[n0 + 1], activation);
            C[o + 2] = FusedLinearKernel.FusedActivateSum(c2 + bias[n0 + 2], activation);
            C[o + 3] = FusedLinearKernel.FusedActivateSum(c3 + bias[n0 + 3], activation);
            C[o + 4] = FusedLinearKernel.FusedActivateSum(c4 + bias[n0 + 4], activation);
            C[o + 5] = FusedLinearKernel.FusedActivateSum(c5 + bias[n0 + 5], activation);
            C[o + 6] = FusedLinearKernel.FusedActivateSum(c6 + bias[n0 + 6], activation);
            C[o + 7] = FusedLinearKernel.FusedActivateSum(c7 + bias[n0 + 7], activation);
            return;
        }
        for (int j = 0; j < N - n0; j++)
        {
            float c = 0f;
            for (int k = 0; k < K; k++) c = float.MultiplyAddEstimate(A[a + k], B[w + k * N + j], c);
            C[o + j] = FusedLinearKernel.FusedActivateSum(c + bias[n0 + j], activation);
        }
    }
}
