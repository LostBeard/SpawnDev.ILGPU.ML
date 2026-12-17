using ILGPU;
using ILGPU.Runtime;

namespace SpawnDev.ILGPU.ML.Kernels;

/// <summary>
/// Matrix multiplies for Wasm, where a "thread" is a call on a CPU worker: one thread per row and block of 32 columns, the second matrix read 32
/// neighbours at a time. No groups: the GPU kernels this stands in for share tiles among 256-thread groups, and Wasm has to emulate those groups and their barriers.
/// Every output is the same products in the same order as those kernels', so the results are the same bits. Several stores a thread: not for WebGL.
/// </summary>
internal sealed class WasmGemm(Accelerator accelerator)
{
    /// <summary>False: Wasm takes the GPU routes (A/B and tests).</summary>
    public static bool Enabled { get; set; } = true;

    public static bool Applies(Accelerator accelerator) => Enabled && accelerator.AcceleratorType == AcceleratorType.Wasm;

    /// <summary>
    /// 32 sums side by side: ILGPU (5.4.82) joins neighbouring sums of one thread into 4-wide vector instructions, and a loop needs several of those in flight to hide an
    /// addition's latency. It also uses whole cache lines of B, whose rows compete for the same cache sets when they lie a multiple of 4 KB apart (Data, 2026-12-17:
    /// 512^3 25 ms at 8 columns without vectors, 9-10 ms at 32 with them).
    /// </summary>
    private const int Cols = 32;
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
        int a = (batch * M + row) * K, w0 = batch * K * N + n0, o = (batch * M + row) * N + n0;
        if (n0 + Cols <= N)
        {
            float c0 = 0f; float c1 = 0f; float c2 = 0f; float c3 = 0f; float c4 = 0f; float c5 = 0f; float c6 = 0f; float c7 = 0f;
            float c8 = 0f; float c9 = 0f; float c10 = 0f; float c11 = 0f; float c12 = 0f; float c13 = 0f; float c14 = 0f; float c15 = 0f;
            float c16 = 0f; float c17 = 0f; float c18 = 0f; float c19 = 0f; float c20 = 0f; float c21 = 0f; float c22 = 0f; float c23 = 0f;
            float c24 = 0f; float c25 = 0f; float c26 = 0f; float c27 = 0f; float c28 = 0f; float c29 = 0f; float c30 = 0f; float c31 = 0f;
            int w = w0;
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
                c8 = float.MultiplyAddEstimate(x, B[w + 8], c8);
                c9 = float.MultiplyAddEstimate(x, B[w + 9], c9);
                c10 = float.MultiplyAddEstimate(x, B[w + 10], c10);
                c11 = float.MultiplyAddEstimate(x, B[w + 11], c11);
                c12 = float.MultiplyAddEstimate(x, B[w + 12], c12);
                c13 = float.MultiplyAddEstimate(x, B[w + 13], c13);
                c14 = float.MultiplyAddEstimate(x, B[w + 14], c14);
                c15 = float.MultiplyAddEstimate(x, B[w + 15], c15);
                c16 = float.MultiplyAddEstimate(x, B[w + 16], c16);
                c17 = float.MultiplyAddEstimate(x, B[w + 17], c17);
                c18 = float.MultiplyAddEstimate(x, B[w + 18], c18);
                c19 = float.MultiplyAddEstimate(x, B[w + 19], c19);
                c20 = float.MultiplyAddEstimate(x, B[w + 20], c20);
                c21 = float.MultiplyAddEstimate(x, B[w + 21], c21);
                c22 = float.MultiplyAddEstimate(x, B[w + 22], c22);
                c23 = float.MultiplyAddEstimate(x, B[w + 23], c23);
                c24 = float.MultiplyAddEstimate(x, B[w + 24], c24);
                c25 = float.MultiplyAddEstimate(x, B[w + 25], c25);
                c26 = float.MultiplyAddEstimate(x, B[w + 26], c26);
                c27 = float.MultiplyAddEstimate(x, B[w + 27], c27);
                c28 = float.MultiplyAddEstimate(x, B[w + 28], c28);
                c29 = float.MultiplyAddEstimate(x, B[w + 29], c29);
                c30 = float.MultiplyAddEstimate(x, B[w + 30], c30);
                c31 = float.MultiplyAddEstimate(x, B[w + 31], c31);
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
            C[o + 8] = c8;
            C[o + 9] = c9;
            C[o + 10] = c10;
            C[o + 11] = c11;
            C[o + 12] = c12;
            C[o + 13] = c13;
            C[o + 14] = c14;
            C[o + 15] = c15;
            C[o + 16] = c16;
            C[o + 17] = c17;
            C[o + 18] = c18;
            C[o + 19] = c19;
            C[o + 20] = c20;
            C[o + 21] = c21;
            C[o + 22] = c22;
            C[o + 23] = c23;
            C[o + 24] = c24;
            C[o + 25] = c25;
            C[o + 26] = c26;
            C[o + 27] = c27;
            C[o + 28] = c28;
            C[o + 29] = c29;
            C[o + 30] = c30;
            C[o + 31] = c31;
            return;
        }
        int n = n0;
        for (; n + 8 <= N; n += 8)
        {
            float c0 = 0f; float c1 = 0f; float c2 = 0f; float c3 = 0f; float c4 = 0f; float c5 = 0f; float c6 = 0f; float c7 = 0f;
            int w = w0 + (n - n0);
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
            int q = o + (n - n0);
            C[q + 0] = c0;
            C[q + 1] = c1;
            C[q + 2] = c2;
            C[q + 3] = c3;
            C[q + 4] = c4;
            C[q + 5] = c5;
            C[q + 6] = c6;
            C[q + 7] = c7;
        }
        for (; n < N; n++)
        {
            float c = 0f;
            for (int k = 0; k < K; k++) c = float.MultiplyAddEstimate(A[a + k], B[w0 + (n - n0) + k * N], c);
            C[o + (n - n0)] = c;
        }
    }

    private static void LinearImpl(Index1D i, ArrayView1D<float, Stride1D.Dense> A, ArrayView1D<float, Stride1D.Dense> B, ArrayView1D<float, Stride1D.Dense> bias,
        ArrayView1D<float, Stride1D.Dense> C, int M, int K, int N, int activation)
    {
        int blocks = (N + Cols - 1) / Cols, ii = i, row = ii / blocks, n0 = (ii - row * blocks) * Cols;
        int a = row * K, w0 = n0, o = row * N + n0;
        if (n0 + Cols <= N)
        {
            float c0 = 0f; float c1 = 0f; float c2 = 0f; float c3 = 0f; float c4 = 0f; float c5 = 0f; float c6 = 0f; float c7 = 0f;
            float c8 = 0f; float c9 = 0f; float c10 = 0f; float c11 = 0f; float c12 = 0f; float c13 = 0f; float c14 = 0f; float c15 = 0f;
            float c16 = 0f; float c17 = 0f; float c18 = 0f; float c19 = 0f; float c20 = 0f; float c21 = 0f; float c22 = 0f; float c23 = 0f;
            float c24 = 0f; float c25 = 0f; float c26 = 0f; float c27 = 0f; float c28 = 0f; float c29 = 0f; float c30 = 0f; float c31 = 0f;
            int w = w0;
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
                c8 = float.MultiplyAddEstimate(x, B[w + 8], c8);
                c9 = float.MultiplyAddEstimate(x, B[w + 9], c9);
                c10 = float.MultiplyAddEstimate(x, B[w + 10], c10);
                c11 = float.MultiplyAddEstimate(x, B[w + 11], c11);
                c12 = float.MultiplyAddEstimate(x, B[w + 12], c12);
                c13 = float.MultiplyAddEstimate(x, B[w + 13], c13);
                c14 = float.MultiplyAddEstimate(x, B[w + 14], c14);
                c15 = float.MultiplyAddEstimate(x, B[w + 15], c15);
                c16 = float.MultiplyAddEstimate(x, B[w + 16], c16);
                c17 = float.MultiplyAddEstimate(x, B[w + 17], c17);
                c18 = float.MultiplyAddEstimate(x, B[w + 18], c18);
                c19 = float.MultiplyAddEstimate(x, B[w + 19], c19);
                c20 = float.MultiplyAddEstimate(x, B[w + 20], c20);
                c21 = float.MultiplyAddEstimate(x, B[w + 21], c21);
                c22 = float.MultiplyAddEstimate(x, B[w + 22], c22);
                c23 = float.MultiplyAddEstimate(x, B[w + 23], c23);
                c24 = float.MultiplyAddEstimate(x, B[w + 24], c24);
                c25 = float.MultiplyAddEstimate(x, B[w + 25], c25);
                c26 = float.MultiplyAddEstimate(x, B[w + 26], c26);
                c27 = float.MultiplyAddEstimate(x, B[w + 27], c27);
                c28 = float.MultiplyAddEstimate(x, B[w + 28], c28);
                c29 = float.MultiplyAddEstimate(x, B[w + 29], c29);
                c30 = float.MultiplyAddEstimate(x, B[w + 30], c30);
                c31 = float.MultiplyAddEstimate(x, B[w + 31], c31);
                w += N;
            }
            C[o + 0] = c0 + bias[n0 + 0];
            C[o + 1] = c1 + bias[n0 + 1];
            C[o + 2] = c2 + bias[n0 + 2];
            C[o + 3] = c3 + bias[n0 + 3];
            C[o + 4] = c4 + bias[n0 + 4];
            C[o + 5] = c5 + bias[n0 + 5];
            C[o + 6] = c6 + bias[n0 + 6];
            C[o + 7] = c7 + bias[n0 + 7];
            C[o + 8] = c8 + bias[n0 + 8];
            C[o + 9] = c9 + bias[n0 + 9];
            C[o + 10] = c10 + bias[n0 + 10];
            C[o + 11] = c11 + bias[n0 + 11];
            C[o + 12] = c12 + bias[n0 + 12];
            C[o + 13] = c13 + bias[n0 + 13];
            C[o + 14] = c14 + bias[n0 + 14];
            C[o + 15] = c15 + bias[n0 + 15];
            C[o + 16] = c16 + bias[n0 + 16];
            C[o + 17] = c17 + bias[n0 + 17];
            C[o + 18] = c18 + bias[n0 + 18];
            C[o + 19] = c19 + bias[n0 + 19];
            C[o + 20] = c20 + bias[n0 + 20];
            C[o + 21] = c21 + bias[n0 + 21];
            C[o + 22] = c22 + bias[n0 + 22];
            C[o + 23] = c23 + bias[n0 + 23];
            C[o + 24] = c24 + bias[n0 + 24];
            C[o + 25] = c25 + bias[n0 + 25];
            C[o + 26] = c26 + bias[n0 + 26];
            C[o + 27] = c27 + bias[n0 + 27];
            C[o + 28] = c28 + bias[n0 + 28];
            C[o + 29] = c29 + bias[n0 + 29];
            C[o + 30] = c30 + bias[n0 + 30];
            C[o + 31] = c31 + bias[n0 + 31];
            if (activation != 0) for (int j = 0; j < Cols; j++) C[o + j] = FusedLinearKernel.FusedActivateSum(C[o + j], activation);   // one copy of its code
            return;
        }
        int n = n0;
        for (; n + 8 <= N; n += 8)
        {
            float c0 = 0f; float c1 = 0f; float c2 = 0f; float c3 = 0f; float c4 = 0f; float c5 = 0f; float c6 = 0f; float c7 = 0f;
            int w = w0 + (n - n0);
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
            int q = o + (n - n0);
            C[q + 0] = c0 + bias[n + 0];
            C[q + 1] = c1 + bias[n + 1];
            C[q + 2] = c2 + bias[n + 2];
            C[q + 3] = c3 + bias[n + 3];
            C[q + 4] = c4 + bias[n + 4];
            C[q + 5] = c5 + bias[n + 5];
            C[q + 6] = c6 + bias[n + 6];
            C[q + 7] = c7 + bias[n + 7];
            if (activation != 0) for (int j = 0; j < 8; j++) C[q + j] = FusedLinearKernel.FusedActivateSum(C[q + j], activation);
        }
        for (; n < N; n++)
        {
            float c = 0f;
            for (int k = 0; k < K; k++) c = float.MultiplyAddEstimate(A[a + k], B[w0 + (n - n0) + k * N], c);
            C[o + (n - n0)] = FusedLinearKernel.FusedActivateSum(c + bias[n], activation);
        }
    }
}
