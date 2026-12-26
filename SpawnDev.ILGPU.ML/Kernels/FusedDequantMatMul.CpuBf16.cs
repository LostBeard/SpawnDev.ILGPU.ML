using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
using ILGPU;
using ILGPU.Runtime;

namespace SpawnDev.ILGPU.ML.Kernels;

/// <summary>
/// BF16 weights on the CPU backends (2026-12-26, Joshua Bredwell + Kira Bredwell). Gemma 4 E2B keeps one weight in BF16
/// (per_layer_model_proj, [K 1536][N 8960], a native low-p tensor read by MatMulKernel.MatMulLowPWeight). On Velocity that
/// generic kernel made it ~half of a 784-token one-pass prefill (~6.5 s of ~13). Here: exact f32 math (bf16 -> f32 is a 16-bit
/// shift), no int8 rounding. Each part takes 32 output columns, widens that [K][32] slice once into a per-thread f32 buffer
/// (K·128 bytes, L2-sized for K up to ~2k), then runs the activation rows through it two at a time (8 FMA accumulators).
/// </summary>
public partial class FusedDequantMatMul
{
    [ThreadStatic] private static float[]? _bf16Cols;
    private const int Bf16Tile = 32;

    /// <summary>GGUF_CPU_BF16=0 turns the host BF16 matmul off (back to the generic low-p kernel).</summary>
    public static bool EnableCpuBf16 = Environment.GetEnvironmentVariable("GGUF_CPU_BF16") != "0";

    /// <summary>C[M][N] = A[M][K] (f32) × B[K][N] (bf16), f32 accumulate, on the host. False = the device kernel.</summary>
    public static unsafe bool TryCpuMatMulBf16(ArrayView1D<float, Stride1D.Dense> a, ArrayView1D<BFloat16, Stride1D.Dense> b,
        ArrayView1D<float, Stride1D.Dense> c, int M, int K, int N)
    {
        if (!EnableCpuSimd || !EnableCpuBf16 || !Avx2.IsSupported || !Fma.IsSupported) return false;
        if (M <= 0 || K <= 0 || N % Bf16Tile != 0 || K > 1 << 16) return false;
        if (a.Length < (long)M * K || b.Length < (long)K * N || c.Length < (long)M * N) return false;
        var acc = ((IArrayView)a).Buffer.Accelerator;
        if (acc.AcceleratorType is not (AcceleratorType.CPU or AcceleratorType.Velocity)) return false;

        // Kernels queued before this one may still be writing the input: the host reads it directly.
        long t0 = System.Diagnostics.Stopwatch.GetTimestamp();
        acc.Synchronize();
        long t1 = System.Diagnostics.Stopwatch.GetTimestamp();
        CpuSyncTicks += t1 - t0; CpuCalls++; CpuRows += N;

        nint A = (nint)a.AsContiguous().LoadEffectiveAddressAsPtr();
        nint B = (nint)b.AsContiguous().LoadEffectiveAddressAsPtr();
        nint C = (nint)c.AsContiguous().LoadEffectiveAddressAsPtr();
        int tiles = N / Bf16Tile;
        var pool = CpuPool.Value;
        int parts = Math.Max(1, Math.Min(tiles, pool.Threads * CpuChunksPerThread)), chunk = (tiles + parts - 1) / parts;
        parts = (tiles + chunk - 1) / chunk;
        pool.Run(parts, p =>
        {
            var buf = _bf16Cols;
            if (buf == null || buf.Length < K * Bf16Tile) _bf16Cols = buf = new float[K * Bf16Tile];
            fixed (float* wf = buf)
            {
                float* x = (float*)A, o = (float*)C;
                ushort* w = (ushort*)B;
                int t1 = Math.Min(tiles, (p + 1) * chunk);
                for (int t = p * chunk; t < t1; t++)
                {
                    int n0 = t * Bf16Tile;
                    // widen B[:, n0..n0+32) to f32, row k at wf + 32·k
                    for (int k = 0; k < K; k++)
                    {
                        ushort* s = w + (long)k * N + n0; float* d = wf + k * Bf16Tile;
                        for (int j = 0; j < Bf16Tile; j += 8)
                            Avx.Store(d + j, Avx2.ShiftLeftLogical(Avx2.ConvertToVector256Int32(s + j), 16).AsSingle());
                    }
                    int m = 0;
                    for (; m + 2 <= M; m += 2) Bf16Tile2(wf, x + (long)m * K, x + (long)(m + 1) * K, K, o + (long)m * N + n0, o + (long)(m + 1) * N + n0);
                    if (m < M) Bf16Tile1(wf, x + (long)m * K, K, o + (long)m * N + n0);
                }
            }
        });
        CpuDotTicks += System.Diagnostics.Stopwatch.GetTimestamp() - t1;
        return true;
    }

    // Two activation rows against a widened [K][32] slice: 32 outputs each.
    private static unsafe void Bf16Tile2(float* wf, float* x0, float* x1, int k, float* o0, float* o1)
    {
        var a0 = Vector256<float>.Zero; var a1 = a0; var a2 = a0; var a3 = a0; var b0 = a0; var b1 = a0; var b2 = a0; var b3 = a0;
        for (int i = 0; i < k; i++)
        {
            float* r = wf + i * Bf16Tile;
            var w0 = Avx.LoadVector256(r); var w1 = Avx.LoadVector256(r + 8); var w2 = Avx.LoadVector256(r + 16); var w3 = Avx.LoadVector256(r + 24);
            var s = Vector256.Create(x0[i]); var u = Vector256.Create(x1[i]);
            a0 = Fma.MultiplyAdd(w0, s, a0); a1 = Fma.MultiplyAdd(w1, s, a1); a2 = Fma.MultiplyAdd(w2, s, a2); a3 = Fma.MultiplyAdd(w3, s, a3);
            b0 = Fma.MultiplyAdd(w0, u, b0); b1 = Fma.MultiplyAdd(w1, u, b1); b2 = Fma.MultiplyAdd(w2, u, b2); b3 = Fma.MultiplyAdd(w3, u, b3);
        }
        Avx.Store(o0, a0); Avx.Store(o0 + 8, a1); Avx.Store(o0 + 16, a2); Avx.Store(o0 + 24, a3);
        Avx.Store(o1, b0); Avx.Store(o1 + 8, b1); Avx.Store(o1 + 16, b2); Avx.Store(o1 + 24, b3);
    }

    private static unsafe void Bf16Tile1(float* wf, float* x0, int k, float* o0)
    {
        var a0 = Vector256<float>.Zero; var a1 = a0; var a2 = a0; var a3 = a0;
        for (int i = 0; i < k; i++)
        {
            float* r = wf + i * Bf16Tile;
            var s = Vector256.Create(x0[i]);
            a0 = Fma.MultiplyAdd(Avx.LoadVector256(r), s, a0); a1 = Fma.MultiplyAdd(Avx.LoadVector256(r + 8), s, a1);
            a2 = Fma.MultiplyAdd(Avx.LoadVector256(r + 16), s, a2); a3 = Fma.MultiplyAdd(Avx.LoadVector256(r + 24), s, a3);
        }
        Avx.Store(o0, a0); Avx.Store(o0 + 8, a1); Avx.Store(o0 + 16, a2); Avx.Store(o0 + 24, a3);
    }
}
