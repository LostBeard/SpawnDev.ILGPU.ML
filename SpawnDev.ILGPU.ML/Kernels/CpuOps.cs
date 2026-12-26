using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
using ILGPU;
using ILGPU.Runtime;

namespace SpawnDev.ILGPU.ML.Kernels;

/// <summary>
/// The small ops of a decode step in hand-written SIMD on the host (2026-12-25 overnight, Joshua Bredwell + Kira Bredwell).
/// On CPU and Velocity the device buffers ARE host memory, so an op on a 1,536-wide vector is a few microseconds of AVX2 on the
/// caller's thread; as a Velocity kernel it costs ~60-300 us of dispatch, ~600 times a token (velbench Release profile: the
/// matmuls were ~44 ms/token and these ~120). Each kernel class calls the matching Try* first; false = not applicable, the
/// kernel runs as before. Math mirrors the kernels' own per-row reference implementations. GGUF_CPU_OPS=0 turns it off.
/// </summary>
public static class CpuOps
{
    public static bool Enable = Environment.GetEnvironmentVariable("GGUF_CPU_OPS") != "0";

    /// <summary>Calls per op name, for a benchmark to confirm the path is taken. Null = off.</summary>
    public static Dictionary<string, long>? Hits;

    public static bool Applies(Accelerator acc) =>
        Enable && acc.AcceleratorType is AcceleratorType.CPU or AcceleratorType.Velocity && Avx2.IsSupported && Fma.IsSupported;

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static unsafe float* P(ArrayView1D<float, Stride1D.Dense> v) => (float*)v.AsContiguous().LoadEffectiveAddressAsPtr();

    private static void Hit(string op)
    {
        if (Hits is { } h) { h.TryGetValue(op, out var n); h[op] = n + 1; }
    }

    // Sum of squares of n floats (4 independent accumulators, then double for the final add).
    private static unsafe double SumSq(float* x, int n)
    {
        int i = 0;
        var a0 = Vector256<float>.Zero; var a1 = a0; var a2 = a0; var a3 = a0;
        for (; i + 32 <= n; i += 32)
        {
            var v0 = Avx.LoadVector256(x + i); var v1 = Avx.LoadVector256(x + i + 8);
            var v2 = Avx.LoadVector256(x + i + 16); var v3 = Avx.LoadVector256(x + i + 24);
            a0 = Fma.MultiplyAdd(v0, v0, a0); a1 = Fma.MultiplyAdd(v1, v1, a1);
            a2 = Fma.MultiplyAdd(v2, v2, a2); a3 = Fma.MultiplyAdd(v3, v3, a3);
        }
        for (; i + 8 <= n; i += 8) { var v = Avx.LoadVector256(x + i); a0 = Fma.MultiplyAdd(v, v, a0); }
        var s = Avx.Add(Avx.Add(a0, a1), Avx.Add(a2, a3));
        double sum = 0;
        for (int k = 0; k < 8; k++) sum += s.GetElement(k);
        for (; i < n; i++) sum += (double)x[i] * x[i];
        return sum;
    }

    // y = x * inv * (w or 1)
    private static unsafe void Scale(float* x, float* y, float* w, int n, float inv)
    {
        int i = 0;
        var vi = Vector256.Create(inv);
        if (w != null)
        {
            for (; i + 8 <= n; i += 8) Avx.Store(y + i, Avx.Multiply(Avx.Multiply(Avx.LoadVector256(x + i), vi), Avx.LoadVector256(w + i)));
            for (; i < n; i++) y[i] = x[i] * inv * w[i];
        }
        else
        {
            for (; i + 8 <= n; i += 8) Avx.Store(y + i, Avx.Multiply(Avx.LoadVector256(x + i), vi));
            for (; i < n; i++) y[i] = x[i] * inv;
        }
    }

    /// <summary>RMSNorm [rows, C]: y = x / sqrt(mean(x²) + eps) · w (w ignored when hasWeight == 0). See RMSNormRowImpl.</summary>
    public static unsafe bool TryRmsNorm(Accelerator acc, ArrayView1D<float, Stride1D.Dense> input, ArrayView1D<float, Stride1D.Dense> output,
        ArrayView1D<float, Stride1D.Dense> weight, int rows, int C, float eps, int hasWeight)
    {
        if (!Applies(acc) || rows <= 0 || C <= 0) return false;
        acc.Synchronize();   // earlier kernels may still be writing the input
        float* x = P(input), y = P(output), w = hasWeight != 0 ? P(weight) : null;
        for (int r = 0; r < rows; r++)
        {
            float* xr = x + (long)r * C;
            float inv = 1f / MathF.Sqrt((float)(SumSq(xr, C) / C) + eps);
            Scale(xr, y + (long)r * C, w, C, inv);
        }
        Hit("RMSNorm");
        return true;
    }

    // ── elementwise ──

    /// <summary>body(start, end) over [0, n): on the caller alone when n is small, else split across the shared pool.</summary>
    private static void For(int n, int serialBelow, Action<int, int> body)
    {
        if (n < serialBelow) { body(0, n); return; }
        var pool = FusedDequantMatMul.SharedCpuPool;
        int parts = Math.Min(pool.Threads * 2, (n + 1023) / 1024), chunk = (n + parts - 1) / parts;
        pool.Run(parts, c => { int s = c * chunk; body(s, Math.Min(n, s + chunk)); });
    }

    /// <summary>output = a + b (no broadcast).</summary>
    public static unsafe bool TryAdd(Accelerator acc, ArrayView1D<float, Stride1D.Dense> a, ArrayView1D<float, Stride1D.Dense> b,
        ArrayView1D<float, Stride1D.Dense> output, int n)
    {
        if (!Applies(acc) || n <= 0) return false;
        acc.Synchronize();
        nint A = (nint)P(a), B = (nint)P(b), O = (nint)P(output);
        For(n, 1 << 16, (s, e) =>
        {
            float* pa = (float*)A, pb = (float*)B, po = (float*)O;
            int i = s;
            for (; i + 8 <= e; i += 8) Avx.Store(po + i, Avx.Add(Avx.LoadVector256(pa + i), Avx.LoadVector256(pb + i)));
            for (; i < e; i++) po[i] = pa[i] + pb[i];
        });
        Hit("Add");
        return true;
    }

    /// <summary>output = a * b (no broadcast).</summary>
    public static unsafe bool TryMul(Accelerator acc, ArrayView1D<float, Stride1D.Dense> a, ArrayView1D<float, Stride1D.Dense> b,
        ArrayView1D<float, Stride1D.Dense> output, int n)
    {
        if (!Applies(acc) || n <= 0) return false;
        acc.Synchronize();
        nint A = (nint)P(a), B = (nint)P(b), O = (nint)P(output);
        For(n, 1 << 16, (s, e) =>
        {
            float* pa = (float*)A, pb = (float*)B, po = (float*)O;
            int i = s;
            for (; i + 8 <= e; i += 8) Avx.Store(po + i, Avx.Multiply(Avx.LoadVector256(pa + i), Avx.LoadVector256(pb + i)));
            for (; i < e; i++) po[i] = pa[i] * pb[i];
        });
        Hit("Mul");
        return true;
    }

    /// <summary>output[i] = input[i] * scale[i % C].</summary>
    public static unsafe bool TryBroadcastMul(Accelerator acc, ArrayView1D<float, Stride1D.Dense> input, ArrayView1D<float, Stride1D.Dense> scale,
        ArrayView1D<float, Stride1D.Dense> output, int total, int C)
    {
        if (!Applies(acc) || total <= 0 || C <= 0 || total % C != 0) return false;
        acc.Synchronize();
        float* x = P(input), s = P(scale), y = P(output);
        if (C == 1)
        {
            float k = s[0]; var vk = Vector256.Create(k);
            int i = 0;
            for (; i + 8 <= total; i += 8) Avx.Store(y + i, Avx.Multiply(Avx.LoadVector256(x + i), vk));
            for (; i < total; i++) y[i] = x[i] * k;
        }
        else
            for (long r = 0; r < total; r += C)
            {
                int i = 0;
                for (; i + 8 <= C; i += 8) Avx.Store(y + r + i, Avx.Multiply(Avx.LoadVector256(x + r + i), Avx.LoadVector256(s + i)));
                for (; i < C; i++) y[r + i] = x[r + i] * s[i];
            }
        Hit("BroadcastMul");
        return true;
    }

    /// <summary>data[i] += bias[i % C], in place.</summary>
    public static unsafe bool TryAddBias(Accelerator acc, ArrayView1D<float, Stride1D.Dense> data, ArrayView1D<float, Stride1D.Dense> bias, int total, int C)
    {
        if (!Applies(acc) || total <= 0 || C <= 0 || total % C != 0) return false;
        acc.Synchronize();
        float* d = P(data), b = P(bias);
        for (long r = 0; r < total; r += C)
        {
            int i = 0;
            if (C == 1) { float k = b[0]; for (; i < total; i++) d[i] += k; break; }
            for (; i + 8 <= C; i += 8) Avx.Store(d + r + i, Avx.Add(Avx.LoadVector256(d + r + i), Avx.LoadVector256(b + i)));
            for (; i < C; i++) d[r + i] += b[i];
        }
        Hit("AddBias");
        return true;
    }

    /// <summary>output = act(input) with the kernels' own device function (Trellis2.KernelMath.Activate: 1 SiLU, 2 GELU tanh,
    /// 3 GELU erf), so the numbers match the Velocity kernel's. Scalar Exp, so wide calls are split across the pool.</summary>
    public static unsafe bool TryActivate(Accelerator acc, ArrayView1D<float, Stride1D.Dense> input, ArrayView1D<float, Stride1D.Dense> output, int n, int act, string name)
    {
        if (!Applies(acc) || n <= 0) return false;
        acc.Synchronize();
        nint X = (nint)P(input), Y = (nint)P(output);
        For(n, 2048, (s, e) =>
        {
            float* x = (float*)X, y = (float*)Y;
            if (act == 4)   // ElementWiseKernels.GELUImpl: the erf GELU with its own ±10 early-outs
                for (int i = s; i < e; i++) { float v = x[i]; y[i] = v > 10f ? v : v < -10f ? 0f : Trellis2.KernelMath.Activate(v, 3); }
            else
                for (int i = s; i < e; i++) y[i] = Trellis2.KernelMath.Activate(x[i], act);
        });
        Hit(name);
        return true;
    }

    /// <summary>RoPE over [rows, D] (RoPEKernel.RoPEImpl's math, same float expression order): row r is at position
    /// r / rowsPerPos + startPos; the first rotDim dims rotate in pairs (NeoX: i, i + half; GPT-J: 2i, 2i + 1), the rest pass
    /// through. cos/sin are computed once per position, not once per element. Safe in place (each pair is read before written).</summary>
    public static unsafe bool TryRoPE(Accelerator acc, ArrayView1D<float, Stride1D.Dense> input, ArrayView1D<float, Stride1D.Dense> output,
        int rows, int D, int startPos, float ropeBase, int rotDim, bool interleaved, int rowsPerPos, ArrayView1D<float, Stride1D.Dense>? freqFactors)
    {
        if (!Applies(acc) || rows <= 0 || rowsPerPos <= 0 || rotDim <= 0 || rotDim > D || (rotDim & 1) != 0) return false;
        acc.Synchronize();
        float* x = P(input), y = P(output), ffp = freqFactors.HasValue ? P(freqFactors.Value) : null;
        // A prompt in one pass (2026-12-26): the positions go over the pool, whole positions per part, each part computing its
        // own cos/sin with the same math (bit-identical). On one thread this was ~0.39 s of a 784-token E2B prefill. Decode
        // (one position) stays on the caller.
        int positions = (rows + rowsPerPos - 1) / rowsPerPos;
        if (positions >= 16)
        {
            nint X = (nint)x, Y = (nint)y, FF = (nint)ffp;
            var pool = FusedDequantMatMul.SharedCpuPool;
            int parts = Math.Min(positions, pool.Threads * 2), chunk = (positions + parts - 1) / parts;
            parts = (positions + chunk - 1) / chunk;
            pool.Run(parts, c =>
            {
                int r0 = c * chunk * rowsPerPos, r1 = Math.Min(rows, (c + 1) * chunk * rowsPerPos);
                RoPERows((float*)X, (float*)Y, (float*)FF, r0, r1, D, startPos, ropeBase, rotDim, interleaved, rowsPerPos);
            });
        }
        else RoPERows(x, y, ffp, 0, rows, D, startPos, ropeBase, rotDim, interleaved, rowsPerPos);
        Hit("RoPE");
        return true;
    }

    // RoPE on rows [r0, r1): the original single-thread loop, now over a range.
    private static unsafe void RoPERows(float* x, float* y, float* ffp, int r0, int r1, int D, int startPos, float ropeBase, int rotDim,
        bool interleaved, int rowsPerPos)
    {
        int half = rotDim / 2;
        float* cs = stackalloc float[half];
        float* sn = stackalloc float[half];
        int lastPos = int.MinValue;
        // for (int r = 0; r < rows; r++)
        for (int r = r0; r < r1; r++)
        {
            int pos = r / rowsPerPos + startPos;
            if (pos != lastPos)
            {
                for (int i = 0; i < half; i++)
                {
                    float freqExp = 2f * i / (float)rotDim;
                    float invFreq = 1f / MathF.Pow(ropeBase, freqExp);
                    float ff = ffp != null ? ffp[i] : 1f;
                    float theta = pos * invFreq / ff;
                    cs[i] = MathF.Cos(theta); sn[i] = MathF.Sin(theta);
                }
                lastPos = pos;
            }
            float* xr = x + (long)r * D, yr = y + (long)r * D;
            for (int i = 0; i < half; i++)
            {
                int i0 = interleaved ? 2 * i : i, i1 = interleaved ? 2 * i + 1 : i + half;
                float x0 = xr[i0], x1 = xr[i1];
                yr[i0] = x0 * cs[i] - x1 * sn[i];
                yr[i1] = x0 * sn[i] + x1 * cs[i];
            }
            if (yr != xr) for (int k = rotDim; k < D; k++) yr[k] = xr[k];
        }
    }

    // K/V element → float for the store types attention reads (float, bf16, fp16).
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static unsafe float Kv(void* p, long i, int kind) => kind switch
    {
        0 => ((float*)p)[i],
        1 => BitConverter.UInt32BitsToSingle((uint)((ushort*)p)[i] << 16),   // bf16: the high half of a float
        _ => (float)Unsafe.ReadUnaligned<System.Half>((ushort*)p + i),
    };

    /// <summary>
    /// Attention for FusedAttentionKernel.ForwardStrided without a key-block list (dense, and the walked window, whose keys are the same range): the same
    /// semantics as FusedAttentionStridedImpl (causal mask, window mask qPos - window &lt; key, grouped heads, sinks in the
    /// denominator, seq-major / head-major Q, K/V and output layouts, 1e-10 in the final divide), as an exact two-pass softmax.
    /// One (head, query) pair per job; decode is 8 heads × 1 query, so it stays on the caller.
    /// </summary>
    public static unsafe bool TryAttention<T>(Accelerator acc, ArrayView1D<float, Stride1D.Dense> Q, ArrayView1D<T, Stride1D.Dense> K,
        ArrayView1D<T, Stride1D.Dense> V, ArrayView1D<float, Stride1D.Dense> output, int nHeads, int kvHeads, int seqQ, int seqKV, int D,
        bool causal, int window, int kvOffset, float scale, int kvRowStride, ArrayView1D<float, Stride1D.Dense>? sinks, int sinkCount,
        bool seqMajorOut, bool seqMajorQ, bool seqMajorKV) where T : unmanaged
    {
        if (!Applies(acc) || nHeads <= 0 || seqQ <= 0 || seqKV <= 0 || D <= 0 || kvHeads <= 0 || nHeads % kvHeads != 0 || seqKV > 1 << 16) return false;
        int kind = typeof(T) == typeof(float) ? 0 : Unsafe.SizeOf<T>() == 2 ? (typeof(T).Name.Contains("BFloat16") ? 1 : 2) : -1;
        if (kind < 0) return false;
        acc.Synchronize();
        float effScale = scale > 0f ? scale : 1f / MathF.Sqrt(D);
        int gqa = nHeads / kvHeads;
        nint q0 = (nint)P(Q), o0 = (nint)P(output);
        nint k0 = (nint)K.AsContiguous().LoadEffectiveAddressAsPtr(), v0 = (nint)V.AsContiguous().LoadEffectiveAddressAsPtr();
        nint s0 = sinkCount > 0 && sinks.HasValue ? (nint)P(sinks.Value) : 0;
        long kvHeadStride = seqMajorKV ? D : kvRowStride, kvTokenStride = seqMajorKV ? (long)kvHeads * D : D;
        int jobs = nHeads * seqQ;
        void Job(int j)
        {
            int bh = j / seqQ, sq = j % seqQ, kvHead = bh / gqa, qPos = kvOffset + sq;
            float* q = (float*)q0 + (seqMajorQ ? ((long)sq * nHeads + bh) * D : ((long)bh * seqQ + sq) * D);
            float* o = (float*)o0 + (seqMajorOut ? ((long)sq * nHeads + bh) * D : ((long)bh * seqQ + sq) * D);
            void* kp = (void*)k0; void* vp = (void*)v0;
            Span<float> sc = seqKV <= 4096 ? stackalloc float[seqKV] : new float[seqKV];
            float max = float.NegativeInfinity;
            // the keys the masks leave (causal: kv <= qPos; window: qPos - window < kv) - the walked-window kernel's range too
            int lo = Math.Max(0, qPos - window + 1), hi = causal ? Math.Min(seqKV - 1, qPos) : seqKV - 1;
            for (int kv = lo; kv <= hi; kv++)
            {
                long kb = kvHead * kvHeadStride + kv * kvTokenStride;
                float dot = 0f;
                if (kind == 0)
                {
                    float* kr = (float*)kp + kb;
                    var a = Vector256<float>.Zero; int d = 0;
                    for (; d + 8 <= D; d += 8) a = Fma.MultiplyAdd(Avx.LoadVector256(q + d), Avx.LoadVector256(kr + d), a);
                    for (int t = 0; t < 8; t++) dot += a.GetElement(t);
                    for (; d < D; d++) dot += q[d] * kr[d];
                }
                else if (kind == 1)
                {
                    // bf16: 8 at a time, zero-extend to 32 bits and shift into the high half = the float
                    ushort* kr = (ushort*)kp + kb;
                    var a = Vector256<float>.Zero; int d = 0;
                    for (; d + 8 <= D; d += 8)
                        a = Fma.MultiplyAdd(Avx.LoadVector256(q + d), Avx2.ShiftLeftLogical(Avx2.ConvertToVector256Int32(kr + d), 16).AsSingle(), a);
                    for (int t = 0; t < 8; t++) dot += a.GetElement(t);
                    for (; d < D; d++) dot += q[d] * Kv(kp, kb + d, kind);
                }
                else for (int d = 0; d < D; d++) dot += q[d] * Kv(kp, kb + d, kind);
                float s = dot * effScale;
                sc[kv] = s;
                if (s > max) max = s;
            }
            float sink = s0 != 0 ? ((float*)s0)[bh % sinkCount] : float.NegativeInfinity;
            if (sink > max) max = sink;
            float sum = 0f;
            for (int kv = lo; kv <= hi; kv++) { float w = MathF.Exp(sc[kv] - max); sc[kv] = w; sum += w; }
            if (s0 != 0) sum += MathF.Exp(sink - max);
            for (int d = 0; d < D; d++) o[d] = 0f;
            for (int kv = lo; kv <= hi; kv++)
            {
                float w = sc[kv];
                long vb = kvHead * kvHeadStride + kv * kvTokenStride;
                if (kind == 0)
                {
                    float* vr = (float*)vp + vb; var vw = Vector256.Create(w); int d = 0;
                    for (; d + 8 <= D; d += 8) Avx.Store(o + d, Fma.MultiplyAdd(vw, Avx.LoadVector256(vr + d), Avx.LoadVector256(o + d)));
                    for (; d < D; d++) o[d] += w * vr[d];
                }
                else if (kind == 1)
                {
                    ushort* vr = (ushort*)vp + vb; var vw = Vector256.Create(w); int d = 0;
                    for (; d + 8 <= D; d += 8)
                        Avx.Store(o + d, Fma.MultiplyAdd(vw, Avx2.ShiftLeftLogical(Avx2.ConvertToVector256Int32(vr + d), 16).AsSingle(), Avx.LoadVector256(o + d)));
                    for (; d < D; d++) o[d] += w * Kv(vp, vb + d, kind);
                }
                else for (int d = 0; d < D; d++) o[d] += w * Kv(vp, vb + d, kind);
            }
            float inv = 1f / (sum + 1e-10f);
            for (int d = 0; d < D; d++) o[d] *= inv;
        }
        if ((long)jobs * seqKV * D < 1 << 20) for (int j = 0; j < jobs; j++) Job(j);
        else FusedDequantMatMul.SharedCpuPool.Run(jobs, Job);
        Hit(kind == 0 ? "Attention-f32" : kind == 1 ? "Attention-bf16" : "Attention-f16");
        return true;
    }

    /// <summary>e^x for 8 floats (Cephes expf: x = n·ln2 + r with ln2 split in two, a degree-6 polynomial for e^r, 2^n by the
    /// exponent bits; ~1 ulp). Inputs clamped to ±88.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector256<float> Exp8(Vector256<float> x)
    {
        x = Avx.Min(Avx.Max(x, Vector256.Create(-88.3762626647949f)), Vector256.Create(88.3762626647949f));
        var n = Avx.RoundToNearestInteger(Avx.Multiply(x, Vector256.Create(1.44269504088896341f)));
        var r = Fma.MultiplyAddNegated(n, Vector256.Create(0.693359375f), x);
        r = Fma.MultiplyAddNegated(n, Vector256.Create(-2.12194440e-4f), r);
        var p = Vector256.Create(1.9875691500E-4f);
        p = Fma.MultiplyAdd(p, r, Vector256.Create(1.3981999507E-3f));
        p = Fma.MultiplyAdd(p, r, Vector256.Create(8.3334519073E-3f));
        p = Fma.MultiplyAdd(p, r, Vector256.Create(4.1665795894E-2f));
        p = Fma.MultiplyAdd(p, r, Vector256.Create(1.6666665459E-1f));
        p = Fma.MultiplyAdd(p, r, Vector256.Create(5.0000001201E-1f));
        var ex = Avx.Add(Fma.MultiplyAdd(p, Avx.Multiply(r, r), r), Vector256.Create(1f));
        var pow2n = Avx2.ShiftLeftLogical(Avx2.Add(Avx.ConvertToVector256Int32(n), Vector256.Create(127)), 23).AsSingle();
        return Avx.Multiply(ex, pow2n);
    }

    /// <summary>output = tanh(input), ActivationKernels.TanhImpl's formula (±1 past ±40, else (e^2x − 1)/(e^2x + 1)). Gemma's
    /// final logit soft-cap runs it over the whole vocabulary (262,144) once a token, so it's split across the pool.</summary>
    public static unsafe bool TryTanh(Accelerator acc, ArrayView1D<float, Stride1D.Dense> input, ArrayView1D<float, Stride1D.Dense> output, int n)
    {
        if (!Applies(acc) || n <= 0) return false;
        acc.Synchronize();
        nint X = (nint)P(input), Y = (nint)P(output);
        For(n, 4096, (s, e) =>
        {
            float* x = (float*)X, y = (float*)Y;
            int i = s;
            var one = Vector256.Create(1f); var lim = Vector256.Create(40f);
            for (; i + 8 <= e; i += 8)
            {
                var v = Avx.LoadVector256(x + i);
                var e2x = Exp8(Avx.Multiply(Vector256.Create(2f), Avx.Min(Avx.Max(v, Avx.Subtract(Vector256<float>.Zero, lim)), lim)));
                var t = Avx.Divide(Avx.Subtract(e2x, one), Avx.Add(e2x, one));
                t = Avx.BlendVariable(t, one, Avx.Compare(v, lim, FloatComparisonMode.OrderedGreaterThanSignaling));
                t = Avx.BlendVariable(t, Avx.Subtract(Vector256<float>.Zero, one), Avx.Compare(v, Avx.Subtract(Vector256<float>.Zero, lim), FloatComparisonMode.OrderedLessThanSignaling));
                Avx.Store(y + i, t);
            }
            for (; i < e; i++)
            {
                float v = x[i];
                if (v > 40f) y[i] = 1f;
                else if (v < -40f) y[i] = -1f;
                else { float e2x = MathF.Exp(2f * v); y[i] = (e2x - 1f) / (e2x + 1f); }
            }
        });
        Hit("Tanh");
        return true;
    }

    /// <summary>output = 1 / input (ElementWiseKernels.ReciprocalImpl). Div by a scalar runs it on ONE element: all dispatch, no work.</summary>
    public static unsafe bool TryReciprocal(Accelerator acc, ArrayView1D<float, Stride1D.Dense> input, ArrayView1D<float, Stride1D.Dense> output, int n)
    {
        if (!Applies(acc) || n <= 0) return false;
        acc.Synchronize();
        float* x = P(input), y = P(output);
        for (int i = 0; i < n; i++) y[i] = 1f / x[i];
        Hit("Reciprocal");
        return true;
    }

    /// <summary>Strided slice (SliceKernel.Slice): output index → input Σ (start[d] + coord[d]·step[d])·inStride[d], row-major over
    /// outShape. Rows of the last axis are copied whole when its step is 1. ~38 us of dispatch each, 36 a decode step, before.</summary>
    public static unsafe bool TrySlice(Accelerator acc, ArrayView1D<float, Stride1D.Dense> input, ArrayView1D<float, Stride1D.Dense> output,
        int[] starts, int[] steps, int[] outShape, int[] inStrides, int rank, int totalOutput)
    {
        if (!Applies(acc) || rank < 1 || totalOutput <= 0) return false;
        acc.Synchronize();
        float* x = P(input), y = P(output);
        int last = rank - 1, rowLen = outShape[last];
        if (rowLen <= 0) return true;
        int rowsOut = totalOutput / rowLen;
        Span<int> coord = stackalloc int[rank];   // the outer coordinates (all but the last axis)
        for (int r = 0; r < rowsOut; r++)
        {
            long src = (long)starts[last] * inStrides[last];
            for (int d = 0; d < last; d++) src += (long)(starts[d] + coord[d] * steps[d]) * inStrides[d];
            float* dst = y + (long)r * rowLen;
            if (steps[last] == 1 && inStrides[last] == 1) Buffer.MemoryCopy(x + src, dst, (long)rowLen * 4, (long)rowLen * 4);
            else { long st = (long)steps[last] * inStrides[last]; for (int i = 0; i < rowLen; i++) dst[i] = x[src + i * st]; }
            for (int d = last - 1; d >= 0; d--) { if (++coord[d] < outShape[d]) break; coord[d] = 0; }   // next outer coordinate
        }
        Hit("Slice");
        return true;
    }

    // ── embedding gather (FusedDequantGather.GatherAxis0) ──

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static unsafe float H(byte* p) => (float)Unsafe.ReadUnaligned<System.Half>(p);

    // ggml get_scale_min_k4 (GGUFModel.GetScaleMinK4)
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static unsafe void ScaleMinK4(byte* s, int j, out int sc, out int m)
    {
        if (j < 4) { sc = s[j] & 63; m = s[j + 4] & 63; }
        else { sc = (s[j + 4] & 0xF) | ((s[j - 4] >> 6) << 4); m = (s[j + 4] >> 4) | ((s[j] >> 6) << 4); }
    }

    // One GGUF row → floats: GGUFModel.DequantizeQ8_0 / Q4_0 / Q6_K / Q4_K / Q5_K, block by block.
    private static unsafe bool DequantRow(byte* row, float* y, int n, GGUF.GGMLType type)
    {
        switch (type)
        {
            case GGUF.GGMLType.Q8_0:
                for (int b = 0; b < n / 32; b++, row += 34, y += 32) { float d = H(row); for (int i = 0; i < 32; i++) y[i] = d * (sbyte)row[2 + i]; }
                return true;
            case GGUF.GGMLType.Q4_0:
                for (int b = 0; b < n / 32; b++, row += 18, y += 32)
                {
                    float d = H(row);
                    for (int i = 0; i < 16; i++) { y[i] = d * ((row[2 + i] & 0xF) - 8); y[i + 16] = d * ((row[2 + i] >> 4) - 8); }
                }
                return true;
            case GGUF.GGMLType.Q6_K:
                for (int b = 0; b < n / 256; b++, row += 210)
                {
                    float d = H(row + 208);
                    byte* ql = row, qh = row + 128; sbyte* sc = (sbyte*)(row + 192);
                    for (int half = 0; half < 2; half++, ql += 64, qh += 32, sc += 8, y += 128)
                        for (int l = 0; l < 32; l++)
                        {
                            int is_ = l / 16, h = qh[l];
                            y[l] = d * sc[is_] * (((ql[l] & 0xF) | ((h & 3) << 4)) - 32);
                            y[l + 32] = d * sc[is_ + 2] * (((ql[l + 32] & 0xF) | (((h >> 2) & 3) << 4)) - 32);
                            y[l + 64] = d * sc[is_ + 4] * (((ql[l] >> 4) | (((h >> 4) & 3) << 4)) - 32);
                            y[l + 96] = d * sc[is_ + 6] * (((ql[l + 32] >> 4) | (((h >> 6) & 3) << 4)) - 32);
                        }
                }
                return true;
            case GGUF.GGMLType.Q4_K:
            case GGUF.GGMLType.Q5_K:
            {
                bool q5 = type == GGUF.GGMLType.Q5_K;
                for (int b = 0; b < n / 256; b++, row += q5 ? 176 : 144)
                {
                    float d = H(row), dmin = H(row + 2);
                    byte* q = row + (q5 ? 48 : 16), qh = row + 16;
                    for (int c = 0; c < 4; c++, q += 32, y += 64)
                    {
                        ScaleMinK4(row + 4, 2 * c, out int sc1, out int m1);
                        ScaleMinK4(row + 4, 2 * c + 1, out int sc2, out int m2);
                        float d1 = d * sc1, min1 = dmin * m1, d2 = d * sc2, min2 = dmin * m2;
                        for (int l = 0; l < 32; l++)
                        {
                            int lo = q[l] & 0xF, hi = q[l] >> 4;
                            if (q5) { lo += ((qh[l] >> (2 * c)) & 1) << 4; hi += ((qh[l] >> (2 * c + 1)) & 1) << 4; }
                            y[l] = d1 * lo - min1;
                            y[l + 32] = d2 * hi - min2;
                        }
                    }
                }
                return true;
            }
            default:
                return false;
        }
    }

    private static long RowBytes(GGUF.GGMLType type, int n) => type switch
    {
        GGUF.GGMLType.Q8_0 => n / 32 * 34L, GGUF.GGMLType.Q4_0 => n / 32 * 18L, GGUF.GGMLType.Q6_K => n / 256 * 210L,
        GGUF.GGMLType.Q4_K => n / 256 * 144L, GGUF.GGMLType.Q5_K => n / 256 * 176L, _ => 0,
    };

    /// <summary>Embedding lookup from a quantized table, output[i] = row indices[i] dequantized (FusedDequantGather.GatherAxis0):
    /// one 1,536-wide row a decode step is ~1.7 ms of Velocity dispatch and a few microseconds here. Q8_0, Q4_0, Q6_K, Q4_K, Q5_K.</summary>
    public static unsafe bool TryGatherQuant(Accelerator acc, ArrayView1D<byte, Stride1D.Dense> table, ArrayView1D<float, Stride1D.Dense> indices,
        ArrayView1D<float, Stride1D.Dense> output, int numIdx, int rowLength, int rows, GGUF.GGMLType type)
    {
        long rowBytes = RowBytes(type, rowLength);
        if (!Applies(acc) || numIdx <= 0 || rowBytes == 0) return false;
        acc.Synchronize();
        byte* t = (byte*)table.AsContiguous().LoadEffectiveAddressAsPtr();
        float* ix = P(indices), y = P(output);
        for (int i = 0; i < numIdx; i++)
        {
            int r = (int)ix[i];
            if ((uint)r >= (uint)rows) { for (int k = 0; k < rowLength; k++) y[(long)i * rowLength + k] = 0f; continue; }   // out of range: zeros
            DequantRow(t + r * rowBytes, y + (long)i * rowLength, rowLength, type);
        }
        Hit("Gather-" + type);
        return true;
    }

    /// <summary>residual = a + b; normed = RMSNorm(residual) · w. See AddRMSNormRowImpl.</summary>
    public static unsafe bool TryAddRmsNorm(Accelerator acc, ArrayView1D<float, Stride1D.Dense> a, ArrayView1D<float, Stride1D.Dense> b,
        ArrayView1D<float, Stride1D.Dense> residualOut, ArrayView1D<float, Stride1D.Dense> normedOut,
        ArrayView1D<float, Stride1D.Dense> weight, int rows, int C, float eps, int hasWeight)
    {
        if (!Applies(acc) || rows <= 0 || C <= 0) return false;
        acc.Synchronize();
        float* pa = P(a), pb = P(b), res = P(residualOut), nrm = P(normedOut), w = hasWeight != 0 ? P(weight) : null;
        for (int r = 0; r < rows; r++)
        {
            long o = (long)r * C;
            int i = 0;
            for (; i + 8 <= C; i += 8) Avx.Store(res + o + i, Avx.Add(Avx.LoadVector256(pa + o + i), Avx.LoadVector256(pb + o + i)));
            for (; i < C; i++) res[o + i] = pa[o + i] + pb[o + i];
            float inv = 1f / MathF.Sqrt((float)(SumSq(res + o, C) / C) + eps);
            Scale(res + o, nrm + o, w, C, inv);
        }
        Hit("AddRMSNorm");
        return true;
    }
}
