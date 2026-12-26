using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.GGUF;

namespace SpawnDev.ILGPU.ML.Kernels;

/// <summary>
/// The CPU backends' quantized matmul in hand-written SIMD (2026-12-25, Joshua Bredwell + Kira Bredwell). On CPU and Velocity the
/// device buffers ARE host memory, so the GGUF blocks are read in place through a pointer: no copy, no dequantize. Each input
/// row is quantized once to Q8_0 blocks, then every weight block is an int8 x int8 dot (AVX2: vpsignb/vpabsb + vpmaddubsw +
/// vpmaddwd, the ggml way) times the two block scales, rows spread over a spinning worker pool (a hand-off costs microseconds,
/// where Parallel.For costs about a millisecond and a decode step has hundreds of matmuls).
/// Measured on 2x Xeon E5 v3/v4 (AVX2, no AVX-512), Gemma 4 E2B shapes: a 6144 x 1536 Q4_0 matvec ~100 us (~50 GB/s); the
/// Velocity kernel for the whole model's forward was ~6 s. Types: Q4_0, Q8_0 (more to come: Q6_K, Q4_K, BF16).
/// GGUF_CPU_SIMD=0 turns it off; GGUF_CPU_THREADS sets the pool size (default: the logical CPUs / 2).
/// </summary>
public partial class FusedDequantMatMul
{
    public static bool EnableCpuSimd = Environment.GetEnvironmentVariable("GGUF_CPU_SIMD") != "0";

    /// <summary>Diagnostic counters for the CPU SIMD path (ticks of Stopwatch): the sync before reading, quantizing the input, the
    /// matvec itself; and calls. Read/clear from a benchmark.</summary>
    public static long CpuSyncTicks, CpuQuantTicks, CpuDotTicks, CpuCalls, CpuRows;
    /// <summary>Straggler check (2026-12-25): ticks the caller spent waiting AFTER the last chunk was handed out (the tail: some worker
    /// still finishing its chunk), chunks handed out in total, and how many of them the caller ran itself.</summary>
    public static long CpuTailTicks, CpuParts, CpuCallerParts;
    // public static void ResetCpuCounters() { CpuSyncTicks = CpuQuantTicks = CpuDotTicks = CpuCalls = CpuRows = 0; }
    public static void ResetCpuCounters() { CpuSyncTicks = CpuQuantTicks = CpuDotTicks = CpuCalls = CpuRows = CpuTailTicks = CpuParts = CpuCallerParts = 0; }

    /// <summary>Per-shape diagnostics (2026-12-25 overnight): (type, K, N) → calls, matvec ticks, weight bytes read. Null = off.</summary>
    public static Dictionary<(GGMLType Type, int K, int N), (long Calls, long Ticks, long Bytes)>? CpuShapeProfile;

    /// <summary>M &gt; 1 (a prompt in one pass): read each weight row once for all M rows (env GGUF_CPU_MULTIROW=0 = the old row loop).</summary>
    public static bool EnableCpuMultiRow = Environment.GetEnvironmentVariable("GGUF_CPU_MULTIROW") != "0";

    /// <summary>Chunks per pool thread for one matmul (env GGUF_CPU_CHUNKS, default 8; measured best on 2x Xeon E5 v3/v4, 12-25/26:
    /// 2 left a straggler tail). Finer chunks = a paused worker holds up less.</summary>
    // public static int CpuChunksPerThread = int.TryParse(Environment.GetEnvironmentVariable("GGUF_CPU_CHUNKS"), out var cpt) && cpt > 0 ? cpt : 2;
    public static int CpuChunksPerThread = int.TryParse(Environment.GetEnvironmentVariable("GGUF_CPU_CHUNKS"), out var cpt) && cpt > 0 ? cpt : 8;

    // private static readonly Lazy<CpuSpinPool> CpuPool = new(() => new CpuSpinPool(
    //     int.TryParse(Environment.GetEnvironmentVariable("GGUF_CPU_THREADS"), out var t) && t > 0 ? t : Math.Max(1, Environment.ProcessorCount / 2)));
    // One worker per PHYSICAL core, asked of the OS (CpuTopology); logical / 2 was wrong without hyperthreading.
    private static readonly Lazy<CpuSpinPool> CpuPool = new(() => new CpuSpinPool(
        int.TryParse(Environment.GetEnvironmentVariable("GGUF_CPU_THREADS"), out var t) && t > 0 ? t : CpuTopology.PhysicalCores));

    /// <summary>The same worker pool, for CpuOps (the small ops) — one set of spinning threads per process, not two.</summary>
    internal static CpuSpinPool SharedCpuPool => CpuPool.Value;

    private sbyte[] _cpuXq = Array.Empty<sbyte>();
    private float[] _cpuXd = Array.Empty<float>();

    private const int CpuBlock = 32, CpuQ4_0Bytes = 18, CpuQ8_0Bytes = 34, CpuQ6_KBytes = 210;

    /// <summary>
    /// Q6_K (ggml block_q6_K, 256 weights in 210 bytes: ql[128] low 4 bits, qh[64] high 2 bits, int8 scales[16] one per 16 weights,
    /// fp16 d). Unpacking a 128-weight half gives four 32-byte vectors, each exactly one 32-value activation block (ggml's
    /// dequantize_row_q6_K: q1 → y[l], q2 → y[l+32], q3 → y[l+64], q4 → y[l+96]); the int8 dot's 8 int32 lanes are 4 per 16-weight
    /// group, so each half of the lanes is multiplied by its own scale.
    /// </summary>
    private static unsafe float DotQ6_KRow(byte* p, int nb256, sbyte* xq, float* xd)
    {
        var acc = Vector256<float>.Zero;
        var m4 = Vector256.Create((byte)0x0F);
        var m3 = Vector256.Create((byte)0x03);
        var off = Vector256.Create((sbyte)32);
        for (int b = 0; b < nb256; b++, p += CpuQ6_KBytes)
        {
            byte* ql = p; byte* qh = p + 128; sbyte* sc = (sbyte*)(p + 192);
            float d = (float)Unsafe.ReadUnaligned<System.Half>(p + 208);
            for (int half = 0; half < 2; half++)
            {
                var qlA = Avx.LoadVector256(ql + half * 64);        // ql[l],      l = 0..31
                var qlB = Avx.LoadVector256(ql + half * 64 + 32);   // ql[l + 32]
                var qhv = Avx.LoadVector256(qh + half * 32);        // qh[l]
                // the high 2 bits, moved to bits 4-5 (byte-wise: mask before shifting so nothing crosses a byte)
                var h0 = Avx2.ShiftLeftLogical(Avx2.And(qhv, m3).AsUInt16(), 4).AsByte();
                var h1 = Avx2.ShiftLeftLogical(Avx2.And(Avx2.ShiftRightLogical(qhv.AsUInt16(), 2).AsByte(), m3).AsUInt16(), 4).AsByte();
                var h2 = Avx2.ShiftLeftLogical(Avx2.And(Avx2.ShiftRightLogical(qhv.AsUInt16(), 4).AsByte(), m3).AsUInt16(), 4).AsByte();
                var h3 = Avx2.ShiftLeftLogical(Avx2.And(Avx2.ShiftRightLogical(qhv.AsUInt16(), 6).AsByte(), m3).AsUInt16(), 4).AsByte();
                var q1 = Avx2.Or(Avx2.And(qlA, m4), h0);
                var q2 = Avx2.Or(Avx2.And(qlB, m4), h1);
                var q3 = Avx2.Or(Avx2.And(Avx2.ShiftRightLogical(qlA.AsUInt16(), 4).AsByte(), m4), h2);
                var q4 = Avx2.Or(Avx2.And(Avx2.ShiftRightLogical(qlB.AsUInt16(), 4).AsByte(), m4), h3);
                int xb0 = b * 8 + half * 4;
                acc = Q6Part(acc, q1, xq, xd, xb0 + 0, sc[half * 8 + 0], sc[half * 8 + 1], d, off);
                acc = Q6Part(acc, q2, xq, xd, xb0 + 1, sc[half * 8 + 2], sc[half * 8 + 3], d, off);
                acc = Q6Part(acc, q3, xq, xd, xb0 + 2, sc[half * 8 + 4], sc[half * 8 + 5], d, off);
                acc = Q6Part(acc, q4, xq, xd, xb0 + 3, sc[half * 8 + 6], sc[half * 8 + 7], d, off);
            }
        }
        return HorizontalSum(acc);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static unsafe Vector256<float> Q6Part(Vector256<float> acc, Vector256<byte> q, sbyte* xq, float* xd, int xb, sbyte s0, sbyte s1, float d, Vector256<sbyte> off)
    {
        var w = Avx2.Subtract(q.AsSByte(), off);                                    // 0..63 → -32..31
        var dot = DotI8(w, Avx.LoadVector256(xq + xb * CpuBlock));                  // lanes 0-3: weights 0-15, lanes 4-7: 16-31
        dot = Avx2.MultiplyLow(dot, Vector256.Create((int)s0, s0, s0, s0, s1, s1, s1, s1));
        return Fma.MultiplyAdd(Avx.ConvertToVector256Single(dot), Vector256.Create(d * xd[xb]), acc);
    }

    private bool TryCpuSimd(ArrayView1D<float, Stride1D.Dense> input, ArrayView1D<byte, Stride1D.Dense> weight,
        ArrayView1D<float, Stride1D.Dense> output, int M, int K, int N, GGMLType type)
    {
        if (!EnableCpuSimd || _accelerator.AcceleratorType is not (AcceleratorType.CPU or AcceleratorType.Velocity)) return false;
        // if (type is not (GGMLType.Q4_0 or GGMLType.Q8_0 or GGMLType.Q6_K) || K % CpuBlock != 0 || !Avx2.IsSupported || !Fma.IsSupported) return false;
        // if (type == GGMLType.Q6_K && K % 256 != 0) return false;
        if (type is not (GGMLType.Q4_0 or GGMLType.Q8_0 or GGMLType.Q6_K or GGMLType.Q4_K or GGMLType.Q5_K or GGMLType.IQ4_NL or GGMLType.IQ4_XS)
            || K % CpuBlock != 0 || !Avx2.IsSupported || !Fma.IsSupported) return false;
        if (type is GGMLType.Q6_K or GGMLType.Q4_K or GGMLType.Q5_K or GGMLType.IQ4_XS && K % 256 != 0) return false;

        // Kernels queued before this one may still be writing the input: the host reads it directly.
        long t0 = System.Diagnostics.Stopwatch.GetTimestamp();
        _accelerator.Synchronize();
        long t1 = System.Diagnostics.Stopwatch.GetTimestamp();
        CpuSyncTicks += t1 - t0; CpuCalls++; CpuRows += N;
        unsafe
        {
            float* x = (float*)input.AsContiguous().LoadEffectiveAddressAsPtr();
            byte* w = (byte*)weight.AsContiguous().LoadEffectiveAddressAsPtr();
            float* o = (float*)output.AsContiguous().LoadEffectiveAddressAsPtr();
            // Q4_0 / Q6_K: eight rows at a time through a repacked copy (FusedDequantMatMul.CpuRepack.cs); false = the row path below
            if (TryCpuRepacked(weight, w, x, o, M, K, N, type)) return true;
            if (HasCpuRowKernelOnlyHere(type)) return false;   // (TryCpuRepacked always takes these; kept for safety)
            int nb = K / CpuBlock;
            // if (_cpuXq.Length < K) { _cpuXq = new sbyte[K]; _cpuXd = new float[nb]; }
            if (_cpuXq.Length < (long)M * K) { _cpuXq = new sbyte[(long)M * K]; _cpuXd = new float[(long)M * nb]; }
            fixed (sbyte* xq = _cpuXq) fixed (float* xd = _cpuXd)
            {
                nint W = (nint)w, XQ = (nint)xq, XD = (nint)xd;
                int kind = type switch { GGMLType.Q4_0 => 0, GGMLType.Q8_0 => 1, _ => 2 };
                long rowBytes = kind == 2 ? (long)(K / 256) * CpuQ6_KBytes : (long)nb * (kind == 0 ? CpuQ4_0Bytes : CpuQ8_0Bytes);
                var pool = CpuPool.Value;
                // int parts = Math.Min(N, pool.Threads * 2), chunk = (N + parts - 1) / parts;
                int parts = Math.Min(N, pool.Threads * CpuChunksPerThread), chunk = (N + parts - 1) / parts;
                if (M > 1 && EnableCpuMultiRow)
                {
                    // Several rows (a prompt in one pass): quantize them all, then ONE pool run in which each weight row is dotted
                    // against every activation row while it sits in L1, so the weights come from RAM once per pass, not once a row.
                    long q0 = System.Diagnostics.Stopwatch.GetTimestamp();
                    for (int m = 0; m < M; m++) QuantizeRowQ8(x + (long)m * K, K, xq + (long)m * K, xd + (long)m * nb);
                    long q1 = System.Diagnostics.Stopwatch.GetTimestamp();
                    CpuQuantTicks += q1 - q0;
                    nint O = (nint)o;
                    pool.Run((N + chunk - 1) / chunk, c =>
                    {
                        int n0 = c * chunk, n1 = Math.Min(N, n0 + chunk);
                        float* oo = (float*)O;
                        for (int n = n0; n < n1; n++)
                        {
                            byte* p = (byte*)W + n * rowBytes;
                            for (int m = 0; m < M; m++)
                            {
                                sbyte* xqm = (sbyte*)XQ + (long)m * K; float* xdm = (float*)XD + (long)m * nb;
                                oo[(long)m * N + n] = kind switch
                                {
                                    0 => DotQ4_0Row(p, nb, xqm, xdm),
                                    1 => DotQ8_0Row(p, nb, xqm, xdm),
                                    _ => DotQ6_KRow(p, nb / 8, xqm, xdm),
                                };
                            }
                        }
                    });
                    CpuDotTicks += System.Diagnostics.Stopwatch.GetTimestamp() - q1;
                    LastGemmKernel = "cpu-simd-rows-" + type;
                    return true;
                }
                for (int m = 0; m < M; m++)
                {
                    long q0 = System.Diagnostics.Stopwatch.GetTimestamp();
                    QuantizeRowQ8(x + (long)m * K, K, xq, xd);
                    long q1 = System.Diagnostics.Stopwatch.GetTimestamp();
                    CpuQuantTicks += q1 - q0;
                    nint O = (nint)(o + (long)m * N);
                    pool.Run((N + chunk - 1) / chunk, c =>
                    {
                        int n0 = c * chunk, n1 = Math.Min(N, n0 + chunk);
                        float* oo = (float*)O;
                        for (int n = n0; n < n1; n++)
                        {
                            byte* p = (byte*)W + n * rowBytes;
                            oo[n] = kind switch
                            {
                                0 => DotQ4_0Row(p, nb, (sbyte*)XQ, (float*)XD),
                                1 => DotQ8_0Row(p, nb, (sbyte*)XQ, (float*)XD),
                                _ => DotQ6_KRow(p, nb / 8, (sbyte*)XQ, (float*)XD),
                            };
                        }
                    });
                    // CpuDotTicks += System.Diagnostics.Stopwatch.GetTimestamp() - q1;
                    long dt = System.Diagnostics.Stopwatch.GetTimestamp() - q1;
                    CpuDotTicks += dt;
                    if (CpuShapeProfile is { } sp)
                    {
                        sp.TryGetValue((type, K, N), out var e);
                        sp[(type, K, N)] = (e.Calls + 1, e.Ticks + dt, e.Bytes + rowBytes * N);
                    }
                }
            }
        }
        LastGemmKernel = "cpu-simd-" + type;
        return true;
    }

    // One activation row as Q8_0 blocks: scale = max|x| / 127 per 32 values. AVX2, bit-identical to the scalar loop below (same
    // max, same divide, same multiply; vroundps and MathF.Round both round halves to even): 4.6 ms a token on 4 threads before.
    private static unsafe void QuantizeRowQ8(float* x, int k, sbyte* qs, float* ds)
    {
        var absMask = Vector256.Create(0x7FFFFFFF).AsSingle();
        var order = Vector256.Create(0, 4, 1, 5, 2, 6, 3, 7);   // undoes vpackssdw / vpacksswb working within 128-bit halves
        for (int b = 0; b < k / CpuBlock; b++)
        {
            float* xb = x + b * CpuBlock;
            var v0 = Avx.LoadVector256(xb); var v1 = Avx.LoadVector256(xb + 8); var v2 = Avx.LoadVector256(xb + 16); var v3 = Avx.LoadVector256(xb + 24);
            var m = Avx.Max(Avx.Max(Avx.And(v0, absMask), Avx.And(v1, absMask)), Avx.Max(Avx.And(v2, absMask), Avx.And(v3, absMask)));
            var m4 = Sse.Max(m.GetLower(), m.GetUpper());
            m4 = Sse.Max(m4, Sse.MoveHighToLow(m4, m4));
            m4 = Sse.Max(m4, Sse.Shuffle(m4, m4, 0x55));
            float amax = m4.ToScalar();
            float d = amax / 127f, inv = d > 0 ? 1f / d : 0f;
            ds[b] = d;
            var vi = Vector256.Create(inv);
            var i0 = Avx.ConvertToVector256Int32(Avx.RoundToNearestInteger(Avx.Multiply(v0, vi)));
            var i1 = Avx.ConvertToVector256Int32(Avx.RoundToNearestInteger(Avx.Multiply(v1, vi)));
            var i2 = Avx.ConvertToVector256Int32(Avx.RoundToNearestInteger(Avx.Multiply(v2, vi)));
            var i3 = Avx.ConvertToVector256Int32(Avx.RoundToNearestInteger(Avx.Multiply(v3, vi)));
            var packed = Avx2.PackSignedSaturate(Avx2.PackSignedSaturate(i0, i1), Avx2.PackSignedSaturate(i2, i3));
            Avx.Store(qs + b * CpuBlock, Avx2.PermuteVar8x32(packed.AsInt32(), order).AsSByte());
        }
    }

    // The scalar original (the definition the SIMD version above must match; _buildcheck/quantcheck compares them).
    private static unsafe void QuantizeRowQ8Scalar(float* x, int k, sbyte* qs, float* ds)
    {
        for (int b = 0; b < k / CpuBlock; b++)
        {
            float* xb = x + b * CpuBlock;
            float amax = 0;
            for (int i = 0; i < CpuBlock; i++) amax = MathF.Max(amax, MathF.Abs(xb[i]));
            float d = amax / 127f, inv = d > 0 ? 1f / d : 0f;
            ds[b] = d;
            for (int i = 0; i < CpuBlock; i++) qs[b * CpuBlock + i] = (sbyte)MathF.Round(xb[i] * inv);
        }
    }

    // Signed int8 x signed int8, 32 pairs -> 8 int32 sums: vpmaddubsw multiplies unsigned x signed, so |a| and b with a's sign.
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector256<int> DotI8(Vector256<sbyte> a, Vector256<sbyte> b) =>
        Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(Avx2.Abs(a), Avx2.Sign(b, a)), Vector256.Create((short)1));

    private static float HorizontalSum(Vector256<float> v)
    {
        var s = Sse.Add(v.GetLower(), v.GetUpper());
        s = Sse.Add(s, Sse.MoveHighToLow(s, s));
        s = Sse.AddScalar(s, Sse.Shuffle(s, s, 0x55));
        return s.ToScalar();
    }

    private static unsafe float DotQ8_0Row(byte* p, int nb, sbyte* xq, float* xd)
    {
        var acc = Vector256<float>.Zero;
        for (int b = 0; b < nb; b++, p += CpuQ8_0Bytes)
        {
            var s = Avx.ConvertToVector256Single(DotI8(Avx.LoadVector256((sbyte*)(p + 2)), Avx.LoadVector256(xq + b * CpuBlock)));
            acc = Fma.MultiplyAdd(s, Vector256.Create((float)Unsafe.ReadUnaligned<System.Half>(p) * xd[b]), acc);
        }
        return HorizontalSum(acc);
    }

    private static unsafe float DotQ4_0Row(byte* p, int nb, sbyte* xq, float* xd)
    {
        var acc = Vector256<float>.Zero;
        var low4 = Vector128.Create((byte)0x0F);
        var eight = Vector256.Create((sbyte)8);
        for (int b = 0; b < nb; b++, p += CpuQ4_0Bytes)
        {
            // 16 bytes = 32 nibbles: low nibbles are weights 0..15, high nibbles 16..31 (ggml's Q4_0 order)
            var q = Sse2.LoadVector128(p + 2);
            var lo = Sse2.And(q, low4);
            var hi = Sse2.And(Sse2.ShiftRightLogical(q.AsUInt16(), 4).AsByte(), low4);
            var w = Avx2.Subtract(Vector256.Create(lo, hi).AsSByte(), eight);
            var s = Avx.ConvertToVector256Single(DotI8(w, Avx.LoadVector256(xq + b * CpuBlock)));
            acc = Fma.MultiplyAdd(s, Vector256.Create((float)Unsafe.ReadUnaligned<System.Half>(p) * xd[b]), acc);
        }
        return HorizontalSum(acc);
    }
}

/// <summary>
/// Worker threads for many small jobs in a row (ggml's threadpool idea): they spin between jobs, so a hand-off costs microseconds.
/// The caller works too. Idle workers spin briefly, yield for a while (GGUF_CPU_SPIN_MS, default 20 ms), then BLOCK on a monitor
/// (2026-12-26): an idle process uses no CPU (it used to burn ~all the pool's cores for a second after every job, then wake
/// 1,000 times a second each). Run pulses them only when some are blocked.
/// </summary>
internal sealed class CpuSpinPool
{
    private sealed class Batch(Action<int> job, int parts)
    {
        public readonly Action<int> Job = job;
        public readonly int Parts = parts;
        public int Next, Done;
    }

    private volatile Batch? _batch;
    private int _gen;
    private int _sleepers;                       // workers blocked in Monitor.Wait(_park)
    private readonly object _park = new();

    /// <summary>How long an idle worker keeps yielding before it blocks (ms). Between two matmuls of a decode step it never gets there.</summary>
    public static int SpinMs = int.TryParse(Environment.GetEnvironmentVariable("GGUF_CPU_SPIN_MS"), out var ms) && ms >= 0 ? ms : 20;

    /// <summary>Times a worker blocked / was woken (for benchmarks).</summary>
    public static long Parks;

    public int Threads { get; }

    public CpuSpinPool(int threads)
    {
        Threads = Math.Max(1, threads);
        for (int i = 0; i < Threads - 1; i++)
            new Thread(Loop) { IsBackground = true, Name = $"gguf-cpu-{i}", Priority = ThreadPriority.AboveNormal }.Start();
    }

    /// <summary>body(0..parts-1) across the pool; returns when all are done. One job at a time (the caller's matmuls are sequential).</summary>
    public void Run(int parts, Action<int> body)
    {
        var batch = new Batch(body, parts);
        _batch = batch;
        Interlocked.Increment(ref _gen);   // full fence: the batch is published before workers see the new generation
        // Wake blocked workers. The generation went up (full fence) BEFORE this read, and a worker counts itself in _sleepers (under the
        // lock) BEFORE it checks the generation: so either it sees the new generation and doesn't block, or we see it and pulse.
        if (Volatile.Read(ref _sleepers) > 0) lock (_park) Monitor.PulseAll(_park);
        // Work(batch);
        int mine = Work(batch);
        long tail0 = System.Diagnostics.Stopwatch.GetTimestamp();   // every chunk is handed out; from here on we only wait on stragglers
        var spin = new SpinWait();
        while (Volatile.Read(ref batch.Done) < parts)
            spin.SpinOnce(sleep1Threshold: -1);
        FusedDequantMatMul.CpuTailTicks += System.Diagnostics.Stopwatch.GetTimestamp() - tail0;
        FusedDequantMatMul.CpuParts += parts;
        FusedDequantMatMul.CpuCallerParts += mine;
    }

    // private static void Work(Batch? batch)
    private static int Work(Batch? batch)
    {
        if (batch is null) return 0;
        int i, count = 0;
        while ((i = Interlocked.Increment(ref batch.Next) - 1) < batch.Parts)
        {
            batch.Job(i);
            Interlocked.Increment(ref batch.Done);
            count++;
        }
        return count;
    }

    private void Loop()
    {
        int seen = Volatile.Read(ref _gen);
        while (true)
        {
            // Spin only briefly (catches a matmul right behind this one), then YIELD: the backend's own workers (Velocity's) run the
            // ops between matmuls on these same cores, and a long spin starved them (profile 2026-12-25: a 1,536-wide RMSNorm took
            // 140 us while 27 of these spun ~100 ms after every matmul). Sleep only after a long idle, so an idle process is quiet.
            int spins = 0;
            var idle = System.Diagnostics.Stopwatch.StartNew();
            while (Volatile.Read(ref _gen) == seen)
            {
                if (++spins < 64) Thread.SpinWait(32);
                // else if (idle.ElapsedMilliseconds < 1000) Thread.Yield();
                // else Thread.Sleep(1);
                else if (idle.ElapsedMilliseconds < SpinMs) Thread.Yield();
                else
                {
                    lock (_park)
                    {
                        _sleepers++;
                        Interlocked.MemoryBarrier();
                        while (Volatile.Read(ref _gen) == seen) Monitor.Wait(_park);
                        _sleepers--;
                    }
                    Interlocked.Increment(ref Parks);
                }
            }
            seen = Volatile.Read(ref _gen);
            Work(_batch);
        }
    }
}
