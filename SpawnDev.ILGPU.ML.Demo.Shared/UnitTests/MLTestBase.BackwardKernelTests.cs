using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.GGUF;
using SpawnDev.ILGPU.ML.Operators;
using SpawnDev.ILGPU.ML.Training;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.ML.Demo.Shared.UnitTests;

/// <summary>
/// Training M1.3: every gradient kernel in <see cref="BackwardKernels"/> against central finite differences of a float64 CPU
/// forward (an independent check of the derivation, not a restatement of the formula), on every backend. The scalar being
/// differentiated is L = sum(dy * f(x)) with a random dy, so the expected gradient is the vector-Jacobian product.
/// </summary>
public abstract partial class MLTestBase
{
    private static double[] Fd(double[] x, Func<double[], double> f, double h = 1e-5)
    {
        var g = new double[x.Length];
        var xp = (double[])x.Clone();
        for (int i = 0; i < x.Length; i++)
        {
            double o = xp[i];
            xp[i] = o + h; double a = f(xp);
            xp[i] = o - h; double b = f(xp);
            xp[i] = o;
            g[i] = (a - b) / (2 * h);
        }
        return g;
    }

    private static double[] D(float[] v) => v.Select(x => (double)x).ToArray();
    private static float[] F(double[] v) => v.Select(x => (float)x).ToArray();

    private static void AssertGrad(string what, float[] got, double[] want, double tol = 2e-4)
    {
        double scale = Math.Max(1e-3, want.Max(Math.Abs));
        double worst = 0; int at = 0;
        for (int i = 0; i < want.Length; i++) { double d = Math.Abs(got[i] - want[i]); if (d > worst) { worst = d; at = i; } }
        if (worst > tol * Math.Max(1, scale))
            throw new Exception($"{what}: max |diff| {worst:E2} at {at} (got {got[at]:G6}, finite difference {want[at]:G6}, max |grad| {scale:G4})");
    }

    [TestMethod]
    public async Task Backward_RMSNorm_MatchesFiniteDifference() => await RunTest(async accelerator =>
    {
        int rows = 3, C = 40; float eps = 1e-5f;
        var x = RandomFloats(rows * C, seed: 501); var w = RandomFloats(C, seed: 502, scale: 0.5f); var dy = RandomFloats(rows * C, seed: 503);
        for (int i = 0; i < C; i++) w[i] += 1f;
        double L(double[] xv)
        {
            double s = 0;
            for (int r = 0; r < rows; r++)
            {
                double ss = 0; for (int c = 0; c < C; c++) ss += xv[r * C + c] * xv[r * C + c];
                double rstd = 1 / Math.Sqrt(ss / C + eps);
                for (int c = 0; c < C; c++) s += dy[r * C + c] * xv[r * C + c] * rstd * w[c];
            }
            return s;
        }
        using var reg = new OperatorRegistry(accelerator);
        using var xb = accelerator.Allocate1D(x); using var wb = accelerator.Allocate1D(w); using var db = accelerator.Allocate1D(dy);
        using var dx = accelerator.Allocate1D<float>(rows * C); using var scratch = accelerator.Allocate1D<float>(2 * rows);
        reg.Backward.RMSNorm(xb.View, wb.View, db.View, dx.View, scratch.View, rows, C, eps);
        AssertGrad("RMSNorm dx", await dx.View.CopyToHostAsync(), Fd(D(x), L));
        return "RMSNorm dx matches finite differences";
    });

    [TestMethod]
    public async Task Backward_SwiGLU_MatchesFiniteDifference() => await RunTest(async accelerator =>
    {
        int n = 64;
        var g = RandomFloats(n, seed: 511, scale: 6f); var u = RandomFloats(n, seed: 512, scale: 2f); var dy = RandomFloats(n, seed: 513);
        double Silu(double v) => v / (1 + Math.Exp(-v));
        double Lg(double[] gv) { double s = 0; for (int i = 0; i < n; i++) s += dy[i] * Silu(gv[i]) * u[i]; return s; }
        double Lu(double[] uv) { double s = 0; for (int i = 0; i < n; i++) s += dy[i] * Silu(g[i]) * uv[i]; return s; }
        using var reg = new OperatorRegistry(accelerator);
        using var gb = accelerator.Allocate1D(g); using var ub = accelerator.Allocate1D(u); using var db = accelerator.Allocate1D(dy);
        using var dg = accelerator.Allocate1D<float>(n); using var du = accelerator.Allocate1D<float>(n);
        reg.Backward.SwiGLU(gb.View, ub.View, db.View, dg.View, du.View, n);
        AssertGrad("SwiGLU dg", await dg.View.CopyToHostAsync(), Fd(D(g), Lg));
        AssertGrad("SwiGLU du", await du.View.CopyToHostAsync(), Fd(D(u), Lu));
        return "SwiGLU dg, du match finite differences";
    });

    /// <summary>RoPE is a rotation, so its backward is its inverse: RoPEGrad(RoPE(x)) must return x, through the engine's own forward kernel,
    /// for both pairings, a partial rotary dimension, rows_per_position (seq-major heads) and a position offset.</summary>
    [TestMethod]
    public async Task Backward_RoPE_InvertsForward() => await RunTest(async accelerator =>
    {
        int seq = 6, heads = 3, hd = 16;
        int rows = seq * heads;
        var x = RandomFloats(rows * hd, seed: 521);
        using var reg = new OperatorRegistry(accelerator);
        using var xb = accelerator.Allocate1D(x); using var yb = accelerator.Allocate1D<float>(x.Length); using var back = accelerator.Allocate1D<float>(x.Length);
        var notes = new List<string>();
        foreach (var (interleaved, rot, offset) in new[] { (true, 16, 0), (false, 16, 5), (true, 8, 3) })
        {
            reg.RoPE.Apply(xb.View, yb.View, rows, hd, offset, 10000f, rot, interleaved, heads);
            reg.Backward.RoPE(yb.View, back.View, null, rows, hd, offset, 10000f, rot, interleaved, heads);
            var y = await yb.View.CopyToHostAsync();
            var r = await back.View.CopyToHostAsync();
            double moved = x.Zip(y, (a, b) => Math.Abs(a - b)).Max();
            if (moved < 1e-2) throw new Exception($"RoPE forward did not rotate (interleaved={interleaved}): the round trip proves nothing");
            AssertGrad($"RoPE round trip interleaved={interleaved} rotary={rot} offset={offset}", r, D(x), 1e-5);
            notes.Add($"interleaved={interleaved} rotary={rot} offset={offset}");
        }
        return "RoPEGrad(RoPE(x)) == x: " + string.Join("; ", notes);
    });

    [TestMethod]
    public async Task Backward_SoftmaxCrossEntropy_MatchesFiniteDifference() => await RunTest(async accelerator =>
    {
        int rows = 5, C = 11, ignore = -100;
        var logits = RandomFloats(rows * C, seed: 531, scale: 3f);
        var labels = new float[] { 3, ignore, 0, 10, ignore };
        double L(double[] lv)
        {
            double s = 0; int n = 0;
            for (int r = 0; r < rows; r++)
            {
                if ((int)labels[r] == ignore) continue;
                double m = double.NegativeInfinity; for (int c = 0; c < C; c++) m = Math.Max(m, lv[r * C + c]);
                double z = 0; for (int c = 0; c < C; c++) z += Math.Exp(lv[r * C + c] - m);
                s += -(lv[r * C + (int)labels[r]] - m - Math.Log(z)); n++;
            }
            return s / n;
        }
        using var reg = new OperatorRegistry(accelerator);
        using var lb = accelerator.Allocate1D(logits); using var yb = accelerator.Allocate1D(labels);
        using var dl = accelerator.Allocate1D<float>(rows * C); using var cnt = accelerator.Allocate1D<float>(1 + rows);
        reg.Backward.SoftmaxCrossEntropy(lb.View, yb.View, dl.View, cnt.View, rows, C, ignore);
        AssertGrad("SoftmaxCE dlogits", await dl.View.CopyToHostAsync(), Fd(D(logits), L));
        return "SoftmaxCE dlogits (mean, ignore_index) matches finite differences";
    });

    /// <summary>GQA attention in the seq-major layout GGUFGraphBuilder emits, causal with and without a kv offset and a window, and not causal.</summary>
    [TestMethod]
    public async Task Backward_Attention_MatchesFiniteDifference() => await RunTest(async accelerator =>
    {
        int heads = 4, kvHeads = 2, hd = 8;
        var notes = new List<string>();
        foreach (var (seq, kvOffset, window, seqKV, causal) in new[] { (5, 0, 0, 5, 1), (5, 2, 0, 7, 1), (5, 0, 3, 5, 1), (19, 0, 0, 19, 1), (19, 3, 0, 22, 1), (6, 0, 0, 18, 0), (19, 2, 4, 23, 0) })
        {
            var q = RandomFloats(seq * heads * hd, seed: 541 + kvOffset); var k = RandomFloats(seqKV * kvHeads * hd, seed: 542 + window);
            var v = RandomFloats(seqKV * kvHeads * hd, seed: 543); var dout = RandomFloats(seq * heads * hd, seed: 544);
            double scale = 1 / Math.Sqrt(hd);
            double[] Fwd(double[] qv, double[] kv, double[] vv)
            {
                var o = new double[seq * heads * hd];
                for (int h = 0; h < heads; h++)
                {
                    int g = h / (heads / kvHeads);
                    for (int i = 0; i < seq; i++)
                    {
                        int qp = i + kvOffset;
                        var sc = new double[seqKV]; double m = double.NegativeInfinity;
                        for (int j = 0; j < seqKV; j++)
                        {
                            bool ok = (causal == 0 || j <= qp) && (window == 0 || Math.Abs(qp - j) < window);
                            if (!ok) { sc[j] = double.NegativeInfinity; continue; }
                            double s = 0; for (int e = 0; e < hd; e++) s += qv[(i * heads + h) * hd + e] * kv[(j * kvHeads + g) * hd + e];
                            sc[j] = s * scale; m = Math.Max(m, sc[j]);
                        }
                        double z = 0; for (int j = 0; j < seqKV; j++) z += double.IsNegativeInfinity(sc[j]) ? 0 : Math.Exp(sc[j] - m);
                        for (int j = 0; j < seqKV; j++)
                        {
                            if (double.IsNegativeInfinity(sc[j])) continue;
                            double p = Math.Exp(sc[j] - m) / z;
                            for (int e = 0; e < hd; e++) o[(i * heads + h) * hd + e] += p * vv[(j * kvHeads + g) * hd + e];
                        }
                    }
                }
                return o;
            }
            double Dot(double[] o) { double s = 0; for (int i = 0; i < o.Length; i++) s += dout[i] * o[i]; return s; }
            var outp = F(Fwd(D(q), D(k), D(v)));
            using var reg = new OperatorRegistry(accelerator);
            using var qb = accelerator.Allocate1D(q); using var kb = accelerator.Allocate1D(k); using var vb = accelerator.Allocate1D(v);
            using var ob = accelerator.Allocate1D(outp); using var dob = accelerator.Allocate1D(dout);
            using var dq = accelerator.Allocate1D<float>(q.Length); using var dk = accelerator.Allocate1D<float>(k.Length); using var dv = accelerator.Allocate1D<float>(v.Length);
            using var stats = accelerator.Allocate1D<float>(2 * heads * seq);
            var fdq = Fd(D(q), qv => Dot(Fwd(qv, D(k), D(v))));
            var fdk = Fd(D(k), kv => Dot(Fwd(D(q), kv, D(v))));
            var fdv = Fd(D(v), vv => Dot(Fwd(D(q), D(k), vv)));
            bool savedBlocked = BackwardKernels.UseBlockedAttentionBackward, savedGemm = BackwardKernels.UseGemmAttentionBackward;
            try
            {
                // the GEMM path (default), the blocked kernels, the per-element kernels: all three against the same finite differences
                foreach (var (gemm, blocked) in new[] { (true, true), (false, true), (false, false) })
                {
                    BackwardKernels.UseGemmAttentionBackward = gemm;
                    BackwardKernels.UseBlockedAttentionBackward = blocked;
                    reg.Backward.Attention(qb.View, kb.View, vb.View, ob.View, dob.View, dq.View, dk.View, dv.View, stats.View,
                        new BackwardKernels.AttnDims { Heads = heads, KvHeads = kvHeads, SeqQ = seq, SeqKV = seqKV, HeadDim = hd, Causal = causal, Window = window, KvOffset = kvOffset, Scale = (float)scale });
                    string tag = $"seq={seq} kvOffset={kvOffset} window={window} seqKV={seqKV} causal={causal} gemm={gemm} blocked={blocked}";
                    AssertGrad($"attention dq ({tag})", await dq.View.CopyToHostAsync(), fdq);
                    AssertGrad($"attention dk ({tag})", await dk.View.CopyToHostAsync(), fdk);
                    AssertGrad($"attention dv ({tag})", await dv.View.CopyToHostAsync(), fdv);
                }
            }
            finally { BackwardKernels.UseBlockedAttentionBackward = savedBlocked; BackwardKernels.UseGemmAttentionBackward = savedGemm; }
            notes.Add($"seq={seq} kvOffset={kvOffset} window={window} seqKV={seqKV}");
        }
        return "attention dq, dk, dv match finite differences: " + string.Join("; ", notes);
    });

    /// <summary>
    /// The input gradient through a frozen GGUF-quantized weight (BackwardKernels.MatMulTransposedQuant, used by MatMulGradInput for
    /// llama3.1:8b's Q4_K / Q6_K): dx = dy W^T against the ggml-verified CPU dequantization, per type.
    /// </summary>
    [TestMethod]
    public async Task Backward_MatMulTransposedQuant_MatchesDequantReference() => await RunTest(async accelerator =>
    {
        const int K = 256, N = 40;
        var notes = new List<string>();
        // M = 70 crosses the tiled kernel's 64-row tile (partial second tile); M = 3 is a single partial tile
        foreach (var (type, M) in new[] { (GGMLType.Q4_K, 3), (GGMLType.Q6_K, 3), (GGMLType.Q8_0, 3), (GGMLType.Q4_K, 70), (GGMLType.Q6_K, 70) })
        {
            var rng = new Random(560 + (int)type);
            int rb = RowBytes(type, K);
            var bytes = new byte[(N * rb + 3) & ~3];
            var W = new float[N * K];
            for (int n = 0; n < N; n++)
            {
                var row = MakeBlocks(type, K, rng);
                Buffer.BlockCopy(row, 0, bytes, n * rb, rb);
                Array.Copy(ReferenceDequant(type, row, K), 0, W, n * K, K);
            }
            var dy = RandomFloats(M * N, seed: 561);
            var want = new double[M * K];
            for (int m = 0; m < M; m++) for (int k = 0; k < K; k++) { double s = 0; for (int n = 0; n < N; n++) s += (double)dy[m * N + n] * W[n * K + k]; want[m * K + k] = s; }
            using var reg = new OperatorRegistry(accelerator);
            using var qb = accelerator.Allocate1D(bytes); using var db = accelerator.Allocate1D(dy); using var dx = accelerator.Allocate1D<float>(M * K);
            bool saved = BackwardKernels.UseTiledQuantT;
            try
            {
                foreach (bool tiled in new[] { true, false })
                {
                    BackwardKernels.UseTiledQuantT = tiled;
                    reg.Backward.MatMulTransposedQuant(db.View, qb.View, dx.View, M, K, N, type);
                    AssertGrad($"dy W^T {type} tiled={tiled}", await dx.View.CopyToHostAsync(), want, 1e-5);
                }
            }
            finally { BackwardKernels.UseTiledQuantT = saved; }
            notes.Add($"{type} M={M}");
        }
        return "dx = dy W^T through quantized W matches the CPU dequant reference: " + string.Join(", ", notes);
    });

    /// <summary>
    /// The tensor-core path of <see cref="BackwardKernels.MatMulTransposedQuant"/> (CUDA sm_80+: W decoded and transposed to bf16, then the bf16
    /// MMA GEMM): against the float64 CPU reference within bf16 rounding (relative to the largest |dx|), and with dy scaled by 1e-7 (a
    /// gradient far below f16's range) to the same relative error: bf16 keeps fp32's exponent. Shapes cross the 128-row and 128-column tiles.
    /// Added 2026-11-05.
    /// </summary>
    [TestMethod]
    public async Task Backward_MatMulTransposedQuant_TensorCores_MatchReference() => await RunTest(async accelerator =>
    {
        if (!SpawnDev.ILGPU.ML.Kernels.CudaCaps.TuringTensorCores(accelerator)) throw new UnsupportedTestException("CUDA sm_75+ tensor cores");
        var notes = new List<string>();
        // sm_80+: the bf16 path, then the Turing f16 + scale path (forced); sm_75: the Turing path only
        var paths = SpawnDev.ILGPU.ML.Kernels.CudaCaps.TensorCores(accelerator) ? new[] { false, true } : new[] { true };
        bool savedForce = SpawnDev.ILGPU.ML.Kernels.FusedDequantMatMul.ForceSm75Mma;
        try
        {
        foreach (bool turing in paths)
        foreach (var (type, M, K, N) in new[] { (GGMLType.Q4_K, 200, 512, 96), (GGMLType.Q6_K, 70, 256, 64), (GGMLType.Q8_0, 130, 288, 160) })
        {
            var rng = new Random(570 + (int)type);
            int rb = RowBytes(type, K);
            var bytes = new byte[(N * rb + 3) & ~3];
            var W = new float[N * K];
            for (int n = 0; n < N; n++)
            {
                var row = MakeBlocks(type, K, rng);
                Buffer.BlockCopy(row, 0, bytes, n * rb, rb);
                Array.Copy(ReferenceDequant(type, row, K), 0, W, n * K, K);
            }
            foreach (float dyScale in new[] { 1f, 1e-7f })
            {
                var dy = RandomFloats(M * N, seed: 571).Select(v => v * dyScale).ToArray();
                var want = new double[M * K];
                for (int m = 0; m < M; m++) for (int k = 0; k < K; k++) { double s = 0; for (int n = 0; n < N; n++) s += (double)dy[m * N + n] * W[n * K + k]; want[m * K + k] = s; }
                using var reg = new OperatorRegistry(accelerator);
                using var qb = accelerator.Allocate1D(bytes); using var db = accelerator.Allocate1D(dy); using var dx = accelerator.Allocate1D<float>(M * K);
                bool saved = BackwardKernels.UseTensorCoreQuantT;
                double worstRel = 0;
                try
                {
                    BackwardKernels.UseTensorCoreQuantT = true;
                    SpawnDev.ILGPU.ML.Kernels.FusedDequantMatMul.ForceSm75Mma = turing;
                    reg.Backward.MatMulTransposedQuant(db.View, qb.View, dx.View, M, K, N, type);
                    var got = await dx.View.CopyToHostAsync();
                    double scale = want.Max(Math.Abs);
                    for (int i = 0; i < want.Length; i++) worstRel = Math.Max(worstRel, Math.Abs(got[i] - want[i]) / scale);
                    {
                        // with an accumulator (GraphAutograd.FuseGradientSums): dx = dy W^T + acc in the GEMM epilogue, bitwise the separate add
                        var accv = RandomFloats(M * K, seed: 579).Select(v => v * dyScale * 7f).ToArray();
                        using var ab = accelerator.Allocate1D(accv);
                        using var dx2 = accelerator.Allocate1D<float>(M * K);
                        reg.Backward.MatMulTransposedQuant(db.View, qb.View, dx2.View, M, K, N, type, ab.View);
                        var withAcc = await dx2.View.CopyToHostAsync();
                        for (int i = 0; i < got.Length; i++)
                        {
                            float sum = got[i] + accv[i];
                            if (BitConverter.SingleToInt32Bits(withAcc[i]) != BitConverter.SingleToInt32Bits(sum))
                                throw new Exception($"{(turing ? "sm75 f16" : "bf16")} {type} M={M} K={K} N={N}: accumulate dx[{i}] = {withAcc[i]:R}, dx + acc = {sum:R}");
                        }
                    }
                    if (type is GGMLType.Q4_K or GGMLType.Q6_K)
                    {
                        // the 64 x 64 dequant-transpose writes the same 16-bit words as the 32 x 32 kernel: dx bit-identical
                        BackwardKernels.UseDequantTranspose64 = false;
                        reg.Backward.MatMulTransposedQuant(db.View, qb.View, dx.View, M, K, N, type);
                        var old32 = await dx.View.CopyToHostAsync();
                        for (int i = 0; i < got.Length; i++)
                            if (BitConverter.SingleToInt32Bits(got[i]) != BitConverter.SingleToInt32Bits(old32[i]))
                                throw new Exception($"{type} M={M} K={K} N={N}: 64 x 64 dequant-transpose dx[{i}] = {got[i]:R}, 32 x 32 kernel {old32[i]:R}");
                    }
                }
                finally { BackwardKernels.UseTensorCoreQuantT = saved; BackwardKernels.UseDequantTranspose64 = true; }
                // bf16 keeps 8 mantissa bits (2^-9 = 2e-3 relative per operand); N products of rounded operands accumulate in fp32
                // Turing: f16 operands (11 mantissa bits) after the power-of-two scale on dy
                if (worstRel > (turing ? 2e-3 : 1e-2)) throw new Exception($"{(turing ? "sm75 f16" : "bf16")} {type} M={M} K={K} N={N} dy x {dyScale}: tensor-core dx max |diff| / max |dx| = {worstRel:E2}");
                notes.Add($"{(turing ? "sm75 f16" : "bf16")} {type} {M}x{K}x{N} dy x {dyScale:G2}: {worstRel:E2}");
            }
        }
        }
        finally { SpawnDev.ILGPU.ML.Kernels.FusedDequantMatMul.ForceSm75Mma = savedForce; }
        var line = "tensor-core dy W^T vs float64, max |diff| / max |dx|: " + string.Join("; ", notes);
        Console.WriteLine("[Backward] " + line);
        return line;
    });

    /// <summary>
    /// The attention backward on tensor cores (<see cref="BackwardKernels.UseTensorCoreAttentionBackward"/>: bf16 on sm_80+, f16 with a device
    /// scale on sm_75, forced here through ForceSm75Mma) against the fp32 GEMM path (which <see cref="Backward_Attention_MatchesFiniteDifference"/>
    /// checks against finite differences), at head dim 64 with sequence lengths that need the 32-padding (150; 153 keys at kv offset 3), and
    /// with dout scaled by 1e-6 (a gradient below f16's normal range). Relative to each output's largest value. Added 2026-11-05.
    /// </summary>
    [TestMethod]
    public async Task Backward_Attention_TensorCores_MatchFp32() => await RunTest(async accelerator =>
    {
        if (!SpawnDev.ILGPU.ML.Kernels.CudaCaps.TuringTensorCores(accelerator)) throw new UnsupportedTestException("CUDA sm_75+ tensor cores");
        const int heads = 4, kvHeads = 2, hd = 64;
        var notes = new List<string>();
        bool savedTc = BackwardKernels.UseTensorCoreAttentionBackward, savedForce = SpawnDev.ILGPU.ML.Kernels.FusedDequantMatMul.ForceSm75Mma;
        try
        {
            foreach (var (seq, kvOffset, seqKV, doutScale) in new[] { (150, 0, 150, 1f), (150, 3, 153, 1f), (150, 0, 150, 1e-6f) })
            {
                var q = RandomFloats(seq * heads * hd, seed: 581); var k = RandomFloats(seqKV * kvHeads * hd, seed: 582);
                var v = RandomFloats(seqKV * kvHeads * hd, seed: 583);
                var dout = RandomFloats(seq * heads * hd, seed: 584).Select(x => x * doutScale).ToArray();
                var outp = RandomFloats(seq * heads * hd, seed: 585);
                using var reg = new OperatorRegistry(accelerator);
                using var qb = accelerator.Allocate1D(q); using var kb = accelerator.Allocate1D(k); using var vb = accelerator.Allocate1D(v);
                using var ob = accelerator.Allocate1D(outp); using var dob = accelerator.Allocate1D(dout);
                using var dq = accelerator.Allocate1D<float>(q.Length); using var dk = accelerator.Allocate1D<float>(k.Length); using var dv = accelerator.Allocate1D<float>(v.Length);
                using var stats = accelerator.Allocate1D<float>(2 * heads * seq);
                var dims = new BackwardKernels.AttnDims { Heads = heads, KvHeads = kvHeads, SeqQ = seq, SeqKV = seqKV, HeadDim = hd, Causal = 1, Window = 0, KvOffset = kvOffset, Scale = 1f / MathF.Sqrt(hd) };
                async Task<(float[] Q, float[] K, float[] V)> Run(bool tc, bool sm75)
                {
                    BackwardKernels.UseTensorCoreAttentionBackward = tc;
                    SpawnDev.ILGPU.ML.Kernels.FusedDequantMatMul.ForceSm75Mma = sm75;
                    reg.Backward.Attention(qb.View, kb.View, vb.View, ob.View, dob.View, dq.View, dk.View, dv.View, stats.View, dims);
                    return (await dq.View.CopyToHostAsync(), await dk.View.CopyToHostAsync(), await dv.View.CopyToHostAsync());
                }
                var want = await Run(false, false);
                var paths = SpawnDev.ILGPU.ML.Kernels.CudaCaps.TensorCores(accelerator) ? new[] { false, true } : new[] { true };
                foreach (bool sm75 in paths)
                {
                    var got = await Run(true, sm75);
                    double Rel(float[] a, float[] b) { double m = b.Max(x => Math.Abs((double)x)), w = 0; for (int i = 0; i < a.Length; i++) w = Math.Max(w, Math.Abs(a[i] - b[i])); return w / Math.Max(m, 1e-30); }
                    double rq = Rel(got.Q, want.Q), rk = Rel(got.K, want.K), rv = Rel(got.V, want.V);
                    string tag = $"{(sm75 ? "sm75 f16" : "bf16")} seq {seq} kv {seqKV} off {kvOffset} dout x {doutScale:G2}";
                    notes.Add($"{tag}: dq {rq:E1} dk {rk:E1} dv {rv:E1}");
                    // bf16 keeps 8 mantissa bits, f16 11: operands rounded, fp32 accumulate
                    // MEASURED 2026-11-05 CUDA: bf16 <= 4.6e-3, f16 <= 5.2e-4 (also at dout x 1e-6)
                    double tol = sm75 ? 2e-3 : 1e-2;
                    if (rq > tol || rk > tol || rv > tol) throw new Exception("tensor-core attention backward differs from fp32: " + string.Join("; ", notes));
                }
            }
        }
        finally { BackwardKernels.UseTensorCoreAttentionBackward = savedTc; SpawnDev.ILGPU.ML.Kernels.FusedDequantMatMul.ForceSm75Mma = savedForce; }
        var line = "tensor-core attention backward vs fp32, max |diff| / max |grad|: " + string.Join("; ", notes);
        Console.WriteLine("[Backward] " + line);
        return line;
    });

    /// <summary>
    /// The fused (flash) attention backward (BackwardKernels.UseFlashAttentionBackward, head dim 128, Kernels/MmaFlashAttnBwd.Generated.cs) on both
    /// tensor-core paths (bf16 on sm_80; scaled f16 on sm_75, forced here through ForceSm75Mma) against the fp32 GEMM path, over the mask shapes it
    /// skips blocks for: causal, causal at a kv offset (153 keys), dout x 1e-6 (below f16's normal range), a sliding window, and non-causal with more
    /// keys than queries, without and with a window to both sides; four query heads on one kv head (G = 4) and on two (G = 2). Relative to each output's largest value. Added 2026-11-05.
    /// </summary>
    [TestMethod]
    public async Task Backward_Attention_Flash_MatchFp32() => await RunTest(async accelerator =>
    {
        if (!SpawnDev.ILGPU.ML.Kernels.CudaCaps.TuringTensorCores(accelerator)) throw new UnsupportedTestException("CUDA sm_75+ tensor cores");
        const int heads = 4, hd = 128;
        var notes = new List<string>();
        bool savedTc = BackwardKernels.UseTensorCoreAttentionBackward, savedFlash = BackwardKernels.UseFlashAttentionBackward;
        bool savedForce = SpawnDev.ILGPU.ML.Kernels.FusedDequantMatMul.ForceSm75Mma;
        try
        {
            foreach (var (seq, kvOffset, seqKV, doutScale, causal, window, kvHeads) in new[] {
                (150, 0, 150, 1f, 1, 0, 2), (150, 3, 153, 1f, 1, 0, 2), (150, 0, 150, 1e-6f, 1, 0, 1), (150, 0, 150, 1f, 1, 40, 2), (100, 0, 130, 1f, 0, 0, 1), (100, 0, 130, 1f, 0, 20, 2) })
            {
                var q = RandomFloats(seq * heads * hd, seed: 591); var k = RandomFloats(seqKV * kvHeads * hd, seed: 592);
                var v = RandomFloats(seqKV * kvHeads * hd, seed: 593);
                var dout = RandomFloats(seq * heads * hd, seed: 594).Select(x => x * doutScale).ToArray();
                var outp = RandomFloats(seq * heads * hd, seed: 595);
                using var reg = new OperatorRegistry(accelerator);
                using var qb = accelerator.Allocate1D(q); using var kb = accelerator.Allocate1D(k); using var vb = accelerator.Allocate1D(v);
                using var ob = accelerator.Allocate1D(outp); using var dob = accelerator.Allocate1D(dout);
                using var dq = accelerator.Allocate1D<float>(q.Length); using var dk = accelerator.Allocate1D<float>(k.Length); using var dv = accelerator.Allocate1D<float>(v.Length);
                using var stats = accelerator.Allocate1D<float>(2 * heads * seq);
                var dims = new BackwardKernels.AttnDims { Heads = heads, KvHeads = kvHeads, SeqQ = seq, SeqKV = seqKV, HeadDim = hd, Causal = causal, Window = window, KvOffset = kvOffset, Scale = 1f / MathF.Sqrt(hd) };
                async Task<(float[] Q, float[] K, float[] V)> Run(bool tc, bool sm75)
                {
                    BackwardKernels.UseTensorCoreAttentionBackward = tc;
                    BackwardKernels.UseFlashAttentionBackward = tc;
                    SpawnDev.ILGPU.ML.Kernels.FusedDequantMatMul.ForceSm75Mma = sm75;
                    // poison the outputs with NaN: every element must be written (an unwritten one fails the <= comparison)
                    dq.CopyFromCPU(Enumerable.Repeat(float.NaN, q.Length).ToArray()); dk.CopyFromCPU(Enumerable.Repeat(float.NaN, k.Length).ToArray());
                    dv.CopyFromCPU(Enumerable.Repeat(float.NaN, v.Length).ToArray());
                    reg.Backward.Attention(qb.View, kb.View, vb.View, ob.View, dob.View, dq.View, dk.View, dv.View, stats.View, dims);
                    return (await dq.View.CopyToHostAsync(), await dk.View.CopyToHostAsync(), await dv.View.CopyToHostAsync());
                }
                var want = await Run(false, false);
                var paths = SpawnDev.ILGPU.ML.Kernels.CudaCaps.TensorCores(accelerator) ? new[] { false, true } : new[] { true };
                foreach (bool sm75 in paths)
                {
                    var got = await Run(true, sm75);
                    double Rel(float[] a, float[] b) { double m = b.Max(x => Math.Abs((double)x)), w = 0; for (int i = 0; i < a.Length; i++) w = Math.Max(w, Math.Abs(a[i] - b[i])); return w / Math.Max(m, 1e-30); }
                    double rq = Rel(got.Q, want.Q), rk = Rel(got.K, want.K), rv = Rel(got.V, want.V);
                    string tag = $"{(sm75 ? "sm75 f16" : "bf16")} seq {seq} kv {seqKV} off {kvOffset} causal {causal} window {window} G {heads / kvHeads} dout x {doutScale:G2}";
                    notes.Add($"{tag}: dq {rq:E1} dk {rk:E1} dv {rv:E1}");
                    // the materialised tensor-core path's bounds (Backward_Attention_TensorCores_MatchFp32): bf16 1e-2, f16 2e-3
                    double tol = sm75 ? 2e-3 : 1e-2;
                    if (!(rq <= tol && rk <= tol && rv <= tol)) throw new Exception("flash attention backward differs from fp32: " + string.Join("; ", notes));
                }
            }
        }
        finally
        {
            BackwardKernels.UseTensorCoreAttentionBackward = savedTc; BackwardKernels.UseFlashAttentionBackward = savedFlash;
            SpawnDev.ILGPU.ML.Kernels.FusedDequantMatMul.ForceSm75Mma = savedForce;
        }
        var line = "flash attention backward vs fp32, max |diff| / max |grad|: " + string.Join("; ", notes);
        Console.WriteLine("[Backward] " + line);
        return line;
    });

    /// <summary>
    /// The ONNX SoftmaxCrossEntropyLoss op (rewritten onto the device 2026-11-04): mean over the rows NOT ignored, sum, none, and the
    /// log_prob output, against a float64 CPU reference. The old body divided by every row even when rows were masked.
    /// </summary>
    [TestMethod]
    public async Task SoftmaxCrossEntropyLoss_Op_MatchesReference() => await RunTest(async accelerator =>
    {
        int rows = 6, C = 9, ignore = -100;
        var logits = RandomFloats(rows * C, seed: 551, scale: 3f);
        var labels = new float[] { 4, ignore, 0, 8, ignore, 2 };
        double Lse(int r) { double m = double.NegativeInfinity; for (int c = 0; c < C; c++) m = Math.Max(m, logits[r * C + c]); double z = 0; for (int c = 0; c < C; c++) z += Math.Exp(logits[r * C + c] - m); return m + Math.Log(z); }
        var perRow = Enumerable.Range(0, rows).Select(r => (int)labels[r] == ignore ? 0.0 : Lse(r) - logits[r * C + (int)labels[r]]).ToArray();
        int kept = labels.Count(l => (int)l != ignore);
        using var reg = new OperatorRegistry(accelerator);
        using var lb = accelerator.Allocate1D(logits); using var yb = accelerator.Allocate1D(labels);
        using var loss = accelerator.Allocate1D<float>(rows); using var lp = accelerator.Allocate1D<float>(rows * C); using var scratch = accelerator.Allocate1D<float>(1 + rows);
        var notes = new List<string>();
        foreach (var (red, name, want) in new[] { (1, "mean", new[] { perRow.Sum() / kept }), (2, "sum", new[] { perRow.Sum() }), (0, "none", perRow) })
        {
            reg.Backward.SoftmaxCrossEntropyLoss(lb.View, yb.View, loss.View, lp.View, scratch.View, rows, C, ignore, red);
            var got = await loss.View.SubView(0, want.Length).CopyToHostAsync();
            AssertGrad($"CE loss reduction={name}", got, want, 1e-5);
            notes.Add($"{name} {got[0]:F5}");
        }
        var gotLp = await lp.View.CopyToHostAsync();
        AssertGrad("CE log_prob", gotLp, Enumerable.Range(0, rows * C).Select(i => logits[i] - Lse(i / C)).ToArray(), 1e-5);
        return "SoftmaxCrossEntropyLoss: " + string.Join(", ", notes) + ", log_prob OK";
    });
}
