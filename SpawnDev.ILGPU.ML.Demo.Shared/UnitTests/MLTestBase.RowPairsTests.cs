using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.GGUF;
using SpawnDev.ILGPU.ML.Kernels;
using SpawnDev.ILGPU.ML.Pipelines;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.ML.Demo.Shared.UnitTests;

public abstract partial class MLTestBase
{
    /// <summary>
    /// One row times Q4_K, Q5_K and Q6_K with the row rounded once (FusedDequantMatMul.RowPairs.cs). Every launch that writes a row and rounds it: the row has the bits it has without, and the products have those of a rounding launch of its own;
    /// and those of kernels that round for themselves: whether a row was rounded before depends on what ran before and on where the pool put it, and no answer may depend on that (Q6_K's did until 2027-01-02). Q6_K also against f64. A row under another name, of another place or forgotten is not taken.
    /// </summary>
    [TestMethod(Timeout = 300000)]
    public async Task<string> RowPairs_SameBits() => await RunTestWithResult(async accelerator =>
    {
        if (accelerator.AcceleratorType != AcceleratorType.Cuda || !CudaCaps.Dp4a(accelerator)) throw new UnsupportedTestException("dp2a needs CUDA sm_61+");
        var (once, from, from6, inNorms) = (FusedDequantMatMul.RoundOnce, FusedDequantMatMul.PairsFrom, FusedDequantMatMul.PairsFromQ6, FusedDequantMatMul.RoundInNorms); using var norm = new NormalizationKernels(accelerator); var delta = new GatedDeltaNetOps(accelerator);
        var taken = new Dictionary<string, int>(); double worst = 0;
        try
        {
            FusedDequantMatMul.RoundInNorms = true;
            foreach (int K in new[] { 256, 1536, 2560, 4096 })
            {
                var rng = new Random(K); float[] Some(int n, float by) => Enumerable.Range(0, n).Select(_ => (rng.NextSingle() - .5f) * by).ToArray(); var gain = Some(K, 40f); System.Array.Clear(gain, 32, 32);
                using var a = accelerator.Allocate1D(Some(K, 6f)); using var b = accelerator.Allocate1D(Some(K, 20f)); using var w = accelerator.Allocate1D(Some(K, 3f)); using var w2 = accelerator.Allocate1D(gain); using var sum = accelerator.Allocate1D<float>(K);
                var matrices = new List<(GGMLType Type, int N, MemoryBuffer1D<byte, Stride1D.Dense> On, float[][] Rows)>();
                try
                {
                    foreach (var type in new[] { GGMLType.Q4_K, GGMLType.Q5_K, GGMLType.Q6_K }) foreach (int N in new[] { 37, 1026 })
                    {
                        int bytes = RowBytes(type, K); var raw = new byte[N * bytes]; var rows = new float[N][]; for (int n = 0; n < N; n++) { var one = MakeBlocks(type, K, rng); Buffer.BlockCopy(one, 0, raw, n * bytes, bytes); rows[n] = ReferenceDequant(type, one, K); }
                        matrices.Add((type, N, AllocatePadded(accelerator, raw), rows));
                    }
                    foreach (string which in new[] { "norm", "add, norm", "norm, add, norm", "gate", "gate gelu", "gate gelu tanh", "norm of heads" })
                    {
                        using var mm = new FusedDequantMatMul(accelerator); using var plain = accelerator.Allocate1D<float>(K); using var row = accelerator.Allocate1D<float>(K); plain.MemSetToZero(); row.MemSetToZero();
                        void Write(MemoryBuffer1D<float, Stride1D.Dense> to, FusedDequantMatMul.RoundedRow? also)
                        {
                            long before = mm.RowsRoundedByNorms;
                            switch (which)
                            {
                                case "norm": norm.RMSNorm(a.View, to.View, w2.View, 1, K, 1e-6f, 1, also); break;
                                case "add, norm": if (!norm.AddRMSNormFused(a.View, b.View, sum.View, to.View, w2.View, 1, K, 1e-6f, 1, also)) throw new Exception("no kernel"); break;
                                case "norm, add, norm": if (!norm.NormAdd(a.View, w.View, b.View, sum.View, w2.View, to.View, 1, K, 1e-6f, 1e-5f, .37f, also)) throw new Exception("no kernel"); break;
                                case "gate": if (also == null) new ActivationKernels(accelerator).SwiGLU(b.View, a.View, to.View, K); else if (!mm.TryGateRounded(b.View, a.View, to.View, K, GateKind.Silu, also)) throw new Exception("no kernel"); break;
                                case "gate gelu" or "gate gelu tanh":
                                    bool tanh = which.EndsWith("tanh"); if (also == null) new ElementWiseKernels(accelerator).Binary(b.View, a.View, to.View, K, tanh ? ElementWiseKernels.Functions.GatedGeluTanh : ElementWiseKernels.Functions.GatedGelu);
                                    else if (!mm.TryGateRounded(b.View, a.View, to.View, K, tanh ? GateKind.GeluTanh : GateKind.Gelu, also)) throw new Exception("no kernel"); break;
                                default: delta.GatedRmsNorm(a.View, w.View.SubView(0, 128), b.View, to.View, K / 128, 128, false, 1e-6f, also); break;
                            }
                            if (mm.RowsRoundedByNorms != before + (also == null ? 0 : 1)) throw new Exception($"{which}, {K}: {(also == null ? "rounded unasked" : "did not round")}");
                        }
                        async Task<float[]> Product(int m, FV_ of, string? name)
                        {
                            var (type, N, on, _) = matrices[m]; using var o = accelerator.Allocate1D(Enumerable.Repeat(-7f, N + 8).ToArray()); mm.ForwardRows(of.View, on.View, o.View.SubView(0, N), 1, K, N, type, null, name); await accelerator.SynchronizeAsync(); var got = await o.CopyToHostAsync<float>();
                            for (int i = N; i < N + 8; i++) if (got[i] != -7f) throw new Exception($"{mm.LastRowsKernel}: wrote behind its outputs"); return got;
                        }
                        static bool Same(float[] x, float[] y) => System.Runtime.InteropServices.MemoryMarshal.AsBytes(x.AsSpan()).SequenceEqual(System.Runtime.InteropServices.MemoryMarshal.AsBytes(y.AsSpan()));

                        FusedDequantMatMul.RoundOnce = true; Write(plain, null); Write(row, mm.RoundsPairs("h", row.View, K, GGMLType.Q4_K) ?? throw new Exception($"{K}: not asked for")); await accelerator.SynchronizeAsync(); var values = await plain.CopyToHostAsync<float>();
                        if (!Same(values, await row.CopyToHostAsync<float>())) throw new Exception($"{which}, {K}: another row when it is rounded too"); if (values.Distinct().Count() < K / 2) throw new Exception("a row that says nothing");
                        for (int m = 0; m < matrices.Count; m++)
                        {
                            var (type, N, _, rows) = matrices[m]; string what = $"{which}, {type} {K} -> {N}"; FusedDequantMatMul.PairsFrom = FusedDequantMatMul.PairsFromQ6 = int.MaxValue; long had = mm.PairsTaken; var got = await Product(m, new(row), "h"); string by = mm.LastRowsKernel; bool did = mm.PairsTaken > had;
                            if (did) taken[$"{type} {by.Split(' ')[0]}"] = taken.GetValueOrDefault($"{type} {by.Split(' ')[0]}") + 1; had = mm.PairsTaken;
                            FusedDequantMatMul.RoundOnce = false; var itself = await Product(m, new(plain), null); FusedDequantMatMul.RoundOnce = true; if (!Same(got, itself)) throw new Exception($"{what}, {by}: other bits than a kernel that rounds for itself");
                            FusedDequantMatMul.PairsFrom = FusedDequantMatMul.PairsFromQ6 = int.MaxValue; await Product(m, new(row), "g"); await Product(m, new(plain), "h"); await Product(m, new(row), null); if (mm.PairsTaken != had) throw new Exception($"{what}: took a row of another name or place");
                            using (var other = new FusedDequantMatMul(accelerator))
                            {
                                FusedDequantMatMul.PairsFrom = FusedDequantMatMul.PairsFromQ6 = 0; using var o = accelerator.Allocate1D(Enumerable.Repeat(-7f, N + 8).ToArray()); other.ForwardRows(plain.View, matrices[m].On.View, o.View.SubView(0, N), 1, K, N, type); await accelerator.SynchronizeAsync();
                                if (other.PairLaunches != (did ? 1 : 0)) throw new Exception($"{what}: {other.PairLaunches} rounding launches"); if (!Same(got, await o.CopyToHostAsync<float>())) throw new Exception($"{what}, {by}: other bits than after a rounding launch");
                            }
                            if (K == 4096) using (var asSet = new FusedDequantMatMul(accelerator))      // as it is set: a launch of its own for Q4_K and Q5_K, none for Q6_K, which rounds faster itself
                            {
                                (FusedDequantMatMul.PairsFrom, FusedDequantMatMul.PairsFromQ6) = (from, from6); using var o = accelerator.Allocate1D(Enumerable.Repeat(-7f, N + 8).ToArray()); asSet.ForwardRows(plain.View, matrices[m].On.View, o.View.SubView(0, N), 1, K, N, type); await accelerator.SynchronizeAsync();
                                int launches = did && K >= (type == GGMLType.Q6_K ? from6 : from) ? 1 : 0; if (asSet.PairLaunches != launches) throw new Exception($"{what}: {asSet.PairLaunches} rounding launches as it is set, {launches} expected"); if (!Same(got, await o.CopyToHostAsync<float>())) throw new Exception($"{what}, {by}: other bits as it is set");
                            }
                            for (int n = 0; n < N; n++) { double s = 0, x2 = 0, y2 = 0; for (int k = 0; k < K; k++) { double p = values[k], q = rows[n][k]; s += p * q; x2 += p * p; y2 += q * q; } double off = Math.Abs(got[n] - s) / Math.Max(Math.Sqrt(x2 * y2), 1e-9); if (!(off < 1e-4)) throw new Exception($"{what}, {by}: output {n} = {got[n]:G9}, expected {s:G9}"); worst = Math.Max(worst, off); }
                        }
                        FusedDequantMatMul.PairsFrom = FusedDequantMatMul.PairsFromQ6 = int.MaxValue; mm.ForgetPairs(); long last = mm.PairsTaken; for (int m = 0; m < matrices.Count; m++) await Product(m, new(row), "h"); if (mm.PairsTaken != last) throw new Exception("took a forgotten row");
                    }
                }
                finally { foreach (var m in matrices) m.On.Dispose(); }
            }
        }
        finally { (FusedDequantMatMul.RoundOnce, FusedDequantMatMul.PairsFrom, FusedDequantMatMul.PairsFromQ6, FusedDequantMatMul.RoundInNorms) = (once, from, from6, inNorms); }
        foreach (string type in new[] { "Q4_K", "Q5_K", "Q6_K" }) if (!taken.Keys.Any(k => k.StartsWith(type))) throw new UnsupportedTestException($"this card runs {type} on other kernels ({string.Join(", ", taken.Keys)})");
        return $"{string.Join(", ", taken.Select(t => $"{t.Key} x{t.Value}"))}; off by {worst:E1} at most";
    });
    private readonly record struct FV_(MemoryBuffer1D<float, Stride1D.Dense> On) { public ArrayView1D<float, Stride1D.Dense> View => On.View; }

    /// <summary>Recorded steps of the batch engine with every row rounded by what writes it (norms, gate, the attention's merge), with v on a second stream and without: the scores of steps whose products have it rounded by launches of their own, and none of those is left.</summary>
    [TestMethod(Timeout = 240000)]
    public async Task<string> GgufBatchDecoder_RowPairs_SameScores() => await RunTestWithResult(async accelerator =>
    {
        if (accelerator.AcceleratorType != AcceleratorType.Cuda || !CudaCaps.Dp4a(accelerator)) throw new UnsupportedTestException("dp2a needs CUDA sm_61+");
        var (once, from, from6, inNorms) = (FusedDequantMatMul.RoundOnce, FusedDequantMatMul.PairsFrom, FusedDequantMatMul.PairsFromQ6, FusedDequantMatMul.RoundInNorms); bool half = GgufBatchDecoder.HalfKvCache; var notes = new List<string>();
        try
        {
            (FusedDequantMatMul.RoundOnce, FusedDequantMatMul.PairsFrom, FusedDequantMatMul.PairsFromQ6) = (true, 0, 0);
            foreach (var type in new[] { GGMLType.Q4_K, GGMLType.Q5_K, GGMLType.Q6_K })
            {
            GgufBatchDecoder.HalfKvCache = type != GGMLType.Q5_K;      // the keys of this made-up Q5_K model are too large for fp16
            var file = WithVocabulary(BuildTinyQuantizedLlamaGGUF(1024, 32, 3072, 256, new Random(7), table: GGMLType.Q6_K, linears: type)); var want = new List<float[]>();      // wide enough for every product of a step to take it
            foreach (var (written, overlap) in new[] { (false, false), (true, false), (true, true) })
            {
                FusedDequantMatMul.RoundInNorms = written; using var dec = await GgufBatchDecoder.CreateAsync(accelerator, new MemoryStream(file), maxSeq: 128, maxBatch: 1); dec.OverlapV = overlap; var got = new List<float[]>(); string what = $"{type}, rounded where written {written}, second stream {overlap}";
                await dec.PrefillAsync(new[] { 5, 9, 2, 31, 17 }); var prompt = dec.RowsRounded; for (int s = 0; s < 40; s++) { await dec.StepAsync(new[] { (s * 7 + 3) % 32 }); got.Add(await dec.ReadLogitsAsync()); }
                if (dec.LastCudaCaptureRefusal is { } refusal) throw new Exception($"{what}: {refusal}"); if (dec.CaptureStats.Replays < 30) throw new Exception($"{what}: {dec.CaptureStats.Replays} recorded steps ran");
                var (taken, alone) = (dec.RowsRounded.Taken - prompt.Taken, dec.RowsRounded.Alone - prompt.Alone); notes.Add($"{what}: {taken} taken, {alone} launches"); if (taken + alone == 0) throw new UnsupportedTestException("this card runs the model on other kernels"); int least = type == GGMLType.Q6_K ? 8 : 10; if (written && (taken < least || alone > 0) || !written && alone < least) throw new Exception(notes[^1]);      // the five products of a step (Q6_K: four, gate and up have another kernel), run once and recorded once
                if (!written) { want = got; if (want.SelectMany(x => x).Distinct().Count() < 500) throw new Exception($"{what}: scores that say nothing, {want.SelectMany(x => x).Distinct().Count()} values: {string.Join(", ", want[0].Take(6))}; {string.Join(", ", want[^1].Take(6))}"); continue; }
                for (int s = 0; s < got.Count; s++) for (int i = 0; i < got[s].Length; i++) if (BitConverter.SingleToInt32Bits(got[s][i]) != BitConverter.SingleToInt32Bits(want[s][i])) throw new Exception($"{what}, step {s}, score {i}: {got[s][i]:R}, {want[s][i]:R} expected");
            }
            }
        }
        finally { (FusedDequantMatMul.RoundOnce, FusedDequantMatMul.PairsFrom, FusedDequantMatMul.PairsFromQ6, FusedDequantMatMul.RoundInNorms) = (once, from, from6, inNorms); GgufBatchDecoder.HalfKvCache = half; }
        return string.Join("; ", notes);
    });
}
