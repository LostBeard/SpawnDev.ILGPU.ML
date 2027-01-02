using ILGPU;
using ILGPU.Runtime;
using ILGPU.Runtime.Cuda;
using SpawnDev.ILGPU.ML.GGUF;
using SpawnDev.ILGPU.ML.Kernels;
using SpawnDev.ILGPU.ML.Pipelines;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.ML.Demo.Shared.UnitTests;

public abstract partial class MLTestBase
{
    // ggml's q8_0 on the host: 32 values, their largest / 127 is the step, kept as a half. Codes into bytes, steps into halves, and the values that they stand for
    private static void GgmlRound8(ReadOnlySpan<float> x, Span<sbyte> codes, Span<ushort> steps, Span<float> values)
    {
        for (int b = 0; b < x.Length; b += 32)
        {
            float most = 0; for (int i = 0; i < 32; i++) most = MathF.Max(most, MathF.Abs(x[b + i])); float step = most / 127f, by = step != 0 ? 1f / step : 0f; var half = (System.Half)step; steps[b / 32] = BitConverter.HalfToUInt16Bits(half);
            for (int i = 0; i < 32; i++) { float s = x[b + i] * by; int c = (int)(s + (s >= 0 ? 0.5f : -0.5f)); codes[b + i] = (sbyte)c; values[b + i] = c * (float)half; }
        }
    }

    /// <summary>The K/V store in 8 bits: its bytes are ggml's q8_0 (a block of 256 values: their codes, then their 8 steps), written in pieces and by single tokens, and every attention kernel reads them as the values they stand for, compared with an fp32 store of exactly those:
    /// chunks of 16 and of 64 keys, heads with their own keys, windows, lists of keys, sinks, single tokens, a few, prompts.</summary>
    [TestMethod(Timeout = 300000)]
    public async Task<string> EightBitStore_GgmlsBytes_ReadAsTheirValues() => await RunTestWithResult(async accelerator =>
    {
        if (!FusedAttentionKernel.ReadsEightBits(accelerator))
        {
            using var other = new GGUFDecodeKVCache(accelerator, new[] { 2 }, new[] { 256 }, 64, KVCachePrecision.Q8); if (other.Precision != KVCachePrecision.F16) throw new Exception($"asked for 8 bits, which this backend does not read: {other.Precision}"); return "16 bits instead, as it should be";
        }
        using (var odd = new GGUFDecodeKVCache(accelerator, new[] { 3 }, new[] { 64 }, 64, KVCachePrecision.Q8)) if (odd.Precision != KVCachePrecision.F16) throw new Exception("a token of 192 values does not fill a block, and the store has 8 bits");
        int shortSteps = FusedAttentionKernel.ShortStepKeys, attentions = 0, prompts = 0; bool? direct = PromptCores.Direct, sums = PromptCores.ExactSums; double worst = 0; long checkedBytes = 0;
        try
        {
            using var fa = new FusedAttentionKernel(accelerator); var rnd = new Random(53);
            float[] R(int n, bool spread) { var a = new float[n]; for (int i = 0; i < n; i++) a[i] = (float)(rnd.NextDouble() * 2 - 1) * (spread ? MathF.Pow(2f, rnd.Next(-6, 5)) : 1f); return a; }
            foreach (var (H, KvH, D, before, window, budget, block, sinks) in new[]
            {
                (16, 2, 256, 60, 0, 0, 0, 0), (16, 2, 256, 2050, 0, 0, 0, 16), (32, 8, 128, 126, 0, 0, 0, 0), (64, 8, 64, 190, 70, 0, 0, 0), (8, 8, 128, 300, 0, 0, 0, 0), (8, 1, 512, 130, 0, 0, 0, 0), (16, 2, 256, 2050, 0, 512, 4, 0), (16, 2, 256, 300, 0, 16, 4, 0), (4, 4, 64, 0, 0, 0, 0, 0),
            })
            {
                int room = before + 40, rows = KvH * D; var k = R(room * rows, true); var v = R(room * rows, true); if (before > 8) Array.Clear(k, 5 * rows, 32);      // a step of 0
                using var store = new GGUFDecodeKVCache(accelerator, new[] { KvH }, new[] { D }, room + 3, KVCachePrecision.Q8); if (store.Precision != KVCachePrecision.Q8) throw new Exception($"{KvH} heads of {D}: {store.Precision}"); long all = 2L * (room + 3) * rows;
                if (accelerator.AcceleratorType != AcceleratorType.WebGPU && store.DeviceBytes != all / 256 * 272) throw new Exception($"{store.DeviceBytes} bytes for {all} values");
                using (var kd = accelerator.Allocate1D(k)) using (var vd = accelerator.Allocate1D(v))
                {
                    int at = 0; foreach (int n in new[] { 1, 2, 1, room - 4 }) { await store.WriteAsync(0, kd.View.SubView(at * rows, n * rows), vd.View.SubView(at * rows, n * rows), at, n); at += n; }
                    await accelerator.SynchronizeAsync();
                }
                var given = new[] { new float[k.Length], new float[v.Length] }; IPrefixRows file = store; if (file.ValueType != "Q8" || file.RowBytes.Length != 2 || file.RowBytes[0] != rows / 256 * 272) throw new Exception($"a file would have {file.ValueType}, {string.Join(" ", file.RowBytes)} bytes a row");
                for (int a = 0; a < 2; a++)
                {
                    var bytes = new byte[room * file.RowBytes[a]]; await file.ReadAsync(a, 0, bytes); var x = a == 0 ? k : v; var codes = new sbyte[256]; var steps = new ushort[8];
                    for (int b = 0; b < x.Length / 256; b++)
                    {
                        GgmlRound8(x.AsSpan(b * 256, 256), codes, steps, given[a].AsSpan(b * 256, 256));
                        for (int i = 0; i < 256; i++, checkedBytes++) if ((sbyte)bytes[b * 272 + i] != codes[i]) throw new Exception($"{KvH} heads of {D}, {(a == 0 ? "keys" : "values")}, block {b}, value {i} ({x[b * 256 + i]:R}): {(sbyte)bytes[b * 272 + i]}, ggml {codes[i]}");
                        for (int i = 0; i < 8; i++) if (BitConverter.ToUInt16(bytes, b * 272 + 256 + 2 * i) != steps[i]) throw new Exception($"block {b}, step {i}: {BitConverter.ToUInt16(bytes, b * 272 + 256 + 2 * i):X4}, ggml {steps[i]:X4}");
                    }
                }
                using var kf = accelerator.Allocate1D(given[0]); using var vf = accelerator.Allocate1D(given[1]); using var kh = accelerator.Allocate1D(given[0].Select(x => (global::ILGPU.Half)x).ToArray()); using var vh = accelerator.Allocate1D(given[1].Select(x => (global::ILGPU.Half)x).ToArray()); var (k8, v8) = (store.StoreK(0, "k").AsView<sbyte>(), store.StoreV(0, "v").AsView<sbyte>());
                foreach (int most in new[] { -1, int.MaxValue, 0 })       // as the library chooses, chunks of 16 keys, of 64
                foreach (int queries in new[] { 1, 3, 8, 37 })
                {
                    FusedAttentionKernel.ShortStepKeys = most; int eff = window > 0 ? window : int.MaxValue; using var q = accelerator.Allocate1D(R(H * queries * D, false)); var list = new float[Math.Max(1, queries * budget)];
                    for (int s = 0; s < queries; s++) for (int b = 0; b < budget; b++) { int complete = (before + s + 1) / block, skip = Math.Max(0, complete - budget); list[s * budget + b] = b + skip < complete ? b + skip : 1e6f; }
                    using var l = accelerator.Allocate1D(list); using var sink = accelerator.Allocate1D(R(Math.Max(1, sinks), false)); using var got = accelerator.Allocate1D<float>(H * queries * D); using var want = accelerator.Allocate1D<float>(H * queries * D);
                    ArrayView1D<float, Stride1D.Dense>? sinkView = sinks > 0 ? sink.View : null, listView = budget > 0 ? l.View : null; long ran = fa.SplitKeysCalls;
                    if (queries >= FusedAttentionKernel.FlashMinQueries && sinks == 0 && budget == 0 && PromptCores.Takes(accelerator, D) && accelerator.AcceleratorType == AcceleratorType.Cuda)
                    {
                        // a prompt on the tensor cores: a code times its step, rounded once, is the half in a store of 16 bits, so the same kernel over such a store gives the same bits
                        foreach (bool exact in new[] { false, true })
                        {
                            PromptCores.Direct = true; PromptCores.ExactSums = exact; long cores = PromptCores.DirectCalls;
                            fa.ForwardStrided(q.View, k8, v8, got.View, H, KvH, queries, before + queries, D, true, eff, before, 0f, (room + 3) * D, sinkView, sinks, true, true, true, listView, budget, block);
                            fa.ForwardStrided(q.View, kh.View, vh.View, want.View, H, KvH, queries, before + queries, D, true, eff, before, 0f, room * D, sinkView, sinks, true, true, true, listView, budget, block); await accelerator.SynchronizeAsync(); prompts++;
                            if (PromptCores.DirectCalls != cores + 2) throw new Exception($"{PromptCores.DirectCalls - cores} of 2 attentions of a prompt ran on the tensor cores"); var ge = await got.View.CopyToHostAsync(); var we = await want.View.CopyToHostAsync(); if (!(we.Max(MathF.Abs) > 0)) throw new Exception("only zeros");
                            for (int i = 0; i < ge.Length; i++) if (BitConverter.SingleToInt32Bits(ge[i]) != BitConverter.SingleToInt32Bits(we[i])) throw new Exception($"{H}/{KvH} heads of {D}, window {window}, {queries} queries after {before} keys{(exact ? ", fp32 sums" : "")}, value {i}: {ge[i]:R} from 8 bits, {we[i]:R} from the same values in 16");
                        }
                        PromptCores.Direct = direct; PromptCores.ExactSums = sums; continue;
                    }
                    fa.ForwardStrided(q.View, k8, v8, got.View, H, KvH, queries, before + queries, D, true, eff, before, 0f, (room + 3) * D, sinkView, sinks, true, true, true, listView, budget, block); if (fa.SplitKeysCalls != ran + 1) throw new Exception("another kernel ran");
                    fa.ForwardStrided(q.View, kf.View, vf.View, want.View, H, KvH, queries, before + queries, D, true, eff, before, 0f, room * D, sinkView, sinks, true, true, true, listView, budget, block); await accelerator.SynchronizeAsync(); attentions++;
                    var g = await got.View.CopyToHostAsync(); var w = await want.View.CopyToHostAsync(); float top = w.Max(MathF.Abs); if (!(top > 0)) throw new Exception("only zeros");
                    for (int i = 0; i < g.Length; i++) { double off = Math.Abs(g[i] - w[i]) / top; worst = Math.Max(worst, off); if (!(off <= 1e-5)) throw new Exception($"{H}/{KvH} heads of {D}, window {window}, budget {budget}, {queries} queries after {before} keys (chunks {most}), value {i}: {g[i]:R}, from fp32 {w[i]:R}"); }
                }
            }
        }
        finally { FusedAttentionKernel.ShortStepKeys = shortSteps; PromptCores.Direct = direct; PromptCores.ExactSums = sums; }
        return $"{checkedBytes:N0} codes as ggml's, {attentions} attentions, at most {worst:E1} of the largest value off; {prompts} of prompts with the bits of a 16 bit store";
    });

    /// <summary>Small models with the store in 8 bits: a prompt, tokens, a recorded step and its replays give what an fp32 store gives whose rows were rounded as ggml rounds, far closer than what the rounding itself moves. On CUDA also with a store that grows: the same bits.</summary>
    [TestMethod(Timeout = 300000)]
    public async Task<string> EightBitStore_Models_GiveWhatRoundedRowsGive() => await RunTestWithResult(async accelerator =>
    {
        if (!FusedAttentionKernel.ReadsEightBits(accelerator)) throw new UnsupportedTestException("stores of 8 bits are for CUDA, OpenCL and WebGPU");
        const int vocab = 32, max = 16384; var said = new List<string>(); bool cuda = accelerator.AcceleratorType == AcceleratorType.Cuda;
        foreach (var (name, bytes) in new[] { ("llama", BuildTinyQuantizedLlamaGGUF(1024, vocab, 1024, max, new Random(5))) })
        {
            var header = GGUFParser.Parse(bytes); var (heads, widths) = GGUFGraphBuilder.GetKvCacheGeometry(header); if (!GGUFDecodeKVCache.EightBitsFit(heads, widths)) throw new Exception($"{name}: {string.Join(" ", heads.Zip(widths))} do not fill blocks, this tests nothing");
            var rng = new Random(3); var text = Enumerable.Range(0, 4500).Select(_ => (float)rng.Next(1, vocab)).ToArray();
            async Task<List<float[]>> Run(KVCachePrecision precision, bool rounds, int first = 0)
            {
                using var session = InferenceSession.CreateFromGGUF(accelerator, bytes); session.Parts = null; using var kv = GGUFDecodeKVCache.ForModel(accelerator, header, max, precision, first); if (kv.Precision != precision) throw new Exception($"{name}: {kv.Precision}"); if (first > 0 && !kv.Grows) throw new Exception("does not grow");
                if (rounds) kv.RowFilter = (rows, width) => { var c = new sbyte[rows.Length]; var s = new ushort[rows.Length / 32]; GgmlRound8(rows.ToArray(), c, s, rows); };
                session.EnableGGUFDecode(kv); var got = new List<float[]>(); int at = 0; async Task Read(int n) { var l = await Qwen4DecodeStep(accelerator, session, text[at..(at + n)], vocab); got.Add(l[^vocab..]); at += n; }
                await Read(70); for (int i = 0; i < 6; i++) await Read(1); await Read(5); await Read(300); await Read(1);
                if (cuda && !rounds)
                {
                    using var argmax = new GpuArgMax(accelerator); var plan = await CudaDecodeCapture.TryCaptureAsync(session, text[at], argmax) ?? throw new Exception($"{name}: not recorded: {CudaDecodeCapture.LastRefusal}"); at++;
                    try { for (int i = 0; i < 5; i++, at++) got.Add(await plan.PatchAndReadLogitsAsync((int)text[at], at)); } finally { plan.Dispose(); }
                }
                else if (accelerator.AcceleratorType == AcceleratorType.WebGPU && !rounds)
                {
                    using var argmax = new GpuArgMax(accelerator); var plan = await WebGPUDecodeCapture.TryCaptureAsync(session, text[at], argmax) ?? throw new Exception($"{name}: not recorded"); at++;
                    try { for (int i = 0; i < 5; i++, at++) got.Add((await plan.PatchAndReadLogitsAsync(text[at], at)).ToArray()); } finally { plan.Dispose(); }
                }
                else { await Qwen4DecodeStep(accelerator, session, text[at..(at + 1)], vocab); at++; for (int i = 0; i < 5; i++) await Read(1); }
                if (first > 0) { await Read(4200 - at); await Read(1); } session.DisableGGUFDecode(); return got;
            }
            double Off(List<float[]> a, List<float[]> b) { double d = 0, n = 0; for (int s = 0; s < b.Count; s++) for (int i = 0; i < vocab; i++) { d += Math.Pow(a[s][i] - b[s][i], 2); n += Math.Pow(b[s][i], 2); } return Math.Sqrt(d / n); }
            var eight = await Run(KVCachePrecision.Q8, false); var rounded = await Run(KVCachePrecision.F32, true); var plain = await Run(KVCachePrecision.F32, false); double wrong = Off(eight, rounded), moves = Off(eight, plain); said.Add($"{name}: {wrong:E1} off rounded fp32, {moves:E1} off fp32");
            if (!(moves > 1e-5)) throw new Exception($"{name}: the rounding moves nothing ({moves:E1}), this tests nothing"); if (!(wrong < 0.2 * moves)) throw new Exception(said[^1]);
            if (cuda && accelerator.SupportsGrowingBuffers()) { var grown = await Run(KVCachePrecision.Q8, false, 4096); for (int s = 0; s < eight.Count; s++) for (int i = 0; i < vocab; i++) if (BitConverter.SingleToInt32Bits(eight[s][i]) != BitConverter.SingleToInt32Bits(grown[s][i])) throw new Exception($"{name}, answer {s}: a store that grows gives {grown[s][i]:R}, {eight[s][i]:R} without"); }
        }
        return string.Join("; ", said);
    });
}
