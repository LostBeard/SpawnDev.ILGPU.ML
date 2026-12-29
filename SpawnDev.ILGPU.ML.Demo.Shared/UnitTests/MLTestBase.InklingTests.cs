using System.Text.Json;
using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.GGUF;
using SpawnDev.ILGPU.ML.Kernels;
using SpawnDev.ILGPU.ML.Operators;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.ML.Demo.Shared.UnitTests;

// The kernels Inkling 2 brings, each against the sum it stands for in double precision. The whole model against llama.cpp: GgufKinds_MatchLlamaCpp (three small ones).
public abstract partial class MLTestBase
{
    private static void Near(string what, float[] got, double[] want, double tolerance, int behind = 0)
    {
        double most = want.Max(Math.Abs); if (!(most > 1e-3)) throw new Exception($"{what}: nothing to compare");
        for (int i = 0; i < want.Length; i++) if (!(Math.Abs(got[i] - want[i]) <= tolerance * Math.Max(1, most))) throw new Exception($"{what}: value {i} of {want.Length} is {got[i]:G7} instead of {want[i]:G7}");
        for (int i = want.Length; i < want.Length + behind; i++) if (got[i] != -7f) throw new Exception($"{what}: wrote behind its output");
    }

    /// <summary>
    /// A short convolution over rows that come in one piece, and in parts of 1 to 11 with the ring between them: a part runs twice at the same place (as a recording does), and one is taken back after more rows than count. The ring begins full of
    /// large numbers, because a sequence may begin where another one ended.
    /// </summary>
    [TestMethod]
    public Task Inkling_CausalTaps_MatchTheSum() => RunTest(async accelerator =>
    {
        using var kernels = new InklingKernels(accelerator); int runs = 0;
        foreach (var (taps, heads, channels) in new[] { (2, 0, 6), (3, 2, 8), (4, 4, 8), (7, 0, 5), (12, 1, 3) })
        {
            const int T = 37; float scale = 1f / MathF.Sqrt(taps + 1); float[] x = RandomFloats(T * channels, 11 + taps, 1f), weight = RandomFloats(taps * channels, 12 + taps, 1f), own = RandomFloats(Math.Max(1, T * heads * taps), 13 + taps, 1f); var want = new double[T * channels];
            for (int t = 0; t < T; t++)
                for (int c = 0; c < channels; c++)
                {
                    double sum = x[t * channels + c];
                    for (int lag = 0; lag < taps && lag <= t; lag++) sum += ((double)weight[c * taps + taps - 1 - lag] + (heads == 0 ? 0 : own[(t * heads + c * heads / channels) * taps + lag])) * x[(t - lag) * channels + c];
                    want[t * channels + c] = sum * scale;
                }
            using var xs = accelerator.Allocate1D(x); using var ws = accelerator.Allocate1D(weight); using var os = accelerator.Allocate1D(own); using var output = accelerator.Allocate1D(Enumerable.Repeat(-7f, T * channels + 4).ToArray());
            kernels.CausalTaps(xs.View, ws.View, heads > 0 ? os.View : null, null, output.View, T, channels, taps, heads, 0, scale);
            Near($"{taps} taps, {heads} heads, one piece", await output.CopyToHostAsync<float>(0, T * channels + 4), want, 2e-6, 4);

            using var ring = accelerator.Allocate1D(Enumerable.Repeat(1e6f, InklingKernels.RingRows(taps) * channels).ToArray()); using var again = accelerator.Allocate1D(Enumerable.Repeat(-7f, T * channels + 4).ToArray());
            int past = 0; foreach (int part in new[] { 1, 1, 2, 9, 1, 3, 11, 1, 8 })
            {
                // rows that do not count: the ring takes them, and the part after them starts where they did
                int more = part == 3 ? 5 : 0;
                for (int turn = 0; turn < 2 && (turn == 0 || part + more <= InklingKernels.AgainTokens); turn++)
                {
                    int here = turn == 0 ? part + more : part;
                    kernels.CausalTaps(xs.View.SubView(past * channels, here * channels), ws.View, heads > 0 ? os.View.SubView(past * heads * taps, here * heads * taps) : null, ring.View, again.View.SubView(past * channels, here * channels), here, channels, taps, heads, past, scale);
                    kernels.KeepRows(xs.View.SubView(past * channels, here * channels), ring.View, here, channels, taps, past); runs++;
                }
                past += part;
            }
            if (past != T) throw new Exception($"{past} rows"); Near($"{taps} taps, {heads} heads, in parts", await again.CopyToHostAsync<float>(0, T * channels + 4), want, 2e-6, 4);
        }
        Console.WriteLine($"[Inkling] {runs} parts");
    });

    /// <summary>The mean over the depth: no earlier state, one and several, for one query and for several at once.</summary>
    [TestMethod]
    public Task Inkling_DepthMix_MatchesTheSum() => RunTest(async accelerator =>
    {
        using var kernels = new InklingKernels(accelerator);
        foreach (var (count, queries, W) in new[] { (0, 1, 24), (1, 3, 24), (3, 1, 100), (5, 4, 24), (6, 2, 2048) })        // narrower than the parts a row is summed in, no multiple of them, and a real width
        {
            const int T = 7; const float Eps = 1e-6f; float[] states = RandomFloats(Math.Max(1, count * T * W), 21 + count, 3f), current = RandomFloats(T * W, 22 + count, 0.2f), query = RandomFloats(queries * W, 23 + count, 4f);
            using var ss = accelerator.Allocate1D(states); using var cs = accelerator.Allocate1D(current); using var qs = accelerator.Allocate1D(query); using var scratch = accelerator.Allocate1D(Enumerable.Repeat(1e6f, InklingKernels.MixScratch(count, T, queries)).ToArray());
            using var parts = accelerator.Allocate1D(Enumerable.Repeat(1e6f, InklingKernels.MixPartValues(count, T, queries)).ToArray());
            var outputs = Enumerable.Range(0, queries).Select(_ => accelerator.Allocate1D(Enumerable.Repeat(-7f, T * W + 4).ToArray())).ToArray();
            try
            {
                kernels.DepthMix(count > 0 ? ss.View : null, cs.View, qs.View, outputs.Select(o => (ArrayView1D<float, Stride1D.Dense>)o.View).ToArray(), scratch.View, parts.View, count, T, W, Eps);
                for (int q = 0; q < queries; q++)
                {
                    var want = new double[T * W];
                    for (int t = 0; t < T; t++)
                    {
                        var rows = Enumerable.Range(0, count + 1).Select(s => { var row = s < count ? states[((s * T + t) * W)..((s * T + t + 1) * W)] : current[(t * W)..((t + 1) * W)]; double one = 1 / Math.Sqrt(row.Sum(v => (double)v * v) / W + Eps); return row.Select(v => v * one).ToArray(); }).ToArray();
                        var scores = rows.Select(row => row.Select((v, d) => v * query[q * W + d]).Sum() / Math.Sqrt(W)).ToArray(); double top = scores.Max(), sum = scores.Sum(s => Math.Exp(s - top));
                        for (int d = 0; d < W; d++) want[t * W + d] = rows.Select((row, s) => Math.Exp(scores[s] - top) / sum * row[d]).Sum();
                    }
                    Near($"{count} states of {W}, query {q} of {queries}", await outputs[q].CopyToHostAsync<float>(0, T * W + 4), want, 5e-6, 4);
                }
            }
            finally { foreach (var o in outputs) o.Dispose(); }
        }
    });

    /// <summary>Rows held to a length, with weights and without, before and behind the position from which they grow.</summary>
    [TestMethod]
    public Task Inkling_Clip_MatchesTheSum() => RunTest(async accelerator =>
    {
        using var kernels = new InklingKernels(accelerator);
        foreach (var (scaled, longest, past, floor, alpha) in new[] { (false, 2.2f, 0, 1f, 0f), (true, 1.2f, 0, 4f, 0.1f), (true, 1e6f, 20, 8f, 0.5f), (false, 2.2f, 1000, 4096f, 0.1f) })
        {
            const int T = 9, Heads = 3, W = 16; float[] x = RandomFloats(T * Heads * W, 31, 1f), scale = RandomFloats(Heads * W, 32, 1f); for (int i = 0; i < x.Length; i++) x[i] *= i / W % 4 == 0 ? 0.05f : 1f; var want = new double[x.Length]; int held = 0, free = 0;
            for (int row = 0; row < T * Heads; row++)
            {
                var v = Enumerable.Range(0, W).Select(d => (double)x[row * W + d] * (scaled ? scale[row % Heads * W + d] : 1)).ToArray(); double length = Math.Sqrt(v.Sum(a => a * a)), by = length > longest ? longest / length : 1; if (length > longest) held++; else free++;
                if (alpha > 0) by *= 1 + alpha * Math.Log(Math.Max(1, (past + row / Heads + 1.0) / floor)); for (int d = 0; d < W; d++) want[row * W + d] = v[d] * by;
            }
            if (longest < 10 && (held == 0 || free == 0)) throw new Exception($"{held} rows held, {free} free");
            using var xs = accelerator.Allocate1D(x); using var ws = accelerator.Allocate1D(scale); using var output = accelerator.Allocate1D(Enumerable.Repeat(-7f, x.Length + 4).ToArray());
            kernels.Clip(xs.View, scaled ? ws.View : null, output.View, T * Heads, W, Heads, longest, past, floor, alpha); Near($"scaled {scaled}, at most {longest}, from {past}, {alpha} behind {floor}", await output.CopyToHostAsync<float>(0, x.Length + 4), want, 2e-6, 4);
        }
    });

    /// <summary>Attention whose scores know how far a key lies behind its query, with a sink for each query: against the sums, with a window and without, keys within the table and behind its end, a prompt and a step behind one, both orders of the heads.</summary>
    [TestMethod]
    public Task FusedAttention_RelativeScores_MatchReference() => RunTest(async accelerator =>
    {
        using var attention = new FusedAttentionKernel(accelerator); int cases = 0;
        foreach (var (queries, past, window, extent, seqMajor) in new[] { (9, 0, 0, 5, true), (9, 0, 4, 4, true), (1, 30, 0, 64, true), (5, 21, 7, 7, false), (3, 70, 40, 16, true) })
        {
            const int H = 4, KV = 2, D = 8, R = 3; int keys = past + queries; float[] q = RandomFloats(H * queries * D, 41, 2f), k = RandomFloats(KV * keys * D, 42, 2f), v = RandomFloats(KV * keys * D, 43, 1f), of = RandomFloats(queries * H * R, 44, 2f), table = RandomFloats(extent * R, 45, 1f), sinks = RandomFloats(queries * H, 46, 2f);
            var want = new double[H * queries * D]; int At(int row, int head, int rows, int heads) => (seqMajor ? row * heads + head : head * rows + row) * D;
            for (int t = 0; t < queries; t++)
                for (int h = 0; h < H; h++)
                {
                    int first = window > 0 ? Math.Max(0, past + t - window + 1) : 0; var scores = new List<double> { sinks[t * H + h] };
                    for (int key = first; key <= past + t; key++)
                    {
                        double s = 0; for (int d = 0; d < D; d++) s += (double)q[At(t, h, queries, H) + d] * k[At(key, h / 2, keys, KV) + d]; s /= Math.Sqrt(D);
                        int far = past + t - key; if (far < extent) for (int r = 0; r < R; r++) s += (double)table[far * R + r] * of[(t * H + h) * R + r]; scores.Add(s);
                    }
                    double top = scores.Max(), sum = scores.Sum(s => Math.Exp(s - top));
                    for (int key = first; key <= past + t; key++) for (int d = 0; d < D; d++) want[At(t, h, queries, H) + d] += Math.Exp(scores[key - first + 1] - top) / sum * v[At(key, h / 2, keys, KV) + d];
                }
            using var qs = accelerator.Allocate1D(q); using var ks = accelerator.Allocate1D(k); using var vs = accelerator.Allocate1D(v); using var ofs = accelerator.Allocate1D(of); using var ts = accelerator.Allocate1D(table); using var ss = accelerator.Allocate1D(sinks); using var output = accelerator.Allocate1D(Enumerable.Repeat(-7f, want.Length + 4).ToArray());
            attention.ForwardStrided<float>(qs.View, ks.View, vs.View, output.View, H, KV, queries, keys, D, true, window > 0 ? window : int.MaxValue, past, 0f, keys * D, seqMajorOut: seqMajor, seqMajorQ: seqMajor, seqMajorKV: seqMajor, relative: new(ofs.View, ts.View, ss.View, R, extent));
            Near($"{queries} queries behind {past}, window {window}, table to {extent}", await output.CopyToHostAsync<float>(0, want.Length + 4), want, 5e-6, 4); cases++;
        }
        Console.WriteLine($"[Relative] {cases} cases");
    });

    /// <summary>
    /// The looping model with a pool of five experts for all its blocks, chosen by the host and chosen on the device: the logits it has with every expert on the device, for a prompt and for each token behind it. A looped block asks for its
    /// experts in every pass, and they lie in the file, in the count of the model's needs and in the pool once.
    /// </summary>
    [TestMethod(Timeout = 300000)]
    public Task Inkling_LoopedExperts_InAFewSlots_SameLogits() => RunTest(async accelerator =>
    {
        var http = GetHttpClient() ?? throw new UnsupportedTestException("HttpClient not available"); var routes = new HashSet<string>(); var was = ExpertRouting.Enabled; var rng = new Random(51);
        var model = JsonDocument.Parse(await http.GetStringAsync("test-models/gguf-kinds.json")).RootElement.GetProperty("cases").EnumerateArray().Single(c => c.GetProperty("name").GetString() == "inkling2_loop"); int[] tokens = Ints(model.GetProperty("runs")[1].GetProperty("prompt")).Take(14).ToArray();
        byte[] file = KindModel(model, all => all.Select(t =>
        {
            if (!t.Name.Contains("_exps.weight")) return t; var ne = t.Name.Contains("down") ? new long[] { 64, 64, 6 } : new long[] { 64, 128, 6 }; return (t.Name, ne, GGMLType.Q8_0, MakeBlocks(GGMLType.Q8_0, (int)(ne[0] * ne[1] * ne[2]), rng));
        }).ToList());
        var header = GGUFParser.Parse(file); int vocab = (int)header.VocabSize; long once = header.Tensors.Where(t => t.Name.Contains("_exps.weight")).Sum(t => GGMLTypes.TypeSize(t.Type, header.GetTensorElementCount(t)));
        if (ModelNeeds.Of(header, file.Length) is var needs && needs.ExpertBytes != once) throw new Exception($"{needs.ExpertBytes} bytes of experts, the file has {once}");

        async Task<List<float[]>> Logits(long? pool, bool device)
        {
            ExpertRouting.Enabled = device; using var stream = new MemoryStream(file); using var session = await InferenceSession.CreateFromGGUFStreamAsync(accelerator, stream, expertCacheBytes: pool); using var kv = Qwen4KvCache(accelerator, file, 40); var all = new List<float[]>();
            if (pool > 0 && session.Experts!.Slots != (pool == 1 << 26 ? 36 : 5)) throw new Exception($"{session.Experts.Slots} slots"); session.EnableGGUFDecode(kv);
            try { for (int at = 0; at < tokens.Length; at += at == 0 ? 6 : 1) { all.Add(await Qwen4DecodeStep(accelerator, session, (at == 0 ? tokens[..6] : tokens[at..(at + 1)]).Select(t => (float)t).ToArray(), vocab)); if (pool > 0) routes.Add($"{device}: {((MoEOperator)session.RegisteredOperators.Resolve("MoE")!).LastRoute}"); } }
            finally { session.DisableGGUFDecode(); }
            return all;
        }
        try
        {
            var want = await Logits(0, false); if (want[1].Max() - want[1].Min() < 0.1f) throw new Exception("logits that say nothing"); long slot;
            using (var stream = new MemoryStream(file)) using (var probe = await InferenceSession.CreateFromGGUFStreamAsync(accelerator, stream, expertCacheBytes: 1 << 26)) { slot = probe.Experts!.SlotBytes; if (probe.Experts.Slots != 36) throw new Exception($"{probe.Experts.Slots} slots for the 36 experts of six blocks"); }
            foreach (bool device in new[] { false, true })
            {
                if (device) want = await Logits(1 << 26, true);     // the device's exp differs from the host's in the last digit, and these random experts make much of it
                var got = await Logits(5 * slot + 17, device);
                for (int s = 0; s < want.Count; s++) for (int i = 0; i < want[s].Length; i++) if (!(Math.Abs(got[s][i] - want[s][i]) <= 2e-4f)) throw new Exception($"chosen by the {(device ? "device" : "host")}, step {s}: logit {i} is {got[s][i]:G7} instead of {want[s][i]:G7}");
            }
        }
        finally { ExpertRouting.Enabled = was; }
        Console.WriteLine($"[Inkling] routes: {string.Join(", ", routes)}");
    });
}
