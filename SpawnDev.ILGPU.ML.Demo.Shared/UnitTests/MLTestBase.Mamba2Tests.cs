using System.Text.Json;
using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.GGUF;
using SpawnDev.ILGPU.ML.Kernels;
using SpawnDev.ILGPU.ML.Tensors;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.ML.Demo.Shared.UnitTests;

// The mixer of Mamba 2 against its formulas in double precision. Whole models against llama.cpp: GgufKinds_MatchLlamaCpp (granitehybrid, falcon-h1, mamba2).
public abstract partial class MLTestBase
{
    /// <summary>What the mixer gives for the rows of its projection, and the state it leaves: the formulas as they are written, one token after the other.</summary>
    private static (double[] Output, double[] State) Mamba2Sums(Mamba2Sizes s, int T, float[] rows, float[] weight, float[] bias, float[] stepBias, float[] a, float[] skip)
    {
        double Silu(double x) => x / (1 + Math.Exp(-x)); var mixed = new double[s.Channels]; var state = new double[s.Inner * s.States]; var output = new double[T * s.Inner]; int width = s.Inner / s.Heads;
        for (int t = 0; t < T; t++)
        {
            for (int c = 0; c < s.Channels; c++) { double sum = bias[c]; for (int lag = 0; lag < s.Taps && lag <= t; lag++) sum += (double)weight[c * s.Taps + s.Taps - 1 - lag] * rows[(t - lag) * s.Row + s.Inner + c]; mixed[c] = Silu(sum); }
            for (int i = 0; i < s.Inner; i++)
            {
                int h = i / width, g = h / (s.Heads / s.Groups); double x = mixed[i], step = Math.Log(1 + Math.Exp((double)rows[t * s.Row + s.Inner + s.Channels + h] + stepBias[h])), sum = skip[h] * x;
                for (int n = 0; n < s.States; n++) { double v = state[i * s.States + n] = state[i * s.States + n] * Math.Exp(step * a[h]) + mixed[s.Inner + g * s.States + n] * x * step; sum += v * mixed[s.Inner + (s.Groups + g) * s.States + n]; }
                output[t * s.Inner + i] = sum * Silu(rows[t * s.Row + i]);
            }
        }
        return (output, state);
    }

    /// <summary>
    /// The mixer for a prompt in one piece, and in parts with its state and the last rows between them: what comes out, and the state behind it. The sizes take every way the group kernel shares its registers out (up to 128 numbers a channel, up to
    /// 256, up to 512), one more than it takes, heads whose channels do not fill a group, and several groups. The steps go from very small ones, as a trained model has them, to ones that forget everything.
    /// </summary>
    [TestMethod(Timeout = 120000)]
    public Task Mamba2_MatchesTheSums() => RunTest(async accelerator =>
    {
        const int T = 37; using var kernels = new Mamba2Kernels(accelerator); var report = new List<string>();
        foreach (var s in new[] { new Mamba2Sizes(24, 8, 2, 5, 4), new(64, 4, 1, 128, 4), new(20, 4, 4, 130, 2), new(12, 2, 1, 256, 3), new(6, 2, 2, 300, 4), new(4, 2, 1, 512, 1), new(4, 1, 1, 520, 4) })
        {
            float[] rows = RandomFloats(T * s.Row, 41 + s.States, 1.5f), weight = RandomFloats(s.Channels * s.Taps, 42, 0.8f), bias = RandomFloats(s.Channels, 43, 0.4f), stepBias = Enumerable.Range(0, s.Heads).Select(h => -7f + 9f * h / Math.Max(1, s.Heads - 1)).ToArray(),
                a = Enumerable.Range(0, s.Heads).Select(h => -0.1f - 15f * ((h * 5 + 1) % s.Heads) / s.Heads).ToArray(), skip = RandomFloats(s.Heads, 44, 1f); var (want, left) = Mamba2Sums(s, T, rows, weight, bias, stepBias, a, skip);
            using var rs = accelerator.Allocate1D(rows); using var ws = accelerator.Allocate1D(weight); using var bs = accelerator.Allocate1D(bias); using var ds = accelerator.Allocate1D(stepBias); using var es = accelerator.Allocate1D(a); using var ks = accelerator.Allocate1D(skip);
            string size = $"{s.Inner} channels, {s.Heads} heads, {s.Groups} groups, {s.States} states, {s.Taps} taps";
            foreach (var parts in new[] { new[] { T }, new[] { 1, 1, 2, 17, 1, 3, 12 } })
            {
                if (parts.Sum() != T) throw new Exception($"{parts.Sum()} tokens"); using var output = accelerator.Allocate1D(Enumerable.Repeat(-7f, T * s.Inner + 4).ToArray()); using var state = accelerator.Allocate1D(Enumerable.Repeat(-7f, s.Inner * s.States + 4).ToArray());
                state.View.SubView(0, s.Inner * s.States).CopyFromCPU(new float[s.Inner * s.States]); int past = 0;
                foreach (int n in parts)
                {
                    // a buffer for each part: WebGPU binds from multiples of 256 bytes
                    using var here = accelerator.Allocate1D(rows[(past * s.Row)..((past + n) * s.Row)]); using var before = accelerator.Allocate1D(Enumerable.Range(0, Math.Max(1, s.Before * s.Row)).Select(i => (past - s.Before) * s.Row + i is var at && at >= 0 ? rows[at] : 0f).ToArray());
                    using var mixed = accelerator.Allocate1D(Enumerable.Repeat(1e6f, n * s.Channels).ToArray()); using var made = accelerator.Allocate1D(Enumerable.Repeat(-7f, n * s.Inner).ToArray());
                    kernels.Convolve(here.View, before.View, ws.View, bs.View, mixed.View, n, s); kernels.Scan(here.View, mixed.View, ds.View, es.View, ks.View, made.View, state.View, n, s);
                    output.View.SubView(past * s.Inner, n * s.Inner).CopyFrom(made.View); await accelerator.SynchronizeAsync(); past += n;
                }
                string how = $"{size}, {parts.Length} parts"; float[] got = await output.CopyToHostAsync<float>(0, T * s.Inner + 4), kept = await state.CopyToHostAsync<float>(0, s.Inner * s.States + 4);
                Near(how, got, want, 4e-6, 4); Near(how + ", the state", kept, left, 4e-6, 4); report.Add($"{want.Select((w, i) => Math.Abs(got[i] - w)).Max() / want.Max(Math.Abs):G2}");
            }
        }
        Console.WriteLine($"[Mamba2] farthest from the sums, of the largest: {string.Join(" ", report)}");
    });

    /// <summary>ln(1 + e^x) keeps its digits where e^x is small: there the usual formula has lost half of them, and Mamba's steps lie there.</summary>
    [TestMethod]
    public async Task Mamba2_Softplus_KeepsItsDigits() => await RunPureTest(async () =>
    {
        await Task.CompletedTask; double most = 0;
        for (float x = -30f; x <= 40f; x += 0.013f)
        {
            double e = Math.Exp(x), want = e < 1e-5 ? e - e * e / 2 : Math.Log(1 + e), off = Math.Abs(Mamba2Kernels.Softplus(x) - want) / want; most = Math.Max(most, off);
            if (!(off < 4e-7)) throw new Exception($"softplus({x}) is {Mamba2Kernels.Softplus(x):G9} instead of {want:G9}");
        }
        Console.WriteLine($"[Mamba2] softplus: {most:G2}");
    });

    /// <summary>A step of three tokens of which only the first ones count (speculative decoding): the state goes back, and the tokens that follow have the logits they have without the step.</summary>
    [TestMethod(Timeout = 120000)]
    public async Task Mamba2_AStepTakenBack_LeavesNothing() => await RunTest(async accelerator =>
    {
        var http = GetHttpClient() ?? throw new UnsupportedTestException("HttpClient not available"); var cases = JsonDocument.Parse(await http.GetStringAsync("test-models/gguf-kinds.json")).RootElement.GetProperty("cases").EnumerateArray();
        byte[] file = KindModel(cases.Single(c => c.GetProperty("name").GetString() == "mamba2")); var (heads, dims) = GGUFGraphBuilder.GetKvCacheGeometry(GGUFParser.Parse(file)); if (heads.Any(h => h != 0)) throw new Exception("a model without attention keeps keys");
        using var session = InferenceSession.CreateFromGGUF(accelerator, file); using var ids = accelerator.Allocate1D<float>(16); int[] prompt = { 5, 17, 80, 33, 9, 41, 7 };
        async Task<float[]> Step(params int[] tokens)
        {
            ids.View.SubView(0, tokens.Length).CopyFromCPU(tokens.Select(t => (float)t).ToArray()); var o = await session.RunDecodeStepAsync(new() { ["input_ids"] = new Tensor(ids.View.SubView(0, tokens.Length), new[] { 1, tokens.Length }, "input_ids") });
            var l = o["logits"]; return await l.Data.SubView(l.ElementCount - 96, 96).CopyToHostAsync();
        }
        async Task<float[]> After(int[] first, int[] wrong, int keep, int next)
        {
            using var kv = new GGUFDecodeKVCache(accelerator, heads, dims, maxSeqLen: 64, precision: KVCachePrecision.F32); session.EnableGGUFDecode(kv);
            try
            {
                await Step(first); if (wrong.Length == 0) return await Step(next);
                int at = session.DecodePastLen; session.RecurrentState!.KeepNextStep(wrong.Length); await Step(wrong); session.RecurrentState!.TakeBack(keep, at); session.SetGGUFDecodePastLen(at + keep); return await Step(next);
            }
            finally { session.DisableGGUFDecode(); }
        }
        foreach (int keep in new[] { 0, 1, 2 })
        {
            int[] step = { 60, 61, 62 }; float[] want = await After(prompt.Concat(step.Take(keep)).ToArray(), Array.Empty<int>(), 0, 50), got = await After(prompt, step, keep, 50), all = await After(prompt.Concat(step).ToArray(), Array.Empty<int>(), 0, 50);
            double off = want.Zip(got, (w, g) => Math.Abs((double)w - g)).Max(), other = want.Zip(all, (w, g) => Math.Abs((double)w - g)).Max();
            if (!(off < 1e-4) || !(other > 1e-2)) throw new Exception($"{keep} of 3 kept: {off:G3} from the logits without the step, and all three tokens would make {other:G3}");
        }
    });
}
