using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.GGUF;
using SpawnDev.ILGPU.ML.Kernels;
using SpawnDev.ILGPU.ML.Operators;
using SpawnDev.ILGPU.ML.Tensors;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.ML.Demo.Shared.UnitTests;

public abstract partial class MLTestBase
{
    /// <summary>
    /// Files whose experts have the gate and the up matrix behind one another in one tensor (<c>ffn_gate_up_exps</c>, llama.cpp's --fuse-gate-up-exps) give the numbers of the same experts in two tensors, on every way they run: one token, a few,
    /// a prompt; all experts on the device, a store with fewer slots than experts, chosen by the host and by the device; types the grouped products take, one with them switched off, and fp32.
    /// </summary>
    [TestMethod(Timeout = 600000)]
    public Task MoE_JoinedGateAndUp_SameAsApart() => RunTest(accelerator => OneTensorForTwo(accelerator, false));

    /// <summary>Experts without a gate, down(relu(up(x))^2) (Nemotron 3), on every way they run: the numbers of gated ones whose gate has the values of their up matrix, relu(gate) * up. The matrix is on the device once.</summary>
    [TestMethod(Timeout = 600000)]
    public Task MoE_Gateless_SameAsAGateLikeUp() => RunTest(accelerator => OneTensorForTwo(accelerator, true));

    private static async Task OneTensorForTwo(Accelerator accelerator, bool gateless)
    {
        bool cpu = accelerator.AcceleratorType == AcceleratorType.CPU, choose = new ExpertRouter(accelerator).Supports(5, 2), launches = false; const int Embd = 256, Ff = 256, Experts = 5, TopK = 2, Matrix = Embd * Ff;
        var routes = new HashSet<string>(); double worst = 0; int runs = 0; bool was = FusedDequantMatMul.ExpertsOneLaunch;
        try
        {
        foreach (var (gateUp, downType) in new[] { (GGMLType.Q4_K, GGMLType.Q6_K), (GGMLType.Q3_K, GGMLType.Q5_K), (GGMLType.Q8_0, GGMLType.Q4_K), (GGMLType.F32, GGMLType.F32) })
        {
            FusedDequantMatMul.ExpertsOneLaunch = gateUp != GGMLType.Q8_0; bool raw = gateUp == GGMLType.F32, pairs; var rng = new Random(40 + (int)gateUp); using (var ops = new OperatorRegistry(accelerator)) pairs = !raw && ops.FusedDequant.SupportsExperts(gateUp, downType, Embd, Ff); launches |= pairs;
            byte[] Bytes(GGMLType type) => type == GGMLType.F32 ? RandomFloats(Experts * Matrix, rng.Next()).SelectMany(BitConverter.GetBytes).ToArray() : MakeBlocks(type, Experts * Matrix, rng);
            byte[] gate = Bytes(gateUp), up = gateless ? gate : Bytes(gateUp), down = Bytes(downType), both = gateless ? up : new byte[gate.Length + up.Length]; int one = gate.Length / Experts;
            if (!gateless) for (int e = 0; e < Experts; e++) { gate.AsSpan(e * one, one).CopyTo(both.AsSpan(2 * e * one)); up.AsSpan(e * one, one).CopyTo(both.AsSpan((2 * e + 1) * one)); }
            // small: a prompt's rows run on the tensor cores of a CUDA card, whose inputs are fp16, and gate * up of these random matrices passes 65,504 with an x around 1
            var x = RandomFloats(40 * Embd, 7).Select(v => raw ? v : v * 1e-3f).ToArray(); using var xBuf = accelerator.Allocate1D(x); using var router = accelerator.Allocate1D(RandomFloats(Experts * Embd, 8)); using var none = accelerator.Allocate1D<float>(4);

            async Task<float[]> Run(bool joined, bool stored, bool routed, int T)
            {
                var file = joined ? new Dictionary<string, byte[]> { ["both"] = both, ["down"] = down } : new Dictionary<string, byte[]> { ["gate"] = gate, ["up"] = up, ["down"] = down }; string g = joined ? "both" : "gate", u = joined ? "both" : "up";
                using var registry = new OperatorRegistry(accelerator) { QuantizedWeightTypes = raw ? new Dictionary<string, GGMLType>() : file.Keys.ToDictionary(n => n, n => n == "down" ? downType : gateUp) };
                using var store = stored ? new ExpertStore(accelerator, 1, Experts) : null; using var routing = routed ? new ExpertRouting(accelerator, new[] { new[] { g, u, "down" } }, Experts, TopK, MoEOperator.FewTokens, joined && gateless) : null;
                if (store != null)
                {
                    foreach (var (name, bytes) in file) store.AddTensor(name, 0, bytes.Length / Experts); foreach (var (name, bytes) in file) store.Fill(name, bytes);
                    store.Open(4 * file.Values.Sum(b => (b.Length / Experts + 255L) / 256 * 256), TopK); registry.Experts = store;
                }
                registry.Routing = routing; var buffers = stored || raw ? null : file.ToDictionary(f => f.Key, f => AllocatePadded(accelerator, f.Value));
                var floats = raw ? file.ToDictionary(f => f.Key, f => accelerator.Allocate1D(System.Runtime.InteropServices.MemoryMarshal.Cast<byte, float>(f.Value).ToArray())) : null;
                using var moe = new MoEOperator(registry); var pool = new BufferPool(accelerator); using var output = accelerator.Allocate1D(Enumerable.Repeat(float.NaN, T * Embd).ToArray());
                try
                {
                    Tensor Weight(string name) => raw ? new(floats![name].View, new[] { file[name].Length / 4 / Embd, Embd }, name) : new(none.View, new[] { 1, 4 }, name);
                    await moe.ExecuteAsync(new OnnxOpContext
                    {
                        Inputs = new Tensor[] { new(xBuf.View.SubView(0, T * Embd), new[] { T, Embd }, "x"), new(router.View, new[] { Experts, Embd }, "router"), null!, Weight(g), null!, Weight(u), null!, Weight("down"), null! },
                        Outputs = new[] { new Tensor(output.View, new[] { T, Embd }, "out") },
                        Attributes = new Dictionary<string, object> { ["n_expert"] = (long)Experts, ["n_expert_used"] = (long)TopK, ["n_ff"] = (long)Ff, ["act"] = gateless ? "relu" : "silu", ["gateless"] = joined && gateless ? 1L : 0L },
                        Pool = pool, InputNames = new[] { "x", "router", "", g, "", u, "", "down", "" }, Registry = registry, QuantizedWeights = buffers?.ToDictionary(b => b.Key, b => (ArrayView1D<byte, Stride1D.Dense>)b.Value.View),
                    });
                    await accelerator.SynchronizeAsync(); if (joined) routes.Add($"{moe.LastRoute}{(stored ? ", store" : "")}"); if (routed && moe.LastRoute != "routed" && (store == null || Math.Min(T * TopK, Experts) <= store.SlotsFor(0))) throw new Exception($"{gateUp}, {T} tokens: ran {moe.LastRoute}");
                    return await output.CopyToHostAsync<float>();
                }
                finally { await accelerator.SynchronizeAsync(); pool.Dispose(); foreach (var b in buffers?.Values.Cast<IDisposable>() ?? []) b.Dispose(); foreach (var b in floats?.Values.Cast<IDisposable>() ?? []) b.Dispose(); }
            }

            foreach (int T in cpu ? new[] { 1, 3, 12 } : new[] { 1, 3, 40 }) foreach (bool stored in raw ? new[] { false } : new[] { false, true }) foreach (bool routed in choose && pairs && T <= MoEOperator.FewTokens ? new[] { false, true } : new[] { false })
            {
                float[] want = await Run(false, stored, routed, T), got = await Run(true, stored, routed, T); double top = want.Max(v => Math.Abs((double)v)); runs++;
                if (!(top > 1e-3) || want.Any(v => !float.IsFinite(v))) throw new Exception($"{gateUp}, {T} tokens: the experts in two tensors give nothing to compare with: {want.Count(v => !float.IsFinite(v))} of {want.Length} values are no numbers, the largest is {top:G4}");
                for (int i = 0; i < want.Length; i++) worst = Math.Max(worst, Math.Abs((double)got[i] - want[i]) is var off && off <= 1e-6 * top ? off / top : throw new Exception($"{gateUp} / {downType}, {T} tokens{(stored ? ", store" : "")}{(routed ? ", chosen on the device" : "")}: value {i} is {got[i]:G9}, from two tensors {want[i]:G9} (largest {top:G4})"));
            }
        }
        }
        finally { FusedDequantMatMul.ExpertsOneLaunch = was; }
        bool grouped = accelerator.AcceleratorType is not (AcceleratorType.WebGL or AcceleratorType.Wasm) && accelerator.MaxGroupSize.X >= 256;
        foreach (string route in new[] { "per-expert", "per-expert, store" }.Concat(launches ? new[] { "one-launch", "one-launch, store" } : []).Concat(grouped ? new[] { "expert-rows", "expert-rows, store" } : []).Concat(choose && launches ? new[] { "routed", "routed, store" } : []))
            if (!routes.Contains(route)) throw new Exception($"no run went the way '{route}': {string.Join("; ", routes)}");
        Console.WriteLine($"[MoE] {(gateless ? "no gate" : "gate and up in one tensor")}: {runs} runs, worst {worst:E1}; {string.Join("; ", routes)}");
    }

    /// <summary>A model file with such experts loads and gives the logits of the one with two tensors; what it needs on the device is the same, and the header check does not object to it.</summary>
    [TestMethod(Timeout = 300000)]
    public Task GGUF_JoinedExperts_SameLogits() => RunTest(async accelerator =>
    {
        var http = GetHttpClient() ?? throw new UnsupportedTestException("HttpClient not available"); int models = 0;
        foreach (var model in System.Text.Json.JsonDocument.Parse(await http.GetStringAsync("test-models/gguf-kinds.json")).RootElement.GetProperty("cases").EnumerateArray())
        {
            string name = model.GetProperty("name").GetString()!; if (name is not ("qwen3moe" or "qwen35moe" or "gemma4, experts")) continue; models++;
            if (accelerator.AcceleratorType == AcceleratorType.WebGL && name == "qwen35moe") { Console.WriteLine($"[Joined] {name}: not on WebGL, a delta net needs several stores a thread"); continue; }
            byte[] apart = KindModel(model), joined = KindModel(model, JoinExperts); var ids = Ints(model.GetProperty("runs")[0].GetProperty("prompt"));
            var (a, b) = (GGUFParser.Parse(apart), GGUFParser.Parse(joined)); if (b.Tensors.Any(t => t.Name.Contains("ffn_up_exps")) || !b.Tensors.Any(t => t.Name.Contains("ffn_gate_up_exps"))) throw new Exception($"{name}: the experts were not joined");
            // fp32 experts are always on the device, so they do not count as experts that may stay outside; the same model with its gate and up matrices in Q8_0 has some
            foreach (bool quantized in new[] { false, true })
            {
                byte[] one = quantized ? KindModel(model, InQ8) : apart, both = quantized ? KindModel(model, t => JoinExperts(InQ8(t))) : joined; var (needsA, needsB) = (ModelNeeds.Of(GGUFParser.Parse(one), one.Length), ModelNeeds.Of(GGUFParser.Parse(both), both.Length));
                if (needsA.ExpertBytes > 0 != quantized || needsA.ExpertBytes != needsB.ExpertBytes || needsA.WeightBytes != needsB.WeightBytes) throw new Exception($"{name}, {(quantized ? "Q8_0" : "fp32")}: joined {needsB}, apart {needsA}");
            }
            string missing = string.Join("; ", GgufSupport.Of(b).Missing); if (missing != string.Join("; ", GgufSupport.Of(a).Missing)) throw new Exception($"{name}: the header check says {missing}");
            async Task<float[]> Logits(byte[] gguf)
            {
                using var stream = new MemoryStream(gguf); using var session = await InferenceSession.CreateFromGGUFStreamAsync(accelerator, stream); using var input = accelerator.Allocate1D(ids.Select(i => (float)i).ToArray());
                var o = await session.RunAsync(new Dictionary<string, Tensor> { ["input_ids"] = new Tensor(input.View, new[] { 1, ids.Length }, "input_ids") }); var l = o.TryGetValue("logits", out var x) ? x : o.Values.First();
                var all = await l.Data.SubView(0, l.ElementCount).CopyToHostAsync(); session.ReturnOutputs(o); return all;
            }
            float[] want = await Logits(apart), got = await Logits(joined); double top = want.Max(v => Math.Abs((double)v)); if (got.Length != want.Length || !(top > 1e-3)) throw new Exception($"{name}: {got.Length} logits, {want.Length} expected");
            for (int i = 0; i < want.Length; i++) if (!(Math.Abs((double)got[i] - want[i]) <= 1e-6 * top)) throw new Exception($"{name}: logit {i} is {got[i]:G9}, from two tensors {want[i]:G9}");
        }
        if (models != 3) throw new Exception($"{models} models");
    });

    // gate and up matrices of the experts as Q8_0 (zeros: for what is read from the header only)
    private static List<(string, long[], GGMLType, byte[])> InQ8(List<(string Name, long[] Ne, GGMLType Type, byte[] Data)> tensors) =>
        tensors.Select(t => t.Name.Contains("ffn_gate_exps") || t.Name.Contains("ffn_up_exps") ? (t.Name, t.Ne, GGMLType.Q8_0, new byte[t.Data.Length / 4 / 32 * 34]) : (t.Name, t.Ne, t.Type, t.Data)).ToList();

    // the same tensors with an expert's gate and up matrix behind one another
    private static List<(string, long[], GGMLType, byte[])> JoinExperts(List<(string Name, long[] Ne, GGMLType Type, byte[] Data)> apart)
    {
        var tensors = new List<(string, long[], GGMLType, byte[])>();
        foreach (var t in apart)
        {
            if (t.Name.Contains("ffn_up_exps")) continue; if (!t.Name.Contains("ffn_gate_exps")) { tensors.Add(t); continue; }
            var up = apart.Single(o => o.Name == t.Name.Replace("ffn_gate_exps", "ffn_up_exps")); int experts = (int)t.Ne[2], one = t.Data.Length / experts; var both = new byte[2 * t.Data.Length];
            for (int e = 0; e < experts; e++) { t.Data.AsSpan(e * one, one).CopyTo(both.AsSpan(2 * e * one)); up.Data.AsSpan(e * one, one).CopyTo(both.AsSpan((2 * e + 1) * one)); }
            tensors.Add((t.Name.Replace("ffn_gate_exps", "ffn_gate_up_exps"), new[] { t.Ne[0], 2 * t.Ne[1], t.Ne[2] }, t.Type, both));
        }
        return tensors;
    }
}
