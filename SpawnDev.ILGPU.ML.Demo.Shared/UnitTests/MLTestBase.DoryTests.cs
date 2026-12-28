using System.Text.Json;
using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.GGUF;
using SpawnDev.ILGPU.ML.Tensors;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.ML.Demo.Shared.UnitTests;

// Dory 2.0 (dory2), whose middle blocks run several times. Its numbers against llama.cpp's: GgufKinds_MatchLlamaCpp_*; its scan against the host: GatedDeltaNet_*.
public abstract partial class MLTestBase
{
    /// <summary>The number of passes is the caller's choice: a file made for four, loaded with one, two or three, gives the logits of the same file with that number in its header, and not those of four. A number it was not trained for is refused.</summary>
    [TestMethod(Timeout = 120000)]
    public async Task Dory_PassesAreChosenByTheCaller() => await RunTest(async accelerator =>
    {
        RequireAtomicsAndScatter(accelerator);
        var http = GetHttpClient() ?? throw new UnsupportedTestException("HttpClient not available");
        var model = JsonDocument.Parse(await http.GetStringAsync("test-models/gguf-kinds.json")).RootElement.GetProperty("cases").EnumerateArray().First(m => m.GetProperty("name").GetString() == "dory2, four passes");
        int[] prompt = { 5, 17, 80, 33, 9, 41 };
        async Task<float[]> Logits(byte[] file, int? passes)
        {
            using var stream = new MemoryStream(file); var header = await GGUFParser.ParseHeaderAsync(stream); header.Passes = passes;
            using var session = await InferenceSession.CreateFromGGUFStreamAsync(accelerator, stream, parsedHeader: header, lastPositionLogits: true);
            using var ids = accelerator.Allocate1D(prompt.Select(t => (float)t).ToArray()); var o = await session.RunAsync(new Dictionary<string, Tensor> { ["input_ids"] = new Tensor(ids.View, new[] { 1, prompt.Length }, "input_ids") });
            var l = o["logits"]; var values = await l.Data.SubView(0, l.ElementCount).CopyToHostAsync(); session.ReturnOutputs(o); return values;
        }
        byte[] four = KindModel(model); var all = await Logits(four, null);
        foreach (int passes in new[] { 1, 2, 3 })
        {
            var asked = await Logits(four, passes); var made = await Logits(KindModel(model, null, ("dory2.num_loops", passes)), null);
            for (int i = 0; i < made.Length; i++) if (asked[i] != made[i]) throw new Exception($"{passes} passes: logit {i} is {asked[i]:G7}, and {made[i]:G7} from a file with that number");
            if (asked.Zip(all, (a, b) => Math.Abs(a - b)).Max() < 1e-2) throw new Exception($"{passes} passes give what four give: the number did nothing");
        }
        foreach (int wrong in new[] { 0, 5 })
        {
            bool refused = false; try { await Logits(four, wrong); } catch (ArgumentOutOfRangeException) { refused = true; }
            if (!refused) throw new Exception($"{wrong} passes were accepted");
        }
        // what a pass costs is known before the model is loaded: a store for the attention of each pass
        int Stores(int passes) { var header = GGUFParser.Parse(four); header.Passes = passes; return GGUFGraphBuilder.GetKvCacheGeometry(header).KvHeads.Count(h => h > 0); }
        if (Stores(1) != 1 || Stores(4) != 4) throw new Exception($"{Stores(1)} and {Stores(4)} K/V stores for one and four passes");
        long Work(int passes) { var header = GGUFParser.Parse(four); header.Passes = passes; return ModelNeeds.Of(header, four.Length).WorkBytes; }
        if (Work(1) >= Work(2) || Work(2) >= Work(4)) throw new Exception($"{Work(1)}, {Work(2)} and {Work(4)} bytes of work memory for one, two and four passes: they must grow");
    });

    /// <summary>Passes that share a store of keys and values: a prompt read at once gives what stores of their own give, bit for bit, since each pass sees its own keys then. Read in two parts it does not: the second part finds those of the last pass (llama.cpp's own test asks the same of it).</summary>
    [TestMethod(Timeout = 120000)]
    public async Task Dory_SharedStore_IsTheSameForAWholePrompt() => await RunTest(async accelerator =>
    {
        RequireAtomicsAndScatter(accelerator);
        var http = GetHttpClient() ?? throw new UnsupportedTestException("HttpClient not available");
        var model = JsonDocument.Parse(await http.GetStringAsync("test-models/gguf-kinds.json")).RootElement.GetProperty("cases").EnumerateArray().First(m => m.GetProperty("name").GetString()!.StartsWith("dory2, three passes"));
        int[] prompt = { 5, 17, 80, 33, 9, 41 };
        async Task<float[]> Logits(string mode, int cut)
        {
            byte[] file = KindModel(model, null, ("dory2.recurrent_kv_cache_mode", mode)); var header = GGUFParser.Parse(file); int vocab = (int)header.VocabSize; float[] last = Array.Empty<float>();
            using var session = InferenceSession.CreateFromGGUF(accelerator, file); using var kv = Kernels.GGUFDecodeKVCache.ForModel(accelerator, header, 64, Kernels.KVCachePrecision.F32);
            session.EnableGGUFDecode(kv);
            try
            {
                foreach (var (from, to) in cut == 0 ? new[] { (0, prompt.Length) } : new[] { (0, cut), (cut, prompt.Length) })
                {
                    using var part = accelerator.Allocate1D(prompt[from..to].Select(t => (float)t).ToArray()); var o = await session.RunDecodeStepAsync(new Dictionary<string, Tensor> { ["input_ids"] = new Tensor(part.View, new[] { 1, to - from }, "input_ids") });
                    var l = o["logits"]; last = await l.Data.SubView(l.ElementCount - vocab, vocab).CopyToHostAsync();
                }
            }
            finally { session.DisableGGUFDecode(); }
            return last;
        }
        double Apart(float[] a, float[] b) => a.Zip(b, (x, y) => (double)Math.Abs(x - y)).Max();
        float[] shared = await Logits("last_loop", 0), own = await Logits("per_loop", 0), ownCut = await Logits("per_loop", 3), sharedCut = await Logits("last_loop", 3);
        if (!shared.SequenceEqual(own)) throw new Exception($"a whole prompt with a shared store is {Apart(shared, own):G3} from the one with stores of their own");
        if (!(Apart(own, ownCut) < 1e-3)) throw new Exception($"with a store for each pass, a prompt in two parts is {Apart(own, ownCut):G3} from the whole one");
        if (!(Apart(shared, sharedCut) > 1e-2)) throw new Exception("with a shared store, a prompt in two parts gives what the whole one gives: the store is not shared");
    });
}
