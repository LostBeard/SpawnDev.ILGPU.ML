using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.GGUF;
using SpawnDev.ILGPU.ML.Kernels;
using SpawnDev.ILGPU.ML.Pipelines;
using SpawnDev.ILGPU.ML.Preprocessing;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.ML.Demo.Shared.UnitTests;

public abstract partial class MLTestBase
{
    /// <summary>
    /// The beginning of a context goes into a file and, in a new generator, back: the next prompt reads only its last token and has the answer it had, on the session engine (fp16 and fp32 stores) and on the batch decoder. A part of
    /// it, a smaller context, and files that must not be taken: of a model with other weights, of the other engine, damaged, cut off, none at all.
    /// </summary>
    [TestMethod(Timeout = 300000)]
    public async Task GgufGenerator_PrefixInAFile_ComesBack() => await RunTest(async accelerator =>
    {
        using var _simt = PinSimtGemm(); var assets = GetHttpClient() ?? throw new UnsupportedTestException("HttpClient not available"); const int N = 40, New = 6;
        var bytes = await assets.GetByteArrayAsync("test-train/tiny-llama-f16.gguf"); bool both = accelerator.AcceleratorType is AcceleratorType.Cuda or AcceleratorType.OpenCL or AcceleratorType.WebGPU;
        var prompt = Enumerable.Range(0, N).Select(i => (i * 7 + 5) % 32).ToArray(); var config = new GenerationConfig { MaxNewTokens = New }; var files = new Dictionary<GgufEngine, byte[]>();
        Task<GgufGenerator> Make(GgufEngine engine, KVCachePrecision precision, byte[]? file = null, int room = 64) => GgufGenerator.CreateAsync(accelerator, new MemoryStream(file ?? bytes), room, engine: engine, ownsStream: true, kvPrecision: precision);

        foreach (var (engine, precision) in both ? new[] { (GgufEngine.Generator, KVCachePrecision.F16), (GgufEngine.Generator, KVCachePrecision.F32), (GgufEngine.BatchDecoder, KVCachePrecision.F32), (GgufEngine.BatchDecoder, KVCachePrecision.F16) }
            : new[] { (GgufEngine.Generator, KVCachePrecision.F16), (GgufEngine.Generator, KVCachePrecision.F32) })
        {
            string what = $"{engine}, {precision}"; int[] want; byte[] all, part;
            using (var gen = await Make(engine, precision))
            {
                if (await gen.SavePrefixAsync(new MemoryStream()) != 0) throw new Exception($"{what}: something was saved before anything was read");
                want = (await gen.GenerateAsync(prompt, config)).GeneratedTokenIds;
                var would = gen.PrefixToSave(N); var to = new MemoryStream(); int n = await gen.SavePrefixAsync(to, N); all = to.ToArray(); if (n != N) throw new Exception($"{what}: {n} tokens saved, {N} asked for");
                if (would.Tokens != N || would.Bytes > all.Length || all.Length - would.Bytes > 4096) throw new Exception($"{what}: {would} was told before, {N} tokens in {all.Length} bytes were written");
                if (gen.KeepsStates || !gen.ContextTokenIds.AsSpan(0, N).SequenceEqual(prompt)) throw new Exception($"{what}: states {gen.KeepsStates}, or other tokens on the device than were read");
                to = new MemoryStream(); n = await gen.SavePrefixAsync(to, 20); part = to.ToArray(); if (n != 20) throw new Exception($"{what}: {n} tokens saved, 20 asked for");
            }
            if (precision == KVCachePrecision.F16) files[engine] = all;

            async Task Same(GgufGenerator gen, int reused, string when)
            {
                int told = gen.GoesOnFrom(prompt); var got = await gen.GenerateAsync(prompt, config); if (told != reused) throw new Exception($"{what}, {when}: says it goes on from {told}, expected {reused}");
                if (gen.LastReusedPrefix != reused || !got.GeneratedTokenIds.SequenceEqual(want)) throw new Exception($"{what}, {when}: {gen.LastReusedPrefix} tokens reused of {reused}, {string.Join(" ", got.GeneratedTokenIds)}, expected {string.Join(" ", want)}");
            }
            using (var gen = await Make(engine, precision))
            {
                int n = await gen.LoadPrefixAsync(new MemoryStream(all)); if (n != N) throw new Exception($"{what}: {n} tokens came back of {N}");
                await Same(gen, N - 1, "all of it");
                await gen.GenerateAsync(prompt.Select(i => (i + 13) % 32).ToArray(), config);                  // other rows in the store, then the file again
                n = await gen.LoadPrefixAsync(new MemoryStream(part)); if (n != 20) throw new Exception($"{what}: {n} tokens came back of 20"); await Same(gen, 20, "a part");

                // damaged: an exception, and an empty context, not one with wrong rows
                var broken = (byte[])all.Clone(); broken[all.Length / 2] ^= 1;
                foreach (var (file, how) in new[] { (broken, "one bit turned"), (all[..^9], "cut off"), (new byte[4000], "zeros"), (Array.Empty<byte>(), "nothing") })
                {
                    bool thrown = false; try { await gen.LoadPrefixAsync(new MemoryStream(file)); } catch (InvalidDataException) { thrown = true; }
                    if (!thrown) throw new Exception($"{what}, {how}: it was taken");
                    if (how is "one bit turned" or "cut off") await Same(gen, 0, how);
                }
                if (await gen.LoadPrefixAsync(new MemoryStream(all), model: "another") != 0) throw new Exception($"{what}: taken under another name"); await Same(gen, N - 1, "after a file of another model: the context has to stay");
            }
            using (var small = await Make(engine, precision, room: 32)) { int n = await small.LoadPrefixAsync(new MemoryStream(all)); if (n != 31) throw new Exception($"{what}: {n} tokens in a context of 32, 31 fit"); }
            using (var twin = await Make(engine, precision, OtherWeights(bytes))) if (await twin.LoadPrefixAsync(new MemoryStream(all)) != 0) throw new Exception($"{what}: a model with other weights took it");
        }
        if (both) using (var gen = await Make(GgufEngine.Generator, KVCachePrecision.F16)) if (await gen.LoadPrefixAsync(new MemoryStream(files[GgufEngine.BatchDecoder])) != 0) throw new Exception("the session engine took the batch decoder's rows");
    });

    /// <summary>
    /// The same for models that keep states beside their K/V rows (short convolutions, Gated DeltaNet, Mamba 2, Falcon-H1, Qwen4 with sparse attention, with its drafts and without): the file ends where the states are known, a new
    /// generator goes on from there with the answers of one that reads everything, for several conversations with that system text, and drafts the same. A context that is too small, damaged files, and a file with drafts for a generator
    /// without them.
    /// </summary>
    [TestMethod(Timeout = 600000)]
    public async Task GgufGenerator_PrefixInAFile_OfModelsWithStates() => await RunTest(async accelerator =>
    {
        using var _simt = PinSimtGemm(); const int Lead = 21, Answer = 12; bool saved = GgufGenerator.EnablePrefixCache, few = accelerator.AcceleratorType == AcceleratorType.CPU; var report = new List<string>();
        var http = GetHttpClient() ?? throw new UnsupportedTestException("HttpClient not available"); var qwen4 = await http.GetByteArrayAsync("test-models/qwen4exp-tiny-mtp.gguf");
        var kinds = System.Text.Json.JsonDocument.Parse(await http.GetStringAsync("test-models/gguf-kinds.json")).RootElement.GetProperty("cases").EnumerateArray().ToArray(); byte[] Kind(string name) => WithVocabulary(KindModel(kinds.Single(c => c.GetProperty("name").GetString() == name)));
        var models = new List<(string Name, byte[] File, int Vocab, bool Drafts)> { ("qwen4", qwen4, 512, false), ("mamba2", Kind("mamba2"), 96, false) };
        if (!few) models.AddRange(new[] { ("qwen4 with drafts", qwen4, 512, true), ("qwen4, wide", await http.GetByteArrayAsync("test-models/qwen4exp-wide.gguf"), 512, false), ("falcon-h1", Kind("falcon-h1"), 96, false),
            ("lfm2", WithVocabulary(BuildTinyLfm2GGUF(256, 32, 320, 128, 3, new Random(11))), 32, false), ("qwen35", WithVocabulary(BuildTinyQwen35GGUF(256, 32, 320, 128, new Random(21))), 32, false) });
        if (accelerator.AcceleratorType == AcceleratorType.WebGL) models.RemoveAll(m => m.Name is not ("lfm2" or "mamba2" or "falcon-h1"));       // the others need atomics or several stores a thread
        try
        {
            foreach (var (name, file, vocab, drafts) in models)
            {
                GgufGenerator.EnablePrefixCache = true; var rnd = new Random(7); int[] Ids(int n) => Enumerable.Range(0, n).Select(_ => rnd.Next(8, vocab)).ToArray();
                using var rows = name == "qwen4, wide" ? PinFp32Rows() : null;       // its random weights leave two experts 1.7e-4 apart behind one of these prompts; rows in 16 bits move the scores by 2.3e-4, and which way depends on how the prompt was cut
                async Task<GgufGenerator> Make(int room = 128, bool? with = null)
                {
                    var g = await GgufGenerator.CreateAsync(accelerator, new MemoryStream(file), room, ownsStream: true, drafts: with ?? drafts); g.FewestSystemTokensToKeep = Lead; g.PlacesToGoOn = p => (Lead, p.Length); return g;
                }
                async Task<(int[] Ids, List<int> Drafts)> Ask(GgufGenerator g, int[] prompt, bool cache = true)
                {
                    var log = new List<int>(); g.ConfigureRounds = r => { r.Sure = 0; r.Most = 3; r.Log = log; }; GgufGenerator.EnablePrefixCache = cache;
                    try { return ((await g.GenerateAsync(prompt, new GenerationConfig { MaxNewTokens = Answer })).GeneratedTokenIds, log); } finally { GgufGenerator.EnablePrefixCache = true; }
                }
                async Task Same(GgufGenerator g, GgufGenerator whole, int[] prompt, int reused, string what, bool sameDrafts = true)
                {
                    int told = g.GoesOnFrom(prompt); var got = await Ask(g, prompt); int from = g.LastReusedPrefix; if (told != from) throw new Exception($"{name}, {what}: said it would go on from {told}, went on from {from}");
                    var want = await Ask(whole, prompt, cache: false);
                    if (from != reused) throw new Exception($"{name}, {what}: went on from {from} of {prompt.Length} tokens, expected {reused}");
                    if (!got.Ids.SequenceEqual(want.Ids)) throw new Exception($"{name}, {what}: {string.Join(" ", got.Ids)}, reading everything gives {string.Join(" ", want.Ids)}");
                    if (drafts && sameDrafts && (got.Drafts.Count == 0 || !got.Drafts.SequenceEqual(want.Drafts))) throw new Exception($"{name}, {what}: drafts {string.Join(" ", got.Drafts)}, after reading everything {string.Join(" ", want.Drafts)}");
                }
                static async Task<(int N, byte[] File)> Save(GgufGenerator g, int? tokens) 
                {
                    var would = g.PrefixToSave(tokens); var to = new MemoryStream(); int n = await g.SavePrefixAsync(to, tokens); if (would.Tokens != n || would.Bytes > to.Length || to.Length - would.Bytes > 8192 || !g.KeepsStates) throw new Exception($"{would} was told before, {n} tokens in {to.Length} bytes were written; states {g.KeepsStates}");
                    return (n, to.ToArray());
                }
                async Task<int> Load(GgufGenerator g, byte[] prefix) => await g.LoadPrefixAsync(new MemoryStream(prefix));

                using var whole = await Make(); whole.EnableWebGPUDecodeCapture = false; var system = Ids(Lead); var one = system.Concat(Ids(13)).ToArray(); (int N, byte[] File) lead, all; int[] said;
                using (var gen = await Make())
                {
                    said = (await Ask(gen, one)).Ids; int end = gen.Session.DecodePastLen;
                    all = await Save(gen, null); lead = await Save(gen, Lead + 5); var none = await Save(gen, Lead - 1);
                    if (all.N != end || lead.N != Lead || none.N != 0 || none.File.Length != 0) throw new Exception($"{name}: {all.N}, {lead.N} and {none.N} tokens saved, expected {end}, {Lead} and 0");
                }
                using (var gen = await Make())
                {
                    int n = await Load(gen, lead.File); if (n != Lead) throw new Exception($"{name}: {n} tokens came back of {Lead}");
                    await Same(gen, whole, one, Lead, "the same prompt behind the system text"); await Same(gen, whole, system.Concat(Ids(9)).ToArray(), Lead, "another conversation behind it");
                    if (few) { report.Add(name); continue; }
                    for (int i = 0; i < 4; i++) await Same(gen, whole, system.Concat(Ids(1)).ToArray(), Lead, $"a single token behind it, {i}");      // a short convolution's state reaches two tokens far
                    n = await Load(gen, all.File); if (n != all.N) throw new Exception($"{name}: {n} tokens came back of {all.N}");
                    await Same(gen, whole, one.Concat(said).Take(n).Concat(Ids(7)).ToArray(), n, "the chat goes on");
                    // damaged behind its head: an empty context. In the head: refused, and the context stays
                    await Load(gen, lead.File); var broken = (byte[])lead.File.Clone(); broken[^40] ^= 1; bool thrown = false; try { await Load(gen, broken); } catch (InvalidDataException) { thrown = true; }
                    if (!thrown) throw new Exception($"{name}: a damaged state was taken"); await Same(gen, whole, one, 0, "after a damaged file");
                    await Load(gen, lead.File); broken = (byte[])lead.File.Clone(); broken[120] ^= 1; thrown = false; try { await Load(gen, broken); } catch (InvalidDataException) { thrown = true; }
                    if (!thrown) throw new Exception($"{name}: a damaged head was taken"); await Same(gen, whole, one, Lead, "after a file with a damaged head");
                }
                using (var small = await Make(room: 32)) if (await Load(small, all.File) != 0) throw new Exception($"{name}: {all.N} tokens and their states in a context of 32");
                if (drafts)
                {
                    using var without = await Make(with: false); if (await Load(without, lead.File) != 0) throw new Exception($"{name}: the rows of drafts in a generator without them");
                    await Ask(without, one); var plain = await Save(without, Lead); using var gen = await Make(); if (await Load(gen, plain.File) != Lead) throw new Exception($"{name}: a file without drafts was not taken");
                    await Same(gen, whole, one, Lead, "from a file without drafts", sameDrafts: false); await Same(gen, whole, Ids(30), 0, "drafts again from an empty context");
                }
                report.Add($"{name} {lead.File.Length / 1024} KB");
            }
        }
        finally { GgufGenerator.EnablePrefixCache = saved; }
        Console.WriteLine($"[prefix with states] {accelerator.AcceleratorType}: {string.Join(", ", report)}");
    });

    /// <summary>The same model with names for its tokens, which a generator needs.</summary>
    private static byte[] WithVocabulary(byte[] gguf)
    {
        var model = GGUFParser.Parse(gguf); int vocab = (int)model.Tensors.First(t => t.Name == "token_embd.weight").Dimensions[1];
        var tensors = model.Tensors.Select(t => { using var from = model.OpenTensorStream(t.Name); var data = new byte[from.Length]; from.ReadExactly(data); return (t.Name, t.Dimensions.Select(d => (long)d).ToArray(), t.Type, data); }).ToList();
        var tokens = Enumerable.Range(0, vocab).Select(i => i switch { 0 => "<unk>", 1 => "<s>", 2 => "</s>", _ => $"\u2581w{i}" }).ToArray();
        var keys = model.Metadata.Where(k => !k.Key.StartsWith("tokenizer.")).Select(k => (k.Key, Typed(k.Value))).Concat(new (string, object)[] { ("tokenizer.ggml.model", "llama"), ("tokenizer.ggml.tokens", tokens), ("tokenizer.ggml.scores", new float[vocab]),
            ("tokenizer.ggml.token_type", Enumerable.Range(0, vocab).Select(i => i == 0 ? 2 : i < 3 ? 3 : 1).ToArray()), ("tokenizer.ggml.bos_token_id", 1u), ("tokenizer.ggml.eos_token_id", 2u) }).ToArray();
        return SerializeGGUF(tensors, keys);
        static object Typed(object value)
        {
            if (value is not object[] { Length: > 0 } list) return value;
            return list[0] switch { int => list.Cast<int>().ToArray(), uint => list.Cast<uint>().ToArray(), ulong => list.Cast<ulong>().ToArray(), float => list.Cast<float>().ToArray(), string => list.Cast<string>().ToArray(), bool => list.Cast<bool>().ToArray(), var other => throw new ArgumentException($"a list of {other.GetType()}") };
        }
    }

    /// <summary>The same model after a training: one number of the first attention matrix is another one.</summary>
    private static byte[] OtherWeights(byte[] gguf)
    {
        var model = GGUFParser.Parse(gguf); var t = model.Tensors.First(t => t.Name.Contains(".attn_") && t.Name.EndsWith(".weight") && t.Dimensions.Length == 2);
        var other = (byte[])gguf.Clone(); other[model.GetTensorDataOffset(t) + 10] ^= 1; return other;
    }
}
