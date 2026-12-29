using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.GGUF;
using SpawnDev.ILGPU.ML.Hub;
using SpawnDev.ILGPU.ML.Pipelines;
using SpawnDev.ILGPU.ML.Preprocessing;
using SpawnDev.ILGPU.ML.Tensors;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.ML.Demo.Shared.UnitTests;

public abstract partial class MLTestBase
{
    /// <summary>
    /// A split model from the hub in the browser: stories15M Q8_0 in three files (26 MB, split by llama.cpp's own gguf-split), downloaded into OPFS and opened by the name of its
    /// SECOND file, streams to the device without passing through .NET (the combined stream is JS-backed) and predicts llama.cpp's greedy continuation of "Once upon a time, there was a
    /// little": " girl named Lily. She loved to play" (every token leads the runner-up by at least 1 in log-probability there). A second open comes from the cache.
    /// </summary>
    [TestMethod(Timeout = 300000)]
    public async Task GGUFSplit_FromTheHub_PredictsLlamaCppsTokens() => await RunTest(async accelerator =>
    {
        var js = RequireBrowserRuntime();
        using var cache = new OpfsModelCache(js) { CacheDirectoryName = "ilgpu-ml-test-split" };
        if (!await cache.IsAvailableAsync()) throw new UnsupportedTestException("OPFS unavailable in this context");
        using var hub = new HubModelSource(cache, GetHttpClient());
        const string repo = "ggml-org/models-moved", file = "tinyllamas/split/stories15M-q8_0-00002-of-00003.gguf";
        const long size = 10517152 + 10381216 + 5773312;
        var prompt = new[] { 1, 9038, 2501, 263, 931, 29892, 727, 471, 263, 2217 };
        var next = new[] { 7826, 4257, 365, 2354, 29889, 2296, 18012, 304, 1708 };

        var progress = new SyncProgress(); var seen = progress.Reports;
        await using var stream = await hub.OpenGgufAsync(repo, file, progress);
        if (stream.Length != size) throw new Exception($"the three files are {stream.Length} bytes, expected {size}");
        if (stream is not SpawnDev.SpawnJS.Toolbox.IJSReadStream) throw new Exception("the combined stream is not JS-backed: the weights would pass through .NET");
        if (seen.Count == 0 || seen[^1].BytesReceived != size || seen[^1].TotalBytes != size || seen.Zip(seen.Skip(1)).Any(p => p.Second.BytesReceived < p.First.BytesReceived))
            throw new Exception($"progress does not run up to the whole model: {string.Join(", ", seen.Select(p => $"{p.BytesReceived}/{p.TotalBytes}").TakeLast(6))}");

        using var _simt = PinSimtGemm();
        using var session = await InferenceSession.CreateFromGGUFStreamAsync(accelerator, stream);
        var tok = SentencePieceTokenizer.FromGGUF(session.GgufModel!)!;
        if (!tok.Encode("Once upon a time, there was a little").SequenceEqual(prompt[1..])) throw new Exception("the prompt does not encode to llama.cpp's ids");
        var ids = prompt.Concat(next[..^1]).Select(i => (float)i).ToArray();
        using var input = accelerator.Allocate1D(ids);
        var o = await session.RunAsync(new Dictionary<string, Tensor> { ["input_ids"] = new Tensor(input.View, new[] { 1, ids.Length }, "input_ids") });
        var logits = o.TryGetValue("logits", out var l) ? l : o.Values.First();
        int vocab = logits.Shape[^1], from = prompt.Length - 1;
        using var rows = accelerator.Allocate1D<float>(next.Length * vocab);
        rows.View.CopyFrom(logits.Data.SubView(from * vocab, next.Length * vocab));
        await accelerator.SynchronizeAsync();
        var x = await rows.CopyToHostAsync<float>(0, next.Length * vocab);
        for (int i = 0; i < next.Length; i++)
        {
            int best = 0;
            for (int v = 1; v < vocab; v++) if (x[i * vocab + v] > x[i * vocab + best]) best = v;
            if (best != next[i]) throw new Exception($"token {i}: {best} '{tok.Decode(new[] { best })}', llama.cpp gives {next[i]} '{tok.Decode(new[] { next[i] })}'");
        }

        await using (var again = await hub.OpenGgufAsync(repo, file))
            if (again.Length != size) throw new Exception("the cached model has another size");
        Console.WriteLine($"[GGUFSplit] hub: 3 files, {size} bytes, JS-backed; next tokens = llama.cpp's: '{tok.Decode(next)}'");
    });

    /// <summary>
    /// What a page says before a download, and what it does after "remove": the needs of a split model come from its header by ranged requests, with nothing stored; an unfinished download counts as stored in part and can be removed;
    /// after the download the needs are the same, from the stored copy; and after the removal nothing is left.
    /// </summary>
    [TestMethod(Timeout = 300000)]
    public async Task ModelNeeds_FromTheHub_BeforeTheDownloadAndAfterRemoving() => await RunTest(async accelerator =>
    {
        var js = RequireBrowserRuntime(); using var cache = new OpfsModelCache(js) { CacheDirectoryName = "ilgpu-ml-test-needs", PartBytes = 1 << 20 };
        if (!await cache.IsAvailableAsync()) throw new UnsupportedTestException("OPFS unavailable in this context");
        using var hub = new HubModelSource(cache, GetHttpClient()); const string repo = "ggml-org/models-moved", file = "tinyllamas/split/stories15M-q8_0-00002-of-00003.gguf"; const long size = 10517152 + 10381216 + 5773312;
        await hub.RemoveGgufAsync(repo, file);      // of a run that failed
        try
        {
            var before = await hub.GetFitAsync(repo, file, accelerator);
            if (before.Needs.FileBytes != size || before.Needs.ExpertBytes != 0 || before.Needs.CanRunInPart || before.Needs.Architecture != "llama") throw new Exception($"{before.Needs}");
            if (before.Needs.WeightBytes < size * 9 / 10 || before.Needs.WeightBytes > size || before.Needs.LeastDeviceBytes != before.Needs.DeviceBytes) throw new Exception($"weights of a file of {size} bytes: {before.Needs}");
            if (before.StoredBytes != 0 || before.Stored || before.ToDownload != size || before.Problem != null) throw new Exception($"nothing is stored: {before}");
            var support = await hub.GetSupportAsync(repo, file);
            if (support is not { Kind: "llama", Standing: GgufStanding.Checked } || before.Support is not { Standing: GgufStanding.Checked }) throw new Exception($"a small llama: {support}, {string.Join("; ", support.Missing)}");
            var phi = await hub.GetFitAsync(repo, "phi-2/ggml-model-q4_0.gguf", accelerator);      // a kind that does not run here: said before 1.6 GB are downloaded
            if (phi.Support is not { Kind: "phi2", Runs: false } no || phi.Problem != no.Text || !no.Text.Contains("phi2")) throw new Exception($"a kind that does not run: {phi.Support}, {phi.Problem}");
            var bert = await hub.GetSupportAsync(repo, "bert-bge-small/ggml-model-f16.gguf");               // one that runs, for vectors
            if (bert is not { Kind: "bert", Standing: GgufStanding.Checked, Task: GgufTask.Embedding }) throw new Exception($"a model for vectors: {bert}, {string.Join("; ", bert.Missing)}");
            if ((await cache.ListCachedAsync()).Count != 0) throw new Exception("asking stored something");
            using (var stop = new CancellationTokenSource())
            {
                try { await (await hub.OpenGgufAsync(repo, file, new StopAt(stop, 14_000_000), stop.Token)).DisposeAsync(); throw new Exception("the download was not stopped"); } catch (OperationCanceledException) { }
            }
            var half = await hub.GetFitAsync(repo, file, accelerator);
            if (half.Stored || half.StoredBytes < 10517152 || half.StoredBytes >= size || half.ToDownload != size - half.StoredBytes) throw new Exception($"a stopped download: {half}");
            if (await hub.RemoveGgufAsync(repo, file) != half.StoredBytes || (await cache.ListCachedAsync()).Count != 0) throw new Exception("the stopped download is still there");
            // stopped while the download waits for a piece, as a click does it: the token's exception, not the browser's own about an aborted request
            using (var stop = new CancellationTokenSource())
            {
                int held = 0; HttpModelDownloader.HoldFetch = async (_, _) => { held++; await Task.Delay(500); stop.Cancel(); };
                try { await (await hub.OpenGgufAsync(repo, file, null, stop.Token)).DisposeAsync(); throw new Exception("the download was not stopped"); } catch (OperationCanceledException) { } finally { HttpModelDownloader.HoldFetch = null; }
                if (held < 1) throw new Exception("the download came in one piece: nothing was on its way"); await hub.RemoveGgufAsync(repo, file);
            }
            await (await hub.OpenGgufAsync(repo, file)).DisposeAsync();
            var after = await hub.GetFitAsync(repo, file, accelerator); if (!after.Stored || after.StoredBytes != size || after.ToDownload != 0 || after.Needs != before.Needs) throw new Exception($"downloaded: {after}");
            if (await hub.RemoveGgufAsync(repo, file) != size || (await cache.ListCachedAsync()).Count != 0 || await cache.GetCacheSizeAsync() != 0) throw new Exception("something is left of the model");
        }
        finally { await cache.ClearAllAsync(); }
    });

    private sealed class StopAt(CancellationTokenSource stop, long bytes) : IProgress<ModelDownloadProgress> { public void Report(ModelDownloadProgress p) { if (p.BytesReceived >= bytes) stop.Cancel(); } }

    /// <summary>What a model with a draft block needs when drafts are on: the block's experts, its other weights and its own K/V store come on top.</summary>
    [TestMethod(Timeout = 120000)]
    public async Task ModelNeeds_WithDrafts_MatchTheLoadedModel() => await RunTest(async accelerator =>
    {
        RequireAtomicsAndScatter(accelerator); using var _simt = PinSimtGemm(); var http = GetHttpClient() ?? throw new UnsupportedTestException("HttpClient not available"); var bytes = await http.GetByteArrayAsync("test-models/qwen4exp-tiny-mtp.gguf");
        ModelNeeds Of(int tokens, bool drafts) => ModelNeeds.Of(GGUFParser.Parse(bytes), bytes.Length, tokens, drafts: drafts); var (without, with) = (Of(128, false), Of(128, true));
        using var session = await InferenceSession.CreateFromGGUFStreamAsync(accelerator, new MemoryStream(bytes), expertCacheBytes: 1 << 28, withMtp: true); var pool = session.Experts!;
        using var plain = await InferenceSession.CreateFromGGUFStreamAsync(accelerator, new MemoryStream(bytes), expertCacheBytes: 1 << 28); if (pool.Blocks != plain.Experts!.Blocks + 1) throw new Exception($"{pool.Blocks} blocks of experts with drafts, {plain.Experts!.Blocks} without");
        // blk.1's experts are fp32 in this file: they count as weights, and the pool has the others (a slot is rounded up)
        long all = (long)pool.SlotBytes * pool.Slots, small = (long)plain.Experts!.SlotBytes * plain.Experts!.Slots; if (with.ExpertBytes > all || with.ExpertBytes < all * 0.9 || without.ExpertBytes > small || without.ExpertBytes < small * 0.9) throw new Exception($"experts of {with.ExpertBytes} bytes with drafts, the pool has {all}; {without.ExpertBytes} without, the pool has {small}");
        // what comes on top is the block's tensors, as the file has them
        var file = GGUFParser.Parse(bytes); string block = $"blk.{file.GetMetadataInt("qwen4exp.block_count") - 1}."; long Sum(string part) => file.Tensors.Where(t => t.Name.StartsWith(block) && t.Name.Contains(part)).Sum(t => GGMLTypes.TypeSize(t.Type, file.GetTensorElementCount(t)));
        if (with.ExpertBytes - without.ExpertBytes != Sum("_exps.") || with.ExpertBytes == without.ExpertBytes) throw new Exception($"experts of {with.ExpertBytes} bytes with drafts and {without.ExpertBytes} without, the block has {Sum("_exps.")}");
        if (with.WeightBytes - without.WeightBytes != Sum("")) throw new Exception($"weights of {with.WeightBytes} bytes with drafts and {without.WeightBytes} without, the block has {Sum("")}");
        // a longer context takes the block's keys and values too
        var (heads, dims) = GGUFGraphBuilder.GetMtpKvGeometry(GGUFParser.Parse(bytes)); long own = 2L * heads[^1] * dims[^1] * 2 * 4096, more = (Of(8192, true).WorkBytes - Of(4096, true).WorkBytes) - (Of(8192, false).WorkBytes - Of(4096, false).WorkBytes);
        if (more != own) throw new Exception($"4,096 more tokens take {more} bytes more with drafts, their keys and values are {own}");
        var none = GGUFParser.Parse(await http.GetByteArrayAsync("test-models/qwen4exp-tiny.gguf")); if (ModelNeeds.Of(none, 1L << 30, drafts: true) != ModelNeeds.Of(none, 1L << 30)) throw new Exception("drafts of a model that has none");
    });

    /// <summary>drafts: null leaves Qwen4's draft block out when the pool would hold too few experts for drafts to pay, and only then; drafts: true loads it anyway. The pool worked out before the load is the one the loader opens.</summary>
    [TestMethod(Timeout = 120000)]
    public async Task Drafts_OnAutomatic_AreLeftOutWithASmallPool() => await RunTest(async accelerator =>
    {
        RequireAtomicsAndScatter(accelerator); var http = GetHttpClient() ?? throw new UnsupportedTestException("HttpClient not available"); var bytes = await http.GetByteArrayAsync("test-models/qwen4exp-tiny-mtp.gguf");
        if (GgufGenerator.DraftsPay(68L << 20, 20928L << 20) || GgufGenerator.DraftsPay(1995L << 20, 20928L << 20) || !GgufGenerator.DraftsPay(3170L << 20, 20928L << 20) || !GgufGenerator.DraftsPay(5501L << 20, 20928L << 20)) throw new Exception("the measured pools fall on the wrong side");
        var needs = ModelNeeds.Of(GGUFParser.Parse(bytes), bytes.Length, 128, drafts: true); long experts = needs.ExpertBytes;
        if (GgufGenerator.PoolWithDrafts(accelerator, needs, 0) != (experts, experts) || GgufGenerator.PoolWithDrafts(accelerator, needs, experts / 10) != (experts / 10, experts)) throw new Exception("the pool of a given size");
        if (accelerator.TryGetFreeMemory(out _))
        {
            // a model of the same experts that is larger than the device by all but a tenth of them
            accelerator.TryGetFreeMemory(out long free); var tight = needs with { WeightBytes = free - Math.Min(accelerator.MemorySize / 16, 1L << 30) - needs.WorkBytes + experts - experts / 10 };
            var (pool, _) = GgufGenerator.PoolWithDrafts(accelerator, tight, null); if (Math.Abs(pool - experts / 10) > 64L << 20) throw new Exception($"a pool of {pool} bytes, {experts / 10} are left");
        }
        async Task<(bool Has, bool LeftOut)> Load(bool? drafts, long cache)
        {
            using var g = await GgufGenerator.CreateAsync(accelerator, new MemoryStream(bytes), maxSeqLen: 128, expertCacheBytes: cache, drafts: drafts, engine: GgufEngine.Generator); return (g.Session.HasMtp, g.DraftsLeftOut);
        }
        bool automatic = accelerator.AcceleratorType == AcceleratorType.Cuda; long small = experts / 8;
        if (await Load(null, 1 << 28) is var a && a != (automatic, false)) throw new Exception($"automatic, room for all experts: {a}");
        if (await Load(null, small) is var b && b != (false, automatic)) throw new Exception($"automatic, room for an eighth of the experts: {b}");
        if (await Load(true, small) is var c && c != (true, false)) throw new Exception($"asked for, room for an eighth of the experts: {c}");
        if (await Load(false, 1 << 28) is var d && d != (false, false)) throw new Exception($"refused: {d}");
    });

    /// <summary>
    /// What an application calls for the popular experts: they come, a stop leaves a generator that answers as before, a pool for less than a third of the experts is left alone, and a model without a pool or a list gives 0.
    /// </summary>
    [TestMethod(Timeout = 120000)]
    public async Task GgufGenerator_BringsPopularExperts() => await RunTest(async accelerator =>
    {
        RequireAtomicsAndScatter(accelerator); var http = GetHttpClient() ?? throw new UnsupportedTestException("HttpClient not available"); var bytes = await http.GetByteArrayAsync("test-models/qwen4exp-tiny-mtp.gguf"); long experts = ModelNeeds.Of(GGUFParser.Parse(bytes), bytes.Length).ExpertBytes;
        Task<GgufGenerator> Load(long cache) => GgufGenerator.CreateAsync(accelerator, new MemoryStream(bytes), maxSeqLen: 128, expertCacheBytes: cache, drafts: false, engine: GgufEngine.Generator); var prompt = Enumerable.Range(0, 12).Select(i => 9 + 31 * i % 480).ToArray();
        async Task<string> Answer(GgufGenerator g) => string.Join(" ", (await g.GenerateAsync(prompt, new GenerationConfig { MaxNewTokens = 6 })).GeneratedTokenIds);
        string want; using (var whole = await Load(0)) { want = await Answer(whole); if (await whole.BringPopularExpertsAsync() is var n && n != 0) throw new Exception($"without a pool: {n}"); }
        using (var small = await Load(experts / 4)) { var s = small.Session.Experts!; s.Popularity = Enumerable.Repeat((byte)9, s.Blocks * s.Experts).ToArray(); if (await small.BringPopularExpertsAsync() is var n && n == 0) throw new Exception("a small pool got none"); if (await Answer(small) is var few && few != want) throw new Exception($"a small pool behind the popular experts {few}, without a pool {want}"); }
        using var gen = await Load(experts * 3 / 4); var store = gen.Session.Experts ?? throw new Exception("no pool: this tests nothing"); if (await gen.BringPopularExpertsAsync() is var none && none != 0) throw new Exception($"without a list: {none}");
        if (await Answer(gen) is var before && before != want) throw new Exception($"with a pool {before}, without {want}");
        // the last experts of each block are the popular ones
        var types = GGUFParser.Parse(bytes).Tensors.ToDictionary(t => t.Name, t => t.Type);
        store.Popularity = Enumerable.Range(0, store.Blocks * store.Experts).Select(k => (byte)(255 - store.Experts + 1 + k % store.Experts)).ToArray(); using (var stop = new CancellationTokenSource()) { stop.Cancel(); if (await gen.BringPopularExpertsAsync(stop.Token) is var n && n != 0) throw new Exception($"stopped before it began: {n}"); }
        if (await Answer(gen) is var stopped && stopped != want) throw new Exception($"behind a stop {stopped}, before {want}");
        if (gen.ExpertMissesByBlock() is not { } by || by.Length != store.Blocks || by.Sum() != gen.ExpertMisses) throw new Exception($"missing by block: {string.Join(" ", gen.ExpertMissesByBlock() ?? Array.Empty<long>())}, in all {gen.ExpertMisses}");
        store.NextToken(400);        // what the answers used has faded: only the list counts
        int came = await gen.BringPopularExpertsAsync(), last = Enumerable.Range(0, store.Blocks).Count(b => store.IsOnDevice(b, store.Experts - 1)), pooled = Enumerable.Range(0, store.Blocks).Count(b => Kernels.ExpertStore.CanHold(types[$"blk.{b}.ffn_gate_exps.weight"]));
        if (pooled < 2 || last != pooled) throw new Exception($"{came} came, the most popular expert of {last} of {pooled} blocks is there");      // a block with experts in fp32 has them all on the device, outside of the pool
        if (await gen.BringPopularExpertsAsync() is var again && again != 0) throw new Exception($"asked again: {again}"); if (await Answer(gen) is var after && after != want) throw new Exception($"behind the popular experts {after}, before {want}");
        Console.WriteLine($"[popular experts] {accelerator.AcceleratorType}: {came} came into {store.Slots} slots of {store.Blocks} x {store.Experts}");
    });

    /// <summary>The warm-up reads the system text first and brings the popular experts behind it, whatever the pool's size, with a system text or without, and not when they are not wanted. The conversation behind it goes on from the text.</summary>
    [TestMethod(Timeout = 300000)]
    public async Task WarmUp_PopularExperts_ComeBehindTheSystemText() => await RunTest(async accelerator =>
    {
        RequireAtomicsAndScatter(accelerator); var http = GetHttpClient() ?? throw new UnsupportedTestException("HttpClient not available"); var bytes = WithVocabulary(await http.GetByteArrayAsync("test-models/qwen4exp-tiny.gguf")); long experts = ModelNeeds.Of(GGUFParser.Parse(bytes), bytes.Length).ExpertBytes;
        string system = string.Join(" ", Enumerable.Range(0, 40).Select(i => $"w{20 + 7 * i % 90}")); var report = new List<string>(); var greedy = new GenerationConfig { MaxNewTokens = 4 };
        foreach (var (quarters, withText, wanted, comes) in new[] { (1, true, true, true), (1, false, true, true), (3, false, true, true), (3, true, false, false) })
        {
            using var pipe = await GgufTextGenerationPipeline.CreateFromStreamAsync(accelerator, new MemoryStream(bytes), maxSeqLen: 512, engine: GgufEngine.Generator, expertCacheBytes: experts * quarters / 4); var store = pipe.Generator.Session.Experts ?? throw new Exception("no pool: this tests nothing");
            store.Popularity = Enumerable.Range(0, store.Blocks * store.Experts).Select(k => (byte)(k % store.Experts == store.Experts - 1 ? 200 : 1)).ToArray();
            int before = store.PopularFills; await pipe.WarmUpAsync(greedy, tokens: 10, popularExperts: wanted, system: withText ? system : null); int fills = store.PopularFills - before;
            if (fills != (comes ? 1 : 0)) throw new Exception($"a pool of {store.Slots} of {store.Blocks * store.Experts}, system text {withText}, wanted {wanted}: filled {fills} times"); if (comes && store.UsedSincePopular != 0) throw new Exception($"{store.UsedSincePopular} reads behind the popular experts");
            if (withText) { await pipe.GenerateAsync(new[] { ("system", system), ("user", "w30 w31") }, greedy, thinking: false); if (GgufGenerator.EnablePrefixCache && pipe.Generator.LastReusedPrefix < 40) throw new Exception($"the first question went on from token {pipe.Generator.LastReusedPrefix}"); }
            report.Add($"{store.Slots} slots: {fills}");
        }
        Console.WriteLine($"[warm-up] {accelerator.AcceleratorType}: {string.Join(", ", report)}");
    });

    /// <summary>
    /// The needs of a mixture of experts from its header against a loaded model: the weights on the device, the experts' part as the pool counts it, the share that a given memory holds; and what speaks against a browser.
    /// </summary>
    [TestMethod(Timeout = 120000)]
    public async Task ModelNeeds_OfAMixtureOfExperts_MatchTheLoadedModel() => await RunTest(async accelerator =>
    {
        RequireAtomicsAndScatter(accelerator); var bytes = await GetHttpClient()!.GetByteArrayAsync("test-models/qwen4exp-wide.gguf"); using var file = new MemoryStream(bytes);
        var header = await GGUFParser.ParseHeaderAsync(file); var needs = ModelNeeds.Of(header, bytes.Length, 128); if (needs.FileBytes != bytes.Length || !needs.CanRunInPart || needs.Architecture != "qwen4exp" || needs.ContextTokens != 128) throw new Exception($"{needs}");
        // a header whose weights do not fit into the file says so here, before anybody downloads it
        try { ModelNeeds.Of(header, bytes.Length - 1, 128); throw new Exception("a file that ends before its last weight passed"); } catch (InvalidDataException e) when (e.Message.Contains("the file ends at")) { }
        if (header.SourceStream != null || header.DeferredHostReads != null) throw new Exception("the header is not as it was");
        using var _simt = PinSimtGemm();
        file.Position = 0; using (var session = await InferenceSession.CreateFromGGUFStreamAsync(accelerator, file, expertCacheBytes: 1 << 28))
        {
            var pool = session.Experts!; long all = (long)pool.SlotBytes * pool.Slots;      // every expert has a slot; a slot is rounded up
            if (pool.Slots != pool.Blocks * pool.Experts) throw new Exception($"{pool.Slots} slots"); if (needs.ExpertBytes > all || needs.ExpertBytes < all * 0.95) throw new Exception($"experts of {needs.ExpertBytes} bytes, the pool has {all}");
        }
        long inUse = header.GetMetadataInt("qwen4exp.expert_used_count"), of = header.GetMetadataInt("qwen4exp.expert_count"); if (inUse < 1 || inUse >= of || needs.FewestExpertBytes != needs.ExpertBytes / of * inUse) throw new Exception($"{inUse} of {of} experts a token: at least {needs.FewestExpertBytes} of {needs.ExpertBytes} bytes");
        if (needs.ExpertShare(needs.DeviceBytes) != 1 || needs.ExpertShare(needs.LeastDeviceBytes - 1) != 0) throw new Exception("the ends of the share");
        double half = needs.ExpertShare(needs.DeviceBytes - needs.ExpertBytes / 2); if (Math.Abs(half - 0.5) > 1e-3) throw new Exception($"half of the experts: {half}");
        double least = needs.ExpertShare(needs.LeastDeviceBytes), used = (double)needs.FewestExpertBytes / needs.ExpertBytes; if (Math.Abs(least - used) > 1e-6 || used is <= 0 or > 1) throw new Exception($"the least: {least}, {used}");
        // a large one, without its file
        const long GB = 1_000_000_000; var large = new ModelNeeds("qwen4exp", 27_700_000_000, 26 * GB, 23 * GB, 1 * GB, 4096, 700_000_000); BrowserStorageEstimate Room(long left) => new(50 * GB + left, 50 * GB);
        void Is(string what, BrowserModelFit fit, string? problem) { if (problem == null ? fit.Problem != null : fit.Problem?.Contains(problem) != true) throw new Exception($"{what}: '{fit.Problem}'"); }
        Is("room and WebGPU", BrowserModelFit.Of(large, 0, false, Room(9 * GB), AcceleratorType.WebGPU), "room for 9.0 GB more, and 27.7 GB");
        Is("the browser does not say", BrowserModelFit.Of(large, 0, false, Room(BrowserStorageEstimate.ReportedWindowBytes), AcceleratorType.WebGPU), null); Is("no estimate", BrowserModelFit.Of(large, 0, false, null, AcceleratorType.WebGPU), null);
        // Firefox: exactly 10 GiB for a site it may clear, less what is used; half of the disk once it may not. A limit clearly above Chrome's window is one, a few bytes above it are not
        Is("Firefox, not asked yet", BrowserModelFit.Of(large, 0, false, new(10L << 30, 40_000), AcceleratorType.WebGPU), "room for 10.7 GB more"); Is("half of a small disk", BrowserModelFit.Of(large, 0, false, new(16L << 30, 0), AcceleratorType.WebGPU), "room for 17.2 GB more");
        Is("half of a large disk", BrowserModelFit.Of(large, 0, false, new(226L << 30, 0), AcceleratorType.WebGPU), null); Is("a little above the window", BrowserModelFit.Of(large, 0, false, Room(BrowserStorageEstimate.ReportedWindowBytes + 4096), AcceleratorType.WebGPU), null);
        if (!BrowserModelFit.Of(large, 0, false, new(10L << 30, 40_000), AcceleratorType.WebGPU).NeedsRoom || BrowserModelFit.Of(large, 0, false, new(226L << 30, 0), AcceleratorType.WebGPU).NeedsRoom || BrowserModelFit.Of(large, 27_700_000_000, true, Room(0), AcceleratorType.WebGPU).NeedsRoom) throw new Exception("NeedsRoom");
        Is("most of it is there", BrowserModelFit.Of(large, 20 * GB, false, Room(9 * GB), AcceleratorType.WebGPU), null); Is("stored", BrowserModelFit.Of(large, 27_700_000_000, true, Room(0), AcceleratorType.WebGPU), null);
        Is("no WebGPU", BrowserModelFit.Of(large, 27_700_000_000, true, null, AcceleratorType.Wasm), "no WebGPU"); Is("a small one without WebGPU", BrowserModelFit.Of(needs, 0, false, null, AcceleratorType.WebGL), null);
        // an iPhone gives a page less than such a model needs at least, and room in its storage would not help; a small model is not turned away there, and nobody else is
        var phone = BrowserModelFit.Of(large, 0, false, Room(9 * GB), AcceleratorType.WebGPU, WebKitDevice.Phone); Is("an iPhone", phone, "An iPhone gives a page about 2 GB"); if (!phone.TooLarge || phone.NeedsRoom) throw new Exception($"an iPhone: {phone}");
        Is("a small one on an iPhone", BrowserModelFit.Of(needs, 0, false, null, AcceleratorType.WebGPU, WebKitDevice.Phone), null); Is("a small iPad", BrowserModelFit.Of(large, 0, false, null, AcceleratorType.WebGPU, WebKitDevice.SmallTablet), "This iPad gives a page about 2 GB"); Is("a large iPad", BrowserModelFit.Of(large, 0, false, null, AcceleratorType.WebGPU, WebKitDevice.Tablet), "This iPad gives a page about 3 GB"); Is("a Mac", BrowserModelFit.Of(large, 0, false, null, AcceleratorType.WebGPU, WebKitDevice.Mac), null);
        var edge = large with { WeightBytes = WebKitDevices.SmallMost, ExpertBytes = 0, FewestExpertBytes = 0, WorkBytes = 0 }; Is("exactly what an iPhone gives", BrowserModelFit.Of(edge, 0, false, null, AcceleratorType.WebGPU, WebKitDevice.Phone), null);
        var tablet = edge with { WeightBytes = WebKitDevices.TabletMost }; Is("exactly what a large iPad gives", BrowserModelFit.Of(tablet, 0, false, null, AcceleratorType.WebGPU, WebKitDevice.Tablet), null); Is("that on a small one", BrowserModelFit.Of(tablet, 0, false, null, AcceleratorType.WebGPU, WebKitDevice.SmallTablet), "This iPad");
        Is("a byte more on a large iPad", BrowserModelFit.Of(tablet with { WorkBytes = 1 }, 0, false, null, AcceleratorType.WebGPU, WebKitDevice.Tablet), "This iPad"); Is("a byte more", BrowserModelFit.Of(edge with { WorkBytes = 1 }, 0, false, null, AcceleratorType.WebGPU, WebKitDevice.Phone), "An iPhone");
        if (BrowserModelFit.Of(large, 0, false, Room(9 * GB), AcceleratorType.WebGPU) is not { TooLarge: false, NeedsRoom: true } || BrowserModelFit.Of(large, 0, false, Room(9 * GB), AcceleratorType.Wasm) is not { TooLarge: true, NeedsRoom: false }) throw new Exception("TooLarge");
        // the names as the devices gave them on 2026-12-24
        const string SaysMac = "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/27.0 Safari/605.1.15", SaysPhone = "Mozilla/5.0 (iPhone; CPU iPhone OS 18_7 like Mac OS X) AppleWebKit/605.1.15 (KHTML, like Gecko) ";
        const long MB = 1 << 20; foreach (var (name, agent, touch, side, buffer, want) in new (string, string?, int, int, long?, WebKitDevice)[]
        {
            ("Safari on a Mac", SaysMac, 0, 0, 2048 * MB, WebKitDevice.Mac), ("Safari on an iPhone", SaysPhone + "Version/26.0 Mobile/15E148 Safari/604.1", 5, 402, 1024 * MB, WebKitDevice.Phone), ("Chrome on an iPhone", SaysPhone + "CriOS/159.0.0.0 Mobile/15E148 Safari/604.1", 5, 402, 1024 * MB, WebKitDevice.Phone),
            ("an iPhone that shows the desktop's page", SaysMac, 5, 440, 1024 * MB, WebKitDevice.Phone), ("iPad mini", SaysMac, 5, 756, 1024 * MB, WebKitDevice.Tablet), ("iPad Pro 13", SaysMac, 5, 1032, 1024 * MB, WebKitDevice.Tablet), ("iPad 10th generation", SaysMac, 5, 820, 715_827_880, WebKitDevice.SmallTablet), ("an iPad without a device yet", SaysMac, 5, 820, null, WebKitDevice.Tablet), ("an iPad that shows the phone's page", SaysPhone.Replace("iPhone;", "iPad;") + "Version/27.0 Mobile/15E148 Safari/604.1", 5, 820, 1024 * MB, WebKitDevice.Tablet),
            ("Chrome on a Mac", "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/159.0.0.0 Safari/537.36", 0, 0, 2048 * MB, WebKitDevice.None), ("Chrome on Android", "Mozilla/5.0 (Linux; Android 10; K) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/159.0.0.0 Mobile Safari/537.36", 5, 412, 256 * MB, WebKitDevice.None), ("no name", null, 0, 0, null, WebKitDevice.None),
        }) if (WebKitDevices.Of(agent, touch, side, buffer) != want) throw new Exception($"{name}: {WebKitDevices.Of(agent, touch, side, buffer)}");
    });
}
