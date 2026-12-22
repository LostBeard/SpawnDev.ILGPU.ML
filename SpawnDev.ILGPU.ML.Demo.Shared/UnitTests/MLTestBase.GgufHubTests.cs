using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.GGUF;
using SpawnDev.ILGPU.ML.Hub;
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
}
