using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.Hub;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.ML.Demo.Shared.UnitTests;

public abstract partial class MLTestBase
{
    /// <summary>
    /// The URL parse behind <see cref="HubModelSource.ListCachedFilesAsync"/> (host only): repo and path from a Hugging Face URL and a models-host URL, a nested path with underscores
    /// (the cache key turns '/' into '_', so only the round trip through the key can tell "a/b_c" from "a_b/c"), a base URL with a path of its own, and refusals: another revision,
    /// an Ollama layer URL, a URL whose parse does not give back the key.
    /// </summary>
    [TestMethod(Timeout = 60000)]
    public async Task Hub_CachedFilesListing_ParsesOnlyRoundTrips() => await RunTest(async accelerator =>
    {
        if (accelerator.AcceleratorType != AcceleratorType.CPU) throw new UnsupportedTestException("host-only check: runs on the CPU lane");
        var report = new List<string>();
        void Expect((string Repo, string File)? got, (string, string)? want, string what)
        {
            report.Add($"{what}: {(got == null ? "refused" : $"{got.Value.Repo} | {got.Value.File}")}");
            if (got != want) throw new Exception($"{what}: got {got?.ToString() ?? "null"}, want {want?.ToString() ?? "null"}");
        }
        string K(string repo, string file, string rev = "main") => HubModelSource.KeyFor(repo, file, rev);
        Expect(HubModelSource.ParseRepoFile("https://huggingface.co/Xenova/distilgpt2/resolve/main/tokenizer.json", K("Xenova/distilgpt2", "tokenizer.json"), "main"),
            ("Xenova/distilgpt2", "tokenizer.json"), "Hugging Face");
        Expect(HubModelSource.ParseRepoFile("https://models.spawndev.com/LostBeard/LTX-Video-2B-0.9.8-distilled-ILGPU/resolve/main/ltx_vae_f16.safetensors",
            K("LostBeard/LTX-Video-2B-0.9.8-distilled-ILGPU", "ltx_vae_f16.safetensors"), "main"), ("LostBeard/LTX-Video-2B-0.9.8-distilled-ILGPU", "ltx_vae_f16.safetensors"), "models host");
        Expect(HubModelSource.ParseRepoFile("https://huggingface.co/org/my_repo/resolve/main/sub_dir/a_b.onnx", K("org/my_repo", "sub_dir/a_b.onnx"), "main"),
            ("org/my_repo", "sub_dir/a_b.onnx"), "nested path with underscores");
        Expect(HubModelSource.ParseRepoFile("https://mirror.example/models/v1/org/repo/resolve/main/x.bin", K("org/repo", "x.bin"), "main"),
            ("org/repo", "x.bin"), "base URL with a path");
        Expect(HubModelSource.ParseRepoFile("https://huggingface.co/org/repo/resolve/abc123/x.bin", K("org/repo", "x.bin", "abc123"), "main"), null, "another revision");
        Expect(HubModelSource.ParseRepoFile("https://models.spawndev.com/ollama/qwen3/8b/qwen3-8b-model.gguf", HubModelSource.OllamaCacheKey("qwen3", "8b", "model"), "main"), null, "an Ollama layer");
        Expect(HubModelSource.ParseRepoFile("https://huggingface.co/org/repo/resolve/main/x.bin", K("org/other", "x.bin"), "main"), null, "a key the URL does not give back");
        await Task.CompletedTask;
        return string.Join("; ", report);
    });

    /// <summary>
    /// <see cref="HubModelSource.ListCachedFilesAsync"/> in the browser (Lore 12-07: the hive advertises the models a browser holds), real hub and real OPFS in a cache directory of
    /// its own: two files downloaded through the source (Xenova/distilgpt2 tokenizer.json and config.json) are listed with their repo, path, stored size and recorded content id; an entry
    /// cached under a key of its own (<see cref="HubModelSource.OpenUrlAsync"/>) and a partial entry are not.
    /// </summary>
    [TestMethod(Timeout = 120000)]
    public async Task Hub_ListCachedFiles_ListsCompleteHubFiles() => await RunTest(async accelerator =>
    {
        var js = RequireBrowserRuntime();
        using var cache = new OpfsModelCache(js) { CacheDirectoryName = "ilgpu-ml-test-listing" };
        if (!await cache.IsAvailableAsync()) throw new UnsupportedTestException("OPFS unavailable in this context");
        await cache.ClearAllAsync();
        using var hub = new HubModelSource(cache, GetHttpClient());
        const string repo = "Xenova/distilgpt2";
        var sizes = new Dictionary<string, long>();
        foreach (var file in new[] { "tokenizer.json", "config.json" })
            await using (var s = await hub.OpenAsync(repo, file)) sizes[file] = s.Length;
        await using (var s = await hub.OpenUrlAsync(HuggingFaceClient.GetDownloadUrl(repo, "generation_config.json"), "custom_key_generation_config")) { }
        await cache.SetStateAsync("hf_partial_main_x.bin", "https://huggingface.co/partial/resolve/main/x.bin", 1000, 10, false, null);
        var list = await hub.ListCachedFilesAsync();
        var lines = list.Select(f => $"{f.Repo} | {f.File} | {f.SizeBytes} | {(f.ContentId ?? "no id")[..Math.Min(19, (f.ContentId ?? "no id").Length)]}").ToList();
        await cache.ClearAllAsync();
        string line = $"{list.Count} listed: " + string.Join("; ", lines);
        Console.WriteLine("[Hub] cached files: " + line);
        if (list.Count != 2) throw new Exception("expected exactly the two hub files: " + line);
        foreach (var f in list)
            if (f.Repo != repo || !sizes.TryGetValue(f.File, out var size) || f.SizeBytes != size || f.ContentId == null)
                throw new Exception($"wrong entry {f}: " + line);
        return line;
    });
}
