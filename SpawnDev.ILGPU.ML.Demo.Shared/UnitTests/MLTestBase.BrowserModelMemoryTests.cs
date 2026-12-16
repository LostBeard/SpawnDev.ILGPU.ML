using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.Hub;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.ML.Demo.Shared.UnitTests;

public abstract partial class MLTestBase
{
    /// <summary>
    /// In a browser, loading a model from a URL must not put the model in the .NET WebAssembly heap (TJ, 12-16): CreateFromFileAsync and CreateFromOnnxAsync keep
    /// the download in JavaScript and stream the weights to the GPU. Measured by what .NET ALLOCATES during the load of a 90 MB model (MiniLM): the old way
    /// allocated at least the whole file. The session must still work: its output must equal a session built through the models host's stream.
    /// </summary>
    [TestMethod(Timeout = 180000)]
    public async Task<string> CreateFromUrl_Browser_KeepsTheModelOutOfTheManagedHeap() => await RunTest(async accelerator =>
    {
        var js = RequireBrowserRuntime();
        var http = GetHttpClient() ?? throw new UnsupportedTestException("HttpClient not available for this backend");
        var url = HuggingFaceClient.GetDownloadUrl(ModelHub.KnownModels.AllMiniLmL6V2, ModelHub.KnownFiles.OnnxModel);
        var shapes = new Dictionary<string, int[]> { ["input_ids"] = new[] { 1, 8 }, ["attention_mask"] = new[] { 1, 8 }, ["token_type_ids"] = new[] { 1, 8 } };
        async Task<float[]> Run(InferenceSession s)
        {
            using var ids = accelerator.Allocate1D(new float[] { 101, 1996, 4937, 2938, 2006, 1996, 13523, 102 });
            using var mask = accelerator.Allocate1D(new float[] { 1, 1, 1, 1, 1, 1, 1, 1 });
            using var types = accelerator.Allocate1D(new float[8]);
            var o = await s.RunAsync(new Dictionary<string, Tensors.Tensor> { ["input_ids"] = new(ids.View, new[] { 1, 8 }), ["attention_mask"] = new(mask.View, new[] { 1, 8 }),
                ["token_type_ids"] = new(types.View, new[] { 1, 8 }) });
            var t = o[s.OutputNames[0]];
            return await t.Data.SubView(0, t.ElementCount).CopyToHostAsync();
        }
        float[] want;
        using (var hub = new ModelHub(js))
        using (var reference = await InferenceSession.CreateFromHuggingFaceAsync(accelerator, hub, ModelHub.KnownModels.AllMiniLmL6V2, ModelHub.KnownFiles.OnnxModel, inputShapes: shapes))
            want = await Run(reference);

        var notes = new List<string>();
        foreach (var name in new[] { "CreateFromFileAsync", "CreateFromOnnxAsync" })
        {
            long down0 = BrowserModelDownload.BytesDownloaded, alloc0 = GC.GetTotalAllocatedBytes();
            using var session = name == "CreateFromFileAsync" ? await InferenceSession.CreateFromFileAsync(accelerator, http, url, inputShapes: shapes)
                : await InferenceSession.CreateFromOnnxAsync(accelerator, http, url);
            long allocated = GC.GetTotalAllocatedBytes() - alloc0, size = BrowserModelDownload.BytesDownloaded - down0;
            if (size < 50_000_000) throw new Exception($"{name}: {size:N0} bytes went through the browser-side download; the model is ~90 MB");
            if (allocated > size / 2) throw new Exception($"{name}: .NET allocated {allocated:N0} bytes while loading a {size:N0}-byte model: the model went through the managed heap");
            notes.Add($"{name}: {size / 1048576.0:F0} MB model, {allocated / 1048576.0:F1} MB allocated in .NET");
            if (name != "CreateFromFileAsync") continue;
            var got = await Run(session);
            if (!got.AsSpan().SequenceEqual(want)) throw new Exception($"{name}: the output differs from the models-host session");
        }
        return string.Join("; ", notes);
    });
}
