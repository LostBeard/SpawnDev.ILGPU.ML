using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.Flux2;
using SpawnDev.ILGPU.ML.Hub;
using SpawnDev.ILGPU.ML.Ltx;
using SpawnDev.ILGPU.ML.StableDiffusion;
using SpawnDev.ILGPU.ML.Trellis2;
using SpawnDev.ILGPU.ML.Wan;
using SpawnDev.ILGPU.WebGPU;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.ML.Demo.Shared.UnitTests;

public abstract partial class MLTestBase
{
    private sealed class DownloadOver(bool built) : Exception { public bool Built => built; }

    /// <summary>A source whose download lasts until the pipelines have been built beside it, 60 s at most, and then ends without a file: whoever loads from it has begun the build by itself, before it had a byte.</summary>
    private sealed class DownloadThatWaits(Func<bool> built) : IModelSource
    {
        public async Task<Stream> OpenAsync(string repoId, string filePath, CancellationToken cancellationToken = default)
        {
            for (int i = 0; i < 1200 && !built(); i++) await Task.Delay(50, cancellationToken);
            throw new DownloadOver(built());
        }
        public Task<byte[]> FetchBytesAsync(string repoId, string filePath, CancellationToken cancellationToken = default) => throw new NotSupportedException();
    }

    /// <summary>
    /// The big shaders of the picture and video models (the tiled GEMMs) are built while the model downloads, by every loader, each the kinds its model runs; and the first launch takes that pipeline instead of building another.
    /// </summary>
    [TestMethod(Timeout = 300000)]
    public async Task TiledGemm_IsBuiltWhileTheModelDownloads() => await RunTest(async accelerator =>
    {
        if (accelerator is not WebGPUAccelerator web) throw new UnsupportedTestException("pipelines that are built in the background: WebGPU only");
        if (!DiTKernels.TiledOn(accelerator, TiledGemm.BK)) throw new UnsupportedTestException("this device does not run the tiled GEMM");
        const int F16 = TiledGemm.ModeF16, Taps = TiledGemm.ModeF16 | TiledGemm.ModeGather;
        int[] bf16 = { TiledGemm.ModeBf16 }, f16 = { F16, Taps }, both = { TiledGemm.ModeBf16, F16, Taps };        // a transformer's products; a convolution model's; a video model with its VAE
        var loaders = new (string Name, int[] Kinds, Func<IModelSource, Task> Load)[]
        {
            ("Flux2Weights", bf16, s => Flux2Weights.LoadAsync(accelerator, s, "r", "f")),
            ("Wan22Pipeline", both, s => Wan22Pipeline.LoadWeightsAsync(accelerator, s, "r", "f")),
            ("UmT5Encoder", bf16, s => UmT5Encoder.CreateAsync(accelerator, s, "r", "f")),
            ("LtxPipeline", both, async s => { using var pipe = new LtxPipeline(accelerator, s, "r", LtxPaths.InRepo("dit", "t5")); await pipe.LoadWeightsAsync("f", default); }),
            ("StreamedModelWeights", bf16, s => StreamedModelWeights.OpenAsync(accelerator, s, "r", "f", "anchor", _ => -1, 1, 0)),
            ("SdCheckpoint", f16, s => SdCheckpoint.LoadAsync(accelerator, s, "r", "f")),
            ("SdUNet", f16, s => SdUNet.LoadAsync(accelerator, s, "r", "f")),
        };
        foreach (var (name, kinds, load) in loaders)
        {
            await accelerator.SynchronizeAsync(); web.ClearShaderCache(); int before = web.CachedShaderCount; var clock = System.Diagnostics.Stopwatch.StartNew();
            try { await load(new DownloadThatWaits(() => web.CachedShaderCount >= before + kinds.Length)); throw new Exception($"{name}: loaded a file that does not exist"); }
            catch (DownloadOver over) { if (!over.Built) throw new Exception($"{name}: {web.CachedShaderCount - before} of {kinds.Length} pipelines were built while it was downloading"); }
            await DiTKernels.BuildGemmAhead(accelerator, kinds);
            if (web.CachedShaderCount != before + kinds.Length) throw new Exception($"{name}: built {web.CachedShaderCount - before} pipelines with those its model needs, not {kinds.Length}: it began others");
            Console.WriteLine($"[BuildAhead] {name}: {kinds.Length} built after {clock.ElapsedMilliseconds} ms of the download");
        }
        // the first launch finds it: the count of pipelines stays, and the product is right
        await DiTKernels.BuildGemmAhead(accelerator, TiledGemm.ModeBf16);
        const int M = 40, K = 128, N = 72; var rng = new Random(5); var x = new float[M * K]; var w = new global::ILGPU.BFloat16[N * K];
        for (int i = 0; i < x.Length; i++) x[i] = rng.Next(-8, 9) / 8f;
        for (int i = 0; i < w.Length; i++) w[i] = (global::ILGPU.BFloat16)(rng.Next(-8, 9) / 8f);
        using var xb = accelerator.Allocate1D(x); using var wb = accelerator.Allocate1D(w); using var ob = accelerator.Allocate1D<float>(M * N); using var kernels = new DiTKernels(accelerator);
        if (!TiledGemm.Fits(M, K, N)) throw new Exception("this size does not take the tiled GEMM: the test would show nothing");
        int built = web.CachedShaderCount; kernels.Linear(xb.View, wb.View, null, ob.View, M, K, N); var got = await ob.CopyToHostAsync<float>();
        if (web.CachedShaderCount != built) throw new Exception($"the first launch built {web.CachedShaderCount - built} more pipelines: it did not take the one that was ready");
        for (int m = 0; m < M; m++) for (int n = 0; n < N; n++)
        {
            float want = 0; for (int k = 0; k < K; k++) want += x[m * K + k] * (float)w[n * K + k];
            if (got[m * N + n] != want) throw new Exception($"[{m},{n}] = {got[m * N + n]}, not {want}");
        }
    });
}
