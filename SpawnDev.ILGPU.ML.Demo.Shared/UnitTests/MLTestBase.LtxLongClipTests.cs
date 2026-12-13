using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.Ltx;
using SpawnDev.ILGPU.ML.Trellis2;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.ML.Demo.Shared.UnitTests;

using FV = ArrayView1D<float, Stride1D.Dense>;

public abstract partial class MLTestBase
{
    /// <summary>
    /// TJ's 12-13 clip, first pass: LTX-Video 2B distilled (bf16 DiT) at 672x480 x 257 frames (the first pass of 1024x768 with Upscale: 21 x 15 x 33 latent, 10,395 tokens), seed
    /// 5257720602220788, the first reference prompt's T5 output. In Chrome (WebGPU) TJ's clip came out as a flat grid in bands of whole latent frames (7-21, 26-32) while the same
    /// settings on CUDA were clean (Lore, NV1080). Every latent frame of the denoised first pass must keep its picture: each frame's spatial standard deviation (averaged over the
    /// 128 channels) at least a third of the median frame's. Browser: the files over HTTP from the local server (see <see cref="Ltx_Stages_OverHttp_MatchReference"/>); desktop: from disk.
    /// <see cref="LtxPipeline.LatentFrameStats"/> is on, so PMT_CONSOLE_LOG=LtxStats shows every step.
    /// </summary>
    [TestMethod(Timeout = 3600000, Category = "HeavyModel")]
    public async Task<string> Ltx_FirstPass_257Frames_KeepsEveryFrame() => await RunTest(async accelerator =>
    {
        if (accelerator.AcceleratorType is AcceleratorType.WebGL or AcceleratorType.Wasm or AcceleratorType.CPU)
            throw new UnsupportedTestException("LTX at 10,395 tokens: WebGPU and the desktop GPU backends");
        LtxPipeline pipe;
        float[] ctx; int rows;
        if (OperatingSystem.IsBrowser())
        {
            var (http, source) = await LtxHttp();
            using var t5 = await LtxFixture(http, "t5_0.npz");
            (ctx, _) = WanNpz(t5, "context"); var (mask, _) = WanNpz(t5, "mask"); rows = (int)mask.Sum();
            pipe = new LtxPipeline(accelerator, source, "", LtxPaths.InRepo(LtxPaths.DitFile("bf16")));
        }
        else
        {
            if (!File.Exists(Path.Combine(LtxDir, "ltx_dit_bf16.safetensors")) || !File.Exists(Path.Combine(LtxDir, "ref", "t5_0.npz")))
                throw new UnsupportedTestException($"LTX files not found in {LtxDir} (LTX_DIR)");
            using var t5 = new System.IO.Compression.ZipArchive(File.OpenRead(Path.Combine(LtxDir, "ref", "t5_0.npz")), System.IO.Compression.ZipArchiveMode.Read);
            (ctx, _) = WanNpz(t5, "context"); var (mask, _) = WanNpz(t5, "mask"); rows = (int)mask.Sum();
            pipe = new LtxPipeline(accelerator, LtxPaths.InFolder(LtxDir));
        }
        using var _pipe = pipe;
        pipe.LatentFrameStats = true;
        const int W = 672, H = 480, Frames = 257;
        var req = new LtxRequest
        {
            Prompt = "", PromptEmbedding = ctx.AsSpan(0, rows * 4096).ToArray(), Width = W, Height = H, Frames = Frames, FrameRate = 24f, Seed = 5257720602220788,
        };
        var sw = System.Diagnostics.Stopwatch.StartNew();
        var lat = await pipe.DenoiseAsync(req);
        int Fz = (Frames - 1) / 8 + 1, hw = (H / 32) * (W / 32);
        if (lat.Length != 128L * Fz * hw) throw new Exception($"latent length {lat.Length}");
        var sd = new double[Fz];
        for (int f = 0; f < Fz; f++)
        {
            double acc = 0;
            for (int c = 0; c < 128; c++)
            {
                long b = ((long)c * Fz + f) * hw;
                double m = 0, q = 0;
                for (int i = 0; i < hw; i++) { double v = lat[b + i]; m += v; q += v * v; }
                m /= hw; acc += Math.Sqrt(Math.Max(0, q / hw - m * m));
            }
            sd[f] = acc / 128;
            if (!double.IsFinite(sd[f])) throw new Exception($"latent frame {f} is not finite on {accelerator.AcceleratorType}");
        }
        double median = sd.OrderBy(x => x).ElementAt(Fz / 2);
        var flat = Enumerable.Range(0, Fz).Where(f => sd[f] < median / 3).ToList();
        string per = string.Join(" ", sd.Select((s, f) => $"{f}:{s:F3}"));
        if (flat.Count > 0)
            throw new Exception($"{flat.Count} of {Fz} latent frames flat ({string.Join(",", flat)}; median sd {median:F3}) on {accelerator.AcceleratorType} after {sw.Elapsed.TotalSeconds:F0} s: {per}");
        return $"672x480 x 257 first pass on {accelerator.AcceleratorType} in {sw.Elapsed.TotalSeconds:F0} s: every latent frame kept its picture (median sd {median:F3}, min {sd.Min():F3}): {per}";
    });
    /// <summary>
    /// Lore's grid score of a packed RGBA frame: fold the luminance by the latent period <paramref name="period"/> px in both axes, variance of the folded means over the frame's
    /// variance. A picture ~0.01-0.04; TJ's 12-13 grid frames 0.91 (Lore's SpawnGen VideoQuality check, red-checked on TJ's clip).
    /// </summary>
    private static double LtxGridScore(int[] rgba, int w, int h, int period)
    {
        var sum = new double[period * period]; var cnt = new int[period * period];
        double m = 0, q = 0;
        for (int y = 0; y < h; y++)
            for (int x = 0; x < w; x++)
            {
                int v = rgba[y * w + x];
                double Y = 0.299 * (v & 255) + 0.587 * ((v >> 8) & 255) + 0.114 * ((v >> 16) & 255);
                int k = (y % period) * period + x % period;
                sum[k] += Y; cnt[k]++; m += Y; q += Y * Y;
            }
        int n = w * h; m /= n;
        double frameVar = q / n - m * m, fm = 0, fq = 0;
        for (int k = 0; k < sum.Length; k++) { double a = sum[k] / cnt[k]; fm += a; fq += a * a; }
        fm /= sum.Length;
        double foldVar = fq / sum.Length - fm * fm;
        return frameVar <= 1e-9 ? 1.0 : foldVar / frameVar;
    }

    /// <summary>
    /// TJ's whole 12-13 clip: 1024x768 x 257 with <see cref="LtxRequest.Upscale"/> (first pass 672x480, the x2 upscaler, the second pass at 1344x960 = 41,580 tokens, the decode to
    /// device RGBA8), bf16 DiT, seed 5257720602220788, the first reference prompt; ResizeToRequest off so the frames stay on the latent grid (64 px = one first-pass latent pixel).
    /// Every 8th frame must be a picture, not the flat grid TJ got in Chrome: <see cref="LtxGridScore"/> under 0.3 (pictures 0.01-0.04, TJ's grid 0.91). LatentFrameStats is on
    /// (PMT_CONSOLE_LOG=LtxStats shows both passes and the upscaler per latent frame).
    /// </summary>
    [TestMethod(Timeout = 3600000, Category = "HeavyModel")]
    public async Task<string> Ltx_Upscale_257Frames_NoGridFrames() => await RunTest(async accelerator =>
    {
        if (accelerator.AcceleratorType is AcceleratorType.WebGL or AcceleratorType.Wasm or AcceleratorType.CPU)
            throw new UnsupportedTestException("LTX at 41,580 tokens: WebGPU and the desktop GPU backends");
        LtxPipeline pipe;
        float[] ctx; int rows;
        if (OperatingSystem.IsBrowser())
        {
            var (http, source) = await LtxHttp();
            using var t5 = await LtxFixture(http, "t5_0.npz");
            (ctx, _) = WanNpz(t5, "context"); var (mask, _) = WanNpz(t5, "mask"); rows = (int)mask.Sum();
            pipe = new LtxPipeline(accelerator, source, "", LtxPaths.InRepo(LtxPaths.DitFile("bf16")));
        }
        else
        {
            if (!File.Exists(Path.Combine(LtxDir, "ltx_dit_bf16.safetensors")) || !File.Exists(Path.Combine(LtxDir, "ltx_upsampler_f16.safetensors")) || !File.Exists(Path.Combine(LtxDir, "ref", "t5_0.npz")))
                throw new UnsupportedTestException($"LTX files not found in {LtxDir} (LTX_DIR)");
            using var t5 = new System.IO.Compression.ZipArchive(File.OpenRead(Path.Combine(LtxDir, "ref", "t5_0.npz")), System.IO.Compression.ZipArchiveMode.Read);
            (ctx, _) = WanNpz(t5, "context"); var (mask, _) = WanNpz(t5, "mask"); rows = (int)mask.Sum();
            pipe = new LtxPipeline(accelerator, LtxPaths.InFolder(LtxDir));
        }
        using var _pipe = pipe;
        pipe.LatentFrameStats = true;
        var req = new LtxRequest
        {
            Prompt = "", PromptEmbedding = ctx.AsSpan(0, rows * 4096).ToArray(), Width = 1024, Height = 768, Frames = 257, FrameRate = 24f, Seed = 5257720602220788,
            Upscale = true, ResizeToRequest = false, DeviceRgbaFrames = true, RgbaRounding = RgbaRounding.Truncate01,
        };
        var sw = System.Diagnostics.Stopwatch.StartNew();
        using var video = await pipe.GenerateAsync(req);
        double genS = sw.Elapsed.TotalSeconds;
        if (video.Width != 1344 || video.Height != 960 || video.Frames != 257 || video.DeviceRgbaParts == null)
            throw new Exception($"video {video.Width}x{video.Height} x {video.Frames}, rgba parts {(video.DeviceRgbaParts == null ? "none" : video.DeviceRgbaParts.Count.ToString())}");
        int px = video.Width * video.Height;
        var parts = video.DeviceRgbaParts;
        var perPart = new List<int>(); foreach (var p in parts) perPart.Add((int)(p.Length / px));
        var scores = new List<(int F, double S)>();
        for (int f = 0; f < video.Frames; f += 8)
        {
            int part = 0, at = f;
            while (at >= perPart[part]) { at -= perPart[part]; part++; }
            var frame = await parts[part].View.SubView((long)at * px, px).CopyToHostAsync();
            scores.Add((f, LtxGridScore(frame, video.Width, video.Height, 64)));
        }
        var grid = scores.Where(s => !(s.S < 0.3)).ToList();
        string per = string.Join(" ", scores.Select(s => $"{s.F}:{s.S:F3}"));
        if (grid.Count > 0)
            throw new Exception($"{grid.Count} of {scores.Count} sampled frames are the latent grid (score >= 0.3: {string.Join(",", grid.Select(g => g.F))}) on {accelerator.AcceleratorType} after {genS:F0} s: {per}");
        return $"1024x768 x 257 upscale (1344x960) on {accelerator.AcceleratorType} in {genS:F0} s: {scores.Count} sampled frames all pictures (grid score max {scores.Max(s => s.S):F3}): {per}";
    });
    /// <summary>
    /// The x2 latent upsampler at TJ's 12-13 size ([128, 33, 15, 21] -> [128, 33, 30, 42], the first pass of 1024x768 x 257) on a latent of uniform noise (every frame alike): after
    /// every stage (the taps: initial, res, upsampled, post, final) and in the AdaIN output, each frame's spatial standard deviation (averaged over the channels) must stay within
    /// 0.8-1.25 of the median frame's. Run 109 (Chrome, WebGPU) found the upscaled latent's frames 8-22 and 27+ at ~0.5 of the others (TJ's grid bands); CUDA was clean (Lore).
    /// </summary>
    [TestMethod(Timeout = 1800000, Category = "HeavyModel")]
    public async Task<string> Ltx_LatentUpsampler_257Frames_FramesUniform() => await RunTest(async accelerator =>
    {
        if (accelerator.AcceleratorType is AcceleratorType.WebGL or AcceleratorType.Wasm or AcceleratorType.CPU)
            throw new UnsupportedTestException("LTX: WebGPU and the desktop GPU backends");
        const string file = "ltx_upsampler_f16.safetensors";
        GpuWeights weights;
        if (OperatingSystem.IsBrowser())
        {
            var (http, source) = await LtxHttp();
            await using var us = await source.OpenAsync("", file);
            using var empty = System.Text.Json.JsonDocument.Parse("{}");
            weights = await GpuWeights.LoadAsync(accelerator, us, empty.RootElement, file);
        }
        else
        {
            if (!File.Exists(Path.Combine(LtxDir, file))) throw new UnsupportedTestException($"LTX files not found in {LtxDir} (LTX_DIR)");
            weights = GpuWeights.LoadFile(accelerator, Path.Combine(LtxDir, file));
        }
        using var _w = weights;
        using var up = new LtxLatentUpsampler(accelerator, weights);
        const int Fz = 33, h = 15, w = 21;
        int vox = Fz * h * w;
        var fill = accelerator.LoadAutoGroupedStreamKernel<Index1D, FV, uint>(LtxAttnFillImpl);
        using var z = accelerator.Allocate1D<float>(128L * vox);
        fill((int)z.Length, z.View, 77u);                                                              // uniform [-2, 2): every frame alike
        var taps = new List<(string Name, MemoryBuffer1D<float, Stride1D.Dense> B, int T, int H, int W, int C)>();
        up.Tap = (name, view, T, H, W, C) =>
        {
            long n = (long)T * H * W * C;
            var b = accelerator.Allocate1D<float>(n);
            b.View.CopyFrom(view.SubView(0, n));                                                       // ordered after the producer
            taps.Add((name, b, T, H, W, C));
        };
        var notes = new List<string>(); var bad = new List<string>();
        try
        {
            using var o = await up.UpsampleDeviceAsync(z.View, Fz, h, w, 1f);
            up.Tap = null;
            await accelerator.SynchronizeAsync();
            // per frame: spatial sd per channel, averaged; channel-last [T * H * W, C] for the taps, channel-first [C, T, H, W] for the output
            async Task Check(string name, MemoryBuffer1D<float, Stride1D.Dense> b, int T, int H, int W, int C, bool channelFirst)
            {
                var a = await b.View.CopyToHostAsync();
                int hw = H * W;
                var sd = new double[T];
                for (int f = 0; f < T; f++)
                {
                    double acc = 0;
                    for (int c = 0; c < C; c++)
                    {
                        double m = 0, q = 0;
                        for (int i = 0; i < hw; i++)
                        {
                            double v = channelFirst ? a[((long)c * T + f) * hw + i] : a[((long)f * hw + i) * C + c];
                            m += v; q += v * v;
                        }
                        m /= hw; acc += Math.Sqrt(Math.Max(0, q / hw - m * m));
                    }
                    sd[f] = acc / C;
                }
                double med = sd.OrderBy(x => x).ElementAt(T / 2);
                var off = Enumerable.Range(0, T).Where(f => !(sd[f] >= 0.8 * med && sd[f] <= 1.25 * med)).ToList();
                notes.Add($"{name} {T}x{H}x{W}x{C}: sd {sd.Min():F3}-{sd.Max():F3} (median {med:F3}){(off.Count > 0 ? $", off: {string.Join(",", off)}" : "")}");
                if (off.Count > 0) bad.Add($"{name}: frames {string.Join(",", off)} = {string.Join(" ", off.Select(f => $"{f}:{sd[f]:F3}"))} (median {med:F3})");
            }
            foreach (var t in taps) await Check(t.Name, t.B, t.T, t.H, t.W, t.C, false);
            await Check("output (AdaIN)", o, Fz, 2 * h, 2 * w, 128, true);
        }
        finally { foreach (var t in taps) t.B.Dispose(); }
        if (bad.Count > 0) throw new Exception($"upsampler frames not uniform on {accelerator.AcceleratorType}: {string.Join(" | ", bad)} || {string.Join("; ", notes)}");
        return $"upsampler 33x15x21 -> 33x30x42 on {accelerator.AcceleratorType}: {string.Join("; ", notes)}";
    });
}
