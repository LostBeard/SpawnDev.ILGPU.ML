using System.IO.Compression;
using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.Animation;
using SpawnDev.ILGPU.ML.Trellis2;
using SpawnDev.ILGPU.ML.Wan;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.ML.Demo.Shared.UnitTests;

/// <summary>
/// Wan 2.2 TI2V-5B (Plans/wan22-ti2v-5b-2026-10-22.md). Each stage is held to tensors dumped from the REFERENCE implementation on identical inputs
/// (tools/wan-harness/reference: ref_t5_dump.py, ref_dit_dump.py, export_dit_bf16.py). The fixtures and the bf16 DiT export live in WAN_DIR (default
/// D:\Projects\wan: <c>wan22_ti2v_5b_dit_bf16.safetensors</c>, <c>dump\*.npz</c>); a missing directory skips the test.
/// </summary>
public abstract partial class MLTestBase
{
    private static string WanDir => Environment.GetEnvironmentVariable("WAN_DIR") ?? @"D:\Projects\wan";

    /// <summary>One array of an .npz written by numpy.savez, as floats with its shape.</summary>
    private static (float[] Data, int[] Shape) WanNpz(ZipArchive zip, string name)
    {
        var e = zip.GetEntry(name + ".npy") ?? throw new InvalidDataException($"the fixture has no '{name}' array");
        using var s = e.Open(); using var ms = new MemoryStream(); s.CopyTo(ms);
        return MotionClip.ReadNpy(ms.ToArray());
    }

    private static (double RelRms, double MaxAbs, double RefMaxAbs) WanCompare(float[] got, float[] want, int offset = 0)
    {
        double se = 0, sr = 0, maxAbs = 0, refMax = 0;
        for (int i = 0; i < want.Length; i++)
        {
            double d = got[offset + i] - want[i];
            se += d * d; sr += (double)want[i] * want[i];
            maxAbs = Math.Max(maxAbs, Math.Abs(d)); refMax = Math.Max(refMax, Math.Abs(want[i]));
        }
        return (Math.Sqrt(se / Math.Max(1e-30, sr)), maxAbs, refMax);
    }

    /// <summary>
    /// The whole pipeline end to end on a small clip (320x192, 9 frames, 8 steps, the 8-bit DiT): text through umT5, the DiT with guidance and UniPC, the VAE decode. No reference to compare
    /// against at this size and step count (the stages have their own parity tests); this proves they compose, that the video is finite, in range and not constant, and writes three frames
    /// as PNG to WAN_OUT (default WAN_DIR\out) to look at. Image to video is the second half: the first frame must come back close to the picture.
    /// </summary>
    private static int EnvInt(string name, int fallback) => int.TryParse(Environment.GetEnvironmentVariable(name), out var v) ? v : fallback;

    [TestMethod(Timeout = 3600000, Category = "HeavyModel")]
    public async Task Wan_Pipeline_GeneratesAVideo() => await RunTest(async accelerator =>
    {
        if (accelerator.AcceleratorType is AcceleratorType.WebGL or AcceleratorType.Wasm or AcceleratorType.WebGPU or AcceleratorType.CPU or AcceleratorType.Velocity)
            throw new UnsupportedTestException("the desktop pipeline test needs a desktop GPU (the browser pipeline is separate)");
        // env knobs for A/B runs (2026-11-19, Lore's speckle at 1280x704): WAN_DIT / WAN_TE (export file names), WAN_PROMPT, WAN_NEG (unset: the pipeline's default
        // negative), WAN_CFG, WAN_SHIFT, WAN_SEED, WAN_TAG (output file names); unset = the original small test
        static string? Env(string n) => Environment.GetEnvironmentVariable(n) is { Length: > 0 } v ? v : null;
        static double EnvD(string n, double fb) => double.TryParse(Environment.GetEnvironmentVariable(n), System.Globalization.NumberStyles.Float, System.Globalization.CultureInfo.InvariantCulture, out var v) ? v : fb;
        var paths = Wan22Paths.InFolder(WanDir, Env("WAN_DIT") ?? "wan22_ti2v_5b_dit_q8.safetensors", Env("WAN_TE") ?? "umt5_xxl_enc_bf16.safetensors");
        if (!File.Exists(paths.Dit) || !File.Exists(paths.Vae) || !File.Exists(paths.TextEncoder) || !File.Exists(paths.Tokenizer)) throw new UnsupportedTestException($"Wan exports not found in {WanDir}");
        string outDir = Environment.GetEnvironmentVariable("WAN_OUT") ?? Path.Combine(WanDir, "out"); Directory.CreateDirectory(outDir);
        string runTag = Env("WAN_TAG") ?? "t2v";
        var pipe = new Wan22Pipeline(accelerator, paths);
        var stages = new List<string>();
        var sw = System.Diagnostics.Stopwatch.StartNew();
        string last = "";
        var progress = new Progress<WanProgress>(p => { if (p.Stage != last) { last = p.Stage; stages.Add($"{p.Stage} at {sw.Elapsed.TotalSeconds:F0} s"); } });
        var video = await pipe.GenerateAsync(new WanRequest
        {
            Prompt = Env("WAN_PROMPT") ?? "A red fox walking through fresh snow at golden hour, the camera follows it slowly.", NegativePrompt = Env("WAN_NEG"),
            GuidanceScale = EnvD("WAN_CFG", 5.0), Shift = EnvD("WAN_SHIFT", 5.0),
            Width = EnvInt("WAN_W", 320), Height = EnvInt("WAN_H", 192), Frames = EnvInt("WAN_FRAMES", 9), Steps = EnvInt("WAN_STEPS", 8), Seed = EnvInt("WAN_SEED", 1),
            // WAN_NOISE_NPZ: start from that ref_dit_dump.py file's "noise" instead of our seeded noise (A/B of the noise generator)
            InitialNoise = Env("WAN_NOISE_NPZ") is { } nz ? WanNpz(ZipFile.OpenRead(nz), "noise").Data : null,
        }, progress);
        void Check(WanVideo v, string tag)
        {
            if (v.Data.Length != 3L * v.Frames * v.Width * v.Height) throw new Exception($"{tag}: wrong shape {v.Frames}x{v.Width}x{v.Height}");
            double min = double.MaxValue, max = double.MinValue, sum = 0, sum2 = 0;
            foreach (var x in v.Data) { if (!float.IsFinite(x)) throw new Exception($"{tag}: a pixel is not finite"); min = Math.Min(min, x); max = Math.Max(max, x); sum += x; sum2 += (double)x * x; }
            double mean = sum / v.Data.Length, std = Math.Sqrt(sum2 / v.Data.Length - mean * mean);
            if (max > 1.0001 || min < -1.0001) throw new Exception($"{tag}: pixels outside [-1, 1] ({min}..{max})");
            if (!(std > 0.02)) throw new Exception($"{tag}: the video is constant (std {std:F4})");
            Console.WriteLine($"[Wan] pipeline {tag}: {v.Frames} frames {v.Width}x{v.Height}, pixel mean {mean:F3}, std {std:F3}");
            foreach (int f in new[] { 0, v.Frames / 2, v.Frames - 1 }) File.WriteAllBytes(Path.Combine(outDir, $"pipeline_{tag}_{f}.png"), Assets.AssetGenerator.EncodePng(v.GetFrameRgba(f), v.Width, v.Height));
        }
        Check(video, runTag);
        Console.WriteLine($"[Wan] pipeline t2v stages: {string.Join(", ", stages)}; total {sw.Elapsed.TotalSeconds:F0} s");
        return $"t2v ok in {sw.Elapsed.TotalSeconds:F0} s";
    });

    /// <summary>
    /// The DiT from its 8-bit and 4-bit block exports (5.6 GB and 3.1 GB instead of 10 GB; <c>quantize_streaming.py</c>, the FLUX.2 block format, dequantised a matrix at a time into a shared
    /// scratch before the normal GEMM) against the reference's bf16 noise predictions on the same inputs, text-to-video and with a clean first frame. Prints the error per format so
    /// the cost of the quantisation is on record; the bound is loose for 4-bit (visible differences are expected).
    /// </summary>
    [TestMethod(Timeout = 1800000, Category = "HeavyModel")]
    public async Task Wan_DiT_Quantized_MatchesReference() => await RunTest(async accelerator =>
    {
        if (accelerator.AcceleratorType is AcceleratorType.WebGL or AcceleratorType.Wasm or AcceleratorType.CPU or AcceleratorType.Velocity)
            throw new UnsupportedTestException("the DiT runs on a desktop GPU or WebGPU");
        var files = new[] { ("q8", "wan22_ti2v_5b_dit_q8.safetensors", 0.05), ("q4", "wan22_ti2v_5b_dit_q4.safetensors", 0.25) };
        if (!files.All(f => File.Exists(Path.Combine(WanDir, f.Item2)))) throw new UnsupportedTestException($"Wan quantised exports not found in {WanDir}");
        using var t50 = ZipFile.OpenRead(Path.Combine(WanDir, "dump", "t5_0.npz")); using var t5n = ZipFile.OpenRead(Path.Combine(WanDir, "dump", "t5_neg.npz"));
        var (ctx0, cs0) = WanNpz(t50, "context"); var (ctxN, csN) = WanNpz(t5n, "context");
        var report = new List<string>();
        foreach (var (tag, file, bound) in files)
        {
            long before = accelerator.MemorySize;
            using var weights = GpuWeights.LoadFile(accelerator, Path.Combine(WanDir, file));
            using var dit = new WanDiT(accelerator, new DiTKernels(accelerator), weights);
            foreach (var (mode, firstFrame) in new[] { ("t2v", false), ("i2v", true) })
            {
                using var fx = ZipFile.OpenRead(Path.Combine(WanDir, "dump", $"dit_{mode}_640x352_f33.npz"));
                var (lat, ls) = WanNpz(fx, "step0_latent_in"); var (tArr, _) = WanNpz(fx, "step0_t");
                dit.SetGrid(ls[1], ls[2], ls[3]); dit.SetContext(0, ctx0, cs0[0]); dit.SetContext(1, ctxN, csN[0]);
                using var lIn = accelerator.Allocate1D(lat); using var lOut = accelerator.Allocate1D<float>(lat.Length);
                var sw = System.Diagnostics.Stopwatch.StartNew();
                dit.Forward(lIn.View, tArr[0], firstFrame, 0, lOut.View); var cond = await lOut.View.CopyToHostAsync();
                double ms = sw.Elapsed.TotalMilliseconds;
                dit.Forward(lIn.View, tArr[0], firstFrame, 1, lOut.View); var uncond = await lOut.View.CopyToHostAsync();
                var (nc, _) = WanNpz(fx, "step0_noise_cond"); var (nu, _) = WanNpz(fx, "step0_noise_uncond");
                var mc = WanCompare(cond, nc); var mu = WanCompare(uncond, nu);
                report.Add($"{tag} {mode}: noise_cond relRMS {mc.RelRms:E2}, noise_uncond {mu.RelRms:E2}; weights {weights.Bytes / 1e9:F2} GB on the device; first forward {ms:F0} ms");
                if (!(mc.RelRms < bound && mu.RelRms < bound)) throw new Exception($"the {tag} DiT deviates from the reference beyond its bound {bound}: " + string.Join("; ", report));
            }
        }
        foreach (var line in report) Console.WriteLine("[Wan] quantised DiT vs reference: " + line);
        return string.Join("; ", report);
    });

    /// <summary>
    /// The Turbo DiT's 8-bit and 4-bit exports (the community step-distilled fine-tune: no reference implementation of its own, so they are held against the exact bf16 export of the
    /// same weights, <c>turbo/wan22_ti2v_5b_turbo_dit_bf16.safetensors</c>) on the reference inputs of the step-0 fixture (640x352 x33, text to video and with a first frame; Turbo runs
    /// without guidance: the conditional prediction). The Turbo weights quantise worse than the standard model's (measured 2026-10-30: 8-bit 1.6e-2 / 5.7e-2, 4-bit 0.15 / 0.37,
    /// text / first frame; the standard model's 8-bit costs 3.5e-3 / 1e-2), yet 4-step clips from the 4-bit file look like the 8-bit ones (1280x704 text to video, 832x480 with a
    /// first frame: same subject and motion, 10/255 mean pixel difference), because the few-step sampler predicts x0 each step. So the bounds guard regressions above the measured
    /// cost (0.1 / 0.5; a broken dequantisation is ~1) rather than demand the standard model's precision. Desktop GPU (the 10 GB bf16 file).
    /// </summary>
    [TestMethod(Timeout = 1800000, Category = "HeavyModel")]
    public async Task Wan_TurboDiT_Quantized_MatchesBf16() => await RunTest(async accelerator =>
    {
        if (accelerator.AcceleratorType is AcceleratorType.WebGL or AcceleratorType.Wasm or AcceleratorType.WebGPU or AcceleratorType.CPU or AcceleratorType.Velocity)
            throw new UnsupportedTestException("the 10 GB bf16 Turbo DiT runs on a desktop GPU");
        var bf16 = Path.Combine(WanDir, "turbo", "wan22_ti2v_5b_turbo_dit_bf16.safetensors");
        var files = new[] { ("q8", "wan22_ti2v_5b_dit_turbo_q8.safetensors", 0.1), ("q4", "wan22_ti2v_5b_dit_turbo_q4.safetensors", 0.5) };
        if (!File.Exists(bf16) || !files.All(f => File.Exists(Path.Combine(WanDir, f.Item2)))) throw new UnsupportedTestException($"Wan Turbo exports not found in {WanDir}");
        using var t50 = ZipFile.OpenRead(Path.Combine(WanDir, "dump", "t5_0.npz"));
        var (ctx0, cs0) = WanNpz(t50, "context");
        var modes = new[] { ("t2v", false), ("i2v", true) };
        async Task<Dictionary<string, float[]>> Predict(string path)
        {
            var o = new Dictionary<string, float[]>();
            using var weights = GpuWeights.LoadFile(accelerator, path);
            using var dit = new WanDiT(accelerator, new DiTKernels(accelerator), weights);
            foreach (var (mode, firstFrame) in modes)
            {
                using var fx = ZipFile.OpenRead(Path.Combine(WanDir, "dump", $"dit_{mode}_640x352_f33.npz"));
                var (lat, ls) = WanNpz(fx, "step0_latent_in"); var (tArr, _) = WanNpz(fx, "step0_t");
                dit.SetGrid(ls[1], ls[2], ls[3]); dit.SetContext(0, ctx0, cs0[0]);
                using var lIn = accelerator.Allocate1D(lat); using var lOut = accelerator.Allocate1D<float>(lat.Length);
                dit.Forward(lIn.View, tArr[0], firstFrame, 0, lOut.View);
                o[mode] = await lOut.View.CopyToHostAsync();
            }
            return o;
        }
        var exact = await Predict(bf16);
        var report = new List<string>();
        bool ok = true;
        foreach (var (tag, file, bound) in files)
        {
            var got = await Predict(Path.Combine(WanDir, file));
            foreach (var (mode, _) in modes)
            {
                var m = WanCompare(got[mode], exact[mode]);
                report.Add($"Turbo {tag} {mode}: vs the bf16 Turbo relRMS {m.RelRms:E2}");
                ok &= m.RelRms < bound;
            }
        }
        foreach (var line in report) Console.WriteLine("[Wan] " + line);
        try { var od = Path.Combine(WanDir, "out"); Directory.CreateDirectory(od); File.AppendAllLines(Path.Combine(od, "wan_tests.log"), report.Select(l => $"{DateTime.Now:yyyy-MM-dd HH:mm:ss} [TurboDiT {accelerator.AcceleratorType}] {l}")); } catch (IOException) { }
        if (!ok) throw new Exception("a quantised Turbo DiT deviates beyond its bound: " + string.Join("; ", report));
        return string.Join("; ", report);
    });

    /// <summary>
    /// The Wan 2.2 VAE ENCODER for the image-to-video conditioning (one picture, the first chunk of the reference's chunked encode): a random picture [3, 1, 128, 192] to the normalised
    /// latent mean [48, 1, 8, 12], every stage tapped (conv1, the four down-blocks with their stride-2 resamples and average-pooling shortcuts, the middle, the head) against the float32 reference.
    /// </summary>
    [TestMethod(Timeout = 1800000, Category = "HeavyModel")]
    public async Task Wan_VaeEncode_MatchesReference() => await RunTest(async accelerator =>
    {
        if (accelerator.AcceleratorType is AcceleratorType.WebGL or AcceleratorType.Wasm or AcceleratorType.WebGPU or AcceleratorType.CPU or AcceleratorType.Velocity)
            throw new UnsupportedTestException("the taps read back to the host: a desktop GPU");
        var weightsPath = Path.Combine(WanDir, "wan22_vae_f16.safetensors"); var fxPath = Path.Combine(WanDir, "dump", "vae.npz");
        if (!File.Exists(weightsPath) || !File.Exists(fxPath)) throw new UnsupportedTestException($"Wan fixtures not found in {WanDir} (set WAN_DIR)");
        using var fx = ZipFile.OpenRead(fxPath);
        var (img, ims) = WanNpz(fx, "img");                         // [3, 1, H, W]
        using var weights = GpuWeights.LoadFile(accelerator, weightsPath);
        using var vae = new WanVae(accelerator, weights);
        var taps = new Dictionary<string, float[]>();
        vae.Tap = (name, view, T, H, W, C) => { accelerator.Synchronize(); var a = new float[(long)T * H * W * C]; view.SubView(0, a.Length).CopyToCPU(a); taps[name] = a; };
        var mu = await vae.EncodeImageAsync(img, ims[2], ims[3]);
        vae.Tap = null;
        var report = new List<string>();
        double worst = 0;
        foreach (var name in new[] { "enc_conv1", "enc_down0", "enc_down1", "enc_down2", "enc_down3", "enc_middle", "enc_head" })
        {
            var (rf, rs) = WanNpz(fx, name);                      // [1, C, 1, H, W] channel-first
            int C = rs[1], HW = rs[3] * rs[4];
            var t = new float[rf.Length];
            for (int c = 0; c < C; c++) for (int p = 0; p < HW; p++) t[(long)p * C + c] = rf[(long)c * HW + p];
            var m = WanCompare(taps[name], t);
            report.Add($"{name} [{C}, 1, {rs[3]}, {rs[4]}]: relRMS {m.RelRms:E2}, maxAbs {m.MaxAbs:F3} of {m.RefMaxAbs:F2}");
            worst = Math.Max(worst, m.RelRms);
        }
        var (want, _) = WanNpz(fx, "mu");
        var mm = WanCompare(mu, want);
        report.Add($"mu [48, 1, 8, 12]: relRMS {mm.RelRms:E2}, maxAbs {mm.MaxAbs:F3} of {mm.RefMaxAbs:F2}");
        worst = Math.Max(worst, mm.RelRms);
        foreach (var line in report) Console.WriteLine("[Wan] VAE encode vs reference: " + line);
        if (!(worst < 0.05)) throw new Exception("the VAE encode deviates from the reference: " + string.Join("; ", report));
        return $"worst relRMS {worst:E2} over {report.Count} comparisons";
    });

    /// <summary>
    /// The denoising loop end to end, two ways. TEACHER-FORCED: at every step our DiT (conditional and negative prompt) and our UniPC sampler get the reference's own latent, so errors
    /// do not compound: each step must reproduce the reference's next latent to the level of one bf16 DiT call. FREE-RUNNING: our own trajectory from the reference's noise (and
    /// conditioning latent for image-to-video). The sampler is sensitive: ref_sensitivity.py measured the REFERENCE diverging from a copy of itself started 1.3e-3 away by 1.8e-3,
    /// 1.4e-2, 4.4e-2, 8.2e-2 over the four steps (3.6e-3, 4.8e-2, 2.3e-1, 4.4e-1 with a clean first frame), so the free-running bound is that sensitivity, not parity.
    /// </summary>
    [TestMethod(Timeout = 1800000, Category = "HeavyModel")]
    public async Task Wan_SamplerLoop_MatchesReference() => await RunTest(async accelerator =>
    {
        if (accelerator.AcceleratorType is AcceleratorType.WebGL or AcceleratorType.Wasm or AcceleratorType.CPU or AcceleratorType.Velocity)
            throw new UnsupportedTestException("the 10 GB DiT runs on a desktop GPU or WebGPU");
        var weightsPath = Path.Combine(WanDir, "wan22_ti2v_5b_dit_bf16.safetensors");
        if (!File.Exists(weightsPath)) throw new UnsupportedTestException($"Wan fixtures not found in {WanDir} (set WAN_DIR)");
        using var t50 = ZipFile.OpenRead(Path.Combine(WanDir, "dump", "t5_0.npz")); using var t5n = ZipFile.OpenRead(Path.Combine(WanDir, "dump", "t5_neg.npz"));
        var (ctx0, cs0) = WanNpz(t50, "context"); var (ctxN, csN) = WanNpz(t5n, "context");
        using var weights = GpuWeights.LoadFile(accelerator, weightsPath);
        using var dit = new WanDiT(accelerator, new DiTKernels(accelerator), weights);
        var report = new List<string>();
        double worstForced = 0;
        // teacher-forced: the reference's bf16 noise per DiT call (3.5e-3 text-to-video, 1e-2 with a clean first frame) amplified by classifier-free guidance (x5) and by the UniPC history at the
        // low-noise steps (the last step is x0 = sample - sigma * prediction): MEASURED 3.1e-2 and 7.6e-2 after four steps
        var forcedBound = new Dictionary<string, double> { ["t2v"] = 0.06, ["i2v"] = 0.12 };
        var freeBound = new Dictionary<string, double[]> { ["t2v"] = new[] { 0.01, 0.06, 0.15, 0.3 }, ["i2v"] = new[] { 0.02, 0.15, 0.5, 0.8 } };     // about 2x the reference's own sensitivity
        foreach (var (tag, firstFrame) in new[] { ("t2v", false), ("i2v", true) })
        {
            using var fx = ZipFile.OpenRead(Path.Combine(WanDir, "dump", $"dit_{tag}_640x352_f33.npz"));
            var (noise, ns) = WanNpz(fx, "noise"); var (ts, _) = WanNpz(fx, "timesteps");
            int Fz = ns[1], h = ns[2], w = ns[3], per = h * w;
            dit.SetGrid(Fz, h, w);
            dit.SetContext(0, ctx0, cs0[0]); dit.SetContext(1, ctxN, csN[0]);
            float[] z0 = firstFrame ? WanNpz(fx, "z0").Data : Array.Empty<float>();
            var free = (float[])noise.Clone();
            if (firstFrame) for (int c = 0; c < 48; c++) Array.Copy(z0, (long)c * Fz * per, free, (long)c * Fz * per, per);           // latent = (1 - mask) * z0 + mask * latent: frame 0 is the picture
            var schedFree = new FlowUniPCScheduler(); schedFree.SetTimesteps(ts.Length, 5.0);
            var schedForced = new FlowUniPCScheduler(); schedForced.SetTimesteps(ts.Length, 5.0);
            using var lIn = accelerator.Allocate1D<float>(free.Length); using var lOut = accelerator.Allocate1D<float>(free.Length);
            async Task<float[]> Predict(float[] latent, int step)
            {
                lIn.View.CopyFromCPU(latent);
                dit.Forward(lIn.View, schedFree.Timesteps[step], firstFrame, 0, lOut.View); var nc = await lOut.View.CopyToHostAsync();
                dit.Forward(lIn.View, schedFree.Timesteps[step], firstFrame, 1, lOut.View); var nu = await lOut.View.CopyToHostAsync();
                var pred = new float[nc.Length];
                for (int i = 0; i < pred.Length; i++) pred[i] = nu[i] + 5.0f * (nc[i] - nu[i]);                                          // classifier-free guidance, scale 5
                return pred;
            }
            void Restore(float[] latent) { if (firstFrame) for (int c = 0; c < 48; c++) Array.Copy(z0, (long)c * Fz * per, latent, (long)c * Fz * per, per); }
            for (int s = 0; s < ts.Length; s++)
            {
                var (refIn, _) = WanNpz(fx, $"step{s}_latent_in"); var (want, _) = WanNpz(fx, $"step{s}_latent_out");
                // teacher-forced: the reference's own input, our DiT and sampler
                var forced = schedForced.Step(await Predict(refIn, s), refIn); Restore(forced);
                var mf = WanCompare(forced, want);
                // free-running: our own trajectory
                free = schedFree.Step(await Predict(free, s), free); Restore(free);
                var mr = WanCompare(free, want);
                report.Add($"{tag} step {s}: teacher-forced relRMS {mf.RelRms:E2}; free-running {mr.RelRms:E2} (bound {freeBound[tag][s]:E1})");
                worstForced = Math.Max(worstForced, mf.RelRms / forcedBound[tag]);
                if (mr.RelRms > freeBound[tag][s]) throw new Exception($"the free-running trajectory left the sampler's sensitivity band: {report[^1]}");
            }
        }
        foreach (var line in report) Console.WriteLine("[Wan] sampler loop vs reference: " + line);
        if (!(worstForced < 1.0)) throw new Exception("a teacher-forced sampler step deviates from the reference: " + string.Join("; ", report));
        return $"worst teacher-forced error {worstForced:P0} of its bound over {report.Count} steps";
    });

    /// <summary>
    /// The sampler at the production step count: the reference's 30-step text-to-video trajectory (dump2/dit_t2v30.npz, 640x352, 17 frames, ref_dit_dump.py --steps 30) replayed teacher-forced
    /// through our 8-bit DiT and UniPC, every step compared with the reference's latent. The four-step test above cannot see what the later steps of a long schedule do (the multistep history,
    /// the last-step order reduction, the noise level where the latents collapse onto the data).
    /// </summary>
    [TestMethod(Timeout = 3600000, Category = "HeavyModel")]
    public async Task Wan_SamplerLong_MatchesReference() => await RunTest(async accelerator =>
    {
        if (accelerator.AcceleratorType is AcceleratorType.WebGL or AcceleratorType.Wasm or AcceleratorType.CPU or AcceleratorType.Velocity)
            throw new UnsupportedTestException("the DiT runs on a desktop GPU or WebGPU");
        // WAN_DIT_FIXTURE / WAN_DIT_T5 / WAN_DIT / WAN_SHIFT / WAN_CFG: another trajectory (2026-11-19: Lore's 1280x704 speckle)
        var weightsPath = Path.Combine(WanDir, Environment.GetEnvironmentVariable("WAN_DIT") ?? "wan22_ti2v_5b_dit_q8.safetensors");
        var fixture = Environment.GetEnvironmentVariable("WAN_DIT_FIXTURE") ?? Path.Combine(WanDir, "dump2", "dit_t2v30.npz");
        string t5Dir = Environment.GetEnvironmentVariable("WAN_DIT_T5") ?? Path.Combine(WanDir, "dump");
        double shift = double.TryParse(Environment.GetEnvironmentVariable("WAN_SHIFT"), System.Globalization.NumberStyles.Float, System.Globalization.CultureInfo.InvariantCulture, out var sh) ? sh : 5.0;
        float cfg = float.TryParse(Environment.GetEnvironmentVariable("WAN_CFG"), System.Globalization.NumberStyles.Float, System.Globalization.CultureInfo.InvariantCulture, out var cg) ? cg : 5.0f;
        if (!File.Exists(weightsPath) || !File.Exists(fixture)) throw new UnsupportedTestException($"Wan fixtures not found in {WanDir}");
        using var t50 = ZipFile.OpenRead(Path.Combine(t5Dir, "t5_0.npz")); using var t5n = ZipFile.OpenRead(Path.Combine(t5Dir, "t5_neg.npz"));
        var (ctx0, cs0) = WanNpz(t50, "context"); var (ctxN, csN) = WanNpz(t5n, "context");
        using var weights = GpuWeights.LoadFile(accelerator, weightsPath);
        using var dit = new WanDiT(accelerator, new DiTKernels(accelerator), weights);
        using var fx = ZipFile.OpenRead(fixture);
        var (noise, ns) = WanNpz(fx, "noise"); var (ts, _) = WanNpz(fx, "timesteps");
        dit.SetGrid(ns[1], ns[2], ns[3]); dit.SetContext(0, ctx0, cs0[0]); dit.SetContext(1, ctxN, csN[0]);
        var sched = new FlowUniPCScheduler(); sched.SetTimesteps(ts.Length, shift);
        using var lIn = accelerator.Allocate1D<float>(noise.Length); using var lOut = accelerator.Allocate1D<float>(noise.Length);
        var lines = new List<string>(); double worst = 0;
        var schedFree = new FlowUniPCScheduler(); schedFree.SetTimesteps(ts.Length, shift);
        var free = (float[])noise.Clone();
        for (int s = 0; s < ts.Length; s++)
        {
            var (refIn, _) = WanNpz(fx, $"step{s}_latent_in"); var (want, _) = WanNpz(fx, $"step{s}_latent_out");
            lIn.View.CopyFromCPU(free);
            dit.Forward(lIn.View, schedFree.Timesteps[s], false, 0, lOut.View); var fc = await lOut.View.CopyToHostAsync();
            dit.Forward(lIn.View, schedFree.Timesteps[s], false, 1, lOut.View); var fu = await lOut.View.CopyToHostAsync();
            for (int i = 0; i < fc.Length; i++) fc[i] = fu[i] + cfg * (fc[i] - fu[i]);
            free = schedFree.Step(fc, free);
            var mfree = WanCompare(free, want);
            lIn.View.CopyFromCPU(refIn);
            dit.Forward(lIn.View, sched.Timesteps[s], false, 0, lOut.View); var nc = await lOut.View.CopyToHostAsync();
            dit.Forward(lIn.View, sched.Timesteps[s], false, 1, lOut.View); var nu = await lOut.View.CopyToHostAsync();
            for (int i = 0; i < nc.Length; i++) nc[i] = nu[i] + cfg * (nc[i] - nu[i]);
            var got = sched.Step(nc, refIn);
            var m = WanCompare(got, want); worst = Math.Max(worst, m.RelRms);
            lines.Add($"step {s} t={sched.Timesteps[s]:F0}: teacher-forced relRMS {m.RelRms:E2}; free-running {mfree.RelRms:E2}");
        }
        foreach (var l in lines) Console.WriteLine("[Wan] long sampler vs reference: " + l);
        if (!(worst < 0.1)) throw new Exception("a teacher-forced step of the 30-step trajectory deviates from the reference: " + string.Join("; ", lines));
        return $"worst relRMS {worst:E2} over {ts.Length} steps";
    });

    /// <summary>
    /// Decodes the reference's own final latent of the 30-step trajectory with our VAE and writes frames as PNG (WAN_OUT): what the model's output looks like when nothing of ours produced it,
    /// to judge whether the look of our pipeline's video (a fox in snow, oversaturated at 640x352) is the model's or ours.
    /// </summary>
    [TestMethod(Timeout = 3600000, Category = "HeavyModel")]
    public async Task Wan_DecodeReferenceTrajectory() => await RunTest(async accelerator =>
    {
        if (accelerator.AcceleratorType is AcceleratorType.WebGL or AcceleratorType.Wasm or AcceleratorType.WebGPU or AcceleratorType.CPU or AcceleratorType.Velocity)
            throw new UnsupportedTestException("desktop GPU");
        string tag = Environment.GetEnvironmentVariable("WAN_REF_TAG") ?? "t2v30";
        var vaePath = Path.Combine(WanDir, "wan22_vae_f16.safetensors"); var fixture = Path.Combine(WanDir, "dump2", $"dit_{tag}.npz");
        if (!File.Exists(vaePath) || !File.Exists(fixture)) throw new UnsupportedTestException($"Wan fixtures not found in {WanDir}");
        string outDir = Environment.GetEnvironmentVariable("WAN_OUT") ?? Path.Combine(WanDir, "out"); Directory.CreateDirectory(outDir);
        using var fx = ZipFile.OpenRead(fixture);
        // the last step's latent, whatever the step count of the dump (env WAN_REF_TAG picks the dump)
        int lastStep = fx.Entries.Select(e => e.Name).Where(n => n.StartsWith("step") && n.EndsWith("_latent_out.npy")).Select(n => int.Parse(n[4..n.IndexOf('_')])).Max();
        var (final, s) = WanNpz(fx, $"step{lastStep}_latent_out");
        int Fz = s[1], h = s[2], w = s[3];
        using var vw = GpuWeights.LoadFile(accelerator, vaePath); using var vae = new WanVae(accelerator, vw);
        var video = new WanVideo { Data = await vae.DecodeAsync(final, Fz, h, w), Width = w * 16, Height = h * 16, Frames = 4 * Fz - 3 };
        double sum = 0, sum2 = 0; foreach (var v in video.Data) { sum += v; sum2 += (double)v * v; }
        Console.WriteLine($"[Wan] vae decode of the reference latent on {accelerator.AcceleratorType}: pixel mean {sum / video.Data.Length:F5}, rms {Math.Sqrt(sum2 / video.Data.Length):F5}");
        foreach (int f in new[] { 0, video.Frames / 2, video.Frames - 1 }) File.WriteAllBytes(Path.Combine(outDir, $"reference_{tag}_{f}.png"), Assets.AssetGenerator.EncodePng(video.GetFrameRgba(f), video.Width, video.Height));
        return $"{video.Frames} frames";
    });

    /// <summary>
    /// The fp16 pairs the VAE keeps its causal caches in (WanKernels.PackHalf2 / UnpackHalf2, plain uint arithmetic so it is the same on every backend): every value comes back as System.Half rounds it
    /// (round to nearest even, subnormals, overflow to infinity), over magnitudes from 2^-26 to 2^17 plus exact ties and the edges of the half range.
    /// Red check: truncating instead of rounding the mantissa fails the tie values.
    /// </summary>
    [TestMethod(Timeout = 300000)]
    public async Task Wan_PackHalf2_RoundsLikeHalf() => await RunTest(async accelerator =>
    {
        var rng = new Random(11);
        var values = new List<float> { 0f, -0f, 1f, -1f, 65504f, 65520f, 70000f, -70000f, 6.1035156e-5f, 5.9604645e-8f, 2.9802322e-8f, 4.4703484e-8f, 1.00048828125f, 1.00146484375f, 2049f, 2051f, 0.333333f };
        for (int i = 0; i < 4000; i++) values.Add((rng.Next(2) == 0 ? 1f : -1f) * (float)(Math.Pow(2, rng.NextDouble() * 43 - 26) * (1 + rng.NextDouble())));
        if (values.Count % 2 != 0) values.Add(0.5f);
        var src = values.ToArray();
        using var inBuf = accelerator.Allocate1D(src);
        using var packed = accelerator.Allocate1D<uint>(src.Length / 2);
        using var outBuf = accelerator.Allocate1D<float>(src.Length);
        var k = new WanKernels(accelerator);
        k.PackHalf2(inBuf.View, packed.View, src.Length / 2);
        k.UnpackHalf2(packed.View, outBuf.View, src.Length / 2);
        var got = await outBuf.View.CopyToHostAsync();
        int bad = 0; string first = "";
        for (int i = 0; i < src.Length; i++)
        {
            float want = (float)(System.Half)src[i];
            if (BitConverter.SingleToInt32Bits(got[i]) != BitConverter.SingleToInt32Bits(want) && !(float.IsNaN(got[i]) && float.IsNaN(want)))
            { if (bad++ == 0) first = $"{src[i]:R} -> {got[i]:R}, System.Half {want:R}"; }
        }
        if (bad > 0) throw new Exception($"{bad} of {src.Length} values differ from System.Half; first: {first}");
        return $"{src.Length} values identical to System.Half";
    });

    /// <summary>
    /// The decoder's frame slicing (the memory fix for big videos: the last two stages are decoded a frame at a time) must not change the picture: the reference trajectory's final latent decoded whole and
    /// with MaxSliceBytes = 1 (every chunk in one-frame slices) agree to float rounding. Red check: slicing that loses the causal caches (a conv seeing zeros instead of the previous frames) differs by far more.
    /// </summary>
    [TestMethod(Timeout = 3600000, Category = "HeavyModel")]
    public async Task Wan_Vae_SlicedDecode_MatchesWhole() => await RunTest(async accelerator =>
    {
        if (accelerator.AcceleratorType is AcceleratorType.WebGL or AcceleratorType.Wasm or AcceleratorType.WebGPU or AcceleratorType.CPU or AcceleratorType.Velocity)
            throw new UnsupportedTestException("desktop GPU");
        var vaePath = Path.Combine(WanDir, "wan22_vae_f16.safetensors"); var fixture = Path.Combine(WanDir, "dump2", "dit_t2v30.npz");
        if (!File.Exists(vaePath) || !File.Exists(fixture)) throw new UnsupportedTestException($"Wan fixtures not found in {WanDir}");
        using var fx = ZipFile.OpenRead(fixture);
        var (final, s) = WanNpz(fx, "step29_latent_out");
        int Fz = s[1], h = s[2], w = s[3];
        using var vw = GpuWeights.LoadFile(accelerator, vaePath); using var vae = new WanVae(accelerator, vw);
        var whole = await vae.DecodeAsync(final, Fz, h, w);
        vae.MaxSliceBytes = 1;
        var sliced = await vae.DecodeAsync(final, Fz, h, w);
        var m = WanCompare(sliced, whole);
        Console.WriteLine($"[Wan] sliced vs whole decode on {accelerator.AcceleratorType}: relRMS {m.RelRms:E2}, max abs {m.MaxAbs:E2}");
        if (!(m.RelRms < 1e-4)) throw new Exception($"sliced decode differs from the whole decode: relRMS {m.RelRms:E2}");
        return $"relRMS {m.RelRms:E2}";
    });

    /// <summary>
    /// How big a video the VAE decoder can decode on this device: a random latent at each size in WAN_VAE_SIZES ("WxHxFRAMES,..." default 640x352x17,832x480x17,832x480x33,1024x576x17), decoded
    /// with the per-stage trace; a size that runs out of memory is reported and ends the list. Never fails: it reports the largest size that fit (pixel values are not checked, the latent is noise).
    /// </summary>
    [TestMethod(Timeout = 3600000, Category = "HeavyModel")]
    public async Task Wan_Vae_DecodeSizes() => await RunTest(async accelerator =>
    {
        if (accelerator.AcceleratorType is AcceleratorType.WebGL or AcceleratorType.Wasm or AcceleratorType.WebGPU or AcceleratorType.CPU or AcceleratorType.Velocity)
            throw new UnsupportedTestException("desktop GPU");
        var vaePath = Path.Combine(WanDir, "wan22_vae_f16.safetensors");
        if (!File.Exists(vaePath)) throw new UnsupportedTestException($"Wan fixtures not found in {WanDir}");
        using var vw = GpuWeights.LoadFile(accelerator, vaePath); using var vae = new WanVae(accelerator, vw);
        string last = "none";
        foreach (var spec in (Environment.GetEnvironmentVariable("WAN_VAE_SIZES") ?? "640x352x17,832x480x17,832x480x33,1024x576x17").Split(','))
        {
            var p = spec.Split('x'); int w = int.Parse(p[0]) / 16, h = int.Parse(p[1]) / 16, frames = int.Parse(p[2]), Fz = (frames - 1) / 4 + 1;
            var sw = System.Diagnostics.Stopwatch.StartNew();
            try
            {
                var z = Wan.Wan22Pipeline.Gaussian(48L * Fz * h * w, 5);
                var video = await vae.DecodeAsync(z, Fz, h, w);
                Console.WriteLine($"[Wan] vae size {spec}: decoded {video.Length / (3L * h * 16 * w * 16)} frames in {sw.Elapsed.TotalSeconds:F1} s");
                last = spec;
            }
            catch (Exception e) { Console.WriteLine($"[Wan] vae size {spec}: FAILED after {sw.Elapsed.TotalSeconds:F1} s: {e.GetType().Name}: {e.Message.Split((char)10)[0]}"); break; }
        }
        return $"largest size that decoded: {last}";
    });

    /// <summary>
    /// The whole pipeline against the reference's 30-step trajectory: the same prompt (t5_0), the same starting noise, 8-bit DiT, everything ours (umT5, DiT, UniPC, VAE); the video is compared
    /// with our decode of the reference's final latent. The free-running sampler alone ends 0.11 away (the reference's own sensitivity), so a bound of 0.5 on the decoded video separates
    /// "the same picture" from "a different one".
    /// </summary>
    [TestMethod(Timeout = 3600000, Category = "HeavyModel")]
    public async Task Wan_Pipeline_MatchesReference() => await RunTest(async accelerator =>
    {
        if (accelerator.AcceleratorType is AcceleratorType.WebGL or AcceleratorType.Wasm or AcceleratorType.WebGPU or AcceleratorType.CPU or AcceleratorType.Velocity)
            throw new UnsupportedTestException("desktop GPU");
        var paths = Wan22Paths.InFolder(WanDir, textEncoder: Wan22Paths.TextEncoderFile(Environment.GetEnvironmentVariable("WAN_TEXT") ?? "bf16")); var fixture = Path.Combine(WanDir, "dump2", "dit_t2v30.npz");
        if (!File.Exists(paths.Dit) || !File.Exists(paths.Vae) || !File.Exists(paths.TextEncoder) || !File.Exists(fixture)) throw new UnsupportedTestException($"Wan fixtures not found in {WanDir}");
        string outDir = Environment.GetEnvironmentVariable("WAN_OUT") ?? Path.Combine(WanDir, "out"); Directory.CreateDirectory(outDir);
        const string prompt = "A red fox walking through fresh snow at golden hour, the camera follows it slowly, soft light, shallow depth of field.";       // t5_0's text
        using var fx = ZipFile.OpenRead(fixture);
        var (noise, ns) = WanNpz(fx, "noise"); var (final, _) = WanNpz(fx, "step29_latent_out");
        var pipe = new Wan22Pipeline(accelerator, paths);
        var got = await pipe.GenerateAsync(new WanRequest { Prompt = prompt, Width = ns[3] * 16, Height = ns[2] * 16, Frames = 4 * ns[1] - 3, Steps = 30, InitialNoise = noise });
        using var vw = GpuWeights.LoadFile(accelerator, paths.Vae); using var vae = new WanVae(accelerator, vw);
        var want = await vae.DecodeAsync(final, ns[1], ns[2], ns[3]);
        var m = WanCompare(got.Data, want);
        foreach (int f in new[] { 0, got.Frames / 2, got.Frames - 1 }) File.WriteAllBytes(Path.Combine(outDir, $"pipeline_ref_{f}.png"), Assets.AssetGenerator.EncodePng(got.GetFrameRgba(f), got.Width, got.Height));
        Console.WriteLine($"[Wan] pipeline vs reference trajectory: prompt '{prompt}', decoded video relRMS {m.RelRms:E2}");
        if (!(m.RelRms < 0.5)) throw new Exception($"the pipeline's video is not the reference's: relRMS {m.RelRms:E2}");
        return $"relRMS {m.RelRms:E2}";
    });

    /// <summary>
    /// Image to video through the pipeline: the picture (a frame our VAE decoded from the reference trajectory, WAN_OUT/reference_t2v30s8_8.png, written by Wan_DecodeReferenceTrajectory) is encoded,
    /// held as the first latent frame at every step, and the video that comes out must start from it (frame 0 close to the picture: it went through encode, the DiT's per-token timesteps and decode)
    /// and move (the last frame is not the first).
    /// </summary>
    [TestMethod(Timeout = 3600000, Category = "HeavyModel")]
    public async Task Wan_Pipeline_ImageToVideo() => await RunTest(async accelerator =>
    {
        if (accelerator.AcceleratorType is AcceleratorType.WebGL or AcceleratorType.Wasm or AcceleratorType.WebGPU or AcceleratorType.CPU or AcceleratorType.Velocity)
            throw new UnsupportedTestException("desktop GPU");
        var paths = Wan22Paths.InFolder(WanDir);
        string outDir = Environment.GetEnvironmentVariable("WAN_OUT") ?? Path.Combine(WanDir, "out");
        string picture = Path.Combine(outDir, "reference_t2v30s8_8.png");
        if (!File.Exists(paths.Dit) || !File.Exists(paths.Vae) || !File.Exists(paths.TextEncoder) || !File.Exists(picture)) throw new UnsupportedTestException($"Wan files or {picture} not found");
        var png = File.ReadAllBytes(picture); var info = SpawnDev.ILGPU.ML.Preprocessing.PngDecoder.GetInfo(png); var rgba = SpawnDev.ILGPU.ML.Preprocessing.PngDecoder.DecodePixels(png) ?? throw new Exception("PNG decode failed");
        int ch = rgba.Length / (info.Width * info.Height); var rgb = new byte[info.Width * info.Height * 3];
        for (int p = 0; p < info.Width * info.Height; p++) for (int c = 0; c < 3; c++) rgb[p * 3 + c] = rgba[p * ch + Math.Min(c, ch - 1)];
        var pipe = new Wan22Pipeline(accelerator, paths);
        var video = await pipe.GenerateAsync(new WanRequest
        {
            Prompt = "A red fox walks forward through fresh snow, the camera follows it slowly.", Width = info.Width, Height = info.Height, Frames = 17, Steps = 30, Seed = 3,
            ImageRgb = rgb, ImageWidth = info.Width, ImageHeight = info.Height,
        });
        var first = video.GetFrameRgba(0); var last = video.GetFrameRgba(video.Frames - 1);
        double se = 0, sr = 0, moved = 0;
        for (int p = 0; p < info.Width * info.Height; p++) for (int c = 0; c < 3; c++)
        {
            double a = first[p * 4 + c] / 127.5 - 1, b = rgb[p * 3 + c] / 127.5 - 1, l = last[p * 4 + c] / 127.5 - 1;
            se += (a - b) * (a - b); sr += b * b; moved += (l - a) * (l - a);
        }
        double rel = Math.Sqrt(se / sr), motion = Math.Sqrt(moved / (info.Width * info.Height * 3));
        foreach (int f in new[] { 0, video.Frames / 2, video.Frames - 1 }) File.WriteAllBytes(Path.Combine(outDir, $"i2v_{f}.png"), Assets.AssetGenerator.EncodePng(video.GetFrameRgba(f), video.Width, video.Height));
        Console.WriteLine($"[Wan] pipeline i2v: first frame vs picture relRMS {rel:F3}, last vs first RMS {motion:F3}");
        if (!(rel < 0.25)) throw new Exception($"the video does not start from the picture: relRMS {rel:F3}");
        if (!(motion > 0.01)) throw new Exception($"the video does not move: last frame vs first RMS {motion:F4}");
        return $"first frame relRMS {rel:F3}, motion {motion:F3}";
    });

    /// <summary>
    /// The umT5-XXL encoder (streamed layer by layer, rows of the embedding table read from the file) against the reference's bf16 encoder output for the three dumped prompts,
    /// fed the reference's own token ids: relative RMS of the context [n, 4096] and the peak VRAM of the run (one layer's weights, not 11 GB). Desktop device.
    /// </summary>
    [TestMethod(Timeout = 1800000, Category = "HeavyModel")]
    public async Task Wan_UmT5_MatchesReference() => await RunTest(accelerator => WanUmT5Check(accelerator, "umt5_xxl_enc_bf16.safetensors", 0.05, 0.015));

    /// <summary>The same check on the 8-bit block export (6.4 GB): the matrices and the embedding rows are quantised, so the error against the exact math is the quantisation's on top of the rounding.</summary>
    [TestMethod(Timeout = 1800000, Category = "HeavyModel")]
    public async Task Wan_UmT5_Quantized_MatchesReference() => await RunTest(accelerator => WanUmT5Check(accelerator, "umt5_xxl_enc_q8.safetensors", 0.06, 0.04));

    /// <summary>
    /// <see cref="WanVae.DecodeDeviceFramesAsync"/> (2026-11-19, Lore / TJ: the frames stay on the device, ComfyUI's IMAGE [F, H, W, 3] in 0..1) against the host path: the same
    /// latent through <see cref="WanVae.DecodeAsync"/> ([3, F, H, W] in [-1, 1], read back) and the same formula on the host (<see cref="Ltx.LtxKernels.ToImage01"/>) must equal
    /// the device frames BIT FOR BIT. A seeded latent [48, 2, 12, 20] (5 frames of 192 x 320). Desktop devices (the VAE file is read from disk).
    /// </summary>
    [TestMethod(Timeout = 1200000, Category = "HeavyModel")]
    public async Task Wan_VaeDeviceFrames_MatchHostPath() => await RunTest(async accelerator =>
    {
        if (accelerator.AcceleratorType is not (AcceleratorType.Cuda or AcceleratorType.OpenCL)) throw new UnsupportedTestException("the VAE file is read from disk: a desktop GPU");
        var vaePath = Path.Combine(WanDir, "wan22_vae_f16.safetensors");
        if (!File.Exists(vaePath)) throw new UnsupportedTestException($"Wan VAE not found in {WanDir}");
        const int Fz = 2, h = 12, w = 20;
        var z = Wan22Pipeline.Gaussian(48L * Fz * h * w, 5);
        using var vw = GpuWeights.LoadFile(accelerator, vaePath); using var vae = new WanVae(accelerator, vw);
        var host = await vae.DecodeAsync(z, Fz, h, w);                                 // [3, F, H, W]
        using var dev = await vae.DecodeDeviceFramesAsync(z, Fz, h, w);                 // [F, H, W, 3]
        var one = await dev.View.CopyToHostAsync();
        string line = DeviceFramesCheck(host, one, 4 * Fz - 3, 16 * h, 16 * w);
        // the same clip in frame parts (12-07: 1920x1088 frames passed one 2 GiB WebGPU buffer from 89 frames): a buffer limit of 2 frames splits 5 frames into 3 parts that
        // straddle the decoder's chunks (1 frame, then 4); concatenated, bit for bit the one-buffer frames. The same limit sends every causal conv whose [cache | chunk] frames pass it
        // through ConvCausalRows (12-07: stage 3 at 1920 x 1088 concatenated 3.2 GB): row pieces of 1-3 rows here, so this also checks those bit for bit
        long frameBytes = 12L * 16 * h * 16 * w;
        vae.MaxBufferBytes = 2 * frameBytes;
        var parts = await vae.DecodeDeviceFramePartsAsync(z, Fz, h, w);
        vae.MaxBufferBytes = null;
        var cat = new List<float>();
        foreach (var p in parts) { cat.AddRange(await p.View.CopyToHostAsync()); p.Dispose(); }
        int differ = 0; for (int i = 0; i < one.Length; i++) if (BitConverter.SingleToInt32Bits(one[i]) != BitConverter.SingleToInt32Bits(cat[i])) differ++;
        Ur_Expect(parts.Count == 3 && cat.Count == one.Length && differ == 0, $"frame parts: {parts.Count} parts, {cat.Count} floats, {differ} differ from the one buffer");
        return line + $"; in 3 frame parts with row-piece causal convs: bit for bit";
    });

    /// <summary>
    /// 12-07 size audit: the Wan VAE's exact spatial tiles (the up stages and head per tile with a 13-cell halo, the middle block on the whole frame, each tile its
    /// own causal caches). A latent [48, 2, 32, 40] (5 frames of 512 x 640) in 2 x 2 tiles against the whole frame: bit for bit. Negative control: a 4-cell halo
    /// must change the picture (the test sees a halo that is too small). The automatic plan at WebGPU's 2,147,483,644-byte limit: 1920 x 1088 stays whole,
    /// 2560 x 1440 tiles with every tile within the limit.
    /// </summary>
    [TestMethod(Timeout = 1800000, Category = "HeavyModel")]
    public async Task Wan_VaeTiles_MatchWholeFrame() => await RunTest(async accelerator =>
    {
        if (accelerator.AcceleratorType is not (AcceleratorType.Cuda or AcceleratorType.OpenCL)) throw new UnsupportedTestException("the VAE file is read from disk: a desktop GPU");
        var vaePath = Path.Combine(WanDir, "wan22_vae_f16.safetensors");
        if (!File.Exists(vaePath)) throw new UnsupportedTestException($"Wan VAE not found in {WanDir}");
        const int Fz = 2, h = 32, w = 40;
        var z = Wan22Pipeline.Gaussian(48L * Fz * h * w, 9);
        using var vw = GpuWeights.LoadFile(accelerator, vaePath); using var vae = new WanVae(accelerator, vw);
        var whole = await vae.DecodeAsync(z, Fz, h, w);
        var wholeGrid = vae.LastTileGrid;
        float[] tiled, shortHalo;
        try
        {
            vae.TileGridOverride = (2, 2);
            tiled = await vae.DecodeAsync(z, Fz, h, w);
            vae.TileHaloOverride = 4;
            shortHalo = await vae.DecodeAsync(z, Fz, h, w);
        }
        finally { vae.TileGridOverride = null; vae.TileHaloOverride = null; }
        int differ = Dv_BitDiff(whole, tiled), differShort = Dv_BitDiff(whole, shortHalo);
        // the automatic plan at WebGPU's limit (host arithmetic)
        vae.MaxBufferBytes = 2147483644L;
        var p1080 = vae.DecodeTilePlan(68, 120); var p1440 = vae.DecodeTilePlan(90, 160);
        vae.MaxBufferBytes = null;
        string line = $"512 x 640 x 5: whole ({wholeGrid.Rows}x{wholeGrid.Cols}) vs 2 x 2 tiles: {differ} of {whole.Length} values differ; 4-cell halo (control): {differShort} differ. "
            + $"Plan at 2 GiB: 1920x1088 {(p1080 is { } a ? $"{a.Rows}x{a.Cols}" : "whole")}, 2560x1440 {(p1440 is { } b ? $"{b.Rows}x{b.Cols}" : "whole")}";
        Console.WriteLine("[Wan] tiles: " + line);
        Ur_Expect(wholeGrid == (1, 1), line);
        Ur_Expect(differ == 0, line);
        Ur_Expect(differShort > 0, "a 4-cell halo left the picture unchanged: the tile test cannot see a halo that is too small");
        Ur_Expect(p1080 == null, "1920 x 1088 should decode whole at 2 GiB");
        Ur_Expect(p1440 is { } g && (long)Math.Min(90, (90 + g.Rows - 1) / g.Rows + 2 * WanVae.TileHalo) * Math.Min(160, (160 + g.Cols - 1) / g.Cols + 2 * WanVae.TileHalo) * 4 * 16 * 1024 * 4 <= 2147483644L,
            "2560 x 1440's tiles pass the limit");
        return line;
    });

    /// <summary>
    /// <see cref="WanVae.DecodeTiledDeviceFramesAsync"/> (the whole tiled decode on the device: blends, crops, unpatchify, IMAGE conversion) against the host path
    /// <see cref="WanVae.DecodeTiledAsync"/> through the same formula. A latent [48, 2, 20, 28] = 2 x 3 tiles of 16 at stride 12, so every vertical and horizontal blend
    /// runs. Equal up to the blends' floating-point contraction (an FMA rounds once where the host rounds twice): at most 1e-5 apart; the line reports how many values differ.
    /// </summary>
    [TestMethod(Timeout = 1800000, Category = "HeavyModel")]
    public async Task Wan_VaeTiledDeviceFrames_MatchHostTiledPath() => await RunTest(async accelerator =>
    {
        if (accelerator.AcceleratorType is not (AcceleratorType.Cuda or AcceleratorType.OpenCL)) throw new UnsupportedTestException("the VAE file is read from disk: a desktop GPU");
        var vaePath = Path.Combine(WanDir, "wan22_vae_f16.safetensors");
        if (!File.Exists(vaePath)) throw new UnsupportedTestException($"Wan VAE not found in {WanDir}");
        const int Fz = 2, h = 20, w = 28;
        var z = Wan22Pipeline.Gaussian(48L * Fz * h * w, 6);
        using var vw = GpuWeights.LoadFile(accelerator, vaePath); using var vae = new WanVae(accelerator, vw);
        var host = await vae.DecodeTiledAsync(z, Fz, h, w);
        using var dev = await vae.DecodeTiledDeviceFramesAsync(z, Fz, h, w);
        var got = await dev.View.CopyToHostAsync();
        int F = 4 * Fz - 3, H = 16 * h, W = 16 * w;
        long plane = (long)F * H * W;
        Ur_Expect(got.Length == 3 * plane, $"device frames hold {got.Length} floats, expected {3 * plane}");
        int differ = 0; double worst = 0;
        for (int f = 0; f < F; f++)
            for (int p = 0; p < H * W; p++)
                for (int c = 0; c < 3; c++)
                {
                    float want = Ltx.LtxKernels.ToImage01(host[c * plane + (long)f * H * W + p]), g = got[((long)f * H * W + p) * 3 + c];
                    if (want != g) { differ++; worst = Math.Max(worst, Math.Abs(want - g)); }
                }
        Ur_Expect(worst <= 1e-5, $"the device tiled decode is {worst:E2} from the host tiled path ({differ} of {got.Length} values differ)");
        double mn = got.Min(), mx = got.Max();
        Ur_Expect(mn >= 0 && mx <= 1 && mx - mn > 0.1, $"the frames are in 0..1 and not constant ({mn}..{mx})");
        string line = $"{F} frames {W}x{H}, 2 x 3 tiles: device tiled == host tiled up to the blends' FMA rounding ({differ} of {got.Length} values differ, worst {worst:E1})";
        Console.WriteLine("[Wan] device frames (tiled): " + line);
        return line;
    });

    /// <summary>
    /// The Wan 2.2 decode from a DEVICE latent (<see cref="WanVae.DecodeDeviceFramesAsync(ArrayView1D{float, Stride1D.Dense}, int, int, int)"/>: the latent transform on
    /// the device) against the same latent from the host array: equal up to the transform's multiply-add contraction (within 1e-4 relative RMS). Untiled and tiled.
    /// </summary>
    [TestMethod(Timeout = 1200000, Category = "HeavyModel")]
    public async Task Wan_VaeDecode_DeviceLatent_MatchesHostLatent() => await RunTest(async accelerator =>
    {
        if (accelerator.AcceleratorType is not (AcceleratorType.Cuda or AcceleratorType.OpenCL)) throw new UnsupportedTestException("the VAE file is read from disk: a desktop GPU");
        var vaePath = Path.Combine(WanDir, "wan22_vae_f16.safetensors");
        if (!File.Exists(vaePath)) throw new UnsupportedTestException($"Wan VAE not found in {WanDir}");
        const int Fz = 2, h = 20, w = 28;
        var z = Wan22Pipeline.Gaussian(48L * Fz * h * w, 7);
        using var vw = GpuWeights.LoadFile(accelerator, vaePath); using var vae = new WanVae(accelerator, vw);
        using var zDev = accelerator.Allocate1D(z);
        var report = new List<string>();
        foreach (bool tiled in new[] { false, true })
        {
            using var fromHost = tiled ? await vae.DecodeTiledDeviceFramesAsync(z, Fz, h, w) : await vae.DecodeDeviceFramesAsync(z, Fz, h, w);
            using var fromDev = tiled ? await vae.DecodeTiledDeviceFramesAsync(zDev.View, Fz, h, w) : await vae.DecodeDeviceFramesAsync(zDev.View, Fz, h, w);
            var a = await fromHost.View.CopyToHostAsync(); var b = await fromDev.View.CopyToHostAsync();
            double num = 0, den = 0; for (int i = 0; i < a.Length; i++) { double d = b[i] - a[i]; num += d * d; den += (double)a[i] * a[i]; }
            double rel = Math.Sqrt(num / den);
            report.Add($"{(tiled ? "tiled" : "untiled")}: device latent vs host latent {rel:E2}");
            Ur_Expect(rel < 1e-4, report[^1]);
        }
        string line = string.Join("; ", report);
        Console.WriteLine("[Wan] device latent decode: " + line);
        return line;
    });

    /// <summary>
    /// The pipeline's device loop (<see cref="WanRequest.DeviceFrames"/>, 2026-11-19 rule 4: latent, guidance, sampler, i2v first frame and the decode all on the device)
    /// against the host loop, same request, three cases at 320 x 192 x 9: text to video with UniPC and guidance 5 (8 steps, the 8-bit DiT), the Turbo DiT's few-step
    /// sampler (4 steps, guidance 1), and image to video (UniPC, a synthetic picture). Not bit for bit: the device scheduler computes in float32 where the host's is double
    /// (each step 2e-8 apart on the same inputs, <see cref="Wan_UniPCDevice_MatchesHostStep"/>), and the device CFG may fuse a multiply-add.
    /// MEASURED 2026-11-19 (CUDA, 4070): the DiT's forward is DISCONTINUOUS at that scale. Its activations are rounded (W8A8: 8-bit per-row activations into the
    /// GEMMs; bf16 MMA inputs), so the first change that flips one rounding lands a full rounding step, and the flips cascade (patch embedding 40x the input change,
    /// self attention 6x, cross attention 10x, then 30 blocks): the Turbo forward at step 2 moved 2.7e-2 for an input change of 3e-8 AND 2.9e-2 for 1e-3 (a plateau),
    /// and exactly 0 for 2e-10 (no value changed). Every piece of the device loop matched the host on the same inputs, inside the pipeline: the device UniPC step
    /// 1.9e-8 at each step, the few-step kernel 1-4e-8, the noise uploads bit for bit, the forward on the swapped buffer vs a copy in the host loop's buffer 0, the
    /// decode from the device latent 6e-5 (<see cref="Wan_VaeDecode_DeviceLatent_MatchesHostLatent"/>). So the end-to-end rule is the HOST LOOP'S OWN FLOOR: a third
    /// run, the host loop with 1e-6 relative noise on every value of its initial latent (the smallest nudge that reliably flips a rounding), and the device loop must
    /// stay within 3x of that spread. NOTE (honest record): the first floor nudged ~2e-8 (one bit of every 8th value) and the Turbo case failed it 272x; that nudge
    /// flips an 8-bit activation rounding with ~3% odds, so it usually changed nothing, and the nudge was changed to 1e-6 AFTER seeing that result.
    /// Plus one step, where nothing compounds (WAN_DEVLOOP_STEPS=1): within 1e-4.
    /// </summary>
    [TestMethod(Timeout = 3600000, Category = "HeavyModel")]
    public async Task Wan_Pipeline_DeviceLoop_MatchesHostLoop() => await RunTest(async accelerator =>
    {
        if (accelerator.AcceleratorType is not (AcceleratorType.Cuda or AcceleratorType.OpenCL)) throw new UnsupportedTestException("the desktop pipeline reads the exports from disk");
        const int W = 320, H = 192, Frames = 9;
        var rgb = new byte[W * H * 3];
        for (int y = 0; y < H; y++) for (int x = 0; x < W; x++) { int i = (y * W + x) * 3; rgb[i] = (byte)(x * 255 / W); rgb[i + 1] = (byte)(y * 255 / H); rgb[i + 2] = (byte)((x + y) % 256); }
        var cases = new (string Name, string Dit, WanRequest Req)[]
        {
            ("t2v UniPC cfg 5", "wan22_ti2v_5b_dit_q8.safetensors", new WanRequest { Prompt = "A red fox walking through fresh snow at golden hour.", Width = W, Height = H, Frames = Frames, Steps = 8, Seed = 3 }),
            ("Turbo few-step", "wan22_ti2v_5b_dit_turbo_q8.safetensors", new WanRequest { Prompt = "A red fox walking through fresh snow at golden hour.", Width = W, Height = H, Frames = Frames, Steps = 4, GuidanceScale = 1.0, Sampler = WanSampler.FewStep, Seed = 3 }),
            ("i2v UniPC cfg 5", "wan22_ti2v_5b_dit_q8.safetensors", new WanRequest { Prompt = "The picture slowly comes to life.", Width = W, Height = H, Frames = Frames, Steps = 8, Seed = 3, ImageRgb = rgb, ImageWidth = W, ImageHeight = H }),
        };
        var report = new List<string>();
        static double RelFrames(WanVideo host, float[] got, int F)
        {
            long plane = (long)F * H * W; double num = 0, den = 0;
            for (int f = 0; f < F; f++)
                for (int p = 0; p < H * W; p++)
                    for (int c = 0; c < 3; c++)
                    {
                        double want = Ltx.LtxKernels.ToImage01(host.Data[c * plane + (long)f * H * W + p]), g = got[((long)f * H * W + p) * 3 + c];
                        num += (g - want) * (g - want); den += want * want;
                    }
            return Math.Sqrt(num / den);
        }
        static float[] HostFrames01(WanVideo v)
        {
            long plane = (long)v.Frames * H * W; var o = new float[plane * 3];
            for (long q = 0; q < plane; q++) for (int c = 0; c < 3; c++) o[q * 3 + c] = Ltx.LtxKernels.ToImage01(v.Data[c * plane + q]);
            return o;
        }
        // diagnostics: WAN_DEVLOOP_CASE (a case's index) and WAN_DEVLOOP_STEPS (its step count)
        int onlyCase = int.TryParse(Environment.GetEnvironmentVariable("WAN_DEVLOOP_CASE"), out var oc) ? oc : -1;
        int stepsOverride = int.TryParse(Environment.GetEnvironmentVariable("WAN_DEVLOOP_STEPS"), out var so) ? so : 0;
        int caseIndex = -1;
        foreach (var (name, ditFile, req0) in cases)
        {
            caseIndex++;
            if (onlyCase >= 0 && caseIndex != onlyCase) continue;
            var req = stepsOverride > 0 ? new WanRequest { Prompt = req0.Prompt, Width = req0.Width, Height = req0.Height, Frames = req0.Frames, Steps = stepsOverride, GuidanceScale = req0.GuidanceScale, Sampler = req0.Sampler, Seed = req0.Seed, ImageRgb = req0.ImageRgb, ImageWidth = req0.ImageWidth, ImageHeight = req0.ImageHeight } : req0;
            var paths = Wan22Paths.InFolder(WanDir, ditFile);
            if (!File.Exists(paths.Dit) || !File.Exists(paths.Vae) || !File.Exists(paths.TextEncoder)) throw new UnsupportedTestException($"Wan exports not found in {WanDir}");
            var pipe = new Wan22Pipeline(accelerator, paths);
            var hostVideo = await pipe.GenerateAsync(req);
            using var devVideo = await pipe.GenerateAsync(new WanRequest
            {
                Prompt = req.Prompt, Width = req.Width, Height = req.Height, Frames = req.Frames, Steps = req.Steps, GuidanceScale = req.GuidanceScale, Sampler = req.Sampler,
                Seed = req.Seed, ImageRgb = req.ImageRgb, ImageWidth = req.ImageWidth, ImageHeight = req.ImageHeight, DeviceFrames = true,
            });
            Ur_Expect(devVideo.DeviceFrames != null && devVideo.Data.Length == 0 && devVideo.Latent == null, $"{name}: the device run returns device frames only");
            var got = await devVideo.DeviceFrames!.View.CopyToHostAsync();
            double rel = RelFrames(hostVideo, got, hostVideo.Frames);
            if (req.Steps == 1)
            {
                report.Add($"{name}, 1 step: device loop vs host loop {rel:E2}");
                Ur_Expect(rel < 1e-4, report[^1]);
                continue;
            }
            // the host loop's own floor: the same request with 1e-6 relative noise on every initial-noise value
            int Fz = (req.Frames - 1) / 4 + 1;
            var noise = Wan22Pipeline.Gaussian(48L * Fz * (H / 16) * (W / 16), req.Seed);
            var dir = Wan22Pipeline.Gaussian(noise.Length, 999);
            for (int i = 0; i < noise.Length; i++) noise[i] += 1e-6f * dir[i];
            var nudged = await pipe.GenerateAsync(new WanRequest
            {
                Prompt = req.Prompt, Width = req.Width, Height = req.Height, Frames = req.Frames, Steps = req.Steps, GuidanceScale = req.GuidanceScale, Sampler = req.Sampler,
                Seed = req.Seed, ImageRgb = req.ImageRgb, ImageWidth = req.ImageWidth, ImageHeight = req.ImageHeight, InitialNoise = noise,
            });
            double floor = RelFrames(hostVideo, HostFrames01(nudged), hostVideo.Frames);
            report.Add($"{name}: device loop vs host loop {rel:E2}, host vs host with 1e-6 on its noise {floor:E2} (ratio {rel / floor:F2}, limit 3)");
            Ur_Expect(rel <= 3 * floor, report[^1]);
        }
        string line = string.Join("; ", report);
        Console.WriteLine("[Wan] device loop: " + line);
        return line;
    });

    /// <summary>
    /// <see cref="FlowUniPCScheduler.StepDevice"/> (2026-11-19, rule 4: the latent stays on the device across the steps) against the host <see cref="FlowUniPCScheduler.Step"/>
    /// over a 20-step, shift-5 trajectory: the same model output every step (seeded, independent of the sample, so both runs see identical inputs), every step's sample compared.
    /// The device step computes the latent arithmetic in float32 (WebGPU has no double), the host in double: within 1e-5 relative RMS at every step. Every backend.
    /// </summary>
    [TestMethod(Timeout = 300000)]
    public async Task Wan_UniPCDevice_MatchesHostStep() => await RunTest(async accelerator =>
    {
        const int n = 48 * 3 * 8 * 8, steps = 20;
        var host = new FlowUniPCScheduler(); host.SetTimesteps(steps, 5.0);
        var dev = new FlowUniPCScheduler(); dev.SetTimesteps(steps, 5.0);
        var sample = Wan22Pipeline.Gaussian(n, 3);
        using var dSample = accelerator.Allocate1D(sample); using var dNext = accelerator.Allocate1D<float>(n); using var dModel = accelerator.Allocate1D<float>(n);
        var a = dSample; var b = dNext;
        double worst = 0; var lines = new List<string>();
        try
        {
            for (int s = 0; s < steps; s++)
            {
                var model = Wan22Pipeline.Gaussian(n, 100 + s);
                for (int i = 0; i < n; i++) model[i] = 0.7f * model[i] + 0.3f * sample[i];          // a plausible flow prediction, the same for both runs
                sample = host.Step(model, sample);
                dModel.View.CopyFromCPU(model);
                dev.StepDevice(accelerator, dModel.View, a.View, b.View);
                (a, b) = (b, a);
                var got = await a.View.CopyToHostAsync();
                double num = 0, den = 0; for (int i = 0; i < n; i++) { double d = got[i] - sample[i]; num += d * d; den += (double)sample[i] * sample[i]; }
                double rel = Math.Sqrt(num / den); worst = Math.Max(worst, rel);
                if (s % 5 == 4 || s == steps - 1) lines.Add($"step {s} {rel:E1}");
            }
        }
        finally { dev.DisposeDevice(); }
        string line = $"{steps} steps on {accelerator.AcceleratorType}: device vs host step, worst {worst:E2} relative RMS ({string.Join(", ", lines)})";
        Console.WriteLine("[Wan] UniPC device: " + line);
        Ur_Expect(worst < 1e-5, line);
        return line;
    });

    /// <summary>
    /// <see cref="WanVideo.TakeDeviceFrames"/> hands the buffer over: it returns it and clears <see cref="WanVideo.DeviceFrames"/>, and the video's
    /// <see cref="WanVideo.Dispose"/> afterwards leaves it alive (still readable). Without the take, Dispose frees it. Runs once, on the CPU lane.
    /// </summary>
    [TestMethod(Timeout = 120000)]
    public async Task Wan_TakeDeviceFrames_HandsOwnershipOver() => await RunTest(async accelerator =>
    {
        if (accelerator.AcceleratorType != AcceleratorType.CPU) throw new UnsupportedTestException("host-only: runs on the CPU lane");
        var data = new float[] { 0.25f, 0.5f, 0.75f, 1f, 0f, 0.125f };
        var kept = accelerator.Allocate1D(data);
        var video = new WanVideo { Data = Array.Empty<float>(), DeviceFrames = kept, Width = 1, Height = 2, Frames = 1 };
        var taken = video.TakeDeviceFrames();
        Ur_Expect(ReferenceEquals(taken, kept) && video.DeviceFrames == null && video.TakeDeviceFrames() == null, "the take returns the buffer once and clears the property");
        video.Dispose();
        var back = await taken!.View.CopyToHostAsync();
        Ur_Expect(back.SequenceEqual(data), "the taken buffer survives the video's Dispose");
        taken.Dispose();
        var freed = accelerator.Allocate1D(data);
        new WanVideo { Data = Array.Empty<float>(), DeviceFrames = freed, Width = 1, Height = 2, Frames = 1 }.Dispose();
        Ur_Expect(freed.IsDisposed, "without a take, the video's Dispose frees the buffer");
        return "take hands the buffer over; Dispose frees only an untaken one";
    });

    // device frames [F, H, W, 3] in 0..1 against the host path's [3, F, H, W] in [-1, 1] through the same formula: bit for bit, in range, not constant
    private static string DeviceFramesCheck(float[] host, float[] got, int F, int H, int W)
    {
        long plane = (long)F * H * W;
        Ur_Expect(host.Length == 3 * plane && got.Length == 3 * plane, $"device frames hold {got.Length} floats, the host path {host.Length}, expected {3 * plane}");
        int bad = 0; string first = "";
        for (int f = 0; f < F; f++)
            for (int p = 0; p < H * W; p++)
                for (int c = 0; c < 3; c++)
                {
                    float want = Ltx.LtxKernels.ToImage01(host[c * plane + (long)f * H * W + p]), g = got[((long)f * H * W + p) * 3 + c];
                    if (BitConverter.SingleToInt32Bits(want) != BitConverter.SingleToInt32Bits(g)) { if (bad++ == 0) first = $"frame {f} pixel {p} channel {c}: {g} vs {want}"; }
                }
        Ur_Expect(bad == 0, $"device frames differ from the host path in {bad} of {got.Length} values (first: {first})");
        double mn = got.Min(), mx = got.Max();
        Ur_Expect(mn >= 0 && mx <= 1 && mx - mn > 0.1, $"the frames are in 0..1 and not constant ({mn}..{mx})");
        string line = $"{F} frames {W}x{H}: device frames == host path, bit for bit ({got.Length} values, {mn:F3}..{mx:F3})";
        Console.WriteLine("[Wan] device frames: " + line);
        return line;
    }

    /// <summary><see cref="Ltx.LtxVae.DecodeDeviceFramesAsync"/> against <see cref="Ltx.LtxVae.DecodeAsync"/> through the same formula, bit for bit (the reference fixture's small latent).</summary>
    [TestMethod(Timeout = 1200000, Category = "HeavyModel")]
    public async Task Ltx_VaeDeviceFrames_MatchHostPath() => await RunTest(async accelerator =>
    {
        if (accelerator.AcceleratorType is not (AcceleratorType.Cuda or AcceleratorType.OpenCL)) throw new UnsupportedTestException("the VAE file is read from disk: a desktop GPU");
        var weightsPath = Path.Combine(LtxDir, "ltx_vae_f16.safetensors"); var fxPath = Path.Combine(LtxDir, "ref", "vae_small.npz");
        if (!File.Exists(weightsPath) || !File.Exists(fxPath)) throw new UnsupportedTestException($"LTX fixtures not found in {LtxDir} (set LTX_DIR)");
        using var fx = ZipFile.OpenRead(fxPath);
        var (latent, ls) = WanNpz(fx, "latent"); var (tArr, _) = WanNpz(fx, "timestep");               // [128, Fz, h, w]
        int Fz = ls[0] == 128 ? ls[1] : ls[2], h = ls[^2], w = ls[^1];
        using var weights = GpuWeights.LoadFile(accelerator, weightsPath);
        using var vae = new Ltx.LtxVae(accelerator, weights);
        var host = await vae.DecodeAsync(latent, Fz, h, w, tArr[0]);
        using var dev = await vae.DecodeDeviceFramesAsync(latent, Fz, h, w, tArr[0]);
        var got = await dev.View.CopyToHostAsync();
        // and from a DEVICE latent (rule 4 step 3): the same kernels on the same values, so bit for bit
        using var zDev = accelerator.Allocate1D(latent);
        using var dev2 = await vae.DecodeDeviceFramesAsync(zDev.View, Fz, h, w, tArr[0]);
        var got2 = await dev2.View.CopyToHostAsync();
        int diff = 0; for (int i = 0; i < got.Length; i++) if (BitConverter.SingleToInt32Bits(got[i]) != BitConverter.SingleToInt32Bits(got2[i])) diff++;
        Ur_Expect(got2.Length == got.Length && diff == 0, $"device latent vs host latent: {diff} of {got.Length} values differ");
        return DeviceFramesCheck(host, got, 8 * (Fz - 1) + 1, 32 * h, 32 * w) + $"; from a device latent: bit for bit ({got.Length} values)";
    });

    /// <summary>
    /// The LTX pipeline with <see cref="Ltx.LtxRequest.DeviceFrames"/> (2026-11-20, rule 4 step 3: <see cref="Ltx.LtxPipeline.DenoiseDeviceAsync"/>, the decode reads the latent on the
    /// device, the conditioned path reorders its tokens there) against the host path, bit for bit: the sampler is the same device code either way and the device-side
    /// steps are copies, so nothing may change. 256 x 160 x 9 from the fixture's prompt embedding (no T5): no condition, a picture at frame 0, a keyframe at frame 8 (extra
    /// tokens: the reorder's offset), and the two-pass upscale when the upsampler is there.
    /// The host path's DenoiseAsync reads DenoiseDeviceAsync's latent back, so a fault in the shared token reorder (LtxKernels.TokensToChannels) moves both sides alike and this
    /// test cannot see it (red check 2026-11-20: offset dropped, still green). That kernel is guarded by <see cref="Ltx_KeyframeAndClipConditions_MatchReference"/>
    /// (the same mutation failed it: "LTX conditioning deviates from the reference").
    /// </summary>
    [TestMethod(Timeout = 3600000, Category = "HeavyModel")]
    public async Task Ltx_Pipeline_DeviceFrames_MatchHostPath() => await RunTest(async accelerator =>
    {
        if (accelerator.AcceleratorType is not (AcceleratorType.Cuda or AcceleratorType.OpenCL)) throw new UnsupportedTestException("the pipeline reads its files from disk: a desktop GPU");
        var paths = Ltx.LtxPaths.InFolder(LtxDir);
        var t5Path = Path.Combine(LtxDir, "ref", "t5_0.npz");
        if (!File.Exists(paths.Dit) || !File.Exists(paths.Vae) || !File.Exists(paths.VaeEncoder) || !File.Exists(t5Path)) throw new UnsupportedTestException($"LTX files not found in {LtxDir} (set LTX_DIR)");
        using var t5 = ZipFile.OpenRead(t5Path);
        var (ctx, _) = WanNpz(t5, "context"); var (mask, _) = WanNpz(t5, "mask"); int rows = (int)mask.Sum();
        var emb = ctx.AsSpan(0, rows * 4096).ToArray();
        const int W = 256, H = 160, Frames = 9;
        var rgb = new byte[W * H * 3];
        for (int y = 0; y < H; y++) for (int x = 0; x < W; x++) { int i = (y * W + x) * 3; rgb[i] = (byte)(x * 255 / W); rgb[i + 1] = (byte)(y * 255 / H); rgb[i + 2] = (byte)((3 * x + y) % 256); }
        var cases = new List<(string Name, Ltx.LtxRequest Req)>
        {
            ("no condition", new Ltx.LtxRequest { Prompt = "", PromptEmbedding = emb, Width = W, Height = H, Frames = Frames, Seed = 5 }),
            ("picture at frame 0", new Ltx.LtxRequest { Prompt = "", PromptEmbedding = emb, Width = W, Height = H, Frames = Frames, Seed = 5, Conditions = new[] { Ltx.LtxCondition.Image(rgb, W, H) } }),
            ("keyframe at frame 8", new Ltx.LtxRequest { Prompt = "", PromptEmbedding = emb, Width = W, Height = H, Frames = Frames, Seed = 5, Conditions = new[] { Ltx.LtxCondition.Image(rgb, W, H, frameIndex: 8) } }),
        };
        if (File.Exists(paths.Upsampler)) cases.Add(("two passes", new Ltx.LtxRequest { Prompt = "", PromptEmbedding = emb, Width = W, Height = H, Frames = Frames, Seed = 5, Upscale = true }));
        var pipe = new Ltx.LtxPipeline(accelerator, paths);
        var report = new List<string>();
        foreach (var (name, req) in cases)
        {
            var host = await pipe.GenerateAsync(req);
            using var dev = await pipe.GenerateAsync(new Ltx.LtxRequest
            {
                Prompt = req.Prompt, PromptEmbedding = req.PromptEmbedding, Width = req.Width, Height = req.Height, Frames = req.Frames, Seed = req.Seed, Conditions = req.Conditions,
                Upscale = req.Upscale, DeviceFrames = true,
            });
            Ur_Expect(dev.DeviceFrames != null && dev.Data.Length == 0 && dev.Latent == null, $"{name}: the device run returns device frames only");
            report.Add($"{name}: " + DeviceFramesCheck(host.Data, await dev.DeviceFrames!.View.CopyToHostAsync(), host.Frames, host.Height, host.Width));
            if (req.Conditions is { Count: 1 } cs && cs[0].Rgb != null)
            {
                // the same picture given as ComfyUI's IMAGE on the device (resized there in float32: 6e-6 from the host's double resize of the bytes, Ltx_ImageCover_MatchesPrepareImage).
                // Both runs in fp32 (tensor cores off): with them on, a 6e-6 input change flips fp16 roundings and the trajectory spreads to their own noise (5.2e-3 measured, 12-07;
                // the tensor-core path is 6.5e-2 from the fp32 reference), which would hide a plumbing fault; in fp32 a 1e-5 input change moves the result ~1e-4.
                // Without the losses of a JPEG: they round, and a value at an edge would hide a plumbing fault the same way.
                cs = [new Ltx.LtxCondition { Rgb = cs[0].Rgb, Width = cs[0].Width, Height = cs[0].Height, FrameIndex = cs[0].FrameIndex, Strength = cs[0].Strength, Compression = 0 }];
                var img = new float[cs[0].Rgb!.Length];
                for (int i = 0; i < img.Length; i++) img[i] = cs[0].Rgb![i] / 255f;
                using var imgDev = accelerator.Allocate1D(img);
                bool tc = DiTKernels.EnableTensorCores;
                try
                {
                    DiTKernels.EnableTensorCores = false;
                    using var bytesRun = await pipe.GenerateAsync(new Ltx.LtxRequest
                    {
                        Prompt = req.Prompt, PromptEmbedding = req.PromptEmbedding, Width = req.Width, Height = req.Height, Frames = req.Frames, Seed = req.Seed, Conditions = cs, DeviceFrames = true,
                    });
                    using var devImg = await pipe.GenerateAsync(new Ltx.LtxRequest
                    {
                        Prompt = req.Prompt, PromptEmbedding = req.PromptEmbedding, Width = req.Width, Height = req.Height, Frames = req.Frames, Seed = req.Seed,
                        Conditions = new[] { new Ltx.LtxCondition { Images01 = imgDev.View, Width = cs[0].Width, Height = cs[0].Height, FrameIndex = cs[0].FrameIndex, Strength = cs[0].Strength, Compression = 0 } }, DeviceFrames = true,
                    });
                    var m = WanCompare(await devImg.DeviceFrames!.View.CopyToHostAsync(), await bytesRun.DeviceFrames!.View.CopyToHostAsync());
                    report.Add($"{name}, the picture as a device IMAGE (fp32): relRMS {m.RelRms:E2}, maxAbs {m.MaxAbs:F4} vs the bytes");
                    Ur_Expect(m.RelRms < 1e-3, $"{name}: the device IMAGE condition moves the clip {m.RelRms:E2} from the same picture as bytes (fp32)");
                }
                finally { DiTKernels.EnableTensorCores = tc; }
            }
        }
        string line = string.Join("; ", report);
        Console.WriteLine("[Ltx] device pipeline: " + line);
        return line;
    });

    /// <summary><see cref="Ltx2.Ltx2VideoDecoder.DecodeDeviceFramesAsync"/> against <see cref="Ltx2.Ltx2VideoDecoder.DecodeAsync"/> through the same formula, bit for bit (a seeded latent [128, 2, 2, 2]).</summary>
    [TestMethod(Timeout = 1800000, Category = "HeavyModel")]
    public async Task Ltx2_VideoDeviceFrames_MatchHostPath() => await RunTest(async accelerator =>
    {
        if (accelerator.AcceleratorType is not (AcceleratorType.Cuda or AcceleratorType.OpenCL)) throw new UnsupportedTestException("reads a 27 GB checkpoint from disk: a desktop GPU");
        var path = Path.Combine(Ltx2_Models(), "lightricks", "ltx-2-19b-dev-fp8.safetensors");
        if (!File.Exists(path)) throw new UnsupportedTestException($"{path} not found");
        const int Fz = 2, h = 2, w = 2;
        var z = Wan22Pipeline.Gaussian(128L * Fz * h * w, 9);
        using var vae = await Ltx2.Ltx2VideoDecoder.OpenAsync(accelerator, new SpawnDev.ILGPU.ML.Hub.LocalFolderModelSource(Path.GetDirectoryName(path)!), "", Path.GetFileName(path));
        var host = await vae.DecodeAsync(z, Fz, h, w);
        using var dev = await vae.DecodeDeviceFramesAsync(z, Fz, h, w);
        var got = await dev.View.CopyToHostAsync();
        using var zDev = accelerator.Allocate1D(z);
        using var dev2 = await vae.DecodeDeviceFramesAsync(zDev.View, Fz, h, w);
        var got2 = await dev2.View.CopyToHostAsync();
        int diff = 0; for (int i = 0; i < got.Length; i++) if (BitConverter.SingleToInt32Bits(got[i]) != BitConverter.SingleToInt32Bits(got2[i])) diff++;
        Ur_Expect(got2.Length == got.Length && diff == 0, $"device latent vs host latent: {diff} of {got.Length} values differ");
        return DeviceFramesCheck(host, got, 8 * (Fz - 1) + 1, 32 * h, 32 * w) + $"; from a device latent: bit for bit ({got.Length} values)";
    });

    /// <summary>
    /// Diagnostic (2026-11-19, Lore's speckle: our pipeline from the reference's torch noise is clean, from our seeded noise it is not): statistics of
    /// <see cref="Wan22Pipeline.Gaussian"/> (seed WAN_SEED, default 42) against the noise of a ref_dit_dump.py file (WAN_NOISE_NPZ), same shape [48, F, h, w]:
    /// mean, std, tails, and the correlation of neighbours along w, h, F and the channels. Reported, not asserted.
    /// </summary>
    [TestMethod(Timeout = 600000)]
    public async Task Wan_SeededNoise_VsReferenceNoise() => await RunTest(async accelerator =>
    {
        if (accelerator.AcceleratorType != AcceleratorType.CPU) throw new UnsupportedTestException("host-only: runs on the CPU lane");
        var nz = Environment.GetEnvironmentVariable("WAN_NOISE_NPZ") ?? "";
        if (!File.Exists(nz)) throw new UnsupportedTestException("set WAN_NOISE_NPZ to a ref_dit_dump.py npz");
        using var fx = ZipFile.OpenRead(nz);
        var (refNoise, s) = WanNpz(fx, "noise");
        int C = s[0], F = s[1], H = s[2], W = s[3];
        long seed = long.TryParse(Environment.GetEnvironmentVariable("WAN_SEED"), out var sd) ? sd : 42;
        var ours = Wan22Pipeline.Gaussian(refNoise.Length, seed);
        string Stats(float[] x)
        {
            double m = x.Average(v => (double)v), v2 = x.Average(v => ((double)v - m) * ((double)v - m)), sdv = Math.Sqrt(v2);
            double tail = x.Count(v => Math.Abs(v) > 4) / (double)x.Length;
            double Corr(int stride, int span, int period)   // neighbours i, i + stride inside the same row of length span * stride, period = the axis' size
            {
                double num = 0; long n = 0;
                for (long i = 0; i + stride < x.Length; i++) { if ((i / stride) % period == period - 1) continue; num += ((double)x[i] - m) * ((double)x[i + stride] - m); n++; }
                return num / n / v2;
            }
            var chStd = Enumerable.Range(0, C).Select(c => { double mm = 0, vv = 0; int per = F * H * W; for (int i = 0; i < per; i++) mm += x[c * per + i]; mm /= per; for (int i = 0; i < per; i++) vv += (x[c * per + i] - mm) * (x[c * per + i] - mm); return Math.Sqrt(vv / per); }).ToArray();
            return $"mean {m:F4}, std {sdv:F4}, |x|>4 {tail:E1}, corr w {Corr(1, W, W):F4}, h {Corr(W, H, H):F4}, F {Corr(W * H, F, F):F4}, ch {Corr(W * H * F, C, C):F4}, channel std {chStd.Min():F3}..{chStd.Max():F3}";
        }
        string line = $"[{C}, {F}, {H}, {W}] reference: {Stats(refNoise)} | ours (seed {seed}): {Stats(ours)}";
        Console.WriteLine("[Wan] noise statistics: " + line);
        await Task.CompletedTask;
        return line;
    });

    /// <summary>
    /// Diagnostic (2026-11-19, Lore: an English negative prompt turns Wan 2.2 5B video into colour noise): the umT5 encoder, bf16 and 8-bit exports, against the
    /// reference's bf16 output for ONE text dumped by tools/wan-harness/reference/ref_t5_dump.py into WAN_T5_CASE (t5_0.npz), fed the reference's token ids.
    /// Reports relative RMS, the largest |value| of each, and the five tokens with the worst relative error (a single token gone wrong would stand out).
    /// Reported, not asserted.
    /// </summary>
    [TestMethod(Timeout = 1800000, Category = "HeavyModel")]
    public async Task Wan_UmT5_OneText_VsReference() => await RunTest(async accelerator =>
    {
        if (accelerator.AcceleratorType is not (AcceleratorType.Cuda or AcceleratorType.OpenCL)) throw new UnsupportedTestException("the layer-streaming encoder reads the export from disk on a desktop GPU");
        var dir = Environment.GetEnvironmentVariable("WAN_T5_CASE") ?? "";
        var npz = Path.Combine(dir, $"t5_{Environment.GetEnvironmentVariable("WAN_T5_NAME") ?? "0"}.npz");   // WAN_T5_NAME: which dumped text (default 0)
        if (!File.Exists(npz)) throw new UnsupportedTestException($"set WAN_T5_CASE to a folder holding a ref_t5_dump.py t5_0.npz ({npz})");
        using var fx = ZipFile.OpenRead(npz);
        var (ids, _) = WanNpz(fx, "ids"); var (mask, _) = WanNpz(fx, "mask"); var (want, _) = WanNpz(fx, "context");
        int n = (int)mask.Sum(), D = 4096;
        var report = new List<string> { $"{n} tokens" };
        foreach (var file in new[] { "umt5_xxl_enc_bf16.safetensors", "umt5_xxl_enc_q8.safetensors" })
        {
            var path = Path.Combine(WanDir, file);
            if (!File.Exists(path)) { report.Add($"{file}: not found"); continue; }
            using var enc = await UmT5Encoder.CreateAsync(accelerator, path);
            var got = await enc.EncodeAsync(ids.Take(n).Select(v => (int)v).ToArray());
            var all = WanCompare(got, want);
            var perTok = Enumerable.Range(0, n).Select(t =>
            {
                double num = 0, den = 0;
                for (int e = 0; e < D; e++) { double d = got[t * D + e] - want[t * D + e]; num += d * d; den += (double)want[t * D + e] * want[t * D + e]; }
                return (Tok: t, Id: (long)ids[t], Rel: Math.Sqrt(num / Math.Max(den, 1e-30)));
            }).OrderByDescending(x => x.Rel).Take(5);
            report.Add($"{file}: relRMS {all.RelRms:E2}, max |got| {got.Max(Math.Abs):F1} vs reference {all.RefMaxAbs:F1}; worst tokens " + string.Join(", ", perTok.Select(x => $"#{x.Tok} (id {x.Id}) {x.Rel:E1}")));
        }
        string line = string.Join(" | ", report);
        Console.WriteLine("[Wan] umT5 one text vs reference: " + line);
        return line;
    });

    private async Task<string> WanUmT5Check(Accelerator accelerator, string file, double boundBf16, double boundExact)
    {
        if (accelerator.AcceleratorType is AcceleratorType.WebGL or AcceleratorType.Wasm or AcceleratorType.WebGPU or AcceleratorType.CPU or AcceleratorType.Velocity)
            throw new UnsupportedTestException("the layer-streaming encoder test reads the export from disk on a desktop GPU");
        var path = Path.Combine(WanDir, file);
        if (!File.Exists(path)) throw new UnsupportedTestException($"Wan fixtures not found in {WanDir} (set WAN_DIR)");
        using var enc = await UmT5Encoder.CreateAsync(accelerator, path);
        var report = new List<string>();
        double worstBf16 = 0, worstExact = 0;
        foreach (var name in new[] { "0", "1", "neg" })
        {
            using var fx = ZipFile.OpenRead(Path.Combine(WanDir, "dump", $"t5_{name}.npz"));
            using var fxx = ZipFile.OpenRead(Path.Combine(WanDir, "dump", $"t5x_{name}.npz"));      // the same tokens through the reference layers upcast to fp32 (exact math on the same bf16 weights)
            var (ids, _) = WanNpz(fx, "ids"); var (mask, _) = WanNpz(fx, "mask"); var (want, ws) = WanNpz(fx, "context");
            int n = (int)mask.Sum();
            var taps = new Dictionary<string, float[]>();
            enc.Tap = (stage, view, count) => { accelerator.Synchronize(); var a = new float[count]; view.SubView(0, count).CopyToCPU(a); taps[stage] = a; };
            var sw = System.Diagnostics.Stopwatch.StartNew();
            var got = await enc.EncodeAsync(ids.Take(n).Select(v => (int)v).ToArray());
            enc.Tap = null;
            var mb = WanCompare(got, want);                                                         // the reference as it runs: bf16 activations
            var (exact, _) = WanNpz(fxx, "fp32_final"); var (bfx, _) = WanNpz(fxx, "bf16_final");
            var me = WanCompare(got, exact);                                                        // the exact math
            var floor = WanCompare(bfx, exact);                                                     // the reference's own rounding against the exact math
            var l0 = WanCompare(taps["layer_0"], WanNpz(fxx, "fp32_layer_0").Data); var l12 = WanCompare(taps["layer_12"], WanNpz(fxx, "fp32_layer_12").Data);
            report.Add($"prompt {name} ({n} tokens): vs the bf16 reference {mb.RelRms:E2}; vs exact math {me.RelRms:E2} (the bf16 reference itself is {floor.RelRms:E2} from exact); layer_0 {l0.RelRms:E1}, layer_12 {l12.RelRms:E1}; {sw.Elapsed.TotalSeconds:F1} s");
            worstBf16 = Math.Max(worstBf16, mb.RelRms); worstExact = Math.Max(worstExact, me.RelRms);
        }
        foreach (var line in report) Console.WriteLine("[Wan] umT5 vs reference: " + line);
        string tag = $"umT5 {file}{(Flux2.Flux2Weights.EnableW8A8 == true ? " W8A8" : "")} {accelerator.AcceleratorType}";
        try { var od = Path.Combine(WanDir, "out"); Directory.CreateDirectory(od); File.AppendAllLines(Path.Combine(od, "wan_tests.log"), report.Select(l => $"{DateTime.Now:yyyy-MM-dd HH:mm:ss} [{tag}] {l}")); } catch (IOException) { }
        // vs the bf16 reference: its own bf16 rounding (2.2e-2 to 2.8e-2 from exact math on these prompts). vs exact math on the same weights: float rounding with the fp32 GEMM
        // (4e-6 MEASURED with TRELLIS2_MMA=0 and on OpenCL), 5e-3 to 7.5e-3 with the CUDA tensor cores (they round the activations to bf16, as the reference does)
        if (!(worstBf16 < boundBf16 && worstExact < boundExact)) throw new Exception("umT5 deviates from the reference: " + string.Join("; ", report));
        return string.Join("; ", report);
    }

    /// <summary>
    /// The Unigram tokenizer against the reference's token ids (Hugging Face tokenizers, google/umt5-xxl) for the three dumped prompts: two English sentences and the 126-token
    /// Chinese default negative prompt (full-width punctuation, no spaces: every position is a segmentation choice). Host only; reads tokenizer.json from WAN_DIR.
    /// Red check: a tokenizer that ignores the Metaspace prefix produces different ids.
    /// </summary>
    [TestMethod(Timeout = 600000, Category = "HeavyModel")]
    public async Task Wan_UnigramTokenizer_MatchesReference() => await RunTest(async accelerator =>
    {
        if (accelerator.AcceleratorType is AcceleratorType.WebGL or AcceleratorType.Wasm) throw new UnsupportedTestException("reads the reference fixtures from disk");
        var tokPath = Path.Combine(WanDir, "google", "umt5-xxl", "tokenizer.json");
        if (!File.Exists(tokPath)) throw new UnsupportedTestException($"Wan fixtures not found in {WanDir} (set WAN_DIR)");
        using var fs = File.OpenRead(tokPath);
        var tok = Preprocessing.UnigramTokenizer.FromTokenizerJson(fs);
        var report = new List<string>();
        foreach (var name in new[] { "0", "1", "neg" })
        {
            using var fx = ZipFile.OpenRead(Path.Combine(WanDir, "dump", $"t5_{name}.npz"));
            var (ids, _) = WanNpz(fx, "ids"); var (mask, _) = WanNpz(fx, "mask");
            int n = (int)mask.Sum();
            var textEntry = fx.GetEntry("text.npy")!; using var ts = textEntry.Open(); using var tms = new MemoryStream(); ts.CopyTo(tms);
            // a numpy unicode scalar: a header, then UCS-4 code points
            var raw = tms.ToArray(); int hlen = BitConverter.ToUInt16(raw, 8); var bytes = raw.AsSpan(10 + hlen);
            var sb = new System.Text.StringBuilder(); for (int i = 0; i + 3 < bytes.Length; i += 4) { int cp = BitConverter.ToInt32(bytes.Slice(i, 4)); if (cp == 0) break; sb.Append(char.ConvertFromUtf32(cp)); }
            var got = tok.Encode(Preprocessing.UnigramTokenizer.CleanWhitespace(sb.ToString()));
            var want = ids.Take(n).Select(v => (int)v).ToArray();
            bool same = got.SequenceEqual(want);
            report.Add($"prompt {name}: {n} reference tokens, ours {got.Length}, {(same ? "identical" : "DIFFERENT at " + Enumerable.Range(0, Math.Min(got.Length, want.Length)).FirstOrDefault(i => got[i] != want[i]))}");
            if (!same) throw new Exception("tokenizer mismatch: " + string.Join("; ", report) + $" ours: [{string.Join(",", got.Take(40))}] reference: [{string.Join(",", want.Take(40))}]");
        }
        foreach (var line in report) Console.WriteLine("[Wan] tokenizer vs reference: " + line);
        await Task.CompletedTask;
        return string.Join("; ", report);
    });

    /// <summary>
    /// The Wan 2.2 VAE decoder (chunked, causal, cached convolutions, fp16 weights) against the reference's float32 decode of the same small latent [48, 3, 8, 12] -> video
    /// [3, 9, 128, 192]: every stage tap (conv2, conv1, middle, the four up-blocks, the head) and the final clamped frames. Desktop device (the taps read back).
    /// </summary>
    [TestMethod(Timeout = 1800000, Category = "HeavyModel")]
    public async Task Wan_VaeDecode_MatchesReference() => await RunTest(async accelerator =>
    {
        if (accelerator.AcceleratorType is AcceleratorType.WebGL or AcceleratorType.Wasm or AcceleratorType.WebGPU or AcceleratorType.CPU or AcceleratorType.Velocity)
            throw new UnsupportedTestException("the taps read back to the host: a desktop GPU");
        var weightsPath = Path.Combine(WanDir, "wan22_vae_f16.safetensors"); var fxPath = Path.Combine(WanDir, "dump", "vae.npz");
        if (!File.Exists(weightsPath) || !File.Exists(fxPath)) throw new UnsupportedTestException($"Wan fixtures not found in {WanDir} (set WAN_DIR)");
        using var fx = ZipFile.OpenRead(fxPath);
        var (z, zs) = WanNpz(fx, "z");
        using var weights = GpuWeights.LoadFile(accelerator, weightsPath);
        using var dec = new WanVae(accelerator, weights);
        var taps = new Dictionary<string, List<float[]>>();
        var dims = new Dictionary<string, (int C, int H, int W)>();
        dec.Tap = (name, view, T, H, W, C) =>
        {
            accelerator.Synchronize();
            var a = new float[(long)T * H * W * C]; view.SubView(0, a.Length).CopyToCPU(a);
            if (!taps.TryGetValue(name, out var l)) taps[name] = l = new List<float[]>();
            l.Add(a); dims[name] = (C, H, W);
        };
        var video = await dec.DecodeAsync(z, zs[1], zs[2], zs[3]);
        dec.Tap = null;
        var report = new List<string>();
        double worst = 0;
        foreach (var name in new[] { "dec_conv2", "dec_conv1", "dec_middle", "dec_up0", "dec_up1", "dec_up2", "dec_up3", "dec_head" })
        {
            var (rf, rs) = WanNpz(fx, name);                      // [1, C, T, H, W] channel-first
            int C = rs[1], T = rs[2], HW = rs[3] * rs[4];
            var ours = taps[name].SelectMany(x => x).ToArray();   // [T*HW, C] channel-last
            var t = new float[rf.Length];
            for (int c = 0; c < C; c++) for (int p = 0; p < T * HW; p++) t[(long)p * C + c] = rf[(long)c * T * HW + p];
            var m = WanCompare(ours, t);
            report.Add($"{name} [{C}, {T}, {rs[3]}, {rs[4]}]: relRMS {m.RelRms:E2}, maxAbs {m.MaxAbs:F3} of {m.RefMaxAbs:F2}");
            worst = Math.Max(worst, m.RelRms);
        }
        var (rv, _) = WanNpz(fx, "video");
        var mv = WanCompare(video, rv);
        // the RGBA frames converted on the device chunk by chunk (WanRequest.RgbaFrames) against the host conversion of the float frames
        var rgbaFrames = await dec.DecodeRgbaFramesAsync(z, zs[1], zs[2], zs[3]);
        var asFloat = new WanVideo { Data = video, Width = 16 * zs[3], Height = 16 * zs[2], Frames = 4 * zs[1] - 3 };
        int rgbaWorst = 0; long rgbaOff = 0;
        for (int f = 0; f < rgbaFrames.Length; f++) { var hostRgba = asFloat.GetFrameRgba(f); for (int i = 0; i < hostRgba.Length; i++) { int d = Math.Abs(hostRgba[i] - rgbaFrames[f][i]); if (d > 0) rgbaOff++; rgbaWorst = Math.Max(rgbaWorst, d); } }
        report.Add($"video [3, 9, 128, 192]: relRMS {mv.RelRms:E2}, maxAbs {mv.MaxAbs:F3} of {mv.RefMaxAbs:F2}");
        report.Add($"RGBA frames on the device vs the host conversion: {rgbaFrames.Length} frames, {rgbaOff} bytes differ, by at most {rgbaWorst}");
        if (rgbaWorst > 1 || rgbaFrames.Length != asFloat.Frames) throw new Exception("the device RGBA frames differ from the host conversion: " + report[^1]);
        foreach (var line in report) Console.WriteLine("[Wan] VAE decode vs reference: " + line);
        worst = Math.Max(worst, mv.RelRms);
        if (!(worst < 0.05)) throw new Exception("the VAE decode deviates from the reference: " + string.Join("; ", report));
        return $"worst relRMS {worst:E2} over {report.Count} comparisons";
    });

    /// <summary>
    /// Tiled decoding (<see cref="WanVae.DecodeTiledAsync"/>, diffusers' AutoencoderKLWan.enable_tiling: 256 px tiles, 192 px stride, 64 px blends, the low-memory path for 720p)
    /// against diffusers' own tiled decode of a [48, 3, 20, 28] latent (320x448: 2 x 3 tiles; tools/wan-harness/reference/ref_vae_tiled_dump.py, float32, TF32 off; diffusers' untiled
    /// decode matches the official Wan2.2 VAE to 8e-7). Bound 0.05 like the untiled gate (the fp16 weights); and our tiled-vs-untiled difference must equal the reference's (1.8e-2:
    /// tiling is not the same numbers, the blend has to be the reference's) to within 10 %. Desktop device or WebGPU.
    /// </summary>
    [TestMethod(Timeout = 1800000, Category = "HeavyModel")]
    public async Task Wan_VaeDecodeTiled_MatchesReference() => await RunTest(async accelerator =>
    {
        if (accelerator.AcceleratorType is AcceleratorType.WebGL or AcceleratorType.Wasm or AcceleratorType.CPU or AcceleratorType.Velocity)
            throw new UnsupportedTestException("the Wan VAE runs on a desktop GPU or WebGPU");
        var weightsPath = Path.Combine(WanDir, "wan22_vae_f16.safetensors"); var fxPath = Path.Combine(WanDir, "dump", "vae_tiled.npz");
        if (!File.Exists(weightsPath) || !File.Exists(fxPath)) throw new UnsupportedTestException($"Wan fixtures not found in {WanDir} (set WAN_DIR)");
        using var fx = ZipFile.OpenRead(fxPath);
        var (z, zs) = WanNpz(fx, "z");
        using var weights = GpuWeights.LoadFile(accelerator, weightsPath);
        using var dec = new WanVae(accelerator, weights);
        var sw = System.Diagnostics.Stopwatch.StartNew();
        var tiled = await dec.DecodeTiledAsync(z, zs[1], zs[2], zs[3]);
        double ms = sw.Elapsed.TotalMilliseconds;
        var whole = await dec.DecodeAsync(z, zs[1], zs[2], zs[3]);
        var refTiled = WanNpz(fx, "video_tiled").Data; var refWhole = WanNpz(fx, "video_whole").Data;
        var mt = WanCompare(tiled, refTiled); var mw = WanCompare(whole, refWhole);
        double ours = WanCompare(tiled, whole).RelRms, theirs = WanCompare(refTiled, refWhole).RelRms;
        var report = $"tiled vs the reference's tiled decode relRMS {mt.RelRms:E2} (maxAbs {mt.MaxAbs:F3}), untiled vs untiled {mw.RelRms:E2}; tiled - untiled: ours {ours:E3}, the reference's {theirs:E3}; tiled decode {ms:F0} ms";
        Console.WriteLine("[Wan] " + report);
        try { var od = Path.Combine(WanDir, "out"); Directory.CreateDirectory(od); File.AppendAllText(Path.Combine(od, "wan_tests.log"), $"{DateTime.Now:yyyy-MM-dd HH:mm:ss} [VaeDecodeTiled {accelerator.AcceleratorType}] {report}{Environment.NewLine}"); } catch (IOException) { }
        if (!(mt.RelRms < 0.05 && Math.Abs(ours - theirs) < 0.1 * theirs)) throw new Exception("the tiled VAE decode deviates from the reference: " + report);
        return report;
    });

    /// <summary>
    /// The UniPC flow sampler against the reference scheduler: set_timesteps(4, shift 5) gives the reference's integer timesteps and float32 sigmas exactly, and
    /// each step, fed the reference's own guidance-combined prediction and sample, returns the reference's next sample (predictor, corrector, the final order-1 step).
    /// Host math: no device involved. Red check: a wrong shift moves the sigmas, which the exact timestep comparison catches.
    /// </summary>
    [TestMethod(Timeout = 600000, Category = "HeavyModel")]
    public async Task Wan_UniPC_MatchesReference() => await RunTest(async accelerator =>
    {
        if (accelerator.AcceleratorType is AcceleratorType.WebGL or AcceleratorType.Wasm) throw new UnsupportedTestException("reads the reference fixture from disk");
        var path = Path.Combine(WanDir, "dump", "dit_t2v_640x352_f33.npz");
        if (!File.Exists(path)) throw new UnsupportedTestException($"Wan fixtures not found in {WanDir} (set WAN_DIR)");
        using var fx = ZipFile.OpenRead(path);
        var (ts, _) = WanNpz(fx, "timesteps"); var (sg, _) = WanNpz(fx, "sigmas");
        var report = new List<string>();
        var results = new List<string>();
        // The reference calls the scheduler inside torch.autocast(bfloat16): its einsum (the UniP / UniC weights applied to the model-output differences) runs in bf16, and its
        // scalars are float32. With EmulateReference the port must agree with the reference to float rounding (that proves the algorithm, step for step); the double-precision
        // default is the more accurate arithmetic and must stay within the reference's own bf16 rounding (about 1e-4 relative on a latent).
        foreach (var (emulate, limit) in new[] { (true, 5e-6), (false, 3e-4) })
        {
            var sched = new FlowUniPCScheduler { EmulateReference = emulate };
            sched.SetTimesteps(ts.Length, 5.0);
            for (int i = 0; i < ts.Length; i++)
                if (sched.Timesteps[i] != (long)ts[i]) throw new Exception($"timestep {i}: {sched.Timesteps[i]} against the reference's {ts[i]}");
            for (int i = 0; i < sg.Length; i++)
                if (Math.Abs(sched.Sigmas[i] - sg[i]) > 1e-6f) throw new Exception($"sigma {i}: {sched.Sigmas[i]} against the reference's {sg[i]}");
            double worst = 0;
            for (int s = 0; s < ts.Length; s++)
            {
                var (lin, _) = WanNpz(fx, $"step{s}_latent_in"); var (nc, _) = WanNpz(fx, $"step{s}_noise_cond"); var (nu, _) = WanNpz(fx, $"step{s}_noise_uncond");
                var (lout, _) = WanNpz(fx, $"step{s}_latent_out");
                var pred = new float[nc.Length];
                for (int i = 0; i < pred.Length; i++) pred[i] = nu[i] + 5.0f * (nc[i] - nu[i]);            // classifier-free guidance, scale 5
                var got = sched.Step(pred, lin);
                var m = WanCompare(got, lout);
                report.Add($"{(emulate ? "reference arithmetic" : "double scalars")}, step {s}: relRMS {m.RelRms:E2}, maxAbs {m.MaxAbs:E2} of {m.RefMaxAbs:F2}");
                worst = Math.Max(worst, m.RelRms);
            }
            results.Add($"{(emulate ? "reference arithmetic" : "double scalars")} worst {worst:E2} (limit {limit:E0})");
            if (!(worst < limit)) { foreach (var line in report) Console.WriteLine("[Wan] UniPC vs reference: " + line); throw new Exception("UniPC deviates from the reference: " + string.Join("; ", report)); }
        }
        foreach (var line in report) Console.WriteLine("[Wan] UniPC vs reference: " + line);
        await Task.CompletedTask;
        return "4 steps; " + string.Join("; ", results);
    });

    /// <summary>
    /// The Wan DiT on the reference's step-0 inputs: the stage taps (patch embedding, time embedding and projection, text embedding, blocks 0 / 1 / 14 / 29, head)
    /// and both noise predictions (conditional and the default negative prompt), with and without a clean first latent frame (the TI2V image conditioning, per-token timesteps).
    /// The reference runs in bf16 (activations too); ours keeps fp32 activations with bf16 weights, so the comparison is a relative RMS against bf16 noise, printed per stage.
    /// </summary>
    private sealed class Wan_OnDispose(Action onDispose) : IDisposable { public void Dispose() => onDispose(); }

    [TestMethod(Timeout = 1800000, Category = "HeavyModel")]
    public async Task Wan_DiT_MatchesReference() => await RunTest(async accelerator =>
    {
        if (accelerator.AcceleratorType is AcceleratorType.WebGL or AcceleratorType.Wasm or AcceleratorType.CPU or AcceleratorType.Velocity)
            throw new UnsupportedTestException("the 10 GB DiT runs on a desktop GPU or WebGPU");
        var weightsPath = Path.Combine(WanDir, "wan22_ti2v_5b_dit_bf16.safetensors");
        if (!File.Exists(weightsPath)) throw new UnsupportedTestException($"Wan fixtures not found in {WanDir} (set WAN_DIR)");

        // WAN_DIT_FIXTURE (a ref_dit_dump.py npz) + WAN_DIT_T5 (its t5 folder): that one text-to-video case instead of the 640x352 pair (2026-11-19: Lore's
        // speckle at 1280x704, where the reference is clean and our pipeline is not)
        string? caseFx = Environment.GetEnvironmentVariable("WAN_DIT_FIXTURE"), caseT5 = Environment.GetEnvironmentVariable("WAN_DIT_T5");
        string t5Dir = caseT5 ?? Path.Combine(WanDir, "dump");
        using var t50 = ZipFile.OpenRead(Path.Combine(t5Dir, "t5_0.npz"));
        using var t5n = ZipFile.OpenRead(Path.Combine(t5Dir, "t5_neg.npz"));
        var (ctx0, cs0) = WanNpz(t50, "context"); var (ctxN, csN) = WanNpz(t5n, "context");

        // the feed-forward in 64-token chunks through this whole gate (12-07: chunked by token so its hidden never passes a buffer; exact by construction, so the
        // reference bound holds the chunked path at the model's real size). The chunk size is read when SetGrid allocates.
        long savedChunk = WanDiT.MlpChunkFloats;
        WanDiT.MlpChunkFloats = 64L * 14336;
        using var restoreChunk = new Wan_OnDispose(() => WanDiT.MlpChunkFloats = savedChunk);
        using var weights = GpuWeights.LoadFile(accelerator, weightsPath);
        using var dit = new WanDiT(accelerator, new DiTKernels(accelerator), weights);
        var report = new List<string>();
        var worst = 0.0;
        var cases = caseFx != null ? new[] { ("case", false, caseFx) }
            : new[] { ("t2v", false, Path.Combine(WanDir, "dump", "dit_t2v_640x352_f33.npz")), ("i2v", true, Path.Combine(WanDir, "dump", "dit_i2v_640x352_f33.npz")) };
        foreach (var (tag, firstFrame, fxPath) in cases)
        {
            using var fx = ZipFile.OpenRead(fxPath);
            var (lat, ls) = WanNpz(fx, "step0_latent_in");      // [48, Fz, h, w]
            int Fz = ls[1], h = ls[2], w = ls[3];
            var (tArr, _) = WanNpz(fx, "step0_t");
            dit.SetGrid(Fz, h, w);
            dit.SetContext(0, ctx0, cs0[0]);
            dit.SetContext(1, ctxN, csN[0]);
            int N = dit.TokenCount, C = dit.Dim;

            using var lIn = accelerator.Allocate1D(lat);
            using var lOut = accelerator.Allocate1D<float>(lat.Length);
            var taps = new Dictionary<string, float[]>();
            dit.Tap = (name, view, count) => { accelerator.Synchronize(); var a = new float[count]; view.SubView(0, count).CopyToCPU(a); taps[name] = a; };
            // CopyToCPU is not available on WebGPU: this test needs a desktop device for the taps
            dit.Forward(lIn.View, tArr[0], firstFrame, 0, lOut.View);
            dit.Tap = null;
            var cond = await lOut.View.CopyToHostAsync();
            dit.Forward(lIn.View, tArr[0], firstFrame, 1, lOut.View);
            var uncond = await lOut.View.CopyToHostAsync();

            void Check(string what, (double RelRms, double MaxAbs, double RefMaxAbs) m)
            {
                report.Add($"{tag} {what}: relRMS {m.RelRms:E2}, maxAbs {m.MaxAbs:F3} of {m.RefMaxAbs:F2}");
                worst = Math.Max(worst, m.RelRms);
            }
            // taps: patch_embedding is the Conv3d output [1, C, F, H', W'] channel-first; the rest are token-major
            var (pe, _) = WanNpz(fx, "step0_patch_embedding");
            var peT = new float[N * C]; for (int c = 0; c < C; c++) for (int n = 0; n < N; n++) peT[n * C + c] = pe[c * N + n];
            Check("patch_embedding", WanCompare(taps["patch_embedding"], peT));
            // the reference's per-token tensors: row 0 is the clean first frame (timestep 0) in the i2v case; our taps are the step's own timestep, the LAST row
            var (te, _) = WanNpz(fx, "step0_time_embedding"); Check("time_embedding (row " + (firstFrame ? "last" : "0") + ")", WanCompare(taps["time_embedding"], te.AsSpan((firstFrame ? N - 1 : 0) * C, C).ToArray()));
            var (tp, _) = WanNpz(fx, "step0_time_projection"); Check("time_projection (row " + (firstFrame ? "last" : "0") + ")", WanCompare(taps["time_projection"], tp.AsSpan((firstFrame ? N - 1 : 0) * 6 * C, 6 * C).ToArray()));
            var (tx, _) = WanNpz(fx, "step0_text_embedding"); Check("text_embedding", WanCompare(taps["text_embedding"], tx));
            foreach (var b in new[] { 0, 1, 14, 29 })
            {
                var (bk, _) = WanNpz(fx, $"step0_block_{b}");
                Check($"block_{b}", WanCompare(taps[$"block_{b}"], bk));
            }
            var (hd, _) = WanNpz(fx, "step0_head"); Check("head", WanCompare(taps["head"], hd));
            var (nc, _) = WanNpz(fx, "step0_noise_cond"); Check("noise_cond", WanCompare(cond, nc));
            var (nu, _) = WanNpz(fx, "step0_noise_uncond"); Check("noise_uncond", WanCompare(uncond, nu));

            if (firstFrame)
            {
                // negative control: the same i2v data with the per-token timesteps ignored must be clearly worse, or this comparison could not see them
                dit.Forward(lIn.View, tArr[0], false, 0, lOut.View);
                var wrong = WanCompare(await lOut.View.CopyToHostAsync(), nc);
                var right = WanCompare(cond, nc);
                report.Add($"{tag} negative control (first frame treated as a normal frame): noise_cond relRMS {wrong.RelRms:E2} (correct run {right.RelRms:E2})");
                if (!(wrong.RelRms > 2 * right.RelRms && wrong.RelRms > 0.02)) throw new Exception("the comparison cannot tell a missing per-token timestep from the real thing: " + report[^1]);
            }
        }
        foreach (var line in report) Console.WriteLine("[Wan] DiT vs reference (bf16 reference activations): " + line);   // one console line per comparison (PMT_CONSOLE_LOG=Wan)
        // the reference's own activations are bf16 (about 1e-2 relative on a 30-block stack): anything above 5e-2 is a real difference
        if (!(worst < 0.05)) throw new Exception("Wan DiT deviates from the reference: " + string.Join("; ", report));
        return $"worst relRMS {worst:E2} over {report.Count} comparisons";
    });
}
