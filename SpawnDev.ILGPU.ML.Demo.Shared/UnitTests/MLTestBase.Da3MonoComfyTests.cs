using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.DepthAnything3;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.ML.Demo.Shared.UnitTests;

public abstract partial class MLTestBase
{
    /// <summary>
    /// <see cref="Da3Mono"/> (ComfyUI's depth_anything_3_mono_large.safetensors) against ComfyUI's DA3Inference (Lore's run 17: compositor-a.png 512 x 512,
    /// resolution 504 / upper_bound_resize / mono, CPU fp32). Fed the run's own model input tap [1, 3, 504, 504], so the model is gated apart from the
    /// pre-processing. ComfyUI returns depth at the picture's size (512 x 512) and its resize is a black box: ours (504 x 504) is resized with the standard
    /// rules and the best is reported (PRE-REGISTERED 2026-11-29: depth rel-rms < 1e-4 for the best rule; sky must be all 0 like the run's). DA3_WEIGHTS /
    /// DA3_RUN17 override the paths.
    /// </summary>
    [TestMethod(Timeout = 1200000, Category = "HeavyModel")]
    public async Task Da3Mono_MatchesComfyUi_Run17() => await RunTest(async accelerator =>
    {
        if (accelerator.AcceleratorType is not (AcceleratorType.Cuda or AcceleratorType.OpenCL)) throw new UnsupportedTestException("reads a 1.3 GB weight file from disk: a desktop GPU");
        string weights = Environment.GetEnvironmentVariable("DA3_WEIGHTS") ?? "D:/Projects/da3/depth_anything_3_mono_large.safetensors";
        string run = Environment.GetEnvironmentVariable("DA3_RUN17") ?? "D:/users/tj/Projects/_DevComms/anima-run17-da3-depth-2026-11-29";
        string inPath = Path.Combine(run, "da3_in_model__diffusion_model_0_arg0_f32_1x3x504x504.raw");
        foreach (var f in new[] { weights, inPath }) if (!File.Exists(f)) throw new UnsupportedTestException($"{f} not found");
        const int S = 504, O = 512;
        var input = F2_Raw(inPath, 3L * S * S);
        var goldDepth = F2_Raw(Path.Combine(run, "geometry_depth_f32_1x512x512.raw"), (long)O * O);
        var goldSky = F2_Raw(Path.Combine(run, "geometry_sky_f32_1x512x512.raw"), (long)O * O);

        var sw = System.Diagnostics.Stopwatch.StartNew();
        using var fs = new FileStream(weights, FileMode.Open, FileAccess.Read, FileShare.Read, 1 << 20, useAsync: true);
        using var model = await Da3Mono.LoadAsync(accelerator, fs);
        var renderer = new Da3Renderer(accelerator);
        double loadS = sw.Elapsed.TotalSeconds;
        var stages = new List<string>();
        model.Tap = (name, v, rows, c) =>
        {
            if (name is not ("tokens" or "block_0" or "block_23" or "feat_3" or "l4_rn" or "fused")) return;
            var h = v.CopyToHostAsync().GetAwaiter().GetResult();
            int nan = h.Count(float.IsNaN);
            double rms = Math.Sqrt(h.Where(float.IsFinite).Select(z => (double)z * z).DefaultIfEmpty(0).Average());
            stages.Add($"{name} rms {rms:G4}" + (nan > 0 ? $" NaN {nan}" : ""));
        };
        using var inBuf = accelerator.Allocate1D(input);
        sw.Restart();
        var (depthV, skyV) = await model.RunAsync(inBuf.View, S, S);
        double runS = sw.Elapsed.TotalSeconds;
        model.Tap = null;
        var depth = await depthV.CopyToHostAsync();
        var sky = await skyV.CopyToHostAsync();
        // DA3_DUMP_DIR: our 504 x 504 depth / sky as raw f32 (to fit the renders' black-box rules)
        if (Environment.GetEnvironmentVariable("DA3_DUMP_DIR") is { Length: > 0 } dump)
        {
            Directory.CreateDirectory(dump);
            var bd = new byte[depth.Length * 4]; Buffer.BlockCopy(depth, 0, bd, 0, bd.Length); File.WriteAllBytes(Path.Combine(dump, "ours_depth_f32_504x504.raw"), bd);
            var bs = new byte[sky.Length * 4]; Buffer.BlockCopy(sky, 0, bs, 0, bs.Length); File.WriteAllBytes(Path.Combine(dump, "ours_sky_f32_504x504.raw"), bs);
        }

        // ours at 504 -> 512 by the standard rules (float64 on the host)
        double Best(float[] ours, float[] gold, out string which)
        {
            var errs = new List<(string, double)>();
            foreach (var (name, mode) in new[] { ("bilinear", 0), ("bilinear-align-corners", 1), ("bicubic", 2) })
                errs.Add((name, F2_RelRms(ResizeHost(ours, S, S, O, O, mode), gold)));
            which = string.Join(", ", errs.Select(e => $"{e.Item1} {e.Item2:E2}"));
            return errs.Min(e => e.Item2);
        }
        double dErr = Best(depth, goldDepth, out var dWhich);
        float skyMax = sky.Max(), goldSkyMax = goldSky.Max();
        float dMin = depth.Min(), dMax = depth.Max();
        string line = $"{accelerator.AcceleratorType}: depth (ours {dMin:F3}..{dMax:F3}, ComfyUI {goldDepth.Min():F3}..{goldDepth.Max():F3}) rel-rms by resize: {dWhich}; sky max ours {skyMax:G3}, ComfyUI {goldSkyMax:G3}"
            + $" | load {loadS:F1} s, run {runS:F2} s (incl. kernel compiles) | {string.Join(", ", stages)}";
        Console.WriteLine("[DA3] " + line);
        if (!(dErr < 1e-4) || skyMax > 0.3f) throw new Exception(line);
        return line;
    });

    /// <summary>
    /// <see cref="Da3Mono.EstimateAsync"/> from the picture itself (compositor-a.png as ComfyUI's IMAGE) against run 17: the pre-processing must reproduce the
    /// run's model input BIT FOR BIT (Pillow's LANCZOS in 8 bits), the depth at the picture's size within 1e-4 (rel-rms), and the renders: min_max within
    /// 1e-5 rms, v2_style within 2e-4 and Turbo within 1e-3 (ComfyUI's quantiles come from a random sample: see <see cref="Da3Renderer.RenderV2Async"/>).
    /// </summary>
    [TestMethod(Timeout = 1200000, Category = "HeavyModel")]
    public async Task Da3Mono_FromPicture_MatchesComfyUi_Run17() => await RunTest(async accelerator =>
    {
        if (accelerator.AcceleratorType is not (AcceleratorType.Cuda or AcceleratorType.OpenCL)) throw new UnsupportedTestException("reads a 1.3 GB weight file from disk: a desktop GPU");
        string weights = Environment.GetEnvironmentVariable("DA3_WEIGHTS") ?? "D:/Projects/da3/depth_anything_3_mono_large.safetensors";
        string run = Environment.GetEnvironmentVariable("DA3_RUN17") ?? "D:/users/tj/Projects/_DevComms/anima-run17-da3-depth-2026-11-29";
        string png = Path.Combine(run, "compositor-a.png");
        foreach (var f in new[] { weights, png }) if (!File.Exists(f)) throw new UnsupportedTestException($"{f} not found");
        const int O = 512, S = 504;
        var rgba = Preprocessing.PngDecoder.DecodePixels(File.ReadAllBytes(png)) ?? throw new InvalidDataException(png);
        var image = new float[O * O * 3];
        for (int p = 0; p < O * O; p++) for (int c = 0; c < 3; c++) image[p * 3 + c] = rgba[p * 4 + c] / 255f;
        var tap = F2_Raw(Path.Combine(run, "da3_in_model__diffusion_model_0_arg0_f32_1x3x504x504.raw"), 3L * S * S);
        var goldDepth = F2_Raw(Path.Combine(run, "geometry_depth_f32_1x512x512.raw"), (long)O * O);
        float[] Gold(string n) => F2_Raw(Path.Combine(run, n), (long)O * O * 3);

        using var fs = new FileStream(weights, FileMode.Open, FileAccess.Read, FileShare.Read, 1 << 20, useAsync: true);
        using var model = await Da3Mono.LoadAsync(accelerator, fs);
        var renderer = new Da3Renderer(accelerator);
        using var imgBuf = accelerator.Allocate1D(image);
        if (Da3Mono.ProcessSize(O, O) != (S, S)) throw new Exception($"ProcessSize(512, 512) = {Da3Mono.ProcessSize(O, O)}, want (504, 504)");
        var pre = await model.PreprocessForTest(imgBuf.View, O, O, S, S).CopyToHostAsync();
        int preDiff = 0; float preMax = 0f;
        for (int i = 0; i < pre.Length; i++) { float d = Math.Abs(pre[i] - tap[i]); if (d > 0f) preDiff++; preMax = Math.Max(preMax, d); }

        var (depthV, _) = await model.EstimateAsync(imgBuf.View, O, O);
        var depth = await depthV.CopyToHostAsync();
        double dErr = F2_RelRms(depth, goldDepth);
        using var outBuf = accelerator.Allocate1D<float>((long)O * O * 3);
        async Task<double> Rms(Func<Task> render, string gold)
        {
            await render(); await accelerator.SynchronizeAsync();
            var got = await outBuf.CopyToHostAsync(); var g = Gold(gold);
            double s = 0; for (int i = 0; i < g.Length; i++) { double d = got[i] - g[i]; s += d * d; }
            return Math.Sqrt(s / g.Length);
        }
        double mm = await Rms(() => renderer.RenderMinMaxAsync(depthV, outBuf.View, O * O), "render_depth_minmax_value_f32_1x512x512x3.raw");
        double v2 = await Rms(() => renderer.RenderV2Async(depthV, outBuf.View, O * O), "render_depth_v2_value_f32_1x512x512x3.raw");
        double tb = await Rms(() => renderer.RenderV2Async(depthV, outBuf.View, O * O, turbo: true), "render_depth_colored_v2_value_f32_1x512x512x3.raw");
        string line = $"{accelerator.AcceleratorType}: model input {preDiff} of {pre.Length} values differ (max {preMax:G3}); depth rel-rms {dErr:E2}; renders rms: min_max {mm:E2}, v2 {v2:E2}, Turbo {tb:E2}";
        Console.WriteLine("[DA3] " + line);
        if (preDiff != 0 || !(dErr < 1e-4) || !(mm < 1e-5) || !(v2 < 2e-4) || !(tb < 1e-3)) throw new Exception(line);
        return line;
    });

    /// <summary>
    /// <see cref="Da3Mono"/> against Lore's run 18 (same model and settings): A = ComfyUI's example.png 768 x 768 with ~20 % sky; B = a 600 x 392 picture that is
    /// NOT 8-bit (ImageScale bilinear) and not square. Each from ComfyUI's own IMAGE: the model input must be bit-identical (the 8-bit truncation and the one-step
    /// LANCZOS to the size rule's 504 x 504 / 336 x 504), depth and sky within 1e-4 rel-rms (DA3Inference does NOT apply the mono sky step), and the renders:
    /// min_max (plain and sky clip, off the sky) and sky_mask (grey, Turbo) within 1e-5 rms; v2 / v2 sky clip within 2e-3 (ComfyUI samples its quantiles:
    /// its two renders of one depth differ by up to 6.9e-4).
    /// </summary>
    [TestMethod(Timeout = 1200000, Category = "HeavyModel")]
    public async Task Da3Mono_SkyAndSizes_MatchComfyUi_Run18() => await RunTest(async accelerator =>
    {
        if (accelerator.AcceleratorType is not (AcceleratorType.Cuda or AcceleratorType.OpenCL)) throw new UnsupportedTestException("reads a 1.3 GB weight file from disk: a desktop GPU");
        string weights = Environment.GetEnvironmentVariable("DA3_WEIGHTS") ?? "D:/Projects/da3/depth_anything_3_mono_large.safetensors";
        string run = Environment.GetEnvironmentVariable("DA3_RUN18") ?? "D:/users/tj/Projects/_DevComms/anima-run18-da3-sky-2026-11-29";
        foreach (var f in new[] { weights, Path.Combine(run, "A_geometry_image_f32_1x768x768x3.raw") }) if (!File.Exists(f)) throw new UnsupportedTestException($"{f} not found");
        using var fs = new FileStream(weights, FileMode.Open, FileAccess.Read, FileShare.Read, 1 << 20, useAsync: true);
        using var model = await Da3Mono.LoadAsync(accelerator, fs);
        var renderer = new Da3Renderer(accelerator);
        var notes = new List<string>(); bool ok = true;
        foreach (var (P, H, W, imageName, tapName) in new[] {
            ("A", 768, 768, "A_geometry_image_f32_1x768x768x3.raw", "da3_in_model__diffusion_model_0_arg0_f32_1x3x504x504.raw"),
            ("B", 392, 600, "B_image_in_value_f32_1x392x600x3.raw", "da3_in_model__diffusion_model_1_arg0_f32_1x3x336x504.raw") })
        {
            float[] R(string n, long count) => F2_Raw(Path.Combine(run, n), count);
            long HW = (long)H * W;
            var image = R(imageName, HW * 3);
            var (ph, pw) = Da3Mono.ProcessSize(H, W);
            var tap = R(tapName, 3L * ph * pw);
            using var imgBuf = accelerator.Allocate1D(image);
            var pre = await model.PreprocessForTest(imgBuf.View, H, W, ph, pw).CopyToHostAsync();
            int preDiff = 0; for (int i = 0; i < tap.Length; i++) if (pre[i] != tap[i]) preDiff++;
            var (depthV, skyV) = await model.EstimateAsync(imgBuf.View, H, W);
            var depth = await depthV.CopyToHostAsync(); var sky = await skyV.CopyToHostAsync();
            double dErr = F2_RelRms(depth, R($"{P}_geometry_depth_f32_1x{H}x{W}.raw", HW)), sErr = F2_RelRms(sky, R($"{P}_geometry_sky_f32_1x{H}x{W}.raw", HW));
            using var outBuf = accelerator.Allocate1D<float>(HW * 3);
            var goldSky = R($"{P}_geometry_sky_f32_1x{H}x{W}.raw", HW);
            async Task<double> Rms(Func<Task> render, string gold, bool offSkyOnly = false)
            {
                await render(); await accelerator.SynchronizeAsync();
                var got = await outBuf.CopyToHostAsync(); var g = R(gold, HW * 3);
                double s = 0; long n = 0;
                for (long i = 0; i < g.Length; i++) { if (offSkyOnly && goldSky[i / 3] >= Da3Renderer.SkyThreshold - 1e-3f) continue; double d = got[i] - g[i]; s += d * d; n++; }   // (within 1e-3 of the threshold our sky may fall on the other side)
                return Math.Sqrt(s / Math.Max(n, 1));
            }
            var r = new Dictionary<string, double>
            {
                ["minmax"] = await Rms(() => renderer.RenderMinMaxAsync(depthV, outBuf.View, (int)HW), $"{P}_render_depth_minmax_value_f32_1x{H}x{W}x3.raw"),
                ["v2"] = await Rms(() => renderer.RenderV2Async(depthV, outBuf.View, (int)HW, sky: skyV), $"{P}_render_depth_v2_value_f32_1x{H}x{W}x3.raw"),
                ["v2 skyclip"] = await Rms(() => renderer.RenderV2Async(depthV, outBuf.View, (int)HW, sky: skyV), $"{P}_render_depth_v2_skyclip_value_f32_1x{H}x{W}x3.raw"),
                ["sky_mask"] = await Rms(async () => { renderer.RenderSkyMask(skyV, outBuf.View, (int)HW); await Task.CompletedTask; }, $"{P}_render_sky_mask_value_f32_1x{H}x{W}x3.raw"),
            };
            if (P == "A")
            {
                r["minmax skyclip (off sky)"] = await Rms(() => renderer.RenderMinMaxAsync(depthV, outBuf.View, (int)HW, skyV), "A_render_depth_minmax_skyclip_value_f32_1x768x768x3.raw", offSkyOnly: true);
                r["sky_mask Turbo"] = await Rms(async () => { renderer.RenderSkyMask(skyV, outBuf.View, (int)HW, turbo: true); await Task.CompletedTask; }, "A_render_sky_mask_colored_value_f32_1x768x768x3.raw");
                r["Turbo"] = await Rms(() => renderer.RenderV2Async(depthV, outBuf.View, (int)HW, turbo: true, sky: skyV), "A_render_depth_colored_v2_value_f32_1x768x768x3.raw");
            }
            bool pass = preDiff == 0 && dErr < 1e-4 && sErr < 1e-4
                && r.Where(kv => kv.Key is "minmax" or "minmax skyclip (off sky)" or "sky_mask" or "sky_mask Turbo").All(kv => kv.Value < 1e-5)
                && r.Where(kv => kv.Key is "v2" or "v2 skyclip" or "Turbo").All(kv => kv.Value < 2e-3);
            ok &= pass;
            notes.Add($"{P} {W}x{H} -> model {pw}x{ph}: input {preDiff} of {tap.Length} differ; depth {dErr:E2}, sky {sErr:E2}; renders rms " + string.Join(", ", r.Select(kv => $"{kv.Key} {kv.Value:E2}")) + (pass ? "" : " FAIL"));
        }
        var line = $"{accelerator.AcceleratorType}: " + string.Join(" | ", notes);
        Console.WriteLine("[DA3] " + line);
        if (!ok) throw new Exception(line);
        return line;
    });

    /// <summary>
    /// <see cref="Da3Renderer.RenderMinMaxAsync"/> with Turbo (depth_colored + min_max) on Lore's run 19 geometry (run 18's A): within 1e-5 rms, and with the
    /// sky clip within 1e-5 off the sky (on it ComfyUI's fill is a sampled quantile). Renderer only: no model.
    /// </summary>
    [TestMethod(Timeout = 300000)]
    public async Task Da3Renderer_TurboMinMax_MatchesComfyUi_Run19() => await RunTest(async accelerator =>
    {
        string run = Environment.GetEnvironmentVariable("DA3_RUN19") ?? "D:/users/tj/Projects/_DevComms/anima-run19-da3-colored-minmax-2026-11-29";
        if (OperatingSystem.IsBrowser() || !Directory.Exists(run)) throw new UnsupportedTestException($"Lore's run 19 not found in {run}");
        const int H = 768, W = 768; long HW = (long)H * W;
        float[] R(string n, long c) => F2_Raw(Path.Combine(run, n), c);
        using var d = accelerator.Allocate1D(R("A_geometry_depth_f32_1x768x768.raw", HW));
        using var s = accelerator.Allocate1D(R("A_geometry_sky_f32_1x768x768.raw", HW));
        var sky = R("A_geometry_sky_f32_1x768x768.raw", HW);
        using var o = accelerator.Allocate1D<float>(HW * 3);
        var renderer = new Da3Renderer(accelerator);
        async Task<double> Rms(Func<Task> render, string gold, bool offSky)
        {
            await render(); await accelerator.SynchronizeAsync();
            var got = await o.CopyToHostAsync(); var g = R(gold, HW * 3);
            double sum = 0; long n = 0;
            for (long i = 0; i < g.Length; i++) { if (offSky && sky[i / 3] >= Da3Renderer.SkyThreshold) continue; double e = got[i] - g[i]; sum += e * e; n++; }
            return Math.Sqrt(sum / Math.Max(n, 1));
        }
        double plain = await Rms(() => renderer.RenderMinMaxAsync(d.View, o.View, (int)HW, turbo: true), "A_render_depth_colored_minmax_value_f32_1x768x768x3.raw", false);
        double clip = await Rms(() => renderer.RenderMinMaxAsync(d.View, o.View, (int)HW, s.View, turbo: true), "A_render_depth_colored_minmax_skyclip_value_f32_1x768x768x3.raw", true);
        var line = $"{accelerator.AcceleratorType}: Turbo min_max rms {plain:E2}; with the sky clip, off the sky {clip:E2}";
        Console.WriteLine("[DA3] " + line);
        if (!(plain < 1e-5) || !(clip < 1e-5)) throw new Exception(line);
        return line;
    });

    // [inH, inW] -> [outH, outW], torch F.interpolate rules in float64: 0 bilinear (align_corners False), 1 bilinear (align_corners True), 2 bicubic (A -0.75, False)
    private static float[] ResizeHost(float[] src, int inH, int inW, int outH, int outW, int mode)
    {
        var dst = new float[outH * outW];
        double sh = (double)inH / outH, swd = (double)inW / outW;
        double shA = outH > 1 ? (double)(inH - 1) / (outH - 1) : 0, swA = outW > 1 ? (double)(inW - 1) / (outW - 1) : 0;
        double At(int y, int x) => src[Math.Clamp(y, 0, inH - 1) * inW + Math.Clamp(x, 0, inW - 1)];
        static double C1(double x) => ((1.25 * x - 2.25) * x) * x + 1;
        static double C2(double x) => ((-0.75 * x + 3.75) * x - 6) * x + 3;
        for (int oy = 0; oy < outH; oy++)
            for (int ox = 0; ox < outW; ox++)
            {
                double v;
                if (mode == 2)
                {
                    double ry = sh * (oy + 0.5) - 0.5, rx = swd * (ox + 0.5) - 0.5;
                    int iy = (int)Math.Floor(ry), ix = (int)Math.Floor(rx);
                    double ty = ry - iy, tx = rx - ix;
                    double[] wx = { C2(tx + 1), C1(tx), C1(1 - tx), C2(2 - tx) }, wy = { C2(ty + 1), C1(ty), C1(1 - ty), C2(2 - ty) };
                    v = 0;
                    for (int a = 0; a < 4; a++)
                    {
                        double r = 0;
                        for (int b = 0; b < 4; b++) r += wx[b] * At(iy - 1 + a, ix - 1 + b);
                        v += wy[a] * r;
                    }
                }
                else
                {
                    double ry = mode == 1 ? shA * oy : Math.Max(sh * (oy + 0.5) - 0.5, 0), rx = mode == 1 ? swA * ox : Math.Max(swd * (ox + 0.5) - 0.5, 0);
                    int y0 = (int)ry, x0 = (int)rx;
                    int y1 = Math.Min(y0 + 1, inH - 1), x1 = Math.Min(x0 + 1, inW - 1);
                    double ty = ry - y0, tx = rx - x0;
                    v = (1 - ty) * ((1 - tx) * At(y0, x0) + tx * At(y0, x1)) + ty * ((1 - tx) * At(y1, x0) + tx * At(y1, x1));
                }
                dst[oy * outW + ox] = (float)v;
            }
        return dst;
    }
}
