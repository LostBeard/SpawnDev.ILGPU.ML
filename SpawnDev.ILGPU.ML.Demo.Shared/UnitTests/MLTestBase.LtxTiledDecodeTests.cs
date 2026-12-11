using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.Ltx;
using SpawnDev.ILGPU.ML.Trellis2;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.ML.Demo.Shared.UnitTests;

/// <summary>
/// The LTX VAE's automatic tiled decode (Lore 12-07: 1024x768 x 185 frames with Upscale asked WebGPU for 7.6 GB buffers). Every layer of the decoder is local, so a tile with a halo as
/// deep as the layers after its cut reach gives its core exactly the one-pass values: these tests hold the tiles to the one-pass decode and show the halo is no deeper than it must be.
/// </summary>
public abstract partial class MLTestBase
{
    /// <summary>
    /// The decode planner's arithmetic (host only): the halo depths against hand counts, Lore's failing request planned within WebGPU's 2 GiB buffers, the default request still one pass,
    /// and an impossible budget refused with the real bound.
    /// </summary>
    [TestMethod(Timeout = 120000)]
    public async Task Ltx_VaeDecodePlan_FitsDeviceLimits() => await RunTest(async accelerator =>
    {
        if (accelerator.AcceleratorType != AcceleratorType.CPU) throw new UnsupportedTestException("host-only check: runs on the CPU lane");
        var report = new List<string>();
        // halos by hand: from checkpoint 2, one upsampler (1 conv, doubled: 2 - 1 = 1 frame from the start, 2 cells elsewhere) then 10 resnet convs and conv_out = 12 / 13 / 13 output cells;
        // m = 2 output cells per checkpoint cell: (12 + 1) / 2 -> 7 frames before (the dropped first frame costs one), 13 / 2 -> 7 after, 7 around
        var want = new Dictionary<int, (int, int, int)> { [2] = (7, 7, 7), [1] = (10, 10, 10), [0] = (11, 11, 11), [-1] = (22, 22, 22) };
        foreach (var (s, h) in want)
        {
            var got = LtxDecodeTiling.Halos(s);
            report.Add($"halos from checkpoint {s}: {got}");
            if (got != h) throw new Exception($"halos from checkpoint {s}: {got}, hand count {h}");
        }
        const long GiB = 1L << 30, webGpuLimit = 2 * GiB;
        // Lore's request: 1024x768 x 185, Upscale -> second pass 1344x960: latent [128, 24, 30, 42]; device frames 185 x 960 x 1344 x 3 floats
        long frames = 12L * 185 * 960 * 1344;
        var lore = LtxDecodeTiling.PlanFor(24, 30, 42, frames, webGpuLimit, 3 * webGpuLimit);
        report.Add($"1344x960 x 185 on WebGPU: {lore}");
        if (!lore.Tiled || lore.LargestBufferBytes > webGpuLimit || lore.PeakBytes > 3 * webGpuLimit) throw new Exception("Lore's request is not planned within the limits: " + lore);
        var loreCuda = LtxDecodeTiling.PlanFor(24, 30, 42, frames, 12 * GiB, 10 * GiB);
        report.Add($"1344x960 x 185 with 10 GiB free: {loreCuda}");
        if (loreCuda.PeakBytes > 10 * GiB) throw new Exception("over the budget: " + loreCuda);
        // the default request (704x480 x 121, no upscale) stays one pass on WebGPU: no tiles, no change
        var def = LtxDecodeTiling.PlanFor(16, 15, 22, 12L * 121 * 480 * 704, webGpuLimit, 3 * webGpuLimit);
        report.Add($"704x480 x 121 on WebGPU: {def}");
        if (def.Tiled) throw new Exception("the default request no longer decodes in one pass: " + def);
        // a budget nothing fits
        try { LtxDecodeTiling.PlanFor(24, 30, 42, 0, 1 << 20, 1 << 20); throw new Exception("a 1 MiB budget was accepted"); }
        catch (InvalidOperationException e) { report.Add("1 MiB: refused (" + e.Message[..Math.Min(80, e.Message.Length)] + "...)"); }
        foreach (var l in report) Console.WriteLine("[Ltx] plan " + l);
        await Task.CompletedTask;
        return string.Join("; ", report);
    });

    private async Task<GpuWeights> LtxVaeWeights(Accelerator accelerator)
    {
        if (OperatingSystem.IsBrowser())
        {
            var (_, source) = await LtxHttp();
            await using var vs = await source.OpenAsync("", "ltx_vae_f16.safetensors");
            using var empty = System.Text.Json.JsonDocument.Parse("{}");
            return await GpuWeights.LoadAsync(accelerator, vs, empty.RootElement, "ltx_vae_f16.safetensors");
        }
        var path = Path.Combine(LtxDir, "ltx_vae_f16.safetensors");
        if (!File.Exists(path)) throw new UnsupportedTestException($"LTX fixtures not found in {LtxDir} (set LTX_DIR)");
        return GpuWeights.LoadFile(accelerator, path);
    }

    /// <summary>
    /// Tiled decodes against the one-pass decode of the same latent, from every checkpoint (2, 1, 0, and the latent itself) with cuts in time and space through the core of the clip,
    /// the whole-frame slab path (no gather) and the automatic plan returning device frames in several buffers. Each forced plan must match the one pass (max |d| &lt;= 1e-5 of values
    /// in [-1, 1]; CUDA: bit-identical); the same plan with every halo one cell short must NOT (more than 10x the full halo's difference: the halo is as deep as it has to be and
    /// the comparison can see a cut).
    /// </summary>
    [TestMethod(Timeout = 3600000, Category = "HeavyModel")]
    public async Task Ltx_VaeDecode_TiledMatchesOnePass() => await RunTest(async accelerator =>
    {
        if (accelerator.AcceleratorType is AcceleratorType.WebGL or AcceleratorType.Wasm or AcceleratorType.CPU or AcceleratorType.Velocity)
            throw new UnsupportedTestException("the LTX VAE at these sizes runs on CUDA / OpenCL / WebGPU");
        using var weights = await LtxVaeWeights(accelerator);
        using var vae = new LtxVae(accelerator, weights);
        var report = new List<string>();
        bool ok = true;
        // (start checkpoint, latent Fz x h x w, tiles T x Y x X): each with a cut that the halo must cover
        var cases = new (int S, int Fz, int H, int W, int TT, int TY, int TX)[]
        {
            (2, 6, 5, 7, 2, 2, 2),         // checkpoint 2 grid 21 x 20 x 28: cuts in time and space
            (2, 6, 5, 7, 2, 1, 1),         // whole-frame slabs: read in place, no gather
            (1, 12, 12, 12, 2, 2, 2),      // checkpoint 1 grid 23 x 24 x 24
            (0, 2, 24, 24, 1, 2, 2),       // checkpoint 0 (latent grid) 2 x 24 x 24: space
            (-1, 2, 46, 46, 1, 2, 2),      // from the latent itself: conv_in and the mid block tiled too
        };
        foreach (var c in cases)
        {
            var latent = LtxPipeline.Gaussian(128L * c.Fz * c.H * c.W, 1234 + c.S);
            vae.PlanOverride = null;
            var sw = System.Diagnostics.Stopwatch.StartNew();
            var one = await vae.DecodeAsync(latent, c.Fz, c.H, c.W);
            double oneMs = sw.Elapsed.TotalMilliseconds;
            if (vae.LastPlan!.Tiled) throw new Exception($"the reference decode of {c} was tiled: {vae.LastPlan}");
            var (h0, h1, hs) = LtxDecodeTiling.Halos(c.S);
            LtxDecodePlan Forced(int d) => new(true, c.S, c.TT, c.TY, c.TX, Math.Max(0, h0 - d), Math.Max(0, h1 - d), Math.Max(0, hs - d), 0, 0, 0, 0);
            vae.PlanOverride = Forced(0);
            sw.Restart();
            var tiled = await vae.DecodeAsync(latent, c.Fz, c.H, c.W);
            double tiledMs = sw.Elapsed.TotalMilliseconds;
            vae.PlanOverride = Forced(1);
            var shortHalo = await vae.DecodeAsync(latent, c.Fz, c.H, c.W);
            vae.PlanOverride = null;
            var m = WanCompare(tiled, one); var n = WanCompare(shortHalo, one);
            long differ = 0; for (long i = 0; i < one.Length; i++) if (tiled[i] != one[i]) differ++;
            // the halo one cell short must change the core (a cut's spoiled cells reach it): measured on CUDA 1.3e-5 .. 2.4e-4, attenuated through the layers after
            // the cut, so the bar is "differs, and by more than any rounding the full halo shows" (CUDA: tiles bit-identical, 0 values differ)
            bool pass = m.MaxAbs <= 1e-5 && n.MaxAbs > 0 && n.MaxAbs > 10 * m.MaxAbs;
            ok &= pass;
            report.Add($"from checkpoint {c.S}, latent {c.Fz}x{c.H}x{c.W} ({8 * (c.Fz - 1) + 1} frames {32 * c.W}x{32 * c.H}), {c.TT}x{c.TY}x{c.TX} tiles, halo {h0}/{h1}/{hs}: " +
                $"max |d| {m.MaxAbs:E2} ({differ} of {one.Length} values differ), one cell short {n.MaxAbs:E2}; one pass {oneMs:F0} ms, tiled {tiledMs:F0} ms{(pass ? "" : " FAIL")}");
        }
        // two-level (12-10, Plans/ltx-decode-two-level-tiling-2026-12-10.md): the prefix whole to checkpoint p, then p -> s in tiles whose cores fill a checkpoint store of whole-frame
        // parts, then the stage tiles from s (reading boxes across parts). Grids big enough that the prefix tiles cut in time and space; the store in several parts.
        var twoLevel = new (int S, int P, int Fz, int H, int W, int TT, int TY, int TX, int PT, int PY, int PX, int PerPart)[]
        {
            (2, 1, 12, 10, 10, 2, 2, 2, 2, 2, 2, 10),  // checkpoint 1 grid 23 x 20 x 20 -> checkpoint 2 45 x 40 x 40 in parts of 10 frames
            (1, 0, 16, 16, 16, 2, 2, 2, 2, 2, 2, 9),   // checkpoint 0 grid 16 x 16 x 16 -> checkpoint 1 31 x 32 x 32 in parts of 9 frames
        };
        try
        {
            foreach (var c in twoLevel)
            {
                // the browser keeps three host copies of each decode in the .NET heap: the 95M-value case runs on desktop backends only (12-10, run 70: Out of memory in Chrome)
                if (OperatingSystem.IsBrowser() && 8L * (c.Fz - 1) * 32 * c.H * 32 * c.W * 3 > 40_000_000) { report.Add($"two-level case {c} skipped in the browser (heap)"); continue; }
                var latent = LtxPipeline.Gaussian(128L * c.Fz * c.H * c.W, 4321 + c.S);
                vae.PlanOverride = null; vae.StoreFramesPerPart = null;
                var one = await vae.DecodeAsync(latent, c.Fz, c.H, c.W);
                if (vae.LastPlan!.Tiled) throw new Exception($"the reference decode of {c} was tiled: {vae.LastPlan}");
                var (h0, h1, hs) = LtxDecodeTiling.Halos(c.S);
                var (p0, p1, ps) = LtxDecodeTiling.Halos(c.P, c.S, false);
                LtxDecodePlan Two(int d) => new(true, c.S, c.TT, c.TY, c.TX, h0, h1, hs, 0, 0, 0, 0, c.PT, c.PY, c.PX, Math.Max(0, p0 - d), Math.Max(0, p1 - d), Math.Max(0, ps - d), c.P);
                vae.StoreFramesPerPart = c.PerPart;
                vae.PlanOverride = Two(0);
                var sw = System.Diagnostics.Stopwatch.StartNew();
                var tiled = await vae.DecodeAsync(latent, c.Fz, c.H, c.W);
                double tiledMs = sw.Elapsed.TotalMilliseconds;
                vae.PlanOverride = Two(1);
                var shortHalo = await vae.DecodeAsync(latent, c.Fz, c.H, c.W);
                vae.PlanOverride = null;
                var m = WanCompare(tiled, one); var n = WanCompare(shortHalo, one);
                long differ = 0; for (long i = 0; i < one.Length; i++) if (tiled[i] != one[i]) differ++;
                bool pass = m.MaxAbs <= 1e-5 && n.MaxAbs > 0 && n.MaxAbs > 10 * m.MaxAbs;
                ok &= pass;
                report.Add($"two-level: whole to checkpoint {c.P}, {c.PT}x{c.PY}x{c.PX} prefix tiles (halo {p0}/{p1}/{ps}) to checkpoint {c.S} in parts of {c.PerPart} frames, then {c.TT}x{c.TY}x{c.TX} tiles; " +
                    $"latent {c.Fz}x{c.H}x{c.W}: max |d| {m.MaxAbs:E2} ({differ} of {one.Length} values differ), prefix halo one cell short {n.MaxAbs:E2}; tiled {tiledMs:F0} ms{(pass ? "" : " FAIL")}");
            }
            // the planner's own two-level plan: latent 12 x 10 x 10 under a 200 MiB budget (offline PlanFor: whole to checkpoint 1, 4 x 2 x 2 prefix tiles, 12 x 2 x 7 stage tiles)
            {
                var latent = LtxPipeline.Gaussian(128L * 12 * 10 * 10, 777);
                vae.PlanOverride = null; vae.StoreFramesPerPart = null; vae.MemoryBudgetBytes = null;
                var one = await vae.DecodeAsync(latent, 12, 10, 10);
                if (vae.LastPlan!.Tiled) throw new Exception($"the reference decode was tiled: {vae.LastPlan}");
                vae.MemoryBudgetBytes = 200L << 20;
                var auto = await vae.DecodeAsync(latent, 12, 10, 10);
                var plan = vae.LastPlan!;
                vae.MemoryBudgetBytes = null;
                long differ = 0; for (long i = 0; i < one.Length; i++) if (auto[i] != one[i]) differ++;
                bool pass = plan.Tiled && plan.PrefixTiled && differ == 0;
                ok &= pass;
                report.Add($"automatic two-level under a 200 MiB budget: {plan}: {differ} of {one.Length} values differ{(pass ? "" : " FAIL")}");
            }
        }
        finally { vae.PlanOverride = null; vae.StoreFramesPerPart = null; vae.MemoryBudgetBytes = null; }
        // the automatic plan under a small buffer limit, frames returned on the device in several buffers
        {
            int Fz = 6, H = 5, W = 7, frames = 8 * (Fz - 1) + 1, pixels = 32 * H * 32 * W;
            var latent = LtxPipeline.Gaussian(128L * Fz * H * W, 99);
            var one = await vae.DecodeAsync(latent, Fz, H, W);
            var full = vae.LastPlan!;
            long limit = full.LargestBufferBytes / 3 & ~3L;
            vae.MaxBufferBytes = limit;
            vae.MemoryBudgetBytes = 1L << 30;          // the buffer limit is the constraint under test; WebGPU reports no free memory, so the default budget would be 3 x this artificial limit
            var parts = await vae.DecodeDeviceFramePartsAsync(latent, Fz, H, W);
            var plan = vae.LastPlan!;
            vae.MaxBufferBytes = null; vae.MemoryBudgetBytes = null;
            double worst = 0; int f0 = 0; bool sizes = true;
            foreach (var p in parts)
            {
                sizes &= p.LengthInBytes <= limit;
                var got = await p.View.CopyToHostAsync();
                int n = (int)(got.Length / (3L * pixels));
                for (int f = 0; f < n; f++)
                    for (int q = 0; q < pixels; q++)
                        for (int ch = 0; ch < 3; ch++)
                            worst = Math.Max(worst, Math.Abs(got[((long)f * pixels + q) * 3 + ch] - LtxKernels.ToImage01(one[((long)ch * frames + f0 + f) * pixels + q])));
                f0 += n;
                p.Dispose();
            }
            bool pass = plan.Tiled && parts.Count > 1 && sizes && f0 == frames && worst <= 1e-5;
            ok &= pass;
            report.Add($"automatic plan under a {limit >> 20} MiB buffer limit ({full.LargestBufferBytes >> 20} MiB one pass): {plan}; {parts.Count} frame buffers, {f0} frames, max |d| {worst:E2} vs the one-pass frames{(pass ? "" : " FAIL")}");
        }
        LtxLog("VaeDecode tiled " + accelerator.AcceleratorType, report);
        foreach (var l in report) Console.WriteLine("[Ltx] tiled decode " + l);
        if (!ok) throw new Exception("tiled decode: " + string.Join("; ", report));
        return string.Join("; ", report);
    });
}
