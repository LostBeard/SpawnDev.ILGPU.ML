using ILGPU;
using ILGPU.Runtime;

namespace SpawnDev.ILGPU.ML.DepthAnything3;

using FV = ArrayView1D<float, Stride1D.Dense>;

/// <summary>
/// ComfyUI's DA3Render (a black box, its rules fitted on Lore's runs 17 and 18) over depth / sky buffers already on the device: it needs only the accelerator,
/// not the model (SpawnGen's DA3Render node runs after the inference node, which may have evicted the model). Outputs are ComfyUI IMAGEs [H, W, 3] in [0, 1].
/// Kernels load on first use.
/// </summary>
public sealed class Da3Renderer
{
    private readonly Accelerator _acc;

    /// <summary>A renderer on <paramref name="accelerator"/> (the application's: never disposed here).</summary>
    public Da3Renderer(Accelerator accelerator) => _acc = accelerator;

    // ---- renders (ComfyUI's DA3Render, a black box fitted on run 17); out [H, W, 3] in [0, 1] (ComfyUI IMAGE) ----

    /// <summary>The sky threshold of DA3Render's sky clip (MEASURED run 18: every pixel at &gt;= 0.3 is clipped, none below).</summary>
    public const float SkyThreshold = 0.3f;

    // torch.quantile's linear rule on sorted values
    private static float Quantile(List<float> sorted, double q)
    {
        double pos = q * (sorted.Count - 1); int lo = (int)pos; float f = (float)(pos - lo);
        return lo + 1 < sorted.Count ? sorted[lo] + (sorted[lo + 1] - sorted[lo]) * f : sorted[lo];
    }
    // the depth's non-sky values sorted (all of them without a sky), and how many pixels are sky
    private static async Task<(List<float> NonSky, int SkyCount)> NonSkySorted(FV depth, FV? sky)
    {
        var d = await depth.CopyToHostAsync();
        var s = sky.HasValue ? await sky.Value.CopyToHostAsync() : null;
        var rest = new List<float>(d.Length);
        for (int i = 0; i < d.Length; i++) if (s == null || s[i] < SkyThreshold) rest.Add(d[i]);
        rest.Sort();
        return (rest, d.Length - rest.Count);
    }

    /// <summary>
    /// min_max: 1 - (d - min) / (max - min), grey (MEASURED: rms 2e-8 against run 17 and both pictures of run 18). With <paramref name="skyClip"/> (the sky output):
    /// sky depth (&gt;= <see cref="SkyThreshold"/>) is first set to the non-sky 0.99 quantile, and min / max taken over that (run 18 A: rms 2e-8 off the sky; on
    /// it ComfyUI's value comes from a random sample of the quantile, see <see cref="RenderV2Async"/>). <paramref name="turbo"/>: depth_colored with min_max, the
    /// value through the Turbo colour map (MEASURED run 19: rms 2.7e-6; with the sky clip 2.9e-6 off the sky).
    /// </summary>
    public async Task RenderMinMaxAsync(FV depth, FV output, int count, FV? skyClip = null, bool turbo = false)
    {
        var (rest, skyN) = await NonSkySorted(depth, skyClip);
        float mn = rest[0], mx = rest[^1], fill = float.NaN;
        if (skyClip.HasValue && skyN > 0 && rest.Count > 0) { fill = Quantile(rest, 0.99); mn = MathF.Min(mn, fill); mx = MathF.Max(mx, fill); }
        Normalize(depth, skyClip ?? depth, output, count, mn, mx, turbo ? 2 : 0, float.IsNaN(fill) ? 0 : 1, fill);   // min_max is already in [0, 1]: mode 2's clip changes nothing
    }

    /// <summary>
    /// v2_style: 1 - clip((d - q01) / (q99 - q01), 0, 1), grey; <paramref name="turbo"/>: that value through the Turbo colour map (Google's polynomial, input and
    /// output clipped to [0, 1]: MEASURED exact on run 18's coloured sky mask, rms 1.4e-6). Given the <paramref name="sky"/> output, the quantiles are those of the
    /// non-sky depth only and the sky (&gt;= <see cref="SkyThreshold"/>) renders 0: ComfyUI's v2_style does that WITH OR WITHOUT its sky-clip option (MEASURED
    /// run 18: its plain and sky-clip v2 renders agree off the sky to their sampling noise, and both are exactly 0 on every pixel at &gt;= 0.3), so pass the sky
    /// whenever the geometry has one. ComfyUI takes its quantiles from a RANDOM sample (run 18: two renders of the same depth differ in 1,246,917 of 1,769,472
    /// values, by up to 6.9e-4): this takes the exact quantiles (torch.quantile's linear rule), so it matches ComfyUI to its own sampling noise (MEASURED: run 17
    /// grey rms 6.7e-5, Turbo 4.2e-4; run 18 2.8e-4 / 3.8e-5).
    /// </summary>
    public async Task RenderV2Async(FV depth, FV output, int count, bool turbo = false, FV? sky = null)
    {
        var (rest, skyN) = await NonSkySorted(depth, sky);
        float q01 = Quantile(rest, 0.01), q99 = Quantile(rest, 0.99);
        bool clip = sky.HasValue && skyN > 0;
        Normalize(depth, sky ?? depth, output, count, q01, q99, turbo ? 2 : 1, clip ? 1 : 0, q99);
    }

    /// <summary>sky_mask: the sky output as is (unclipped; MEASURED rms 0 on run 18), grey, or <paramref name="turbo"/>: Turbo of it (clipped, rms 1.4e-6).</summary>
    public void RenderSkyMask(FV sky, FV output, int count, bool turbo = false)
        => Normalize(sky, sky, output, count, 0f, 1f, turbo ? 4 : 3, 0, 0f);

    private Action<Index1D, FV, FV, FV, float, float, int, int, float>? _norm;
    private void Normalize(FV depth, FV sky, FV output, int count, float lo, float hi, int mode, int skyFill, float fill)
    {
        _norm ??= _acc.LoadAutoGroupedStreamKernel<Index1D, FV, FV, FV, float, float, int, int, float>(NormalizeImpl);
        _norm(count, depth, sky, output, lo, hi, mode, skyFill, fill);
    }
    private static float Turbo(float x, int ch)
    {
        x = MathF.Min(MathF.Max(x, 0f), 1f);
        float x2 = x * x, x3 = x2 * x, x4 = x3 * x, x5 = x4 * x;
        float v = ch == 0 ? 0.13572138f + 4.61539260f * x - 42.66032258f * x2 + 132.13108234f * x3 - 152.94239396f * x4 + 59.28637943f * x5
                : ch == 1 ? 0.09140261f + 2.19418839f * x + 4.84296658f * x2 - 14.18503333f * x3 + 4.27729857f * x4 + 2.82956604f * x5
                : 0.10667330f + 12.64194608f * x - 60.58204836f * x2 + 110.36276771f * x3 - 89.90310912f * x4 + 27.34824973f * x5;
        return MathF.Min(MathF.Max(v, 0f), 1f);
    }
    // three channels. mode 0: 1 - (d - lo) / (hi - lo); 1: the same clipped to [0, 1]; 2: Turbo of mode 1; 3: the value d itself (grey); 4: Turbo of d.
    // skyFill: d := fill where sky >= the threshold, first.
    private static void NormalizeImpl(Index1D idx, FV d, FV sky, FV o, float lo, float hi, int mode, int skyFill, float fill)
    {
        int i = idx;
        float x = d[i];
        if (skyFill != 0 && sky[i] >= SkyThreshold) x = fill;
        float v;
        if (mode >= 3) v = x;
        else
        {
            float t = (x - lo) / (hi - lo);
            if (mode != 0) t = MathF.Min(MathF.Max(t, 0f), 1f);
            v = 1f - t;
        }
        if (mode == 2 || mode == 4) { o[(long)i * 3] = Turbo(v, 0); o[(long)i * 3 + 1] = Turbo(v, 1); o[(long)i * 3 + 2] = Turbo(v, 2); return; }
        o[(long)i * 3] = v; o[(long)i * 3 + 1] = v; o[(long)i * 3 + 2] = v;
    }
}
