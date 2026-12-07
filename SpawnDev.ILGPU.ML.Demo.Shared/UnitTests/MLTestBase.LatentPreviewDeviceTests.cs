using ILGPU;
using ILGPU.Runtime;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.ML.Demo.Shared.UnitTests;

public abstract partial class MLTestBase
{
    /// <summary>
    /// <see cref="LatentPreview.DeviceRenderer"/> (Lore 12-07: the LTX preview read the whole x0 latent back every step, 15.5 MB at 1344x960 x 185) against the host
    /// <see cref="LatentPreview.FrameRgba"/> on x0 = x - sigma v computed on the host: a channel-first latent with one sigma, and a token-major one after 37 extra tokens with a sigma per
    /// latent frame (the conditioned sampler's layout). Every channel within one level (half-to-even vs half-away rounding); a wrong stride, offset or frame sigma moves whole frames.
    /// </summary>
    [TestMethod(Timeout = 120000)]
    public async Task LatentPreview_Device_MatchesHost() => await RunTest(async accelerator =>
    {
        const int C = 128, frames = 3, h = 5, w = 7, hw = h * w, N = frames * hw, extra = 37;
        var rng = new Random(11);
        var preview = LatentPreview.Ltx;
        using var renderer = new LatentPreview.DeviceRenderer(accelerator, preview);
        var report = new List<string>();
        foreach (bool tokenMajor in new[] { false, true })
        {
            int total = tokenMajor ? (extra + N) * C : C * N;
            var x = new float[total]; var v = new float[total];
            for (int i = 0; i < total; i++) { x[i] = (float)(rng.NextDouble() * 4 - 2); v[i] = (float)(rng.NextDouble() * 4 - 2); }
            var sig = tokenMajor ? new[] { 0f, 0.4f, 0.9f } : new[] { 0.6f, 0.6f, 0.6f };
            // the host's x0 [C, N] channel-first
            var x0 = new float[C * N];
            for (int c = 0; c < C; c++)
                for (int n = 0; n < N; n++)
                {
                    long at = tokenMajor ? (long)(extra + n) * C + c : (long)c * N + n;
                    x0[c * N + n] = x[at] - sig[n / hw] * v[at];
                }
            using var xd = accelerator.Allocate1D(x); using var vd = accelerator.Allocate1D(v);
            var got = tokenMajor ? await renderer.FramesRgbaAsync(xd.View, vd.View, sig, hw, 1, C, extra * C) : await renderer.FramesRgbaAsync(xd.View, vd.View, sig, hw, N, 1, 0);
            int worst = 0;
            for (int f = 0; f < frames; f++)
            {
                var want = preview.FrameRgba(x0, frames, h, w, f);
                for (int i = 0; i < want.Length; i++) worst = Math.Max(worst, Math.Abs(want[i] - got[f * hw * 4 + i]));
            }
            report.Add($"{(tokenMajor ? "token-major, per-frame sigma" : "channel-first")}: worst {worst} level(s)");
            if (worst > 1) throw new Exception("the device preview differs from the host's: " + string.Join("; ", report));
        }
        Console.WriteLine("[Ltx] latent preview device " + accelerator.AcceleratorType + ": " + string.Join("; ", report));
        return string.Join("; ", report);
    });
}
