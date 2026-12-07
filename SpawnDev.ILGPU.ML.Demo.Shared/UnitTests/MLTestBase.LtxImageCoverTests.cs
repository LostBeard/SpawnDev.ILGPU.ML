using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.Ltx;
using SpawnDev.ILGPU.ML.Wan;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.ML.Demo.Shared.UnitTests;

public abstract partial class MLTestBase
{
    /// <summary>
    /// <see cref="LtxKernels.ImageCover"/> (an LTX condition given as ComfyUI's IMAGE on the device, Lore 12-07: no picture through the .NET heap) against the host path it replaces,
    /// <see cref="Wan22Pipeline.PrepareImage"/> on the same picture as bytes: two pictures (a clip of 2) cropped wide and tall, both frames. The host works in double on bytes, the device in
    /// float on 0..1 with float sample coordinates (~1e-5 px at these sizes), so they agree to 5e-5 on [-1, 1]; a wrong crop offset, axis or frame stride moves pixels by whole steps
    /// (red check: ox and oy swapped fails).
    /// </summary>
    [TestMethod(Timeout = 120000)]
    public async Task Ltx_ImageCover_MatchesPrepareImage() => await RunTest(async accelerator =>
    {
        var lk = new LtxKernels(accelerator);
        var rng = new Random(3);
        var report = new List<string>();
        foreach (var (w, h, outW, outH) in new[] { (37, 23, 64, 32), (23, 37, 64, 32), (50, 50, 32, 96) })
        {
            const int frames = 2;
            var rgb = new byte[frames * w * h * 3];
            rng.NextBytes(rgb);
            var img = new float[rgb.Length];
            for (int i = 0; i < img.Length; i++) img[i] = rgb[i] / 255f;
            using var imgDev = accelerator.Allocate1D(img);
            using var o = accelerator.Allocate1D<float>(3L * frames * outH * outW);
            lk.ImageCover(imgDev.View, o.View, w, h, outW, outH, frames);
            await accelerator.SynchronizeAsync();
            var got = await o.View.CopyToHostAsync();
            double worst = 0;
            long plane = (long)outH * outW;
            for (int f = 0; f < frames; f++)
            {
                var want = Wan22Pipeline.PrepareImage(rgb.AsSpan(f * w * h * 3, w * h * 3).ToArray(), w, h, outW, outH);   // [3, outH, outW]
                for (int c = 0; c < 3; c++)
                    for (long q = 0; q < plane; q++)
                        worst = Math.Max(worst, Math.Abs(got[((long)c * frames + f) * plane + q] - want[c * plane + q]));
            }
            report.Add($"{w}x{h} -> {outW}x{outH}: max |d| {worst:E2}");
            if (!(worst <= 5e-5)) throw new Exception("the device cover resize differs from PrepareImage: " + string.Join("; ", report));
        }
        Console.WriteLine("[Ltx] image cover " + accelerator.AcceleratorType + ": " + string.Join("; ", report));
        return string.Join("; ", report);
    });
}
