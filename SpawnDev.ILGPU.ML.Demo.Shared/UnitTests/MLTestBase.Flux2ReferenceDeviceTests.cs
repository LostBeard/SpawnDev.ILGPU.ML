using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.Flux2;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.ML.Demo.Shared.UnitTests;

public abstract partial class MLTestBase
{
    /// <summary>
    /// <see cref="Flux2ReferencePrep.PrepareDeviceAsync"/> (Lore 12-07: a reference picture given as ComfyUI's IMAGE on the device, not RGBA bytes through the .NET heap) against
    /// <see cref="Flux2ReferencePrep.Prepare"/> on the same picture's bytes: 75x50 (centre crop only: exact) and 1200x1000 (1.2 MP: Lanczos to 1024x1024 of area with 8-bit passes, then the crop:
    /// within one 8-bit level, on at most 0.1 % of the values, where a GPU's fused multiply-add moves an exact half). Same size out; a wrong crop offset or tap table moves whole rows.
    /// </summary>
    [TestMethod(Timeout = 300000)]
    public async Task Flux2_ReferencePrep_Device_MatchesHost() => await RunTest(async accelerator =>
    {
        var rng = new Random(5);
        var report = new List<string>();
        foreach (var (w, h) in new[] { (75, 50), (1200, 1000) })
        {
            var rgba = new byte[w * h * 4];
            for (int y = 0; y < h; y++)                                             // smooth content with noise (a Lanczos test on pure noise is all ringing)
                for (int x = 0; x < w; x++)
                    for (int c = 0; c < 4; c++)
                        rgba[(y * w + x) * 4 + c] = (byte)Math.Clamp(128 + 100 * Math.Sin(x * 0.05 + c) * Math.Cos(y * 0.03) + rng.Next(-20, 21), 0, 255);
            var img = new float[w * h * 3];
            for (int p = 0; p < w * h; p++) for (int c = 0; c < 3; c++) img[p * 3 + c] = rgba[p * 4 + c] / 255f;
            var (want, tw, th) = Flux2ReferencePrep.Prepare(new Flux2ReferenceImage(w, h, rgba));
            using var imgDev = accelerator.Allocate1D(img);
            var (chw, dw, dh) = await Flux2ReferencePrep.PrepareDeviceAsync(accelerator, Flux2ReferenceImage.FromDevice(imgDev.View, w, h));
            float[] got;
            using (chw)
            {
                got = await chw.View.CopyToHostAsync();
                // prepared before the run: the same picture size as for the picture itself, and only for planes that can be prepared ones
                var early = Flux2ReferenceImage.FromPrepared(chw.View, dw, dh);
                Ur_Expect(early.Planes != null && Flux2ReferencePrep.PreparedSize(early.Width, early.Height) == Flux2ReferencePrep.PreparedSize(w, h), $"{w}x{h}: prepared early the picture would be {early.Width}x{early.Height}");
                foreach (var (bw, bh) in new[] { (dw, dh - 16), (dw - 8, dh), (0, 0), (w, h), (dw / 8, dh * 8) })      // the last: as many values, but no side a prepared picture can have
                {
                    bool refused = false; try { Flux2ReferenceImage.FromPrepared(chw.View, bw, bh); } catch (ArgumentException) { refused = true; }
                    Ur_Expect(refused, $"{w}x{h}: planes of {dw}x{dh} were taken for {bw}x{bh}");
                }
            }
            Ur_Expect(dw == tw && dh == th && got.Length == want.Length, $"{w}x{h}: device {dw}x{dh}, host {tw}x{th}");
            long differ = 0; double worst = 0;
            for (int i = 0; i < want.Length; i++) { double d = Math.Abs(got[i] - want[i]); if (d > 0) { differ++; worst = Math.Max(worst, d); } }
            bool resized = (long)w * h > Flux2ReferencePrep.MaxArea;
            report.Add($"{w}x{h} -> {tw}x{th}{(resized ? " (Lanczos)" : "")}: {differ} of {want.Length} values differ, max |d| {worst:E2}");
            bool pass = resized ? worst <= 2.0 / 255 + 1e-6 && differ <= want.Length / 1000 : differ == 0;
            if (!pass) throw new Exception("the device reference prep differs from the host's: " + string.Join("; ", report));
        }
        Console.WriteLine("[Flux2] reference prep device " + accelerator.AcceleratorType + ": " + string.Join("; ", report));
        return string.Join("; ", report);
    });
}
