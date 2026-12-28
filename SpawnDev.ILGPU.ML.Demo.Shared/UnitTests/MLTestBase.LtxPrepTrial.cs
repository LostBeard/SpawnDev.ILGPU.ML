using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.Ltx;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.ML.Demo.Shared.UnitTests;

public abstract partial class MLTestBase
{
    // NOT TO COMMIT: clips from the pictures in LTX_PREP_DIR (NAME.rgb and NAME.h264.rgb, 704 x 480), unprepared, with our preparation and with the reference's real H.264 frame, three seeds
    [TestMethod(Timeout = 3600000, Category = "HeavyModel")]
    public async Task LtxPrepTrial_Clips() => await RunTest(async accelerator =>
    {
        string dir = Environment.GetEnvironmentVariable("LTX_PREP_DIR") ?? "";
        if (accelerator.AcceleratorType != AcceleratorType.Cuda || !Directory.Exists(dir)) throw new UnsupportedTestException("a trial: CUDA, with LTX_PREP_DIR");
        const int W = 704, H = 480, Frames = 25; using var pipe = new LtxPipeline(accelerator, LtxPaths.InFolder(LtxDir)) { KeepLoaded = true }; var lines = new List<string>();
        foreach (var line in File.ReadAllLines(Path.Combine(dir, "prompts.txt")))
        {
            var (name, prompt) = (line[..line.IndexOf('|')], line[(line.IndexOf('|') + 1)..]); byte[] plain = File.ReadAllBytes(Path.Combine(dir, name + ".rgb")), h264 = File.ReadAllBytes(Path.Combine(dir, name + ".h264.rgb"));
            foreach (int seed in new[] { 7, 42, 1234 })
                foreach (var (how, rgb, loss) in new (string, byte[], int?)[] { ("none", plain, 0), ("ours", plain, null), ("h264", h264, 0) })
                {
                    var clock = System.Diagnostics.Stopwatch.StartNew();
                    var video = await pipe.GenerateAsync(new LtxRequest { Prompt = prompt, Width = W, Height = H, Frames = Frames, Seed = seed, Conditions = [new LtxCondition { Rgb = rgb, Width = W, Height = H, Compression = loss }] });
                    byte[] first = video.GetFrameRgba(0), half = video.GetFrameRgba(Frames / 2), last = video.GetFrameRgba(Frames - 1); double moved = 0, step = 0; byte[] before = first;
                    for (int f = 1; f < Frames; f++) { var now = video.GetFrameRgba(f); double s = 0; for (int i = 0; i < now.Length; i++) s += Math.Abs(now[i] - before[i]); step += s / (3.0 * W * H); before = now; }
                    for (int i = 0; i < first.Length; i++) moved += Math.Abs(first[i] - last[i]);
                    foreach (var (f, p) in new[] { (0, first), (Frames / 2, half), (Frames - 1, last) }) File.WriteAllBytes(Path.Combine(dir, $"out-{name}-{seed}-{how}-{f}.rgba"), p);
                    lines.Add($"{name} seed {seed} {how}: first to last {moved / (3.0 * W * H):F1}, a frame {step / (Frames - 1):F2} ({clock.Elapsed.TotalSeconds:F0} s)"); Console.WriteLine("[LtxPrep] " + lines[^1]);
                }
        }
        File.WriteAllLines(Path.Combine(dir, "result.txt"), lines); return string.Join("; ", lines);
    });
}
