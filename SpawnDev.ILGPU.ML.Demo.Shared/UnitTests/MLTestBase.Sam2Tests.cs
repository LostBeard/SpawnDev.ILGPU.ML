using System.Text.Json;
using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.Pipelines;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.ML.Demo.Shared.UnitTests;

public abstract partial class MLTestBase
{
    /// <summary>
    /// <see cref="Sam2Segmenter"/> (SAM 2.1 hiera-tiny, image mode) against onnxruntime (tools/sam2_reference.py, references/sam2/): a 1024 x 1024
    /// street photo (so preprocessing is only rescale + normalise and a mismatch is the model's), the three encoder feature levels (mean, mean |x|,
    /// first values), then two prompts - one include point on a taxi, include an SUV + exclude the taxi - checked on the IoU scores, the object
    /// score, each mask's positive pixel count and a 32 x 32 sample of its logits; and the output probabilities at the prompt points. Prints the
    /// encode and warm prompt times. Fast lanes. Added 2026-12-01 (SpawnScene: mask the 360 camera operator).
    /// </summary>
    [TestMethod(Timeout = 900000)]
    public async Task Sam2_HieraTiny_MatchesOnnxRuntime() => await RunTest(async accelerator =>
    {
        if (accelerator.AcceleratorType is not (AcceleratorType.Cuda or AcceleratorType.OpenCL or AcceleratorType.WebGPU))
            throw new UnsupportedTestException("the fast lanes (CUDA, OpenCL, WebGPU)");
        var assets = GetHttpClient() ?? throw new UnsupportedTestException("HttpClient not available");
        using var refDoc = JsonDocument.Parse(await assets.GetStringAsync("references/sam2/street_1024.json"));
        var root = refDoc.RootElement;
        var png = await assets.GetByteArrayAsync("references/sam2/street_1024.png");
        var (w, h) = Preprocessing.PngDecoder.GetDimensions(png);
        var bytes = Preprocessing.PngDecoder.DecodePixels(png) ?? throw new Exception("street_1024.png must be an 8-bit non-interlaced PNG");
        var packed = new int[w * h];
        Buffer.BlockCopy(bytes, 0, packed, 0, packed.Length * 4);   // RGBA bytes -> R in the low byte

        using var modelHttp = new System.Net.Http.HttpClient { Timeout = System.Threading.Timeout.InfiniteTimeSpan };
        var sw = System.Diagnostics.Stopwatch.StartNew();
        using var sam = await Sam2Segmenter.CreateFromHubAsync(accelerator, new SpawnDev.ILGPU.ML.Hub.HttpClientModelSource(modelHttp));
        var notes = new List<string> { $"{accelerator.AcceleratorType}: load {sw.Elapsed.TotalSeconds:F1} s" };
        var failures = new List<string>();
        async Task<float[]> Host(ArrayView1D<float, Stride1D.Dense> v, long offset, int n)
        {
            using var c = accelerator.Allocate1D<float>(n);
            c.View.CopyFrom(v.SubView(offset, n));
            return await c.CopyToHostAsync<float>(0, n);
        }

        using var rgba = accelerator.Allocate1D(packed);
        (await sam.EncodeAsync(rgba.View, w, h)).Dispose();   // cold: kernels compile
        sw.Restart();
        using var emb = await sam.EncodeAsync(rgba.View, w, h);
        await accelerator.SynchronizeAsync();
        notes.Add($"encode {sw.Elapsed.TotalMilliseconds:F0} ms (warm)");

        // encoder levels
        var refLevels = root.GetProperty("embeddings").EnumerateArray().ToArray();
        if (emb.LevelCount != refLevels.Length) failures.Add($"{emb.LevelCount} feature levels, reference has {refLevels.Length}");
        for (int i = 0; i < Math.Min(emb.LevelCount, refLevels.Length); i++)
        {
            var shape = refLevels[i].GetProperty("shape").EnumerateArray().Select(e => e.GetInt32()).ToArray();
            if (!emb.LevelShape(i).SequenceEqual(shape)) { failures.Add($"level {i} shape [{string.Join(",", emb.LevelShape(i))}], want [{string.Join(",", shape)}]"); continue; }
            int n = shape.Aggregate(1, (a, b) => a * b);
            var got = await Host(emb.Level(i), 0, n);
            double mean = got.Average(v => (double)v), meanAbs = got.Average(v => Math.Abs((double)v));
            double wantMeanAbs = refLevels[i].GetProperty("meanAbs").GetDouble(), wantMean = refLevels[i].GetProperty("mean").GetDouble();
            var first = refLevels[i].GetProperty("first").EnumerateArray().Select(e => (float)e.GetDouble()).ToArray();
            double worst = 0; for (int k = 0; k < first.Length; k++) worst = Math.Max(worst, Math.Abs(got[k] - first[k]));
            notes.Add($"L{i} meanAbs {meanAbs:F4}/{wantMeanAbs:F4} first64 max|d| {worst:G3}");
            if (Math.Abs(meanAbs - wantMeanAbs) > 0.01 * wantMeanAbs || Math.Abs(mean - wantMean) > 0.01 * wantMeanAbs || worst > 0.02 * wantMeanAbs + 1e-3)
                failures.Add($"level {i}: meanAbs {meanAbs:G5} vs {wantMeanAbs:G5}, mean {mean:G5} vs {wantMean:G5}, first-64 max |d| {worst:G3}");
        }

        // prompts
        using var probs = accelerator.Allocate1D<float>((long)Sam2Segmenter.MaskCount * w * h);
        using var lowRes = accelerator.Allocate1D<float>(Sam2Segmenter.MaskCount * Sam2Segmenter.MaskSize * Sam2Segmenter.MaskSize);
        foreach (var p in root.GetProperty("prompts").EnumerateArray())
        {
            string name = p.GetProperty("name").GetString()!;
            var pts = p.GetProperty("points").EnumerateArray().Zip(p.GetProperty("labels").EnumerateArray(),
                (pt, l) => new Sam2Point((float)pt[0].GetDouble(), (float)pt[1].GetDouble(), l.GetInt32() == 1)).ToList();
            await sam.PredictAsync(emb, pts, probs.View, lowResLogits: lowRes.View);   // cold
            sw.Restart();
            var pred = await sam.PredictAsync(emb, pts, probs.View, lowResLogits: lowRes.View);
            double predMs = sw.Elapsed.TotalMilliseconds;
            var wantIou = p.GetProperty("iou").EnumerateArray().Select(e => (float)e.GetDouble()).ToArray();
            float wantObj = (float)p.GetProperty("objectScore").GetDouble();
            var wantPos = p.GetProperty("positive").EnumerateArray().Select(e => e.GetInt32()).ToArray();
            var grids = p.GetProperty("grid").EnumerateArray().Select(g => g.EnumerateArray().Select(e => (float)e.GetDouble()).ToArray()).ToArray();
            var logits = await Host(lowRes.View, 0, Sam2Segmenter.MaskCount * 256 * 256);
            for (int k = 0; k < Sam2Segmenter.MaskCount; k++)
            {
                if (Math.Abs(pred.IouScores[k] - wantIou[k]) > 0.02) failures.Add($"{name} mask {k}: IoU {pred.IouScores[k]:F3}, onnxruntime {wantIou[k]:F3}");
                int pos = 0; for (int i = 0; i < 256 * 256; i++) if (logits[k * 65536 + i] > 0) pos++;
                if (Math.Abs(pos - wantPos[k]) > Math.Max(4, 0.03 * wantPos[k])) failures.Add($"{name} mask {k}: {pos} positive pixels, onnxruntime {wantPos[k]}");
                double worst = 0; int signAgree = 0;
                for (int gy = 0; gy < 32; gy++)
                    for (int gx = 0; gx < 32; gx++)
                    {
                        float g = logits[k * 65536 + gy * 8 * 256 + gx * 8], r = grids[k][gy * 32 + gx];
                        worst = Math.Max(worst, Math.Abs(g - r));
                        if ((g > 0) == (r > 0)) signAgree++;
                    }
                if (signAgree < 1014 || worst > 0.5) failures.Add($"{name} mask {k}: logit grid max |d| {worst:F3}, sign agreement {signAgree}/1024");
                if (k == 0) notes.Add($"{name}: IoU [{string.Join(", ", pred.IouScores.Select(v => v.ToString("F3")))}] vs [{string.Join(", ", wantIou.Select(v => v.ToString("F3")))}], obj {pred.ObjectScore:F2}/{wantObj:F2}, grid max|d| {worst:F3}, prompt {predMs:F0} ms (warm)");
            }
            if (Math.Abs(pred.ObjectScore - wantObj) > 0.1 + 0.02 * Math.Abs(wantObj)) failures.Add($"{name}: object score {pred.ObjectScore:F3}, onnxruntime {wantObj:F3}");
            // the output probabilities at the input resolution: inside at the include point, outside at the exclude point (best mask)
            int best = pred.BestMask;
            foreach (var pt in pts)
            {
                var v = (await Host(probs.View, (long)best * w * h + (int)pt.Y * w + (int)pt.X, 1))[0];
                if (pt.Include ? v < 0.5f : v > 0.5f) failures.Add($"{name}: probability {v:F3} at the {(pt.Include ? "include" : "exclude")} point ({pt.X}, {pt.Y}) of the best mask {best}");
            }
        }
        Console.WriteLine($"[SAM2] {string.Join(" | ", notes)}");
        if (failures.Count > 0) throw new Exception(string.Join(" | ", failures));
        return string.Join(" | ", notes);
    });
}
