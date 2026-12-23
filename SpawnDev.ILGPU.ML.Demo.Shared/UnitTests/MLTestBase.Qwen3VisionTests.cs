using System.Text.Json;
using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.Kernels;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.ML.Demo.Shared.UnitTests;

public abstract partial class MLTestBase
{
    // Pictures for Qwen4: the vision tower (Pipelines.Qwen3VisionEncoder) on test-models/qwen3vision-tiny.gguf, two blocks with the real tower's heads of 72. The expected rows come from numpy
    // (tools/qwen4exp-ref/make_tiny_vision.py); the same numpy code agrees with llama.cpp on the real tower.

    /// <summary>The tower's rows for a wide and a tall picture, one after the other through one session, so that nothing of the first one's shape stays.</summary>
    [TestMethod(Timeout = 300000)]
    public async Task Qwen3Vision_Tower_MatchesReference() => await RunTest(async accelerator =>
    {
        var http = GetHttpClient() ?? throw new UnsupportedTestException("HttpClient not available");
        var bytes = await http.GetByteArrayAsync("test-models/qwen3vision-tiny.gguf");
        var expected = JsonDocument.Parse(await http.GetStringAsync("test-models/qwen3vision-tiny.expected.json")).RootElement;
        using var tower = await Pipelines.Qwen3VisionEncoder.CreateAsync(accelerator, new MemoryStream(bytes));
        if (tower.Width != expected.GetProperty("tokenWidth").GetInt32() || tower.Block != 32) throw new Exception($"width {tower.Width}, block {tower.Block}");
        double worst = 0; int tokens = 0;
        foreach (var picture in expected.GetProperty("pictures").EnumerateArray())
        {
            int width = picture.GetProperty("width").GetInt32(), height = picture.GetProperty("height").GetInt32(); var want = picture.GetProperty("out").EnumerateArray().Select(v => v.GetSingle()).ToArray();
            using var encoded = await tower.EncodeExactAsync(Convert.FromBase64String(picture.GetProperty("rgb").GetString()!), width, height);
            var (rows, tokenRows, tokenColumns) = (encoded.Rows, encoded.TokenRows, encoded.TokenColumns);
            if (tokenRows != height / 32 || tokenColumns != width / 32 || rows.Length != want.Length) throw new Exception($"{width} x {height}: {tokenRows} x {tokenColumns} tokens, {rows.Length} values, expected {want.Length}");
            var got = await rows.CopyToHostAsync(); tokens += tokenRows * tokenColumns;
            for (int i = 0; i < want.Length; i++)
            {
                double d = Math.Abs(got[i] - want[i]); worst = Math.Max(worst, d);
                if (!(d < 2e-5)) throw new Exception($"{width} x {height}, token {i / tower.Width}, value {i % tower.Width}: {got[i]}, expected {want[i]}");
            }
        }
        Console.WriteLine($"[qwen3 vision] {accelerator.AcceleratorType}: {tokens} tokens match the reference, largest error {worst:E2}");
    });

    /// <summary>
    /// A picture's size and its pixels in that size: transformers' smart_resize for wide, tall, tiny and huge pictures, and torchvision's bicubic filter for smaller, larger and mixed sizes. Few values may be one or
    /// two levels off: its weights are 16-bit whole numbers. (Going down before across would be up to 8 off, in every second value.)
    /// </summary>
    [TestMethod(Timeout = 300000)]
    public async Task Qwen3Vision_Resize_MatchesTheOriginal() => await RunTest(async accelerator =>
    {
        var http = GetHttpClient() ?? throw new UnsupportedTestException("HttpClient not available");
        var expected = JsonDocument.Parse(await http.GetStringAsync("test-models/qwen3vision-resize.expected.json")).RootElement;
        foreach (var row in expected.GetProperty("sizes").EnumerateArray())
        {
            var v = row.EnumerateArray().Select(e => e.GetInt64()).ToArray(); var got = Pipelines.Qwen3VisionEncoder.FitSize((int)v[0], (int)v[1], 32, v[2], v[3]);
            if (got != ((int)v[4], (int)v[5])) throw new Exception($"{v[0]} x {v[1]} within {v[2]} to {v[3]} pixels: {got.Width} x {got.Height}, the original gives {v[4]} x {v[5]}");
        }
        using var tower = await Pipelines.Qwen3VisionEncoder.CreateAsync(accelerator, new MemoryStream(await http.GetByteArrayAsync("test-models/qwen3vision-tiny.gguf")));
        int width = expected.GetProperty("width").GetInt32(), height = expected.GetProperty("height").GetInt32(); var picture = Convert.FromBase64String(expected.GetProperty("rgb").GetString()!); var report = new List<string>();
        using var source = accelerator.Allocate1D(Packed(picture, 255)); static byte[] Bytes(int[] pixels) => pixels.SelectMany(p => new[] { (byte)p, (byte)(p >> 8), (byte)(p >> 16) }).ToArray();
        foreach (var r in expected.GetProperty("resized").EnumerateArray())
        {
            int w = r.GetProperty("width").GetInt32(), h = r.GetProperty("height").GetInt32(); var want = Convert.FromBase64String(r.GetProperty("rgb").GetString()!); using var sized = await tower.ResizeAsync(source.View, width, height, w, h); var got = Bytes(await sized.CopyToHostAsync<int>(0, sized.Length));
            int off = 0;
            for (int i = 0; i < want.Length; i++)
            {
                int d = Math.Abs(got[i] - want[i]); if (d > 0) off++;
                if (d > 2) throw new Exception($"{w} x {h}: pixel {i / 3 % w}, {i / 3 / w}, channel {i % 3} is {got[i]}, torchvision gives {want[i]}");
            }
            if (off > want.Length / 100) throw new Exception($"{w} x {h}: {off} of {want.Length} values are off");
            report.Add($"{w} x {h}: {off} of {want.Length}");
        }
        // a picture of any size goes through: resized, and as many tokens as its size says
        tower.MinPixels = 1024; using var encoded = await tower.EncodeAsync(picture, width, height); var (fitW, fitH) = tower.FitSize(width, height);
        if (encoded.TokenColumns != fitW / 32 || encoded.TokenRows != fitH / 32) throw new Exception($"{encoded.TokenRows} x {encoded.TokenColumns} tokens for {fitW} x {fitH}");
        Console.WriteLine($"[qwen3 vision] {accelerator.AcceleratorType}: values off torchvision's by a level or two: {string.Join(", ", report)}");
    });

    private static int[] Packed(byte[] rgb, int alpha) => Enumerable.Range(0, rgb.Length / 3).Select(i => rgb[3 * i] | rgb[3 * i + 1] << 8 | rgb[3 * i + 2] << 16 | alpha << 24).ToArray();

    /// <summary>
    /// A picture is the same picture whichever way it comes in: RGB bytes, packed RGBA on the host, on the device, and in a browser a JS typed array. Same rows to the bit and same key, with and without a resize, whatever
    /// alpha says. One level of one channel of one pixel, two rows swapped, or the same pixels in another shape: another key, or a prompt would be answered with the wrong picture's prefix.
    /// </summary>
    [TestMethod(Timeout = 300000)]
    public async Task Qwen3Vision_EveryWayIn_IsTheSamePicture() => await RunTest(async accelerator =>
    {
        var http = GetHttpClient() ?? throw new UnsupportedTestException("HttpClient not available");
        using var tower = await Pipelines.Qwen3VisionEncoder.CreateAsync(accelerator, new MemoryStream(await http.GetByteArrayAsync("test-models/qwen3vision-tiny.gguf"))); tower.MinPixels = 1024; int ways = 0;
        foreach (var (width, height) in new[] { (96, 64), (70, 45) })       // as it is, and resized
        {
            var rnd = new Random(width); var rgb = new byte[3 * width * height]; rnd.NextBytes(rgb); bool same = tower.FitSize(width, height) == (width, height);
            if (same != (width == 96)) throw new Exception($"{width} x {height}: the test wants one size that stays and one that does not");
            using var first = await tower.EncodeAsync(rgb, width, height); var want = await first.Rows.CopyToHostAsync();
            async Task Same(string way, Task<Pipelines.EncodedPicture> encode)
            {
                using var e = await encode; var got = await e.Rows.CopyToHostAsync(); ways++;
                if (e.Key != first.Key || (e.TokenRows, e.TokenColumns) != (first.TokenRows, first.TokenColumns)) throw new Exception($"{width} x {height}, {way}: key {e.Key}, from bytes {first.Key}");
                for (int i = 0; i < want.Length; i++) if (BitConverter.SingleToInt32Bits(got[i]) != BitConverter.SingleToInt32Bits(want[i])) throw new Exception($"{width} x {height}, {way}, value {i}: {got[i]}, from bytes {want[i]}");
            }
            await Same("packed on the host", tower.EncodeAsync(Packed(rgb, 255), width, height));
            using (var there = accelerator.Allocate1D(Packed(rgb, 7))) await Same("on the device", tower.EncodeAsync(there.View, width, height));
            if (OperatingSystem.IsBrowser())
            {
                var rgba = new byte[4 * width * height]; for (int i = 0; i < width * height; i++) { rgb.AsSpan(3 * i, 3).CopyTo(rgba.AsSpan(4 * i)); rgba[4 * i + 3] = 255; }
                using var js = new SpawnDev.SpawnJS.JSObjects.Uint8ClampedArray(rgba.Length); js.Set(rgba); await Same("a typed array", tower.EncodeAsync(js, width, height));
            }
            if (!same) continue;
            async Task Another(string what, byte[] pixels, int w, int h) { using var e = await tower.EncodeAsync(pixels, w, h); if (e.Key.Split(':')[1] == first.Key.Split(':')[1] || e.Key == first.Key) throw new Exception($"{what}: the key stays {e.Key}"); ways++; }
            foreach (int at in new[] { 0, 1, 2, rgb.Length / 2, rgb.Length - 1 }) { var other = (byte[])rgb.Clone(); other[at] ^= 1; await Another($"value {at} one level off", other, width, height); }
            var swapped = (byte[])rgb.Clone(); rgb.AsSpan(0, 3 * width).CopyTo(swapped.AsSpan(3 * width)); rgb.AsSpan(3 * width, 3 * width).CopyTo(swapped); await Another("two rows swapped", swapped, width, height);
            await Another("another shape", rgb, height, width);
        }
        Console.WriteLine($"[qwen3 vision] {accelerator.AcceleratorType}: {ways} comparisons of pictures and their keys");
    });

    /// <summary>The GELU a graph asks for is the one it gets: exact without the attribute, the tanh form with approximate = "tanh" (until 2026-12-22 the attribute was ignored).</summary>
    [TestMethod]
    public async Task Gelu_TanhForm_IsNotTheExactOne() => await RunTest(async accelerator =>
    {
        var x = Enumerable.Range(0, 97).Select(i => (i - 48) / 8f).ToArray();
        using var input = accelerator.Allocate1D(x); using var exact = accelerator.Allocate1D<float>(x.Length); using var tanh = accelerator.Allocate1D<float>(x.Length);
        using var ew = new ElementWiseKernels(accelerator);
        ew.GELU(input.View, exact.View, x.Length); ew.GELUTanh(input.View, tanh.View, x.Length); await accelerator.SynchronizeAsync();
        var e = await exact.CopyToHostAsync<float>(0, x.Length); var t = await tanh.CopyToHostAsync<float>(0, x.Length); double apart = 0;
        for (int i = 0; i < x.Length; i++)
        {
            double v = x[i], want = .5 * v * (1 + Math.Tanh(Math.Sqrt(2 / Math.PI) * (v + .044715 * v * v * v)));
            if (Math.Abs(t[i] - want) > 2e-6 * Math.Max(1, Math.Abs(v))) throw new Exception($"tanh form at {v}: {t[i]}, expected {want}");
            apart = Math.Max(apart, Math.Abs(t[i] - e[i]));
        }
        if (apart < 2e-4 || apart > 2e-3) throw new Exception($"the two forms are {apart} apart at most, about 5e-4 is right");
    });

    /// <summary>RoPE from a table gives the running-number rope's values where the table holds running numbers, for both pairings, a part of the head, and several rows a position; other positions turn by theirs.</summary>
    [TestMethod]
    public async Task RoPE_FromATable_MatchesTheRunningNumber() => await RunTest(async accelerator =>
    {
        const int positions = 7, heads = 3, dim = 24, start = 5; const float theta = 10000f; var rnd = new Random(4); int rows = positions * heads;
        var x = Enumerable.Range(0, rows * dim).Select(_ => (float)(rnd.NextDouble() - .5)).ToArray();
        using var rope = new RoPEKernel(accelerator); using var input = accelerator.Allocate1D(x); using var want = accelerator.Allocate1D<float>(x.Length); using var got = accelerator.Allocate1D<float>(x.Length);
        foreach (int rotary in new[] { dim, 16 })
            foreach (bool interleaved in new[] { false, true })
            {
                var table = new float[positions * rotary];
                for (int p = 0; p < positions; p++) for (int i = 0; i < rotary / 2; i++) { double a = (p + start) * Math.Pow(theta, -2.0 * i / rotary); table[p * rotary + i] = (float)Math.Cos(a); table[p * rotary + rotary / 2 + i] = (float)Math.Sin(a); }
                using var t = accelerator.Allocate1D(table);
                rope.Apply(input.View, want.View, rows, dim, start, theta, rotary, interleaved, heads); rope.ApplyTable(input.View, got.View, t.View, rows, dim, rotary, interleaved, heads);
                await accelerator.SynchronizeAsync();
                var w = await want.CopyToHostAsync<float>(0, x.Length); var g = await got.CopyToHostAsync<float>(0, x.Length);
                for (int i = 0; i < x.Length; i++) if (!(Math.Abs(w[i] - g[i]) < 3e-6)) throw new Exception($"rotary {rotary}, interleaved {interleaved}, row {i / dim}, value {i % dim}: {g[i]}, the running number gives {w[i]}");
            }
    });
}
