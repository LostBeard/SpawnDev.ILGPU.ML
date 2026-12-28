using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.Flux2;
using SpawnDev.ILGPU.ML.Trellis2;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.ML.Demo.Shared.UnitTests;

public abstract partial class MLTestBase
{
    /// <summary>Device bytes that <paramref name="times"/> runs leave behind, after three runs that may still allocate what is kept (kernels' scratch, the pool's buffers).</summary>
    private static async Task<long> LeftBehind(Accelerator accelerator, int times, Func<Task> run)
    {
        for (int i = 0; i < 3; i++) await run();
        await accelerator.SynchronizeAsync(); long before = accelerator.AllocatedDeviceBytes;
        for (int i = 0; i < times; i++) await run();
        await accelerator.SynchronizeAsync(); return accelerator.AllocatedDeviceBytes - before;
    }

    /// <summary>
    /// Data, 12-27: every FLUX.2 picture left 4 MiB on the device (one a tile for large pictures), and every reference half a MiB: nobody gave the outputs of the VAE's two sessions back to their pool.
    /// Here with a decoder and an encoder of one convolution each: pictures in one piece, pictures in tiles and references may leave nothing. That the measuring sees the fault is checked with the decoder's
    /// flag taken away.
    /// </summary>
    [TestMethod(Timeout = 120000)]
    public async Task Flux2_PicturesAndReferences_LeaveNothingOnTheDevice() => await RunTest(async accelerator =>
    {
        RequireAtomicsAndScatter(accelerator);
        const int T = 16, Side = T * 8;
        using var vae = InferenceSession.CreateFromFile(accelerator, OneConvModel("ConvTranspose", new[] { 1, 32, T, T }, new[] { 1, 3, Side, Side }, new[] { 32, 3, 8, 8 }, 8));
        InferenceSession? encoder = null;
        using var pipe = new Flux2Pipeline(accelerator, null!, null!, null!, vae, new Flux2VaeNorm(new float[128], Enumerable.Repeat(1f, 128).ToArray(), 1e-4f))
        {
            VaeTileLatent = T, VaeTileOverlap = 4,
            VaeEncoderFactory = (h, w) => Task.FromResult(encoder = InferenceSession.CreateFromFile(accelerator, OneConvModel("Conv", new[] { 1, 3, h, w }, new[] { 1, 32, h / 8, w / 8 }, new[] { 32, 3, 8, 8 }, 8))),
        };
        try
        {
            float[] small = RandomFloats(32 * T * T, seed: 5), large = RandomFloats(32 * 4 * T * T, seed: 6);
            var reference = new Flux2ReferenceImage(Side, Side, Enumerable.Range(0, Side * Side * 4).Select(i => (byte)(i * 7)).ToArray());
            var left = new List<(string What, long Bytes)>
            {
                ("4 pictures in one piece", await LeftBehind(accelerator, 4, () => pipe.DecodeAsync(small, T / 2))),
                ("2 pictures in 9 tiles", await LeftBehind(accelerator, 2, () => pipe.DecodeAsync(large, T))),
                ("4 references", await LeftBehind(accelerator, 4, async () => { var (tokens, _, _) = await pipe.EncodeReferenceToDeviceAsync(reference); tokens.Dispose(); })),
            };
            vae.OutputsLiveUntilNextRun = false;
            long fault = await LeftBehind(accelerator, 4, () => pipe.DecodeAsync(small, T / 2));
            string report = string.Join(", ", left.Select(l => $"{l.What}: {l.Bytes} bytes")) + $"; without giving outputs back, 4 pictures: {fault} bytes";
            Console.WriteLine($"[OutputsGoBack] FLUX.2, {accelerator.AcceleratorType}: {report}");
            if (fault < 4L * 3 * Side * Side * sizeof(float)) throw new Exception("this test cannot see the fault it is for: " + report);
            if (left.Any(l => l.Bytes > 0)) throw new Exception("memory is left behind: " + report);
        }
        finally { encoder?.Dispose(); }
    });

    /// <summary>The same for the mask of a picture's foreground (its network has a fixed size: 4 MiB of output a picture).</summary>
    [TestMethod(Timeout = 120000)]
    public async Task ForegroundMask_Pictures_LeaveNothingOnTheDevice() => await RunTest(async accelerator =>
    {
        RequireAtomicsAndScatter(accelerator);
        const int S = 1024, W = 64;
        using var mask = await ForegroundMask.LoadAsync(accelerator, new MemoryStream(OneConvModel("Conv", new[] { 1, 3, S, S }, new[] { 1, 1, S, S }, new[] { 1, 3, 1, 1 }, 1)));
        using var rgba = accelerator.Allocate1D(Enumerable.Range(0, W * W).Select(i => i * 7919 | unchecked((int)0xFF000000)).ToArray());
        long left = await LeftBehind(accelerator, 3, async () => { using var cut = await mask.ApplyAsync(rgba.View, W, W); await accelerator.SynchronizeAsync(); });
        Console.WriteLine($"[OutputsGoBack] foreground mask, {accelerator.AcceleratorType}: 3 pictures left {left} bytes");
        if (left > 0) throw new Exception($"3 pictures left {left} bytes on the device");
    });

    // ---- a minimal ONNX model of one convolution x -> y (opset 13) ----
    private static byte[] OneConvModel(string op, int[] input, int[] output, int[] weight, int stride)
    {
        static void Varint(List<byte> o, ulong v) { while (v >= 0x80) { o.Add((byte)(v | 0x80)); v >>= 7; } o.Add((byte)v); }
        static void Tag(List<byte> o, int field, int wire) => Varint(o, (ulong)((field << 3) | wire));
        static void Bytes(List<byte> o, int field, byte[] b) { Tag(o, field, 2); Varint(o, (ulong)b.Length); o.AddRange(b); }
        static void Str(List<byte> o, int field, string s) => Bytes(o, field, System.Text.Encoding.UTF8.GetBytes(s));
        static void Int(List<byte> o, int field, long v) { Tag(o, field, 0); Varint(o, (ulong)v); }
        static byte[] Msg(Action<List<byte>> build) { var o = new List<byte>(); build(o); return o.ToArray(); }
        byte[] ValueInfo(string name, int[] dims) => Msg(v =>
        {
            Str(v, 1, name);
            Bytes(v, 2, Msg(t => Bytes(t, 1, Msg(tt => { Int(tt, 1, 1); Bytes(tt, 2, Msg(s => { foreach (var d in dims) Bytes(s, 1, Msg(dd => Int(dd, 1, d))); })); }))));
        });
        byte[] IntsAttr(string n, params int[] vals) => Msg(a => { Str(a, 1, n); foreach (var v in vals) Int(a, 8, v); Int(a, 20, 7); });   // type INTS
        var w = RandomFloats(weight.Aggregate(1, (a, b) => a * b), seed: 4);
        var graph = Msg(g =>
        {
            Bytes(g, 1, Msg(nd =>
            {
                Str(nd, 1, "x"); Str(nd, 1, "w"); Str(nd, 2, "y"); Str(nd, 3, "conv"); Str(nd, 4, op);
                Bytes(nd, 5, IntsAttr("kernel_shape", weight[2], weight[3])); Bytes(nd, 5, IntsAttr("strides", stride, stride));
            }));
            Str(g, 2, "one_conv");
            Bytes(g, 5, Msg(t => { foreach (var d in weight) Int(t, 1, d); Int(t, 2, 1); Str(t, 8, "w"); Bytes(t, 9, w.SelectMany(BitConverter.GetBytes).ToArray()); }));
            Bytes(g, 11, ValueInfo("x", input)); Bytes(g, 12, ValueInfo("y", output));
        });
        return Msg(m => { Int(m, 1, 8); Bytes(m, 7, graph); Bytes(m, 8, Msg(o => { Str(o, 1, ""); Int(o, 2, 13); })); });
    }
}
