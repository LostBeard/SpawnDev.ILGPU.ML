using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.Trellis2;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.ML.Demo.Shared.UnitTests;

public abstract partial class MLTestBase
{
    /// <summary>
    /// GpuWeights.LoadAsync with tensors whose byte size is not whole words (audit V12, 2026-11-30: their whole bytes went through managed chunks; now the
    /// whole-word prefix streams and only the last 1-3 bytes are a host write): an odd-count bf16 and f16, a U8 and an F8 tensor whose byte counts are not
    /// multiples of 4 (one under 4 bytes), and an F32 after them to prove the stream stays aligned. Read through a non-MemoryStream wrapper so the stream
    /// path runs (a desktop MemoryStream takes the array shortcut). Values exact. Every backend.
    /// </summary>
    [TestMethod]
    public async Task GpuWeights_OddByteSizes_StreamAndLoadExactly() => await RunTest(async accelerator =>
    {
        float[] bf = { 1.5f, -2f, 3f, 0.5f, 8f, -0.25f, 7f };                       // 7 x 2 = 14 bytes
        float[] hf = { 0.5f, 1f, -1.5f, 2.25f, -3f };                              // 5 x 2 = 10 bytes
        byte[] u8 = { 0, 1, 127, 128, 200, 255, 9, 64, 33, 254 };                  // 10 bytes
        byte[] f8 = { 0x38, 0xB8, 0x40 };                                          // 3 bytes (under one word)
        float[] f32 = { 3.25f, -7.5f, 1e-3f };
        var tensors = new (string Name, string DType, int Count, byte[] Data)[]
        {
            ("bf", "BF16", bf.Length, bf.SelectMany(v => BitConverter.GetBytes((ushort)(BitConverter.SingleToUInt32Bits(v) >> 16))).ToArray()),
            ("hf", "F16", hf.Length, hf.SelectMany(v => BitConverter.GetBytes(BitConverter.HalfToUInt16Bits((System.Half)v))).ToArray()),
            ("u8", "U8", u8.Length, u8),
            ("f8", "F8_E4M3", f8.Length, f8),
            ("f32", "F32", f32.Length, f32.SelectMany(BitConverter.GetBytes).ToArray()),
        };
        // SafeTensors: u64 header length, JSON header {name: {dtype, shape, data_offsets}}, then the data back to back (no alignment padding: the odd case)
        var header = new System.Text.StringBuilder("{");
        long off = 0;
        foreach (var t in tensors) { header.Append($"\"{t.Name}\":{{\"dtype\":\"{t.DType}\",\"shape\":[{t.Count}],\"data_offsets\":[{off},{off + t.Data.Length}]}},"); off += t.Data.Length; }
        header.Length--; header.Append('}');
        var hb = System.Text.Encoding.UTF8.GetBytes(header.ToString());
        var file = BitConverter.GetBytes((long)hb.Length).Concat(hb).Concat(tensors.SelectMany(t => t.Data)).ToArray();

        using var args = System.Text.Json.JsonDocument.Parse("{}");
        using var w = await GpuWeights.LoadAsync(accelerator, new StreamOnly(new MemoryStream(file, writable: false)), args.RootElement, "odd-sizes");
        var conv = new SpawnDev.ILGPU.ML.Kernels.PrecisionConvertKernels(accelerator);
        async Task<float[]> Widen<T>(ArrayView1D<T, Stride1D.Dense> v, int n) where T : unmanaged, System.Numerics.INumber<T>
        {
            using var o = accelerator.Allocate1D<float>(n);
            conv.LowPToFloat(v.SubView(0, n), o.View, n);
            await accelerator.SynchronizeAsync();
            return await o.CopyToHostAsync<float>(0, n);
        }
        async Task<byte[]> Bytes(ArrayView1D<uint, Stride1D.Dense> words, int n)
        {
            using var o = accelerator.Allocate1D<uint>(words.Length);
            o.View.CopyFrom(words);
            var got = await o.CopyToHostAsync<uint>(0, words.Length);
            return got.SelectMany(BitConverter.GetBytes).Take(n).ToArray();
        }
        var failures = new List<string>();
        void Check(string name, float[] want, float[] got) { for (int i = 0; i < want.Length; i++) if (got[i] != want[i]) { failures.Add($"{name}[{i}] = {got[i]}, want {want[i]}"); return; } }
        Check("bf16", bf, await Widen(w.BF16("bf"), bf.Length));
        Check("f16", hf, await Widen(w.F16("hf"), hf.Length));
        var gotU8 = await Bytes(w.U8Words("u8"), u8.Length);
        if (!gotU8.SequenceEqual(u8)) failures.Add($"u8 = [{string.Join(",", gotU8)}], want [{string.Join(",", u8)}]");
        var gotF8 = await Bytes(w.F8Words("f8"), f8.Length);
        if (!gotF8.SequenceEqual(f8)) failures.Add($"f8 = [{string.Join(",", gotF8)}], want [{string.Join(",", f8)}]");
        using (var o = accelerator.Allocate1D<float>(f32.Length)) { o.View.CopyFrom(w.F32("f32")); Check("f32 (after the odd tensors)", f32, await o.CopyToHostAsync<float>(0, f32.Length)); }
        if (failures.Count > 0) throw new Exception(string.Join(" | ", failures));
        return $"odd-size bf16 / f16 / U8 / F8 + a following F32 loaded exactly ({BackendName})";
    });

    /// <summary>The weights of a picture or 3D model wait for the device in WebKit as a chat model's do, and arrive as they are.</summary>
    [TestMethod(Timeout = 120000)]
    public async Task GpuWeights_InWebKit_ALoadWaitsForTheDevice() => await RunTest(async accelerator =>
    {
        if (accelerator.AcceleratorType != AcceleratorType.WebGPU) throw new UnsupportedTestException("a browser's WebGPU");
        bool? webKit = DeviceRoom.WebKit; long most = Hub.UploadRoom.Most; int piece = Hub.UploadRoom.Piece; var rnd = new Random(6);
        var values = Enumerable.Range(0, 9000).Select(_ => rnd.NextSingle() * 8 - 4).ToArray(); var half = new byte[9001 * 2]; rnd.NextBytes(half); var whole = values.SelectMany(BitConverter.GetBytes).ToArray();
        var header = System.Text.Encoding.UTF8.GetBytes($"{{\"half\":{{\"dtype\":\"BF16\",\"shape\":[9001],\"data_offsets\":[0,{half.Length}]}},\"whole\":{{\"dtype\":\"F32\",\"shape\":[9000],\"data_offsets\":[{half.Length},{half.Length + whole.Length}]}}}}");
        var file = BitConverter.GetBytes((long)header.Length).Concat(header).Concat(half).Concat(whole).ToArray(); using var args = System.Text.Json.JsonDocument.Parse("{}");
        try
        {
            DeviceRoom.WebKit = true; Hub.UploadRoom.Most = 4096; Hub.UploadRoom.Piece = 1024; Hub.UploadRoom.Highest = 0; int waits = Hub.UploadRoom.Waits;
            using var w = await GpuWeights.LoadAsync(accelerator, new StreamOnly(new MemoryStream(file, writable: false)), args.RootElement, "in WebKit"); int waited = Hub.UploadRoom.Waits - waits; long highest = Hub.UploadRoom.Highest;
            if (!(await w.F32("whole").SubView(0, 9000).CopyToHostAsync()).SequenceEqual(values)) throw new Exception("the fp32 weights are others");
            if (!System.Runtime.InteropServices.MemoryMarshal.AsBytes((await w.BF16("half").SubView(0, 9001).CopyToHostAsync()).AsSpan()).SequenceEqual(half)) throw new Exception("the bf16 weights are others");
            if (highest < 4096 || highest >= 4096 + 1024) throw new Exception($"{highest} bytes on their way at a time, with room for 4,096 and pieces of 1,024"); if (waited < 12) throw new Exception($"only {waited} waits for 54 KB");
            // pictures: fp16 as it is, and fp32 by way of the staging buffer
            var halves = values.Select(v => (System.Half)v).ToArray(); using var sd = new StableDiffusion.SdWeights(); using var streamer = new StableDiffusion.SdTensorStreamer(accelerator); waits = Hub.UploadRoom.Waits; Hub.UploadRoom.Highest = 0;
            var bytes = System.Runtime.InteropServices.MemoryMarshal.AsBytes(halves.AsSpan()).ToArray().Concat(whole).ToArray();
            await streamer.StreamAsync(new StreamOnly(new MemoryStream(bytes, writable: false)), new[] { new SafeTensors.SafeTensorInfo { Name = "a", DType = "F16", Shape = new[] { 9000 }, DataOffset = 0, DataLength = 18000 }, new SafeTensors.SafeTensorInfo { Name = "b", DType = "F32", Shape = new[] { 9000 }, DataOffset = 18000, DataLength = 36000 } },
                0, name => new StableDiffusion.SdTensorStreamer.Target(sd, name, StableDiffusion.SdLayout.AsIs), null, default);
            waited = Hub.UploadRoom.Waits - waits; highest = Hub.UploadRoom.Highest;
            foreach (string name in new[] { "a", "b" })
                if (!(await sd[name].SubView(0, 9000).CopyToHostAsync()).Select(v => (float)v).SequenceEqual(halves.Select(v => (float)v))) throw new Exception($"picture weights {name} are others");
            if (highest < 4096 || highest >= 4096 + 1024) throw new Exception($"pictures: {highest} bytes on their way at a time, with room for 4,096 and pieces of 1,024"); if (waited < 12) throw new Exception($"pictures: only {waited} waits for 54 KB");
        }
        finally { DeviceRoom.WebKit = webKit; Hub.UploadRoom.Most = most; Hub.UploadRoom.Piece = piece; }
    });

    // a stream that is only a Stream (not a MemoryStream): GpuWeights' array shortcut does not apply, the stream path runs
    private sealed class StreamOnly(Stream inner) : Stream
    {
        public override bool CanRead => true;
        public override bool CanSeek => inner.CanSeek;
        public override bool CanWrite => false;
        public override long Length => inner.Length;
        public override long Position { get => inner.Position; set => inner.Position = value; }
        public override void Flush() { }
        public override int Read(byte[] buffer, int offset, int count) => inner.Read(buffer, offset, count);
        public override long Seek(long offset, SeekOrigin origin) => inner.Seek(offset, origin);
        public override void SetLength(long value) => throw new NotSupportedException();
        public override void Write(byte[] buffer, int offset, int count) => throw new NotSupportedException();
        protected override void Dispose(bool disposing) { if (disposing) inner.Dispose(); base.Dispose(disposing); }
    }
}
