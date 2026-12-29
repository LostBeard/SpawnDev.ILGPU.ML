using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.Preprocessing;
using SpawnDev.ILGPU.ML.Tensors;
using SpawnDev.UnitTesting;
using System.IO.Compression;
using System.Text.Json;

namespace SpawnDev.ILGPU.ML.Demo.Shared.UnitTests;

// PictureDecoder: every kind of PNG, BMP, TIFF and PNM it reads, against the pixels Pillow or the format's definition gives them (tools/gen_picture_tests.py), and the same files damaged.
public abstract partial class MLTestBase
{
    private async Task<(string Name, byte[] File, int Width, int Height, byte[] Rgba)[]> PictureFiles()
    {
        var http = GetHttpClient() ?? throw new UnsupportedTestException("HttpClient not available");
        using var zip = new ZipArchive(new MemoryStream(await http.GetByteArrayAsync("references/pictures/pictures.zip")));
        byte[] Read(string name) { using var s = zip.GetEntry(name)!.Open(); var m = new MemoryStream(); s.CopyTo(m); return m.ToArray(); }
        using var index = JsonDocument.Parse(Read("index.json"));
        return index.RootElement.EnumerateArray().Select(e => (e[0].GetString()!, Read(e[0].GetString()!), e[1].GetInt32(), e[2].GetInt32(), Read(e[0].GetString()! + ".rgba"))).ToArray();
    }

    [TestMethod(Timeout = 120000)]
    public async Task StrangersFiles_Pictures_EveryKind() => await RunPureTest(async () =>
    {
        var wrong = new List<string>(); var files = await PictureFiles(); if (files.Length < 80) throw new Exception($"only {files.Length} files");
        foreach (var (name, file, width, height, want) in files)
        {
            var got = PictureDecoder.Decode(file);
            if (got == null) { wrong.Add($"{name}: not decoded"); continue; }
            if (got.Width != width || got.Height != height || got.Rgba.Length != want.Length) { wrong.Add($"{name}: {got.Width} x {got.Height}, {got.Rgba.Length} bytes, want {width} x {height}"); continue; }
            int bad = 0, first = -1; for (int i = 0; i < want.Length; i++) if (got.Rgba[i] != want[i]) { bad++; if (first < 0) first = i; }
            if (bad > 0) wrong.Add($"{name}: {bad} of {want.Length} bytes differ, first pixel {first / 4 % width},{first / 4 / width} channel {first % 4}: {got.Rgba[first]}, want {want[first]}");
        }
        if (wrong.Count > 0) throw new Exception($"{wrong.Count} of {files.Length} pictures: {string.Join(" | ", wrong)}");
        // a kind that nobody here reads is named, and Other is asked for it with the whole file
        byte[] jpeg = [0xFF, 0xD8, 0xFF, 0xE0, 0, 16, 1, 2, 3]; var before = PictureDecoder.Other;
        try
        {
            PictureDecoder.Other = null;
            try { await PictureDecoder.DecodeAsync(jpeg); throw new Exception("a JPEG file without a decoder was not refused"); } catch (NotSupportedException e) when (e.Message.Contains("JPEG")) { }
            Sf(await PictureDecoder.DecodeAsync([1, 2, 3, 4, 5, 6, 7, 8, 9]) == null, "bytes that are no picture gave one");
            PictureDecoder.Other = f => Task.FromResult<DecodedPicture?>(f == jpeg ? new DecodedPicture(1, 1, [1, 2, 3, 4]) : null);
            Sf(await PictureDecoder.DecodeAsync(jpeg) is { Width: 1, Rgba: [1, 2, 3, 4] }, "the decoder given for JPEG was not used");
            try { await PictureDecoder.DecodeAsync([0xFF, 0xD8, 0xFF, 0xE0, 9]); throw new Exception("a damaged JPEG file was not refused"); } catch (NotSupportedException e) when (e.Message.Contains("damaged")) { }
        }
        finally { PictureDecoder.Other = before; }
    });

    /// <summary>The same files cut off at any place, with bytes changed, and with sizes they cannot fill: a picture or null, soon, and without memory for what is not there.</summary>
    [TestMethod(Timeout = 120000)]
    public async Task StrangersFiles_Pictures_Damaged() => await RunPureTest(async () =>
    {
        var random = new Random(11); var files = (await PictureFiles()).Where(f => f.File.Length < 20_000).ToArray(); int read = 0;
        foreach (var (name, file, _, _, _) in files)
        {
            var tries = new List<(string What, byte[] File)>();
            for (int i = 0; i < 12; i++) { int length = i < 6 ? i * 9 : random.Next(file.Length); tries.Add(($"{name} cut off at {length}", file[..Math.Min(length, file.Length)])); }
            for (int i = 0; i < 24; i++)
            {
                var changed = (byte[])file.Clone(); int bytes = 1 + i % 3; string where = "";
                for (int n = 0; n < bytes; n++) { int at = random.Next(i % 2 == 0 ? Math.Min(120, file.Length) : file.Length); changed[at] = i % 4 == 0 ? (byte)255 : (byte)random.Next(256); where += $" {at}={changed[at]}"; }
                tries.Add(($"{name} with{where}", changed));
            }
            // no more than the file can fill: a byte gives up to 1,032 bytes with deflate, those up to 8 pixels each, and a pixel is 4 bytes and what it is made from
            foreach (var (what, bytes) in tries) if (await SfRead(what, () => PictureDecoder.Decode(bytes), (1 << 20) + bytes.Length * 1032L * 8 * 6) != null) read++;
        }
        static byte[] Head(string text) => System.Text.Encoding.ASCII.GetBytes(text);
        foreach (var (what, file) in new (string, byte[])[] { ("a PPM of 30,000 x 30,000 without pixels", Head("P6\n30000 30000\n255\n....")), ("a PGM as text", Head("P2 20000 20000 255 1 2 3")), ("a PBM of 2^31 columns", Head("P4 2147483648 1 ....")),
            ("a PPM without columns", Head("P6 0 5 255 ....")), ("a PPM that ends in its header", Head("P6 5 ")), ("a PPM that ends in a comment", Head("P6 # and nothing more")) })
            Sf(await SfRead(what, () => PictureDecoder.Decode(file), 1 << 20) == null, $"{what}: decoded");
        Sf(read > files.Length, $"only {read} changed files were still pictures: the changes reach nothing");
    });

    /// <summary>
    /// An output that a node leaves unnamed goes back to the pool like every other: after a few warm runs, five more take no more device memory. (It was found in the loss of the training graphs, which rented
    /// its second output on every step and never returned it; that operator no longer makes an output nobody asked for, TopK still does.)
    /// </summary>
    [TestMethod(Timeout = 120000)]
    public async Task<string> PoolOwnership_UnnamedOutputs_GoBackToThePool() => await RunTestWithResult(async accelerator =>
    {
        var graph = new Graph.ModelGraph
        {
            Name = "unnamed", Inputs = { new() { Name = "x", Shape = new[] { 64, 1024 } } }, Outputs = { new() { Name = "y", Shape = new[] { 64, 16 } } },
            Nodes = { new() { OpType = "TopK", Inputs = { "x" }, Outputs = { "top", "" }, Attributes = new() { ["k"] = JsonSerializer.SerializeToElement(16) } }, new() { OpType = "Neg", Inputs = { "top" }, Outputs = { "y" } } },
        };
        using var session = InferenceSession.Create(accelerator, graph, new Dictionary<string, Tensor>());
        var values = Enumerable.Range(0, 64 * 1024).Select(i => (float)(i * 7919L % 65536)).ToArray(); using var x = accelerator.Allocate1D(values);
        async Task Run()
        {
            var results = await session.RunAsync(new Dictionary<string, Tensor> { ["x"] = new Tensor(x.View, new[] { 64, 1024 }) }); var y = results["y"]; using var copy = accelerator.Allocate1D<float>(64 * 16); copy.View.CopyFrom(y.Data.SubView(0, 64 * 16));
            var got = await copy.CopyToHostAsync<float>(0, 64 * 16); session.ReturnOutputs(results);
            for (int r = 0; r < 64; r++) { var want = values.Skip(r * 1024).Take(1024).OrderDescending().Take(16).ToArray(); for (int i = 0; i < 16; i++) if (got[r * 16 + i] != -want[i]) throw new Exception($"row {r}, {i}: {got[r * 16 + i]}, want {-want[i]}"); }
        }
        for (int i = 0; i < 5; i++) await Run(); long before = BufferPool.TotalDeviceAllocations; int live = session.Executor.Pool.LiveNamedCount;
        for (int i = 0; i < 5; i++) await Run();
        long grew = BufferPool.TotalDeviceAllocations - before; int more = session.Executor.Pool.LiveNamedCount - live;
        if (grew > 0 || more > 0) throw new Exception($"5 runs took {grew} more device buffers and left {more} rented");
        return "5 runs, no more device memory";
    });
}
