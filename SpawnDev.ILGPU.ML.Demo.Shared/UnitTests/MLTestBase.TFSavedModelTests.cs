using System.Buffers.Binary;
using System.IO.Compression;
using System.Text.Json;
using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.Tensors;
using SpawnDev.ILGPU.ML.TensorFlow;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.ML.Demo.Shared.UnitTests;

// TensorFlow SavedModels: all files of small ones, as tf.saved_model.save, Keras and TensorFlow 1 write them, with what TensorFlow gives for them (tools/gen_tf_saved_models.py).
public abstract partial class MLTestBase
{
    private static JsonDocument? _savedModels;

    private async Task<JsonElement> SavedModels()
    {
        if (_savedModels != null) return _savedModels.RootElement; var http = GetHttpClient() ?? throw new UnsupportedTestException("HttpClient not available");
        using var zip = new ZipArchive(new MemoryStream(await http.GetByteArrayAsync("references/tensorflow/saved_models.zip"))); using var file = zip.Entries.Single().Open(); return (_savedModels = JsonDocument.Parse(file)).RootElement;
    }

    private static Dictionary<string, byte[]> FilesOf(JsonElement model) => model.GetProperty("files").EnumerateObject().ToDictionary(f => f.Name, f => f.Value.GetBytesFromBase64());

    /// <summary>The files as a server or a disk gives them; <paramref name="seek"/> false: one after the other only.</summary>
    private static Func<string, CancellationToken, Task<Stream>> Opens(Dictionary<string, byte[]> files, bool seek = true, Dictionary<string, int>? asked = null) => (path, _) =>
    {
        if (asked != null) asked[path] = asked.GetValueOrDefault(path) + 1; if (!files.TryGetValue(path, out var bytes)) throw new FileNotFoundException(path); return Task.FromResult<Stream>(seek ? new MemoryStream(bytes, false) : new OneWay(bytes));
    };

    private sealed class OneWay(byte[] bytes) : MemoryStream(bytes, false) { public override bool CanSeek => false; public override long Length => throw new NotSupportedException(); public override long Position { get => throw new NotSupportedException(); set => throw new NotSupportedException(); } }

    private static TFSavedModelOptions SavedOptions(JsonElement c) => new()
    {
        Signature = c.TryGetProperty("signature", out var s) ? s.GetString() : null, Tags = c.TryGetProperty("tags", out var t) ? t.EnumerateArray().Select(v => v.GetString()!).ToArray() : null,
        InputShapes = c.TryGetProperty("shapes", out var shapes) ? shapes.EnumerateObject().ToDictionary(o => o.Name, o => o.Value.EnumerateArray().Select(d => d.GetInt32()).ToArray()) : null,
    };

    private static async Task<string?> RunSavedModel(Accelerator accelerator, InferenceSession session, JsonElement c)
    {
        static (int[] Shape, float[] Values) Of(JsonElement t) => (t.GetProperty("shape").EnumerateArray().Select(d => d.GetInt32()).ToArray(), t.GetProperty("values").EnumerateArray().Select(v => (float)v.GetDouble()).ToArray());
        var buffers = new List<MemoryBuffer1D<float, Stride1D.Dense>>(); double within = c.GetProperty("within").GetDouble();
        try
        {
            foreach (var run in c.GetProperty("runs").EnumerateArray())
            {
                var inputs = new Dictionary<string, Tensor>(); foreach (var input in run.GetProperty("inputs").EnumerateObject()) { var (shape, values) = Of(input.Value); var b = accelerator.Allocate1D(values); buffers.Add(b); inputs[input.Name] = new Tensor(b.View, shape); }
                if (!session.InputNames.ToHashSet().SetEquals(inputs.Keys)) return $"the inputs are {string.Join(", ", session.InputNames)}, want {string.Join(", ", inputs.Keys)}";
                var got = await session.RunAsync(inputs); var wanted = run.GetProperty("outputs").EnumerateObject().ToArray(); if (got.Count != wanted.Length) return $"the outputs are {string.Join(", ", got.Keys)}, want {string.Join(", ", wanted.Select(w => w.Name))}";
                foreach (var want in wanted)
                {
                    var (shape, values) = Of(want.Value); string name = inputs.ContainsKey(want.Name) ? want.Name + "_out" : want.Name; if (!got.TryGetValue(name, out var t)) return $"no output '{name}' but {string.Join(", ", got.Keys)}";
                    if (!t.Shape.SequenceEqual(shape) && !(shape.Length == 0 && t.ElementCount == 1 && t.Shape.Length <= 1)) return $"{name} is [{string.Join(",", t.Shape)}], want [{string.Join(",", shape)}]";
                    using var copy = accelerator.Allocate1D<float>(values.Length); copy.View.CopyFrom(t.Data.SubView(0, values.Length)); var g = await copy.CopyToHostAsync<float>(0, values.Length); double scale = Math.Max(1, values.Max(v => Math.Abs((double)v)));
                    for (int i = 0; i < values.Length; i++) if (!(Math.Abs((double)g[i] - values[i]) <= within * scale)) return $"{name}[{i}] is {g[i]}, want {values[i]}";
                }
                session.ReturnOutputs(got);
            }
            return null;
        }
        finally { await accelerator.SynchronizeAsync(); foreach (var b in buffers) b.Dispose(); }
    }

    /// <summary>Every model gives TensorFlow's values under the signature's names, from files that can be read anywhere and from ones that come one byte after the other; what cannot run is refused with the reason.</summary>
    [TestMethod(Timeout = 600000)]
    public async Task<string> TFSavedModel_RunsAsTensorFlow() => await RunTest(async accelerator =>
    {
        var wrong = new List<string>(); var report = OperatingSystem.IsBrowser() ? null : Environment.GetEnvironmentVariable("ONNX_NODE_REPORT"); int runs = 0, refused = 0; using var unwritten = new UnwrittenMemory(0); using var checks = new IndexChecks();
        foreach (var c in (await SavedModels()).GetProperty("cases").EnumerateArray())
        {
            var files = FilesOf(c); string? error = null; string[]? words = c.TryGetProperty("refused", out var r) ? r.EnumerateArray().Select(w => w.GetString()!).ToArray() : null;
            foreach (bool seek in words == null ? new[] { true, false } : new[] { true })
            {
                try { using var session = await InferenceSession.CreateFromSavedModelAsync(accelerator, Opens(files, seek), null, SavedOptions(c)); error = words != null ? "was not refused" : await RunSavedModel(accelerator, session, c); }
                catch (Exception e) { error = words != null && words.All(w => e.Message.Contains(w)) && e is NotSupportedException or ArgumentException ? null : $"{e.GetType().Name}: {e.Message.ReplaceLineEndings(" ")}"; }
                if (checks.Take() is { } outside) error = $"{outside}; {error}"; if (error != null) { error = $"{(seek ? "" : "one way: ")}{error}"; break; }
            }
            if (words == null) runs++; else refused++; if (error == null) continue; string line = $"SavedModel {c.GetProperty("name").GetString()}: {error}"; wrong.Add(line); Console.WriteLine($"[tensorflow] {line}"); if (!string.IsNullOrEmpty(report)) File.AppendAllText($"{report}-saved-0.txt", line + "\n");
        }
        if (wrong.Count > 0) throw new Exception($"{wrong.Count} of {runs + refused} models: {string.Join(" | ", wrong.Take(6).Select(w => w.Length > 200 ? w[..200] : w))}"); if (runs < 23 || refused < 4) throw new Exception($"only {runs} models and {refused} that are refused");
        return $"{runs} models as TensorFlow, {refused} refused";
    });

    /// <summary>A lone saved_model.pb is recognized, runs when it has no variables, and otherwise says where its weights are.</summary>
    [TestMethod]
    public async Task TFSavedModel_ALoneFile_IsRecognized() => await RunTest(async accelerator =>
    {
        int with = 0, without = 0;
        foreach (var c in (await SavedModels()).GetProperty("cases").EnumerateArray())
        {
            if (c.TryGetProperty("refused", out _) || c.TryGetProperty("signature", out _) || c.TryGetProperty("tags", out _)) continue; string name = c.GetProperty("name").GetString()!; var files = FilesOf(c); var graph = files[TFSavedModel.FileName];
            if (InferenceSession.DetectModelFormat(graph) != ModelFormat.TFSavedModel) throw new Exception($"{name}: taken for {InferenceSession.DetectModelFormat(graph)}"); var shapes = SavedOptions(c).InputShapes;
            try { using var session = InferenceSession.CreateFromFile(accelerator, graph, inputShapes: shapes); if (name != "no variables") throw new Exception($"{name} ran without its weights"); if (await RunSavedModel(accelerator, session, c) is { } error) throw new Exception($"{name}: {error}"); without++; }
            catch (NotSupportedException e) when (e.Message.Contains("CreateFromSavedModelAsync") && e.Message.Contains("variables/variables.index")) { with++; }
        }
        if (with < 18 || without != 1) throw new Exception($"{with} models with weights in other files and {without} without were seen");
    });

    /// <summary>The weights that need no change go from their file to the device; each file is opened once.</summary>
    [TestMethod]
    public async Task TFSavedModel_OpensEachFileOnce() => await RunTest(async accelerator =>
    {
        var c = (await SavedModels()).GetProperty("cases").EnumerateArray().First(m => m.GetProperty("name").GetString() == "several data files"); var files = FilesOf(c); if (files.Count < 4) throw new Exception($"only {files.Count} files: {string.Join(", ", files.Keys)}"); var asked = new Dictionary<string, int>();
        using var session = await InferenceSession.CreateFromSavedModelAsync(accelerator, Opens(files, true, asked), null, null); if (await RunSavedModel(accelerator, session, c) is { } error) throw new Exception(error);
        if (asked.Count != files.Count || asked.Values.Any(n => n != 1)) throw new Exception($"opened: {string.Join(", ", asked.Select(a => $"{a.Key} {a.Value} times"))}");
    });

    /// <summary>Values in pieces that say of a side only that it is whole.</summary>
    [TestMethod]
    public async Task TFSavedModel_PiecesWithWholeSides_AreJoined() => await RunPureTest(async () =>
    {
        var cut = (await SavedModels()).GetProperty("cut"); var checkpoint = TFCheckpoint.Parse(cut.GetProperty("index").GetBytesFromBase64()); byte[] data = cut.GetProperty("data").GetBytesFromBase64();
        foreach (var (name, shape) in new[] { ("wide", new[] { 4, 3 }), ("tall", new[] { 3, 5 }) })
        {
            var entry = checkpoint.Entries[name]; if (!entry.Partitioned || !entry.Shape.SequenceEqual(shape)) throw new Exception($"'{name}' is ({string.Join(",", entry.Shape)}){(entry.Partitioned ? "" : ", in one piece")}");
            var got = System.Runtime.InteropServices.MemoryMarshal.Cast<byte, float>(await entry.Together(p => Task.FromResult(data.AsSpan((int)p.Offset, (int)p.Size).ToArray()))).ToArray(); var want = cut.GetProperty(name).EnumerateArray().Select(v => (float)v.GetDouble()).ToArray();
            if (!got.SequenceEqual(want)) throw new Exception($"'{name}': {string.Join(" ", got)}, want {string.Join(" ", want)}");
        }
    });

    /// <summary>An index of 9,000 values in several blocks, and files that are cut, damaged, or list the same thing without end: refused, and quickly.</summary>
    [TestMethod]
    public async Task TFSavedModel_Checkpoint_IsReadAndDamageIsRefused() => await RunPureTest(async () =>
    {
        var all = await SavedModels(); var index = all.GetProperty("index").GetBytesFromBase64(); var checkpoint = TFCheckpoint.Parse(index); if (checkpoint.Entries.Count != all.GetProperty("count").GetInt32()) throw new Exception($"{checkpoint.Entries.Count} values"); int seen = 0;
        foreach (var e in all.GetProperty("entries").EnumerateArray())
        {
            seen++; string key = e[0].GetString()!; if (!checkpoint.Entries.TryGetValue(key, out var got)) throw new Exception($"no '{key}'"); var shape = e[2].EnumerateArray().Select(d => d.GetInt32()).ToArray();
            if (got.DataType != 1 || got.Offset != e[1].GetInt64() || !got.Shape.SequenceEqual(shape) || got.Size != 4L * shape.Aggregate(1, (a, b) => a * b) || got.Shard != 0 || got.Partitioned) throw new Exception($"'{key}' is ({string.Join(",", got.Shape)}) at {got.Offset}, {got.Size} bytes");
        }
        if (seen < 90) throw new Exception($"only {seen} values compared"); int refused = 0; void Refuse(string what, byte[] file) { try { TFCheckpoint.Parse(file); } catch (InvalidDataException) { refused++; return; } throw new Exception($"{what} was read"); }
        foreach (int length in new[] { 0, 47, index.Length - 1, index.Length / 2 }) Refuse($"an index cut at {length}", index[..length]); foreach (int at in new[] { 10, index.Length / 3, index.Length - 200 }) { var bad = (byte[])index.Clone(); bad[at] ^= 4; Refuse($"an index with a wrong byte at {at}", bad); }
        // one block of entries that take over a long name, and a list that names a block again and again
        static byte[] Table(byte[] data, int times)
        {
            var file = new MemoryStream(); void Raw(params byte[] b) => file.Write(b); static void Number(Stream s, long n) { for (; n >= 128; n >>= 7) s.WriteByte((byte)(n | 128)); s.WriteByte((byte)n); }
            (long, long) Block(byte[] entries) { long at = file.Length; var b = new byte[entries.Length + 9]; entries.CopyTo(b, 0); BinaryPrimitives.WriteUInt32LittleEndian(b.AsSpan(entries.Length), 0); BinaryPrimitives.WriteUInt32LittleEndian(b.AsSpan(entries.Length + 5), TFCheckpoint.Crc(b.AsSpan(0, entries.Length + 5))); file.Write(b); return (at, entries.Length + 4); }
            var (from, size) = Block(data); var list = new MemoryStream(); for (int k = 0; k < times; k++) { var handle = new MemoryStream(); Number(handle, from); Number(handle, size); list.WriteByte(0); list.WriteByte(0); Number(list, handle.Length); list.Write(handle.ToArray()); }
            var (at2, size2) = Block(list.ToArray()); var end = new MemoryStream(); Number(end, 0); Number(end, 0); Number(end, at2); Number(end, size2); var footer = new byte[48]; end.ToArray().CopyTo(footer, 0); BinaryPrimitives.WriteUInt64LittleEndian(footer.AsSpan(40), 0xdb4775248b80fb57); Raw(footer); return file.ToArray();
        }
        var clock = System.Diagnostics.Stopwatch.StartNew(); var names = new MemoryStream(); names.Write(new byte[] { 0, 0xA0, 0x8D, 0x06, 0 }); names.Write(Enumerable.Repeat((byte)'n', 100_000).ToArray()); for (int k = 0; k < 100_000; k++) names.Write(new byte[] { 0xA0, 0x8D, 0x06, 0, 0 }); Refuse("100,000 names of 100,000 letters", Table(names.ToArray(), 1));
        Refuse("a block that is listed 100,000 times", Table(new byte[300_000], 100_000)); if (clock.Elapsed.TotalSeconds > 20) throw new Exception($"it took {clock.Elapsed.TotalSeconds:F0} s to refuse them");
        TFCheckpoint.Parse(Table(new byte[] { 0, 0, 2, 8, 1 }, 1)); if (refused != 9) throw new Exception($"{refused} were refused"); await Task.CompletedTask;
    });

    /// <summary>A value whose bytes were changed is not used, and a file that ends too early is named.</summary>
    [TestMethod]
    public async Task TFSavedModel_DamagedWeights_AreRefused() => await RunTest(async accelerator =>
    {
        var c = (await SavedModels()).GetProperty("cases").EnumerateArray().First(m => m.GetProperty("name").GetString() == "a filter, which is turned"); const string data = "variables/variables.data-00000-of-00001"; var files = FilesOf(c); var good = files[data];
        async Task Refuse(string what, byte[] bytes, string word) { files[data] = bytes; try { using var session = await InferenceSession.CreateFromSavedModelAsync(accelerator, Opens(files)); } catch (InvalidDataException e) when (e.Message.Contains(word)) { return; } throw new Exception($"{what} was used"); }
        var bad = (byte[])good.Clone(); for (int k = 100; k < bad.Length; k += 100) bad[k] ^= 1; await Refuse("a damaged filter", bad, "is damaged"); await Refuse("a file that ends too early", good[..16], "data file 0 has");
    });
}
