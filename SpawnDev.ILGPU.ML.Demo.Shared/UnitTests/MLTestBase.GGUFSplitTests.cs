using System.Text.Json;
using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.GGUF;
using SpawnDev.ILGPU.ML.Kernels;
using SpawnDev.ILGPU.ML.Tensors;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.ML.Demo.Shared.UnitTests;

public abstract partial class MLTestBase
{
    // Split GGUF models (name-00001-of-0000N.gguf) and models loaded from a path. The fixture is the tiny Qwen4 model split into
    // three files by gguf-py's own writer (tools/qwen4exp-ref/split_gguf.py), not by our code; Qwen4 is also the model that
    // reads its file during inference (the PLE table), which a load from byte[] never shows.
    private const string TinySplit = "qwen4exp-tiny-split";
    private static string TinyPart(int i) => $"{TinySplit}-{i + 1:D5}-of-00003.gguf";

    private async Task<byte[][]> LoadTinyParts()
    {
        var http = GetHttpClient() ?? throw new UnsupportedTestException("HttpClient not available");
        var parts = new byte[3][];
        for (int i = 0; i < 3; i++) parts[i] = await http.GetByteArrayAsync("test-models/" + TinyPart(i));
        return parts;
    }

    private static GGUFSplitStream TinySplitStream(byte[][] parts, params int[] order)
        => GGUFSplitStream.Create((order.Length > 0 ? order : new[] { 0, 1, 2 }).Select(i => (Stream)new MemoryStream(parts[i], writable: false)).ToArray());

    /// <summary>One pass over the 12-token prompt: every logit matches the numpy reference.</summary>
    private static async Task<float> Qwen4TinyRunMatches(Accelerator accelerator, InferenceSession session, JsonElement expected, string what)
    {
        var tokens = expected.GetProperty("tokens").EnumerateArray().Select(t => (float)t.GetInt32()).ToArray();
        var want = Qwen4Logits(expected);
        int vocab = want[0].Length, T = tokens.Length;
        using var ids = accelerator.Allocate1D(tokens);
        var outputs = await session.RunAsync(new Dictionary<string, Tensor> { ["input_ids"] = new Tensor(ids.View, new[] { 1, T }, "input_ids") });
        var logits = outputs.TryGetValue("logits", out var l) ? l : outputs.Values.First();
        return await AssertCloseGpu(accelerator, logits.Data.SubView(0, T * vocab), want.SelectMany(r => r).ToArray(), 1e-4f, $"[{what}] ");
    }

    private static async Task<string> ExpectThrows<TException>(string what, Func<Task> act) where TException : Exception
    {
        try { await act(); }
        catch (TException ex) { return ex.Message; }
        throw new Exception($"{what}: no {typeof(TException).Name}");
    }

    [TestMethod]
    public async Task GGUFSplit_PartNames() => await RunPureTest(async () =>
    {
        void Check(string name, params string[] want)
        {
            var got = GGUFSplitStream.PartNames(name);
            if (!got.SequenceEqual(want)) throw new Exception($"PartNames({name}) = [{string.Join(", ", got)}]");
        }
        Check(@"C:\m-00001-of-00002\q-00002-of-00003.gguf", @"C:\m-00001-of-00002\q-00001-of-00003.gguf", @"C:\m-00001-of-00002\q-00002-of-00003.gguf", @"C:\m-00001-of-00002\q-00003-of-00003.gguf");
        Check("https://host/a/M-00001-of-00002.GGUF", "https://host/a/M-00001-of-00002.GGUF", "https://host/a/M-00002-of-00002.GGUF");
        Check("model.gguf", "model.gguf");
        Check("model-00001-of-00002.safetensors", "model-00001-of-00002.safetensors");
        Check("m-00001-of-00001.gguf", "m-00001-of-00001.gguf");
        Check("q-00001-of-00002.gguf|ngram/table.gguf", "q-00001-of-00002.gguf", "ngram/table.gguf"); Check(" a.gguf | b.gguf|c-00001-of-00009.gguf ", "a.gguf", "b.gguf", "c-00001-of-00009.gguf");
        foreach (string empty in new[] { "a.gguf|", "|a.gguf", "a.gguf| |b.gguf", "|" }) await ExpectThrows<ArgumentException>(empty, () => Task.FromResult(GGUFSplitStream.PartNames(empty)));
        foreach (string digits in new[] { "\u0660\u0660\u0660\u0660", "\uff10\uff10\uff10\uff10" }) Check($"m-{digits}{(char)(digits[0] + 1)}-of-{digits}{(char)(digits[0] + 2)}.gguf", $"m-{digits}{(char)(digits[0] + 1)}-of-{digits}{(char)(digits[0] + 2)}.gguf");      // digits of another script are not a number of a part (found by Data)
        await Task.CompletedTask;
    });

    /// <summary>The three files as one stream: every tensor's bytes equal the unsplit file's, and the model gives the reference logits.</summary>
    [TestMethod(Timeout = 300000)]
    public async Task GGUFSplit_TinyModel_MatchesReference() => await RunTest(async accelerator =>
    {
        RequireAtomicsAndScatter(accelerator);   // the Gated DeltaNet scan: each thread writes its column of the state
        using var _simt = PinSimtGemm();
        var (whole, expected) = await LoadQwen4Tiny();
        var parts = await LoadTinyParts();
        var one = GGUFParser.Parse(whole);

        using (var s = TinySplitStream(parts))
        {
            var merged = await GGUFParser.ParseHeaderAsync(s);
            if (merged.FileCount != 3 || merged.Tensors.Length != one.Tensors.Length)
                throw new Exception($"merged header: {merged.FileCount} files, {merged.Tensors.Length} tensors; the unsplit file has {one.Tensors.Length}");
            merged.SourceStream = s;
            foreach (var t in one.Tensors)
            {
                using var ts = merged.OpenTensorStream(t.Name);
                using var ms = new MemoryStream();
                await ts.CopyToAsync(ms);
                if (!ms.ToArray().AsSpan().SequenceEqual(one.GetTensorRawBytes(t))) throw new Exception($"tensor '{t.Name}' differs from the unsplit file ({ms.Length} bytes read)");
            }
        }

        using var stream = TinySplitStream(parts);
        using var session = await InferenceSession.CreateFromGGUFStreamAsync(accelerator, stream);
        float err = await Qwen4TinyRunMatches(accelerator, session, expected, "split GGUF");
        Console.WriteLine($"[GGUFSplit] {one.Tensors.Length} tensors from 3 files equal the unsplit file; logits match the reference, largest error {err:G3}");
    });

    [TestMethod(Timeout = 120000)]
    public async Task GGUFSplit_WrongFiles_AreRefused() => await RunTest(async accelerator =>
    {
        var parts = await LoadTinyParts();
        async Task Refused(string what, string says, Func<Task> act)
        {
            var msg = await ExpectThrows<InvalidDataException>(what, act);
            if (!msg.Contains(says)) throw new Exception($"{what}: the error does not say '{says}': {msg}");
        }
        await Refused("one file as bytes", "file 1 of 3", async () => { using var s = InferenceSession.CreateFromGGUF(accelerator, parts[0]); await Task.CompletedTask; });
        await Refused("one file as a stream", "file 1 of 3", async () => { using var s = await InferenceSession.CreateFromGGUFStreamAsync(accelerator, new MemoryStream(parts[0])); });
        await Refused("files out of order", "says it is file 3 of 3", async () => { using var s = TinySplitStream(parts, 0, 2, 1); await GGUFParser.ParseHeaderAsync(s); });
        await Refused("a file twice", "says it is file 2 of 3", async () => { using var s = TinySplitStream(parts, 0, 1, 1); await GGUFParser.ParseHeaderAsync(s); });
        await Refused("a file missing", "of 3", async () => { using var s = TinySplitStream(parts, 0, 1); await GGUFParser.ParseHeaderAsync(s); });
    });

    /// <summary>
    /// A model loaded from a path keeps working after the load: Qwen4 reads its n-gram table from the file on every run, so the
    /// session must own the open file (whole or split) and close it with itself. A model that reads nothing after the load must not
    /// hold its file. Until 2026-12-21 the loader closed the file before the first run.
    /// </summary>
    [TestMethod(Timeout = 300000)]
    public async Task GGUFFile_SessionOwnsTheFilesItReads() => await RunTest(async accelerator =>
    {
        if (OperatingSystem.IsBrowser()) throw new UnsupportedTestException("no file paths in a browser");
        using var _simt = PinSimtGemm();
        var (whole, expected) = await LoadQwen4Tiny();
        var parts = await LoadTinyParts();
        var dir = Directory.CreateTempSubdirectory("ml-gguf-split-").FullName;
        try
        {
            string single = Path.Combine(dir, "whole.gguf");
            await System.IO.File.WriteAllBytesAsync(single, whole);
            for (int i = 0; i < 3; i++) await System.IO.File.WriteAllBytesAsync(Path.Combine(dir, TinyPart(i)), parts[i]);
            Directory.CreateDirectory(Path.Combine(dir, "tables")); string[] elsewhere = { Path.Combine(dir, "first.gguf"), Path.Combine(dir, "tables", "one.gguf"), Path.Combine(dir, "last.gguf") };
            for (int i = 0; i < 3; i++) await System.IO.File.WriteAllBytesAsync(elsewhere[i], parts[i]);

            foreach (var path in new[] { single, Path.Combine(dir, TinyPart(1)), string.Join("|", elsewhere) })   // any file of a split model opens it, or all of them by name
            {
                using (var session = await InferenceSession.CreateFromGGUFFileAsync(accelerator, path))
                {
                    if (!session.ReadsGgufSource) throw new Exception("a model with a PLE table must report ReadsGgufSource");
                    float err = await Qwen4TinyRunMatches(accelerator, session, expected, Path.GetFileName(path));
                    Console.WriteLine($"[GGUFSplit] {Path.GetFileName(path)}: runs after the load, largest error {err:G3}");
                }
                foreach (var n in GGUFSplitStream.PartNames(path)) System.IO.File.Delete(n);   // Windows refuses while a handle is open
            }

            var missing = Path.Combine(dir, TinyPart(0));
            await System.IO.File.WriteAllBytesAsync(missing, parts[0]);
            var msg = await ExpectThrows<FileNotFoundException>("two files missing", async () => { using var s = await InferenceSession.CreateFromGGUFFileAsync(accelerator, missing); });
            if (!msg.Contains("2 of the 3 files")) throw new Exception($"the error does not name the missing files: {msg}");

            string plain = Path.Combine(dir, "plain.gguf");
            await System.IO.File.WriteAllBytesAsync(plain, await GetHttpClient()!.GetByteArrayAsync("test-train/tiny-llama-f16.gguf"));
            using var other = await InferenceSession.CreateFromGGUFFileAsync(accelerator, plain);
            if (other.ReadsGgufSource) throw new Exception("a llama model reads nothing after the load");
            System.IO.File.Delete(plain);
        }
        finally { Directory.Delete(dir, recursive: true); }
    });

    /// <summary>Rows of every weight type, one by one and many at once, from memory and from a stream, equal the ggml reference's rows. A published
    /// Qwen4 keeps its n-gram table in Q5_0, which the row reads did not decode (only 7 types did) until 2026-12-21.</summary>
    [TestMethod]
    public async Task GGUFRows_EveryType_MatchesTheReference() => await RunPureTest(async () =>
    {
        const int K = 512, N = 9;
        var rows = new[] { 7, 0, 8, 7, 3 };
        foreach (var type in new[] { GGMLType.F16, GGMLType.BF16, GGMLType.Q4_0, GGMLType.Q4_1, GGMLType.Q5_0, GGMLType.Q5_1, GGMLType.Q8_0, GGMLType.Q2_K, GGMLType.Q3_K,
            GGMLType.Q4_K, GGMLType.Q5_K, GGMLType.Q6_K, GGMLType.MXFP4, GGMLType.IQ4_NL }.Concat(QuadTypes).Distinct())
        {
            var bytes = new byte[32].Concat(MakeBlocks(type, K * N, new Random(40 + (int)type))).ToArray();   // the data does not start at 0
            var t = new GGUFTensorInfo { Name = "t", Dimensions = new long[] { K, N }, Type = type, DataOffset = 0 };
            var whole = ReferenceDequant(type, bytes[32..], K * N);
            var want = rows.SelectMany(r => whole.AsSpan(r * K, K).ToArray()).ToArray();
            foreach (var model in new[] { new GGUFModel { RawData = bytes, DataStartOffset = 32, Tensors = new[] { t } },
                new GGUFModel { SourceStream = new MemoryStream(bytes), DataStartOffset = 32, Tensors = new[] { t } } })
            {
                AssertClose(want, await model.GetTensorRowsFloat32Async(t, rows), 1e-6f, $"{type} rows: ");
                AssertClose(want[..K], model.GetTensorRowFloat32(t, 7)!, 1e-6f, $"{type} one row: ");
                AssertClose(whole, model.GetTensorFloat32(t)!, 1e-6f, $"{type} whole tensor: ");
            }
        }
    });

    /// <summary>Rows as the file has them, each once, decoded by a kernel, equal the rows the host decodes: how the per-layer table of Gemma 4 E2B gets to the device (<see cref="PleEmbedSource"/>). Three blocks of
    /// 256 values a row, of Q6_K 630 bytes: every other row begins in the middle of a word.</summary>
    [TestMethod(Timeout = 240000)]
    public async Task GGUFRows_Packed_DecodedOnTheDevice() => await RunTest(async accelerator =>
    {
        const int K = 768, N = 9; var rows = new[] { 7, 0, 8, 7, 3, 1 }; int decoded = 0; using var gather = new FusedDequantGather(accelerator);
        foreach (var type in new[] { GGMLType.F32, GGMLType.F16, GGMLType.BF16, GGMLType.Q4_0, GGMLType.Q4_1, GGMLType.Q5_0, GGMLType.Q8_0, GGMLType.Q4_K, GGMLType.Q5_K, GGMLType.Q6_K, GGMLType.MXFP4, GGMLType.IQ4_NL })
        {
            if (!FusedDequantGather.Reads(type, K)) throw new Exception($"{type}: no kernel reads rows of {K}");
            var bytes = type == GGMLType.F32 ? System.Runtime.InteropServices.MemoryMarshal.AsBytes(RandomFloats(K * N, seed: 3).AsSpan()).ToArray() : MakeBlocks(type, K * N, new Random(60 + (int)type));
            var t = new GGUFTensorInfo { Name = "t", Dimensions = new long[] { K, N }, Type = type, DataOffset = 0 }; var model = new GGUFModel { RawData = bytes, DataStartOffset = 0, Tensors = new[] { t } };
            var want = await model.GetTensorRowsFloat32Async(t, rows); var (packed, place) = await model.GetTensorRowsPackedAsync(t, rows); var again = model.GetTensorRowsPacked(t, rows);
            if (packed.Length % 4 != 0 || packed.Length < 5 * GGMLTypes.TypeSize(type, K) || packed.Length >= 5 * GGMLTypes.TypeSize(type, K) + 4) throw new Exception($"{type}: {packed.Length} bytes for five different rows");
            if (!packed.AsSpan().SequenceEqual(again.Bytes) || !place.AsSpan().SequenceEqual(again.Place) || place[0] != place[3]) throw new Exception($"{type}: the two ways to read differ, or a row was read twice");
            using var b = accelerator.Allocate1D(packed); using var at = accelerator.Allocate1D(Array.ConvertAll(place, p => (float)p)); using var o = accelerator.Allocate1D<float>(rows.Length * K);
            gather.GatherAxis0(b.View, at.View, o.View, rows.Length, K, rows.Length, type); await accelerator.SynchronizeAsync();
            AssertClose(want, await o.CopyToHostAsync<float>(0, o.Length), 1e-6f, $"{type}: "); decoded++;
        }
        return $"{decoded} types";
    });

    /// <summary>Many rows at once (duplicates, any order) equal the rows read one by one, over memory, one stream and files; and two tensor
    /// streams over files can be read at the same time.</summary>
    [TestMethod(Timeout = 120000)]
    public async Task GGUFRows_ManyAtOnce_EqualOneByOne() => await RunPureTest(async () =>
    {
        var (whole, _) = await LoadQwen4Tiny();
        var parts = await LoadTinyParts();
        var memory = GGUFParser.Parse(whole);
        GGUFTensorInfo Table(GGUFModel m) => m.Tensors.First(t => t.Name == "per_layer_token_embd.weight");
        int have = (int)Table(memory).Dimensions[1];
        var rnd = new Random(5);
        var rows = Enumerable.Range(0, 3000).Select(_ => rnd.Next(have)).ToArray();   // 3000 of a small table: many duplicates
        rows[0] = have - 1; rows[1] = 0; rows[2] = have - 1;
        var want = rows.SelectMany(r => memory.GetTensorRowFloat32(Table(memory), r)!).ToArray();

        async Task Check(string what, GGUFModel m)
        {
            if (!(await m.GetTensorRowsFloat32Async(Table(m), rows)).AsSpan().SequenceEqual(want)) throw new Exception($"{what}: async rows differ");
            if (!m.GetTensorRowsFloat32(Table(m), rows).AsSpan().SequenceEqual(want)) throw new Exception($"{what}: sync rows differ");
            await ExpectThrows<ArgumentOutOfRangeException>($"{what}: a row past the end", () => m.GetTensorRowsFloat32Async(Table(m), new[] { have }));
        }
        await Check("memory", memory);
        using (var s = TinySplitStream(parts)) { var m = await GGUFParser.ParseHeaderAsync(s); m.SourceStream = s; await Check("split stream", m); }
        if (OperatingSystem.IsBrowser()) return;

        var dir = Directory.CreateTempSubdirectory("ml-gguf-rows-").FullName;
        try
        {
            for (int i = 0; i < 3; i++) await System.IO.File.WriteAllBytesAsync(Path.Combine(dir, TinyPart(i)), parts[i]);
            await using var s = GGUFSplitStream.OpenFile(Path.Combine(dir, TinyPart(0)));
            var m = await GGUFParser.ParseHeaderAsync(s); m.SourceStream = s;
            int mapped = MappedRows.Reads; bool windows = OperatingSystem.IsWindows();
            await Check("files", m);
            if (MappedRows.Reads - mapped != (windows ? 2 : 0)) throw new Exception($"{MappedRows.Reads - mapped} of 2 reads of {rows.Distinct().Count()} rows went through a mapping, Windows: {windows}");
            if (windows)
            {
                // memory that cannot be read is an answer, not the end of the process: the page after the only one of a block is not there
                nint block = VirtualAlloc(0, 8192, 0x2000, 4); VirtualAlloc(block, 4096, 0x1000, 4);
                bool good = MappedRows.Copy(block, new[] { 0, 55 }, 72, new byte[144]), across = MappedRows.Copy(block, new[] { 0, 56 }, 72, new byte[144]), behind = MappedRows.Copy(block, new[] { 0, 60 }, 72, new byte[144]);
                VirtualFree(block, 0, 0x8000);
                if (!good || across || behind) throw new Exception($"rows in the page: {good}, across its end: {across}, behind it: {behind}");
            }
            bool enabled = MappedRows.Enabled;
            try { MappedRows.Enabled = false; await Check("files, read by read", m); } finally { MappedRows.Enabled = enabled; }
            await Task.WhenAll(memory.Tensors.Select(t => Task.Run(async () =>
            {
                using var ts = m.OpenTensorStream(t.Name);
                var got = new byte[ts.Length];
                for (int at = 0; at < got.Length;) at += await ts.ReadAsync(got.AsMemory(at, Math.Min(777, got.Length - at)));
                if (!got.AsSpan().SequenceEqual(memory.GetTensorRawBytes(t))) throw new Exception($"tensor '{t.Name}' read next to the others differs");
            })));
        }
        finally { Directory.Delete(dir, recursive: true); }
    });

    [System.Runtime.InteropServices.DllImport("kernel32")] private static extern nint VirtualAlloc(nint at, nuint size, uint kind, uint protection);
    [System.Runtime.InteropServices.DllImport("kernel32")] private static extern int VirtualFree(nint at, nuint size, uint kind);

    /// <summary>
    /// A prompt in parts: the per-layer rows (Qwen4's n-grams, Gemma 4 E's tokens) of all parts are read into the system's file cache from its start, at most 8 parts ahead of the one that runs, and no further once the prompt is over. The rows are
    /// the same. A file that ends inside the table is an error in every way of reading it, and nothing keeps the file open. Windows.
    /// </summary>
    [TestMethod(Timeout = 120000)]
    public async Task GGUFRows_OfAPrompt_AreReadAhead() => await RunPureTest(async () =>
    {
        if (!OperatingSystem.IsWindows()) throw new UnsupportedTestException("rows are read through a mapping on Windows only");
        await RowsOfAPromptAreReadAhead((await LoadQwen4Tiny()).Gguf);
        await RowsOfAPromptAreReadAhead(await GetHttpClient()!.GetByteArrayAsync("test-models/gemma4e-tiny.gguf"));      // a token's row is its number, no n-grams
    });

    private static async Task RowsOfAPromptAreReadAhead(byte[] whole)
    {
        var dir = Directory.CreateTempSubdirectory("ml-gguf-ahead-").FullName; string path = Path.Combine(dir, "tiny.gguf");
        try
        {
            await System.IO.File.WriteAllBytesAsync(path, whole);
            var memory = PleEmbedSource.TryCreate(GGUFParser.Parse(whole))!;
            var tokens = Enumerable.Range(0, 60).Select(i => i * 37 % 250).ToArray(); const int part = 4;
            if (memory.CanReadAhead || memory.ReadAhead(tokens, 0, part) != null) throw new Exception("a model in memory has nothing to read ahead");
            long end;
            await using (var s = System.IO.File.Open(path, FileMode.Open, FileAccess.Read, FileShare.Read))
            {
                var m = await GGUFParser.ParseHeaderAsync(s); m.SourceStream = s;
                var table = m.Tensors.First(t => t.Name == "per_layer_token_embd.weight"); end = m.GetTensorDataOffset(table) + GGMLTypes.TypeSize(table.Type, table.Dimensions[0] * table.Dimensions[1]);
                var ple = PleEmbedSource.TryCreate(m)!; int before = MappedRows.Prefetches;
                async Task Reaches(int parts, string when)
                {
                    for (int wait = 0; MappedRows.Prefetches - before < parts && wait < 500; wait++) await Task.Delay(10);
                    await Task.Delay(100);      // and does not go on
                    if (MappedRows.Prefetches - before != parts) throw new Exception($"{when}: {MappedRows.Prefetches - before} parts were read ahead, expected {parts}");
                }
                await using (ple.ReadAhead(tokens, 0, part) ?? throw new Exception("the file is not read ahead"))
                {
                    await Reaches(9, "the first part runs");
                    for (int at = 0; at < 12; at += part)
                    {
                        var got = await ple.EmbedAsync(tokens[at..(at + part)], at); var want = await memory.EmbedAsync(tokens[at..(at + part)], at);
                        if (!got.AsSpan().SequenceEqual(want)) throw new Exception($"the rows of tokens {at}.. differ");
                    }
                    await Reaches(11, "the third part runs");
                }
                ple.Rows(tokens.AsSpan(40, part), 40);
                await Reaches(11, "the prompt is over");
                await ple.ReadAhead(tokens[..8], 0, part)!.DisposeAsync();   // the file is cut right after this
                // the whole table behind the load: every byte once, a stop holds nothing, a model in memory has nothing to read
                long size = end - m.GetTensorDataOffset(table); if (memory.BringNear() != null) throw new Exception("a model in memory has no table to bring near");
                using (var near = new PleEmbedSource.TableRead(m, table)) { long got = await near.Done; if (got != size) throw new Exception($"{got} of the table's {size} bytes were read"); }
                // it gives way to tokens that ask for their rows, and goes on when they are done
                ple.Rows(tokens.AsSpan(0, 1), 0); if (!ple.RowsAreWanted()) throw new Exception("a token has just asked for its rows");
                bool wanted = true; int waits = 0;
                using (var near = new PleEmbedSource.TableRead(m, table, () => { waits++; return Volatile.Read(ref wanted); }))
                {
                    await Task.Delay(200); if (near.Done.IsCompleted) throw new Exception($"the table was read beside tokens that need the drive ({waits} questions)");
                    Volatile.Write(ref wanted, false); long got = await near.Done; if (got != size) throw new Exception($"{got} of the table's {size} bytes were read after a pause");
                }
                for (int wait = 0; ple.RowsAreWanted(); wait++) if (wait > 100) throw new Exception("the table read never goes on"); else await Task.Delay(20);
                var stopped = new PleEmbedSource.TableRead(m, table); stopped.Dispose(); if (!stopped.Done.IsCompleted) throw new Exception("a stopped read still runs");
            }
            // the file gets shorter after it was opened; one that is too short from the start is refused before anything is read
            await using (var s = System.IO.File.Open(path, FileMode.Open, FileAccess.Read, FileShare.ReadWrite))
            {
                var m = GGUFParser.Parse(whole); m.SourceStream = s; m.RawData = Array.Empty<byte>();
                using (var cut = System.IO.File.Open(path, FileMode.Open, FileAccess.Write, FileShare.ReadWrite)) cut.SetLength(end - 40);
                await ExpectThrows<InvalidDataException>("a file that ended inside the table before it was opened", () => { GGUFParser.Parse(whole).SourceStream = s; return Task.CompletedTask; });
                var table = m.Tensors.First(t => t.Name == "per_layer_token_embd.weight"); var all = Enumerable.Range(0, (int)table.Dimensions[1]).ToArray();
                bool enabled = MappedRows.Enabled;
                try
                {
                    foreach (bool map in new[] { true, false })
                    {
                        MappedRows.Enabled = map; int reads = MappedRows.Reads;
                        await ExpectThrows<EndOfStreamException>($"a file that ends inside the table, mapped: {map}", () => m.GetTensorRowsFloat32Async(table, all));
                        if (MappedRows.Reads != reads) throw new Exception("rows past the end of the file were mapped");
                    }
                }
                finally { MappedRows.Enabled = enabled; }
            }
        }
        finally { Directory.Delete(dir, recursive: true); }
    }
}
