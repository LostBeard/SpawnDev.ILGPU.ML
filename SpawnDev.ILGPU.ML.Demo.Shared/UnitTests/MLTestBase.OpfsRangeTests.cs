using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.GGUF;
using SpawnDev.ILGPU.ML.Hub;
using SpawnDev.SpawnJS;
using SpawnDev.SpawnJS.JSObjects;
using SpawnDev.SpawnJS.Toolbox;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.ML.Demo.Shared.UnitTests;

public abstract partial class MLTestBase
{
    private async Task<OpfsModelCache> RangeTestCache(string name, long partBytes)
    {
        var cache = new OpfsModelCache(RequireBrowserRuntime()) { CacheDirectoryName = name, PartBytes = partBytes };
        if (!await cache.IsAvailableAsync()) throw new UnsupportedTestException("OPFS unavailable in this context");
        await cache.ClearAllAsync();
        return cache;
    }

    /// <summary>In shared memory exactly where the page has it and the reader works on sync handles: otherwise the fast way did not run, and nobody would notice.</summary>
    private static void CheckShared(Uint8Array got, bool sync, string what)
    {
        bool shared = got.JSRef!.Get<string>("buffer.constructor.name") == "SharedArrayBuffer", page = SpawnJSRuntime.Instance.Has("SharedArrayBuffer");
        if (shared != (sync && page && OpfsEntryStream.SharedReads)) throw new Exception($"{what}: the bytes are {(shared ? "" : "not ")}in shared memory (sync handles {sync}, the page has shared memory: {page})");
    }

    /// <summary>On a page without shared memory, in WebKit, a load gives the memory of every piece of the file back as soon as it is on the device (<see cref="UploadRoom"/>), and never that of a window which later reads are served from.</summary>
    [TestMethod(Timeout = 120000)]
    public async Task GgufBatchDecoder_InWebKit_ALoadGivesItsArraysBack() => await RunTest(async accelerator =>
    {
        if (accelerator.AcceleratorType != AcceleratorType.WebGPU) throw new UnsupportedTestException("a browser's WebGPU");
        var http = GetHttpClient() ?? throw new UnsupportedTestException("HttpClient not available"); var file = await http.GetByteArrayAsync("test-train/tiny-llama-f16.gguf");
        using var cache = await RangeTestCache("ilgpu-ml-test-arrays-back", 200_000); bool? webKit = DeviceRoom.WebKit; bool shared = OpfsEntryStream.SharedReads; int size = UploadRoom.Piece;
        async Task<(float[] Scores, int Freed)> Load(Stream from, bool inWebKit)
        {
            DeviceRoom.WebKit = inWebKit; int before = UploadRoom.Freed; using var dec = await SpawnDev.ILGPU.ML.Pipelines.GgufBatchDecoder.CreateAsync(accelerator, from, 64, 1); int freed = UploadRoom.Freed - before;
            await dec.PrefillAsync(new[] { 5, 9, 1, 30, 7 }); return (await dec.ReadLogitsAsync(), freed);
        }
        try
        {
            await cache.PutAsync("tiny", new MemoryStream(file)); OpfsEntryStream.SharedReads = false; UploadRoom.Piece = 4096;
            async Task<Stream> Entry() => await cache.OpenCachedAsync("tiny") ?? throw new Exception("the entry is not there");
            var memory = await Load(new MemoryStream(file), false);
            await using var a = await Entry(); var phone = await Load(a, true);
            await using var b = await Entry(); var other = await Load(b, false);
            await using var c = new JSReadAheadStream(await Entry(), 64 * 1024); var window = await Load(c, true);
            if (phone.Freed < 20) throw new Exception($"only {phone.Freed} arrays given back"); if (other.Freed != 0 || window.Freed != 0) throw new Exception($"{other.Freed} given back outside of WebKit, {window.Freed} of a window");
            foreach (var (got, what) in new[] { (phone, "given back"), (other, "outside of WebKit"), (window, "through a window") })
                for (int i = 0; i < memory.Scores.Length; i++) if (BitConverter.SingleToInt32Bits(memory.Scores[i]) != BitConverter.SingleToInt32Bits(got.Scores[i])) throw new Exception($"{what}, score {i}: {got.Scores[i]:R}, from memory {memory.Scores[i]:R}");
            Console.WriteLine($"[UploadRoom] {phone.Freed} arrays given back, the scores are the same");
        }
        finally { DeviceRoom.WebKit = webKit; OpfsEntryStream.SharedReads = shared; UploadRoom.Piece = size; await cache.ClearAllAsync(); }
    });

    /// <summary>Many small ranges of a cached entry in one call: any order, across the borders of its part files, with the sync handles and without them. An open reader locks the files, so
    /// deleting the entry (or all of them) while it is open must still remove every byte; afterwards the stream says it cannot read ranges any more.</summary>
    [TestMethod(Timeout = 120000)]
    public async Task OpfsModelCache_RangeReads_AndDeleteWhileOpen() => await RunTest(async accelerator =>
    {
        const int Size = 1_000_003, Part = 100_000, Count = 72;
        using var cache = await RangeTestCache("ilgpu-ml-test-ranges", Part);
        var file = new byte[Size]; new Random(3).NextBytes(file);
        var rnd = new Random(4);
        var offsets = Enumerable.Range(0, 400).Select(_ => (long)rnd.Next(Size - Count)).Concat(Enumerable.Range(1, 9).Select(p => (long)p * Part - Count / 2)).Concat(new long[] { 0, Size - Count }).OrderBy(_ => rnd.Next()).ToArray();
        try
        {
            foreach (bool sync in new[] { true, false })
            {
                OPFSRangeReader.SyncAccessEnabled = sync;
                foreach (bool all in new[] { false, true })
                {
                    await cache.PutAsync("ranges", new MemoryStream(file));
                    await using var stream = await cache.OpenCachedAsync("ranges") ?? throw new Exception("the entry is not there");
                    var ranges = stream as IRangeReadStream ?? throw new Exception($"{stream.GetType().Name} reads no ranges");
                    using (var got = await ranges.ReadRangesAsync(offsets, Count) ?? throw new Exception("no ranges from an open entry"))
                    {
                        var bytes = got.ReadBytes(); CheckShared(got, sync, $"sync {sync}");
                        for (int i = 0; i < offsets.Length; i++)
                            if (!bytes.AsSpan(i * Count, Count).SequenceEqual(file.AsSpan((int)offsets[i], Count))) throw new Exception($"sync {sync}: the range at {offsets[i]} is wrong");
                    }
                    var front = new byte[5000]; stream.Position = 99_000; await stream.ReadExactlyAsync(front);    // the stream itself, beside the reader
                    if (!front.AsSpan().SequenceEqual(file.AsSpan(99_000, 5000))) throw new Exception("the stream reads something else beside the reader");
                    if (all) await cache.ClearAllAsync(); else await cache.RemoveAsync("ranges");
                    long left = await cache.GetCacheSizeAsync();
                    if (left != 0 || await cache.IsCompleteAsync("ranges")) throw new Exception($"sync {sync}, {(all ? "all" : "one")} removed with a reader open: {left} bytes are left");
                    if (await ranges.ReadRangesAsync(offsets, Count) != null) throw new Exception("ranges from a removed entry");
                }
            }
        }
        finally { OPFSRangeReader.SyncAccessEnabled = true; await cache.ClearAllAsync(); }
    });

    /// <summary>A load's parts read ahead in groups are the file's bytes, whatever the reader of the stream does: asks for something else in between, skips parts, meets a tensor twice, has the entry deleted under it or stops half way.
    /// And they do come through shared memory where the page has it, all of its memory given back at the end.</summary>
    [TestMethod(Timeout = 120000)]
    public async Task ReadAheadStream_GivesTheFilesBytes() => await RunTest(async accelerator =>
    {
        const int Size = 1_000_004, Piece = 50_000; using var cache = await RangeTestCache("ilgpu-ml-test-ahead", 100_000); var (wasBytes, wasGroups) = (ReadAheadStream.GroupBytes, ReadAheadStream.Groups);
        var file = new byte[Size]; new Random(9).NextBytes(file); var rnd = new Random(10);
        var tensors = new List<(long At, int Bytes)>(); for (long at = 12; at < Size - 130_000;) { int bytes = rnd.Next(1, 30_000) * 4; tensors.Add((at, bytes)); at += bytes + rnd.Next(3) * 4096; }
        tensors.Insert(5, tensors[4]); tensors.Add(tensors[^1]);
        bool page = SpawnJSRuntime.Instance.Has("SharedArrayBuffer"); int pieces = tensors.Distinct().Sum(t => (t.Bytes + Piece - 1) / Piece);
        async Task Check(Stream s, long at, int bytes, string what)
        {
            for (int done = 0; done < bytes; done += Piece)
            {
                int want = Math.Min(Piece, bytes - done); s.Position = at + done; using var got = await ((IJSReadStream)s).ReadUint8ArrayAsync(want);
                if (s.Position != at + done + want || !got.ReadBytes().AsSpan().SequenceEqual(file.AsSpan((int)at + done, want))) throw new Exception($"{what}: {want} bytes at {at + done} are wrong, the position is {s.Position}");
            }
        }
        try
        {
            foreach (var (groupBytes, groups) in new[] { (120_000, 3), (20_000, 2), (4_000_000, 3) })     // several parts a group; every part larger than a group; one group
            {
                (ReadAheadStream.GroupBytes, ReadAheadStream.Groups) = (groupBytes, groups); string how = $"groups of {groupBytes}";
                await cache.PutAsync("ahead", new MemoryStream(file)); await using var below = await cache.OpenCachedAsync("ahead") ?? throw new Exception("the entry is not there");
                int served = ReadAheadStream.Served, dropped = SharedReadMemory.Dropped;
                await using (var s = ReadAheadStream.Over(below, tensors, Piece, default))
                {
                    if (page != s is ReadAheadStream) throw new Exception($"{how}: a {s.GetType().Name}, the page has shared memory: {page}");
                    foreach (var (at, bytes) in tensors) await Check(s, at, bytes, how);
                }
                if (page && ReadAheadStream.Served - served < pieces) throw new Exception($"{how}: {ReadAheadStream.Served - served} of {pieces} parts came through shared memory");
                await using (var s = ReadAheadStream.Over(below, tensors, Piece, default))
                    for (int i = 0; i < tensors.Count; i += i == 6 ? 5 : 1)        // four are skipped
                    {
                        await Check(s, tensors[i].At, tensors[i].Bytes, how + ", some skipped"); if (i % 3 == 0) await Check(s, rnd.Next(Size - 70_000), 70_000, how + ", not announced");
                        var host = new byte[777]; s.Position = 4321; await s.ReadExactlyAsync(host); if (s.Position != 5098 || !host.AsSpan().SequenceEqual(file.AsSpan(4321, 777))) throw new Exception($"{how}: into host memory: wrong bytes");
                    }
                await using (var s = ReadAheadStream.Over(below, tensors, Piece, default)) await Check(s, tensors[0].At, tensors[0].Bytes, how + ", then stopped");       // the others are on their way
                if (SharedReadMemory.Dropped != dropped) throw new Exception($"{how}: {SharedReadMemory.Dropped - dropped} buffers did not come back");
                await using (var s = ReadAheadStream.Over(below, tensors, Piece, default))
                {
                    await Check(s, tensors[0].At, tensors[0].Bytes, how); await cache.RemoveAsync("ahead"); long left = await cache.GetCacheSizeAsync();
                    if (left != 0) throw new Exception($"{how}: removed while it was read ahead, {left} bytes are left");
                    // a removed file's bytes may be gone or still there, but wrong ones must not come
                    try { foreach (var (at, bytes) in tensors) await Check(s, at, bytes, how + ", removed"); } catch (Exception ex) when (!ex.Message.Contains("are wrong")) { }
                }
            }
        }
        finally { (ReadAheadStream.GroupBytes, ReadAheadStream.Groups) = (wasBytes, wasGroups); await cache.ClearAllAsync(); }
    });

    // The bytes of a file whose value at every place is known, so that a large one needs no memory: byte i is i's lowest byte xor its third and fourth.
    private sealed class PlaceStream(long length, long from = 0) : Stream
    {
        public static byte At(long i) => (byte)(i ^ (i >> 16) ^ (i >> 24));
        public override bool CanRead => true; public override bool CanSeek => true; public override bool CanWrite => false; public override long Length => length; public override long Position { get; set; }
        public override int Read(byte[] buffer, int offset, int count) => Read(buffer.AsSpan(offset, count));
        public override int Read(Span<byte> to) { int n = (int)Math.Min(to.Length, length - Position); for (int i = 0; i < n; i++) to[i] = At(from + Position + i); Position += n; return n; }
        public override long Seek(long offset, SeekOrigin origin) => Position = origin switch { SeekOrigin.Begin => offset, SeekOrigin.Current => Position + offset, _ => length + offset };
        public override void Flush() { } public override void SetLength(long value) => throw new NotSupportedException(); public override void Write(byte[] buffer, int offset, int count) => throw new NotSupportedException();
    }

    /// <summary>What the expert store builds on (Plans/qwen4-browser-2026-12-23.md): calls for the next blocks while earlier ones still run give each its own bytes, whichever ends first, and an array that was handed out does
    /// not change when more is read.</summary>
    [TestMethod(Timeout = 120000)]
    public async Task OpfsModelCache_RangeReads_OverlapAndStayAsTheyAre() => await RunTest(async accelerator =>
    {
        const int Size = 6_000_000, Part = 1_000_000; using var cache = await RangeTestCache("ilgpu-ml-test-ranges-overlap", Part); var rnd = new Random(8);
        try
        {
            await cache.PutAsync("overlap", new PlaceStream(Size)); await using var stream = await cache.OpenCachedAsync("overlap") ?? throw new Exception("the entry is not there"); var ranges = (IRangeReadStream)stream;
            for (int round = 0; round < 3; round++)
            {
                // large and small calls mixed, so that later ones can end before earlier ones
                var asked = Enumerable.Range(0, 12).Select(c => (Count: c % 3 == 0 ? 400_000 : 100 + c, Offsets: Enumerable.Range(0, c % 3 == 0 ? 6 : 1 + c).Select(_ => (long)rnd.Next(Size - 400_000)).ToArray())).ToArray();
                var got = await Task.WhenAll(asked.Select(a => ranges.ReadRangesAsync(a.Offsets, a.Count)));
                using (await ranges.ReadRangesAsync(new long[] { 5, 77_777 }, 300_000)) { }        // one more after they were handed out
                for (int c = 0; c < asked.Length; c++)
                {
                    using var array = got[c] ?? throw new Exception($"call {c}: no ranges"); var bytes = array.ReadBytes(); var (count, offsets) = asked[c]; if (bytes.Length != count * offsets.Length) throw new Exception($"call {c}: {bytes.Length} bytes");
                    for (int r = 0; r < offsets.Length; r++) for (int i = 0; i < count; i += i < 64 || i > count - 64 ? 1 : 97) if (bytes[r * count + i] != PlaceStream.At(offsets[r] + i)) throw new Exception($"round {round}, call {c}, range {r} at {offsets[r]}: byte {i} is wrong");
                }
            }
        }
        finally { await cache.ClearAllAsync(); }
    });

    /// <summary>
    /// The shared memory of range reads is used again (<see cref="SharedReadMemory"/>): a browser keeps what workers have written into, 16 GB of it end a page. 100 reads, then pairs that are held at the same time, take a handful of buffers,
    /// and every array has its own bytes for as long as it is held. The memory of a read that failed is not used again.
    /// </summary>
    [TestMethod(Timeout = 180000)]
    public async Task OpfsModelCache_RangeReads_UseTheirMemoryAgain() => await RunTest(async accelerator =>
    {
        const int Size = 6_000_000, Part = 1_000_000; using var cache = await RangeTestCache("ilgpu-ml-test-ranges-again", Part); if (!SharedArrayBuffer.Supported) throw new UnsupportedTestException("no shared memory on this page"); var rnd = new Random(9);
        static void Bytes(Uint8Array array, long[] offsets, int[] counts, string what)
        {
            var bytes = array.ReadBytes(); int to = 0; if (bytes.Length != counts.Sum()) throw new Exception($"{what}: {bytes.Length} bytes");
            for (int r = 0; r < offsets.Length; to += counts[r++]) for (int i = 0; i < counts[r]; i += i < 64 || i > counts[r] - 64 ? 1 : 53) if (bytes[to + i] != PlaceStream.At(offsets[r] + i)) throw new Exception($"{what}, range {r} at {offsets[r]}: byte {i} is wrong");
        }
        (long[] Offsets, int[] Counts) Some(int most) { int n = 1 + rnd.Next(5); var counts = Enumerable.Range(0, n).Select(_ => 1 + rnd.Next(most)).ToArray(); return (counts.Select(k => (long)rnd.Next(Size - k)).ToArray(), counts); }
        try
        {
            await cache.PutAsync("again", new PlaceStream(Size)); await using var stream = await cache.OpenCachedAsync("again") ?? throw new Exception("the entry is not there"); var ranges = (IRangeReadStream)stream;
            int made = SharedReadMemory.Made, dropped = SharedReadMemory.Dropped;
            for (int i = 0; i < 100; i++) { var (offsets, counts) = Some(400_000); using var got = await ranges.ReadRangesAsync(offsets, counts) ?? throw new Exception("no ranges"); CheckShared(got, true, $"read {i}"); Bytes(got, offsets, counts, $"read {i}"); }
            int one = SharedReadMemory.Made - made; if (one > 2) throw new Exception($"100 reads one after another of up to 2 MB made {one} buffers");      // of 1 and of 2 MB
            for (int i = 0; i < 40; i++)
            {
                var (a, b) = (Some(400_000), Some(400_000)); var got = await Task.WhenAll(ranges.ReadRangesAsync(a.Offsets, a.Counts), ranges.ReadRangesAsync(b.Offsets, b.Counts)); using var first = got[0]!; using var second = got[1]!;
                var c = Some(50_000); using (var third = await ranges.ReadRangesAsync(c.Offsets, c.Counts)) Bytes(third!, c.Offsets, c.Counts, $"pair {i}, a third read");      // while both are held
                Bytes(first, a.Offsets, a.Counts, $"pair {i}, the first"); Bytes(second, b.Offsets, b.Counts, $"pair {i}, the second");
            }
            // given back twice, as a using around something that disposes itself does it: still one buffer, not the same one for the next two reads
            var twice = (await ranges.ReadRangesAsync(new[] { 1L }, new[] { 1_500_000 }))!; twice.Dispose(); twice.Dispose();
            for (int i = 0; i < 3; i++)
            {
                using var first = await ranges.ReadRangesAsync(new[] { 10L + i }, new[] { 1_500_000 }); using var second = await ranges.ReadRangesAsync(new[] { 2_000_000L + i }, new[] { 1_500_000 }); using var third = await ranges.ReadRangesAsync(new[] { 4_000_000L + i }, new[] { 1_500_000 });
                Bytes(first!, new[] { 10L + i }, new[] { 1_500_000 }, "after giving back twice, the first"); Bytes(second!, new[] { 2_000_000L + i }, new[] { 1_500_000 }, "after giving back twice, the second"); Bytes(third!, new[] { 4_000_000L + i }, new[] { 1_500_000 }, "after giving back twice, the third");
            }
            // pairs with a third: three of 1 MB at most and two of 2, of which two of each are kept; a third one is made anew each time it is needed
            int kept = SharedReadMemory.Made; for (int i = 0; i < 100; i++) { var (offsets, counts) = Some(400_000); using var got = await ranges.ReadRangesAsync(offsets, counts); Bytes(got!, offsets, counts, $"afterwards, read {i}"); }
            if (SharedReadMemory.Made != kept) throw new Exception($"{SharedReadMemory.Made - kept} more buffers for 100 reads, though some are kept"); if (SharedReadMemory.Dropped != dropped) throw new Exception("a buffer was dropped without a failure");

            // a file that is shorter than when the reader looked: one worker fails while others write. Its memory must not come back
            await cache.PutAsync("bad", new PlaceStream(Size)); await using var bad = (OpfsEntryStream)(await cache.OpenCachedAsync("bad") ?? throw new Exception("the entry is not there"));
            using (var warm = await bad.ReadRangesAsync(new[] { 5L }, new[] { 100 })) Bytes(warm!, new[] { 5L }, new[] { 100 }, "before the change");       // opens the reader, and the first file only
            using (var w = await bad.Files![4].CreateWritable()) { await w.Write(new byte[10]); await w.Close(); }
            var (at, sizes) = (Enumerable.Range(0, 6).Select(f => f * (long)Part).ToArray(), Enumerable.Repeat(900_000, 6).ToArray()); bool threw = false; made = SharedReadMemory.Made; int free = SharedReadMemory.Kept(sizes.Sum());      // an earlier test of this page may have left some of this size
            try { using var got = await bad.ReadRangesAsync(at, sizes); } catch (Exception) { threw = true; } if (!threw) throw new Exception("a read of a file that has changed did not fail");
            int left = Math.Max(0, free - 1);
            if (SharedReadMemory.Dropped != dropped + 1 || SharedReadMemory.Made != made + (free == 0 ? 1 : 0) || SharedReadMemory.Kept(sizes.Sum()) != left) throw new Exception($"the failed read: {SharedReadMemory.Made - made} buffers made, {SharedReadMemory.Dropped - dropped} dropped, {SharedReadMemory.Kept(sizes.Sum())} kept, {free} before");
            using (var got = await ranges.ReadRangesAsync(at, sizes)) Bytes(got!, at, sizes, "after a failed read"); if (SharedReadMemory.Made != made + Math.Max(0, 2 - free)) throw new Exception("the next read got the memory of the failed one");
            Console.WriteLine($"[shared reads] 100 reads: {one} buffers; 1 of a failed read dropped");
        }
        finally { await cache.ClearAllAsync(); }
    });

    /// <summary>
    /// Ranges with a count each, from any file of a split model, in ONE call and one array in the order asked for: what the expert store reads for a block, whose tensors can lie in two files. Also over a file's part borders,
    /// ranges of nothing, calls that overlap, and a model in one file. The one reader over all files goes when any of them is deleted: the delete works, nothing is left, and the stream says it reads no ranges any more.
    /// </summary>
    [TestMethod(Timeout = 120000)]
    public async Task GgufSplit_RangesOfSeveralFiles_InOneCall() => await RunTest(async accelerator =>
    {
        const int Part = 300_000; long[] sizes = { 1_000_003, 777, 2_500_000 }; using var cache = await RangeTestCache("ilgpu-ml-test-ranges-split", Part); var rnd = new Random(12); int across = 0;
        async Task<Stream> Model(int files)
        {
            var parts = new List<Stream>(); long at = 0;
            for (int f = 0; f < files; f++) { await cache.PutAsync($"file{f}", new PlaceStream(sizes[f], at)); parts.Add(await cache.OpenCachedAsync($"file{f}") ?? throw new Exception("the entry is not there")); at += sizes[f]; }
            return files == 1 ? parts[0] : GGUFSplitStream.Create(parts);
        }
        async Task Check(IRangeReadStream ranges, long[] offsets, int[] counts, string what)
        {
            int calls = OpfsEntryStream.RangeCalls; using var got = await ranges.ReadRangesAsync(offsets, counts) ?? throw new Exception($"{what}: no ranges"); var bytes = got.ReadBytes(); int to = 0;
            if (OpfsEntryStream.RangeCalls == calls) throw new Exception($"{what}: not read by a range reader"); if (bytes.Length > 0) CheckShared(got, true, what);
            for (int r = 0; r < offsets.Length; to += counts[r++]) for (int i = 0; i < counts[r]; i += i < 64 || i > counts[r] - 64 ? 1 : 61) if (bytes[to + i] != PlaceStream.At(offsets[r] + i)) throw new Exception($"{what}, range {r}, {counts[r]} bytes at {offsets[r]}: byte {i} is wrong");
            if (to != bytes.Length) throw new Exception($"{what}: {bytes.Length} bytes for {to}");
        }
        try
        {
            foreach (int files in new[] { 1, 3 })
            {
                await using var stream = await Model(files); var ranges = stream as IRangeReadStream ?? throw new Exception($"{stream.GetType().Name} reads no ranges"); long length = stream.Length; var running = new List<Task>();
                for (int c = 0; c < 24; c++)
                {
                    // like experts: three tensors far apart, each with a size of its own, expert after expert; now and then nothing, or up to the last byte
                    int n = 3 * (1 + rnd.Next(6)); var counts = Enumerable.Range(0, n).Select(i => c % 6 == 5 && i % 4 == 0 ? 0 : 256 * (1 + i % 3) * (1 + rnd.Next(200))).ToArray(); var offsets = counts.Select((k, i) => i == n - 1 && c % 3 == 0 ? length - k : (long)(rnd.NextDouble() * (length - k))).ToArray();
                    if (files == 3 && offsets.Min() < sizes[0] && offsets.Max() >= sizes[0] + sizes[1]) across++;
                    running.Add(Check(ranges, offsets, counts, $"{files} file(s), call {c}")); if (c % 5 == 4) await Task.WhenAll(running);
                }
                await Task.WhenAll(running);
                if (files == 3) await Check(ranges, new[] { sizes[0] - 100, sizes[0], sizes[0] + 770, 0 }, new[] { 100, 777, 300, 5 }, "over the files' borders");
                // one size for all ranges (rows of a table) takes the same reader: a second one on a file would find it locked where a browser has no read-only handles
                var rows = Enumerable.Range(0, 30).Select(_ => (long)(rnd.NextDouble() * (length - 72))).ToArray();
                using (var got = await ranges.ReadRangesAsync(rows, 72) ?? throw new Exception($"{files} file(s): no rows")) { var b = got.ReadBytes(); for (int i = 0; i < b.Length; i++) if (b[i] != PlaceStream.At(rows[i / 72] + i % 72)) throw new Exception($"{files} file(s): row {i / 72} is wrong"); }
                if (stream is GGUFSplitStream split && split.Parts.Any(p => ((OpfsEntryStream)p).UsesSyncAccess != null)) throw new Exception("a file of the split model has a reader of its own beside the one over all files");
                string gone = $"file{files - 1}"; await cache.RemoveAsync(gone);        // while the reader over all of them is open
                if (await cache.IsCompleteAsync(gone)) throw new Exception($"{files} file(s): {gone} is still there");
                if (await ranges.ReadRangesAsync(new long[] { 0 }, new[] { 10 }) != null) throw new Exception($"{files} file(s): ranges after one of the files was deleted");
                await cache.ClearAllAsync(); if (await cache.GetCacheSizeAsync() is not 0 and var left) throw new Exception($"{files} file(s): {left} bytes are left");
            }
            if (across < 12) throw new Exception($"only {across} calls had ranges in the first and the last file");
        }
        finally { await cache.ClearAllAsync(); }
    });

    /// <summary>Time of <see cref="IRangeReadStream"/>'s reads for pieces of Qwen4's experts (0.45 MB; the file is in the system's cache): the ranges of a block in one part file, spread over the files, and several blocks at
    /// once. Lines start with [expert reads].</summary>
    [TestMethod(Timeout = 300000, Category = "Benchmark")]
    public async Task OpfsRange_ExpertReads_Benchmark() => await RunTest(async accelerator =>
    {
        if (accelerator.AcceleratorType != AcceleratorType.WebGPU) throw new UnsupportedTestException("one browser lane is enough: no kernels");
        try { foreach (bool shared in new[] { false, true, false, true }) { OpfsEntryStream.SharedReads = shared; await ExpertReads(shared ? "SHARED memory" : "arrays put together"); } } finally { OpfsEntryStream.SharedReads = true; }
    });

    private async Task ExpertReads(string way)
    {
        const int Count = 471_040, Files = 24; const long Part = 16L << 20;      // more files than the reader has workers, as a model has: then a file belongs to one worker
        using var cache = await RangeTestCache("ilgpu-ml-test-ranges-experts", Part); var rnd = new Random(9); var line = new List<string>();
        try
        {
            await cache.PutAsync("experts", new PlaceStream(Files * Part)); await using var stream = await cache.OpenCachedAsync("experts") ?? throw new Exception("the entry is not there"); var ranges = (IRangeReadStream)stream;
            long[] Places(int n, int files) => Enumerable.Range(0, n).Select(i => i % files * Part + rnd.Next((int)(Part - Count))).ToArray();
            async Task<double> Time(Func<Task> read) { var ms = new List<double>(); for (int r = 0; r < 13; r++) { var t = System.Diagnostics.Stopwatch.StartNew(); await read(); ms.Add(t.Elapsed.TotalMilliseconds); } return ms.Skip(2).Order().ElementAt(5); }
            async Task Read(long[] at) { using var got = await ranges.ReadRangesAsync(at, Count) ?? throw new Exception("no ranges"); if (got.Length != at.Length * Count) throw new Exception($"{got.Length} bytes"); }
            foreach (int n in new[] { 1, 5, 8, 40 }) line.Add($"{n} ranges in one file {await Time(() => Read(Places(n, 1))):F1} ms, over 8 files {await Time(() => Read(Places(n, 8))):F1}");
            foreach (int calls in new[] { 1, 2, 4 }) line.Add($"{calls} calls of 5 at once, a file each {await Time(() => Task.WhenAll(Enumerable.Range(0, calls).Select(c => Read(Places(5, 1).Select(o => o + c * Part).ToArray())))):F1} ms");
            // 40 blocks with 1.5 misses each, three tensors an expert: a call for each tensor, a call for each block
            long[] Block(int b) => Places(b % 2 == 0 ? 1 : 2, 1).SelectMany(o => new[] { o, o + Part * 2, o + Part * 4 }).ToArray(); var blocks = Enumerable.Range(0, 40).Select(Block).ToArray(); int[] Counts(long[] at) => at.Select(_ => Count).ToArray();
            async Task One(long[] at) { using var got = await ranges.ReadRangesAsync(at, Counts(at)) ?? throw new Exception("no ranges"); }
            line.Add($"a token (40 blocks, 60 experts) one block after another, three calls a block {await Time(async () => { foreach (var b in blocks) await Task.WhenAll(Enumerable.Range(0, 3).Select(t => One(b.Where((_, i) => i % 3 == t).ToArray()))); }):F1} ms, one call a block {await Time(async () => { foreach (var b in blocks) await One(b); }):F1}");
            Console.WriteLine($"[expert reads] {way}, {Count} bytes a range: {string.Join("; ", line)}");
        }
        finally { await cache.ClearAllAsync(); }
    }

    /// <summary>The same entry open somewhere else, as in a second tab (here: a worker of its own). Held for reading where the browser has read-only handles (Chrome; not Firefox): ranges still go through sync handles. Held exclusively: they come from Blob
    /// slices, with the same bytes. Either way a delete fails, says so, and leaves the entry whole, also when only ONE of its files is held (a tab opens a file at its first range). The other side then dies without closing anything (a crashed tab): its locks go
    /// with it, ranges are fast again and the delete works.</summary>
    [TestMethod(Timeout = 120000)]
    public async Task OpfsModelCache_RangeReads_WhileAnotherPageHoldsTheFiles() => await RunTest(async accelerator =>
    {
        const int Size = 300_000, Part = 100_000, Count = 72;
        using var cache = await RangeTestCache("ilgpu-ml-test-ranges-held", Part);
        var file = new byte[Size]; new Random(5).NextBytes(file);
        var offsets = Enumerable.Range(0, 100).Select(i => (long)(i * 2971 % (Size - Count))).ToArray();
        var notes = new List<string>();
        async Task<bool> Ranges(string what)   // right bytes; true = through sync handles
        {
            await using var stream = (OpfsEntryStream)(await cache.OpenCachedAsync("held") ?? throw new Exception($"{what}: the entry is gone"));
            using var got = await stream.ReadRangesAsync(offsets, Count) ?? throw new Exception($"{what}: no ranges");
            var bytes = got.ReadBytes();
            for (int i = 0; i < offsets.Length; i++) if (!bytes.AsSpan(i * Count, Count).SequenceEqual(file.AsSpan((int)offsets[i], Count))) throw new Exception($"{what}: the range at {offsets[i]} is wrong");
            return stream.UsesSyncAccess == true;
        }
        try
        {
            foreach (var (mode, onlyMiddle) in new[] { ("read-only", false), ("readwrite", false), ("read-only", true), ("readwrite", true) })
            {
                string held = onlyMiddle ? mode + ", one of three files" : mode;
                await cache.PutAsync("held", new MemoryStream(file));
                using var other = QuickWorker.CreateWorkerFromJS("""
                    const held = [];
                    self.onmessage = async ({ data: [mode, paths, use] }) => {
                        await new Promise(ok => navigator.locks.request(use, { mode: 'shared' }, () => { ok(); return new Promise(() => {}) }));      // as a tab whose reader is open: Safari 26 and iOS delete open files
                        let shares = true; const files = [];      // by path: Safari does not send a file handle to a worker
                        for (const path of paths) { let d = await navigator.storage.getDirectory(); for (const n of path.slice(0, -1)) d = await d.getDirectoryHandle(n); files.push(await d.getFileHandle(path.at(-1))); }
                        try { for (const f of files) held.push(await f.createSyncAccessHandle({ mode })); } catch (e) { self.postMessage(`${e}`); return; }
                        try { (await files[0].createSyncAccessHandle({ mode })).close(); } catch { shares = false; }     // a second handle beside the first: Chrome's read-only ones; Firefox has none, there every handle is alone
                        self.postMessage(shares ? 'held, shared' : 'held, alone');
                    };
                    """);
                var answer = new TaskCompletionSource<string>(); bool shares;
                other.OnMessage += e => answer.TrySetResult(e.GetData<string>());
                await using (var s = (OpfsEntryStream)(await cache.OpenCachedAsync("held"))!)
                {
                    using var navigator = SpawnJSRuntime.Instance!.Get<Navigator>("navigator"); using var storage = navigator.Storage; using var root = await storage.GetDirectory();
                    var paths = new List<string[]>(); foreach (var f in onlyMiddle ? new[] { s.Files![1] } : s.Files!.ToArray()) paths.Add((await root.Resolve(f))!.ToArray());
                    other.PostMessage(new object[] { mode, paths.ToArray(), OpfsEntryStream.UseLock(s.Id) });
                    if (await answer.Task.WaitAsync(TimeSpan.FromSeconds(10)) is var a && !a.StartsWith("held")) throw new Exception($"{mode}: the other side could not open the files: {a}"); shares = a == "held, shared"; if (shares && mode != "read-only") throw new Exception("two handles that may write share a file");
                }
                bool sync = await Ranges($"held {held}");
                if (sync != shares) throw new Exception($"held {held}: ranges through {(sync ? "sync handles" : "slices")}");
                string? refused = null;
                try { await cache.RemoveAsync("held"); } catch (IOException e) { refused = e.Message; }
                if (refused?.Contains("another tab") != true) throw new Exception($"held {held}: the delete did not say why it cannot: {refused ?? "no error"}");
                if (!await cache.IsCompleteAsync("held") || await cache.GetCacheSizeAsync() < Size) throw new Exception($"held {held}: the refused delete left {await cache.GetCacheSizeAsync()} bytes, complete {await cache.IsCompleteAsync("held")}");
                await Ranges($"held {held}, after the refused delete");

                other.Terminate();                                                          // no close(): a crash
                var sw = System.Diagnostics.Stopwatch.StartNew();
                while (!await Ranges("after the crash")) { if (sw.ElapsedMilliseconds > 5000) throw new Exception($"held {held}: 5 s after the other side died its lock is still there"); await Task.Delay(50); }
                notes.Add($"{held}: free again {sw.ElapsedMilliseconds} ms after the crash");
                await cache.RemoveAsync("held");
                if (await cache.GetCacheSizeAsync() != 0) throw new Exception($"held {held}: the entry is still there after the crash");
            }
            Console.WriteLine("[OpfsRanges] " + string.Join("; ", notes));
        }
        finally { await cache.ClearAllAsync(); }
    });

    /// <summary>Rows of a cached GGUF's n-gram table (what every Qwen4 token needs 16 of) through the range reader: the values of the same rows from memory, for a model in one file and in
    /// three, and with the reader closed for a delete in between, when the rows come one by one again.</summary>
    [TestMethod(Timeout = 120000)]
    public async Task GgufRows_FromTheBrowserCache_InOneCall() => await RunTest(async accelerator =>
    {
        var http = GetHttpClient() ?? throw new UnsupportedTestException("HttpClient not available");
        using var cache = await RangeTestCache("ilgpu-ml-test-rows", 64 * 1024);
        try
        {
            var memory = GGUFParser.Parse(await http.GetByteArrayAsync("test-models/qwen4exp-tiny.gguf"));
            foreach (var names in new[] { new[] { "qwen4exp-tiny.gguf" }, Enumerable.Range(1, 3).Select(i => $"qwen4exp-tiny-split-{i:D5}-of-00003.gguf").ToArray() })
            {
                var parts = new List<Stream>();
                foreach (var n in names)
                {
                    await cache.PutAsync(n, new MemoryStream(await http.GetByteArrayAsync("test-models/" + n)));
                    parts.Add(await cache.OpenCachedAsync(n) ?? throw new Exception($"{n} is not in the cache"));
                }
                await using var source = parts.Count == 1 ? parts[0] : GGUFSplitStream.Create(parts);
                var model = await GGUFParser.ParseHeaderAsync(source); model.SourceStream = source;
                GGUFTensorInfo Table(GGUFModel m) => m.Tensors.First(t => t.Name == "per_layer_token_embd.weight");
                var rnd = new Random(names.Length); int have = (int)Table(memory).Dimensions[1];
                var rows = Enumerable.Range(0, 300).Select(_ => rnd.Next(have)).ToArray();
                var want = memory.GetTensorRowsFloat32(Table(memory), rows);
                foreach (bool open in new[] { true, false })
                {
                    if (!open) await OpfsEntryStream.CloseReadersAsync(id => id.StartsWith("ilgpu-ml-test-rows/"));
                    int calls = OpfsEntryStream.RangeCalls;
                    var got = await model.GetTensorRowsFloat32Async(Table(model), rows);
                    calls = OpfsEntryStream.RangeCalls - calls;
                    if (calls != (open ? 1 : 0)) throw new Exception($"{names.Length} files, reader {(open ? "open" : "closed")}: {calls} range calls");
                    if (!got.AsSpan().SequenceEqual(want)) throw new Exception($"{names.Length} files, reader {(open ? "open" : "closed")}: the rows differ from those in memory");
                }
            }
        }
        finally { await cache.ClearAllAsync(); }
    });
}
