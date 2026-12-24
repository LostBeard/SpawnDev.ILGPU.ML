using System.Buffers.Binary;
using System.IO.Compression;
using System.Text;
using SpawnDev.ILGPU.ML.Formats;
using SpawnDev.ILGPU.ML.Preprocessing;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.ML.Demo.Shared.UnitTests;

/// <summary>
/// Files from strangers: a server that takes pictures reads whatever somebody sends. What such a file says about itself (sizes, offsets, counts) must not take memory it does not need, run without end, or end the process.
/// Beside each of them the ordinary file, which must read as before.
/// </summary>
public abstract partial class MLTestBase
{
    private static void Sf(bool ok, string what) { if (!ok) throw new Exception(what); }

    /// <summary>Runs <paramref name="read"/> with a limit on what it allocates, and on the desktop on its time: a reader that never returns fails here and does not hold up the whole run.</summary>
    private static async Task<T> SfRead<T>(string what, Func<T> read, long mostBytes = 1 << 20)
    {
        (T, long) Counted() { long before = GC.GetAllocatedBytesForCurrentThread(); var r = read(); return (r, GC.GetAllocatedBytesForCurrentThread() - before); }
        (T Result, long Bytes) got;
        if (OperatingSystem.IsBrowser()) got = Counted();
        else { try { got = await Task.Run(Counted).WaitAsync(TimeSpan.FromSeconds(20)); } catch (TimeoutException) { throw new Exception($"{what}: still reading after 20 s"); } }
        Sf(got.Bytes <= mostBytes, $"{what}: {got.Bytes:N0} bytes allocated, {mostBytes:N0} are plenty"); return got.Result;
    }

    private static byte[] SfChunk(string type, byte[] data, uint? length = null)
    {
        var c = new byte[12 + data.Length]; BinaryPrimitives.WriteUInt32BigEndian(c, length ?? (uint)data.Length); Encoding.ASCII.GetBytes(type, c.AsSpan(4)); data.CopyTo(c, 8); return c;      // the checksum stays 0: the decoder does not look at it
    }

    /// <summary>A PNG file: the header, <paramref name="before"/>, the packed rows in <paramref name="parts"/> chunks, the end.</summary>
    private static byte[] SfPng(uint width, uint height, bool alpha, byte[] rows, byte[]? before = null, int parts = 1)
    {
        var header = new byte[13]; BinaryPrimitives.WriteUInt32BigEndian(header, width); BinaryPrimitives.WriteUInt32BigEndian(header.AsSpan(4), height); header[8] = 8; header[9] = (byte)(alpha ? 6 : 2);
        using var packed = new MemoryStream(); using (var z = new ZLibStream(packed, CompressionLevel.Optimal, leaveOpen: true)) z.Write(rows);
        using var png = new MemoryStream(); png.Write([0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A]); png.Write(SfChunk("IHDR", header)); if (before != null) png.Write(before);
        var all = packed.ToArray(); for (int i = 0; i < parts; i++) png.Write(SfChunk("IDAT", all[(all.Length * i / parts)..(all.Length * (i + 1) / parts)]));
        png.Write(SfChunk("IEND", [])); return png.ToArray();
    }

    /// <summary>The five filters of PNG, one a row in turn, from the definition: what is stored is the pixel less its prediction from the left, above, their average, or Paeth's choice.</summary>
    private static byte[] SfRows(byte[] pixels, int width, int height, int channels, int firstFilter)
    {
        int stride = width * channels; var rows = new byte[(stride + 1) * height];
        for (int y = 0; y < height; y++)
        {
            int filter = (y + firstFilter) % 5; rows[y * (stride + 1)] = (byte)filter;
            for (int x = 0; x < stride; x++)
            {
                int left = x >= channels ? pixels[y * stride + x - channels] : 0, up = y > 0 ? pixels[(y - 1) * stride + x] : 0, corner = x >= channels && y > 0 ? pixels[(y - 1) * stride + x - channels] : 0;
                int p = left + up - corner, a = Math.Abs(p - left), b = Math.Abs(p - up), c = Math.Abs(p - corner);
                rows[y * (stride + 1) + 1 + x] = (byte)(pixels[y * stride + x] - filter switch { 0 => 0, 1 => left, 2 => up, 3 => (left + up) / 2, _ => a <= b && a <= c ? left : b <= c ? up : corner });
            }
        }
        return rows;
    }

    /// <summary>A TIFF block: tables of (tag, type, count, value or offset), each at the offset given, and data behind them.</summary>
    private static byte[] SfTiff(bool little, int size, (int At, (int Tag, int Type, uint Count, uint Value)[] Entries, uint Next)[] tables, params (int At, byte[] Data)[] more)
    {
        var t = new byte[size];
        void U16(int at, int v) { if (little) BinaryPrimitives.WriteUInt16LittleEndian(t.AsSpan(at), (ushort)v); else BinaryPrimitives.WriteUInt16BigEndian(t.AsSpan(at), (ushort)v); }
        void U32(int at, uint v) { if (little) BinaryPrimitives.WriteUInt32LittleEndian(t.AsSpan(at), v); else BinaryPrimitives.WriteUInt32BigEndian(t.AsSpan(at), v); }
        t[0] = t[1] = (byte)(little ? 'I' : 'M'); U16(2, 42); U32(4, (uint)tables[0].At);
        foreach (var (at, entries, next) in tables)
        {
            U16(at, entries.Length); int p = at + 2;
            foreach (var (tag, type, count, value) in entries) { U16(p, tag); U16(p + 2, type); U32(p + 4, count); if (type == 3 && count == 1) U16(p + 8, (int)value); else U32(p + 8, value); p += 12; }
            U32(p, next);
        }
        foreach (var (at, data) in more) data.CopyTo(t, at);
        return t;
    }

    /// <summary>
    /// <see cref="PngDecoder"/>: pictures with all five filters, with and without alpha, in one chunk and in several, come out as they went in; and files that say more than they are take no more memory than their picture: one that unpacks to 64 MB
    /// behind 2 x 2 pixels, chunks of 2 GB or of less than nothing, sizes whose product is beyond an int, and a large picture without its pixels.
    /// </summary>
    [TestMethod(Timeout = 120000)]
    public async Task StrangersFiles_Png() => await RunPureTest(async () =>
    {
        var random = new Random(5);
        foreach (var (w, h, channels, parts) in new[] { (7, 11, 3, 1), (7, 11, 4, 3), (1, 6, 4, 1), (64, 5, 3, 7) })
        {
            var pixels = new byte[w * h * channels]; random.NextBytes(pixels); for (int i = 0; i < pixels.Length / 2; i++) pixels[i] = (byte)(i / channels);      // smooth, then noise
            var got = PngDecoder.DecodePixels(SfPng((uint)w, (uint)h, channels == 4, SfRows(pixels, w, h, channels, parts), parts: parts)) ?? throw new Exception($"{w}x{h}x{channels}: not decoded");
            Sf(got.Length == w * h * 4, $"{w}x{h}x{channels}: {got.Length} bytes");
            for (int i = 0; i < w * h; i++) for (int c = 0; c < 4; c++) Sf(got[i * 4 + c] == (c < channels ? pixels[i * channels + c] : 255), $"{w}x{h}x{channels}, {parts} parts: pixel {i}, channel {c} is {got[i * 4 + c]}");
        }

        byte[] small = [10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120, 130, 140, 150, 160], smallRows = SfRows(small, 2, 2, 4, 0);
        async Task Reads(string what, byte[] file) { var got = await SfRead(what, () => PngDecoder.DecodePixels(file)); Sf(got != null && got.AsSpan().SequenceEqual(small), $"{what}: not the picture that is in it"); }
        async Task Refuses(string what, byte[] file) => Sf(await SfRead(what, () => PngDecoder.DecodePixels(file)) == null, $"{what}: decoded");

        var bomb = new byte[64 << 20]; smallRows.CopyTo(bomb, 0); var bombFile = SfPng(2, 2, true, bomb); Sf(bombFile.Length < 100_000, $"the file that unpacks to 64 MB has {bombFile.Length} bytes itself");
        await Reads("2 x 2 pixels and 64 MB behind them", bombFile);

        var text = SfChunk("tEXt", Encoding.ASCII.GetBytes("Title\0" + new string('x', 200)));
        await Refuses("a chunk that says 2 GB", SfPng(2, 2, true, smallRows, [.. text, .. SfChunk("tEXt", new byte[8], 0x7FFF_FFC0)]));      // its end is beyond an int
        await Refuses("a chunk of less than nothing", SfPng(2, 2, true, smallRows, [.. text, .. SfChunk("tEXt", new byte[8], 0xFFFF_FFF0)]));
        var info = await SfRead("the same, its texts", () => PngDecoder.GetInfo(SfPng(2, 2, true, smallRows, [.. text, .. SfChunk("tEXt", new byte[8], 0x7FFF_FFC0)]))); Sf(info.Width == 2 && info.TextMetadata["Title"].Length == 200, "the text before a wrong chunk was not read");

        foreach (var (w, h) in new[] { (65536u, 65536u), (0x7FFF_FFFFu, 0x7FFF_FFFFu), (0x8000_0002u, 2u), (0u, 2u), (2u, 0u), (30_000u, 30_000u), (16_000u, 16_000u), (3u, 2u), (2u, 3u) })
            await Refuses($"a header of {w} x {h} before 2 x 2 pixels", SfPng(w, h, true, smallRows));
        Sf(PngDecoder.GetDimensions(SfPng(0x8000_0002, 2, true, smallRows)) == (0, 0), "a negative width was given as a size"); Sf(PngDecoder.GetDimensions(SfPng(16_000, 9, true, smallRows)) == (16_000, 9), "the size in the header is not the one given");
        var noRows = SfPng(2, 2, true, smallRows); await Refuses("no pixels at all", [.. noRows[..33], .. SfChunk("IEND", [])]); await Refuses("a file cut off in its header", noRows[..27]);

        // the picture does not depend on what is wrong with its metadata
        var self = SfTiff(true, 64, [(8, [(0x0112, 3, 1, 6), (0x8769, 4, 1, 8)], 8)]);
        await Reads("with an Exif table that points at itself", SfPng(2, 2, true, smallRows, SfChunk("eXIf", self)));
        info = await SfRead("its metadata", () => PngDecoder.GetInfo(SfPng(2, 2, true, smallRows, SfChunk("eXIf", self)))); Sf(info.Exif?.Orientation == 6, $"the orientation beside such a table is {info.Exif?.Orientation.ToString() ?? "missing"}, it is 6");
    });

    /// <summary>
    /// <see cref="ExifReader"/>: what a camera writes is read, in both byte orders, from TIFF, JPEG and WebP; and tables that point at themselves or at each other, offsets and counts beyond the file, and WebP chunks that lead backwards
    /// end like a table that is not there.
    /// </summary>
    [TestMethod(Timeout = 120000)]
    public async Task StrangersFiles_Exif() => await RunPureTest(async () =>
    {
        static byte[] Ascii(string s) => Encoding.ASCII.GetBytes(s + "\0");
        static byte[] Rational(bool little, params uint[] v) { var b = new byte[4 * v.Length]; for (int i = 0; i < v.Length; i++) if (little) BinaryPrimitives.WriteUInt32LittleEndian(b.AsSpan(4 * i), v[i]); else BinaryPrimitives.WriteUInt32BigEndian(b.AsSpan(4 * i), v[i]); return b; }
        static byte[] Jpeg(byte[] tiff) { var m = new byte[10 + tiff.Length + 6]; m[0] = 0xFF; m[1] = 0xD8; m[2] = 0xFF; m[3] = 0xE1; BinaryPrimitives.WriteUInt16BigEndian(m.AsSpan(4), (ushort)(8 + tiff.Length)); Ascii("Exif\0").CopyTo(m, 6); return [.. m[..12], .. tiff, 0xFF, 0xD9, 0, 0]; }
        static byte[] WebP(params (string Id, uint Length, byte[] Data)[] chunks)
        {
            using var s = new MemoryStream(); s.Write("RIFF\0\0\0\0WEBP"u8); foreach (var (id, length, data) in chunks) { s.Write(Encoding.ASCII.GetBytes(id)); s.Write(BitConverter.GetBytes(length)); s.Write(data); } s.Write(new byte[16]); return s.ToArray();
        }

        foreach (bool little in new[] { true, false })
        {
            var tiff = SfTiff(little, 400,
            [
                (8, [(0x010F, 2, 8, 200), (0x0112, 3, 1, 6), (0x8769, 4, 1, 80), (0x8825, 4, 1, 120)], 0),
                (80, [(0x829D, 5, 1, 220), (0x9003, 2, 20, 230)], 0),
                (120, [(1, 2, 2, little ? 'S' : (uint)'S' << 24), (2, 5, 3, 260), (3, 2, 2, little ? 'E' : (uint)'E' << 24), (4, 5, 3, 290)], 0),
            ], (200, Ascii("SpawnDe")), (220, Rational(little, 28, 10)), (230, Ascii("2026:12:24 13:20:00")), (260, Rational(little, 33, 1, 30, 1, 0, 1)), (290, Rational(little, 151, 1, 15, 1, 36, 1)));
            foreach (var (kind, file) in new[] { ("TIFF", tiff), ("JPEG", Jpeg(tiff)), ("WebP", WebP(("VP8X", 10, new byte[10]), ("EXIF", (uint)tiff.Length, tiff))), ("WebP with a prefix", WebP(("ICCP", 3, new byte[4]), ("EXIF", (uint)tiff.Length + 6, [.. "Exif\0\0"u8, .. tiff]))) })
            {
                var e = await SfRead(kind, () => ExifReader.Read(file)) ?? throw new Exception($"{kind}, little-endian: {little}: nothing read");
                Sf(e.Orientation == 6 && e.Make == "SpawnDe" && Math.Abs(e.FNumber - 2.8) < 1e-9 && e.DateTimeOriginal == "2026:12:24 13:20:00", $"{kind}, little-endian: {little}: orientation {e.Orientation}, make '{e.Make}', f/{e.FNumber}, taken '{e.DateTimeOriginal}'");
                Sf(e.GpsLatitude is { } lat && Math.Abs(lat + 33.5) < 1e-9 && e.GpsLongitude is { } lon && Math.Abs(lon - 151.26) < 1e-9, $"{kind}, little-endian: {little}: at {e.GpsLatitude}, {e.GpsLongitude}");
            }
        }

        async Task Ends(string what, byte[] file, int orientation = 6) { var e = await SfRead(what, () => ExifReader.Read(file)); Sf((e?.Orientation ?? 1) == orientation, $"{what}: the orientation is {e?.Orientation.ToString() ?? "missing"}, not {orientation}"); }
        await Ends("an Exif table that is the first one", SfTiff(true, 64, [(8, [(0x0112, 3, 1, 6), (0x8769, 4, 1, 8)], 0)]));
        await Ends("a next table that is the first one", SfTiff(true, 64, [(8, [(0x0112, 3, 1, 6)], 8)]));
        await Ends("two tables that point at each other", SfTiff(false, 128, [(8, [(0x0112, 3, 1, 6), (0x8769, 4, 1, 64)], 64), (64, [(0x8769, 4, 1, 8), (0x8825, 4, 1, 64)], 8)]));
        await Ends("a GPS table that is the first one", SfTiff(true, 64, [(8, [(0x0112, 3, 1, 6), (0x8825, 4, 1, 8)], 0)]));
        await Ends("4,000 pointers at one table of 4,000", SfTiff(true, 48_100, [(8, [(0x0112, 3, 1, 6), .. Enumerable.Repeat((0x8769, 4, 1u, 8u), 3999)], 0)]));
        await Ends("4,000 texts that are each the whole file", SfTiff(true, 48_100, [(8, [(0x0112, 3, 1, 6), .. Enumerable.Repeat((0x010E, 2, 48_000u, 100u), 3999)], 0)]));
        await Ends("the same in a GPS table", SfTiff(true, 48_100, [(8, [(0x0112, 3, 1, 6), (0x8825, 4, 1, 64)], 0), (64, [.. Enumerable.Repeat((1, 2, 48_000u, 100u), 3990)], 0)]));
        await Ends("offsets beyond the file", SfTiff(true, 128, [(8, [(0x010F, 2, 100, 0xFFFF_FFF0), (0x0110, 2, 0xFFFF_FFFF, 60), (0x0112, 3, 1, 6), (0x0131, 5, 0x2000_0001, 0x7FFF_FFF8), (0x8769, 4, 1, 0xFFFF_FFF0), (0x8825, 4, 1, 0x7FFF_FFFF)], 0)]));
        await Ends("a first table before the file", SfTiff(true, 64, [(8, [(0x0112, 3, 1, 6)], 0)], (4, [0xF0, 0xFF, 0xFF, 0xFF])), 1);
        // Geordi's list: near 2^31 an offset passed `offset + 2 <= length` in Codecs and ended the process
        foreach (bool little in new[] { true, false })
            foreach (uint offset in new uint[] { 9, 41, 1 << 20, 0x7FFF_FFF0, 0x7FFF_FFFD, 0x7FFF_FFFE, 0x7FFF_FFFF, 0x8000_0000, 0xFFFF_FFFF })
            {
                var first = SfTiff(little, 128, [(8, [(0x0112, 3, 1, 6)], 0)], (4, Rational(little, offset))); string at = $"at {offset:X}, little-endian: {little}";
                if (offset < 128) await SfRead("a first table " + at, () => ExifReader.Read(first)); else await Ends("a first table " + at, first, 1);
                await Ends("the other tables " + at, SfTiff(little, 128, [(8, [(0x0112, 3, 1, 6), (0x8769, 4, 1, offset), (0x8825, 4, 1, offset)], offset)]));
                await Ends("a text " + at, SfTiff(little, 128, [(8, [(0x0112, 3, 1, 6), (0x010F, 2, 100, offset), (0x829A, 5, 1, offset)], 0)]));
            }
        await Ends("the same in a JPEG", Jpeg(SfTiff(true, 64, [(8, [(0x0112, 3, 1, 6), (0x8769, 4, 1, 8)], 0)])));
        await Ends("a JPEG that ends in its marker", [0xFF, 0xD8, 0xFF, 0xE1, 0, 64, (byte)'E'], 1);
        foreach (uint length in new[] { 0xFFFF_FFF8u, 0xFFFF_FFFFu, 0x8000_0000u, 0x7FFF_FFFFu }) await Ends($"a WebP chunk of {(int)length} bytes", WebP(("ICCP", length, new byte[8])), 1);
        await Ends("a WebP that ends with the name EXIF", [.. WebP()[..12], .. "EXIF"u8, 255, 0, 0, 0, (byte)'E'], 1);
    });

    /// <summary><see cref="SPZParser"/> and <see cref="PLYParser"/>: a count of points the file has no bytes for is refused before anything is allocated for it, and a file is unpacked no further than its points reach.</summary>
    [TestMethod(Timeout = 120000)]
    public async Task StrangersFiles_Splats() => await RunPureTest(async () =>
    {
        static byte[] Gz(byte[] data) { using var s = new MemoryStream(); using (var z = new GZipStream(s, CompressionLevel.Optimal, leaveOpen: true)) z.Write(data); return s.ToArray(); }
        static byte[] Spz(int points, int bytes) { var d = new byte[16 + bytes]; BitConverter.GetBytes(0x53504753u).CopyTo(d, 0); d[4] = 3; BitConverter.GetBytes(points).CopyTo(d, 8); d[13] = 12; return d; }
        async Task Refuses(string what, Func<object> read) => Sf(await SfRead(what, () => { try { read(); return false; } catch (InvalidDataException) { return true; } }), $"{what}: read");

        var whole = Spz(3, 3 * 19); whole[16] = 0; whole[17] = 0x10; var cloud = SPZParser.Parse(Gz(whole)); Sf(cloud.NumPoints == 3 && cloud.Positions[0] == 1f && cloud.Rotations.Length == 12, $"an ordinary file: {cloud.NumPoints} points, the first at {cloud.Positions[0]}");
        cloud = await SfRead("3 points and 64 MB behind them", () => SPZParser.Parse(Gz64(whole)), 2 << 20); Sf(cloud.NumPoints == 3 && cloud.Positions[0] == 1f, "3 points with zeros behind them were not read");
        foreach (int points in new[] { 100_000_000, 4, -1, int.MaxValue }) { await Refuses($"packed, {points} points with the bytes of 3", () => SPZParser.Parse(Gz(Spz(points, 27)))); await Refuses($"{points} points with the bytes of 3", () => SPZParser.ParseDecompressed(Spz(points, 27))); }
        await Refuses("a file of 5 bytes", () => SPZParser.Parse(Gz([1, 2, 3, 4, 5])));

        static byte[] Ply(string format, string vertices, string properties, params byte[] data) => [.. Encoding.ASCII.GetBytes($"ply\nformat {format} 1.0\nelement vertex {vertices}\n{string.Concat(properties.Split(' ').Select((p, i) => $"property {p} {"xyzabcde"[i]}\n"))}end_header\n"), .. data];
        var ascii = PLYParser.Parse(Ply("ascii", "2", "float float float", Encoding.ASCII.GetBytes("1 2 3\n4 5 6"))); Sf(ascii.VertexData![1, 2] == 6 && ascii.Gaussians!.NumPoints == 2, "an ordinary text file");
        ascii = PLYParser.Parse(Ply("ascii", "2", "float float float", Encoding.ASCII.GetBytes("1 2 3\r\n4 5 6\r\n"))); Sf(ascii.VertexData![0, 2] == 3 && ascii.VertexData[1, 0] == 4, "a text file with Windows line ends");
        byte[] row = [.. BitConverter.GetBytes(1.5f), 255, 0xFE, .. BitConverter.GetBytes((short)-7), .. BitConverter.GetBytes((ushort)65000), .. BitConverter.GetBytes(3_000_000_000u), .. BitConverter.GetBytes(-9), .. BitConverter.GetBytes(0.25)];
        var types = PLYParser.Parse(Ply("binary_little_endian", "2", "float uchar char short ushort uint int double", [.. row, .. row])); var want = new[] { 1.5f, 1f, -2f, -7f, 65000f, 3_000_000_000f, -9f, 0.25f };
        for (int v = 0; v < 2; v++) for (int p = 0; p < 8; p++) Sf(types.VertexData![v, p] == want[p], $"vertex {v}, value {p}: {types.VertexData[v, p]}, it is {want[p]}");
        foreach (string count in new[] { "3", "2000000000", "-1" })
        {
            await Refuses($"text, {count} vertices with the values of 2", () => PLYParser.Parse(Ply("ascii", count, "float float float", Encoding.ASCII.GetBytes("1 2 3\n4 5 6"))));
            await Refuses($"binary, {count} vertices with the values of 2", () => PLYParser.Parse(Ply("binary_little_endian", count, "float float float", new byte[24])));
        }
        static byte[] Gz64(byte[] start) { using var s = new MemoryStream(); using (var z = new GZipStream(s, CompressionLevel.Optimal, leaveOpen: true)) { z.Write(start); var zeros = new byte[1 << 16]; for (int i = 0; i < 1024; i++) z.Write(zeros); } return s.ToArray(); }
    });
}
