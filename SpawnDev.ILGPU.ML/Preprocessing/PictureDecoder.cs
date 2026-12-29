using System.IO.Compression;

namespace SpawnDev.ILGPU.ML.Preprocessing;

/// <summary>A picture as rows of red, green, blue and alpha bytes.</summary>
public sealed record DecodedPicture(int Width, int Height, byte[] Rgba);

/// <summary>
/// Reads picture files without a browser or a system library: PNG (every kind the standard has), BMP and TIFF without exotic packing, PBM/PGM/PPM. JPEG, WebP and JPEG 2000 are left to
/// <see cref="Other"/>: SpawnDev.Codecs decodes the first two, a browser all it can show.
/// <para>For files from strangers too: nothing is allocated for a size that the file cannot fill.</para>
/// </summary>
public static class PictureDecoder
{
    /// <summary>Asked for the files this class does not read. It gets the whole file and answers null if it cannot read it either. An application sets it once, before a model with an ImageDecoder runs.</summary>
    public static Func<byte[], Task<DecodedPicture?>>? Other { get; set; }

    /// <summary>What a file begins like: "PNG", "BMP", "TIFF", "PNM", "JPEG", "WebP", "JPEG 2000", or null for anything else.</summary>
    public static string? FormatOf(ReadOnlySpan<byte> file) =>
        file.Length > 7 && file[0] == 0x89 && file[1..4].SequenceEqual("PNG"u8) ? "PNG"
        : file.StartsWith("BM"u8) ? "BMP"
        : file.Length > 7 && (file[..4].SequenceEqual(new byte[] { 0x49, 0x49, 42, 0 }) || file[..4].SequenceEqual(new byte[] { 0x4D, 0x4D, 0, 42 })) ? "TIFF"
        : file.Length > 6 && file[0] == 'P' && file[1] is >= (byte)'1' and <= (byte)'6' && file[2] is (byte)' ' or (byte)'\n' or (byte)'\r' or (byte)'\t' or (byte)'#' ? "PNM"
        : file.Length > 3 && file[0] == 0xFF && file[1] == 0xD8 && file[2] == 0xFF ? "JPEG"
        : file.Length > 15 && file[..4].SequenceEqual("RIFF"u8) && file[8..12].SequenceEqual("WEBP"u8) ? "WebP"
        : file.Length > 11 && (file[4..8].SequenceEqual("jP  "u8) || file[..4].SequenceEqual(new byte[] { 0xFF, 0x4F, 0xFF, 0x51 })) ? "JPEG 2000" : null;

    /// <summary>The picture in a file, or null if it is none, is damaged, or is of a kind this class does not read.</summary>
    public static DecodedPicture? Decode(byte[] file)
    {
        try
        {
            switch (FormatOf(file))
            {
                case "PNG": var (w, h) = PngDecoder.GetDimensions(file); return PngDecoder.DecodePixels(file) is { } pixels ? new DecodedPicture(w, h, pixels) : null;
                case "BMP": return Bmp(file);
                case "TIFF": return Tiff(file);
                case "PNM": return Pnm(file);
                default: return null;
            }
        }
        catch (Exception e) when (e is IndexOutOfRangeException or ArgumentException or OverflowException or InvalidDataException) { return null; }      // it ends or points outside of itself: damaged
    }

    /// <summary><see cref="Decode"/>, and <see cref="Other"/> for what it does not read. Throws for a file of a known kind that nobody here reads, and says whether a decoder was there; null if the file is no picture.</summary>
    public static async Task<DecodedPicture?> DecodeAsync(byte[] file)
    {
        if (Decode(file) is { } own) return own;
        if (Other is { } other && await other(file) is { } theirs) return theirs;
        return FormatOf(file) is "JPEG" or "WebP" or "JPEG 2000" ? throw (Other == null ? NoDecoder(file) : new NotSupportedException($"The decoder in PictureDecoder.Other gave no picture for this {FormatOf(file)} file: the file is damaged, or that decoder does not read its kind.")) : null;
    }

    internal static NotSupportedException NoDecoder(byte[] file) =>
        new($"This library has no decoder for {FormatOf(file)} files. Give it one with PictureDecoder.Other (SpawnDev.Codecs or the browser decode them), or decode the picture before it goes into the model.");

    private static byte[]? Room(long width, long height, long bitsInFile, long bytesThere) =>
        width <= 0 || height <= 0 || width > Array.MaxLength || height > Array.MaxLength || width * height > Array.MaxLength / 4 || width * bitsInFile / 8 * height > bytesThere ? null : new byte[width * height * 4];

    // ── BMP ──

    private static DecodedPicture? Bmp(byte[] f)
    {
        int At(int at) => BitConverter.ToInt32(f, at); int Short(int at) => BitConverter.ToUInt16(f, at);
        int data = At(10), header = At(14); if (header < 12) return null;
        bool old = header == 12; int width = old ? Short(18) : At(18), height = old ? Short(20) : At(22), bits = old ? Short(24) : Short(28), packing = old ? 0 : At(30), colors = old ? 0 : At(46);
        bool down = height < 0; if (height == int.MinValue) return null; height = Math.Abs(height);
        if (packing != 0 || bits is not (1 or 4 or 8 or 24 or 32) || data < 0) return null;
        if (Room(width, height, bits, f.Length - (long)data) is not { } rgba) return null;
        int entry = old ? 3 : 4, palette = 14 + header, known = colors is > 0 and <= 256 ? colors : 1 << Math.Min(bits, 8), stride = checked((int)(((long)width * bits + 31) / 32 * 4));
        for (int y = 0; y < height; y++)
        {
            int row = checked(data + (down ? y : height - 1 - y) * stride);
            for (int x = 0, o = y * width * 4; x < width; x++, o += 4)
            {
                int from;
                if (bits <= 8) { int index = f[row + x * bits / 8] >> (8 - bits - x * bits % 8) & (1 << bits) - 1; if (index >= known) index = 0; from = palette + index * entry; }
                else from = row + x * (bits / 8);
                rgba[o] = f[from + 2]; rgba[o + 1] = f[from + 1]; rgba[o + 2] = f[from]; rgba[o + 3] = 255;
            }
        }
        return new DecodedPicture(width, height, rgba);
    }

    // ── PBM, PGM, PPM ──

    private static DecodedPicture? Pnm(byte[] f)
    {
        int kind = f[1] - '0', at = 2; bool text = kind <= 3; int channels = kind is 3 or 6 ? 3 : 1;
        int Number(bool digit = false)
        {
            while (true)
            {
                if (f[at] == '#') { while (f[at] is not ((byte)'\n' or (byte)'\r')) at++; }
                else if (f[at] is (byte)' ' or (byte)'\n' or (byte)'\r' or (byte)'\t' or 11 or 12) at++;
                else break;
            }
            if (f[at] is < (byte)'0' or > (byte)'9') throw new InvalidDataException();
            if (digit) return f[at++] - '0';
            int value = 0; while (at < f.Length && f[at] is >= (byte)'0' and <= (byte)'9') value = checked(value * 10 + f[at++] - '0');
            return value;
        }
        int width = Number(), height = Number(), most = kind is 1 or 4 ? 1 : Number(); if (most is < 1 or > 65535) return null;
        if (!text) at++;                                                    // exactly one blank before the bytes
        int wide = most > 255 ? 2 : 1;
        if (Room(width, height, text ? channels * 8 : kind == 4 ? 1 : channels * wide * 8, f.Length - at) is not { } rgba) return null;
        for (int y = 0, o = 0; y < height; y++)
        {
            for (int x = 0; x < width; x++, o += 4)
            {
                for (int c = 0; c < channels; c++)
                {
                    int v = kind == 1 ? 1 - Number(true) : kind == 4 ? 1 - (f[at + x / 8] >> (7 - x % 8) & 1) : text ? Number() : wide == 2 ? f[at++] << 8 | f[at++] : f[at++];
                    rgba[o + c] = (byte)(most == 255 ? Math.Min(v, 255) : (Math.Clamp(v, 0, most) * 510 + most) / (2 * most));
                }
                if (channels == 1) rgba[o + 1] = rgba[o + 2] = rgba[o];
                rgba[o + 3] = 255;
            }
            if (kind == 4) at += (width + 7) / 8;
        }
        return new DecodedPicture(width, height, rgba);
    }

    // ── TIFF: strips of 1 to 16 bits, plain, PackBits, LZW or deflate ──

    private static DecodedPicture? Tiff(byte[] f)
    {
        bool big = f[0] == 0x4D;
        int U16(long at) => big ? f[at] << 8 | f[at + 1] : f[at + 1] << 8 | f[at];
        long U32(long at) => big ? (long)U16(at) << 16 | (uint)U16(at + 2) : (long)U16(at + 2) << 16 | (uint)U16(at);
        long table = U32(4); int entries = U16(table); var tags = new Dictionary<int, long[]>();
        for (int e = 0; e < entries; e++)
        {
            long at = table + 2 + e * 12L; int type = U16(at + 2), size = type switch { 1 => 1, 3 => 2, 4 => 4, _ => 0 }; long count = U32(at + 4);
            if (size == 0) continue; if (count * size > f.Length) return null;
            long from = count * size <= 4 ? at + 8 : U32(at + 8); var values = new long[count];
            for (int i = 0; i < count; i++) values[i] = size == 1 ? f[from + i] : size == 2 ? U16(from + i * 2L) : U32(from + i * 4L);
            tags[U16(at)] = values;
        }
        long One(int tag, long otherwise) => tags.TryGetValue(tag, out var v) && v.Length > 0 ? v[0] : otherwise;
        long width = One(256, 0), height = One(257, 0), packing = One(259, 1), meaning = One(262, 1), samples = One(277, 1), bits = One(258, 1), rows = Math.Min(One(278, height), height), predictor = One(317, 1);
        if (!tags.TryGetValue(273, out var starts) || !tags.TryGetValue(279, out var lengths) || starts.Length != lengths.Length || rows <= 0) return null;                    // tiles, or no pixels
        if (One(284, 1) != 1 && samples > 1 || bits is not (1 or 2 or 4 or 8 or 16) || tags.TryGetValue(258, out var each) && each.Any(b => b != bits) || meaning is < 0 or > 3 || predictor is < 1 or > 2 || predictor == 2 && bits < 8) return null;
        if (packing is not (1 or 5 or 8 or 32773 or 32946) || samples is < 1 or > 16 || meaning == 2 && samples < 3 || One(266, 1) != 1) return null;
        long most = packing switch { 1 => 1, 5 => 2048, 32773 => 64, _ => PngDecoder.DeflateMost }; if (width <= 0 || height <= 0 || width > int.MaxValue / 64) return null;
        long stride = (width * samples * bits + 7) / 8; if (starts.Length < (height + rows - 1) / rows || Room(width, height, samples * bits, f.Length * most) is not { } rgba) return null;
        tags.TryGetValue(320, out var palette); if (meaning == 3 && (palette == null || palette.Length < 3 << (int)bits)) return null;

        int step = (int)samples, depth = (int)bits, levels = (1 << depth) - 1;
        for (long strip = 0, y = 0; y < height; strip++)
        {
            int lines = (int)Math.Min(rows, height - y); var need = checked((int)(lines * stride)); var bytes = Unpack(f, checked((int)starts[strip]), checked((int)lengths[strip]), packing, need);
            for (int line = 0; line < lines; line++, y++)
            {
                int row = checked((int)(line * stride));
                int Sample(int i) => depth == 8 ? bytes[row + i] : depth == 16 ? big ? bytes[row + 2 * i] << 8 | bytes[row + 2 * i + 1] : bytes[row + 2 * i + 1] << 8 | bytes[row + 2 * i] : bytes[row + i * depth / 8] >> (8 - depth - i * depth % 8) & levels;
                if (predictor == 2)                                         // each value is the difference to the one before it
                    for (int i = step; i < width * step; i++)
                    {
                        if (depth == 8) { bytes[row + i] += bytes[row + i - step]; continue; }
                        int sum = Sample(i) + Sample(i - step); bytes[row + 2 * i + (big ? 0 : 1)] = (byte)(sum >> 8); bytes[row + 2 * i + (big ? 1 : 0)] = (byte)sum;
                    }
                long o = y * width * 4;
                for (int x = 0; x < width; x++, o += 4)
                {
                    int To8(int v) => depth == 16 ? v >> 8 : v * 255 / levels;
                    if (meaning == 2) for (int c = 0; c < 3; c++) rgba[o + c] = (byte)To8(Sample(x * step + c));
                    else if (meaning == 3) for (int c = 0; c < 3; c++) rgba[o + c] = (byte)(palette![Sample(x * step) + (c << depth)] >> 8);
                    else { int v = To8(Sample(x * step)); rgba[o] = rgba[o + 1] = rgba[o + 2] = (byte)(meaning == 0 ? 255 - v : v); }
                    rgba[o + 3] = 255;
                }
            }
        }
        return new DecodedPicture((int)width, (int)height, rgba);
    }

    /// <summary>A strip's bytes, no more than are needed of it; a strip that is too short is damaged.</summary>
    private static byte[] Unpack(byte[] f, int start, int length, long packing, int need)
    {
        var from = f.AsSpan(start, length); var to = new byte[need];
        if (packing == 1) from[..need].CopyTo(to);
        else if (packing is 8 or 32946)
        {
            using var stream = new ZLibStream(new MemoryStream(f, start, length), CompressionMode.Decompress);
            if (stream.ReadAtLeast(to, need, false) < need) throw new InvalidDataException();
        }
        else if (packing == 32773)
            for (int at = 0, o = 0; o < need;)
            {
                int n = (sbyte)from[at++];
                if (n >= 0) { int count = Math.Min(n + 1, need - o); from.Slice(at, count).CopyTo(to.AsSpan(o)); at += n + 1; o += count; }
                else if (n != -128) { int count = Math.Min(1 - n, need - o); to.AsSpan(o, count).Fill(from[at++]); o += count; }
            }
        else
        {
            // LZW as TIFF has it: codes of 9 to 12 bits, highest bit first, one code earlier wider than in GIF. An entry is a run of the output so far.
            var begins = new int[4097]; var sizes = new int[4097]; int next = 258, width = 9, o = 0, before = -1; long bit = 0;
            while (o < need)
            {
                int code = 0; for (int i = 0; i < width; i++, bit++) code = code << 1 | from[(int)(bit >> 3)] >> (int)(7 - (bit & 7)) & 1;
                if (code == 257) break;
                if (code == 256) { next = 258; width = 9; before = -1; continue; }
                if (code > next || code == next && before < 0 || code > 255 && code < 258) throw new InvalidDataException();
                int begin = o;
                if (code < 256) to[o++] = (byte)code;
                else if (code < next) for (int i = 0; i < sizes[code] && o < need; i++) to[o++] = to[begins[code] + i];
                else { int size = begin - before; for (int i = 0; i <= size && o < need; i++) to[o++] = to[before + (i < size ? i : 0)]; }
                if (before >= 0 && next < 4096) { begins[next] = before; sizes[next] = begin - before + 1; next++; }
                before = begin;
                width = next >= 2047 ? 12 : next >= 1023 ? 11 : next >= 511 ? 10 : 9;
            }
            if (o < need) throw new InvalidDataException();
        }
        return to;
    }
}
