namespace SpawnDev.ILGPU.ML.Preprocessing;

/// <summary>
/// Image format detection from magic bytes.
/// Identifies PNG, JPEG, WebP, GIF, BMP, TIFF, ICO, and AVIF without full decoding.
/// </summary>
public static class ImageFormat
{
    public enum Format
    {
        Unknown, JPEG, PNG, WebP, GIF, BMP, TIFF, ICO, AVIF
    }

    /// <summary>Detect image format from the first bytes of a file.</summary>
    public static Format Detect(byte[] data)
    {
        if (data.Length < 4) return Format.Unknown;
        return Detect(data.AsSpan());
    }

    /// <summary>Detect image format from span.</summary>
    public static Format Detect(ReadOnlySpan<byte> data)
    {
        if (data.Length < 4) return Format.Unknown;

        // JPEG: FF D8 FF
        if (data[0] == 0xFF && data[1] == 0xD8 && data[2] == 0xFF)
            return Format.JPEG;

        // PNG: 89 50 4E 47 0D 0A 1A 0A (the whole signature, not only its first half)
        if (data.Length >= 8 && data[0] == 0x89 && data[1] == 0x50 && data[2] == 0x4E && data[3] == 0x47
            && data[4] == 0x0D && data[5] == 0x0A && data[6] == 0x1A && data[7] == 0x0A)
            return Format.PNG;

        // WebP: RIFF....WEBP
        if (data.Length >= 12 && data[0] == 'R' && data[1] == 'I' && data[2] == 'F' && data[3] == 'F'
            && data[8] == 'W' && data[9] == 'E' && data[10] == 'B' && data[11] == 'P')
            return Format.WebP;

        // GIF: GIF87a or GIF89a
        if (data.Length >= 6 && data[0] == 'G' && data[1] == 'I' && data[2] == 'F'
            && data[3] == '8' && (data[4] == '7' || data[4] == '9') && data[5] == 'a')
            return Format.GIF;

        // BMP: BM
        if (data[0] == 'B' && data[1] == 'M')
            return Format.BMP;

        // TIFF: II (little-endian) or MM (big-endian)
        if ((data[0] == 'I' && data[1] == 'I' && data[2] == 42 && data[3] == 0) ||
            (data[0] == 'M' && data[1] == 'M' && data[2] == 0 && data[3] == 42))
            return Format.TIFF;

        // ICO: 00 00 01 00 (00 00 02 00 is a cursor, not an icon)
        if (data[0] == 0 && data[1] == 0 && data[2] == 1 && data[3] == 0)
            return Format.ICO;

        // AVIF: an ISO-BMFF ftyp box whose major brand, or one of its compatible brands, is avif or avis.
        // The ftyp box alone says nothing: MP4 (isom), MOV (qt) and HEIC (heic) files all start with one,
        // and calling those AVIF hands the caller a wrong format, MIME type and extension.
        if (data.Length >= 12 && data[4] == 'f' && data[5] == 't' && data[6] == 'y' && data[7] == 'p'
            && IsAvifBrand(data[8], data[9], data[10], data[11]))
            return Format.AVIF;
        if (data.Length >= 20 && data[4] == 'f' && data[5] == 't' && data[6] == 'y' && data[7] == 'p')
        {
            // Compatible brands follow the major brand and the minor version, four bytes each, inside the
            // ftyp box: a file whose major brand is mif1 and that lists avif among them is still an AVIF.
            long boxBytes = ((long)data[0] << 24) | ((long)data[1] << 16) | ((long)data[2] << 8) | data[3];
            if (boxBytes >= 16)
            {
                int end = boxBytes < data.Length ? (int)boxBytes : data.Length;
                for (int at = 16; at + 4 <= end; at += 4)
                    if (IsAvifBrand(data[at], data[at + 1], data[at + 2], data[at + 3]))
                        return Format.AVIF;
            }
        }

        return Format.Unknown;
    }

    /// <summary>Whether four brand bytes of an ftyp box name AVIF: avif (still image) or avis (sequence).</summary>
    private static bool IsAvifBrand(byte a, byte b, byte c, byte d)
        => a == 'a' && b == 'v' && c == 'i' && (d == 'f' || d == 's');

    /// <summary>Get the MIME type for a format.</summary>
    public static string GetMimeType(Format format) => format switch
    {
        Format.JPEG => "image/jpeg",
        Format.PNG => "image/png",
        Format.WebP => "image/webp",
        Format.GIF => "image/gif",
        Format.BMP => "image/bmp",
        Format.TIFF => "image/tiff",
        Format.ICO => "image/x-icon",
        Format.AVIF => "image/avif",
        _ => "application/octet-stream",
    };

    /// <summary>Get the file extension for a format.</summary>
    public static string GetExtension(Format format) => format switch
    {
        Format.JPEG => ".jpg",
        Format.PNG => ".png",
        Format.WebP => ".webp",
        Format.GIF => ".gif",
        Format.BMP => ".bmp",
        Format.TIFF => ".tiff",
        Format.ICO => ".ico",
        Format.AVIF => ".avif",
        _ => ".bin",
    };

    /// <summary>
    /// Get image dimensions without full decoding.
    /// Returns (width, height) or (0, 0) if unable to determine.
    /// </summary>
    public static (int Width, int Height) GetDimensions(byte[] data)
    {
        var format = Detect(data);
        return format switch
        {
            Format.PNG => PngDecoder.GetDimensions(data),
            Format.JPEG => JpegDecoder.GetDimensions(data),
            Format.WebP => WebPDecoder.GetDimensions(data),
            _ => (0, 0),
        };
    }
}
