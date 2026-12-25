using System.IO.Compression;

namespace SpawnDev.ILGPU.ML.Formats;

/// <summary>
/// Unpacks the entries of an archive somebody else made. DEFLATE turns one byte into up to 1,032, so a small file can be made to fill the memory; torch.save does not pack at all and numpy's arrays never come
/// near that: all entries of an archive together may give 16 times its size and 64 MB.
/// </summary>
internal sealed class ZipUnpacker(long archiveBytes)
{
    private readonly long _most = 16 * archiveBytes + (64 << 20);
    private long _taken;

    /// <summary>For the archive in <paramref name="stream"/>.</summary>
    public static ZipUnpacker For(Stream stream) => new(stream.CanSeek ? stream.Length : 0);

    /// <summary>All bytes of <paramref name="entry"/>.</summary>
    public byte[] Unpack(ZipArchiveEntry entry)
    {
        using var stream = entry.Open(); using var all = new MemoryStream(); var part = new byte[1 << 16];
        for (int n; (n = stream.Read(part)) > 0; all.Write(part, 0, n))
            if ((_taken += n) > _most) throw new InvalidDataException($"an archive of {archiveBytes:N0} bytes unpacks to more than {_most:N0}");
        return all.ToArray();
    }
}
