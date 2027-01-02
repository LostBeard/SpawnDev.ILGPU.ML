using SpawnDev.ILGPU.ML.Preprocessing;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.ML.Demo.Shared.UnitTests;

public abstract partial class MLTestBase
{
    /// <summary>
    /// Image format detection from magic bytes. An ISO-BMFF ftyp box alone is not AVIF: MP4, MOV and HEIC files all start with one, so the major brand (or a compatible brand) has to name avif or avis.
    /// ICO is detected (it is in the enum), a cursor is not an icon, and the PNG and GIF signatures are checked in full.
    /// </summary>
    [TestMethod(Timeout = 60000)]
    public async Task ImageFormat_DetectsBySignatureNotByContainer() => await RunTest(async accelerator =>
    {
        static byte[] Ftyp(string major, params string[] compatible)
        {
            var bytes = new List<byte>();
            int size = 16 + 4 * compatible.Length;
            bytes.AddRange(new[] { (byte)(size >> 24), (byte)(size >> 16), (byte)(size >> 8), (byte)size });
            bytes.AddRange("ftyp"u8.ToArray());
            bytes.AddRange(System.Text.Encoding.ASCII.GetBytes(major));
            bytes.AddRange(new byte[4]); // minor version
            foreach (string brand in compatible) bytes.AddRange(System.Text.Encoding.ASCII.GetBytes(brand));
            return bytes.ToArray();
        }
        static void Check(byte[] data, ImageFormat.Format want, string what)
        {
            var got = ImageFormat.Detect(data);
            if (got != want) throw new Exception($"{what}: detected {got}, wanted {want}");
        }

        // The container is not the format.
        Check(Ftyp("isom", "isom", "iso2"), ImageFormat.Format.Unknown, "MP4");
        Check(Ftyp("qt  ", "qt  "), ImageFormat.Format.Unknown, "MOV");
        Check(Ftyp("heic", "heic", "mif1"), ImageFormat.Format.Unknown, "HEIC");
        Check(Ftyp("avif", "avif", "mif1"), ImageFormat.Format.AVIF, "AVIF major brand");
        Check(Ftyp("avis", "avis"), ImageFormat.Format.AVIF, "AVIF sequence");
        Check(Ftyp("mif1", "mif1", "avif"), ImageFormat.Format.AVIF, "AVIF compatible brand");

        Check(new byte[] { 0, 0, 1, 0, 1, 0, 16, 16 }, ImageFormat.Format.ICO, "ICO");
        Check(new byte[] { 0, 0, 2, 0, 1, 0 }, ImageFormat.Format.Unknown, "cursor is not an icon");
        if (ImageFormat.GetMimeType(ImageFormat.Format.ICO) != "image/x-icon") throw new Exception("ICO MIME type");
        if (ImageFormat.GetExtension(ImageFormat.Format.ICO) != ".ico") throw new Exception("ICO extension");

        Check("GIF89a...."u8.ToArray(), ImageFormat.Format.GIF, "GIF89a");
        Check("GIF87a...."u8.ToArray(), ImageFormat.Format.GIF, "GIF87a");
        Check("GIFxyz...."u8.ToArray(), ImageFormat.Format.Unknown, "GIF letters alone");
        Check(new byte[] { 0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A, 0, 0 }, ImageFormat.Format.PNG, "PNG signature");
        Check(new byte[] { 0x89, 0x50, 0x4E, 0x47, (byte)'x', (byte)'x', (byte)'x', (byte)'x' }, ImageFormat.Format.Unknown, "PNG first half only");
        Check(new byte[] { 0xFF, 0xD8, 0xFF, 0xE0, 0, 0 }, ImageFormat.Format.JPEG, "JPEG");
        Check("RIFF....WEBP"u8.ToArray(), ImageFormat.Format.WebP, "WebP");
        Check(new byte[] { (byte)'I', (byte)'I', 42, 0, 8, 0 }, ImageFormat.Format.TIFF, "TIFF little-endian");
        Check("GIF"u8.ToArray(), ImageFormat.Format.Unknown, "too short");

        await Task.CompletedTask;
        return "MP4, MOV and HEIC are not AVIF; AVIF, ICO, GIF and PNG signatures check out";
    });
}
