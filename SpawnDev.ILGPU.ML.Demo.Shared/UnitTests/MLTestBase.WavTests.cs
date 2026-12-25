using System.Text;
using SpawnDev.ILGPU.ML.Pipelines;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.ML.Demo.Shared.UnitTests;

public abstract partial class MLTestBase
{
    /// <summary>
    /// The same sound written as every kind of sample a WAV file can hold comes back as that sound, with its rate: files of 8, 24 and 32 bits and of floats were read as if they had 16. More than two channels are averaged,
    /// 24 bits may lie in 32, A-law and mu-law give the values of G.711's tables, and what cannot be read is null and not noise.
    /// </summary>
    [TestMethod]
    public async Task Wav_EveryKindOfSample_IsHeard() => await RunPureTest(() =>
    {
        static byte[] Wav(int kind, int channels, int rate, int bits, int container, byte[] data, bool extensible = false)
        {
            using var s = new MemoryStream(); using var w = new BinaryWriter(s); int frame = channels * container;
            w.Write("RIFF"u8); w.Write(0); w.Write("WAVEfmt "u8); w.Write(extensible ? 40 : 16); w.Write((ushort)(extensible ? 0xFFFE : kind)); w.Write((ushort)channels); w.Write(rate); w.Write(rate * frame); w.Write((ushort)frame); w.Write((ushort)(extensible ? container * 8 : bits));
            if (extensible) { w.Write((ushort)22); w.Write((ushort)bits); w.Write(3); w.Write((ushort)kind); w.Write(new byte[14]); }
            w.Write("data"u8); w.Write(data.Length); w.Write(data); return s.ToArray();
        }
        void Heard(string what, byte[] wav, int rate, float[] want, double within)
        {
            if (WavDecoder.Decode(wav) is not { } got) throw new Exception($"{what}: not read");
            if (got.SampleRate != rate || got.Samples.Length != want.Length) throw new Exception($"{what}: {got.Samples.Length} samples at {got.SampleRate}, they are {want.Length} at {rate}");
            for (int i = 0; i < want.Length; i++) if (!(Math.Abs(got.Samples[i] - want[i]) <= within)) throw new Exception($"{what}: sample {i} is {got.Samples[i]}, it is {want[i]}");
        }
        var sound = new float[400]; for (int i = 0; i < sound.Length; i++) sound[i] = .8f * MathF.Sin(i * .1f); sound[7] = -1;
        byte[] As(Func<float, byte[]> write) => sound.SelectMany(write).ToArray();
        static byte[] Whole(double v, int bytes) { long x = (long)Math.Clamp(Math.Round(v * Math.Pow(2, bytes * 8 - 1)), -Math.Pow(2, bytes * 8 - 1), Math.Pow(2, bytes * 8 - 1) - 1); return BitConverter.GetBytes(x)[..bytes]; }

        Heard("8 bits", Wav(1, 1, 8000, 8, 1, As(v => [(byte)(Whole(v, 1)[0] + 128)])), 8000, sound, 1 / 250.0);
        Heard("16 bits", Wav(1, 1, 44100, 16, 2, As(v => Whole(v, 2))), 44100, sound, 1 / 65000.0);
        Heard("24 bits", Wav(1, 1, 48000, 24, 3, As(v => Whole(v, 3))), 48000, sound, 1e-6);
        Heard("32 bits", Wav(1, 1, 96000, 32, 4, As(v => Whole(v, 4))), 96000, sound, 1e-6);
        Heard("24 bits kept in 32", Wav(1, 1, 48000, 24, 4, As(v => [0, .. Whole(v, 3)]), extensible: true), 48000, sound, 1e-6);
        Heard("floats", Wav(3, 1, 16000, 32, 4, As(BitConverter.GetBytes)), 16000, sound, 0);
        Heard("long floats", Wav(3, 1, 16000, 64, 8, As(v => BitConverter.GetBytes((double)v))), 16000, sound, 0);
        Heard("floats, described the long way", Wav(3, 1, 48000, 32, 4, As(BitConverter.GetBytes), extensible: true), 48000, sound, 0);
        Heard("three channels", Wav(3, 3, 48000, 32, 4, As(v => [.. BitConverter.GetBytes(v * 1.5f), .. BitConverter.GetBytes(v), .. BitConverter.GetBytes(v * .5f)])), 48000, sound, 1e-6);
        // the ends, the middle and one value between, from G.711
        Heard("A-law", Wav(6, 1, 8000, 8, 1, [0xD5, 0x55, 0xAA, 0x2A, 0x80]), 8000, [8 / 32768f, -8 / 32768f, 32256 / 32768f, -32256 / 32768f, 5504 / 32768f], 0);
        Heard("mu-law", Wav(7, 1, 8000, 8, 1, [0xFF, 0x7F, 0x80, 0x00, 0xF0]), 8000, [0, 0, 32124 / 32768f, -32124 / 32768f, 120 / 32768f], 0);
        foreach (var (what, wav) in new[] { ("ADPCM", Wav(2, 1, 8000, 4, 1, new byte[64])), ("no channel", Wav(1, 0, 8000, 16, 2, new byte[64])), ("a rate of 1", Wav(1, 1, 1, 16, 2, new byte[64])), ("no description", [.. "RIFF"u8, 0, 0, 0, 0, .. "WAVEdata"u8, 4, 0, 0, 0, 1, 2, 3, 4]), ("a text", Encoding.ASCII.GetBytes(new string('x', 99))) })
            if (WavDecoder.Decode(wav) != null) throw new Exception($"{what} was read as sound");
        return Task.CompletedTask;
    });

    /// <summary>TensorFlow leaves out the end of a constant whose last values are all the same: the last one that is written goes on.</summary>
    [TestMethod]
    public async Task TFGraphDef_AConstantsLastValue_GoesOn() => await RunPureTest(() =>
    {
        static byte[] Field(int field, params byte[][] data) { byte[] all = [.. data.SelectMany(d => d)]; return [(byte)(field << 3 | 2), (byte)all.Length, .. all]; }       // every length here is below 128
        byte[] Constant(int type, byte[] values) => Field(1, Field(1, "c"u8.ToArray()), Field(2, "Const"u8.ToArray()), Field(5, Field(1, "value"u8.ToArray()), Field(2, Field(8, [8, (byte)type], Field(2, Field(2, [8, 2]), Field(2, [8, 3])), values))));
        foreach (var (what, node) in new[] { ("floats", Constant(1, Field(5, BitConverter.GetBytes(1f), BitConverter.GetBytes(2f), BitConverter.GetBytes(7f)))), ("whole numbers", Constant(3, Field(7, [1, 2, 7]))) })
        {
            var got = TensorFlow.TFGraphDefGraphBuilder.BuildGraph(TensorFlow.TFGraphDefParser.Parse(node)).Constants["c"];
            if (!got.AsSpan().SequenceEqual([1, 2, 7, 7, 7, 7])) throw new Exception($"{what}: {string.Join(" ", got)}");
        }
        return Task.CompletedTask;
    });
}
