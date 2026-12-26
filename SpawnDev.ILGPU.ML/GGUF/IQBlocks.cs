using System.Buffers.Binary;
using System.Numerics;

namespace SpawnDev.ILGPU.ML.GGUF;

/// <summary>
/// Sizes of the GGUF weight types that run on the kernels of FusedDequantMatMul.IQ.cs, and the host decoders of those that GGUFModel has none for (ggml's dequantize_row_*): IQ1, IQ2, IQ3, IQ4_XS, the ternary types, Q1_0, Q2_0 and
/// NVFP4. Every product is exact in fp32 (at most 24 significant bits), so the values are ggml's bit for bit.
/// </summary>
internal static class IQBlocks
{
    /// <summary>Bytes of a block; 0 for a type that has other kernels, or none.</summary>
    public static int BlockBytes(GGMLType type) => type switch
    {
        GGMLType.IQ3_XXS => 98, GGMLType.IQ3_S => 110, GGMLType.IQ4_XS => 136, GGMLType.Q2_K => 84, GGMLType.Q3_K => 110, GGMLType.IQ2_XXS => 66, GGMLType.IQ2_XS => 74, GGMLType.IQ2_S => 82, GGMLType.IQ1_S => 50, GGMLType.IQ1_M => 56,
        GGMLType.TQ1_0 => 54, GGMLType.TQ2_0 => 66, GGMLType.PTQ1_0 => 28, GGMLType.Q1_0 => 18, GGMLType.Q2_0 => 18, GGMLType.NVFP4 => 36, GGMLType.Q5_1 => 24, GGMLType.F8_E4M3 => 32, _ => 0,
    };
    /// <summary>Weights of a block; 0 like <see cref="BlockBytes"/>. (F8_E4M3 has no blocks; the kernels take its rows in parts of 32.)</summary>
    public static int BlockWeights(GGMLType type) => type switch { GGMLType.PTQ1_0 or GGMLType.Q1_0 => 128, GGMLType.Q2_0 or GGMLType.NVFP4 => 64, GGMLType.Q5_1 or GGMLType.F8_E4M3 => 32, _ => BlockBytes(type) > 0 ? 256 : 0 };

    public static float[] Decode(GGMLType type, byte[] src, long offset, long elements)
    {
        var result = new float[elements]; int bytes = BlockBytes(type), weights = BlockWeights(type);
        for (int b = 0; b < elements / weights; b++)
        {
            var block = src.AsSpan(checked((int)(offset + (long)b * bytes)), bytes); var to = result.AsSpan(b * weights, weights);
            float d = (float)BinaryPrimitives.ReadHalfLittleEndian(block);          // of the types that begin with their scale
            switch (type)
            {
                case GGMLType.IQ3_XXS: Xxs3(block, d, to); break;
                case GGMLType.IQ3_S: S3(block, d, to); break;
                case GGMLType.IQ4_XS: Xs4(block, d, to); break;
                case GGMLType.IQ2_XXS: Xxs2(block, d, to); break;
                case GGMLType.IQ2_XS: Xs2(block, d, to); break;
                case GGMLType.IQ2_S: S2(block, d, to); break;
                case GGMLType.IQ1_S: S1(block, d, to); break;
                case GGMLType.IQ1_M: M1(block, to); break;
                case GGMLType.TQ1_0: Fractions(block, 48, 4, [32, 16], to); break;
                case GGMLType.PTQ1_0: Fractions(block, 24, 2, [16, 8], to); break;
                case GGMLType.TQ2_0:
                    d = (float)BinaryPrimitives.ReadHalfLittleEndian(block[64..]); for (int i = 0; i < 256; i++) to[i] = ((block[i / 128 * 32 + i % 32] >> (i / 32 % 4 * 2) & 3) - 1) * d;
                    break;
                case GGMLType.Q2_0: for (int i = 0; i < 64; i++) to[i] = ((block[2 + i / 4] >> (i % 4 * 2) & 3) - 1) * d; break;
                case GGMLType.Q1_0: for (int i = 0; i < 128; i++) to[i] = (block[2 + i / 8] >> (i % 8) & 1) != 0 ? d : -d; break;
                case GGMLType.NVFP4:
                    for (int i = 0; i < 64; i++) { int four = block[4 + i / 16 * 8 + i % 8] >> (i / 8 % 2 * 4) & 15, size = Nvfp4Sizes[four & 7]; to[i] = ((four & 8) != 0 ? -size : size) * Nvfp4Scale(block[i / 16]); }
                    break;
                case GGMLType.F8_E4M3: for (int i = 0; i < 32; i++) to[i] = Eight(block[i]); break;
                default: throw new NotSupportedException($"GGUF: no host decoder for {type}.");
            }
        }
        return result;
    }

    private static ReadOnlySpan<byte> Nvfp4Sizes => [0, 1, 2, 3, 4, 6, 8, 12];
    /// <summary>Half of an 8-bit number with 4 bits of exponent and 3 behind the point: the sizes above are twice what they mean.</summary>
    private static float Nvfp4Scale(byte s) => s == 0x7F ? 0f : (s >> 3 & 15) == 0 ? (s & 7) * (1f / 1024f) : (1f + (s & 7) / 8f) * MathF.ScaleB(1f, (s >> 3 & 15) - 8);

    /// <summary>An 8-bit float: a sign, 4 bits of exponent, 3 behind the point.</summary>
    private static float Eight(byte s) { int e = s >> 3 & 15, m = s & 7; float v = (s & 0x7F) == 0x7F ? float.NaN : e == 0 ? m * (1f / 512f) : (1f + m / 8f) * MathF.ScaleB(1f, e - 7); return s >= 128 ? -v : v; }

    // eight weights of IQ2's books, whose sizes 0, 1, 2 mean 8, 25, 43
    private static void Eight2(int entry, uint signs, float scale, Span<float> to)
    {
        for (int i = 0; i < 8; i++) { float v = scale * ((entry >> (2 * i) & 3) switch { 0 => 8, 1 => 25, _ => 43 }); to[i] = (signs >> i & 1) != 0 ? -v : v; }
    }
    // seven stored signs and the eighth, which makes the number of minus signs even
    private static uint Signs8(uint seven) => seven | (uint)(BitOperations.PopCount(seven) & 1) << 7;
    // eight weights of IQ1's book: -1, 0, 1, moved by an eighth
    private static void Eight1(int entry, bool down, float scale, Span<float> to) { for (int i = 0; i < 8; i++) to[i] = scale * ((entry >> (2 * i) & 3) - 1 + (down ? -0.125f : 0.125f)); }

    /// <summary>[d fp16][8 parts of two words: four entries of 8 bits; 4 x 7 signs, a scale of 4 bits at the top].</summary>
    private static void Xxs2(ReadOnlySpan<byte> block, float d, Span<float> to)
    {
        for (int i = 0; i < 32; i++)
        {
            uint word = BinaryPrimitives.ReadUInt32LittleEndian(block[(2 + 8 * (i / 4) + 4)..]);
            Eight2(IQTables.Grid2XXS[block[2 + 8 * (i / 4) + i % 4]], Signs8(word >> (7 * (i % 4)) & 127), d * (0.5f + (word >> 28)) * 0.25f, to[(8 * i)..]);
        }
    }

    /// <summary>[d fp16][32 x (entry of 9 bits | 7 signs &lt;&lt; 9)][8 bytes: two scales of 4 bits a part].</summary>
    private static void Xs2(ReadOnlySpan<byte> block, float d, Span<float> to)
    {
        for (int i = 0; i < 32; i++)
        {
            int e = BinaryPrimitives.ReadUInt16LittleEndian(block[(2 + 2 * i)..]);
            Eight2(IQTables.Grid2XS[e & 511], Signs8((uint)e >> 9), d * (0.5f + (block[66 + i / 4] >> (i / 2 % 2 * 4) & 15)) * 0.25f, to[(8 * i)..]);
        }
    }

    /// <summary>[d fp16][32 bytes: the low 8 bits of the entries][32 bytes of signs][8 bytes: their high two bits][8 bytes: two scales of 4 bits a part].</summary>
    private static void S2(ReadOnlySpan<byte> block, float d, Span<float> to)
    {
        for (int i = 0; i < 32; i++)
            Eight2(IQTables.Grid2S[block[2 + i] | (block[66 + i / 4] >> (i % 4 * 2) & 3) << 8], block[34 + i], d * (0.5f + (block[74 + i / 4] >> (i / 2 % 2 * 4) & 15)) * 0.25f, to[(8 * i)..]);
    }

    /// <summary>[d fp16][32 bytes: the low 8 bits of the entries][8 x 16 bits, one a part: 4 x 3 high bits, a scale of 3 bits, the direction of the eighth].</summary>
    private static void S1(ReadOnlySpan<byte> block, float d, Span<float> to)
    {
        for (int i = 0; i < 32; i++)
        {
            int high = BinaryPrimitives.ReadUInt16LittleEndian(block[(34 + i / 4 * 2)..]);
            Eight1(IQTables.Grid1[block[2 + i] | (high >> (3 * (i % 4)) & 7) << 8], high >= 0x8000, d * (2 * (high >> 12 & 7) + 1), to[(8 * i)..]);
        }
    }

    /// <summary>[32 bytes: the low 8 bits of the entries][32 x 4 bits: 3 high bits, the direction of the eighth][4 x 16 bits: 4 scales of 3 bits, and at the top 4 bits of d fp16, the lowest first].</summary>
    private static void M1(ReadOnlySpan<byte> block, Span<float> to)
    {
        int bits = 0; for (int k = 0; k < 4; k++) bits |= BinaryPrimitives.ReadUInt16LittleEndian(block[(48 + 2 * k)..]) >> 12 << (4 * k);
        float d = (float)BitConverter.UInt16BitsToHalf((ushort)bits);
        for (int i = 0; i < 32; i++)
        {
            int high = block[32 + i / 2] >> (i % 2 * 4) & 15, scale = BinaryPrimitives.ReadUInt16LittleEndian(block[(48 + i / 8 * 2)..]) >> (i / 2 % 4 * 3) & 7;
            Eight1(IQTables.Grid1[block[i] | (high & 7) << 8], high >= 8, d * (2 * scale + 1), to[(8 * i)..]);
        }
    }

    /// <summary>Weights of -1, 0 and 1 as the digits of fractions of 243: [bytes of 5 weights][bytes of 4][d fp16]. The digits n of a run of bytes stand together, and the runs have the lengths <paramref name="runs"/>.</summary>
    private static void Fractions(ReadOnlySpan<byte> block, int five, int four, ReadOnlySpan<int> runs, Span<float> to)
    {
        float d = (float)BinaryPrimitives.ReadHalfLittleEndian(block[(five + four)..]); int at = 0, next = 0;
        foreach (int run in runs) for (; at + run <= five; at += run) next = Digits(block.Slice(at, run), 5, d, to, next);
        next = Digits(block.Slice(five, four), 4, d, to, next); if (at != five || next != to.Length) throw new InvalidOperationException("ternary weights: a layout that does not fill its block");
    }
    private static int Digits(ReadOnlySpan<byte> bytes, int digits, float d, Span<float> to, int next)
    {
        for (int n = 0, power = 1; n < digits; n++, power *= 3) foreach (byte b in bytes) to[next++] = ((3 * (byte)(b * power) >> 8) - 1) * d;
        return next;
    }

    /// <summary>[d fp16][64 code book entries, 4 weights each][8 words: scale in the top 4 bits, then 4 x 7 sign bits]. The eighth sign of 8 weights is not stored: it makes the number of minus signs even.</summary>
    private static void Xxs3(ReadOnlySpan<byte> block, float d, Span<float> to)
    {
        for (int part = 0; part < 8; part++)
        {
            uint word = BinaryPrimitives.ReadUInt32LittleEndian(block[(66 + 4 * part)..]); float scale = d * (0.25f + 0.5f * (word >> 28));
            for (int eight = 0; eight < 4; eight++)
            {
                uint signs = word >> (7 * eight) & 0x7F; signs |= (uint)(BitOperations.PopCount(signs) & 1) << 7;
                for (int i = 0; i < 8; i++)
                {
                    int size = IQTables.Grid3XXS[block[2 + 8 * part + 2 * eight + i / 4]] >> (3 * (i % 4)) & 7;
                    float v = scale * (size == 7 ? 62 : 8 * size + 4);
                    to[32 * part + 8 * eight + i] = (signs >> i & 1) != 0 ? -v : v;
                }
            }
        }
    }

    /// <summary>[d fp16][64 x the low 8 bits of a code book entry][8 bytes: the 9th bits][32 bytes of signs][4 bytes: two scales of 4 bits each].</summary>
    private static void S3(ReadOnlySpan<byte> block, float d, Span<float> to)
    {
        for (int part = 0; part < 8; part++)
        {
            float scale = d * (1 + 2 * (block[106 + part / 2] >> (4 * (part % 2)) & 15));
            for (int i = 0; i < 32; i++)
            {
                int entry = block[2 + 8 * part + i / 4] | (block[66 + part] >> (i / 4) & 1) << 8;
                float v = scale * (2 * (IQTables.Grid3S[entry] >> (3 * (i % 4)) & 7) + 1);
                to[32 * part + i] = (block[74 + 4 * part + i / 8] >> (i % 8) & 1) != 0 ? -v : v;
            }
        }
    }

    /// <summary>[d fp16][16 bits: the high 2 bits of the 8 scales][4 bytes: their low 4 bits][128 bytes of 4-bit indices into IQ4_NL's levels: weight i of a part = low nibble of byte i, i + 16 = high nibble]. A scale is 6 bits less 32.</summary>
    private static void Xs4(ReadOnlySpan<byte> block, float d, Span<float> to)
    {
        int high = BinaryPrimitives.ReadUInt16LittleEndian(block[2..]);
        for (int part = 0; part < 8; part++)
        {
            float scale = d * ((block[4 + part / 2] >> (4 * (part % 2)) & 15 | (high >> (2 * part) & 3) << 4) - 32);
            for (int i = 0; i < 16; i++)
            {
                byte two = block[8 + 16 * part + i];
                to[32 * part + i] = scale * GGUFModel.IQ4NLValues[two & 15]; to[32 * part + i + 16] = scale * GGUFModel.IQ4NLValues[two >> 4];
            }
        }
    }
}
