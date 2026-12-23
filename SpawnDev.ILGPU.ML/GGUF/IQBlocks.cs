using System.Buffers.Binary;
using System.Numerics;

namespace SpawnDev.ILGPU.ML.GGUF;

/// <summary>
/// Host decoders of the GGUF weight types IQ3_XXS, IQ3_S and IQ4_XS (ggml's dequantize_row_*): the experts of Qwen4-35B-A3B UD-Q2_K_XL are nearly all of them. Blocks of 256 weights in 8 parts of 32, every part with a
/// scale of its own. Every product is exact in fp32 (at most 24 significant bits), so the values are ggml's bit for bit.
/// </summary>
internal static class IQBlocks
{
    /// <summary>Bytes of a block of 256 weights; 0 for a type that is not decoded here.</summary>
    public static int BlockBytes(GGMLType type) => type switch { GGMLType.IQ3_XXS => 98, GGMLType.IQ3_S => 110, GGMLType.IQ4_XS => 136, _ => 0 };

    public static float[] Decode(GGMLType type, byte[] src, long offset, long elements)
    {
        var result = new float[elements]; int bytes = BlockBytes(type);
        for (int b = 0; b < elements / 256; b++)
        {
            var block = src.AsSpan(checked((int)(offset + (long)b * bytes)), bytes); var to = result.AsSpan(b * 256, 256);
            float d = (float)BinaryPrimitives.ReadHalfLittleEndian(block);
            if (type == GGMLType.IQ3_XXS) Xxs3(block, d, to); else if (type == GGMLType.IQ3_S) S3(block, d, to); else Xs4(block, d, to);
        }
        return result;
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
