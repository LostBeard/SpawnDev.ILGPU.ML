namespace SpawnDev.ILGPU.ML.GGUF;

internal static partial class IQTables
{
    /// <summary>
    /// The code books as the kernels read them, one behind the other, an entry a word: IQ3's with the sizes of its four weights a byte each (the first weight lowest), IQ2's and IQ1's as they are, 2 bits a weight.
    /// </summary>
    internal static int[] Words()
    {
        static int Word(int entry, Func<int, int> size) => size(entry & 7) | size(entry >> 3 & 7) << 8 | size(entry >> 6 & 7) << 16 | size(entry >> 9 & 7) << 24;
        return Grid3XXS.Select(e => Word(e, i => i == 7 ? 62 : 8 * i + 4)).Concat(Grid3S.Select(e => Word(e, i => 2 * i + 1))).Concat(Grid2XXS.Concat(Grid2XS).Concat(Grid2S).Concat(Grid1).Select(e => (int)e)).ToArray();
    }

    /// <summary>The books of IQ3_XXS and IQ3_S as pairs of 16-bit floats, two words an entry (words 0 .. 511 and 512 .. 1535).</summary>
    internal static int[] Pairs()
    {
        static int Pair(int low, int high) => BitConverter.HalfToUInt16Bits((Half)low) | BitConverter.HalfToUInt16Bits((Half)high) << 16;
        static int Byte(int word, int i) => word >> (8 * i) & 0xFF;
        return Words().Take(768).SelectMany(w => new[] { Pair(Byte(w, 0), Byte(w, 1)), Pair(Byte(w, 2), Byte(w, 3)) }).ToArray();
    }

    /// <summary>Where the book of a type stands in <see cref="Words"/>. A type without one gets the first.</summary>
    internal static (int Start, int Count) Of(GGMLType type) => type switch
    {
        GGMLType.IQ3_S => (256, 512), GGMLType.IQ2_XXS => (768, 256), GGMLType.IQ2_XS => (1024, 512), GGMLType.IQ2_S => (1536, 1024), GGMLType.IQ1_S or GGMLType.IQ1_M => (2560, 2048), _ => (0, 256),
    };
}
