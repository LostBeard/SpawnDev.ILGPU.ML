namespace SpawnDev.ILGPU.ML.GGUF;

internal static partial class IQTables
{
    /// <summary>Both code books as the kernels read them: IQ3_XXS' 256 entries, then IQ3_S' 512, an entry a word with the sizes of its four weights a byte each (the first weight lowest).</summary>
    internal static int[] Words()
    {
        static int Word(int entry, Func<int, int> size) => size(entry & 7) | size(entry >> 3 & 7) << 8 | size(entry >> 6 & 7) << 16 | size(entry >> 9 & 7) << 24;
        return Grid3XXS.Select(e => Word(e, i => i == 7 ? 62 : 8 * i + 4)).Concat(Grid3S.Select(e => Word(e, i => 2 * i + 1))).ToArray();
    }
}
