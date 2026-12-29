namespace SpawnDev.ILGPU.ML.Kernels;

/// <summary>
/// Which experts of a mixture-of-experts model are popular whatever the text is about: one byte an expert, block after block, made from recorded texts by tools/qwen4exp-ref/expert_list.py (the mean over the texts of (uses a token)^(1/4),
/// 255 = the most popular). A pool too small for all experts begins with these (<see cref="ExpertStore.BringPopularAsync"/>). A list that does not fit a fine-tuned model costs nothing but its uploads.
/// </summary>
internal static class ExpertPopularity
{
    // the model's name in the file, letters and digits only, begins with this -> the list, for so many blocks of so many experts
    private static readonly (string Name, string Resource, int Blocks, int Experts)[] Lists = { ("qwen435ba3b", "experts-qwen4-35b-a3b.u8", 40, 256) };

    /// <summary>The list for a model of this name (general.name), or null. <paramref name="blocks"/> may be more than the list has, a block for drafts for example: their experts get 0, and stay by what they were used.</summary>
    public static byte[]? Of(string name, int blocks, int experts)
    {
        string plain = new(name.Where(char.IsAsciiLetterOrDigit).Select(char.ToLowerInvariant).ToArray());
        foreach (var l in Lists)
        {
            if (!plain.StartsWith(l.Name, StringComparison.Ordinal) || blocks < l.Blocks || experts != l.Experts) continue;
            using var s = typeof(ExpertPopularity).Assembly.GetManifestResourceStream(l.Resource) ?? throw new InvalidOperationException($"{l.Resource} is not in the assembly");
            var list = new byte[blocks * experts];
            if (s.Length != l.Blocks * l.Experts) throw new InvalidOperationException($"{l.Resource} has {s.Length} bytes, expected {l.Blocks * l.Experts}");
            s.ReadExactly(list, 0, l.Blocks * l.Experts); return list;
        }
        return null;
    }
}
