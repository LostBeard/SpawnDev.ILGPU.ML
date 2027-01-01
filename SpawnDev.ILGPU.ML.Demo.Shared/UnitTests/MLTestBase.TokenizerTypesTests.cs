using SpawnDev.ILGPU.ML.GGUF;
using SpawnDev.ILGPU.ML.Preprocessing;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.ML.Demo.Shared.UnitTests;

public abstract partial class MLTestBase
{
    /// <summary>
    /// The GGUF token-type enum (1 normal, 2 unknown, 3 control, 4 user-defined, 5 unused, 6 byte) and the GGUF's own special ids. Until 2026-11-02
    /// the tokenizer read type 2 as control and 1 as unknown, so on real GGUFs no control token was found: BOS / EOS fell back to ids 1 / 2 ('"' and
    /// '#' in llama 3's and qwen's vocabularies, so GgufGenerator stopped at a '#'; &lt;eos&gt; / &lt;bos&gt; swapped in gemma's), control tokens decoded
    /// as text, and <see cref="SentencePieceTokenizer.Decode"/> returned a byte-level vocab's GPT-2 alphabet ("ĠHello") and byte-fallback runs as one
    /// char per byte. Vocabularies shaped like llama3.1:8b's (byte-level, control specials, a user-defined piece) and gemma's (SentencePiece, specials
    /// at ids 0-3, byte fallback), built as GGUF metadata and loaded through <see cref="SentencePieceTokenizer.FromGGUF"/>.
    /// </summary>
    [TestMethod]
    public async Task SentencePiece_GgufTokenTypes_SpecialIdsAndDecode() => await RunTest(async accelerator =>
    {
        // llama 3 shape: ids 0-2 are ordinary pieces, the specials are control (3), <think> is user-defined (4); eos in the metadata is <|eot_id|>
        var l3Tokens = new[] { "!", "\"", "#", "ĠHello", "Ġworld", "Ċ", "<|begin_of_text|>", "<|end_of_text|>", "<|eot_id|>", "<think>", "Ã©" };
        var l3Types = new[] { 1, 1, 1, 1, 1, 1, 3, 3, 3, 4, 1 };
        GGUFModel L3(bool ids)
        {
            var m = new GGUFModel();
            m.Metadata["tokenizer.ggml.model"] = "gpt2";
            m.Metadata["tokenizer.ggml.tokens"] = l3Tokens;
            m.Metadata["tokenizer.ggml.token_type"] = l3Types;
            if (ids) { m.Metadata["tokenizer.ggml.bos_token_id"] = 6u; m.Metadata["tokenizer.ggml.eos_token_id"] = 8u; }
            return m;
        }
        var notes = new List<string>();
        var l3 = SentencePieceTokenizer.FromGGUF(L3(true))!;
        if (l3.BosId != 6 || l3.EosId != 8) throw new Exception($"llama 3 with metadata ids: BOS {l3.BosId} EOS {l3.EosId}, want 6 / 8 (the GGUF's own ids)");
        var l3Names = SentencePieceTokenizer.FromGGUF(L3(false))!;
        if (l3Names.BosId != 6 || l3Names.EosId != 7) throw new Exception($"llama 3 without metadata ids: BOS {l3Names.BosId} EOS {l3Names.EosId}, want 6 / 7 (the control tokens by name, not ids 1 / 2 = '\"' / '#')");
        string got = l3.Decode(new[] { 6, 3, 4, 5, 9, 10, 8 });
        const string want = " Hello world\n<think>é";
        if (got != want) throw new Exception($"llama 3 Decode: '{got.Replace("\n", "\\n")}', want '{want.Replace("\n", "\\n")}' (control tokens silent, user-defined as text, GPT-2 bytes mapped back, UTF-8 joined)");
        notes.Add($"llama 3: BOS/EOS {l3.BosId}/{l3.EosId}, by name {l3Names.BosId}/{l3Names.EosId}, decode ok");

        // gemma shape: <pad> <eos> <bos> <unk> at 0-3, all control; byte fallback (type 6) for é
        var gTokens = new List<string> { "<pad>", "<eos>", "<bos>", "<unk>", "▁Hi", "<start_of_turn>" };
        var gTypes = new List<int> { 3, 3, 3, 3, 1, 3 };
        for (int b = 0; b < 256; b++) { gTokens.Add($"<0x{b:X2}>"); gTypes.Add(6); }
        var gm = new GGUFModel();
        gm.Metadata["tokenizer.ggml.model"] = "llama";
        gm.Metadata["tokenizer.ggml.tokens"] = gTokens.ToArray();
        gm.Metadata["tokenizer.ggml.scores"] = new float[gTokens.Count];
        gm.Metadata["tokenizer.ggml.token_type"] = gTypes.ToArray();
        var g = SentencePieceTokenizer.FromGGUF(gm)!;
        if (g.BosId != 2 || g.EosId != 1) throw new Exception($"gemma: BOS {g.BosId} EOS {g.EosId}, want 2 / 1 (<bos> / <eos> by name)");
        g.TryGetId("<0xC3>", out int c3); g.TryGetId("<0xA9>", out int a9);
        string gGot = g.Decode(new[] { 2, 5, 4, c3, a9, 1 });
        if (gGot != "Hié") throw new Exception($"gemma Decode: '{gGot}', want 'Hié' (control silent, byte fallback joined as UTF-8, the word-start space dropped)");
        notes.Add($"gemma: BOS/EOS {g.BosId}/{g.EosId}, decode ok");
        await Task.CompletedTask;
        return string.Join(" | ", notes);
    });

    /// <summary>
    /// A generator's tokenizer is made in parts while the weights are read (<see cref="SentencePieceTokenizer.FromGGUFAsync"/>): the same tokens as the one made in one go, for each sort of vocabulary, with every merge used.
    /// A file without a vocabulary, or with one that is not built, says so at the call, before gigabytes were read.
    /// </summary>
    [TestMethod(Timeout = 120000)]
    public async Task Tokenizer_MadeInParts_IsTheSame() => await RunPureTest(async () =>
    {
        var random = new Random(9); var tokens = new List<string> { "<pad>", "<eos>", "<bos>", "<unk>" }; var merges = new List<string>(); var known = new HashSet<string>();
        for (int i = 0; i < 256; i++) tokens.Add($"<0x{i:X2}>");
        foreach (char c in "abcdefgh\u2581\u0120") { tokens.Add(c.ToString()); known.Add(c.ToString()); }
        int first = tokens.Count - known.Count;
        while (merges.Count < 30_000)
        {
            string left = tokens[random.Next(first, tokens.Count)], right = tokens[random.Next(first, Math.Min(tokens.Count, first + 400))];
            if (left.Length + right.Length > 12 || !known.Add(left + right)) continue;
            tokens.Add(left + right); merges.Add($"{left} {right}");
        }
        var types = tokens.Select((_, i) => i == 3 ? 2 : i < 3 ? 3 : i < 260 ? 6 : 1).ToArray(); var notes = new List<string>();
        GGUFModel Model(string sort)
        {
            var m = new GGUFModel(); m.Metadata["tokenizer.ggml.model"] = sort; m.Metadata["tokenizer.ggml.tokens"] = tokens.ToArray(); m.Metadata["tokenizer.ggml.token_type"] = types;
            m.Metadata["tokenizer.ggml.scores"] = tokens.Select((_, i) => sort == "llama" ? -(float)i : -1000f).ToArray(); if (sort != "llama") m.Metadata["tokenizer.ggml.merges"] = merges.ToArray();
            m.Metadata["tokenizer.ggml.bos_token_id"] = 2u; m.Metadata["tokenizer.ggml.eos_token_id"] = 1u; return m;
        }
        // the merges as strings, as a converted model has them, and as a file's header has them
        foreach (var (sort, inFile) in new[] { ("llama", false), ("gemma4", false), ("gemma4", true), ("gpt2", false), ("gpt2", true) })
        {
            var model = Model(sort);
            if (inFile) model.Metadata["tokenizer.ggml.merges"] = new GGUFStringList(merges.SelectMany(m => System.Text.Encoding.UTF8.GetBytes(m) is var b ? BitConverter.GetBytes((ulong)b.Length).Concat(b) : []).ToArray(), merges.Count);
            var whole = SentencePieceTokenizer.FromGGUF(model)!; var parts = await SentencePieceTokenizer.FromGGUFAsync(model);
            if ((parts.BosId, parts.EosId, parts.VocabSize) != (whole.BosId, whole.EosId, whole.VocabSize)) throw new Exception($"{sort}: other special tokens");
            int longest = 0, count = 0;
            for (int n = 0; n < 200; n++)
            {
                string text = string.Concat(Enumerable.Range(0, random.Next(1, 120)).Select(_ => random.Next(7) == 0 ? ' ' : (char)('a' + random.Next(8))));
                int[] a = whole.Encode(text), got = parts.Encode(text);
                if (!a.AsSpan().SequenceEqual(got)) throw new Exception($"{sort}, '{text}': {string.Join(' ', got)} instead of {string.Join(' ', a)}");
                longest = Math.Max(longest, a.Max(i => tokens[i].Length)); count += a.Length;
            }
            if (longest < 4) throw new Exception($"{sort}: no piece longer than {longest} characters, so the merges were not used");
            notes.Add($"{sort}{(inFile ? " in a file" : "")}: {count} tokens, the longest {longest} characters");
        }
        void Refuses<T>(GGUFModel model) where T : Exception
        {
            try { _ = SentencePieceTokenizer.FromGGUFAsync(model); } catch (T) { return; }
            throw new Exception($"a tokenizer of the sort '{model.GetMetadataString("tokenizer.ggml.model")}' was not refused with {typeof(T).Name}");
        }
        Refuses<InvalidOperationException>(new GGUFModel()); Refuses<NotSupportedException>(Model("rwkv"));
        Console.WriteLine("[report] tokenizers made in parts: " + string.Join(" | ", notes));
    });
}
