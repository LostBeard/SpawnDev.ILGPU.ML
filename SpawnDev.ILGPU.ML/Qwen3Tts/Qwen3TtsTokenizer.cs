using SpawnDev.ILGPU.ML.GGUF;
using SpawnDev.ILGPU.ML.Preprocessing;

namespace SpawnDev.ILGPU.ML.Qwen3Tts;

/// <summary>
/// The text side of Qwen3-TTS: Qwen2's byte-level BPE, read from the model's own GGUF, and the talker's prompt.
/// <para>
/// The packagers lay the vocabulary out differently. cstr's files (<c>general.architecture</c> = "qwen3tts") carry only the 151,643 BPE pieces under
/// <c>tokenizer.ggml.*</c>, with no <c>tokenizer.ggml.model</c>, <c>pre</c> or token types, and name the special ids in <c>qwen3tts.*</c> metadata.
/// sakasegawa's (<c>qwen3-tts</c>) put the vocabulary with its 33 added tokens under <c>qwen3-tts.tokenizer.*</c> and the ids under <c>qwen3-tts.text.*</c>.
/// mradermacher's Base files use <c>tokenizer.ggml.*</c> with the added tokens in it. Either way the specials have Qwen2's fixed ids (the talker's text
/// embedding has 151,936 rows), which are the fallback when a file does not name them.
/// </para>
/// <para>
/// The prompt is put together as ids around the specials instead of parsing special-token strings out of text, so the ids are the same in every layout,
/// and a text that happens to contain "&lt;|im_start|&gt;" is spoken as text, not read as a turn marker.
/// </para>
/// <para>
/// Known file issue: cstr's 0.6B CustomVoice GGUF lacks the 96 merges whose left part starts with '#' ("# #", "# include", ...), apparently dropped as
/// comment lines when merges.txt was converted. Text with '#' in it then gets different (still valid) ids from that file than from the reference tokenizer.
/// </para>
/// </summary>
public sealed class Qwen3TtsTokenizer
{
    /// <summary>The first of Qwen2's added tokens (&lt;|endoftext|&gt;); every id below it is a BPE piece.</summary>
    public const int FirstAddedId = 151643;

    readonly SentencePieceTokenizer _bpe;

    /// <summary>&lt;|im_start|&gt;, which opens a turn.</summary>
    public int ImStartId { get; }
    /// <summary>&lt;|im_end|&gt;, which closes a turn.</summary>
    public int ImEndId { get; }
    /// <summary>&lt;tts_pad&gt;: the text row beside codec rows once the text has run out.</summary>
    public int TtsPadId { get; }
    /// <summary>&lt;tts_text_bos&gt;: the start of the text to speak.</summary>
    public int TtsBosId { get; }
    /// <summary>&lt;tts_text_eod&gt;: the end of the text to speak.</summary>
    public int TtsEosId { get; }

    Qwen3TtsTokenizer(SentencePieceTokenizer bpe, int imStart, int imEnd, int ttsPad, int ttsBos, int ttsEos)
    {
        _bpe = bpe;
        ImStartId = imStart; ImEndId = imEnd; TtsPadId = ttsPad; TtsBosId = ttsBos; TtsEosId = ttsEos;
    }

    /// <summary>Build from a Qwen3-TTS talker GGUF (cstr, sakasegawa or mradermacher layout). Only the header is needed.</summary>
    /// <exception cref="InvalidDataException">The file has no vocabulary or merges.</exception>
    public static Qwen3TtsTokenizer FromGGUF(GGUFModel model)
    {
        string[]? Strings(params string[] keys)
        {
            foreach (var k in keys)
                if (model.GetMetadataStringArray(k) is { Length: > 0 } a) return a;
            return null;
        }
        var tokens = Strings("tokenizer.ggml.tokens", "qwen3-tts.tokenizer.tokens")
            ?? throw new InvalidDataException($"{model.Name}: no tokenizer vocabulary (tokenizer.ggml.tokens or qwen3-tts.tokenizer.tokens)");
        var merges = Strings("tokenizer.ggml.merges", "qwen3-tts.tokenizer.merges")
            ?? throw new InvalidDataException($"{model.Name}: no tokenizer merges (tokenizer.ggml.merges or qwen3-tts.tokenizer.merges)");
        // Qwen3-TTS keeps Qwen2's word split; cstr's files do not say so
        var bpe = new SentencePieceTokenizer(tokens, new float[tokens.Length], tokenTypes: null, byteLevelBpe: true, merges,
            model.GetMetadataString("tokenizer.ggml.pre") ?? "qwen2");

        int Id(string name, int qwen2Id)
        {
            foreach (var prefix in new[] { "qwen3tts.", "qwen3-tts.text." })
                if (model.Metadata.TryGetValue(prefix + name, out var v) && v is not null) return Convert.ToInt32(v);
            return qwen2Id;
        }
        return new Qwen3TtsTokenizer(bpe,
            Id("im_start_token_id", 151644), Id("im_end_token_id", 151645),
            Id("tts_pad_token_id", 151671), Id("tts_bos_token_id", 151672), Id("tts_eos_token_id", 151673));
    }

    /// <summary>Plain text to ids: Qwen2's word split, then rank-ordered BPE. Special-token strings in the text stay text.</summary>
    public int[] Encode(string text) => text.Length == 0 ? Array.Empty<int>() : _bpe.Encode(text);

    /// <summary>Ids back to text; the added tokens (turn markers, TTS specials) are left out.</summary>
    public string Decode(IEnumerable<int> ids) => _bpe.Decode(ids.Where(i => i >= 0 && i < FirstAddedId && i < _bpe.VocabSize).ToArray());

    /// <summary>
    /// The talker's prompt for CustomVoice and Base: <c>[&lt;|im_start|&gt;user\n{instruct}&lt;|im_end|&gt;\n]
    /// &lt;|im_start|&gt;assistant\n{text}&lt;|im_end|&gt;\n&lt;|im_start|&gt;assistant\n</c>, the user turn only with an instruction.
    /// </summary>
    public int[] BuildPrompt(string text, string? instruct = null)
    {
        var ids = new List<int>();
        if (!string.IsNullOrEmpty(instruct))
        {
            ids.Add(ImStartId); ids.AddRange(Encode("user\n" + instruct)); ids.Add(ImEndId); ids.AddRange(Encode("\n"));
        }
        ids.Add(ImStartId); ids.AddRange(Encode("assistant\n" + text)); ids.Add(ImEndId); ids.AddRange(Encode("\n"));
        ids.Add(ImStartId); ids.AddRange(Encode("assistant\n"));
        return ids.ToArray();
    }
}
