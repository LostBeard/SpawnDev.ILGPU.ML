using SpawnDev.ILGPU.ML.GGUF;

namespace SpawnDev.ILGPU.ML.Preprocessing;

/// <summary>
/// The tokens of a text for a GGUF model that makes vectors of texts: the words by the file's own tokenizer (BERT's word pieces, XLM-RoBERTa's unigrams, and those of the models that write text), between the marks the model was trained with. A mark's name
/// inside the text is text. For a reranker the tokens of a query with a document.
/// </summary>
public sealed class EmbeddingTokenizer
{
    private readonly GGUFModel _model; private readonly Func<string, int[]> _words; private readonly int[] _front, _between, _end; private readonly string? _pairs;

    private EmbeddingTokenizer(GGUFModel model, ITokenizer words, int[] front, int[] between, int[] end)
    {
        _model = model; Words = words; _words = words.Encode; _front = front; _between = between; _end = end;
        _pairs = words is SentencePieceTokenizer && model.GetMetadataString("tokenizer.chat_template.rerank") is { Length: > 0 } text ? text : null;
    }

    /// <summary>The tokenizer of the words, without marks.</summary>
    public ITokenizer Words { get; }

    /// <summary>Why a file's texts cannot be read here, in words for the user; null when they can.</summary>
    public static string? Refused(GGUFModel model) => model.GetMetadataString("tokenizer.ggml.model") is "bert" or "t5"
        ? model.GetMetadataStringArray("tokenizer.ggml.tokens") is { Length: > 0 } ? null : "the file has no vocabulary" : SentencePieceTokenizer.Refused(model);

    /// <summary>The tokenizer of a file with its marks.</summary>
    /// <exception cref="NotSupportedException"><see cref="Refused"/> gives a reason.</exception>
    public static EmbeddingTokenizer FromGGUF(GGUFModel model)
    {
        if (Refused(model) is { } why) throw new NotSupportedException($"{model.Name}: {why}");
        const string K = "tokenizer.ggml."; int size = model.GetMetadataStringArray(K + "tokens")!.Length;
        int Id(string key, int without) => model.GetMetadataInt($"{K}{key}_token_id", without) is var id && id >= 0 && id < size ? (int)id : throw new InvalidDataException($"GGUF: {K}{key}_token_id = {id} of {size} tokens");
        bool Adds(string key, bool without) => model.Metadata.TryGetValue($"{K}add_{key}_token", out var v) && v is bool given ? given : without;
        int[] Mark(bool there, int id) => there ? new[] { id } : Array.Empty<int>();
        switch (model.GetMetadataString(K + "model"))
        {
            case "bert":        // [CLS] text [SEP], and [CLS] query [SEP] document [SEP]
            {
                int front = Id("bos", 101), end = Id("seperator", 102);
                return new(model, WordPieceTokenizer.FromGGUF(model), new[] { front }, new[] { end }, new[] { end });
            }
            case "t5":          // XLM-RoBERTa: <s> text </s>, and <s> query </s></s> document </s>. T5's own texts have the end alone.
            {
                int end = Id("eos", 1); bool front = Adds("bos", false), closes = Adds("eos", true);
                return new(model, UnigramTokenizer.FromGGUF(model), Mark(front, front ? Id("bos", 0) : 0), closes ? front ? new[] { end, end } : new[] { end } : Array.Empty<int>(), Mark(closes, end));
            }
            default:
            {
                var words = SentencePieceTokenizer.FromGGUF(model)!; bool closes = Adds("eos", false);
                return new(model, words, Mark(ChatTemplates.AddsBos(model), words.BosId), Mark(closes, words.EosId), Mark(closes, words.EosId));
            }
        }
    }

    /// <summary>The tokens of a text with the model's marks. A text of more than <paramref name="most"/> tokens is cut at its end, and its last mark stays, as the models' own tokenizers do it.</summary>
    public int[] Encode(string text, int most = int.MaxValue)
    {
        int room = most - _front.Length - _end.Length; if (room < 1) throw new ArgumentOutOfRangeException(nameof(most), $"{most} tokens have no room for a text between {_front.Length + _end.Length} marks");
        var words = _words(text); return _front.Concat(words.Length > room ? words.Take(room) : words).Concat(_end).ToArray();
    }

    /// <summary>
    /// The tokens of a query with a document, for a reranker, and for each token whether it belongs to the document (1; BERT has a row for each of the two). Where the file has a text for this of its own (Qwen3's rerankers), it is taken. Too long a pair loses
    /// the end of the document; without such a text, of the longer of the two, and of both when each is longer than half.
    /// </summary>
    public (int[] Ids, int[] Parts) EncodePair(string query, string document, int most = int.MaxValue)
    {
        if (_pairs != null)
        {
            var ids = Told(query, document); if (ids.Count <= most) return (ids.ToArray(), new int[ids.Count]);
            int fits = 0, tooLong = document.Length;        // characters of the document
            while (tooLong - fits > 1) { int half = (fits + tooLong) / 2; if (Told(query, document[..Whole(document, half)]).Count <= most) fits = half; else tooLong = half; }
            ids = Told(query, document[..Whole(document, fits)]); return ids.Count <= most ? (ids.ToArray(), new int[ids.Count]) : throw new ArgumentException($"the query alone needs {ids.Count} tokens, and the model reads {most}", nameof(query));
        }
        int[] q = _words(query), d = _words(document); int room = most - _front.Length - _between.Length - _end.Length; if (room < 2) throw new ArgumentOutOfRangeException(nameof(most), $"{most} tokens have no room for two texts");
        if ((long)q.Length + d.Length > room)
        {
            int shorter = Math.Min(Math.Min(q.Length, d.Length), room / 2), longer = room - shorter;
            (q, d) = q.Length <= d.Length ? (q[..shorter], d[..longer]) : (q[..longer], d[..shorter]);
        }
        var all = _front.Concat(q).Concat(_between).Concat(d).Concat(_end).ToArray(); var parts = new int[all.Length]; Array.Fill(parts, 1, _front.Length + q.Length + _between.Length, d.Length + _end.Length);
        return (all, parts);
    }

    private static int Whole(string text, int at) => at > 0 && at < text.Length && char.IsLowSurrogate(text[at]) && char.IsHighSurrogate(text[at - 1]) ? at - 1 : at;

    // the file's text for a pair, {query} and {document} in their places: what the two say stays text, whatever it looks like
    private List<int> Told(string query, string document)
    {
        var o = new JinjaOut(); int plain = 0;
        for (int i = 0; i < _pairs!.Length;)
        {
            var (of, length) = string.CompareOrdinal(_pairs, i, "{query}", 0, 7) == 0 ? (query, 7) : string.CompareOrdinal(_pairs, i, "{document}", 0, 10) == 0 ? (document, 10) : ("", 0); if (length == 0) { i++; continue; }
            o.Add(JinjaText.Of(_pairs[plain..i], false)); o.Add(JinjaText.Of(of, true)); plain = i += length;
        }
        o.Add(JinjaText.Of(_pairs[plain..], false)); return ChatTemplates.EncodeOwn(_model, (SentencePieceTokenizer)Words, o.Text());
    }
}
