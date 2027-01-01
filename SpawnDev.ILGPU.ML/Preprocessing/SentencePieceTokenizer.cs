namespace SpawnDev.ILGPU.ML.Preprocessing;

/// <summary>
/// SentencePiece BPE tokenizer for LLaMA/Mistral/Gemma models (and byte-level BPE for GPT-2-style vocabs).
/// SentencePiece BPE (sentencepiece's bpe_model; with a list of merges Gemma 4's vocabulary): spaces become U+2581 (▁), the text is split into characters (user-defined pieces kept whole and never
/// merged), then the adjacent pair whose merged piece has the HIGHEST score (a normal or user-defined piece; the leftmost on ties) is merged, repeatedly,
/// until no pair forms a piece; a symbol left without a piece becomes byte pieces &lt;0xHH&gt; (byte fallback) or the unknown id.
/// MEASURED 2026-11-17 (SpawnGen, LTX-2's Gemma 3 prompt): the greedy longest match this replaced split "sways" as "▁sway" + "s" where SentencePiece
/// gives "▁s" + "ways"; this algorithm gives all 116 of ComfyUI's ids. Unigram models (T5, umT5) are <see cref="UnigramTokenizer"/>.
///
/// Compatible with GGUF metadata format:
///   tokenizer.ggml.model = "llama"
///   tokenizer.ggml.tokens = string[] (token strings)
///   tokenizer.ggml.scores = float[] (token scores/log-probabilities)
///   tokenizer.ggml.token_type = int[] (0=normal, 1=unknown, 2=control, 3=user, 4=unused, 5=byte)
/// </summary>
public class SentencePieceTokenizer : ITokenizer
{
    private readonly string[] _vocab;
    private readonly float[] _scores;
    private readonly int[] _tokenTypes;
    private readonly Dictionary<string, int> _tokenToId;
    private int _bosId;
    private int _eosId;
    private int _unkId;

    // token types, the GGUF / SentencePiece enum (llama.cpp's llama_token_type; sentencepiece_model.proto's Type)
    /// <summary>GGUF <c>tokenizer.ggml.token_type</c>: an ordinary piece.</summary>
    public const int TypeNormal = 1;
    /// <summary>GGUF token type: the unknown token.</summary>
    public const int TypeUnknown = 2;
    /// <summary>GGUF token type: a control token (BOS, EOS, turn markers): no text when decoded.</summary>
    public const int TypeControl = 3;
    /// <summary>GGUF token type: a user-defined special piece (qwen's &lt;think&gt;, gemma4's &lt;|tool_call&gt;): decoded as its text.</summary>
    public const int TypeUserDefined = 4;
    /// <summary>GGUF token type: an unused slot.</summary>
    public const int TypeUnused = 5;
    /// <summary>GGUF token type: a byte-fallback piece (&lt;0xHH&gt;).</summary>
    public const int TypeByte = 6;
    private readonly bool _byteLevelBpe;
    // Byte-level BPE merge ranks ("A B" → rank). Lower rank = higher priority. Null when the GGUF carries no
    // merges (then the byte-level path falls back to score-greedy longest-match). Real GPT-2/qwen/llama3/smollm
    // tokenization is rank-ordered BPE, NOT greedy — greedy diverges on multi-token words (e.g. "assistant"),
    // which malforms the prompt for sensitive small models. See the byte-level Encode path.
    private readonly Dictionary<(string, string), int>? _bpeRanks;
    private readonly BpePreTokenizer? _pre;   // set with _bpeRanks
    // Merges of a vocabulary that is not byte-level (Gemma 4: spaces as \u2581, no word split, its own list of merges). Its scores say nothing (-1000 for every piece), so the order is only here.
    private MergeReader? _merges;       // until _pairRanks is made
    private Dictionary<long, int>? _pairRanks;   // (left id << 32 | right id) -> rank, made from _merges with the first text, or before it (FromGGUFAsync)

    /// <summary>True for byte-level BPE vocabs (GGUF <c>tokenizer.ggml.model == "gpt2"</c>: qwen2/3, llama3,
    /// most modern models). Such vocabs encode raw bytes as printable unicode via GPT-2's bytes↔unicode map
    /// (space→Ġ, newline→Ċ, …) rather than SentencePiece's ▁ + &lt;0xHH&gt; scheme — decoding must reverse it.</summary>
    public bool ByteLevelBpe => _byteLevelBpe;

    /// <summary>
    /// SentencePiece "dummy prefix": prepend ▁ to every encoded string (GGUF <c>tokenizer.ggml.add_space_prefix</c>; true for llama-style
    /// vocabs, FALSE for gemma 2/3). Chat templates encode each segment separately, so a dummy prefix that the model does not use puts a
    /// stray space token before every "\n" after a turn marker. MEASURED on gemma-3-270m-it: three such tokens in a two-turn prompt, and
    /// the second answer ignored the question ("What is the capital of France?" -> "Hello! I'm happy to help..."; Ollama: "Paris").
    /// </summary>
    public bool AddSpacePrefix { get; set; } = true;

    /// <summary>
    /// The dummy prefix stands only at the start of a whole text that does not begin with a space itself, and not again behind every special token of a prompt (GGUF <c>tokenizer.ggml.metaspace.prepend_scheme</c> = "first"; Hugging Face's
    /// Metaspace has the same name for it). Until 2026-12-26 it was not read: Nanbeige 4.3 got a space behind each turn marker.
    /// </summary>
    public bool SpacePrefixAtStartOnly { get; set; }

    /// <summary>
    /// SentencePiece's NormalizerSpec.remove_extra_whitespaces: leading, trailing and repeated spaces are removed before encoding. False for GGUF vocabs
    /// (llama.cpp does not apply it); <see cref="FromSentencePieceModel"/> sets it from the model (Gemma 3: false).
    /// </summary>
    public bool RemoveExtraWhitespaces { get; set; }

    // GPT-2 byte-level maps (the standard bytes_to_unicode), built once. Forward: raw byte → vocab-string char
    // (for ENCODE); reverse: char → raw byte (for DECODE).
    private static readonly char[] Gpt2ByteToChar = new char[256];
    private static readonly Dictionary<char, byte> Gpt2CharToByte = BuildGpt2Tables();
    private static Dictionary<char, byte> BuildGpt2Tables()
    {
        var bs = new List<int>();
        for (int b = '!'; b <= '~'; b++) bs.Add(b);        // 33..126
        for (int b = 0xA1; b <= 0xAC; b++) bs.Add(b);      // 161..172
        for (int b = 0xAE; b <= 0xFF; b++) bs.Add(b);      // 174..255
        var cs = new List<int>(bs);
        int n = 0;
        for (int b = 0; b < 256; b++)
            if (!bs.Contains(b)) { bs.Add(b); cs.Add(256 + n); n++; }
        var map = new Dictionary<char, byte>(256);
        for (int i = 0; i < bs.Count; i++) { map[(char)cs[i]] = (byte)bs[i]; Gpt2ByteToChar[bs[i]] = (char)cs[i]; }
        return map;
    }

    /// <summary>Vocabulary size.</summary>
    public int VocabSize => _vocab.Length;

    /// <summary>BOS token ID.</summary>
    public int BosId => _bosId;

    /// <summary>EOS token ID.</summary>
    public int EosId => _eosId;

    /// <summary>Look up the exact vocab id of a token string (e.g. a control token like
    /// "&lt;|turn&gt;"). Returns false if the string is not a single vocab entry. Used by chat
    /// templates that must emit control tokens as SINGLE ids rather than rely on greedy
    /// sub-word matching of their literal text.</summary>
    public bool TryGetId(string token, out int id) => _tokenToId.TryGetValue(token, out id);

    /// <summary>
    /// Create a SentencePiece tokenizer from GGUF metadata arrays.
    /// </summary>
    /// <param name="preTokenizer">Byte-level BPE with <paramref name="merges"/>: the word split, by its GGUF name (<c>tokenizer.ggml.pre</c>: "qwen2",
    /// "llama-bpe", "qwen4", ...). Null = llama.cpp's "default". A name that is not implemented throws <see cref="NotSupportedException"/>.</param>
    /// <param name="merges">The pairs that may become one piece, "left right", the first ones first. Without them pieces are merged by score, as SentencePiece does it.</param>
    public SentencePieceTokenizer(string[] tokens, float[] scores, int[]? tokenTypes = null, bool byteLevelBpe = false,
        string[]? merges = null, string? preTokenizer = null) : this(tokens, scores, tokenTypes, byteLevelBpe, merges == null ? null : new MergeReader(merges, null), preTokenizer, null) { }

    private SentencePieceTokenizer(string[] tokens, float[] scores, int[]? tokenTypes, bool byteLevelBpe, MergeReader? merges, string? preTokenizer, Tables? made)
    {
        _vocab = tokens;
        _scores = scores;
        _byteLevelBpe = byteLevelBpe;
        // Build the BPE merge-rank table for the byte-level path. Each merge is "A B" (the two symbol strings to
        // join), listed in priority order — index = rank.
        if (byteLevelBpe && merges is { Length: > 0 })
        {
            _pre = BpePreTokenizer.For(preTokenizer);
            _bpeRanks = made?.BpeRanks ?? new(merges.Length);
            if (made == null) Tables.AddBpeRanks(_bpeRanks, merges, 0, merges.Length);
        }
        else if (!byteLevelBpe && made == null && merges is { Length: > 0 }) _merges = merges;
        _tokenTypes = tokenTypes ?? new int[tokens.Length];
        _tokenToId = made?.Ids ?? new(tokens.Length);
        if (made == null) Tables.AddIds(_tokenToId, tokens, 0, tokens.Length);
        _pairRanks = made?.PairRanks;

        // Find special token IDs by type and content (FromGGUF then takes the GGUF's own bos / eos / unknown ids). Until 2026-11-02 this read
        // type 2 as control and type 1 as unknown (the enum is 1 normal, 2 unknown, 3 control): no control token was found, the unknown id was the
        // last ordinary piece, and BOS / EOS fell back to ids 1 / 2, which are '"' and '#' in llama 3's and qwen's vocabularies (GgufGenerator
        // stopped at a '#') and <eos> / <bos> swapped in gemma's.
        _bosId = -1; _eosId = -1; _unkId = -1;
        for (int i = 0; i < _tokenTypes.Length; i++)
        {
            if (_tokenTypes[i] == TypeControl)
            {
                var t = tokens[i];
                if (t is "<s>" or "<bos>" or "<|begin_of_text|>") _bosId = i;
                else if (t is "</s>" or "<eos>" or "<|end_of_text|>") _eosId = i;
            }
            if (_tokenTypes[i] == TypeUnknown) _unkId = i;
        }
        // Fallback: common positions
        if (_bosId < 0 && _tokenToId.TryGetValue("<s>", out int bid)) _bosId = bid;
        if (_eosId < 0 && _tokenToId.TryGetValue("</s>", out int eid)) _eosId = eid;
        if (_unkId < 0 && _tokenToId.TryGetValue("<unk>", out int uid)) _unkId = uid;
        if (_bosId < 0) _bosId = 1; // llama default
        if (_eosId < 0) _eosId = 2; // llama default
    }

    /// <summary>
    /// Encode text to token IDs using greedy longest-match with score-based BPE.
    /// </summary>
    public int[] Encode(string text) => Encode(text, false);

    /// <summary>
    /// The tokens of a text that goes on behind other tokens, such as an answer that broke off and is to be continued: the text as it is, without the space that <see cref="Encode(string)"/> puts in front of it for many vocabularies
    /// (<see cref="AddSpacePrefix"/>). A model may have written the same text in other tokens than these, so keep its own where you can.
    /// </summary>
    public int[] EncodeContinuation(string text)
        => string.IsNullOrEmpty(text) ? Array.Empty<int>() : _byteLevelBpe ? Encode(text) : EncodeSentencePieceBpe(text.Replace(" ", "\u2581"));

    /// <summary>As <see cref="Encode(string)"/>, for a piece of a prompt: <paramref name="behindAToken"/> says that tokens stand before it, so that it is not the start of the text (<see cref="SpacePrefixAtStartOnly"/>).</summary>
    internal int[] Encode(string text, bool behindAToken)
    {
        var result = new List<int>();

        // SentencePiece treats the input as a single string with ▁ replacing spaces
        // The leading space is significant: "Hello world" → "▁Hello▁world"
        string normalized;
        if (_byteLevelBpe)
        {
            // Rank-ordered BPE inside the pre-tokenizer's words: what GPT-2 / qwen / llama3 / smollm were trained with.
            if (_bpeRanks != null)
            {
                EncodeByteLevelBpe(text, result);
                return result.ToArray();
            }
            // No merges in the file: map each UTF-8 byte to its GPT-2 char and match the vocab greedily (below; space=\u0120, newline=\u010a, ...).
            normalized = ToByteChars(text);
        }
        else
        {
            if (RemoveExtraWhitespaces) text = string.Join(' ', text.Split(' ', StringSplitOptions.RemoveEmptyEntries));
            normalized = text.Replace(" ", "\u2581");
            if (AddSpacePrefix && !(SpacePrefixAtStartOnly && (behindAToken || normalized.StartsWith('\u2581')))) normalized = "\u2581" + normalized;
            return EncodeSentencePieceBpe(normalized);
        }

        // Greedy forward tokenization with longest match
        int pos = 0;
        while (pos < normalized.Length)
        {
            int bestLen = 0;
            int bestId = _unkId;
            float bestScore = float.NegativeInfinity;

            // Try all possible lengths from current position, find best (longest, then highest score)
            for (int len = 1; len <= normalized.Length - pos && len <= 64; len++)
            {
                string candidate = normalized.Substring(pos, len);
                if (_tokenToId.TryGetValue(candidate, out int id))
                {
                    float score = id < _scores.Length ? _scores[id] : 0f;
                    // Prefer longer matches; for same length, prefer higher score
                    if (len > bestLen || (len == bestLen && score > bestScore))
                    {
                        bestLen = len;
                        bestId = id;
                        bestScore = score;
                    }
                }
            }

            if (bestLen > 0)
            {
                result.Add(bestId);
                pos += bestLen;
            }
            else
            {
                // Byte fallback: encode as <0xHH> tokens
                byte[] bytes = System.Text.Encoding.UTF8.GetBytes(normalized.Substring(pos, 1));
                foreach (byte b in bytes)
                {
                    string byteToken = $"<0x{b:X2}>";
                    if (_tokenToId.TryGetValue(byteToken, out int byteId))
                        result.Add(byteId);
                    else if (_unkId >= 0)
                        result.Add(_unkId);
                }
                pos++;
            }
        }

        return result.ToArray();
    }

    private Dictionary<char, (string Text, int Id)[]>? _userDefined;  // user-defined pieces by first char, longest first (kept whole, never merged)

    private bool Mergeable(int id)
    {
        int t = id < _tokenTypes.Length ? _tokenTypes[id] : 0;
        return t is 0 or TypeNormal or TypeUserDefined;                // sentencepiece: pieces_ holds normal / user-defined / unused, and BPE skips unused
    }

    /// <summary>SentencePiece BPE on the escaped text (see the class summary): priority queue of adjacent pairs by (score desc, left asc), linked symbols.</summary>
    private int[] EncodeSentencePieceBpe(string s)
    {
        if (s.Length == 0) return Array.Empty<int>();
        var vocabulary = _tokenToId.GetAlternateLookup<ReadOnlySpan<char>>(); var ranks = PairRanks();
        var start = new List<int>(s.Length); var len = new List<int>(s.Length); var frozen = new List<bool>(s.Length); var ids = new List<int>(s.Length);     // ids: of a user-defined piece, and with merges of every symbol (-1: none)
        for (int pos = 0; pos < s.Length;)
        {
            if (UserDefinedAt(s, pos) is { } own) { start.Add(pos); len.Add(own.Text.Length); frozen.Add(true); ids.Add(own.Id); pos += own.Text.Length; continue; }
            int cl = char.IsHighSurrogate(s[pos]) && pos + 1 < s.Length && char.IsLowSurrogate(s[pos + 1]) ? 2 : 1;
            start.Add(pos); len.Add(cl); frozen.Add(false); ids.Add(ranks != null && vocabulary.TryGetValue(s.AsSpan(pos, cl), out int single) ? single : -1); pos += cl;
        }
        int n = start.Count;
        var prev = new int[n]; var next = new int[n];
        for (int i = 0; i < n; i++) { prev[i] = i - 1; next[i] = i + 1 < n ? i + 1 : -1; }
        var queue = new PriorityQueue<(int L, int R, int Size), (float Score, int L)>(Comparer<(float Score, int L)>.Create((a, b) => a.Score != b.Score ? b.Score.CompareTo(a.Score) : a.L.CompareTo(b.L)));
        void TryAdd(int l, int r)
        {
            if (l < 0 || r < 0 || frozen[l] || frozen[r]) return;
            int size = len[l] + len[r];
            if (ranks != null) { if (ids[l] >= 0 && ids[r] >= 0 && ranks.TryGetValue(Pair(ids[l], ids[r]), out int rank)) queue.Enqueue((l, r, size), (-rank, l)); return; }
            if (vocabulary.TryGetValue(s.AsSpan(start[l], size), out int id) && Mergeable(id))
                queue.Enqueue((l, r, size), (id < _scores.Length ? _scores[id] : 0f, l));
        }
        for (int i = 0; i + 1 < n; i++) TryAdd(i, i + 1);
        while (queue.TryDequeue(out var top, out _))
        {
            var (l, r, size) = top;
            if (len[l] == 0 || len[r] == 0 || next[l] != r || len[l] + len[r] != size) continue;   // stale: a neighbour changed since it was queued
            len[l] = size; len[r] = 0; if (ranks != null) ids[l] = vocabulary.TryGetValue(s.AsSpan(start[l], size), out int merged) ? merged : -1;
            next[l] = next[r]; if (next[r] >= 0) prev[next[r]] = l;
            TryAdd(prev[l], l); TryAdd(l, next[l]);
        }
        var result = new List<int>(n);
        for (int i = 0; i >= 0; i = next[i])
        {
            if (frozen[i]) { result.Add(ids[i]); continue; }
            string piece = s.Substring(start[i], len[i]);
            if (_tokenToId.TryGetValue(piece, out int id) && (id >= _tokenTypes.Length || _tokenTypes[id] != TypeUnused)) { result.Add(id); continue; }
            foreach (byte b in System.Text.Encoding.UTF8.GetBytes(piece))
            {
                if (_tokenToId.TryGetValue($"<0x{b:X2}>", out int byteId)) result.Add(byteId);
                else if (_unkId >= 0) result.Add(_unkId);
            }
        }
        return result.ToArray();
    }

    private static long Pair(int left, int right) => (long)left << 32 | (uint)right;

    /// <summary>The merges by the ids of their two parts: Gemma 4 has 514,906 of them, and as pairs of strings they would take several times the memory. Null: this vocabulary merges by score.</summary>
    private Dictionary<long, int>? PairRanks()
    {
        if (_pairRanks != null || _merges is not { } merges) return _pairRanks;
        lock (merges)
        {
            if (_pairRanks != null) return _pairRanks;
            var ranks = new Dictionary<long, int>(merges.Length); merges.Rewind(); Tables.AddPairRanks(ranks, _tokenToId, merges, 0, merges.Length);
            _pairRanks = ranks; _merges = null; return ranks;
        }
    }

    /// <summary>The merges of a vocabulary one after another, out of strings or straight out of a file's header.</summary>
    private sealed class MergeReader(string[]? texts, GGUF.GGUFStringList? raw)
    {
        private int _next, _at; private char[] _text = new char[64];
        public int Length => texts?.Length ?? raw!.Count;
        public void Rewind() => _next = _at = 0;
        /// <summary>The next one, valid until the one after it.</summary>
        public ReadOnlySpan<char> Next()
        {
            if (texts != null) return texts[_next++];
            var bytes = raw!.Next(ref _at); if (_text.Length < bytes.Length) _text = new char[bytes.Length * 2];
            return _text.AsSpan(0, System.Text.Encoding.UTF8.GetChars(bytes, _text));
        }
    }

    /// <summary>What a tokenizer looks up in, filled a part at a time: 777,050 entries for Gemma 4, which hold up a page that makes them in one go.</summary>
    private sealed class Tables
    {
        /// <summary>How long the thread worked on the last ones that were made in parts (diagnostic).</summary>
        public static double LastWorkMs;
        public Dictionary<string, int>? Ids; public Dictionary<(string, string), int>? BpeRanks; public Dictionary<long, int>? PairRanks;

        public static void AddIds(Dictionary<string, int> ids, string[] tokens, int from, int to) { for (int i = from; i < to; i++) ids[tokens[i]] = i; }

        public static void AddBpeRanks(Dictionary<(string, string), int> ranks, MergeReader merges, int from, int to)
        {
            for (int i = from; i < to; i++)
            {
                var merge = merges.Next(); int sp = merge.IndexOf(' ');
                if (sp <= 0 || sp >= merge.Length - 1) continue;
                ranks.TryAdd((merge[..sp].ToString(), merge[(sp + 1)..].ToString()), i);
            }
        }

        public static void AddPairRanks(Dictionary<long, int> ranks, Dictionary<string, int> ids, MergeReader merges, int from, int to)
        {
            var vocabulary = ids.GetAlternateLookup<ReadOnlySpan<char>>();
            for (int i = from; i < to; i++)
            {
                var merge = merges.Next(); int gap = merge.IndexOf(' ');
                if (gap > 0 && gap < merge.Length - 1 && vocabulary.TryGetValue(merge[..gap], out int left) && vocabulary.TryGetValue(merge[(gap + 1)..], out int right)) ranks.TryAdd(Pair(left, right), i);
            }
        }

        /// <summary>All of them, giving the thread back every few milliseconds: a page has only one, and reads its weights with it.</summary>
        public static async Task<Tables> InPartsAsync(string[] tokens, MergeReader? merges, bool byteLevelBpe, CancellationToken ct)
        {
            var made = new Tables { Ids = new(tokens.Length) }; long since = System.Diagnostics.Stopwatch.GetTimestamp(); double worked = 0;
            async Task Parts(int length, Action<int, int> add)
            {
                const int Part = 1024;
                for (int i = 0; i < length; i += Part)
                {
                    add(i, Math.Min(length, i + Part));
                    double now = System.Diagnostics.Stopwatch.GetElapsedTime(since).TotalMilliseconds; if (now < 8) continue;
                    worked += now;
                    await Task.Yield(); ct.ThrowIfCancellationRequested(); since = System.Diagnostics.Stopwatch.GetTimestamp();
                }
            }
            await Parts(tokens.Length, (from, to) => AddIds(made.Ids, tokens, from, to)).ConfigureAwait(false);
            if (merges is { Length: > 0 } && byteLevelBpe) { made.BpeRanks = new(merges.Length); await Parts(merges.Length, (from, to) => AddBpeRanks(made.BpeRanks, merges, from, to)).ConfigureAwait(false); }
            else if (merges is { Length: > 0 }) { made.PairRanks = new(merges.Length); await Parts(merges.Length, (from, to) => AddPairRanks(made.PairRanks, made.Ids, merges, from, to)).ConfigureAwait(false); }
            LastWorkMs = worked + System.Diagnostics.Stopwatch.GetElapsedTime(since).TotalMilliseconds; return made;
        }
    }

    /// <summary>
    /// Read a SentencePiece BPE model file (<c>tokenizer.model</c>, a serialized <c>ModelProto</c>; ComfyUI's Gemma text-encoder files carry one as the U8 tensor
    /// <c>spiece_model</c>): pieces, scores and types, the special ids (trainer_spec unk / bos / eos), and the normalizer's add_dummy_prefix and
    /// remove_extra_whitespaces (defaults true, as in the proto). Unigram models are <see cref="UnigramTokenizer.FromSentencePieceModel"/>; a normalizer other than
    /// "identity" with a character map is refused (its rules are not applied here).
    /// </summary>
    public static SentencePieceTokenizer FromSentencePieceModel(ReadOnlySpan<byte> model)
    {
        var tokens = new List<string>(); var scores = new List<float>(); var types = new List<int>();
        int modelType = 1, unk = -1, bos = -1, eos = -1; bool dummyPrefix = true, removeExtra = true; string normName = ""; int charsmap = 0;
        int p = 0;
        while (p < model.Length)
        {
            ulong key = SpVarint(model, ref p); int field = (int)(key >> 3), wire = (int)(key & 7);
            if (wire != 2) { SpSkip(model, ref p, wire); continue; }
            var msg = SpBytes(model, ref p);
            int q = 0;
            if (field == 1)
            {
                string piece = ""; float score = 0f; int type = TypeNormal;
                while (q < msg.Length)
                {
                    ulong k = SpVarint(msg, ref q); int f = (int)(k >> 3), w = (int)(k & 7);
                    if (f == 1 && w == 2) piece = System.Text.Encoding.UTF8.GetString(SpBytes(msg, ref q));
                    else if (f == 2 && w == 5) { score = BitConverter.ToSingle(msg.Slice(q, 4)); q += 4; }
                    else if (f == 3 && w == 0) type = (int)SpVarint(msg, ref q);
                    else SpSkip(msg, ref q, w);
                }
                tokens.Add(piece); scores.Add(score); types.Add(type);
            }
            else if (field == 2)
            {
                while (q < msg.Length)
                {
                    ulong k = SpVarint(msg, ref q); int f = (int)(k >> 3), w = (int)(k & 7);
                    if (w == 0 && f is 3 or 40 or 41 or 42)
                    {
                        int v = (int)SpVarint(msg, ref q);
                        if (f == 3) modelType = v; else if (f == 40) unk = v; else if (f == 41) bos = v; else eos = v;
                    }
                    else SpSkip(msg, ref q, w);
                }
            }
            else if (field == 3)
            {
                while (q < msg.Length)
                {
                    ulong k = SpVarint(msg, ref q); int f = (int)(k >> 3), w = (int)(k & 7);
                    if (f == 1 && w == 2) normName = System.Text.Encoding.UTF8.GetString(SpBytes(msg, ref q));
                    else if (f == 2 && w == 2) charsmap = SpBytes(msg, ref q).Length;
                    else if (f == 3 && w == 0) dummyPrefix = SpVarint(msg, ref q) != 0;
                    else if (f == 4 && w == 0) removeExtra = SpVarint(msg, ref q) != 0;
                    else SpSkip(msg, ref q, w);
                }
            }
        }
        if (tokens.Count == 0) throw new InvalidDataException("SentencePiece model: no pieces");
        if (modelType != 2) throw new NotSupportedException($"SentencePiece model type {modelType} (1 = Unigram: use UnigramTokenizer.FromSentencePieceModel); this tokenizer is BPE (2)");
        if (charsmap > 0 && normName != "identity") throw new NotSupportedException($"SentencePiece normalizer '{normName}' with a character map: its rules are not applied here");
        var tok = new SentencePieceTokenizer(tokens.ToArray(), scores.ToArray(), types.ToArray()) { AddSpacePrefix = dummyPrefix, RemoveExtraWhitespaces = removeExtra };
        if (unk >= 0) tok._unkId = unk;
        if (bos >= 0) tok._bosId = bos;
        if (eos >= 0) tok._eosId = eos;
        return tok;
    }

    private static ulong SpVarint(ReadOnlySpan<byte> b, ref int p)
    {
        ulong r = 0; int sh = 0;
        while (true)
        {
            if (p >= b.Length || sh > 63) throw new InvalidDataException("SentencePiece model: a truncated varint");
            byte x = b[p++]; r |= (ulong)(x & 0x7F) << sh; sh += 7;
            if (x < 0x80) return r;
        }
    }
    private static ReadOnlySpan<byte> SpBytes(ReadOnlySpan<byte> b, ref int p)
    {
        ulong n = SpVarint(b, ref p);
        if (n > (ulong)(b.Length - p)) throw new InvalidDataException("SentencePiece model: a field runs past the end");
        var o = b.Slice(p, (int)n); p += (int)n; return o;
    }
    private static void SpSkip(ReadOnlySpan<byte> b, ref int p, int wire)
    {
        switch (wire)
        {
            case 0: SpVarint(b, ref p); break;
            case 1: p += 8; break;
            case 2: SpBytes(b, ref p); break;
            case 5: p += 4; break;
            default: throw new InvalidDataException($"SentencePiece model: wire type {wire}");
        }
        if (p > b.Length) throw new InvalidDataException("SentencePiece model: a field runs past the end");
    }

    /// <summary>
    /// Byte-level BPE encode (GPT-2 / qwen / llama3 / smollm): user-defined pieces first, then the words of the model's pre-tokenizer
    /// (<see cref="BpePreTokenizer"/>), each merged on its own (<see cref="MergeWord"/>): start from single-character symbols, then repeatedly merge the adjacent pair with the LOWEST merge rank
    /// (highest training priority) until no ranked pair remains — the canonical GPT-2 <c>bpe()</c> algorithm.
    /// This matches how the model was trained, unlike score-greedy longest-match which diverges on multi-token
    /// words (e.g. "assistant" → "assis"+"tan"+"t") and malforms the prompt for sensitive models. Special/control
    /// tokens are emitted by the chat-template layer as ids (not through here), so they need no special handling.
    /// </summary>
    private void EncodeByteLevelBpe(string text, List<int> result)
    {
        // User-defined pieces (<think>, <tool_call>) are single tokens wherever they occur in text; control tokens (<|im_start|>) are not:
        // message text must never become a turn marker (llama.cpp's tokenize with parse_special = false).
        int from = 0;
        for (int pos = 0; pos < text.Length;)
        {
            if (UserDefinedAt(text, pos) is not { } piece) { pos++; continue; }
            EncodeWords(text[from..pos], result);
            result.Add(piece.Id);
            pos += piece.Text.Length; from = pos;
        }
        EncodeWords(from == 0 ? text : text[from..], result);
    }

    private void EncodeWords(string text, List<int> result)
    {
        if (text.Length == 0) return;
        text = _pre!.Prepare(text);
        foreach (var (start, length) in _pre.Split(text))
        {
            string word = ToByteChars(text.AsSpan(start, length));
            if (_pre.WholeWords && _tokenToId.TryGetValue(word, out int whole)) result.Add(whole);
            else MergeWord(word, result);
        }
    }

    private static string ToByteChars(ReadOnlySpan<char> text)
    {
        var raw = new byte[System.Text.Encoding.UTF8.GetByteCount(text)];
        System.Text.Encoding.UTF8.GetBytes(text, raw);
        return string.Create(raw.Length, raw, (chars, bytes) => { for (int i = 0; i < chars.Length; i++) chars[i] = Gpt2ByteToChar[bytes[i]]; });
    }

    /// <summary>
    /// The user-defined piece that begins here, or null. The text of a SentencePiece vocabulary already has \u2581 for its spaces, and a GGUF file writes the spaces of user-defined pieces as spaces (Gemma 3: runs of 2 to 31 of them):
    /// until 2026-12-25 those were never found, and "Hello  world" became Hello, \u2581, \u2581world.
    /// </summary>
    private (string Text, int Id)? UserDefinedAt(string s, int pos)
    {
        _userDefined ??= Enumerable.Range(0, _vocab.Length).Where(i => i < _tokenTypes.Length && _tokenTypes[i] == TypeUserDefined && _vocab[i].Length > 0)
            .Select(i => (Text: _byteLevelBpe ? _vocab[i] : _vocab[i].Replace(' ', '\u2581'), Id: i)).GroupBy(v => v.Text[0]).ToDictionary(g => g.Key, g => g.OrderByDescending(v => v.Text.Length).ToArray());
        if (_userDefined.TryGetValue(s[pos], out var candidates))
            foreach (var u in candidates)
                if (u.Text.Length <= s.Length - pos && string.CompareOrdinal(s, pos, u.Text, 0, u.Text.Length) == 0) return u;
        return null;
    }

    /// <summary>The user-defined piece that begins here in a text as it is written, with <paramref name="control"/> also the control or unknown token; the longest one, or null.</summary>
    internal (string Text, int Id)? SpecialAt(string s, int pos, bool control)
    {
        _special ??= Enumerable.Range(0, _vocab.Length).Where(i => i < _tokenTypes.Length && (_tokenTypes[i] is TypeUserDefined or TypeControl or TypeUnknown) && _vocab[i].Length > 0)
            .Select(i => (Text: _byteLevelBpe ? _vocab[i] : _vocab[i].Replace('\u2581', ' '), Id: i, Control: _tokenTypes[i] != TypeUserDefined)).GroupBy(v => v.Text[0]).ToDictionary(g => g.Key, g => g.OrderByDescending(v => v.Text.Length).ToArray());
        if (_special.TryGetValue(s[pos], out var candidates))
            foreach (var u in candidates)
                if ((control || !u.Control) && u.Text.Length <= s.Length - pos && string.CompareOrdinal(s, pos, u.Text, 0, u.Text.Length) == 0) return (u.Text, u.Id);
        return null;
    }
    private Dictionary<char, (string Text, int Id, bool Control)[]>? _special;

    /// <summary>A token as the vocabulary writes it.</summary>
    internal string PieceOf(int id) => _vocab[id];

    private void MergeWord(string normalized, List<int> result)
    {
        var word = new List<string>(normalized.Length);
        foreach (var ch in normalized) word.Add(ch.ToString());

        while (word.Count > 1)
        {
            // Lowest-rank adjacent pair across the current symbol list.
            int bestRank = int.MaxValue;
            string? bf = null, bs = null;
            for (int i = 0; i < word.Count - 1; i++)
                if (_bpeRanks!.TryGetValue((word[i], word[i + 1]), out int r) && r < bestRank)
                { bestRank = r; bf = word[i]; bs = word[i + 1]; }
            if (bf == null) break;

            // Merge every non-overlapping occurrence of that pair, then re-scan (canonical GPT-2 bpe).
            var merged = new List<string>(word.Count);
            int k = 0;
            while (k < word.Count)
            {
                if (k < word.Count - 1 && word[k] == bf && word[k + 1] == bs) { merged.Add(bf + bs); k += 2; }
                else { merged.Add(word[k]); k++; }
            }
            word = merged;
        }

        foreach (var sym in word)
        {
            if (_tokenToId.TryGetValue(sym, out int id)) result.Add(id);
            else foreach (var ch in sym) // unmergeable leftover → emit its single byte-char token(s)
                {
                    if (_tokenToId.TryGetValue(ch.ToString(), out int cid)) result.Add(cid);
                    else if (_unkId >= 0) result.Add(_unkId);
                }
        }
    }

    /// <summary>
    /// Decode token IDs back to text: each token's bytes (<see cref="TokenToBytes"/>) concatenated and read as UTF-8. A SentencePiece vocab drops
    /// the leading space of its word-start marker; a byte-level BPE vocab keeps the text exactly.
    /// Until 2026-11-02 this appended the vocab strings as they are: a byte-level BPE vocab (llama 3, qwen, smollm) came back in GPT-2's byte
    /// alphabet ("TheĠthreeĠprimary...Ċ") and a byte-fallback run (<c>&lt;0xHH&gt;</c>) came back as one char per byte, not as its UTF-8 glyph.
    /// </summary>
    public string Decode(int[] tokenIds) => Decode(tokenIds, continuation: false);

    /// <summary>
    /// <see cref="Decode(int[])"/>; <paramref name="continuation"/>: the ids CONTINUE text already shown (a resumed reply, a second chunk), so the first
    /// word-start marker's space is kept: it is the space between the earlier text and this one (a SentencePiece vocab only; byte-level BPE is exact either way).
    /// </summary>
    public string Decode(int[] tokenIds, bool continuation)
    {
        var bytes = new List<byte>();
        foreach (int id in tokenIds) bytes.AddRange(TokenToBytes(id));
        string result = System.Text.Encoding.UTF8.GetString(bytes.ToArray());
        if (!continuation && MarksTheStart && result.StartsWith(' ')) result = result[1..];
        return result;
    }

    /// <summary>
    /// Encoding put a space marker before the text, or took the text's own leading spaces away: then the first space of decoded text is not the text's. Gemma does neither (add_space_prefix false), and there it stays: until 2026-12-25
    /// "  indented" came back with one space less.
    /// </summary>
    internal bool MarksTheStart => !_byteLevelBpe && (AddSpacePrefix || RemoveExtraWhitespaces);

    /// <summary>
    /// Whether a token is a control token without text (the end of a turn, who speaks). The marks inside a reply that its reader needs are not hidden, though some vocabularies have them as control tokens (Qwen4, gpt-oss, Mistral, LFM2.5): without
    /// them the reasoning would run into the answer, and a tool call could not be found (llama.cpp's server keeps them visible too: its chat formats' preserved_tokens). <see cref="ChatReplyReader"/> takes them out.
    /// </summary>
    internal bool HidesInReplies(int id) => id < 0 || id >= _vocab.Length || id < _tokenTypes.Length && _tokenTypes[id] == TypeControl && !ChatReplyReader.Shown.Contains(_vocab[id]);

    /// <summary>Whether a token is one of the marks that split a reply into reasoning, answer and tool calls (<see cref="ChatReplyReader"/>). The same text in several ordinary tokens is read as a mark as well.</summary>
    public bool IsReplyMark(int id) => id >= 0 && id < _vocab.Length && ChatReplyReader.Shown.Contains(_vocab[id]);

    /// <summary>
    /// The raw bytes a single token contributes to the decoded output stream \u2014 the building block for
    /// incremental/streaming detokenization. Control tokens (type 2) and out-of-range ids contribute
    /// nothing. Byte-fallback tokens (&lt;0xHH&gt;) contribute their single raw byte. Normal pieces
    /// contribute the UTF-8 bytes of the piece with the SentencePiece word-start marker U+2581 (\u2581)
    /// mapped to a space. Concatenating this over a token run and decoding the result as UTF-8 is the
    /// correct, multi-byte-safe detokenization (unlike <see cref="Decode"/>'s per-byte char append).
    /// </summary>
    public byte[] TokenToBytes(int id)
    {
        if (id < 0 || id >= _vocab.Length) return Array.Empty<byte>();
        int tokenType = id < _tokenTypes.Length ? _tokenTypes[id] : 0;
        // control token (BOS/EOS/turn markers): no text, as llama.cpp renders it, except the marks that split a reply into its parts
        if (tokenType == TypeControl) return HidesInReplies(id) ? Array.Empty<byte>() : System.Text.Encoding.UTF8.GetBytes(_vocab[id]);
        // a user-defined piece of a byte-level vocabulary is written as it is, not in the byte alphabet (as llama.cpp has it): runs of spaces, tags with letters outside of it
        if (_byteLevelBpe && tokenType == TypeUserDefined) return System.Text.Encoding.UTF8.GetBytes(_vocab[id]);

        string token = _vocab[id];

        if (_byteLevelBpe)
        {
            // Byte-level BPE: each char of the vocab string maps back to ONE raw byte via the GPT-2 table
            // (\u0120\u21920x20, \u010a\u21920x0A, \u2026). Accumulating these and decoding as UTF-8 (the streaming decoder) yields
            // the correct text, incl. multi-byte glyphs encoded as a run of mapped bytes.
            var bytes = new byte[token.Length];
            int k = 0;
            foreach (char c in token)
                if (Gpt2CharToByte.TryGetValue(c, out var bb)) bytes[k++] = bb;
            return k == bytes.Length ? bytes : bytes[..k];
        }

        // Byte-fallback token <0xHH> \u2192 the single raw byte (same detection as Decode).
        if (token.Length == 6 && token.StartsWith("<0x") && token.EndsWith(">")
            && byte.TryParse(token.AsSpan(3, 2), System.Globalization.NumberStyles.HexNumber, null, out byte b))
            return new[] { b };

        // Normal SentencePiece piece: UTF-8 bytes with \u2581 \u2192 space.
        return System.Text.Encoding.UTF8.GetBytes(token.Replace('\u2581', ' '));
    }

    /// <summary>
    /// Create a stateful, UTF-8-safe streaming detokenizer. Feed generated token ids one at a time via
    /// <see cref="SentencePieceStreamingDecoder.Push"/>; it returns the incremental text delta, holding
    /// back an incomplete trailing multi-byte UTF-8 sequence until the bytes completing it arrive.
    /// </summary>
    public SentencePieceStreamingDecoder CreateStreamingDecoder() => new SentencePieceStreamingDecoder(this, continuation: false);

    /// <summary>
    /// <see cref="CreateStreamingDecoder()"/>; <paramref name="continuation"/>: the stream CONTINUES text already shown (SpawnDev.Hive resuming a partial
    /// reply on another peer), so the first token's leading space is kept: on a SentencePiece vocab a fresh reply drops it, a continuation needs it
    /// (it separates the resumed text from the partial). Byte-level BPE vocabs (llama 3, qwen, smollm) are exact either way.
    /// </summary>
    public SentencePieceStreamingDecoder CreateStreamingDecoder(bool continuation) => new SentencePieceStreamingDecoder(this, continuation);

    /// <summary>Why <see cref="FromGGUF"/> cannot read a file's tokenizer, or null when it can. Until 2026-12-25 every sort that was not GPT-2's was read as SentencePiece's.</summary>
    internal static string? Refused(GGUF.GGUFModel model)
    {
        string? sort = model.GetMetadataString("tokenizer.ggml.model"), split = model.GetMetadataString("tokenizer.ggml.pre");
        if (sort is not (null or "" or "llama" or "gpt2" or "gemma4")) return $"its tokenizer is of the sort '{sort}', which is not built";
        if (model.GetMetadataStringArray("tokenizer.ggml.tokens") is not { Length: > 0 }) return "the file has no vocabulary";
        return sort == "gpt2" && !BpePreTokenizer.Knows(split) ? $"its tokenizer splits text in the way '{split}', which is not built" : null;
    }

    /// <summary>
    /// Create from GGUF model metadata. Null for a file without a vocabulary.
    /// </summary>
    /// <exception cref="NotSupportedException">The file has a tokenizer of a sort that is not built here (BERT's word pieces, T5's unigrams, RWKV's).</exception>
    public static SentencePieceTokenizer? FromGGUF(GGUF.GGUFModel model) => FromGGUF(model, null);

    /// <summary>As <see cref="FromGGUF(GGUF.GGUFModel)"/>, beside other work: on another thread, or in a page a few milliseconds at a time. The tables for the first text are ready then, too. What the file cannot give is said at once, not
    /// by the task.</summary>
    /// <exception cref="InvalidOperationException">The file has no vocabulary.</exception>
    /// <exception cref="NotSupportedException">As <see cref="FromGGUF(GGUF.GGUFModel)"/>.</exception>
    internal static Task<SentencePieceTokenizer> FromGGUFAsync(GGUF.GGUFModel model, CancellationToken ct = default)
    {
        var tokens = Require(model);
        async Task<SentencePieceTokenizer> InPartsAsync() => FromGGUF(model, await Tables.InPartsAsync(tokens, MergesOf(model), ByteLevel(model), ct).ConfigureAwait(false))!;
        var made = OperatingSystem.IsBrowser() ? InPartsAsync() : Task.Run(() => { var tok = FromGGUF(model, null)!; tok.PairRanks(); return tok; }, ct);
        _ = made.ContinueWith(static t => _ = t.Exception, CancellationToken.None, TaskContinuationOptions.OnlyOnFaulted, TaskScheduler.Default);      // a load that fails elsewhere never asks for it
        return made;
    }

    /// <summary>The vocabulary, or the exception that <see cref="FromGGUFAsync"/> describes.</summary>
    internal static string[] Require(GGUF.GGUFModel model)
    {
        if (model.GetMetadataStringArray("tokenizer.ggml.tokens") is not { Length: > 0 } tokens) throw new InvalidOperationException("GGUF model has no SentencePiece tokenizer metadata.");
        return Refused(model) is { } why ? throw new NotSupportedException($"{model.Name}: {why}. Read as another sort, a text would get wrong tokens") : tokens;
    }

    /// <summary>What making the last tables in parts took of the thread, ms (diagnostic).</summary>
    internal static double LastTablesMs => Tables.LastWorkMs;

    private static bool ByteLevel(GGUF.GGUFModel model) => model.GetMetadataString("tokenizer.ggml.model") == "gpt2";
    private static MergeReader? MergesOf(GGUF.GGUFModel model) => !ByteLevel(model) && model.GetMetadataString("tokenizer.ggml.model") != "gemma4" ? null
        : model.Metadata.GetValueOrDefault("tokenizer.ggml.merges") switch { string[] texts => new(texts, null), GGUF.GGUFStringList list => new(null, list), _ => null };

    private static SentencePieceTokenizer? FromGGUF(GGUF.GGUFModel model, Tables? made)
    {
        var tokens = model.GetMetadataStringArray("tokenizer.ggml.tokens");
        if (tokens == null || tokens.Length == 0) return null;
        if (Refused(model) is { } why) throw new NotSupportedException($"{model.Name}: {why}. Read as another sort, a text would get wrong tokens");

        var scores = model.GetMetadataFloatArray("tokenizer.ggml.scores") ?? new float[tokens.Length];

        // Token types stored as object[] of ints in GGUF metadata
        int[]? tokenTypes = null;
        if (model.Metadata.TryGetValue("tokenizer.ggml.token_type", out var ttObj))
        {
            if (ttObj is int[] iarr) tokenTypes = iarr;
            else if (ttObj is object[] oarr) tokenTypes = oarr.Select(o => Convert.ToInt32(o)).ToArray();
        }

        bool byteLevelBpe = ByteLevel(model);
        // Byte-level BPE vocabs carry the rank-ordered merge list — required to tokenize the way the model was
        // trained (greedy longest-match diverges on multi-token words and breaks sensitive models).
        // Gemma 4's vocabulary is not byte-level, but it has such a list too, and its scores are all the same: until 2026-12-25 its pieces were merged from left to right, 3 to 6 % of them wrongly in documents and code.
        var merges = MergesOf(model);
        var tok = new SentencePieceTokenizer(tokens, scores, tokenTypes, byteLevelBpe, merges, model.GetMetadataString("tokenizer.ggml.pre"), made);
        // the GGUF's own special ids win over the guesses by name (llama 3.1: eos = <|eot_id|>, not <|end_of_text|>; gemma: bos 2, eos 1)
        int Special(string key, int current) =>
            model.Metadata.TryGetValue(key, out var v) && v is not null && Convert.ToInt64(v) is long id && id >= 0 && id < tokens.Length ? (int)id : current;
        tok._bosId = Special("tokenizer.ggml.bos_token_id", tok._bosId);
        tok._eosId = Special("tokenizer.ggml.eos_token_id", tok._eosId);
        tok._unkId = Special("tokenizer.ggml.unknown_token_id", tok._unkId);
        if (model.Metadata.TryGetValue("tokenizer.ggml.add_space_prefix", out var asp) && asp is bool addSpace)
            tok.AddSpacePrefix = addSpace;                  // absent = the llama SentencePiece default (true)
        tok.SpacePrefixAtStartOnly = model.GetMetadataString("tokenizer.ggml.metaspace.prepend_scheme") == "first";
        // A plain word for the end of a text is a wrong number in the file (Hy-MT2-7B names "$", and llama.cpp then stops at every price). What the chat template ends an answer with is meant.
        if (tokenTypes != null && tok._eosId >= 0 && tok._eosId < tokenTypes.Length && tokenTypes[tok._eosId] == TypeNormal && ChatTemplates.EndByTemplate(model, tok) is >= 0 and var end) tok._eosId = end;
        return tok;
    }

    /// <summary>
    /// Create a LoadedTokenizer wrapper for use with InferenceSession.
    /// </summary>
    public LoadedTokenizer ToLoadedTokenizer()
    {
        var specialTokens = new Dictionary<string, int>();
        if (_bosId >= 0) specialTokens["<s>"] = _bosId;
        if (_eosId >= 0) specialTokens["</s>"] = _eosId;
        if (_unkId >= 0) specialTokens["<unk>"] = _unkId;

        return new LoadedTokenizer
        {
            Tokenizer = this,
            VocabSize = VocabSize,
            PadTokenId = 0,
            EosTokenId = _eosId,
            BosTokenId = _bosId,
            SpecialTokens = specialTokens,
        };
    }
}
