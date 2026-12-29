using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.GGUF;
using SpawnDev.ILGPU.ML.Kernels;
using SpawnDev.ILGPU.ML.Tensors;

namespace SpawnDev.ILGPU.ML.Qwen3Tts;

/// <summary>
/// Qwen3-TTS CustomVoice, text → 24 kHz speech: <see cref="Qwen3TtsTokenizer"/> → <see cref="Qwen3TtsEmbedder"/> → the talker (a Qwen3 stack, K/V cached, one frame
/// per step) → <see cref="Qwen3TtsCodePredictor"/> (codebooks 1..15 of each frame) → <see cref="Qwen3TtsCodec"/>. The talker, code predictor, text tokenizer and
/// embeddings come from one GGUF (cstr's qwen3-tts-12hz-0.6b-customvoice), the codec from cstr's qwen3-tts-tokenizer-12hz.
/// <para>
/// The prompt, as the official generate code and QwenTtsPort's reference lay it out (no reference audio):
/// the instruct turn, if any, as text rows only (it steers the style and is not spoken); "&lt;|im_start|&gt;assistant\n" as text rows; then codec rows,
/// each added to the tts_pad text row: think + think_bos + language + think_eos (or nothink + think_bos + think_eos when no language is given), the speaker;
/// codec_pad added to tts_bos; and the first text token added to codec_bos. Every frame after that feeds the sum of its 16 codes' rows (codebook 0 from the
/// talker's codec table, 1..15 from the code predictor's tables) plus the next text token's row, then tts_eos, then tts_pad until the talker says codec_eos.
/// </para>
/// <para>
/// Sampling as the official generation config (and the reference, draw for draw with the same seed): the talker's logits get a 1.05 repetition penalty for
/// every earlier codebook-0 code (once per occurrence), every id past the code range except codec_eos is masked, codec_eos is masked for the first 2 frames,
/// then top-k 50 at temperature 0.9; each code-predictor step is top-k 50 at temperature 0.9. One uniform draw per sample, talker first, then the 15.
/// </para>
/// </summary>
public sealed class Qwen3TtsPipeline : IDisposable
{
    readonly Accelerator _acc;
    readonly Qwen3TtsTokenizer _tok;
    readonly Qwen3TtsEmbedder _emb;
    readonly InferenceSession _talker;
    readonly GGUFDecodeKVCache _cache;
    readonly Qwen3TtsCodePredictor _cp;
    readonly Qwen3TtsCodec _codec;
    readonly ElementWiseKernels _ew;
    readonly int _hidden, _vocab, _assistant, _maxSeq;
    readonly int _codecBos, _codecEos, _codecPad, _think, _noThink, _thinkBos, _thinkEos;
    readonly Dictionary<string, int> _speakers, _languages;

    /// <summary>The named voices (CustomVoice), lower case.</summary>
    public IReadOnlyList<string> Speakers => _speakers.Keys.ToList();
    /// <summary>The languages the talker can be told to speak (lower case, e.g. "english").</summary>
    public IReadOnlyList<string> Languages => _languages.Keys.ToList();
    /// <summary>Output sample rate (24000).</summary>
    public int SampleRate => _codec.SampleRate;
    /// <summary>The codec, for decoding codes yourself.</summary>
    public Qwen3TtsCodec Codec => _codec;
    /// <summary>Added to codec_eos's logit before sampling (negative = longer speech). 0 = as trained.</summary>
    public float EosBias { get; set; }

    Qwen3TtsPipeline(Accelerator acc, Qwen3TtsTokenizer tok, Qwen3TtsEmbedder emb, InferenceSession talker, GGUFDecodeKVCache cache, Qwen3TtsCodePredictor cp,
        Qwen3TtsCodec codec, GGUFModel header, int hidden, int vocab, int maxSeq)
    {
        _acc = acc; _tok = tok; _emb = emb; _talker = talker; _cache = cache; _cp = cp; _codec = codec; _hidden = hidden; _vocab = vocab; _maxSeq = maxSeq;
        _ew = new ElementWiseKernels(acc);
        int Id(string key, int? fallback = null) => header.Metadata.TryGetValue(key, out var v) && v is not null && v is not string && v is not System.Collections.IEnumerable
            ? Convert.ToInt32(v) : fallback ?? throw new InvalidDataException($"{header.Name}: no {key}");
        _assistant = Id("qwen3tts.assistant_token_id", 77091);
        _codecBos = Id("qwen3tts.talker.codec_bos_id"); _codecEos = Id("qwen3tts.talker.codec_eos_token_id"); _codecPad = Id("qwen3tts.talker.codec_pad_id");
        _think = Id("qwen3tts.talker.codec_think_id"); _noThink = Id("qwen3tts.talker.codec_nothink_id");
        _thinkBos = Id("qwen3tts.talker.codec_think_bos_id"); _thinkEos = Id("qwen3tts.talker.codec_think_eos_id");
        _speakers = Pairs(header, "qwen3tts.spk_names", "qwen3tts.spk_token_ids");
        _languages = Pairs(header, "qwen3tts.codec_language_names", "qwen3tts.codec_language_ids");
        if (_speakers.Count == 0 && header.Metadata.TryGetValue("qwen3tts.tts_model_type", out var type) && type as string == "custom_voice")
            throw new InvalidDataException($"{header.Name}: a CustomVoice GGUF without its speaker list (qwen3tts.spk_names / spk_token_ids)");
    }

    static Dictionary<string, int> Pairs(GGUFModel header, string namesKey, string idsKey)
    {
        var map = new Dictionary<string, int>();
        if (!header.Metadata.TryGetValue(namesKey, out var n) || n is not System.Collections.IEnumerable names) return map;
        if (!header.Metadata.TryGetValue(idsKey, out var i) || i is not System.Collections.IEnumerable ids) throw new InvalidDataException($"{header.Name}: {namesKey} without {idsKey}");
        var a = names.Cast<object>().Select(o => o.ToString()!.ToLowerInvariant()).ToArray();
        var b = ids.Cast<object>().Select(o => Convert.ToInt32(o)).ToArray();
        if (a.Length != b.Length) throw new InvalidDataException($"{header.Name}: {a.Length} {namesKey} but {b.Length} {idsKey}");
        for (int k = 0; k < a.Length; k++) map[a[k]] = b[k];
        return map;
    }

    /// <summary>
    /// Load from cstr's CustomVoice GGUF (<paramref name="talkerGguf"/>: talker, code predictor, embeddings, text tokenizer) and cstr's speech-tokenizer GGUF
    /// (<paramref name="codecGguf"/>). Both streams must be seekable; they are only read here. <paramref name="maxPositions"/> bounds prompt + frames of one
    /// utterance (the talker's K/V cache): 1024 is about 75 s of speech after a short prompt.
    /// </summary>
    public static async Task<Qwen3TtsPipeline> LoadAsync(Accelerator acc, Stream talkerGguf, Stream codecGguf, int maxPositions = 1024,
        KVCachePrecision kvPrecision = KVCachePrecision.F16, CancellationToken ct = default)
    {
        var header = await GGUFParser.ParseHeaderAsync(talkerGguf, ct).ConfigureAwait(false);
        var owned = new List<IDisposable>();
        try
        {
            var tok = Qwen3TtsTokenizer.FromGGUF(header);
            var emb = await Qwen3TtsEmbedder.LoadAsync(acc, talkerGguf, header, ct).ConfigureAwait(false); owned.Add(emb);
            var cp = await Qwen3TtsCodePredictor.LoadAsync(acc, talkerGguf, header, kvPrecision, ct).ConfigureAwait(false); owned.Add(cp);
            var view = Qwen3TtsGguf.TalkerView(header);
            int hidden = (int)view.EmbeddingLength, vocab = (int)view.VocabSize;
            if (emb.Hidden != hidden || cp.Hidden != hidden) throw new InvalidDataException($"{header.Name}: talker {hidden} wide, embeddings {emb.Hidden}, code predictor {cp.Hidden}");
            talkerGguf.Seek(0, SeekOrigin.Begin);
            var talker = await InferenceSession.CreateFromGGUFStreamAsync(acc, talkerGguf, ct: ct, acceptInputsEmbeds: true, parsedHeader: view,
                graphTransform: Qwen3TtsGguf.ExposeHidden(hidden), lastPositionLogits: true).ConfigureAwait(false);
            owned.Add(talker);
            var cache = GGUFDecodeKVCache.ForModel(acc, view, maxPositions, kvPrecision); owned.Add(cache);
            talker.EnableGGUFDecode(cache);
            var codec = await Qwen3TtsCodec.LoadAsync(acc, codecGguf, ct: ct).ConfigureAwait(false); owned.Add(codec);
            if (codec.Codebooks != cp.Groups + 1) throw new InvalidDataException($"the codec reads {codec.Codebooks} codebooks, the talker makes {cp.Groups + 1}");
            return new Qwen3TtsPipeline(acc, tok, emb, talker, cache, cp, codec, header, hidden, vocab, maxPositions);
        }
        catch
        {
            foreach (var o in owned) o.Dispose();
            throw;
        }
    }

    /// <summary>Text → speech, 24 kHz mono in [-1, 1]. See <see cref="GenerateCodesAsync"/>.</summary>
    public async Task<float[]> SynthesizeAsync(string text, string speaker = "vivian", string? instruct = null, string? language = "english", int seed = 1,
        int maxFrames = 1000, Action<int>? onFrame = null, CancellationToken ct = default)
    {
        var codes = await GenerateCodesAsync(text, speaker, instruct, language, seed, maxFrames, onFrame, ct);
        return codes[0].Length == 0 ? Array.Empty<float>() : await _codec.DecodeAsync(codes);
    }

    /// <summary>
    /// Text → codes [16][frames] (12.5 frames a second). <paramref name="speaker"/> is one of <see cref="Speakers"/>; <paramref name="instruct"/> describes how
    /// to say it (not spoken); <paramref name="language"/> is one of <see cref="Languages"/> (or "en", "zh", ...; null or "auto" = let the talker pick).
    /// <paramref name="onFrame"/> gets each frame's index as it is made.
    /// </summary>
    public async Task<int[][]> GenerateCodesAsync(string text, string speaker = "vivian", string? instruct = null, string? language = "english", int seed = 1,
        int maxFrames = 1000, Action<int>? onFrame = null, CancellationToken ct = default)
    {
        if (string.IsNullOrWhiteSpace(text)) throw new ArgumentException("nothing to say", nameof(text));
        var ids = _tok.BuildPrompt(text, string.IsNullOrWhiteSpace(instruct) ? null : instruct);
        int start = -1;
        for (int i = 0; i + 1 < ids.Length; i++) if (ids[i] == _tok.ImStartId && ids[i + 1] == _assistant) { start = i; break; }
        if (start < 0) throw new InvalidOperationException("the prompt has no <|im_start|>assistant turn");
        var instructIds = ids[..start]; var asst = ids[start..];
        if (asst.Length < 9) throw new InvalidOperationException($"the text \"{text}\" tokenized to nothing");

        // codec ids of the head: think/language or nothink, speaker, then pad (+ tts_bos) and bos (+ first text token)
        var codecIds = new List<int>();
        int? lang = LanguageId(language);
        if (lang is int l) codecIds.AddRange(new[] { _think, _thinkBos, l, _thinkEos });
        else codecIds.AddRange(new[] { _noThink, _thinkBos, _thinkEos });
        if (_speakers.Count > 0)
        {
            if (!_speakers.TryGetValue(speaker.ToLowerInvariant(), out var spk))
                throw new ArgumentException($"unknown speaker '{speaker}' (this model has: {string.Join(", ", _speakers.Keys)})", nameof(speaker));
            codecIds.Add(spk);
        }
        codecIds.Add(_codecPad); codecIds.Add(_codecBos);

        // text rows: instruct, role (3), the spoken tokens, then tts_pad, tts_bos, tts_eos
        var spoken = asst[3..^5];
        var textIds = instructIds.Concat(asst[..3]).Concat(spoken).Concat(new[] { _tok.TtsPadId, _tok.TtsBosId, _tok.TtsEosId }).ToArray();
        int nI = instructIds.Length, nS = spoken.Length, pad = textIds.Length - 3, bos = pad + 1, eos = pad + 2;
        using var textIdBuf = _acc.Allocate1D(textIds.Select(i => (float)i).ToArray());
        using var textRows = _acc.Allocate1D<float>((long)textIds.Length * _hidden);
        _emb.TextRows(textIdBuf.View, textIds.Length, textRows.View);
        using var codecIdBuf = _acc.Allocate1D(codecIds.Select(i => (float)i).ToArray());
        using var codecRows = _acc.Allocate1D<float>((long)codecIds.Count * _hidden);
        _emb.CodecRows(codecIdBuf.View, codecIds.Count, codecRows.View);
        var textRowsOnHost = await SpawnDev.ILGPU.SpawnDevContextExtensions.CopyToHostAsync<float>(textRows.View);
        var codecRowsOnHost = await SpawnDev.ILGPU.SpawnDevContextExtensions.CopyToHostAsync<float>(codecRows.View);

        var prompt = new List<float[]>();
        float[] TextRow(int r) => textRowsOnHost.AsSpan(r * _hidden, _hidden).ToArray();
        float[] CodecRow(int r) => codecRowsOnHost.AsSpan(r * _hidden, _hidden).ToArray();
        float[] Sum(float[] a, float[] b) { var s = new float[a.Length]; for (int i = 0; i < s.Length; i++) s[i] = a[i] + b[i]; return s; }
        for (int r = 0; r < nI + 3; r++) prompt.Add(TextRow(r));                                  // instruct + role: text only
        for (int c = 0; c < codecIds.Count - 2; c++) prompt.Add(Sum(TextRow(pad), CodecRow(c)));          // think/language/speaker + tts_pad
        prompt.Add(Sum(TextRow(bos), CodecRow(codecIds.Count - 2)));                                      // codec_pad + tts_bos
        prompt.Add(Sum(TextRow(nI + 3), CodecRow(codecIds.Count - 1)));                                   // first spoken token + codec_bos
        int P = prompt.Count;
        if (P + 2 >= _maxSeq) throw new ArgumentException($"the prompt is {P} rows; the talker's cache holds {_maxSeq}", nameof(text));
        int frameCap = Math.Min(maxFrames, _maxSeq - P);
        // trailing text rows by index into textRows: spoken[1..], tts_eos, then tts_pad for ever
        int TrailingRow(int step) => step < nS - 1 ? nI + 3 + 1 + step : step == nS - 1 ? eos : pad;

        _talker.ResetGGUFDecode();
        using var promptBuf = _acc.Allocate1D(prompt.SelectMany(r => r).ToArray());
        using var next = _acc.Allocate1D<float>(_hidden);
        using var idBuf = _acc.Allocate1D<float>(1);
        using var code0Row = _acc.Allocate1D<float>(_hidden);
        var rng = new Random(seed);
        var frames = new List<int[]>();
        var history = new List<int>();

        var outputs = await _talker.RunDecodeStepAsync(new Dictionary<string, Tensor>
        {
            ["inputs_embeds"] = new Tensor(promptBuf.View, new[] { 1, P, _hidden }, "inputs_embeds"),
        });
        for (int step = 0; step < frameCap; step++)
        {
            ct.ThrowIfCancellationRequested();
            var logitsT = outputs.TryGetValue("logits", out var lt) ? lt : throw new InvalidOperationException("the talker gave no logits");
            var logits = await SpawnDev.ILGPU.SpawnDevContextExtensions.CopyToHostAsync<float>(logitsT.Data.SubView(logitsT.ElementCount - _vocab, _vocab));
            logits[_codecEos] += EosBias;
            if (step < 2) logits[_codecEos] = float.NegativeInfinity;
            int tok0 = SampleTalker(logits, history, rng);
            if (tok0 == _codecEos) break;
            history.Add(tok0);

            var hiddenT = outputs[Qwen3TtsGguf.HiddenOutput];
            var hidden = hiddenT.Data.SubView(hiddenT.ElementCount - _hidden, _hidden);
            idBuf.View.CopyFromCPU(new float[] { tok0 });
            _emb.CodecRows(idBuf.View, 1, code0Row.View);
            var rest = await _cp.PredictAsync(hidden, code0Row.View, (cl, _) => SampleTopK(cl, 0.9f, 50, rng));
            var codes = new int[rest.Length + 1];
            codes[0] = tok0; rest.CopyTo(codes, 1);
            frames.Add(codes);
            onFrame?.Invoke(step);

            // next input: codebook-0 row + the code predictor's 15 rows + this frame's text row
            next.View.CopyFrom(code0Row.View);
            _cp.AddCodecRows(rest, next.View);
            _ew.AddInPlace(next.View, textRows.View.SubView((long)TrailingRow(step) * _hidden, _hidden), _hidden);
            if (step == frameCap - 1) break;
            outputs = await _talker.RunDecodeStepAsync(new Dictionary<string, Tensor>
            {
                ["inputs_embeds"] = new Tensor(next.View, new[] { 1, 1, _hidden }, "inputs_embeds"),
            });
        }
        int Q = _cp.Groups + 1;
        return Enumerable.Range(0, Q).Select(q => frames.Select(f => f[q]).ToArray()).ToArray();
    }

    int? LanguageId(string? language)
    {
        if (string.IsNullOrWhiteSpace(language) || language.Equals("auto", StringComparison.OrdinalIgnoreCase)) return null;
        var full = new Dictionary<string, string> { ["en"] = "english", ["zh"] = "chinese", ["ja"] = "japanese", ["ko"] = "korean", ["de"] = "german",
            ["fr"] = "french", ["es"] = "spanish", ["it"] = "italian", ["pt"] = "portuguese", ["ru"] = "russian" };
        var want = language.ToLowerInvariant();
        return _languages.TryGetValue(full.GetValueOrDefault(want, want), out var id) ? id
            : throw new ArgumentException($"unknown language '{language}' (this model has: {string.Join(", ", _languages.Keys)})", nameof(language));
    }

    /// <summary>The talker's sampler: 1.05 repetition penalty per earlier occurrence, ids past the code range masked except codec_eos, top-k 50, temperature 0.9.</summary>
    int SampleTalker(float[] logits, List<int> history, Random rng)
    {
        foreach (var t in history) logits[t] = logits[t] > 0 ? logits[t] / 1.05f : logits[t] * 1.05f;
        for (int i = _cp.Vocab; i < logits.Length; i++) if (i != _codecEos) logits[i] = float.NegativeInfinity;
        return SampleTopK(logits, 0.9f, 50, rng);
    }

    /// <summary>Top-k, then temperature, then one uniform draw (the reference's sampler, number for number).</summary>
    static int SampleTopK(float[] logits, float temperature, int topK, Random rng)
    {
        var idx = new int[topK]; var val = new float[topK];
        int n = 0;
        for (int i = 0; i < logits.Length; i++)
        {
            float v = logits[i];
            if (float.IsNegativeInfinity(v) || (n == topK && v <= val[n - 1])) continue;
            int p = n < topK ? n++ : n - 1;
            while (p > 0 && val[p - 1] < v) { val[p] = val[p - 1]; idx[p] = idx[p - 1]; p--; }
            val[p] = v; idx[p] = i;
        }
        if (n == 0) return 0;
        var w = new double[n];
        double sum = 0;
        for (int k = 0; k < n; k++) { w[k] = Math.Exp((val[k] - val[0]) / temperature); sum += w[k]; }
        double r = rng.NextDouble() * sum, c = 0;
        for (int k = 0; k < n; k++) { c += w[k]; if (r < c) return idx[k]; }
        return idx[n - 1];
    }

    public void Dispose()
    {
        _talker.DisableGGUFDecode();
        _talker.Dispose(); _cache.Dispose(); _cp.Dispose(); _emb.Dispose(); _codec.Dispose(); _ew.Dispose();
    }
}
