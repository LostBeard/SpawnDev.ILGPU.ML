using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.Kernels;
using SpawnDev.ILGPU.ML.Preprocessing;
using SpawnDev.ILGPU.ML.Tensors;
using System.Diagnostics;

namespace SpawnDev.ILGPU.ML.Pipelines;

/// <summary>
/// Text Classification / Sentiment Analysis: text → (label, score) predictions.
/// Models: DistilBERT-SST2 (positive/negative sentiment).
///
/// Usage:
///   var pipeline = new TextClassificationPipeline(session, accelerator);
///   var result = await pipeline.ClassifyAsync("I love this movie!");
///   Console.WriteLine($"{result.TopLabel}: {result.TopConfidence:P1}");
/// </summary>
public class TextClassificationPipeline : IDisposable
{
    private readonly Accelerator _accelerator;
    private readonly InferenceSession _session;
    private readonly string[] _labels;
    private readonly int _maxLength;

    // DistilBERT BERT-style token IDs (WordPiece)
    private const int CLS_TOKEN = 101;
    private const int SEP_TOKEN = 102;
    private const int PAD_TOKEN = 0;

    public bool IsReady => true;
    public string ModelName { get; init; } = "DistilBERT-SST2";
    public string BackendName => _accelerator.AcceleratorType.ToString();

    public TextClassificationPipeline(InferenceSession session, Accelerator accelerator,
        int maxLength = 128, string[]? labels = null)
    {
        _session = session;
        _session.OutputsLiveUntilNextRun = true;   // pool-rented outputs go back at the next run (each run's are consumed before it); unflagged, every run leaked one output set (found 2026-11-06 with YOLO's per-frame leak)
        _accelerator = accelerator;
        _maxLength = maxLength;
        _labels = labels ?? new[] { "NEGATIVE", "POSITIVE" };
    }

    /// <summary>
    /// Classify text with pre-tokenized input (token IDs as ints).
    /// </summary>
    public async Task<TextClassificationResult> ClassifyAsync(int[] tokenIds)
    {
        var sw = Stopwatch.StartNew();

        // Pad or truncate to maxLength
        var padded = TextPreprocessor.PadOrTruncate(tokenIds, _maxLength, PAD_TOKEN);
        var mask = TextPreprocessor.CreateAttentionMask(padded, PAD_TOKEN);

        // Convert to float (our engine uses float32 tensors)
        var idsFloat = padded.Select(t => (float)t).ToArray();
        var maskFloat = mask.Select(m => (float)m).ToArray();

        using var idsBuf = _accelerator.Allocate1D(idsFloat);
        using var maskBuf = _accelerator.Allocate1D(maskFloat);

        var inputs = new Dictionary<string, Tensor>
        {
            [_session.InputNames[0]] = new Tensor(idsBuf.View, new[] { 1, _maxLength }),
            [_session.InputNames[1]] = new Tensor(maskBuf.View, new[] { 1, _maxLength }),
        };

        var outputs = await _session.RunAsync(inputs);
        var output = outputs[_session.OutputNames[0]];

        // Read logits (num_labels values) — CopyFrom preferred over Scale(×1)
        int numLabels = _labels.Length;
        using var readBuf = _accelerator.Allocate1D<float>(numLabels);
        readBuf.View.SubView(0, numLabels).CopyFrom(output.Data.SubView(0, numLabels));
        await _accelerator.SynchronizeAsync();
        var logits = await readBuf.CopyToHostAsync<float>(0, numLabels);

        // Softmax
        var probs = TextPreprocessor.Softmax(logits);

        sw.Stop();

        // Build ranked predictions
        var predictions = probs
            .Select((p, i) => new ClassPrediction
            {
                Label = i < _labels.Length ? _labels[i] : $"class_{i}",
                ClassId = i,
                Confidence = p,
            })
            .OrderByDescending(p => p.Confidence)
            .ToArray();

        return new TextClassificationResult
        {
            Predictions = predictions,
            Logits = logits,
            InferenceTimeMs = sw.Elapsed.TotalMilliseconds,
        };
    }

    /// <summary>
    /// Classify raw text using a real tokenizer (e.g. WordPiece for BERT/DistilBERT): wraps
    /// <c>[CLS] + tokenize(text) + [SEP]</c> and runs the GPU classifier. This is the honest
    /// production path — prefer it over <see cref="ClassifySimpleAsync"/> (a whitespace fallback that
    /// drops out-of-vocab words). The CLS/SEP ids come from the loaded tokenizer's resolved special
    /// tokens, falling back to BERT's defaults (101/102) when the tokenizer didn't resolve them.
    /// </summary>
    public async Task<TextClassificationResult> ClassifyAsync(string text, LoadedTokenizer tokenizer)
    {
        int cls = tokenizer.BosTokenId >= 0 ? tokenizer.BosTokenId : CLS_TOKEN;
        int sep = tokenizer.EosTokenId >= 0 ? tokenizer.EosTokenId : SEP_TOKEN;
        var ids = new List<int>(_maxLength) { cls };
        ids.AddRange(tokenizer.Encode(text));
        if (ids.Count > _maxLength - 1) ids = ids.Take(_maxLength - 1).ToList(); // leave room for [SEP]
        ids.Add(sep);
        return await ClassifyAsync(ids.ToArray());
    }

    /// <summary>
    /// Classify with raw text using simple whitespace tokenization + BERT special tokens.
    /// For proper tokenization, use <see cref="ClassifyAsync(string, LoadedTokenizer)"/> (WordPiece).
    /// </summary>
    public async Task<TextClassificationResult> ClassifySimpleAsync(string text, Dictionary<string, int>? vocab = null)
    {
        // Simple fallback: CLS + word tokens + SEP
        // For real use, a WordPiece tokenizer should be used
        var tokens = new List<int> { CLS_TOKEN };
        if (vocab != null)
        {
            foreach (var word in text.ToLowerInvariant().Split(' ', StringSplitOptions.RemoveEmptyEntries))
            {
                if (vocab.TryGetValue(word, out int id))
                    tokens.Add(id);
            }
        }
        tokens.Add(SEP_TOKEN);
        return await ClassifyAsync(tokens.ToArray());
    }

    public async Task<TextClassificationResult> RunAsync(string text) =>
        await ClassifySimpleAsync(text);

    public void Dispose() => _session?.Dispose();
}

/// <summary>Result from text classification with logits.</summary>
public class TextClassificationResult
{
    /// <summary>Ranked predictions, highest confidence first.</summary>
    public ClassPrediction[] Predictions { get; init; } = Array.Empty<ClassPrediction>();
    /// <summary>Raw model logits before softmax.</summary>
    public float[] Logits { get; init; } = Array.Empty<float>();
    /// <summary>Inference time in milliseconds.</summary>
    public double InferenceTimeMs { get; init; }
    /// <summary>Top prediction label.</summary>
    public string TopLabel => Predictions.Length > 0 ? Predictions[0].Label : "";
    /// <summary>Top prediction confidence.</summary>
    public float TopConfidence => Predictions.Length > 0 ? Predictions[0].Confidence : 0;
}

/// <summary>
/// Feature Extraction / Embeddings: text → dense vector via mean pooling.
/// Works with any BERT-like model that outputs last_hidden_state.
///
/// Usage:
///   var pipeline = new FeatureExtractionPipeline(session, accelerator);
///   var embA = await pipeline.EmbedAsync(new[] { 101, 7592, 2088, 102 });
///   var embB = await pipeline.EmbedAsync(new[] { 101, 3407, 2154, 102 });
///   float sim = TextPreprocessor.CosineSimilarity(embA.Embedding, embB.Embedding);
/// </summary>
public class FeatureExtractionPipeline : IDisposable
{
    private readonly Accelerator _accelerator;
    private readonly InferenceSession _session;
    private readonly int _maxLength;
    private readonly int _hiddenSize;

    private const int PAD_TOKEN = 0;

    public FeatureExtractionPipeline(InferenceSession session, Accelerator accelerator,
        int maxLength = 128, int hiddenSize = 768)
    {
        _session = session;
        _session.OutputsLiveUntilNextRun = true; // one run per text; its outputs go back at the next one
        _accelerator = accelerator;
        _maxLength = maxLength;
        _hiddenSize = hiddenSize;
    }

    // device buffers reused across calls (a host write into one is ordered after the queued work that reads it on every backend: WebGPU writeBuffer on the
    // queue timeline, desktop a stream sync, Wasm a deferred write while dispatches are queued), and the pooling kernels
    private MemoryBuffer1D<float, Stride1D.Dense>? _idsBuf, _maskBuf, _typeBuf, _pooled, _invNorm, _single;
    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int, int>? _poolSum;
    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int>? _poolNorm;
    private Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int>? _poolScale;

    /// <summary>Length of an embedding (the model's hidden size).</summary>
    public int HiddenSize => _hiddenSize;

    /// <summary>Tokens per text the model sees at most (longer texts are truncated).</summary>
    public int MaxLength => _maxLength;

    /// <summary>
    /// Run each text at a bucketed length (the next power of two at or above its token count, at least <see cref="MinRunLength"/>, at most
    /// <see cref="MaxLength"/>) instead of padding every text to <see cref="MaxLength"/>: the session recompiles once per bucket and shares the weights
    /// (<see cref="InferenceSession.SupportsShapeRecompile"/>; off when the session cannot). The vector is the same: padding is masked out of the
    /// attention and the pooling. Default on. MEASURED (Data, SpawnDev.AI embed-bench, all-MiniLM-L6-v2 on Velocity): the run time is linear in the
    /// padded length (128: 374 ms, 32: 99 ms) and a memory is ~15 tokens, so ~4x of every embedding was padding.
    /// </summary>
    public bool BucketLengths { get; set; } = true;

    /// <summary>The shortest bucket <see cref="BucketLengths"/> runs at.</summary>
    public int MinRunLength { get; set; } = 16;

    /// <summary>The length the last text ran at (its bucket, or <see cref="MaxLength"/>).</summary>
    public int LastRunLength { get; private set; }

    private int RunLength(int tokens)
    {
        if (!BucketLengths || !_session.SupportsShapeRecompile) return _maxLength;
        int len = Math.Max(1, MinRunLength);
        while (len < tokens) len <<= 1;
        return Math.Min(len, _maxLength);
    }

    /// <summary>
    /// Embed pre-tokenized text to a dense vector via mean pooling + L2 normalization (on the device; the
    /// <see cref="HiddenSize"/> numbers are the only read).
    /// </summary>
    public async Task<EmbeddingResult> EmbedAsync(int[] tokenIds)
    {
        var sw = Stopwatch.StartNew();
        _single ??= _accelerator.Allocate1D<float>(_hiddenSize);
        await EmbedAsync(tokenIds, _single.View).ConfigureAwait(false);
        // the read is ordered after the kernels on every backend (no SynchronizeAsync: that would be a second round trip)
        var embedding = await _single.View.CopyToHostAsync().ConfigureAwait(false);
        sw.Stop();
        return new EmbeddingResult { Embedding = embedding, InferenceTimeMs = sw.Elapsed.TotalMilliseconds };
    }

    /// <summary>
    /// Embed pre-tokenized text into <paramref name="destination"/> (<see cref="HiddenSize"/> floats) on the device: the model's last hidden state,
    /// mean-pooled over the attended tokens and L2-normalised, without leaving the device. Queued, no wait: read the destination (or use it on the
    /// device) when needed.
    /// </summary>
    public async Task EmbedAsync(int[] tokenIds, ArrayView1D<float, Stride1D.Dense> destination)
    {
        if (destination.Length < _hiddenSize) throw new ArgumentException($"the destination holds {destination.Length} floats, an embedding is {_hiddenSize}", nameof(destination));
        var (hidden, seq) = await RunModelAsync(tokenIds).ConfigureAwait(false);
        Pool(hidden, seq, destination.SubView(0, _hiddenSize));
    }

    /// <summary>Embed raw text into <paramref name="destination"/> on the device (see <see cref="EmbedAsync(int[], ArrayView1D{float, Stride1D.Dense})"/>).</summary>
    public Task EmbedAsync(string text, LoadedTokenizer tokenizer, ArrayView1D<float, Stride1D.Dense> destination) =>
        EmbedAsync(Tokenize(text, tokenizer), destination);

    /// <summary>
    /// Embed several pre-tokenized texts into consecutive rows of <paramref name="destination"/> (texts x <see cref="HiddenSize"/> floats) on the
    /// device. One model run per text (the session's input is one sequence), every row pooled in place: nothing is read back.
    /// </summary>
    public async Task EmbedBatchAsync(IReadOnlyList<int[]> tokenIds, ArrayView1D<float, Stride1D.Dense> destination)
    {
        if (destination.Length < (long)tokenIds.Count * _hiddenSize) throw new ArgumentException($"the destination holds {destination.Length} floats, {tokenIds.Count} embeddings are {(long)tokenIds.Count * _hiddenSize}", nameof(destination));
        for (int i = 0; i < tokenIds.Count; i++)
        {
            var (hidden, seq) = await RunModelAsync(tokenIds[i]).ConfigureAwait(false);
            // the next run overwrites the model's output only after these kernels: they are queued before it
            Pool(hidden, seq, destination.SubView((long)i * _hiddenSize, _hiddenSize));
        }
    }

    // [CLS] + tokens + [SEP], truncated to MaxLength
    private int[] Tokenize(string text, LoadedTokenizer tokenizer)
    {
        int cls = tokenizer.BosTokenId >= 0 ? tokenizer.BosTokenId : 101;
        int sep = tokenizer.EosTokenId >= 0 ? tokenizer.EosTokenId : 102;
        var ids = new List<int>(_maxLength) { cls };
        ids.AddRange(tokenizer.Encode(text));
        if (ids.Count > _maxLength - 1) ids = ids.Take(_maxLength - 1).ToList(); // leave room for [SEP]
        ids.Add(sep);
        return ids.ToArray();
    }

    // the model on one text: its last hidden state [1, seq, hidden] and seq; the attention mask stays in _maskBuf for the pooling
    private async Task<(ArrayView1D<float, Stride1D.Dense> Hidden, int Seq)> RunModelAsync(int[] tokenIds)
    {
        int len = RunLength(Math.Min(tokenIds.Length, _maxLength));
        LastRunLength = len;
        var padded = TextPreprocessor.PadOrTruncate(tokenIds, len, PAD_TOKEN);
        var mask = TextPreprocessor.CreateAttentionMask(padded, PAD_TOKEN);
        var idsFloat = new float[len];
        var maskFloat = new float[len];
        for (int i = 0; i < len; i++) { idsFloat[i] = padded[i]; maskFloat[i] = mask[i]; }

        _idsBuf ??= _accelerator.Allocate1D<float>(_maxLength);
        _maskBuf ??= _accelerator.Allocate1D<float>(_maxLength);
        _idsBuf.View.SubView(0, len).CopyFromCPU(idsFloat);
        _maskBuf.View.SubView(0, len).CopyFromCPU(maskFloat);

        // ⚠️ BIND BY NAME, NOT BY POSITION. This used to feed InputNames[0] and InputNames[1] and stop
        // there, which fails two ways: a model that declares its inputs in another order is handed the mask
        // as its ids, and a model with a THIRD input never receives it. all-MiniLM-L6-v2 - the obvious
        // embedding model to point this at - declares input_ids, attention_mask AND token_type_ids.
        // Positional binding is kept only as the fallback for a model using non-standard names.
        var inputs = new Dictionary<string, Tensor>();
        var idsTensor = new Tensor(_idsBuf.View.SubView(0, len), new[] { 1, len });
        var maskTensor = new Tensor(_maskBuf.View.SubView(0, len), new[] { 1, len });
        string? Named(string want) => _session.InputNames
            .FirstOrDefault(n => string.Equals(n, want, StringComparison.OrdinalIgnoreCase));
        var idsName = Named("input_ids");
        var maskName = Named("attention_mask");
        if (idsName != null && maskName != null)
        {
            inputs[idsName] = idsTensor;
            inputs[maskName] = maskTensor;
        }
        else
        {
            inputs[_session.InputNames[0]] = idsTensor;
            if (_session.InputNames.Length > 1) inputs[_session.InputNames[1]] = maskTensor;
        }

        // token_type_ids: a single-sequence embedding is all segment 0, so zeros are correct - but the
        // model still has to be GIVEN them, or it runs against an unwritten buffer.
        var typeName = Named("token_type_ids");
        if (typeName != null && !inputs.ContainsKey(typeName))
        {
            if (_typeBuf == null) { _typeBuf = _accelerator.Allocate1D<float>(_maxLength); _typeBuf.MemSetToZero(); }
            inputs[typeName] = new Tensor(_typeBuf.View.SubView(0, len), new[] { 1, len });
        }

        var outputs = await _session.RunAsync(inputs).ConfigureAwait(false);

        // ⚠️ PREFER last_hidden_state BY NAME. OutputNames[0] is whatever the graph happens to list first.
        var hiddenName = _session.OutputNames
            .FirstOrDefault(n => n.Contains("hidden", StringComparison.OrdinalIgnoreCase))
            ?? _session.OutputNames[0];
        var output = outputs[hiddenName];

        // 🔴 REFUSE A MODEL THAT DOES NOT PRODUCE HIDDEN STATES, instead of embedding its logits.
        //
        // This class means [1, seq, hidden]. The pooling used to read `t * _hiddenSize + h` bounded by
        // `Math.Min(output.ElementCount, ...)`, so a SMALLER output did not fail - it produced a vector that was
        // mostly zeros and then L2-normalised it into a confident unit vector.
        //
        // ⚠️ MEASURED 2026-09-08. Embeddings_RealTokenizer_RelatedScoresHigherThanUnrelated pointed this at
        // Xenova/distilbert-base-uncased-finetuned-sst-2-english, whose graph declares exactly ONE output,
        // `logits`. Every "embedding" was therefore [negative, positive] zero-padded to 768 dimensions, so
        // cosine similarity measured SENTIMENT AGREEMENT: related scored -0.790 and unrelated +0.842, on all
        // six backends. Self-similarity was a clean 1.000 the whole time, because the same text really does
        // give the same two logits - the one assertion that looked like proof could not see it.
        if (output.Rank < 3 || output.Shape[^1] != _hiddenSize)
            throw new InvalidOperationException(
                $"FeatureExtractionPipeline needs a hidden-state output shaped [batch, seq, {_hiddenSize}], "
              + $"but '{hiddenName}' is [{string.Join(",", output.Shape)}]. "
              + (output.Rank < 3
                  ? "This model is a CLASSIFIER - its output is per-label logits, not per-token hidden "
                  + "states, so it cannot produce embeddings at all. Use a feature-extraction model "
                  + "(for example Xenova/all-MiniLM-L6-v2, which declares last_hidden_state)."
                  : $"Construct the pipeline with hiddenSize: {output.Shape[^1]}.")
              + $" Outputs available: [{string.Join(", ", _session.OutputNames)}].");
        int seq = Math.Min(output.Shape[^2], len);
        return (output.Data, seq);
    }

    // the attended tokens' mean, L2-normalised, into dst: three kernels of one store per thread (WebGL's transform feedback captures no more)
    private void Pool(ArrayView1D<float, Stride1D.Dense> hidden, int seq, ArrayView1D<float, Stride1D.Dense> dst)
    {
        _poolSum ??= _accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int, int>(PoolMeanImpl);
        _poolNorm ??= _accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int>(PoolInvNormImpl);
        _poolScale ??= _accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int>(PoolScaleImpl);
        _pooled ??= _accelerator.Allocate1D<float>(_hiddenSize);
        _invNorm ??= _accelerator.Allocate1D<float>(64);
        _poolSum(_hiddenSize, hidden, _maskBuf!.View, _pooled.View, seq, _hiddenSize);
        _poolNorm(1, _pooled.View, _invNorm.View, _hiddenSize);
        _poolScale(_hiddenSize, _pooled.View, _invNorm.View, dst, _hiddenSize);
    }

    // pooled[h] = mean over the attended tokens (mask > 0.5) of hidden[t, h]; 0 when none is attended
    private static void PoolMeanImpl(Index1D i, ArrayView1D<float, Stride1D.Dense> hidden, ArrayView1D<float, Stride1D.Dense> mask, ArrayView1D<float, Stride1D.Dense> pooled, int seq, int H)
    {
        int h = i;
        float sum = 0f; int n = 0;
        for (int t = 0; t < seq; t++)
        {
            bool on = mask[t] > 0.5f;
            if (on) { sum += hidden[(long)t * H + h]; n++; }
        }
        pooled[h] = n > 0 ? sum / n : 0f;
    }
    // inv[0] = 1 / |pooled| (1 for a zero vector, which then stays zero)
    private static void PoolInvNormImpl(Index1D i, ArrayView1D<float, Stride1D.Dense> pooled, ArrayView1D<float, Stride1D.Dense> inv, int H)
    {
        float s = 0f;
        for (int h = 0; h < H; h++) s += pooled[h] * pooled[h];
        float norm = MathF.Sqrt(s);
        inv[0] = norm > 1e-12f ? 1f / norm : 1f;
    }
    private static void PoolScaleImpl(Index1D i, ArrayView1D<float, Stride1D.Dense> pooled, ArrayView1D<float, Stride1D.Dense> inv, ArrayView1D<float, Stride1D.Dense> dst, int H)
        => dst[i] = pooled[i] * inv[0];

    /// <summary>
    /// Embed raw text using a real tokenizer (e.g. WordPiece for BERT): <c>[CLS] + tokenize(text) +
    /// [SEP]</c> then mean-pool + L2-normalize. The honest path — prefer it over a hash/whitespace
    /// tokenizer. CLS/SEP come from the loaded tokenizer's resolved special tokens (BERT 101/102 fallback).
    /// </summary>
    public Task<EmbeddingResult> EmbedAsync(string text, LoadedTokenizer tokenizer) => EmbedAsync(Tokenize(text, tokenizer));

    /// <summary>Compute cosine similarity between two pre-tokenized texts.</summary>
    public async Task<float> SimilarityAsync(int[] tokenIdsA, int[] tokenIdsB)
    {
        var embA = await EmbedAsync(tokenIdsA);
        var embB = await EmbedAsync(tokenIdsB);
        return embA.SimilarityTo(embB);
    }

    /// <summary>Cosine similarity between two raw texts using a real tokenizer (WordPiece).</summary>
    public async Task<float> SimilarityAsync(string textA, string textB, LoadedTokenizer tokenizer)
    {
        var embA = await EmbedAsync(textA, tokenizer);
        var embB = await EmbedAsync(textB, tokenizer);
        return embA.SimilarityTo(embB);
    }

    public void Dispose()
    {
        _session?.Dispose();
        _idsBuf?.Dispose(); _maskBuf?.Dispose(); _typeBuf?.Dispose(); _pooled?.Dispose(); _invNorm?.Dispose(); _single?.Dispose();
    }
}
