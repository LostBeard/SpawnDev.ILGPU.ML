using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.GGUF;
using SpawnDev.ILGPU.ML.Preprocessing;
using SpawnDev.ILGPU.ML.Tensors;

namespace SpawnDev.ILGPU.ML.Pipelines;

/// <summary>
/// Vectors of texts from a GGUF model, for search by meaning: texts that say alike things have vectors whose product is near 1. BERT's kinds (bge, MiniLM, E5, mxbai, Arctic, nomic-embed-text), Gemma's, EuroBERT's, and those made of a model that writes text
/// (Qwen3-Embedding, Jina 5). A reranker (<see cref="Ranks"/>) judges how well a document answers a query instead: slower, as it reads every pair, and more exact.
/// </summary>
/// <remarks>
/// Many of these models were trained with words in front of a text that say what it is for ("search_query: ", "Represent this sentence for searching relevant passages: "); a GGUF file does not hold them, the model's page does, and the caller writes them.
/// One text runs at a time, at its own length; calls from several threads wait for each other. <see cref="FeatureExtractionPipeline"/> is the same for ONNX models.
/// </remarks>
public sealed class GgufEmbedder : IDisposable
{
    private readonly Accelerator _accelerator; private readonly InferenceSession _session; private readonly Stream? _ownedStream; private readonly SemaphoreSlim _one = new(1, 1);
    private readonly MemoryBuffer1D<float, Stride1D.Dense> _ids; private readonly MemoryBuffer1D<float, Stride1D.Dense>? _places, _parts; private bool _partsZero;

    private GgufEmbedder(Accelerator accelerator, InferenceSession session, GGUFModel model, GgufPooling pooling, int width, int maxTokens, Stream? ownedStream)
    {
        _accelerator = accelerator; _session = session; _ownedStream = ownedStream; Pooling = pooling; Width = width; MaxTokens = maxTokens; Tokenizer = EmbeddingTokenizer.FromGGUF(model);
        Labels = pooling == GgufPooling.Rank ? model.GetMetadataStringArray($"{model.Architecture}.classifier.output_labels") ?? Array.Empty<string>() : Array.Empty<string>();
        session.OutputsLiveUntilNextRun = true; _ids = accelerator.Allocate1D<float>(maxTokens);
        if (session.InputNames.Contains(GGUFGraphBuilder.PositionIds)) { _places = accelerator.Allocate1D<float>(maxTokens); _places.View.CopyFromCPU(Enumerable.Range(0, maxTokens).Select(i => (float)i).ToArray()); }
        if (session.InputNames.Contains(GGUFGraphBuilder.TokenTypeIds)) _parts = accelerator.Allocate1D<float>(maxTokens);
    }

    /// <summary>How the rows of a text's tokens become its vector.</summary>
    public GgufPooling Pooling { get; }
    /// <summary>True: a reranker. It has <see cref="ScoreAsync"/> and no vectors.</summary>
    public bool Ranks => Pooling == GgufPooling.Rank;
    /// <summary>The number of values of a vector; of a reranker, its number of labels.</summary>
    public int Width { get; }
    /// <summary>What a reranker's values stand for, where its file says so ("yes", "no"). The score is the first one.</summary>
    public IReadOnlyList<string> Labels { get; }
    /// <summary>The longest text in tokens, its marks included. A longer one is cut at its end: <see cref="EmbeddingTokenizer.Encode"/> gives the number before.</summary>
    public int MaxTokens { get; }
    /// <summary>The model's words and the marks around a text.</summary>
    public EmbeddingTokenizer Tokenizer { get; }
    /// <summary>The session that runs the model.</summary>
    public InferenceSession Session => _session;

    /// <summary>Loads a model from a seekable stream; its weights go to the device as they are read, and the stream is not needed afterwards.</summary>
    /// <param name="model">The header, if the caller has read it already.</param>
    /// <param name="pooling">How the rows become a vector, for a file that does not say it (<see cref="GGUFGraphBuilder.PoolingOf"/>), or otherwise than it says.</param>
    /// <param name="normalize">Vectors of length 1, so that the product of two is the cosine of the angle between them. False: as the model gives them.</param>
    /// <param name="maxTokens">The longest text; null = what the model was trained for, 8,192 at most. The memory a run takes grows with the text, not with this number.</param>
    /// <param name="ownsStream">Dispose the stream with this object.</param>
    /// <exception cref="NotSupportedException">The model cannot make vectors here; <see cref="GgufSupport.Of"/> says it before a download.</exception>
    public static async Task<GgufEmbedder> CreateAsync(Accelerator accelerator, Stream gguf, GGUFModel? model = null, Action<string, int>? onProgress = null, GgufPooling? pooling = null, bool normalize = true, int? maxTokens = null,
        bool ownsStream = false, CancellationToken ct = default)
    {
        if (!gguf.CanSeek) throw new ArgumentException("GgufEmbedder.CreateAsync requires a seekable stream.", nameof(gguf));
        if (model == null) { gguf.Seek(0, SeekOrigin.Begin); model = await GGUFParser.ParseHeaderAsync(gguf, ct).ConfigureAwait(false); }
        var how = pooling ?? GGUFGraphBuilder.PoolingOf(model) ?? throw new NotSupportedException($"{model.Name} ({model.Architecture}): the file does not say how the vector of a text is made of its tokens' rows. The model's page says it: give it as pooling");
        if (EmbeddingTokenizer.Refused(model) is { } why) throw new NotSupportedException($"{model.Name}: {why}");
        long most = Math.Min(maxTokens ?? 8192, model.ContextLength); if (model.FindTensor("position_embd.weight") is { Dimensions.Length: > 1 } places) most = Math.Min(most, places.Dimensions[1]);
        if (most < 4) throw new ArgumentOutOfRangeException(nameof(maxTokens), $"{most} tokens hold no text");

        var before = model.Pooling; model.Pooling = (how, normalize); InferenceSession session;
        try { gguf.Seek(0, SeekOrigin.Begin); session = await InferenceSession.CreateFromGGUFStreamAsync(accelerator, gguf, onProgress, ct, parsedHeader: model, contextTokens: (int)most).ConfigureAwait(false); }
        finally { model.Pooling = before; }
        try { return new(accelerator, session, model, how, GGUFGraphBuilder.PooledWidth(model, how), (int)most, ownsStream ? gguf : null); }
        catch { session.Dispose(); throw; }
    }

    /// <summary>The vector of a text.</summary>
    public async Task<float[]> EmbedAsync(string text, CancellationToken ct = default) => (await EmbedAsync(new[] { text }, ct).ConfigureAwait(false))[0];

    /// <summary>The vectors of several texts, read from the device together.</summary>
    public async Task<float[][]> EmbedAsync(IReadOnlyList<string> texts, CancellationToken ct = default)
    {
        Vectors(); if (texts.Count == 0) return Array.Empty<float[]>();
        return await ManyAsync(texts.Count, i => (Tokenizer.Encode(texts[i], MaxTokens), null), ct).ConfigureAwait(false);
    }

    /// <summary>The vector of a text into <paramref name="destination"/> (<see cref="Width"/> values) on the device: queued, nothing is read.</summary>
    public async Task EmbedAsync(string text, ArrayView1D<float, Stride1D.Dense> destination, CancellationToken ct = default)
    {
        Vectors(); if (destination.Length < Width) throw new ArgumentException($"the destination holds {destination.Length} values, and a vector has {Width}", nameof(destination));
        await _one.WaitAsync(ct).ConfigureAwait(false);
        try { await RunAsync(Tokenizer.Encode(text, MaxTokens), null, destination.SubView(0, Width)).ConfigureAwait(false); }
        finally { _one.Release(); }
    }

    /// <summary>
    /// A reranker's judgement of how well a document answers a query: the more, the better. Its range is the model's own: Qwen3's rerankers give a share between 0 and 1, BERT's a number without bounds, which a sigmoid brings between 0 and 1.
    /// </summary>
    public async Task<float> ScoreAsync(string query, string document, CancellationToken ct = default) => (await ScoreAsync(query, new[] { document }, ct).ConfigureAwait(false))[0];

    /// <summary>The scores of several documents for one query (<see cref="ScoreAsync(string, string, CancellationToken)"/>), in the order of the documents.</summary>
    public async Task<float[]> ScoreAsync(string query, IReadOnlyList<string> documents, CancellationToken ct = default) => (await JudgeAsync(query, documents, ct).ConfigureAwait(false)).Select(v => v[0]).ToArray();

    /// <summary>All <see cref="Width"/> values of a reranker for each document, in the order of <see cref="Labels"/>.</summary>
    public async Task<float[][]> JudgeAsync(string query, IReadOnlyList<string> documents, CancellationToken ct = default)
    {
        if (!Ranks) throw new InvalidOperationException("this model gives vectors, no scores: compare those of the query and of the document (EmbedAsync)");
        return documents.Count == 0 ? Array.Empty<float[]>() : await ManyAsync(documents.Count, i => Tokenizer.EncodePair(query, documents[i], MaxTokens), ct).ConfigureAwait(false);
    }

    private void Vectors() { if (Ranks) throw new InvalidOperationException("this model is a reranker: it gives scores (ScoreAsync), no vectors"); }

    /// <summary>The results for texts that are tokens already, with their marks.</summary>
    internal async Task<float[][]> ManyAsync(int count, Func<int, (int[] Ids, int[]? Parts)> of, CancellationToken ct)
    {
        await _one.WaitAsync(ct).ConfigureAwait(false);
        try
        {
            // each result begins at a multiple of 256 bytes, so that no copy shares a binding with the one before
            int step = (Width + 63) & ~63; using var all = _accelerator.Allocate1D<float>((long)step * count);
            for (int i = 0; i < count; i++) { ct.ThrowIfCancellationRequested(); var (ids, parts) = of(i); await RunAsync(ids, parts, all.View.SubView((long)i * step, Width)).ConfigureAwait(false); }
            var read = await all.View.CopyToHostAsync().ConfigureAwait(false); return Enumerable.Range(0, count).Select(i => read[(i * step)..(i * step + Width)]).ToArray();
        }
        finally { _one.Release(); }
    }

    private async Task RunAsync(int[] ids, int[]? parts, ArrayView1D<float, Stride1D.Dense> result)
    {
        int n = ids.Length; Tensor Row(MemoryBuffer1D<float, Stride1D.Dense> of, string name) => new(of.View.SubView(0, n), new[] { 1, n }, name); static float[] Floats(int[] of) => Array.ConvertAll(of, v => (float)v);
        _ids.View.SubView(0, n).CopyFromCPU(Floats(ids)); var inputs = new Dictionary<string, Tensor> { ["input_ids"] = Row(_ids, "input_ids") };
        if (_places != null) inputs[GGUFGraphBuilder.PositionIds] = Row(_places, GGUFGraphBuilder.PositionIds);
        if (_parts != null)
        {
            if (parts != null) { _parts.View.SubView(0, n).CopyFromCPU(Floats(parts)); _partsZero = false; }
            else if (!_partsZero) { _parts.View.CopyFromCPU(new float[MaxTokens]); _partsZero = true; }       // a text alone is the first of two
            inputs[GGUFGraphBuilder.TokenTypeIds] = Row(_parts, GGUFGraphBuilder.TokenTypeIds);
        }
        var outputs = await _session.RunAsync(inputs).ConfigureAwait(false); result.CopyFrom(outputs[GGUFGraphBuilder.Pooled].Data.SubView(0, Width));       // the session takes its output back at the next run, which is queued behind this copy
    }

    /// <inheritdoc/>
    public void Dispose() { _session.Dispose(); _ids.Dispose(); _places?.Dispose(); _parts?.Dispose(); _ownedStream?.Dispose(); _one.Dispose(); }
}
