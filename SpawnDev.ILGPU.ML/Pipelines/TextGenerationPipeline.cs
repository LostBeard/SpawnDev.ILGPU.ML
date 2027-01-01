using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.Kernels;
using SpawnDev.ILGPU.ML.Preprocessing;
using SpawnDev.ILGPU.ML.Tensors;
using System.Diagnostics;

namespace SpawnDev.ILGPU.ML.Pipelines;

/// <summary>
/// Text generation with an ONNX language model that gives logits [1, sequence, vocabulary].
/// </summary>
/// <remarks>
/// Load an export WITH a past: <c>decoder_model_merged.onnx</c> (Xenova, onnx-community), or a model that takes <c>past_key_values.*</c>. The keys and values of the
/// text are then kept, and a token costs one position. A plain <c>decoder_model.onnx</c> works too, but computes the whole text again for every token.
/// For chat models use GGUF files and <see cref="GgufTextGenerationPipeline"/>.
///
/// Usage:
///   var pipeline = new TextGenerationPipeline(session, accelerator);
///   pipeline.LoadTokenizer(tokenizerJson);
///   var result = await pipeline.GenerateAsync("The cat sat on the", maxNewTokens: 20);
///   Console.WriteLine(result.Text);
/// </remarks>
public class TextGenerationPipeline : IDisposable
{
    private readonly Accelerator _accelerator;
    private readonly InferenceSession _session;
    private BPETokenizer? _tokenizer;
    private DecoderPast? _past;
    private bool _pastLooked;

    /// <summary>For tests: null = as the model allows; true = the past grows with every token; false = no past is kept.</summary>
    internal bool? GrowingPast { get; set; }

    /// <summary>Whether the model's keys and values are kept from token to token (see the remarks of this class).</summary>
    public bool KeepsPast => Past != null;

    private DecoderPast? Past
    {
        get
        {
            if (!_pastLooked) { _pastLooked = true; if (GrowingPast != false) _past = DecoderPast.For(_session, _accelerator, GrowingPast == true); }
            return _past;
        }
    }

    public int MaxNewTokens { get; set; } = 50;
    public float Temperature { get; set; } = 1.0f;

    /// <summary>Cache shape-derived runtime constants across the fixed-shape decode steps (skips the
    /// ~643 readback GPU round-trips after step 0). Default on. Exposed so a correctness probe can
    /// compare cached vs uncached output.</summary>
    public bool UseShapeReadbackCache { get; set; } = true;

    /// <summary>DIAGNOSTIC: per-step timing lines captured during the most recent <see cref="GenerateAsync"/>
    /// when <see cref="InferenceSession.VerboseLogging"/> is set. A test can read this (the WASM browser
    /// console is not piped into PMT stdout) to inspect the recompile/forward/readback/pool-churn split.</summary>
    public List<string> StepTimings { get; } = new();

    public TextGenerationPipeline(InferenceSession session, Accelerator accelerator)
    {
        _session = session;
        _session.OutputsLiveUntilNextRun = true;   // pool-rented outputs go back at the next run (each run's are consumed before it); unflagged, every run leaked one output set (found 2026-11-06 with YOLO's per-frame leak)
        _accelerator = accelerator;
    }

    public void LoadTokenizer(string tokenizerJson)
    {
        _tokenizer = BPETokenizer.LoadFromTokenizerJson(tokenizerJson);
    }

    /// <summary>
    /// Generate text from a prompt, greedily or as <paramref name="config"/> says.
    /// </summary>
    /// <param name="config">Optional sampling configuration (strategy, temperature, top-k/top-p,
    /// repetition penalty, seed). When null the pipeline uses pure GREEDY argmax — this keeps the
    /// deterministic GPT-2==ORT reference tests bit-exact. Sampling is OPT-IN and is what the demo
    /// uses to escape greedy's degenerate repetition loops on a small model like DistilGPT-2.</param>
    /// <param name="onToken">Optional progress callback invoked after EACH generated token with
    /// (tokenCount, decodedTextSoFar). Lets a UI stream tokens live instead of showing nothing until
    /// the whole generation completes. Awaited so a Blazor UI
    /// can <c>StateHasChanged</c> between steps.</param>
    public async Task<TextGenerationResult> GenerateAsync(string prompt, int? maxNewTokens = null,
        GenerationConfig? config = null, Func<int, string, Task>? onToken = null)
    {
        if (_tokenizer == null) throw new InvalidOperationException("Tokenizer not loaded.");
        return await GenerateAsync(prompt, _tokenizer.Encode(prompt), maxNewTokens, config, onToken);
    }

    /// <summary>The same from token ids. Without a tokenizer the result has only the new <see cref="TextGenerationResult.GeneratedTokenIds"/> and no text.</summary>
    public Task<TextGenerationResult> GenerateAsync(IReadOnlyList<int> promptTokens, int? maxNewTokens = null, GenerationConfig? config = null, Func<int, string, Task>? onToken = null)
        => GenerateAsync(Decode(promptTokens), promptTokens, maxNewTokens, config, onToken);

    private string Decode(IEnumerable<int> tokens) => _tokenizer?.Decode(tokens.ToArray()) ?? "";

    private async Task<TextGenerationResult> GenerateAsync(string prompt, IReadOnlyList<int> promptTokens, int? maxNewTokens, GenerationConfig? config, Func<int, string, Task>? onToken)
    {
        // Token-count precedence: explicit param > config.MaxNewTokens (only if the caller SET it -
        // it's int? defaulting to null) > this pipeline's MaxNewTokens. The config default is null on
        // purpose: passing a GenerationConfig for sampling must NOT silently override an explicitly-set
        // pipeline.MaxNewTokens. (It used to default to 128, which made sampled generations quietly run
        // 128 tokens regardless of pipeline.MaxNewTokens - which on a slow backend looked like a hang.)
        int maxTokens = maxNewTokens ?? config?.MaxNewTokens ?? MaxNewTokens;
        // Seeded RNG → reproducible sampling (a seeded test asserts identical output across two runs);
        // unseeded → Random.Shared for normal generation. Created once so the whole decode shares a stream.
        var rng = config?.Seed is int seed ? new Random(seed) : Random.Shared;
        StepTimings.Clear();
        var sw = Stopwatch.StartNew();

        var allTokens = new List<int>(promptTokens);

        // WITHOUT a past: run the decoder at a CONSTANT length (the prompt and everything that will be generated), the unused positions filled up at the end. No
        // position attends to a later one, so the logits behind the last real token are those of a run without the filling, and every step has the same shapes:
        // the graph is compiled once, and what it reads back about shapes is known after the first step (CacheShapeReadbacks).
        const int GPT2_MAX_POSITIONS = 1024;
        var past = Past;
        int ctx = Math.Min(promptTokens.Count + maxTokens, past is { MaxLength: < int.MaxValue } ? past.MaxLength : GPT2_MAX_POSITIONS);
        past?.Begin(ctx);
        const float PadToken = 50256f; // GPT-2 EOS as pad — never read (causal), value is irrelevant.
        string? idsName = null, maskName = null, positionsName = null;             // a merged decoder lists its past and its branch among the inputs: left out here
        if (past == null)
        {
            foreach (var name in _session.InputNames)
                if (name == InferenceSession.UseCacheBranch || name.StartsWith(InferenceSession.PastPrefix, StringComparison.Ordinal)) continue;
                else if (idsName == null) idsName = name;
                else if (maskName == null && !name.Contains("position", StringComparison.Ordinal)) maskName = name;
                else positionsName ??= name;
            if (_session.BranchInputs.Contains(InferenceSession.UseCacheBranch)) _session.SetInputValue(InferenceSession.UseCacheBranch, false);
        }
        // Shape-derived runtime constants are identical across the fixed-shape steps — cache them so
        // steps 1+ skip the readback round-trips. Safe: this loop only ever feeds one shape.
        _session.CacheShapeReadbacks = UseShapeReadbackCache;

        int whole = past == null ? ctx : 1;
        var idsFloat = new float[whole];
        var maskFloat = new float[whole];
        var posFloat = new float[whole];
        for (int i = 0; i < whole; i++) { maskFloat[i] = 1f; posFloat[i] = i; }

        // Greedy selection stays GPU-side (read back one index, not the vocab). Sampling needs the host
        // distribution, so it reuses ONE readback buffer across tokens instead of allocating per token.
        using var argmax = new GpuArgMax(_accelerator);
        // Fixed-shape inputs: allocate once, CopyFromCPU each step (never dispose mid-loop — WebGPU lifetime).
        using var idsBuf = _accelerator.Allocate1D(idsFloat);
        using var maskBuf = _accelerator.Allocate1D(maskFloat);
        using var posBuf = _accelerator.Allocate1D(posFloat);
        MemoryBuffer1D<float, Stride1D.Dense>? sampleBuf = null;
        for (int step = 0; step < maxTokens; step++)
        {
            int valid = allTokens.Count;       // number of real tokens so far
            if (valid >= ctx) break;           // fixed window full
            var runSw = Stopwatch.StartNew();
            ArrayView1D<float, Stride1D.Dense> last;           // the logits behind the last token
            if (past != null) last = await past.ReadAsync(step == 0 ? allTokens : allTokens.GetRange(valid - 1, 1));
            else
            {
                // Only input_ids changes per step; mask/pos are constant. Pad the tail.
                for (int i = 0; i < ctx; i++) idsFloat[i] = i < valid ? allTokens[i] : PadToken;
                idsBuf.View.CopyFromCPU(idsFloat);

                var inputs = new Dictionary<string, Tensor> { [idsName!] = new Tensor(idsBuf.View, new[] { 1, ctx }) };
                if (maskName != null) inputs[maskName] = new Tensor(maskBuf.View, new[] { 1, ctx });
                if (positionsName != null) inputs[positionsName] = new Tensor(posBuf.View, new[] { 1, ctx });

                var outputs = await _session.RunAsync(inputs);
                await _accelerator.SynchronizeAsync(); // flush forward GPU work so the timing attributes it to this step
                var output = outputs[_session.OutputNames[0]];

                // the logits at the last REAL token's position (not the padded tail): [1, ctx, vocab]
                int width = output.Shape.Length >= 3 ? output.Shape[^1] : 50257;
                int seqLen = output.Shape.Length >= 3 ? output.Shape[^2] : 1;
                int lastOffset = Math.Min(valid - 1, seqLen - 1) * width;
                if (lastOffset + width > output.ElementCount) lastOffset = Math.Max(0, output.ElementCount - width);
                last = output.Data.SubView(lastOffset, width);
            }
            runSw.Stop();
            int vocabSize = (int)last.Length;

            var readSw = Stopwatch.StartNew();
            int nextToken = 0;
            float[]? logits = null;   // host distribution — ONLY the sampling path needs it (filled below)
            if (config == null || config.Strategy == "greedy")
            {
                // Greedy stays GPU-side: read back only the winning index, not the whole ~50K-float vocab
                // every token (Rule 4: no unnecessary copies). GpuArgMax tie-breaks lowest-index — bit-exact
                // vs the ORT reference (matches TextGenerationSampler.Greedy's first-max-wins).
                nextToken = await argmax.ArgMaxAsync(last, vocabSize);
            }
            else
            {
                // Sampling needs the full distribution on the host. Reuse ONE readback buffer across tokens (no
                // per-token GPU alloc) + CopyFrom (native GPU->GPU copy, no Scale temp-dispatch); sample below.
                logits = await ReadRowAsync();
            }
            readSw.Stop();
            async Task<float[]> ReadRowAsync()
            {
                sampleBuf ??= _accelerator.Allocate1D<float>(vocabSize);
                sampleBuf.View.CopyFrom(last);
                await _accelerator.SynchronizeAsync();
                return await sampleBuf.CopyToHostAsync<float>(0, vocabSize);
            }
            int DrawHere(float[] row) => config?.Strategy switch
            {
                "top_k" => TextGenerationSampler.TopK(row, config.TopK, config.Temperature, rng),
                "top_p" => TextGenerationSampler.TopP(row, config.TopP, config.Temperature, rng),
                _ => TextGenerationSampler.Greedy(row),
            };

            // DIAGNOSTIC: attribute per-step decode cost to CPU recompile vs GPU forward vs readback.
            // Always recorded into StepTimings (cheap strings, so a test can inspect them in-process —
            // the primary consumption path — without turning on VerboseLogging); only echoed to the
            // console when VerboseLogging is set. Echo via Console.WriteLine (stdout/console.log), NEVER
            // Console.Error — in Blazor WASM stderr makes the #blazor-error-ui bar appear, which PMT
            // flags as a FAILED test even when the body succeeded. (Tests read StepTimings, not this echo.)
            {
                double recompileMs = _session.LastRecompileMs;
                double runMs = runSw.Elapsed.TotalMilliseconds;
                var line = $"[textgen-timing] step {step} ctx={ctx} valid={valid}: " +
                    $"recompile={recompileMs:F0}ms forward={Math.Max(0, runMs - recompileMs):F0}ms " +
                    $"readback={readSw.Elapsed.TotalMilliseconds:F0}ms (run={runMs:F0}ms) " +
                    $"poolBuffers={_session.LastExecutorBufferCount}";
                StepTimings.Add(line);
                if (InferenceSession.VerboseLogging) Console.WriteLine(line);
            }

            // Pick the next token. Default (config == null) is pure greedy argmax — computed GPU-side above
            // (bit-exact vs the GPT-2==ORT reference). Sampling (top-k / top-p / temperature / repetition
            // penalty) is opt-in via GenerationConfig — it's what the demo uses so DistilGPT-2 doesn't
            // collapse into "the first time I saw the first time I saw" greedy loops — and picks from the
            // host logits read above.
            if (logits != null)
            {
                // Repetition penalty first (in-place on the CPU logits), THEN strategy sampling.
                if (config!.RepetitionPenalty != 1.0f)
                {
                    var said = TextGenerationSampler.PenaltyWindow(allTokens.GetRange(promptTokens.Count, allTokens.Count - promptTokens.Count), 0, config.PenaltyRestFrom, config.PenaltyRestTo, out bool rests);
                    if (!rests) TextGenerationSampler.ApplyRepetitionPenalty(logits, promptTokens.Concat(said).ToArray(), config.RepetitionPenalty);
                }
                nextToken = DrawHere(logits);
            }
            if (config?.Constraint is { } form)
            {
                if (!form.Fits(nextToken)) { logits ??= await ReadRowAsync(); form.LeaveOutOf(logits); nextToken = DrawHere(logits); }
                form.Add(nextToken);
            }

            // Check for EOS — GPT-2's fixed EOS (50256) always stops; an explicit config EOS also stops.
            if (nextToken == 50256 || (config != null && config.EosTokenId >= 0 && nextToken == config.EosTokenId))
                break;

            allTokens.Add(nextToken);

            // Stream progress to the caller (live token count + partial text) so a UI can show
            // generation advancing instead of a frozen "0 tokens" until the whole run finishes.
            if (onToken != null)
            {
                var soFar = Decode(allTokens.Skip(promptTokens.Count));
                await onToken(allTokens.Count - promptTokens.Count, soFar);
            }
        }
        sampleBuf?.Dispose();

        sw.Stop();

        // Decode generated tokens
        var generatedTokens = allTokens.Skip(promptTokens.Count).ToArray();
        string generatedText = Decode(generatedTokens);

        return new TextGenerationResult
        {
            Text = prompt + generatedText,
            GeneratedText = generatedText,
            GeneratedTokenIds = generatedTokens,
            PromptTokenCount = promptTokens.Count,
            GeneratedTokenCount = generatedTokens.Length,
            TotalTokenCount = allTokens.Count,
            InferenceTimeMs = sw.Elapsed.TotalMilliseconds,
            TokensPerSecond = generatedTokens.Length / (sw.Elapsed.TotalSeconds + 1e-9),
        };
    }

    public void Dispose() { _past?.Dispose(); _session?.Dispose(); }
}

/// <summary>Result from text generation.</summary>
public class TextGenerationResult
{
    public string Text { get; init; } = "";
    public string GeneratedText { get; init; } = "";
    /// <summary>The newly generated token IDs (excludes the prompt), in order. Lets callers compare
    /// against a reference greedy decode (e.g. an ORT-produced fixture) without re-tokenizing text.</summary>
    public int[] GeneratedTokenIds { get; init; } = Array.Empty<int>();
    public int PromptTokenCount { get; init; }
    public int GeneratedTokenCount { get; init; }
    public int TotalTokenCount { get; init; }
    public double InferenceTimeMs { get; init; }
    public double TokensPerSecond { get; init; }
}
