using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.GGUF;
using SpawnDev.ILGPU.ML.Kernels;
using SpawnDev.ILGPU.ML.Tensors;

namespace SpawnDev.ILGPU.ML.Qwen3Tts;

/// <summary>
/// The Qwen3-TTS code predictor: from the talker's normed hidden state and the frame's codebook-0 code, it picks codebooks 1..15 one at a time.
/// Its stack is a plain Qwen3 (<see cref="Qwen3TtsGguf.CodePredictorView"/>, run by the qwen3 graph with <c>inputs_embeds</c> and its own K/V cache,
/// reset every frame); step g applies head g (cstr: code_pred.output.g) to the final norm of the last row, and the code it picks comes back in as
/// row g of codec table g (cstr: code_pred.token_embd.g). Heads and tables stay quantized on the device.
/// <para>
/// The 0.6B's code predictor is as wide as its talker, so the rows go in as they are; the 1.7B's has an input projection (small_to_mtp), not read yet.
/// </para>
/// </summary>
public sealed class Qwen3TtsCodePredictor : IDisposable
{
    readonly Accelerator _acc;
    readonly InferenceSession _session;
    readonly GGUFDecodeKVCache _cache;
    readonly FusedDequantMatMul _matmul;
    readonly FusedDequantGather _gather;
    readonly ElementWiseKernels _ew;
    readonly (MemoryBuffer1D<byte, Stride1D.Dense> Buf, GGMLType Type)[] _heads, _tables;
    readonly MemoryBuffer1D<float, Stride1D.Dense> _rows, _logits, _id;

    /// <summary>Width of the rows in (the talker's).</summary>
    public int Hidden { get; }
    /// <summary>Codes per codebook (2048 in the real model).</summary>
    public int Vocab { get; }
    /// <summary>Codebooks this predicts: 15 (1..15; the talker gives codebook 0).</summary>
    public int Groups => _heads.Length;

    Qwen3TtsCodePredictor(Accelerator acc, InferenceSession session, GGUFDecodeKVCache cache,
        (MemoryBuffer1D<byte, Stride1D.Dense>, GGMLType)[] heads, (MemoryBuffer1D<byte, Stride1D.Dense>, GGMLType)[] tables, int hidden, int vocab)
    {
        _acc = acc; _session = session; _cache = cache; _heads = heads; _tables = tables; Hidden = hidden; Vocab = vocab;
        _matmul = new FusedDequantMatMul(acc); _gather = new FusedDequantGather(acc); _ew = new ElementWiseKernels(acc);
        _rows = acc.Allocate1D<float>(2L * hidden); _logits = acc.Allocate1D<float>(vocab); _id = acc.Allocate1D<float>(1);
    }

    /// <summary>Load from a Qwen3-TTS GGUF (cstr's layout): the stack through the graph builder, the heads and tables raw. The stream must be seekable
    /// and stay open while this lives (the session reads its weights from it at load).</summary>
    public static async Task<Qwen3TtsCodePredictor> LoadAsync(Accelerator acc, Stream gguf, GGUFModel? header = null, KVCachePrecision kvPrecision = KVCachePrecision.F16,
        CancellationToken ct = default)
    {
        header ??= await GGUFParser.ParseHeaderAsync(gguf, ct).ConfigureAwait(false);
        if (header.FindTensor("code_pred.small_to_mtp.weight") != null)
            throw new NotSupportedException($"{header.Name}: a code predictor with an input projection (the 1.7B's small_to_mtp) is not read yet");
        var view = Qwen3TtsGguf.CodePredictorView(header);
        int hidden = (int)view.EmbeddingLength, vocab = (int)view.VocabSize;
        int groups = 0;
        while (header.FindTensor($"code_pred.output.{groups}.weight") != null) groups++;
        if (groups == 0 || Enumerable.Range(0, groups).Any(g => header.FindTensor($"code_pred.token_embd.{g}.weight") == null))
            throw new InvalidDataException($"{header.Name}: {groups} code_pred.output heads, and not as many code_pred.token_embd tables");

        var owned = new List<IDisposable>();
        async Task<(MemoryBuffer1D<byte, Stride1D.Dense>, GGMLType)> Raw(string name, bool matmul)
        {
            var t = header.FindTensor(name)!;
            if (matmul ? !FusedDequantMatMul.Accepts(t.Type) : !FusedDequantGather.Accepts(t.Type))
                throw new NotSupportedException($"{name} is {t.Type}, which the {(matmul ? "quantized matmul" : "quantized gather")} does not read");
            if (t.Dimensions[0] != hidden || t.Dimensions[1] != vocab)
                throw new InvalidDataException($"{name} is [{string.Join(",", t.Dimensions)}], not [{hidden},{vocab}]");
            long n = GGMLTypes.TypeSize(t.Type, (long)hidden * vocab);
            var buf = acc.Allocate1D<byte>((n + 3) / 4 * 4);
            owned.Add(buf);
            gguf.Seek(header.GetTensorDataOffset(t), SeekOrigin.Begin);
            await buf.View.SubView(0, n).CopyFromStreamAsync(gguf, 16 << 20, ct).ConfigureAwait(false);
            return (buf, t.Type);
        }
        try
        {
            var heads = new (MemoryBuffer1D<byte, Stride1D.Dense>, GGMLType)[groups];
            var tables = new (MemoryBuffer1D<byte, Stride1D.Dense>, GGMLType)[groups];
            for (int g = 0; g < groups; g++) { heads[g] = await Raw($"code_pred.output.{g}.weight", matmul: true); tables[g] = await Raw($"code_pred.token_embd.{g}.weight", matmul: false); }
            gguf.Seek(0, SeekOrigin.Begin);
            var session = await InferenceSession.CreateFromGGUFStreamAsync(acc, gguf, ct: ct, acceptInputsEmbeds: true, parsedHeader: view,
                graphTransform: Qwen3TtsGguf.ExposeHidden(hidden), lastPositionLogits: true).ConfigureAwait(false);
            owned.Add(session);
            var cache = GGUFDecodeKVCache.ForModel(acc, view, maxSeqLen: groups + 2, kvPrecision);
            owned.Add(cache);
            session.EnableGGUFDecode(cache);
            return new Qwen3TtsCodePredictor(acc, session, cache, heads, tables, hidden, vocab);
        }
        catch
        {
            foreach (var o in owned) o.Dispose();
            throw;
        }
    }

    /// <summary>
    /// One frame: codebooks 1..<see cref="Groups"/> for the talker's normed hidden state <paramref name="talkerHidden"/> and the talker's codec row of
    /// the frame's codebook-0 code <paramref name="code0Row"/> (both <see cref="Hidden"/> wide, on the device). <paramref name="pick"/> gets each
    /// step's logits (<see cref="Vocab"/> of them, on the host) and the step (0 = codebook 1) and returns the code.
    /// </summary>
    public async Task<int[]> PredictAsync(ArrayView1D<float, Stride1D.Dense> talkerHidden, ArrayView1D<float, Stride1D.Dense> code0Row, Func<float[], int, int> pick)
    {
        _session.ResetGGUFDecode();
        _rows.View.SubView(0, Hidden).CopyFrom(talkerHidden.SubView(0, Hidden));
        _rows.View.SubView(Hidden, Hidden).CopyFrom(code0Row.SubView(0, Hidden));
        var codes = new int[Groups];
        int rows = 2;
        for (int g = 0; g < Groups; g++)
        {
            var outputs = await _session.RunDecodeStepAsync(new Dictionary<string, Tensor>
            {
                ["inputs_embeds"] = new Tensor(_rows.View.SubView(0, (long)rows * Hidden), new[] { 1, rows, Hidden }, "inputs_embeds"),
            });
            var hidden = outputs[Qwen3TtsGguf.HiddenOutput];
            long last = hidden.ElementCount / Hidden - 1;
            _matmul.Forward(hidden.Data.SubView(last * Hidden, Hidden), _heads[g].Buf.View, _logits.View, 1, Hidden, Vocab, _heads[g].Type);
            var logits = await SpawnDev.ILGPU.SpawnDevContextExtensions.CopyToHostAsync<float>(_logits.View);
            codes[g] = pick(logits, g);
            if (g == Groups - 1) break;
            _id.View.CopyFromCPU(new float[] { codes[g] });
            _gather.GatherAxis0(_tables[g].Buf.View, _id.View, _rows.View.SubView(0, Hidden), 1, Hidden, Vocab, _tables[g].Type);
            rows = 1;
        }
        return codes;
    }

    /// <summary>Add row codes[g] of codec table g, for every g, to <paramref name="row"/> (<see cref="Hidden"/> wide, on the device): the code
    /// predictor's part of the talker's next input (the talker adds its own codebook-0 row and the text row).</summary>
    public void AddCodecRows(int[] codes, ArrayView1D<float, Stride1D.Dense> row)
    {
        if (codes.Length != Groups) throw new ArgumentException($"{codes.Length} codes, the code predictor has {Groups} tables", nameof(codes));
        for (int g = 0; g < Groups; g++)
        {
            _id.View.CopyFromCPU(new float[] { codes[g] });
            _gather.GatherAxis0(_tables[g].Buf.View, _id.View, _rows.View.SubView(0, Hidden), 1, Hidden, Vocab, _tables[g].Type);
            _ew.AddInPlace(row.SubView(0, Hidden), _rows.View.SubView(0, Hidden), Hidden);
        }
    }

    public void Dispose()
    {
        _session.DisableGGUFDecode();
        _session.Dispose(); _cache.Dispose(); _matmul.Dispose(); _gather.Dispose(); _ew.Dispose();
        foreach (var (b, _) in _heads) b.Dispose();
        foreach (var (b, _) in _tables) b.Dispose();
        _rows.Dispose(); _logits.Dispose(); _id.Dispose();
    }
}
