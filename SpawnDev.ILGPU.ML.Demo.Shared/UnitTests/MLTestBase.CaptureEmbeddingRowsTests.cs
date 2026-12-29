using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.GGUF;
using SpawnDev.ILGPU.ML.Kernels;
using SpawnDev.ILGPU.ML.Tensors;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.ML.Demo.Shared.UnitTests;

public abstract partial class MLTestBase
{
    /// <summary>
    /// <see cref="WebGPUDecodeCapture.TryCaptureAsync(InferenceSession, ArrayView1D{float, Stride1D.Dense}, GpuArgMax?)"/>: a decode step fed one embedding row
    /// (inputs_embeds) instead of a token id. On a tiny Qwen3 (test-models/qwen3-tiny.gguf, random weights, F32 K/V), after a 3-row prefill, four steps each with
    /// a DIFFERENT row: run directly, then with a capture whose input is the caller's view. Each later row is written into that view by a kernel (an Add of two
    /// device buffers) right before a replay that patches only the cursor. Every step's logits equal the direct step's, and the direct steps differ from one
    /// another, so a plan that kept the row it was recorded with could not pass. A token-id replay of the embedding plan is refused.
    /// </summary>
    [TestMethod]
    public async Task WebGPUDecodeCapture_EmbeddingRows_MatchDirectSteps() => await RunTest(async accelerator =>
    {
        if (accelerator.AcceleratorType != AcceleratorType.WebGPU) throw new UnsupportedTestException("WebGPU (the decode capture is WebGPU's)");
        var http = GetHttpClient() ?? throw new UnsupportedTestException("HttpClient not available");
        var bytes = await http.GetByteArrayAsync("test-models/qwen3-tiny.gguf");
        using var stream = new MemoryStream(bytes, writable: false);
        var header = await GGUFParser.ParseHeaderAsync(stream);
        int hidden = (int)header.EmbeddingLength;
        const int promptRows = 3, steps = 4;
        stream.Seek(0, SeekOrigin.Begin);
        using var session = await InferenceSession.CreateFromGGUFStreamAsync(accelerator, stream, acceptInputsEmbeds: true, parsedHeader: header);
        using var cache = GGUFDecodeKVCache.ForModel(accelerator, header, maxSeqLen: 16, KVCachePrecision.F32);
        session.EnableGGUFDecode(cache);

        // rows: the prompt, and each step's row as the sum of two device rows (a kernel writes it into the capture's view)
        var rng = new Random(1229);
        float[] Rand(int n) { var a = new float[n]; for (int i = 0; i < n; i++) a[i] = (float)(rng.NextDouble() * 2 - 1); return a; }
        using var prompt = accelerator.Allocate1D(Rand(promptRows * hidden));
        var partA = Rand(steps * hidden); var partB = Rand(steps * hidden);
        using var aBuf = accelerator.Allocate1D(partA);
        using var bBuf = accelerator.Allocate1D(partB);
        using var stepRows = accelerator.Allocate1D(partA.Select((v, i) => v + partB[i]).ToArray());
        using var row = accelerator.Allocate1D<float>(hidden);      // the caller's view: the capture's input
        using var ew = new ElementWiseKernels(accelerator);

        Dictionary<string, Tensor> Rows(ArrayView1D<float, Stride1D.Dense> v, int n) => new() { ["inputs_embeds"] = new Tensor(v.SubView(0, (long)n * hidden), new[] { 1, n, hidden }, "inputs_embeds") };
        async Task<float[]> LastRow(IReadOnlyDictionary<string, Tensor> o)
        {
            var t = o.TryGetValue("logits", out var l) ? l : o.Values.First();
            int vocab = t.Shape[^1], rows = t.ElementCount / vocab;
            return await t.Data.SubView((long)(rows - 1) * vocab, vocab).CopyToHostAsync();
        }
        static float MaxDiff(float[] a, float[] b) { float d = 0; for (int i = 0; i < a.Length; i++) d = Math.Max(d, Math.Abs(a[i] - b[i])); return d; }

        // the reference: every step run directly
        session.ResetGGUFDecode();
        await session.RunDecodeStepAsync(Rows(prompt.View, promptRows));
        var direct = new float[steps][];
        for (int s = 0; s < steps; s++) direct[s] = await LastRow(await session.RunDecodeStepAsync(Rows(stepRows.View.SubView((long)s * hidden, hidden), 1)));
        for (int s = 1; s < steps; s++)
            if (MaxDiff(direct[s], direct[s - 1]) < 1e-3f) throw new Exception($"direct steps {s - 1} and {s} give the same logits: the test could not see a plan that kept its row");

        // the capture: step 0 records with the row in the view, later steps get theirs from the kernel
        session.ResetGGUFDecode();
        await session.RunDecodeStepAsync(Rows(prompt.View, promptRows));
        ew.Add(aBuf.View.SubView(0, hidden), bBuf.View.SubView(0, hidden), row.View, hidden);
        using var cap = await WebGPUDecodeCapture.TryCaptureAsync(session, row.View) ?? throw new Exception("TryCaptureAsync returned null on WebGPU");
        if (!cap.TakesEmbeddings) throw new Exception("the plan does not say it takes embeddings");
        var got = new float[steps][];
        got[0] = await LastRow(cap.StepOutputs);
        for (int s = 1; s < steps; s++)
        {
            ew.Add(aBuf.View.SubView((long)s * hidden, hidden), bBuf.View.SubView((long)s * hidden, hidden), row.View, hidden);
            got[s] = (float[])(await cap.PatchAndReadLogitsAsync(promptRows + s)).Clone();
        }
        float worst = 0;
        for (int s = 0; s < steps; s++)
        {
            float d = MaxDiff(direct[s], got[s]);
            worst = Math.Max(worst, d);
            if (d > 1e-4f) throw new Exception($"step {s} ({(s == 0 ? "the captured step" : "replayed")}): max |logit difference| {d:G3} from the direct step");
        }

        bool refused = false;
        try { await cap.PatchAndReadLogitsAsync(1f, promptRows + steps); }
        catch (InvalidOperationException) { refused = true; }
        if (!refused) throw new Exception("a token-id replay of an embedding plan was not refused");

        Console.WriteLine($"[CaptureEmbeddingRows] {steps} steps with different rows (1 captured, {steps - 1} replayed): max |logit difference| {worst:G3} from the direct steps; {cap.DispatchCount} dispatches");
        return $"{steps} steps, max error {worst:G3}";
    });

    /// <summary>
    /// The embedding-row capture refuses what it cannot run right: models that read per-layer rows of their token ids besides the embeddings (Gemma 4 E2B / E4B:
    /// test-models/gemma4e-tiny.gguf; Qwen4: qwen4exp-tiny.gguf), either when the session is created with acceptInputsEmbeds or when the capture is asked for; and a
    /// session that takes token ids only (qwen3-tiny.gguf created without acceptInputsEmbeds).
    /// </summary>
    [TestMethod]
    public async Task WebGPUDecodeCapture_EmbeddingRows_RefusedWhereTheyCannotRun() => await RunTest(async accelerator =>
    {
        var http = GetHttpClient() ?? throw new UnsupportedTestException("HttpClient not available");
        var notes = new List<string>();
        async Task<string> Refusal(string file, bool embeds)
        {
            var bytes = await http.GetByteArrayAsync("test-models/" + file);
            using var stream = new MemoryStream(bytes, writable: false);
            var header = await GGUFParser.ParseHeaderAsync(stream);
            stream.Seek(0, SeekOrigin.Begin);
            InferenceSession session;
            try { session = await InferenceSession.CreateFromGGUFStreamAsync(accelerator, stream, acceptInputsEmbeds: embeds, parsedHeader: header); }
            catch (Exception e) when (embeds) { return $"{file}: refused when loaded with acceptInputsEmbeds ({e.GetType().Name})"; }
            using (session)
            using (var row = accelerator.Allocate1D<float>(header.EmbeddingLength))
            {
                try
                {
                    using var cap = await WebGPUDecodeCapture.TryCaptureAsync(session, row.View);
                    throw new Exception($"{file}: an embedding-row capture was {(cap == null ? "attempted (null, not refused)" : "made")}");
                }
                catch (NotSupportedException e) { return $"{file}: capture refused ({e.Message})"; }
            }
        }
        notes.Add(await Refusal("gemma4e-tiny.gguf", embeds: true));
        notes.Add(await Refusal("qwen4exp-tiny.gguf", embeds: true));
        notes.Add(await Refusal("qwen3-tiny.gguf", embeds: false));
        var report = string.Join(" | ", notes);
        Console.WriteLine("[CaptureEmbeddingRows] " + report);
        return report;
    });
}
