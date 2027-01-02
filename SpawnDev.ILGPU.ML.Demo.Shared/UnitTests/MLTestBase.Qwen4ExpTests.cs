using System.Text.Json;
using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.Tensors;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.ML.Demo.Shared.UnitTests;

public abstract partial class MLTestBase
{
    // Qwen4 (GGUF arch qwen4exp) on the tiny synthetic model test-models/qwen4exp-tiny.gguf: real structure (4 hyper-
    // connection streams, Gated DeltaNet blocks with the sigmoid gate and merged projections, a gated full-attention
    // block, PLE n-gram hash on block 1, 8 experts top 2 + shared expert), toy sizes, IQ4_NL / Q8_0 / Q4_K / F32 weights.
    // The expected values come from the numpy reference (tools/qwen4exp-ref/make_synthetic_gguf.py, seeded), which
    // matches llama.cpp to 0.0003 in log-probability on an F32 cut of the real 35B model; llama.cpp also loads this
    // very file and agrees to 0.003 (its CPU path quantizes activations).

    private async Task<(byte[] Gguf, JsonElement Expected)> LoadQwen4Tiny()
    {
        var http = GetHttpClient() ?? throw new UnsupportedTestException("HttpClient not available");
        var gguf = await http.GetByteArrayAsync("test-models/qwen4exp-tiny.gguf");
        var json = await http.GetStringAsync("test-models/qwen4exp-tiny.expected.json");
        return (gguf, JsonDocument.Parse(json).RootElement);
    }

    /// <summary>The tiny model with another sparse-attention budget (attention.indexer.top_k, 2048 in the file): 8 keeps two blocks of 4, so 12 tokens already need the selection.</summary>
    private static byte[] Qwen4WithTopK(byte[] gguf, uint topK)
    {
        var key = System.Text.Encoding.UTF8.GetBytes("qwen4exp.attention.indexer.top_k");
        int at = gguf.AsSpan().IndexOf(key) + key.Length;                                   // then the value's type (4 = uint32) and the value
        if (at < key.Length || BitConverter.ToUInt32(gguf, at) != 4 || BitConverter.ToUInt32(gguf, at + 4) != 2048) throw new Exception("qwen4exp-tiny.gguf: indexer.top_k is not where it was");
        var copy = (byte[])gguf.Clone();
        BitConverter.TryWriteBytes(copy.AsSpan(at + 4), topK);
        return copy;
    }

    /// <summary>The logits of every position with a budget of two blocks, where 19 of 30 positions choose, against the numpy reference (equal to llama.cpp within its own rounding at every length):
    /// in one pass, token by token, and with prompts that end inside a block and on both sides of the limit.</summary>
    [TestMethod(Timeout = 300000)]
    public async Task Qwen4Exp_SparseAttention_MatchesReference() => await RunTest(async accelerator =>
    {
        RequireAtomicsAndScatter(accelerator);
        using var _simt = PinSimtGemm();
        var (file, _) = await LoadQwen4Tiny();
        var expected = JsonDocument.Parse(await GetHttpClient()!.GetStringAsync("test-models/qwen4exp-tiny-qsa.expected.json")).RootElement;
        var bytes = Qwen4WithTopK(file, (uint)expected.GetProperty("top_k").GetInt32());
        var tokens = expected.GetProperty("tokens").EnumerateArray().Select(t => (float)t.GetInt32()).ToArray();
        var want = Qwen4Logits(expected);
        var margins = expected.GetProperty("top1_margin").EnumerateArray().Select(m => m.GetSingle()).ToArray();
        int vocab = want[0].Length, T = tokens.Length; float worst = 0f;
        using var session = InferenceSession.CreateFromGGUF(accelerator, bytes);
        using (var input = accelerator.Allocate1D(tokens))
        {
            var o = await session.RunAsync(new Dictionary<string, Tensor> { ["input_ids"] = new Tensor(input.View, new[] { 1, T }, "input_ids") });
            var logits = o.TryGetValue("logits", out var l) ? l : o.Values.First();
            using var read = accelerator.Allocate1D<float>(T * vocab);
            await read.View.CopyFromAsync(logits.Data.SubView(0, T * vocab));
            await accelerator.SynchronizeAsync();
            var got = await read.CopyToHostAsync<float>(0, T * vocab);
            for (int pos = 0; pos < T; pos++) worst = MathF.Max(worst, Qwen4CompareLogits("sparse, one pass", pos, got.AsSpan(pos * vocab, vocab), want[pos], margins[pos]));
        }
        using var kv = Qwen4KvCache(accelerator, bytes, 64);
        session.EnableGGUFDecode(kv);
        try
        {
            foreach (int prefill in new[] { 1, 6, 11, 12, 19 })
            {
                session.ResetGGUFDecode();
                string what = $"sparse, prefill {prefill} + decode";
                var first = await Qwen4DecodeStep(accelerator, session, tokens[..prefill], vocab);
                for (int pos = 0; pos < prefill; pos++) worst = MathF.Max(worst, Qwen4CompareLogits(what, pos, first.AsSpan(pos * vocab, vocab), want[pos], margins[pos]));
                for (int pos = prefill; pos < T; pos++) worst = MathF.Max(worst, Qwen4CompareLogits(what, pos, await Qwen4DecodeStep(accelerator, session, new[] { tokens[pos] }, vocab), want[pos], margins[pos]));
            }
            if (session.ContextWarning != null) throw new Exception($"the selection is built, but: {session.ContextWarning}");
            Console.WriteLine($"[qwen4exp sparse] one pass and 5 decodes x {T} positions match the reference, largest error {worst:G3}");
        }
        finally { session.DisableGGUFDecode(); }
    });

    /// <summary>
    /// A recorded step (WebGPU) does the same work for every token, so in it Qwen4's sparse attention makes the key of the unfinished block too, looks through all the blocks the store has room for, and the n-gram rows of a token come
    /// from the host beforehand. Decoding that way has the bits of the ordinary way, below and above the context length where blocks are chosen, also when the two ways take turns and after a prompt of several tokens. All backends:
    /// the operators know nothing of a recording.
    /// </summary>
    [TestMethod(Timeout = 300000)]
    public async Task Qwen4Exp_StepsAllAlike_GiveTheSameBits() => await RunTest(async accelerator =>
    {
        RequireAtomicsAndScatter(accelerator); using var _simt = PinSimtGemm(); var (file, _) = await LoadQwen4Tiny();
        var expected = JsonDocument.Parse(await GetHttpClient()!.GetStringAsync("test-models/qwen4exp-tiny-qsa.expected.json")).RootElement; var bytes = Qwen4WithTopK(file, (uint)expected.GetProperty("top_k").GetInt32());
        var tokens = expected.GetProperty("tokens").EnumerateArray().Select(t => (float)t.GetInt32()).ToArray(); int vocab = Qwen4Logits(expected)[0].Length, T = tokens.Length;
        using var session = InferenceSession.CreateFromGGUF(accelerator, bytes); using var kv = Qwen4KvCache(accelerator, bytes, 64); session.EnableGGUFDecode(kv);
        // alike(position): whether the token there goes the new way
        async Task<List<float[]>> Decode(int prefill, Func<int, bool> alike)
        {
            session.ResetGGUFDecode(); var logits = new List<float[]> { await Qwen4DecodeStep(accelerator, session, tokens[..prefill], vocab) };
            for (int p = prefill; p < T; p++)
            {
                using var ple = alike(p) ? new SpawnDev.ILGPU.ML.Operators.PleStep(accelerator, (int)tokens[p]) : null; session.PleStep = ple; SpawnDev.ILGPU.ML.Operators.BlockSelectOperator.EveryStepAlike = ple != null;
                try { logits.Add(await Qwen4DecodeStep(accelerator, session, new[] { tokens[p] }, vocab)); await accelerator.SynchronizeAsync(); } finally { session.PleStep = null; SpawnDev.ILGPU.ML.Operators.BlockSelectOperator.EveryStepAlike = false; }
                if (ple is { Taken: 0 }) throw new Exception($"position {p}: the n-gram rows did not come from the host's buffer");
            }
            return logits;
        }
        try
        {
            int compared = 0, before = session.AlikeBlockSteps; var wrong = new List<string>();
            bool slow = accelerator.AcceleratorType is AcceleratorType.CPU or AcceleratorType.Wasm;      // a step of the tiny model takes 0.7 s there
            foreach (int prefill in slow ? new[] { 11 } : new[] { 1, 6, 11, 19 })
            {
                var plain = await Decode(prefill, _ => false);
                foreach (var (how, alike) in new (string, Func<int, bool>)[] { ("every token", _ => true), ("every other token", p => p % 2 == 0), ("three of seven", p => p % 7 < 3) }.Take(slow ? 2 : 3))
                {
                    var got = await Decode(prefill, alike);
                    for (int i = 0; i < plain.Count; i++, compared++)
                        if (!MemoryExtensions.SequenceEqual<int>(System.Runtime.InteropServices.MemoryMarshal.Cast<float, int>(plain[i]), System.Runtime.InteropServices.MemoryMarshal.Cast<float, int>(got[i])))
                        { wrong.Add($"prefill {prefill}, {how}: step {i} is {Far(plain[i], got[i]):G3} away"); break; }
                }
            }
            int ran = session.AlikeBlockSteps - before, kinds = Enumerable.Range(1, T).Select(n => session.RecurrentState!.WorkAt(n)).Distinct().Count();
            if (ran == 0 || kinds < 2) wrong.Add($"{ran} steps of a sparse-attention block went the new way, {kinds} kinds of step in {T} tokens: this proves nothing");
            if (wrong.Count > 0) throw new Exception(string.Join("; ", wrong));
            Console.WriteLine($"[qwen4exp alike] {compared} steps with the same bits, {ran} of a sparse-attention block the new way, {kinds} kinds of step");
        }
        finally { session.DisableGGUFDecode(); }
    });

    /// <summary>
    /// The end of a context whose length is no multiple of the block size: the last block never gets its last token, but a step of the recorded kind makes the unfinished block's key all the same, and it needs room for it. With 130
    /// positions and blocks of 4 that is block 32, the first of a new group of 32 in the store. Same bits as the ordinary way up to the last position, and a key of the last whole block that stays what it was (found by Tuvok).
    /// </summary>
    [TestMethod(Timeout = 300000)]
    public async Task Qwen4Exp_StepsAllAlike_ToTheEndOfTheContext() => await RunTest(async accelerator =>
    {
        RequireAtomicsAndScatter(accelerator); using var _simt = PinSimtGemm(); var (file, _) = await LoadQwen4Tiny(); const int Positions = 130, Prefill = 116;
        var expected = JsonDocument.Parse(await GetHttpClient()!.GetStringAsync("test-models/qwen4exp-tiny-qsa.expected.json")).RootElement; var bytes = Qwen4WithTopK(file, (uint)expected.GetProperty("top_k").GetInt32());
        var some = expected.GetProperty("tokens").EnumerateArray().Select(t => (float)t.GetInt32()).ToArray(); int vocab = Qwen4Logits(expected)[0].Length; var tokens = Enumerable.Range(0, Positions).Select(i => some[i * 7 % some.Length]).ToArray();
        using var session = InferenceSession.CreateFromGGUF(accelerator, bytes); using var kv = Qwen4KvCache(accelerator, bytes, Positions); session.EnableGGUFDecode(kv); int width = (int)SpawnDev.ILGPU.ML.GGUF.GGUFParser.Parse(bytes).GetMetadataInt("qwen4exp.attention.indexer.key_length");
        async Task<(List<float[]> Logits, float[] Keys)> Decode(bool alike)
        {
            session.ResetGGUFDecode(); var logits = new List<float[]>(); await Qwen4DecodeStep(accelerator, session, tokens[..Prefill], vocab);
            for (int p = Prefill; p < Positions; p++)
            {
                using var ple = alike ? new SpawnDev.ILGPU.ML.Operators.PleStep(accelerator, (int)tokens[p]) : null; session.PleStep = ple; SpawnDev.ILGPU.ML.Operators.BlockSelectOperator.EveryStepAlike = alike;
                try { logits.Add(await Qwen4DecodeStep(accelerator, session, new[] { tokens[p] }, vocab)); await accelerator.SynchronizeAsync(); } finally { session.PleStep = null; SpawnDev.ILGPU.ML.Operators.BlockSelectOperator.EveryStepAlike = false; }
            }
            return (logits, await session.RecurrentState!.FirstBlockKeysAsync(width));      // blocks 0 to 31: all of them are finished
        }
        try
        {
            var plain = await Decode(false); var got = await Decode(true); var wrong = new List<string>();
            static bool Same(float[] a, float[] b) => MemoryExtensions.SequenceEqual<int>(System.Runtime.InteropServices.MemoryMarshal.Cast<float, int>(a), System.Runtime.InteropServices.MemoryMarshal.Cast<float, int>(b));
            for (int i = 0; i < plain.Logits.Count; i++) if (!Same(plain.Logits[i], got.Logits[i])) wrong.Add($"position {Prefill + i}: {Far(plain.Logits[i], got.Logits[i]):G3} away");
            int keys = plain.Keys.Zip(got.Keys).Count(p => BitConverter.SingleToInt32Bits(p.First) != BitConverter.SingleToInt32Bits(p.Second)); if (keys > 0) wrong.Add($"{keys} of {plain.Keys.Length} values of the finished blocks' keys differ");
            if (wrong.Count > 0) throw new Exception(string.Join("; ", wrong.Take(6)));
            Console.WriteLine($"[qwen4exp alike] to the end of {Positions} positions: {plain.Logits.Count} steps and {plain.Keys.Length} values of finished keys, the same bits");
        }
        finally { session.DisableGGUFDecode(); }
    });

    /// <summary>
    /// Qwen4 by replaying a recorded step (WebGPU): the experts are chosen on the device, a step stops where one is missing and goes on after its upload, the n-gram rows and the block keys come as in every recorded step. Seven turns of
    /// a chat, with prompts of several tokens between them that move experts, and past the length where sparse attention begins to choose, against a session that runs every step the ordinary way: with every expert on the device, with
    /// pools of 24 to 12 of the 32 experts, and with the 8 that one token needs at most.
    /// </summary>
    [TestMethod(Timeout = 300000)]
    public async Task Qwen4Exp_RecordedSteps_MatchTheOrdinaryRun() => await RunTest(async accelerator =>
    {
        if (accelerator is not SpawnDev.ILGPU.WebGPU.WebGPUAccelerator web) throw new UnsupportedTestException("WebGPU"); await web.EnableStoppablePlansAsync(); using var _simt = PinSimtGemm(); const int Prompt = 5, Answered = 26, Turns = 6, Next = 12, Answer = 3, T = Answered + Turns * (Next + Answer), vocab = 512;
        // make_synthetic_gguf.py --wide: 256 values wide and every expert Q4_K, as the kernels need it that run a token's experts in one launch
        var bytes = await GetHttpClient()!.GetByteArrayAsync("test-models/qwen4exp-wide.gguf"); var rng = new Random(12); var tokens = Enumerable.Range(0, T).Select(_ => (float)rng.Next(8, vocab)).ToArray(); long slot = 0; bool? enabled = Kernels.ExpertRouting.Enabled;
        async Task<(List<float[]> Logits, long Stops, long Replayed, int Plans)> Decode(bool recorded, int? slots)
        {
            Kernels.ExpertRouting.Enabled = recorded ? null : false; using var stream = new MemoryStream(bytes); using var session = await InferenceSession.CreateFromGGUFStreamAsync(accelerator, stream, expertCacheBytes: slots is int s ? s < 0 ? 1 << 28 : s * slot + 17 : 0);
            if (slots < 0) { slot = session.Experts!.SlotBytes; if (session.Experts.Slots != 32) throw new Exception($"{session.Experts.Slots} slots for 32 experts"); }
            using var kv = Qwen4KvCache(accelerator, bytes, 128); session.EnableGGUFDecode(kv); WebGPUDecodeCapture? plan = null; var logits = new List<float[]>(); long stops = 0, replayed = 0; int plans = 0;
            void Drop() { if (plan == null) return; stops += plan.Stopped.Stops; replayed += plan.Stopped.Steps; plan.Dispose(); plan = null; }
            try
            {
                async Task Run(int from, int to) { var l = await Qwen4DecodeStep(accelerator, session, tokens[from..to], vocab); logits.Add(l[^vocab..]); }
                async Task Step(int p)
                {
                    if (!recorded) { await Run(p, p + 1); return; }
                    if (plan != null && !plan.Fits(session)) { await accelerator.SynchronizeAsync(); Drop(); }
                    if (plan != null) logits.Add((float[])(await plan.PatchAndReadLogitsAsync(tokens[p], p)).Clone());
                    else if (!WebGPUDecodeCapture.CanStart(session)) await Run(p, p + 1);
                    else
                    {
                        plan = await WebGPUDecodeCapture.TryCaptureAsync(session, tokens[p]) ?? throw new Exception("the capture was refused"); plans++; var o = plan.StepOutputs; var l = o.TryGetValue("logits", out var x) ? x : o.Values.First();
                        logits.Add(await l.Data.SubView(l.ElementCount - vocab, vocab).CopyToHostAsync());
                    }
                    if (session.DecodePastLen != p + 1 || session.RecurrentState!.StatePos != p + 1) throw new Exception($"after token {p} the cursor is {session.DecodePastLen} and the state is at {session.RecurrentState!.StatePos}");
                }
                await Run(0, Prompt); for (int p = Prompt; p < Answered; p++) await Step(p);
                // Prompts of more tokens than MoEOperator.FewTokens move experts without telling the table on the device. Only the first step after one can notice, and only when its first block finds all its experts in the old
                // table (else it stops, and that brings the table up to date): so several, and also a pool in which most experts are there.
                for (int t = 0, at = Answered; t < Turns; t++) { await Run(at, at + Next); at += Next; for (int e = at + Answer; at < e; at++) await Step(at); }
                await accelerator.SynchronizeAsync(); Drop(); return (logits, stops, replayed, plans);
            }
            finally { plan?.Dispose(); session.DisableGGUFDecode(); }
        }
        try
        {
            var wrong = new List<string>(); var lines = new List<string>(); await Decode(false, -1); var plain = (await Decode(false, null)).Logits; float size = plain.Max(l => l.Max(MathF.Abs));
            foreach (int? slots in new int?[] { null, 24, 16, 12, 8 })
            {
                try
                {
                    var got = await Decode(true, slots); string what = slots is int n ? $"{n} of 32 slots" : "every expert on the device"; float worst = 0; int other = 0;
                    for (int i = 0; i < plain.Count; i++) { worst = MathF.Max(worst, Far(plain[i], got.Logits[i])); if (Array.IndexOf(plain[i], plain[i].Max()) != Array.IndexOf(got.Logits[i], got.Logits[i].Max())) other++; }
                    lines.Add($"{what}: {got.Replayed} steps replayed from {got.Plans} recordings, {got.Stops} stops, worst {worst:G3}, {other} other top tokens");
                    if (got.Logits.Count != plain.Count || !(worst <= 1e-4f * size) || other > 0) wrong.Add($"{lines[^1]} (largest logit {size:G3})");
                    if (slots != null && (got.Stops < got.Replayed / 4 || got.Replayed < 30) || slots == null && got.Plans < 2) wrong.Add($"{what}: this proves nothing");
                }
                catch (Exception e) { wrong.Add($"{slots?.ToString() ?? "all"} slots: {e.Message}"); }
            }
            Console.WriteLine($"[qwen4exp recorded] largest logit {size:G3}; {string.Join("; ", lines)}"); if (wrong.Count > 0) throw new Exception(string.Join("; ", wrong));
        }
        finally { Kernels.ExpertRouting.Enabled = enabled; }
    });

    /// <summary>
    /// An expert that cannot be read from the file in the middle of a step (it was deleted, the disk failed): the step throws, the session refuses to go on from states of which some have the token and others do not, and after a
    /// reset the same context gives the logits it gives without a failure. The experts chosen by the host, by the device with a question for each block, and on WebGPU by replaying a recorded step, whose plan outlives the failures.
    /// </summary>
    [TestMethod(Timeout = 300000)]
    public async Task Qwen4Exp_AnExpertThatCannotBeRead_LeavesNothingBehind() => await RunTest(async accelerator =>
    {
        RequireAtomicsAndScatter(accelerator); using var _simt = PinSimtGemm(); const int Prompt = 5, T = 30, vocab = 512;
        // the router and the recorded step need the wide model; the slow lanes take the small one, where the host chooses
        var web = accelerator as SpawnDev.ILGPU.WebGPU.WebGPUAccelerator; bool wide = accelerator.AcceleratorType is AcceleratorType.WebGPU or AcceleratorType.Cuda or AcceleratorType.OpenCL; int slots = wide ? 8 : 3;
        var bytes = await GetHttpClient()!.GetByteArrayAsync($"test-models/qwen4exp-{(wide ? "wide" : "tiny")}.gguf"); var rng = new Random(29); var tokens = Enumerable.Range(0, T).Select(_ => (float)rng.Next(8, vocab)).ToArray();
        if (web != null) await web.EnableStoppablePlansAsync();
        // 7: the context before it is short enough for the router; from 12 tokens on the wide model's sparse attention chooses, and the step is recorded anew; 14: right after another failure
        int[] failing = { 7, 13, 14, 22 }; bool? enabled = Kernels.ExpertRouting.Enabled; long slot; int replayed = 0;
        using (var memory = new MemoryStream(bytes)) using (var probe = await InferenceSession.CreateFromGGUFStreamAsync(accelerator, memory, expertCacheBytes: 1 << 28)) { await accelerator.SynchronizeAsync(); slot = probe.Experts!.SlotBytes; }
        async Task<List<float[]>> Decode(bool router, bool recorded, bool fails)
        {
            Kernels.ExpertRouting.Enabled = router; Kernels.ExpertStore.StayInFile = true; using var stream = new LateRangesStream(bytes); InferenceSession opened;
            try { opened = await InferenceSession.CreateFromGGUFStreamAsync(accelerator, stream, expertCacheBytes: slots * slot + 17); } finally { Kernels.ExpertStore.StayInFile = null; }
            using var session = opened; if (!session.Experts!.FromFile || session.Experts.Slots != slots || router != (session.Routing != null)) throw new Exception($"{session.Experts.Slots} slots, from the file: {session.Experts.FromFile}, a router: {session.Routing != null}");
            using var kv = Qwen4KvCache(accelerator, bytes, 64); session.EnableGGUFDecode(kv); WebGPUDecodeCapture? plan = null; var logits = new List<float[]>();
            try
            {
                async Task<float[]> Step(int p)
                {
                    if (plan != null && !plan.Fits(session)) { await accelerator.SynchronizeAsync(); plan.Dispose(); plan = null; }
                    if (plan != null) { var row = (float[])(await plan.PatchAndReadLogitsAsync(tokens[p], p)).Clone(); replayed++; return row; }
                    if (!recorded || !WebGPUDecodeCapture.CanStart(session)) return await Qwen4DecodeStep(accelerator, session, new[] { tokens[p] }, vocab);
                    plan = await WebGPUDecodeCapture.TryCaptureAsync(session, tokens[p]) ?? throw new Exception("the capture was refused"); var o = plan.StepOutputs; var l = o.TryGetValue("logits", out var x) ? x : o.Values.First();
                    return await l.Data.SubView(l.ElementCount - vocab, vocab).CopyToHostAsync();
                }
                await Qwen4DecodeStep(accelerator, session, tokens[..Prompt], vocab);
                for (int p = Prompt; p < T; p++)
                {
                    if (fails && failing.Contains(p))
                    {
                        bool threw = false; stream.FailAt = stream.Calls + 2;            // not the first read: some blocks are through then
                        try { await Step(p); } catch (Exception e) when (e is IOException || e.InnerException is IOException) { threw = true; } finally { stream.FailAt = -1; }
                        if (!threw) throw new Exception($"token {p}: fewer than two reads in the step, this proves nothing");
                        bool went = true; try { await Step(p); } catch (InvalidOperationException) { went = false; }
                        if (went) throw new Exception($"token {p}: the session went on from half a step");
                        await accelerator.SynchronizeAsync(); session.ResetGGUFDecode(); await Qwen4DecodeStep(accelerator, session, tokens[..p], vocab);
                    }
                    logits.Add(await Step(p));
                }
                await accelerator.SynchronizeAsync(); return logits;
            }
            finally { plan?.Dispose(); session.DisableGGUFDecode(); }
        }
        // after a failure the tokens are read again at once: with inputs of 8 bits (the browser, prompts of 9 rows and more, matrices of 262,144 weights as this model has) that rounds otherwise than token by token
        var rounding = Kernels.FusedDequantMatMul.Rounding;
        try
        {
            Kernels.FusedDequantMatMul.Rounding = Kernels.ProductRounding.Exact; var want = await Decode(false, false, false); float size = want.Max(l => l.Max(MathF.Abs)); var lines = new List<string>();
            foreach (var (router, recorded) in web != null ? new[] { (false, false), (true, false), (true, true) } : wide ? new[] { (false, false), (true, false) } : new[] { (false, false) })
            {
                string what = recorded ? "recorded" : router ? "chosen on the device" : "chosen by the host"; List<float[]> got;
                try { got = await Decode(router, recorded, true); } catch (Exception e) { throw new Exception($"{what}: {e.Message}", e); }
                float worst = 0; for (int i = 0; i < want.Count; i++) { float far = Far(want[i], got[i]); if (!(far <= 1e-4f * size)) throw new Exception($"{what}: token {Prompt + i} is off by {far:G3} after {failing.Count(f => f <= Prompt + i)} failures (largest logit {size:G3})"); worst = MathF.Max(worst, far); }
                lines.Add($"{what}: worst {worst:G3}");
            }
            if (web != null && replayed < 15) throw new Exception($"only {replayed} steps were replayed");
            Console.WriteLine($"[qwen4exp failed reads] {failing.Length} failures in {T} tokens, largest logit {size:G3}; {string.Join("; ", lines)}; {replayed} steps replayed");
        }
        finally { Kernels.ExpertRouting.Enabled = enabled; Kernels.FusedDequantMatMul.Rounding = rounding; }
    });

    /// <summary>A prompt in parts (InferenceSession.PromptChunk) leaves the state of the prompt in one piece behind: conv histories, scan state, n-gram memory, K/V rows, block keys and the sums of
    /// unfinished blocks. The logits after it and of every decoded token are the reference's, with parts that cut blocks, on the model that has to choose its blocks.</summary>
    [TestMethod(Timeout = 300000)]
    public async Task Qwen4Exp_PromptInParts_MatchesReference() => await RunTest(async accelerator =>
    {
        RequireAtomicsAndScatter(accelerator);
        using var _simt = PinSimtGemm();
        var (file, _) = await LoadQwen4Tiny();
        var expected = JsonDocument.Parse(await GetHttpClient()!.GetStringAsync("test-models/qwen4exp-tiny-qsa.expected.json")).RootElement;
        var bytes = Qwen4WithTopK(file, (uint)expected.GetProperty("top_k").GetInt32());
        var tokens = expected.GetProperty("tokens").EnumerateArray().Select(t => (float)t.GetInt32()).ToArray();
        var want = Qwen4Logits(expected);
        var margins = expected.GetProperty("top1_margin").EnumerateArray().Select(m => m.GetSingle()).ToArray();
        int vocab = want[0].Length, T = tokens.Length, prompt = 22; float worst = 0f;
        using var stream = new MemoryStream(bytes);
        using var session = await InferenceSession.CreateFromGGUFStreamAsync(accelerator, stream, lastPositionLogits: true);
        if (session.PromptChunk != 1024) throw new Exception($"a mixture-of-experts model runs its prompts in parts of {session.PromptChunk}");
        using var kv = Qwen4KvCache(accelerator, bytes, 64);
        session.EnableGGUFDecode(kv);
        async Task<float[]> Step(float[] ids)   // one row of logits, however many tokens
        {
            using var input = accelerator.Allocate1D(ids);
            var o = await session.RunDecodeStepAsync(new Dictionary<string, Tensor> { ["input_ids"] = new Tensor(input.View, new[] { 1, ids.Length }, "input_ids") });
            var l = o.TryGetValue("logits", out var t) ? t : o.Values.First();
            if (l.ElementCount != vocab) throw new Exception($"{l.ElementCount} logits after {ids.Length} tokens, one row has {vocab}");
            using var read = accelerator.Allocate1D<float>(vocab);
            await read.View.CopyFromAsync(l.Data.SubView(0, vocab));
            await accelerator.SynchronizeAsync();
            return await read.CopyToHostAsync<float>(0, vocab);
        }
        try
        {
            foreach (int part in new[] { int.MaxValue, 7, 11, 1 })
            {
                session.ResetGGUFDecode(); session.PromptChunk = part;
                string what = $"prompt in parts of {part}";
                var row = await Step(tokens[..prompt]);
                if (session.DecodePastLen != prompt) throw new Exception($"{what}: the cursor is at {session.DecodePastLen}");
                worst = MathF.Max(worst, Qwen4CompareLogits(what, prompt - 1, row, want[prompt - 1], margins[prompt - 1]));
                for (int pos = prompt; pos < T; pos++) worst = MathF.Max(worst, Qwen4CompareLogits(what, pos, await Step(new[] { tokens[pos] }), want[pos], margins[pos]));
            }
            Console.WriteLine($"[qwen4exp parts] a prompt of {prompt} in parts of 7, 11 and 1 and in one piece, largest error {worst:G3}");
        }
        finally { session.DisableGGUFDecode(); }
    });

    /// <summary>A model file whose reads fail from read number <see cref="FailAt"/> on.</summary>
    private sealed class FlakyStream(byte[] bytes) : MemoryStream(bytes)
    {
        public const string Error = "the test's read error";
        public int Reads, FailAt = int.MaxValue;
        private void Count() { if (Interlocked.Increment(ref Reads) >= FailAt) throw new IOException(Error); }
        public override int Read(byte[] buffer, int offset, int count) { Count(); return base.Read(buffer, offset, count); }
        public override int Read(Span<byte> buffer) { Count(); return base.Read(buffer); }
        public override Task<int> ReadAsync(byte[] buffer, int offset, int count, CancellationToken cancel) { Count(); return base.ReadAsync(buffer, offset, count, cancel); }
        public override ValueTask<int> ReadAsync(Memory<byte> buffer, CancellationToken cancel = default) { Count(); return base.ReadAsync(buffer, cancel); }
    }

    /// <summary>
    /// The hand-over between a paused run and the loop that lets it go on (<see cref="Graph.TurnTaking"/>), very often and as fast as threads allow: a run that says "I pause" may be told to go on before it has begun to wait. Until
    /// 2026-12-29 that ended a long prompt of Qwen4 with a NullReferenceException, once in five for Lore. At the end the run is stopped while it waits.
    /// </summary>
    [TestMethod(Timeout = 60000)]
    public async Task TurnTaking_ARunMayGoOnBeforeItWaits() => await RunTest(async accelerator =>
    {
        int rounds = OperatingSystem.IsBrowser() ? 2_000 : 300_000, run = 0; var turns = new Graph.TurnTaking();
        async Task<int> Run() { await Task.Yield(); while (true) { run++; await turns.PauseAsync().ConfigureAwait(false); } }
        var paused = turns.NextPause(); var running = Run();
        for (int i = 1; i <= rounds; i++)
        {
            if (await Task.WhenAny(running, paused).ConfigureAwait(false) == running) await running;      // its exception
            if (run != i) throw new Exception($"after {i} turns the run has gone {run} steps");
            if (i < rounds) { paused = turns.NextPause(); turns.Go(); }
        }
        if (!turns.Stop(new OperationCanceledException("enough"))) throw new Exception("the run did not wait at the end");
        try { await running; throw new Exception("a stopped run went on"); } catch (OperationCanceledException) { }
        if (turns.Stop(new Exception("twice"))) throw new Exception("a run that has ended was stopped once more");
    });

    /// <summary>
    /// Experts that do not all fit, and a prompt in parts: the parts take turns, all through one block, then all through the next (ExpertStore.PartsTogether). Prompt and decoded tokens have the bits
    /// they have when one part follows the other, with a pool that holds two blocks and with one of 3 slots, in rounds of 4 and of 2 parts, down to parts of one token, and every buffer is filled with
    /// NaN when it is rented. Fewer uploads than one after the other. When a part fails, in the first block (the file cannot be read) or in the last (the K/V store is full), it and the parts that wait
    /// give every buffer back, and a new sequence gives the same bits again. A prompt that is cancelled keeps the parts, or the rounds of parts, that were complete, and goes on from there with the same bits.
    /// </summary>
    [TestMethod(Timeout = 300000)]
    public async Task Qwen4Exp_PromptPartsTakeTurns_SameBits() => await RunTest(async accelerator =>
    {
        RequireAtomicsAndScatter(accelerator);
        using var _simt = PinSimtGemm();
        var (file, _) = await LoadQwen4Tiny();
        var expected = JsonDocument.Parse(await GetHttpClient()!.GetStringAsync("test-models/qwen4exp-tiny-qsa.expected.json")).RootElement;
        var bytes = Qwen4WithTopK(file, (uint)expected.GetProperty("top_k").GetInt32());
        var tokens = expected.GetProperty("tokens").EnumerateArray().Select(t => (float)t.GetInt32()).ToArray();
        int vocab = Qwen4Logits(expected)[0].Length, prompt = 22, together = Kernels.ExpertStore.PartsTogether; bool poison = BufferPool.PoisonRentedBuffers;
        long slot;
        using (var stream = new MemoryStream(bytes)) using (var probe = await InferenceSession.CreateFromGGUFStreamAsync(accelerator, stream, expertCacheBytes: 1 << 28)) slot = probe.Experts!.SlotBytes;
        try
        {
            BufferPool.PoisonRentedBuffers = true;
            bool few = accelerator.AcceleratorType == AcceleratorType.CPU;           // all cases took 419 s there (Lore, i7-4770): one pool and one way to cut the prompt, and both failures
            foreach (int slots in few ? new[] { 17 } : new[] { 17, 3 })              // 4 blocks x 8 experts
            {
                using var stream = new FlakyStream(bytes);
                using var session = await InferenceSession.CreateFromGGUFStreamAsync(accelerator, stream, expertCacheBytes: slots * slot + 17, lastPositionLogits: true);
                var store = session.Experts!; if (store.Slots != slots) throw new Exception($"{store.Slots} slots, expected {slots}");
                using var kv = Qwen4KvCache(accelerator, bytes, 40);
                session.EnableGGUFDecode(kv);
                try
                {
                    Dictionary<global::ILGPU.Runtime.MemoryBuffer, string>? rented = null;
                    async Task<(float[] Logits, long Uploads)> Run(int part, int turns)
                    {
                        // another text first, over the whole K/V store: the run before this one left the right keys and values there, and a part at the wrong position would go unnoticed
                        session.ResetGGUFDecode(); session.PromptChunk = 40; Kernels.ExpertStore.PartsTogether = 1;
                        await Row(Enumerable.Range(0, 39).Select(i => tokens[(i * 7 + 3) % tokens.Length]).ToArray());
                        session.ResetGGUFDecode(); session.PromptChunk = part; Kernels.ExpertStore.PartsTogether = turns;
                        long before = store.UploadedBytes;
                        var all = new List<float>(await Row(tokens[..prompt]));
                        long uploads = (store.UploadedBytes - before) / slot;
                        if (session.DecodePastLen != prompt || session.RecurrentState!.StatePos != prompt) throw new Exception($"parts of {part}, {turns} together: the cursor is at {session.DecodePastLen}, the state at {session.RecurrentState!.StatePos}");
                        for (int pos = prompt; pos < tokens.Length; pos++) all.AddRange(await Row(new[] { tokens[pos] }));
                        var now = session.Executor.Pool.RentedBuffers(); rented ??= now;
                        if (now.Count != rented.Count)
                            throw new Exception($"{slots} slots, parts of {part}, {turns} together: {now.Count} buffers are rented after the run, {rented.Count} after the first. New: "
                                + string.Join(", ", now.Where(x => !rented.ContainsKey(x.Key)).Select(x => $"'{x.Value}' {x.Key.Length}")) + "; gone: " + string.Join(", ", rented.Where(x => !now.ContainsKey(x.Key)).Select(x => $"'{x.Value}' {x.Key.Length}")));
                        return (all.ToArray(), uploads);
                    }
                    async Task<float[]> Row(float[] ids, CancellationToken ct = default)
                    {
                        using var input = accelerator.Allocate1D(ids);
                        var o = await session.RunDecodeStepAsync(new Dictionary<string, Tensor> { ["input_ids"] = new Tensor(input.View, new[] { 1, ids.Length }, "input_ids") }, ct);
                        using var read = accelerator.Allocate1D<float>(vocab);
                        await read.View.CopyFromAsync(o.Values.First().Data.SubView(0, vocab));
                        await accelerator.SynchronizeAsync();
                        session.ReturnOutputs(o);
                        return await read.CopyToHostAsync<float>(0, vocab);
                    }
                    void SameBits(string what, float[] got, float[] want)
                    {
                        for (int i = 0; i < want.Length; i++)
                            if (BitConverter.SingleToInt32Bits(got[i]) != BitConverter.SingleToInt32Bits(want[i])) throw new Exception($"{slots} slots, {what}: value {i} is {got[i]:G9}, one part after the other gives {want[i]:G9}");
                    }
                    var report = new List<string>();
                    foreach (var (part, turns) in few ? new[] { (3, 4) } : new[] { (7, 4), (3, 4), (3, 2), (1, 4) })
                    {
                        var one = await Run(part, 1); var turn = await Run(part, turns);
                        SameBits($"parts of {part}, {turns} together", turn.Logits, one.Logits);
                        report.Add($"parts of {part}, {turns} together {turn.Uploads} uploads for the prompt, one after the other {one.Uploads}");
                        if (part == 3 && turns == 4 && turn.Uploads >= one.Uploads) throw new Exception($"{slots} slots: {report[^1]}");
                    }
                    float[] Long(int n) => Enumerable.Range(0, n).Select(i => tokens[i % tokens.Length]).ToArray();
                    var good = await Run(12, 4);
                    // four parts each time, and the last one fails. Its reads of the n-gram table are the last of the prompt; the prompt of 45 tokens does not fit the K/V store of 40
                    async Task<int> Leak(int turns, bool readError)
                    {
                        session.ResetGGUFDecode(); session.PromptChunk = readError ? 9 : 12; Kernels.ExpertStore.PartsTogether = turns;
                        if (readError)
                        {
                            int from = stream.Reads; await Row(Long(36)); int reads = stream.Reads - from; session.ResetGGUFDecode();
                            if (reads < 4) throw new Exception($"{reads} reads of the file in a prompt: this test needs another way to make a part fail");
                            stream.FailAt = stream.Reads + reads;
                        }
                        int live = session.LivePoolBuffers;
                        try { await Row(Long(readError ? 36 : 45)); }
                        catch (Exception ex) when (ex.ToString().Contains(readError ? FlakyStream.Error : "overflow"))
                        {
                            stream.FailAt = int.MaxValue;
                            if (turns > 1 && (session.DecodePastLen != 0 || session.RecurrentState!.StatePos != -1)) throw new Exception($"after a part failed: cursor {session.DecodePastLen}, state {session.RecurrentState!.StatePos}");
                            return session.LivePoolBuffers - live;
                        }
                        throw new Exception($"the prompt did not fail ({(readError ? "read error" : "K/V store")})");
                    }
                    foreach (bool readError in new[] { true, false })
                    {
                        int alone = await Leak(1, readError), waiting = await Leak(4, readError);
                        report.Add($"{(readError ? "read error" : "K/V overflow")}: {waiting} buffers stay rented, {alone} when no part waited");
                        if (waiting != 0 || alone != 0) throw new Exception($"{slots} slots, {report[^1]}");
                        SameBits("after a prompt that failed", (await Run(12, 4)).Logits, good.Logits);
                    }
                    // four parts of 9: cancelled in the middle of the last part, and with two parts together in the last part's third block
                    foreach (var (turns, at, kept) in new[] { (1, 27, 27), (2, 27, 18) })
                    {
                        session.ResetGGUFDecode(); session.PromptChunk = 9; Kernels.ExpertStore.PartsTogether = turns; var whole = await Row(Long(36)); var behind = await Row(new[] { tokens[1] });
                        using var stop = new CancellationTokenSource(); int live = session.LivePoolBuffers, step = turns > 1 ? 2 : session.NodeCount / 2;
                        session.ResetGGUFDecode(); session.BeforePromptNode = (p, n) => { if (p == at && n >= step) stop.Cancel(); };
                        try { await ExpectThrows<OperationCanceledException>($"{turns} parts together, cancelled at {at}", () => Row(Long(36), stop.Token)); } finally { session.BeforePromptNode = null; }
                        if (session.DecodePastLen != kept || session.RecurrentState!.StatePos != kept || session.LivePoolBuffers != live)
                            throw new Exception($"{turns} parts together, cancelled at {at}: cursor {session.DecodePastLen}, state {session.RecurrentState!.StatePos}, expected {kept}; {session.LivePoolBuffers - live} buffers stay rented");
                        SameBits($"{turns} parts together, the rest of a cancelled prompt", await Row(Long(36)[kept..]), whole); SameBits("the token behind it", await Row(new[] { tokens[1] }), behind);
                    }
                    Console.WriteLine($"[qwen4exp turns] {slots} of 32 slots: {string.Join("; ", report)}; same bits");
                }
                finally { session.DisableGGUFDecode(); }
            }
        }
        finally { BufferPool.PoisonRentedBuffers = poison; Kernels.ExpertStore.PartsTogether = together; }
    });

    /// <summary>A model whose sparse attention is not built must say so, once a sequence, when its context passes the length where that starts; below it nothing is said. Here: the tiny model
    /// with its block keys' projection renamed, so the builder cannot find it.</summary>
    [TestMethod(Timeout = 300000)]
    public async Task Qwen4Exp_ContextPastTheDenseLimit_Warns() => await RunTest(async accelerator =>
    {
        RequireAtomicsAndScatter(accelerator);
        using var _simt = PinSimtGemm();
        var (whole, expected) = await LoadQwen4Tiny();
        var file = (byte[])whole.Clone(); var name = System.Text.Encoding.UTF8.GetBytes("blk.3.indexer.k_proj.weight");
        file[file.AsSpan().IndexOf(name) + 14] = (byte)'x';
        var bytes = Qwen4WithTopK(file, 8);
        var tokens = expected.GetProperty("tokens").EnumerateArray().Select(t => (float)t.GetInt32()).ToArray();
        int vocab = Qwen4Logits(expected)[0].Length;
        foreach (var (model, want) in new[] { (file, 2051), (bytes, 11) })
        {
            int limit = SpawnDev.ILGPU.ML.GGUF.GGUFGraphBuilder.DenseAttentionLimit(SpawnDev.ILGPU.ML.GGUF.GGUFParser.Parse(model));
            if (limit != want) throw new Exception($"the dense limit is {limit}, expected {want}");
        }
        using (var session = InferenceSession.CreateFromGGUF(accelerator, bytes))
        {
            using var kv = Qwen4KvCache(accelerator, bytes, 64);
            session.EnableGGUFDecode(kv);
            try
            {
                await Qwen4DecodeStep(accelerator, session, tokens[..5], vocab);
                for (int pos = 5; pos < 11; pos++) await Qwen4DecodeStep(accelerator, session, new[] { tokens[pos] }, vocab);
                if (session.ContextWarning != null) throw new Exception($"11 tokens are within the limit: {session.ContextWarning}");
                await Qwen4DecodeStep(accelerator, session, new[] { tokens[11] }, vocab);
                if (session.ContextWarning?.Contains("passed 11 tokens") != true) throw new Exception($"no warning at 12 tokens: {session.ContextWarning ?? "null"}");
                session.ResetGGUFDecode();
                if (session.ContextWarning != null) throw new Exception("a new sequence starts with the warning of the one before");
                await Qwen4DecodeStep(accelerator, session, tokens[..12], vocab);
                if (session.ContextWarning == null) throw new Exception("the second long sequence is not announced");
            }
            finally { session.DisableGGUFDecode(); }
        }
        foreach (var (model, warns, streamed) in new[] { (bytes, true, false), (file, false, false), (bytes, true, true), (file, false, true) })
        {
            using var stream = new MemoryStream(model);
            using var session = streamed ? await InferenceSession.CreateFromGGUFStreamAsync(accelerator, stream) : InferenceSession.CreateFromGGUF(accelerator, model);
            using var input = accelerator.Allocate1D(tokens);
            await session.RunAsync(new Dictionary<string, Tensor> { ["input_ids"] = new Tensor(input.View, new[] { 1, tokens.Length }, "input_ids") });
            await accelerator.SynchronizeAsync();
            if (session.ContextWarning != null != warns) throw new Exception($"one pass over 12 tokens, {(streamed ? "streamed" : "from bytes")}: {(warns ? "no warning" : session.ContextWarning)}");
        }
    });

    private static float[][] Qwen4Logits(JsonElement expected)
        => expected.GetProperty("logits").EnumerateArray().Select(r => r.EnumerateArray().Select(v => v.GetSingle()).ToArray()).ToArray();

    /// <summary>Logits within tolerance of the reference at every vocabulary entry, and the same top token wherever the
    /// reference's own margin is clear. Returns the largest absolute error.</summary>
    private static float Qwen4CompareLogits(string what, int pos, ReadOnlySpan<float> got, float[] want, float top1Margin)
    {
        float worst = 0f; int argGot = 0, argWant = 0;
        for (int v = 0; v < want.Length; v++)
        {
            float err = MathF.Abs(got[v] - want[v]);
            if (float.IsNaN(got[v]) || err > 1e-4f + 1e-4f * MathF.Abs(want[v]))   // measured 2e-6 on CPU and CUDA
                throw new Exception($"[qwen4exp {what}] position {pos}, token {v}: logit {got[v]:G7}, the reference gives {want[v]:G7}");
            worst = MathF.Max(worst, err);
            if (got[v] > got[argGot]) argGot = v;
            if (want[v] > want[argWant]) argWant = v;
        }
        if (top1Margin > 0.02f && argGot != argWant)
            throw new Exception($"[qwen4exp {what}] position {pos}: top token {argGot}, the reference gives {argWant} (margin {top1Margin:G3})");
        return worst;
    }

    /// <summary>The MoE trace (GGUFFORCED trace=) hands out every block's input and the experts it chose: the reference's experts for each token, rows of finite values, and nothing any more once it is off.</summary>
    [TestMethod(Timeout = 300000)]
    public async Task Qwen4Exp_MoETrace_GivesTheReferencesExperts() => await RunTest(async accelerator =>
    {
        RequireAtomicsAndScatter(accelerator);
        if (accelerator.AcceleratorType is AcceleratorType.WebGPU or AcceleratorType.Wasm) throw new UnsupportedTestException("the trace's reader copies synchronously (a desktop diagnostic)");
        using var _simt = PinSimtGemm();
        var (bytes, expected) = await LoadQwen4Tiny();
        var tokens = expected.GetProperty("tokens").EnumerateArray().Select(t => (float)t.GetInt32()).ToArray();
        var want = expected.GetProperty("experts").EnumerateArray().Select(block => block.EnumerateArray().Select(t => t.EnumerateArray().Select(e => e.GetInt32()).ToArray()).ToArray()).ToArray();
        using var session = InferenceSession.CreateFromGGUF(accelerator, bytes);
        using var ids = accelerator.Allocate1D(tokens);
        var feed = new Dictionary<string, Tensor> { ["input_ids"] = new Tensor(ids.View, new[] { 1, tokens.Length }, "input_ids") };
        var got = new List<(float[] X, int Rows, int N, int[] Experts)>();
        try
        {
            SpawnDev.ILGPU.ML.Operators.MoEOperator.Trace = (_, x, rows, n, experts) => { var h = new float[rows * n]; x.SubView(0, h.Length).CopyToCPU(h); got.Add((h, rows, n, experts.ToArray())); };
            await session.RunAsync(feed);
        }
        finally { SpawnDev.ILGPU.ML.Operators.MoEOperator.Trace = null; }
        await accelerator.SynchronizeAsync();
        int calls = got.Count;
        await session.RunAsync(feed);
        await accelerator.SynchronizeAsync();
        if (calls != want.Length || got.Count != calls) throw new Exception($"{calls} MoE runs traced for {want.Length} blocks, {got.Count - calls} more after the trace was off");
        for (int b = 0; b < calls; b++)
        {
            var (x, rows, n, experts) = got[b];
            if (rows != tokens.Length || x.Any(v => !float.IsFinite(v)) || x.All(v => v == 0)) throw new Exception($"block {b}: {rows} rows of {n}, not all finite or all zero");
            for (int t = 0; t < rows; t++)
            {
                int k = experts.Length / rows;
                if (!experts.AsSpan(t * k, k).ToArray().Order().SequenceEqual(want[b][t])) throw new Exception($"block {b}, token {t}: experts {string.Join(",", experts.AsSpan(t * k, k).ToArray())}, the reference has {string.Join(",", want[b][t])}");
            }
        }
    });

    /// <summary>One prefill pass over the 12-token prompt (an EOS inside the n-gram window): the logits of every position
    /// match the numpy reference.</summary>
    [TestMethod(Timeout = 300000)]
    public async Task Qwen4Exp_TinyModel_PrefillMatchesReference() => await RunTest(async accelerator =>
    {
        RequireAtomicsAndScatter(accelerator);   // the Gated DeltaNet scan: each thread writes its column of the state
        using var _simt = PinSimtGemm();
        var (bytes, expected) = await LoadQwen4Tiny();
        var tokens = expected.GetProperty("tokens").EnumerateArray().Select(t => (float)t.GetInt32()).ToArray();
        var want = Qwen4Logits(expected);
        var margins = expected.GetProperty("top1_margin").EnumerateArray().Select(m => m.GetSingle()).ToArray();
        int vocab = want[0].Length, T = tokens.Length;

        using var session = InferenceSession.CreateFromGGUF(accelerator, bytes);
        // the expert routing and the PLE row lookup both follow the token: no capture may record this graph
        string dispatched = string.Join(",", session.DataDispatchedOperatorTypes);
        if (dispatched != "MoE,PLEEmbed") throw new Exception($"DataDispatchedOperatorTypes = '{dispatched}', expected 'MoE,PLEEmbed'");
        using var ids = accelerator.Allocate1D(tokens);
        var outputs = await session.RunAsync(new Dictionary<string, Tensor> { ["input_ids"] = new Tensor(ids.View, new[] { 1, T }, "input_ids") });
        var logitsT = outputs.TryGetValue("logits", out var lt) ? lt : outputs.Values.First();
        using var read = accelerator.Allocate1D<float>(T * vocab);
        await read.View.CopyFromAsync(logitsT.Data.SubView(0, T * vocab));
        await accelerator.SynchronizeAsync();
        var got = await read.CopyToHostAsync<float>(0, T * vocab);

        float worst = 0f;
        for (int pos = 0; pos < T; pos++)
            worst = MathF.Max(worst, Qwen4CompareLogits("prefill", pos, got.AsSpan(pos * vocab, vocab), want[pos], margins[pos]));
        Console.WriteLine($"[qwen4exp prefill] {T} positions x {vocab} logits match the reference, largest error {worst:G3}");
    });

    /// <summary>The decode cache as production sizes it (<see cref="GGUF.GGUFGraphBuilder.GetKvCacheGeometry"/>). F32: these tests compare
    /// with the reference at 1e-4; the default bf16 store rounds every K and V by up to 0.4%.</summary>
    private static Kernels.GGUFDecodeKVCache Qwen4KvCache(Accelerator accelerator, byte[] bytes, int maxSeq)
    {
        var (kv, hd) = SpawnDev.ILGPU.ML.GGUF.GGUFGraphBuilder.GetKvCacheGeometry(SpawnDev.ILGPU.ML.GGUF.GGUFParser.Parse(bytes));
        return new Kernels.GGUFDecodeKVCache(accelerator, kv, hd, maxSeqLen: maxSeq, precision: Kernels.KVCachePrecision.F32);
    }

    /// <summary>
    /// The decode cache holds K/V for the attention blocks only: the tiny model has 3 Gated DeltaNet blocks and 1 attention block (1 KV
    /// head x 32), so 64 tokens cost one block's K and V. Asking for a DeltaNet block's store throws, and an MTP block is not counted.
    /// </summary>
    [TestMethod(Timeout = 300000)]
    public async Task Qwen4Exp_KvCache_OnlyAttentionBlocksTakeMemory() => await RunTest(async accelerator =>
    {
        var (bytes, _) = await LoadQwen4Tiny();
        var model = SpawnDev.ILGPU.ML.GGUF.GGUFParser.Parse(bytes);
        var (kv, hd) = SpawnDev.ILGPU.ML.GGUF.GGUFGraphBuilder.GetKvCacheGeometry(model);
        if (string.Join(",", kv) != "0,0,0,1" || hd[3] != 32) throw new Exception($"KV heads [{string.Join(",", kv)}], head dims [{string.Join(",", hd)}]: expected heads 0,0,0,1 and head dim 32 on block 3");

        using var cache = Qwen4KvCache(accelerator, bytes, 64);
        const long want = 2L * 64 * 1 * 32 * sizeof(float);
        if (cache.DeviceBytes != want) throw new Exception($"the cache holds {cache.DeviceBytes} bytes, one attention block needs {want}");
        cache.StoreK(3, "k3");
        bool threw = false;
        try { cache.StoreK(0, "k0"); } catch (InvalidOperationException) { threw = true; }
        if (!threw) throw new Exception("StoreK of a Gated DeltaNet block returned a store");

        model.Metadata["qwen4exp.nextn_predict_layers"] = 1u;   // the real file counts its MTP block in block_count
        int trunk = SpawnDev.ILGPU.ML.GGUF.GGUFGraphBuilder.GetKvCacheGeometry(model).KvHeads.Length;
        if (trunk != 3) throw new Exception($"with one MTP block of 4 the cache covers {trunk} blocks, expected 3");
    });

    private static async Task<float[]> Qwen4Prefill(Accelerator accelerator, InferenceSession session, float[] tokens, int vocab)
    {
        using var ids = accelerator.Allocate1D(tokens);
        var o = await session.RunAsync(new Dictionary<string, Tensor> { ["input_ids"] = new Tensor(ids.View, new[] { 1, tokens.Length }, "input_ids") });
        var t = o.TryGetValue("logits", out var l) ? l : o.Values.First();
        int n = tokens.Length * vocab;
        using var read = accelerator.Allocate1D<float>(n);
        await read.View.CopyFromAsync(t.Data.SubView(0, n));
        await accelerator.SynchronizeAsync();
        return await read.CopyToHostAsync<float>(0, n);
    }

    /// <summary>
    /// Experts that do not all fit on the device: with a pool of 3 of the 24 experts it holds (3 blocks x 8; a fourth block has fp32 experts, which stay on the device), and with the 2 one token needs, prefill and decode give the
    /// exact bits of the model with every expert resident. Both loaders; a pool too small for one token is refused at load.
    /// </summary>
    [TestMethod(Timeout = 300000)]
    public async Task Qwen4Exp_ExpertCache_GivesTheBitsOfTheResidentModel() => await RunTest(async accelerator =>
    {
        RequireAtomicsAndScatter(accelerator);   // the Gated DeltaNet scan: each thread writes its column of the state
        using var _simt = PinSimtGemm();
        var (bytes, expected) = await LoadQwen4Tiny();
        var tokens = expected.GetProperty("tokens").EnumerateArray().Select(t => (float)t.GetInt32()).ToArray();
        int vocab = Qwen4Logits(expected)[0].Length, T = tokens.Length;

        async Task<(float[] Prefill, float[] Decode)> RunBoth(InferenceSession session)
        {
            var prefill = await Qwen4Prefill(accelerator, session, tokens, vocab);
            using var kv = Qwen4KvCache(accelerator, bytes, 64);
            session.EnableGGUFDecode(kv);
            try
            {
                var steps = new List<float>(await Qwen4DecodeStep(accelerator, session, tokens[..5], vocab));
                for (int pos = 5; pos < T; pos++) steps.AddRange(await Qwen4DecodeStep(accelerator, session, new[] { tokens[pos] }, vocab));
                return (prefill, steps.ToArray());
            }
            finally { session.DisableGGUFDecode(); }
        }
        static void SameBits(string what, float[] got, float[] want)
        {
            for (int i = 0; i < want.Length; i++)
                if (BitConverter.SingleToInt32Bits(got[i]) != BitConverter.SingleToInt32Bits(want[i])) throw new Exception($"{what}: value {i} is {got[i]:G9}, with every expert resident {want[i]:G9}");
        }

        (float[] Prefill, float[] Decode) want;
        long residentBytes, slot;
        using (var resident = InferenceSession.CreateFromGGUF(accelerator, bytes, null, false, null, expertCacheBytes: 0))
        {
            if (resident.Experts != null) throw new Exception("expertCacheBytes: 0 must keep every expert on the device");
            want = await RunBoth(resident);
            residentBytes = resident.DeviceBytes;
        }
        using (var all = InferenceSession.CreateFromGGUF(accelerator, bytes, null, false, null, expertCacheBytes: 1 << 28))
        {
            var store = all.Experts ?? throw new Exception("a given pool size must be used");
            if (store.Slots != 24) throw new Exception($"{store.Slots} slots, the model has 24 quantized experts");
            slot = store.SlotBytes;
            var got = await RunBoth(all);
            SameBits("24 slots, prefill", got.Prefill, want.Prefill); SameBits("24 slots, decode", got.Decode, want.Decode);
            if (store.Misses > 24) throw new Exception($"{store.Misses} uploads with a slot for each of the 24 experts");
        }
        // (6, 2): two device buffers, 4 slots for two of the three blocks and 2 for the third. The last two: the experts stay in the file, and are read in one call or one by one
        long atOnce = Kernels.ExpertStore.ReadAtOnce; int whole = 0;
        foreach (var (slots, buffers, inFile, single) in new[] { (3, 1, false, false), (2, 1, false, false), (6, 2, false, false), (3, 1, true, false), (3, 1, true, true) })
        {
            Kernels.ExpertStore.MaxPartBytes = buffers > 1 ? 4 * slot : null; Kernels.ExpertStore.StayInFile = inFile;
            using var stream = new LateRangesStream(bytes);
            using var cached = await InferenceSession.CreateFromGGUFStreamAsync(accelerator, stream, expertCacheBytes: slots * slot + 17);
            Kernels.ExpertStore.MaxPartBytes = null; Kernels.ExpertStore.StayInFile = null;
            var store = cached.Experts!; int calls = stream.Calls;
            if (store.FromFile != inFile || inFile && (store.HostBytes > 0 || !cached.ReadsGgufSource)) throw new Exception($"experts in the file: {store.FromFile}, expected {inFile}; {store.HostBytes} bytes in host memory");
            if (store.PoolParts.Count != buffers) throw new Exception($"{slots} slots in {store.PoolParts.Count} buffers, expected {buffers}");
            if (store.Slots != slots) throw new Exception($"{store.Slots} slots, expected {slots}");
            if (single) Kernels.ExpertStore.ReadAtOnce = 1; (float[] Prefill, float[] Decode) got; try { got = await RunBoth(cached); } finally { Kernels.ExpertStore.ReadAtOnce = atOnce; }
            SameBits($"{slots} slots, prefill", got.Prefill, want.Prefill); SameBits($"{slots} slots, decode", got.Decode, want.Decode);
            if (inFile && stream.Calls < calls + 3) throw new Exception($"{stream.Calls - calls} reads from the file");
            if (inFile && !single) whole = stream.Calls - calls; if (single && stream.Calls - calls <= whole) throw new Exception($"{stream.Calls - calls} reads of single experts, {whole} of all that a block missed");
            if (store.Misses <= 24) throw new Exception($"{slots} slots: only {store.Misses} uploads, nothing was evicted");
            if (cached.DeviceBytes >= residentBytes) throw new Exception($"{slots} slots: {cached.DeviceBytes} device bytes, all resident {residentBytes}");
            Console.WriteLine($"[qwen4exp experts] {slots} of 24 slots: {store.Hits} hits, {store.Misses} uploads, same bits; {cached.DeviceBytes} device bytes, {residentBytes} with all experts resident");
        }
        try { using var tooSmall = InferenceSession.CreateFromGGUF(accelerator, bytes, null, false, null, expertCacheBytes: slot); }
        catch (InvalidOperationException ex) when (ex.Message.Contains("a step needs 2")) { return; }
        throw new Exception("a pool of one slot was accepted for a model that runs 2 experts a token");
    });

    /// <summary>With no pool size given, the free device memory decides: every expert is resident when the model fits, else the pool takes what the rest of the model left.</summary>
    [TestMethod(Timeout = 300000)]
    public async Task Qwen4Exp_ExpertCache_FollowsTheFreeMemory() => await RunTest(async accelerator =>
    {
        var (bytes, _) = await LoadQwen4Tiny();
        long slot, rest, reserve, reserveLong; const int Long = 1 << 20; long? before = accelerator.DeviceMemoryBudgetBytes;
        try
        {
            accelerator.DeviceMemoryBudgetBytes = LargeBudget;
            using (var stream = new MemoryStream(bytes))   // the in-memory loader keeps its transpose temporaries in a browser
            using (var probe = await InferenceSession.CreateFromGGUFStreamAsync(accelerator, stream, expertCacheBytes: 1 << 28))
            {
                await accelerator.SynchronizeAsync();
                slot = probe.Experts!.SlotBytes; rest = probe.DeviceBytes - probe.Experts.DeviceBytes; reserve = probe.Experts.Reserve - PoolRest(accelerator);
            }
            using (var stream = new MemoryStream(bytes))
            using (var probe = await InferenceSession.CreateFromGGUFStreamAsync(accelerator, stream, expertCacheBytes: 1 << 28, contextTokens: Long)) reserveLong = probe.Experts!.Reserve - PoolRest(accelerator);
            // one attention block with one K/V head of 32: bf16 keys and values and 128 bytes a token, and 64 for the store's scratch where it has one
            long each = Kernels.GGUFDecodeKVCache.StagesSixteenBits ? 192 : 128; if (reserveLong - reserve < each * (Long - 4096)) throw new Exception($"room for {Long} tokens is {reserveLong - reserve} bytes more than for 4,096");
            await accelerator.SynchronizeAsync(); accelerator.DeviceMemoryBudgetBytes = BudgetFor(accelerator, accelerator.AllocatedDeviceBytes + reserve + rest + 5 * slot + slot / 2);
            using (var stream = new MemoryStream(bytes))
            using (var tight = await InferenceSession.CreateFromGGUFStreamAsync(accelerator, stream))
            {
                if (tight.Experts == null) throw new Exception("the model does not fit the budget, yet every expert is resident");
                if (tight.Experts.Slots != 5) throw new Exception($"{tight.Experts.Slots} slots, the budget leaves room for 5");
            }
            accelerator.DeviceMemoryBudgetBytes = BudgetFor(accelerator, accelerator.AllocatedDeviceBytes + reserveLong + rest + 3 * slot + slot / 2);
            using (var stream = new MemoryStream(bytes))
            using (var longer = await InferenceSession.CreateFromGGUFStreamAsync(accelerator, stream, contextTokens: Long))
                if (longer.Experts?.Slots != 3) throw new Exception($"{longer.Experts?.Slots.ToString() ?? "no pool, all"} slots for a context of {Long} tokens, the budget leaves room for 3");
            accelerator.DeviceMemoryBudgetBytes = BudgetFor(accelerator, accelerator.AllocatedDeviceBytes + reserve + (1 << 28));
            using var roomy = InferenceSession.CreateFromGGUF(accelerator, bytes);
            if (roomy.Experts != null) throw new Exception("the model fits the budget, yet its experts are in a pool");
        }
        finally { accelerator.DeviceMemoryBudgetBytes = before; }
    });

    /// <summary>What a closed model held in host memory counts as free again when the next one looks for room: its arrays wait for a full collection, which the loader runs before it leaves the experts in the file.</summary>
    [TestMethod(Timeout = 120000)]
    public async Task ExpertStore_AClosedModelsMemory_IsFreeForTheNext() => await RunTest(async accelerator =>
    {
        if (OperatingSystem.IsBrowser()) throw new UnsupportedTestException("a desktop rule: in a browser the kind of the stream decides");
        const int Block = 256 << 20, Blocks = 3; long Held() { GC.Collect(0); return GC.GetGCMemoryInfo(GCKind.Any).TotalCommittedBytes; }
        // blocks as the store takes them, old enough to outlive small collections; in a method of their own, so that nothing here keeps them
        [System.Runtime.CompilerServices.MethodImpl(System.Runtime.CompilerServices.MethodImplOptions.NoInlining)] static long Take(Func<long> held)
        {
            var blocks = Enumerable.Range(0, Blocks).Select(_ => { var b = GC.AllocateUninitializedArray<byte>(Block, pinned: true); b.AsSpan().Fill(1); return b; }).ToArray(); long n = held(); GC.KeepAlive(blocks); return n;
        }
        Kernels.HostRoom.FreeAfterCollection(0); long before = Held(), full = Take(Held), dropped = Held(); const long All = (long)Block * Blocks;
        if (full - before < All * 9 / 10 || dropped - before < All * 9 / 10) throw new UnsupportedTestException($"the runtime gave the blocks back by itself: {before >> 20}, {full >> 20}, {dropped >> 20} MB");
        Kernels.HostRoom.FreeAfterCollection(0); long after = Held(); var (free, all) = Kernels.HostRoom.Free();
        if (after - before > All / 10) throw new Exception($"{before >> 20} MB before, {dropped >> 20} with the dropped blocks, {after >> 20} after the full collection"); if (free <= 0 || free > all) throw new Exception($"{free} of {all} bytes free");
        // more than there is: it looks for two seconds and says what is there
        var clock = System.Diagnostics.Stopwatch.StartNew(); if (Kernels.HostRoom.FreeAfterCollection(long.MaxValue) is var most && (most <= 0 || most > all) || clock.ElapsedMilliseconds is < 1900 or > 20000) throw new Exception($"{most} of {all} bytes after {clock.ElapsedMilliseconds} ms");
        if (Kernels.HostRoom.Meminfo(["MemTotal:       32768000 kB", "MemFree:          204800 kB", "MemAvailable:   20480000 kB", "Buffers: 1 kB"]) != (20480000L * 1024, 32768000L * 1024) || Kernels.HostRoom.Meminfo(["MemTotal: 5 kB"]) != null || Kernels.HostRoom.Meminfo([]) != null) throw new Exception("/proc/meminfo");
        await Task.CompletedTask;
    });

    /// <summary>With a pool of experts on the desktop: host memory without room for all of them leaves them in the model's file, and the logits have the same bits. Only when the model comes from files, and with room for them they are loaded.</summary>
    [TestMethod(Timeout = 300000)]
    public async Task Qwen4Exp_ExpertsStayInTheFile_WithoutHostMemory() => await RunTest(async accelerator =>
    {
        if (OperatingSystem.IsBrowser()) throw new UnsupportedTestException("a desktop rule: in a browser the kind of the stream decides");
        var (bytes, _) = await LoadQwen4Tiny(); const int Vocab = 512, Prompt = 9, T = 24; var rng = new Random(31); var tokens = Enumerable.Range(0, T).Select(_ => (float)rng.Next(8, Vocab)).ToArray();
        string path = Path.Combine(Path.GetTempPath(), $"ml-test-{Guid.NewGuid():N}.gguf"); await File.WriteAllBytesAsync(path, bytes); var before = (Kernels.ExpertStore.HostMemory, Kernels.ExpertStore.StayInFile);
        try
        {
            Kernels.ExpertStore.StayInFile = null; float[]? want = null; long experts = 0;
            async Task Run(string what, Stream stream, long free, long all, bool inFile)
            {
                await using var _ = stream; Kernels.ExpertStore.HostMemory = (free, all);
                using var session = await InferenceSession.CreateFromGGUFStreamAsync(accelerator, stream, expertCacheBytes: 40_000); var store = session.Experts ?? throw new Exception($"{what}: no pool");
                if (store.FromFile != inFile || !session.ReadsGgufSource || store.HostBytes > 0 == inFile) throw new Exception($"{what}: in the file: {store.FromFile}, the session needs its file: {session.ReadsGgufSource}, {store.HostBytes} bytes in host memory; expected {inFile}");
                if (!inFile) experts = store.HostBytes;
                using var kv = Qwen4KvCache(accelerator, bytes, 64); session.EnableGGUFDecode(kv); var got = new List<float>();
                try
                {
                    got.AddRange(await Qwen4DecodeStep(accelerator, session, tokens[..Prompt], Vocab));
                    for (int p = Prompt; p < T; p++) got.AddRange(await Qwen4DecodeStep(accelerator, session, new[] { tokens[p] }, Vocab));
                }
                finally { session.DisableGGUFDecode(); }
                if (store.Misses <= store.Slots) throw new Exception($"{what}: {store.Misses} misses with {store.Slots} slots: nothing was evicted");
                want ??= got.ToArray();
                for (int i = 0; i < want.Length; i++) if (BitConverter.SingleToInt32Bits(got[i]) != BitConverter.SingleToInt32Bits(want[i])) throw new Exception($"{what}: logit {i} is {got[i]:G9}, from host memory {want[i]:G9}");
            }
            FileStream OpenFile() => new(path, FileMode.Open, FileAccess.Read, FileShare.Read, 0, useAsync: true);
            await Run("a lot of memory", OpenFile(), 1L << 40, 1L << 40, false);
            long eighth = 1 << 20;
            await Run("room for the experts and an eighth", OpenFile(), experts + eighth, 8 * eighth, false);
            await Run("one byte less", OpenFile(), experts + eighth - 1, 8 * eighth, true);
            await Run("no memory, but the model is no file", new MemoryStream(bytes), 0, 8 * eighth, false);
            Kernels.ExpertStore.StayInFile = false; await Run("no memory, but told to load them", OpenFile(), 0, 8 * eighth, false);

            // Qwen4 reads its n-gram table from the file with or without the experts. gpt-oss has none: only experts that stay there need the file after the load
            Kernels.ExpertStore.StayInFile = null; var http = GetHttpClient() ?? throw new UnsupportedTestException("HttpClient not available"); await File.WriteAllBytesAsync(path, await http.GetByteArrayAsync("test-models/gptoss-tiny.gguf"));
            foreach (bool inFile in new[] { true, false })
            {
                Kernels.ExpertStore.HostMemory = (inFile ? 0 : 1L << 40, 8 * eighth); await using var stream = OpenFile(); using var session = await InferenceSession.CreateFromGGUFStreamAsync(accelerator, stream, expertCacheBytes: 1 << 24);
                if (session.Experts!.FromFile != inFile || session.ReadsGgufSource != inFile) throw new Exception($"gpt-oss: in the file: {session.Experts.FromFile}, the session needs its file: {session.ReadsGgufSource}; expected {inFile}");
            }
        }
        finally { (Kernels.ExpertStore.HostMemory, Kernels.ExpertStore.StayInFile) = before; File.Delete(path); }
    });

    private static async Task<float[]> Qwen4DecodeStep(Accelerator accelerator, InferenceSession session, float[] tokens, int vocab)
    {
        using var ids = accelerator.Allocate1D(tokens);
        var o = await session.RunDecodeStepAsync(new Dictionary<string, Tensor> { ["input_ids"] = new Tensor(ids.View, new[] { 1, tokens.Length }, "input_ids") });
        var t = o.TryGetValue("logits", out var l) ? l : o.Values.First();
        int n = tokens.Length * vocab;
        using var read = accelerator.Allocate1D<float>(n);
        await read.View.CopyFromAsync(t.Data.SubView(0, n));
        await accelerator.SynchronizeAsync();
        return await read.CopyToHostAsync<float>(0, n);
    }

    /// <summary>
    /// Incremental decode equals the reference at every position, three ways: every token fed one at a time; a prefill
    /// of 5 then single tokens (the conv histories, the scan state, the PLE 9-row history and the 2-token hash memory
    /// cross the prefill/decode boundary; token 4 is the EOS, so the first decoded tokens hash across it); and the same
    /// prompt again on the same session after a reset (nothing of the first pass may survive).
    /// </summary>
    [TestMethod(Timeout = 300000)]
    public async Task Qwen4Exp_TinyModel_DecodeMatchesReference() => await RunTest(async accelerator =>
    {
        RequireAtomicsAndScatter(accelerator);   // the Gated DeltaNet scan: each thread writes its column of the state
        using var _simt = PinSimtGemm();
        var (bytes, expected) = await LoadQwen4Tiny();
        var tokens = expected.GetProperty("tokens").EnumerateArray().Select(t => (float)t.GetInt32()).ToArray();
        var want = Qwen4Logits(expected);
        var margins = expected.GetProperty("top1_margin").EnumerateArray().Select(m => m.GetSingle()).ToArray();
        int vocab = want[0].Length, T = tokens.Length;

        using var session = InferenceSession.CreateFromGGUF(accelerator, bytes);
        using var kv = Qwen4KvCache(accelerator, bytes, 64);
        session.EnableGGUFDecode(kv);
        try
        {
            float worst = 0f;
            foreach (var (what, prefill) in new[] { ("token by token", 1), ("prefill 5 + decode", 5), ("again after reset", 3) })
            {
                session.ResetGGUFDecode();
                var first = await Qwen4DecodeStep(accelerator, session, tokens[..prefill], vocab);
                for (int pos = 0; pos < prefill; pos++)
                    worst = MathF.Max(worst, Qwen4CompareLogits(what, pos, first.AsSpan(pos * vocab, vocab), want[pos], margins[pos]));
                for (int pos = prefill; pos < T; pos++)
                {
                    var step = await Qwen4DecodeStep(accelerator, session, new[] { tokens[pos] }, vocab);
                    worst = MathF.Max(worst, Qwen4CompareLogits(what, pos, step, want[pos], margins[pos]));
                }
            }
            Console.WriteLine($"[qwen4exp decode] 3 passes x {T} positions match the reference, largest error {worst:G3}");
        }
        finally { session.DisableGGUFDecode(); }
    });

    /// <summary>
    /// The recurrent state describes ONE cursor. Running a step twice at the same cursor without a restore must be
    /// visible (else the snapshot would be untested), and with CreateSnapshot / RestoreSnapshot the second run must
    /// reproduce the first: the contract WebGPU decode capture and KV-prefix reuse rely on.
    /// </summary>
    [TestMethod(Timeout = 300000)]
    public async Task Qwen4Exp_TinyModel_StateSnapshotRestoresTheCursor() => await RunTest(async accelerator =>
    {
        RequireAtomicsAndScatter(accelerator);   // the Gated DeltaNet scan: each thread writes its column of the state
        using var _simt = PinSimtGemm();
        var (bytes, expected) = await LoadQwen4Tiny();
        var tokens = expected.GetProperty("tokens").EnumerateArray().Select(t => (float)t.GetInt32()).ToArray();
        var want = Qwen4Logits(expected);
        int vocab = want[0].Length;
        const int P = 6;

        using var session = InferenceSession.CreateFromGGUF(accelerator, bytes);
        using var kv = Qwen4KvCache(accelerator, bytes, 64);
        session.EnableGGUFDecode(kv);
        try
        {
            await Qwen4DecodeStep(accelerator, session, tokens[..P], vocab);
            var state = session.RecurrentState ?? throw new Exception("no RecurrentStateCache for a Gated DeltaNet model");
            if (state.StatePos != P) throw new Exception($"StatePos {state.StatePos} after a prefill of {P}");
            using var snap = state.CreateSnapshot();
            await accelerator.SynchronizeAsync();

            var a = await Qwen4DecodeStep(accelerator, session, new[] { tokens[P] }, vocab);
            Qwen4CompareLogits("first run at the cursor", P, a, want[P], 0f);
            if (state.StatePos != P + 1) throw new Exception($"StatePos {state.StatePos} after one step at {P}");

            // the same cursor again WITHOUT a restore: the state has moved on, so the logits must differ
            session.SetGGUFDecodePastLen(P);
            var b = await Qwen4DecodeStep(accelerator, session, new[] { tokens[P] }, vocab);
            float moved = 0f;
            for (int v = 0; v < vocab; v++) moved = MathF.Max(moved, MathF.Abs(b[v] - want[P][v]));
            if (moved < 1e-3f) throw new Exception($"re-running cursor {P} without a restore changed nothing ({moved:G3}): the state is not being carried");

            // with the snapshot restored it reproduces the reference
            state.RestoreSnapshot(snap);
            await accelerator.SynchronizeAsync();
            if (state.StatePos != P) throw new Exception($"StatePos {state.StatePos} after the restore");
            session.SetGGUFDecodePastLen(P);
            var c = await Qwen4DecodeStep(accelerator, session, new[] { tokens[P] }, vocab);
            float err = Qwen4CompareLogits("after the restore", P, c, want[P], 0f);
            Console.WriteLine($"[qwen4exp state] unrestored re-run differs by {moved:G3}; restored re-run matches (error {err:G3})");
        }
        finally { session.DisableGGUFDecode(); }
    });
}
