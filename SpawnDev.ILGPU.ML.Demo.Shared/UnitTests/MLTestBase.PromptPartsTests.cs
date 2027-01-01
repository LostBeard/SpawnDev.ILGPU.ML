using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.GGUF;
using SpawnDev.ILGPU.ML.Kernels;
using SpawnDev.ILGPU.ML.Pipelines;
using SpawnDev.ILGPU.ML.Tensors;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.ML.Demo.Shared.UnitTests;

public abstract partial class MLTestBase
{
    /// <summary>
    /// The sizes of a prompt's parts against devices whose speed is known here and not to them: from one that manages 3e10 multiplications and additions a second to a card of today, models from 0.3B to 12B, and with kernels that take
    /// three seconds to compile the first time a size runs. No launch may take a second (Windows ends a device after two), a fast card must soon read whole parts and go on doing so, a slow one must not end with parts far smaller
    /// than it manages, and every token is read once.
    /// </summary>
    [TestMethod]
    public async Task PromptParts_SizesFollowTheDevice() => await RunPureTest(async () =>
    {
        await Task.CompletedTask; const int Most = 1024, Blocks = 24, Launches = 12; int runs = 0, slowParts = 0;
        foreach (double speed in new[] { 3e10, 6e10, 1.2e11, 4e11, 2e12, 8e12 }) foreach (long matrix in new[] { 1024L * 4096, 2048L * 8192, 3840L * 15360 }) foreach (double compile in new[] { 0.0, 3000 })
        {
            var parts = new PromptParts(matrix); var known = new HashSet<int>(); string at = $"{speed:G2} a second, a matrix of {matrix / 1e6:F0} M values, {compile / 1000:F0} s to compile"; int full = 0, small = 0;
            foreach (int tokens in new[] { 300, 5000, 40, 12000, 1500 })
            {
                int left = tokens; double longest = 0;
                while (left > 0)
                {
                    int rows = parts.Next(left, Most); if (rows < 1 || rows > Math.Min(left, Most)) throw new Exception($"{at}: a part of {rows} tokens with {left} left");
                    double launch = 2000.0 * matrix * rows / speed, all = launch * 3 * Blocks; longest = Math.Max(longest, launch);
                    long end = tokens - left + rows; if (parts.Learns(rows, end, Most)) parts.Ran(rows, end, Most, Math.Min(all, PromptParts.AheadMs + launch) + (known.Add(rows) ? compile : 0));
                    if (rows < left) { if (rows == Most) full++; else { small++; if (rows * 4 * launch / rows < PromptParts.MostMs && known.Contains(rows) && full > 0) throw new Exception($"{at}: a part of {rows} tokens after whole ones"); } }
                    left -= rows; runs++;
                }
                if (longest > 1000) throw new Exception($"{at}: a launch takes {longest:F0} ms in a prompt of {tokens} tokens");
            }
            // what one launch of a whole part takes on this device: far below the limit means that only the first few parts were smaller (of each size two, when the first one compiles the kernels)
            double whole = 2000.0 * matrix * Most / speed; if (whole < 100 && (small > 8 || full == 0)) throw new Exception($"{at}: a whole part takes {whole:F0} ms a launch, but {small} parts were smaller and {full} whole");
            double last = 2000.0 * matrix * parts.Rows / speed; if (parts.Rows < Most && last < PromptParts.MostMs / 5) throw new Exception($"{at}: parts of {parts.Rows} tokens in the end, {last:F0} ms a launch"); if (parts.Rows < Most) slowParts++;
        }
        if (slowParts < 6) throw new Exception($"only {slowParts} devices were slow enough for smaller parts"); if (runs < 500) throw new Exception($"only {runs} parts ran");
        // a device half as fast as the arithmetic takes for slow: the first part of a size may be slow because kernels are compiled, the second one says that it is the device, and from then on every launch is short enough
        foreach (long matrix in new[] { 1024L * 4096, 2048L * 8192, 3840L * 15360 })
        {
            const double Speed = 1.5e10; var parts = new PromptParts(matrix); int ran = 0, start = parts.Rows; double worst = 0;
            for (int left = 6000; left > 0;)
            {
                int rows = parts.Next(left, Most); double launch = 2000.0 * matrix * rows / Speed; if (ran >= 2) worst = Math.Max(worst, launch);
                if (rows >= PromptParts.Least) parts.Ran(rows, 6000 - left + rows, Most, Math.Min(launch * 3 * Blocks, PromptParts.AheadMs + launch)); left -= rows; ran++;
            }
            if (start > PromptParts.Least && (worst > PromptParts.MostMs || parts.Rows >= start)) throw new Exception($"a slow device, a matrix of {matrix / 1e6:F0} M values: parts of {start} tokens at the start and {parts.Rows} in the end, a launch takes {worst:F0} ms");
        }
        // a caller's own limit counts, also below the smallest part
        var limited = new PromptParts(1000); if (limited.Next(100, 8) != 8 || limited.Next(5, 8) != 5) throw new Exception("the caller's limit does not count"); limited.Ran(8, 8, 8, 1); if (limited.Learns(8, 16, 8) || limited.Next(100, 8) != 8) throw new Exception("a limit of 8 tokens: it still measures");

        // Timing a part costs time, so it ends: a prompt that comes again and again is timed twice at most (kernels are compiled the first time), one that is slow for a reason stays at whole tiles, and far behind in the context, where
        // the attention has more to read, the same number of tokens is timed again.
        foreach (int tokens in new[] { 64, 100, 200, 1000 })
        {
            var parts = new PromptParts(2048L * 8192); var compiled = new HashSet<int>(); int timed = 0;      // 256 tokens a part by arithmetic
            for (int again = 0; again < 20; again++)
                for (int left = tokens; left > 0;) { int rows = parts.Next(left, Most); long end = tokens - left + rows; if (parts.Learns(rows, end, Most)) { timed++; parts.Ran(rows, end, Most, rows * 300.0 / 256 + (compiled.Add(rows) ? 3000 : 0)); } left -= rows; }
            if (timed is < 2 or > 12 || tokens <= 200 && timed != 2) throw new Exception($"a prompt of {tokens} tokens twenty times: {timed} parts were timed");
            if (parts.Rows != 256) throw new Exception($"parts of {parts.Rows} tokens where 256 take 300 ms");
            if (tokens < 1000 && !parts.Learns(tokens, 64 * tokens, Most)) throw new Exception($"{tokens} tokens far behind in the context are not timed again");
        }
        // everything takes far too long, whatever the size: LFM2 on an Intel HD 620, where a block of the model passes between two waits, ended with parts of 32 tokens, which the products with many rows do not like
        var slow = new PromptParts(2048L * 8192); int slowTimed = 0;
        for (int i = 0; i < 40; i++) { int rows = slow.Next(5000, Most); if (slow.Learns(rows, 512, Most)) { slowTimed++; slow.Ran(rows, 512, Most, 900); } }
        if (slow.Rows != 64 || slow.Next(5000, Most) != 64 || slowTimed > 8) throw new Exception($"a slow device: parts of {slow.Rows} tokens, {slowTimed} were timed");
        // a prompt that is slow at its end does not make the beginning of the next one slow for good
        var far = new PromptParts(2048L * 8192);
        for (int prompt = 0; prompt < 3; prompt++)
        {
            int largest = 0; for (int left = 30000; left > 0;) { int rows = far.Next(left, Most); long end = 30000 - left + rows; if (end < 4000) largest = Math.Max(largest, rows); if (far.Learns(rows, end, Most)) far.Ran(rows, end, Most, rows * (0.3 + end / 10000.0)); left -= rows; }
            if (prompt > 0 && largest < 512) throw new Exception($"prompt {prompt}: parts of {largest} tokens at its beginning"); if (far.Rows > 256) throw new Exception($"prompt {prompt}: parts of {far.Rows} tokens at its end");
        }
    });

    /// <summary>
    /// A prompt that both engines read in parts whose size is measured gives the logits of one that runs in one piece, and so does the token behind it: a model with K/V rows only, one with short convolutions, one with a Gated DeltaNet
    /// block. The parts really are of several sizes, without a token that could cancel the prompt.
    /// </summary>
    [TestMethod(Timeout = 300000)]
    public async Task PromptParts_SameLogitsAsInOnePiece() => await RunTest(async accelerator =>
    {
        using var _simt = PinSimtGemm(); var assets = GetHttpClient() ?? throw new UnsupportedTestException("HttpClient not available"); const int N = 150, Embd = 256, Ffn = 320, Slow = 1 << 30; var notes = new List<string>();
        var llama = await assets.GetByteArrayAsync("test-train/tiny-llama-f16.gguf");
        void Near(string what, float[] got, float[] want)
        {
            double top = want.Max(Math.Abs), worst = 0; if (got.Length != want.Length || top < 1e-3) throw new Exception($"{what}: {got.Length} logits, {want.Length} expected, the largest {top}");
            for (int i = 0; i < want.Length; i++) worst = Math.Max(worst, Math.Abs(got[i] - (double)want[i])); if (!(worst <= 2e-4 * top)) throw new Exception($"{what}: a logit is off by {worst:E2} of {top:F2}"); notes.Add($"{what} {worst / top:E1}");
        }
        foreach (var (name, gguf) in new[] { ("K/V rows", llama), ("short convolutions", BuildTinyLfm2GGUF(Embd, 32, Ffn, 256, 3, new Random(11))), ("Gated DeltaNet", BuildTinyQwen35GGUF(Embd, 32, Ffn, 256, new Random(21))) })
        {
            if (accelerator.AcceleratorType == AcceleratorType.WebGL && name == "Gated DeltaNet") continue;      // needs several stores a thread
            if (accelerator.AcceleratorType == AcceleratorType.CPU && name != "K/V rows") continue;              // quantized products run in groups of 768 threads there: past 10 minutes
            using var stream = new MemoryStream(gguf); using var session = await InferenceSession.CreateFromGGUFStreamAsync(accelerator, stream, lastPositionLogits: true);
            if (session.PromptChunk != 1024) throw new Exception($"{name}: the loader allows {session.PromptChunk} tokens a part");
            bool card = accelerator.AcceleratorType is AcceleratorType.Cuda or AcceleratorType.OpenCL or AcceleratorType.WebGPU or AcceleratorType.WebGL; if (session.Parts != null != card) throw new Exception($"{name}: parts are measured {(card ? "nowhere, and this device may be reset" : "where nobody resets a device")}");
            var (heads, dims) = GGUFGraphBuilder.GetKvCacheGeometry(session.GgufModel!); using var kv = new GGUFDecodeKVCache(accelerator, heads, dims, maxSeqLen: N + 4, precision: KVCachePrecision.F32); session.EnableGGUFDecode(kv);
            try
            {
                var prompt = Enumerable.Range(0, N).Select(i => (i * 7 + 5) % 32).ToArray(); var seen = new List<int>();
                async Task<float[]> Read(int[] ids)
                {
                    using var input = accelerator.Allocate1D(ids.Select(i => (float)i).ToArray()); var o = await session.RunDecodeStepAsync(new Dictionary<string, Tensor> { ["input_ids"] = new Tensor(input.View, new[] { 1, ids.Length }, "input_ids") });
                    var l = o.TryGetValue("logits", out var x) ? x : o.Values.First(); int row = l.Shape[^1]; using var read = accelerator.Allocate1D<float>(row); await read.View.CopyFromAsync(l.Data.SubView(l.ElementCount - row, row)); await accelerator.SynchronizeAsync(); session.ReturnOutputs(o);
                    return await read.CopyToHostAsync<float>(0, row);
                }
                session.Parts = null; var whole = await Read(prompt); var next = await Read(new[] { 9 });
                session.ResetGGUFDecode(); session.Parts = new PromptParts(Slow); if (session.Parts.Rows != PromptParts.Least) throw new Exception($"parts of {session.Parts.Rows} tokens at the start");
                // a device that turns out to be fast reads the rest in one part that nobody times, so the parts are counted where they begin
                session.PromptPartBegins = seen.Add; int waits = session.PromptPace.Waits;
                try { Near(name, await Read(prompt), whole); } finally { session.PromptPartBegins = null; }
                Near(name + ", a token behind it", await Read(new[] { 9 }), next);
                if (seen.Count < 2 || seen[0] != 0 || seen[1] != PromptParts.Least) throw new Exception($"{name}: parts at {string.Join(", ", seen)}"); if (session.PromptPace.Waits - waits < seen.Count - 1) throw new Exception($"{name}: {session.PromptPace.Waits - waits} waits for {seen.Count} parts"); notes.Add($"parts at {string.Join(", ", seen)}");
            }
            finally { session.DisableGGUFDecode(); await accelerator.SynchronizeAsync(); }
        }
        if (accelerator.AcceleratorType is AcceleratorType.Cuda or AcceleratorType.OpenCL or AcceleratorType.WebGPU)
        {
            using var dec = await GgufBatchDecoder.CreateAsync(accelerator, new MemoryStream(llama), N + 4, 1, null); var prompt = Enumerable.Range(0, N).Select(i => (i * 37 + 5) % dec.Vocab).ToArray(); var seen = new List<int>();
            await dec.PrefillAsync(prompt, 0f, false); var whole = await dec.ReadLogitsAsync(); dec.Parts = new PromptParts(Slow); dec.PromptPartBegins = seen.Add;
            try { await dec.PrefillAsync(prompt, 0f, false); } finally { dec.PromptPartBegins = null; }
            Near("the batch decoder", await dec.ReadLogitsAsync(), whole); if (seen.Count < 2 || seen[1] != PromptParts.Least) throw new Exception($"the batch decoder: parts at {string.Join(", ", seen)}");
        }
        return $"{accelerator.AcceleratorType}: {string.Join("; ", notes)}";
    });

    /// <summary>
    /// The batch decoder's scratch for prompts grows with them, and the smaller one goes: after prompts of growing length it holds what a decoder holds that read the longest only, and answers as that one, with recorded steps between the
    /// prompts. Until 2027-01-01 every smaller buffer stayed (Qwen3 0.6B on an iPhone: 1,400 MB instead of 1,100).
    /// </summary>
    [TestMethod(Timeout = 120000)]
    public async Task GgufBatchDecoder_KeepsTheScratchOfTheLongestPromptOnly() => await RunTest(async accelerator =>
    {
        if (accelerator.AcceleratorType is not (AcceleratorType.Cuda or AcceleratorType.OpenCL or AcceleratorType.WebGPU)) throw new UnsupportedTestException("the batch decoder's devices");
        const int N = 150; var assets = GetHttpClient() ?? throw new UnsupportedTestException("HttpClient not available"); var llama = await assets.GetByteArrayAsync("test-train/tiny-llama-f16.gguf");
        async Task<(float[] Prompt, float[] Step, long Bytes)> Read(params int[] lengths)
        {
            using var dec = await GgufBatchDecoder.CreateAsync(accelerator, new MemoryStream(llama), N + 8, 1, null); float[] prompt = [], step = [];
            foreach (int n in lengths)
            {
                await dec.PrefillAsync(Enumerable.Range(0, n).Select(i => (i * 37 + 5) % dec.Vocab).ToArray(), 0f, false); prompt = await dec.ReadLogitsAsync();
                for (int i = 0; i < 4; i++) { await dec.StepAsync(new[] { (9 + i) % dec.Vocab }); step = await dec.ReadLogitsAsync(); }
            }
            return (prompt, step, dec.DeviceBytes);
        }
        var once = await Read(N, N, N, N, N); var grown = await Read(20, 40, 70, 110, N);      // (as many steps in both: the recording of steps has small buffers of its own)
        if (!grown.Prompt.SequenceEqual(once.Prompt) || !grown.Step.SequenceEqual(once.Step)) throw new Exception("other logits after shorter prompts");
        if (grown.Bytes != once.Bytes) throw new Exception($"{grown.Bytes:N0} bytes after prompts of growing length, {once.Bytes:N0} after the longest alone");
        Console.WriteLine($"[Scratch] {accelerator.AcceleratorType}: {once.Bytes:N0} bytes");
    });
}
