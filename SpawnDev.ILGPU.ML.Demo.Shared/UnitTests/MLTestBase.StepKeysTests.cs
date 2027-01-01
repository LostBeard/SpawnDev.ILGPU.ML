using System.Text.Json;
using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.GGUF;
using SpawnDev.ILGPU.ML.Hub;
using SpawnDev.ILGPU.ML.Pipelines;
using SpawnDev.ILGPU.ML.Preprocessing;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.ML.Demo.Shared.UnitTests;

public abstract partial class MLTestBase
{
    /// <summary>
    /// A step of one sequence with <see cref="GgufBatchDecoder.StepKeys"/> (the attention of the other engine, recorded for the length in use) against the kernels of a batch: the scores of every step, for the only sequence and for one that goes on
    /// alone out of three with different tokens (its own part of the cache), over a length at which the step has to be recorded again, with 16-bit and fp32 caches. A new, shorter prompt then replays the recording made for the longer one.
    /// </summary>
    [TestMethod(Timeout = 240000)]
    public async Task<string> GgufBatchDecoder_StepKeys_SameScores() => await RunTestWithResult(async accelerator =>
    {
        if (accelerator.AcceleratorType is not (AcceleratorType.Cuda or AcceleratorType.WebGPU)) throw new UnsupportedTestException("CUDA and WebGPU have these steps");
        var http = GetHttpClient() ?? throw new UnsupportedTestException("HttpClient not available"); var files = new List<(string Name, byte[] File)> { ("tiny llama", await http.GetByteArrayAsync("test-train/tiny-llama-f16.gguf")) };
        foreach (var c in JsonDocument.Parse(await http.GetStringAsync("test-models/gguf-kinds.json")).RootElement.GetProperty("cases").EnumerateArray())
        {
            var one = KindModel(c, InF16); var header = GGUFParser.Parse(one); if (files.Count < 4 && GgufBatchDecoder.Supports(header, out _) && header.AttentionHeadCount > header.AttentionHeadCountKV) files.Add((c.GetProperty("name").GetString()!, one));
        }
        if (files.Count < 2) throw new Exception("no model whose heads share keys"); bool half = GgufBatchDecoder.HalfKvCache; int first = GgufBatchDecoder.FirstStepKeys; var notes = new List<string>();
        try
        {
            GgufBatchDecoder.StepKeysInBrowser = true;
            GgufBatchDecoder.FirstStepKeys = 80;
            foreach (var (name, file) in files) foreach (bool fp16 in new[] { true, false })
            {
                GgufBatchDecoder.HalfKvCache = fp16; using var dec = await GgufBatchDecoder.CreateAsync(accelerator, new MemoryStream(file), 256, 3);
                async Task<List<float[]>> Run(int length, int sequence, int steps, int other = 0)
                {
                    var scores = new List<float[]>(); await dec.PrefillAsync(Enumerable.Range(0, length).Select(i => (i * 7 + 5 + (i == length / 2 ? other : 0)) % 32).ToArray()); if (sequence > 0) dec.Fork(3);
                    if (sequence > 0) for (int s = 0; s < 3; s++) await dec.StepAsync(new[] { 3 + s, 11 + 2 * s, 29 - 3 * s });
                    for (int s = 0; s < steps; s++) { await dec.StepAsync(new[] { (s * 5 + 9) % 32 }, new[] { sequence }); scores.Add(await dec.ReadLogitsAsync()); }
                    return scores;
                }
                foreach (var (length, sequence, steps, again) in new[] { (70, 0, 100, 2), (70, 2, 100, 2), (66, 1, 4, 1), (20, 0, 6, 0) })
                {
                    dec.StepKeys = false; var want = await Run(length, sequence, steps); var changed = await Run(length, sequence, steps, 9);
                    double Off(List<float[]> a, int s) { double top = want[s].Max(v => Math.Abs((double)v)); return top > 1e-6 ? a[s].Zip(want[s], (x, y) => Math.Abs(x - (double)y)).Max() / top : throw new Exception("only zeros"); }
                    double seen = Enumerable.Range(0, steps).Max(s => Off(changed, s)); if (!(seen > 2e-3)) throw new Exception($"{name}: another token in the middle of the prompt moves the scores by {seen:E1} only, so they say nothing about the attention"); if (dec.LastDecodeAttentionKernel == "step-keys") throw new Exception("off, and it ran");
                    dec.StepKeys = true; int captures = dec.CaptureStats.Captures; if (again == 0) await Run(70, 0, 1); var got = await Run(length, sequence, steps); int made = dec.CaptureStats.Captures - captures;
                    if (dec.LastDecodeAttentionKernel != "step-keys") throw new Exception($"ran {dec.LastDecodeAttentionKernel}"); if (dec.CaptureCuda && made != Math.Max(again, 1) + (sequence > 0 ? 1 : 0))      /* the steps of all three are recorded, too */ throw new Exception($"{length} tokens, sequence {sequence}, {steps} steps: recorded {made} times ({dec.LastCudaCaptureRefusal})");
                    double worst = 0; for (int s = 0; s < steps; s++) { double off = Off(got, s); if (!(off < 2e-4)) throw new Exception($"{name}, {(fp16 ? "fp16" : "fp32")}, {length} tokens, sequence {sequence}, step {s}: off by {off:E1}, another token in the prompt moves them by {seen:E1}"); worst = Math.Max(worst, off); }
                    notes.Add($"{name} {(fp16 ? "fp16" : "fp32")} {length}+{steps}, sequence {sequence}: {worst:E1} of {seen:E1}, recorded {made}");
                }
            }
        }
        finally { GgufBatchDecoder.HalfKvCache = half; GgufBatchDecoder.FirstStepKeys = first; GgufBatchDecoder.StepKeysInBrowser = false; }
        return string.Join("; ", notes);
    });

    /// <summary>The weights of a session (speech, pictures) wait for the device in WebKit as a chat model's do, whatever they are stored as, and arrive as they are: counts that end within a word too.</summary>
    [TestMethod(Timeout = 120000)]
    public async Task BufferPool_InWebKit_WeightsWaitForTheDevice() => await RunTest(async accelerator =>
    {
        if (accelerator.AcceleratorType != AcceleratorType.WebGPU) throw new UnsupportedTestException("a browser's WebGPU");
        bool? webKit = DeviceRoom.WebKit; long most = Hub.UploadRoom.Most; int piece = Hub.UploadRoom.Piece; var rnd = new Random(5); using var pool = new SpawnDev.ILGPU.ML.Tensors.BufferPool(accelerator);
        var values = Enumerable.Range(0, 9001).Select(_ => rnd.NextSingle() * 8 - 4).ToArray(); var halves = values.Select(v => (System.Half)v).ToArray();
        byte[] F32(int n) => System.Runtime.InteropServices.MemoryMarshal.AsBytes(values.AsSpan(0, n)).ToArray(); byte[] F16(int n) => System.Runtime.InteropServices.MemoryMarshal.AsBytes(halves.AsSpan(0, n)).ToArray();
        void Same(float[] got, Func<int, float> want, int n, string what) { for (int i = 0; i < n; i++) if (got[i] != want(i)) throw new Exception($"{what}, {n} values: value {i} is {got[i]:R}, expected {want(i):R}"); }
        try
        {
            DeviceRoom.WebKit = true; Hub.UploadRoom.Most = 4096; Hub.UploadRoom.Piece = 1024; Hub.UploadRoom.Highest = 0; int waits = Hub.UploadRoom.Waits;
            foreach (int n in new[] { 9000, 9001 })
            {
                var whole = await pool.AllocatePermanentFromStreamAsync(new MemoryStream(F32(n)), 0, n * 4, 1, new[] { n }); Same(await whole.Data.SubView(0, n).CopyToHostAsync(), i => values[i], n, "fp32");
                var wider = await pool.AllocatePermanentFromStreamAsync(new MemoryStream(F16(n)), 0, n * 2, 10, new[] { n }); await pool.FlushPendingFp16ConvertsAsync(); Same(await wider.Data.SubView(0, n).CopyToHostAsync(), i => (float)halves[i], n, "fp16 as fp32");
                var half = await pool.AllocateHalfWeightFromStreamAsync(new MemoryStream(F16(n)), 0, n * 2, 10, new[] { n }); Same((await half.Data.SubView(0, n).CopyToHostAsync()).Select(h => (float)h).ToArray(), i => (float)halves[i], n, "fp16");
                var less = await pool.AllocateHalfWeightFromStreamAsync(new MemoryStream(F32(n)), 0, n * 4, 1, new[] { n }); await pool.FlushPendingFp16ConvertsAsync(); Same((await less.Data.SubView(0, n).CopyToHostAsync()).Select(h => (float)h).ToArray(), i => (float)halves[i], n, "fp32 as fp16");
            }
            var (highest, waited) = (Hub.UploadRoom.Highest, Hub.UploadRoom.Waits - waits);
            if (highest < 4096 || highest >= 4096 + 1024) throw new Exception($"{highest} bytes on their way at a time, with room for 4,096 and pieces of 1,024"); if (waited < 30) throw new Exception($"only {waited} waits for 216 KB");
        }
        finally { DeviceRoom.WebKit = webKit; Hub.UploadRoom.Most = most; Hub.UploadRoom.Piece = piece; }
    });

    /// <summary>In WebKit the weights of a load wait for the device every so many bytes, and elsewhere never; the model is the same. Without it an iPhone 17 lost its device at the end of a load (<see cref="Hub.UploadRoom"/>).</summary>
    [TestMethod(Timeout = 120000)]
    public async Task GgufBatchDecoder_InWebKit_ALoadWaitsForTheDevice() => await RunTest(async accelerator =>
    {
        if (accelerator.AcceleratorType != AcceleratorType.WebGPU) throw new UnsupportedTestException("a browser's WebGPU");
        var http = GetHttpClient() ?? throw new UnsupportedTestException("HttpClient not available"); var file = await http.GetByteArrayAsync("test-train/tiny-llama-f16.gguf"); bool? webKit = DeviceRoom.WebKit; long most = Hub.UploadRoom.Most; int piece = Hub.UploadRoom.Piece;
        async Task<(float[] Scores, int Waits)> Load(bool inWebKit, long room)
        {
            DeviceRoom.WebKit = inWebKit; Hub.UploadRoom.Most = room; int before = Hub.UploadRoom.Waits; using var dec = await GgufBatchDecoder.CreateAsync(accelerator, new MemoryStream(file), 64, 1); int waits = Hub.UploadRoom.Waits - before;
            await dec.PrefillAsync(new[] { 5, 9, 1, 30, 7 }); return (await dec.ReadLogitsAsync(), waits);
        }
        try
        {
            var other = await Load(false, 4096); var off = await Load(true, 0); var few = await Load(true, 1L << 30);
            Hub.UploadRoom.Piece = 1024; Hub.UploadRoom.Highest = 0; var many = await Load(true, 4096); long highest = Hub.UploadRoom.Highest;
            if (other.Waits != 0 || off.Waits != 0) throw new Exception($"waited {other.Waits} times outside of WebKit, {off.Waits} times switched off");
            if (few.Waits != 2) throw new Exception($"{few.Waits} waits with much room, expected the 2 around the regrouping"); if (many.Waits < few.Waits + 3) throw new Exception($"only {many.Waits} waits with room for 4 KB");
            // within a matrix too: the largest one is many times the room
            if (highest < 4096 || highest >= 4096 + 1024) throw new Exception($"{highest} bytes on their way at a time, with room for 4,096 and pieces of 1,024");
            for (int i = 0; i < other.Scores.Length; i++) if (BitConverter.SingleToInt32Bits(other.Scores[i]) != BitConverter.SingleToInt32Bits(many.Scores[i])) throw new Exception($"score {i}: {many.Scores[i]:R} behind waits, {other.Scores[i]:R} without");
        }
        finally { DeviceRoom.WebKit = webKit; Hub.UploadRoom.Most = most; Hub.UploadRoom.Piece = piece; }
    });

    /// <summary>
    /// WebGPU: a recorded step that launches only the chunks of keys in use (<see cref="GgufBatchDecoder.LiveChunks"/>) against one that launches all, and against steps that are not recorded: the same bits at every step, for one sequence and for
    /// three, while the text grows over the ends of chunks, and for a short prompt behind a long one, whose results still lie in the scratch.
    /// </summary>
    [TestMethod(Timeout = 240000)]
    public async Task<string> GgufBatchDecoder_LiveChunks_SameBits() => await RunTestWithResult(async accelerator =>
    {
        if (accelerator.AcceleratorType != AcceleratorType.WebGPU) throw new UnsupportedTestException("plans of WebGPU");
        var http = GetHttpClient() ?? throw new UnsupportedTestException("HttpClient not available"); var file = await http.GetByteArrayAsync("test-train/tiny-llama-f16.gguf"); bool half = GgufBatchDecoder.HalfKvCache, live = GgufBatchDecoder.LiveChunks; var notes = new List<string>();
        try
        {
            foreach (bool fp16 in new[] { true, false })
            {
                GgufBatchDecoder.HalfKvCache = fp16; using var dec = await GgufBatchDecoder.CreateAsync(accelerator, new MemoryStream(file), 256, 3);
                async Task<(List<float[]> Scores, HashSet<int> Live)> Run(int length, int rows, int steps)
                {
                    var scores = new List<float[]>(); var seen = new HashSet<int>(); await dec.PrefillAsync(Enumerable.Range(0, length).Select(i => (i * 7 + 5) % 32).ToArray()); if (rows > 1) dec.Fork(rows);
                    for (int s = 0; s < steps; s++) { await dec.StepAsync(Enumerable.Range(0, rows).Select(r => (s * 5 + 9 + 4 * r) % 32).ToArray()); scores.Add(await dec.ReadLogitsAsync()); seen.Add(dec.LastLiveChunks.Live); }
                    return (scores, seen);
                }
                foreach (var (length, rows, steps) in new[] { (180, 1, 70), (20, 1, 120), (110, 3, 40), (12, 3, 60) })
                {
                    dec.CaptureWebGPU = false; var want = await Run(length, rows, steps); dec.CaptureWebGPU = true;
                    GgufBatchDecoder.LiveChunks = false; var all = await Run(length, rows, steps); if (all.Live.Count != 1) throw new Exception("the number of chunks changed though it is off");
                    GgufBatchDecoder.LiveChunks = true; int replays = dec.CaptureStats.Replays; var got = await Run(length, rows, steps); if (dec.CaptureStats.Replays - replays < steps - 1) throw new Exception("the steps were not replayed");
                    var (last, chunks) = dec.LastLiveChunks; int keys = 256 / chunks, need = (length + steps - 1) / keys + 1; bool grows = length / keys + 1 < need;      // chunks of 128 keys (no subgroups: Chrome's software chip): 180 + 70 tokens begin and end in the second
                    if (grows && got.Live.Count < 2 || last < need || last > need + 1) throw new Exception($"{length} + {steps} tokens: {string.Join(", ", got.Live)} of {chunks} chunks were launched, {need} are needed at the end");
                    for (int s = 0; s < steps; s++) for (int i = 0; i < want.Scores[s].Length; i++)
                        if (BitConverter.SingleToInt32Bits(want.Scores[s][i]) != BitConverter.SingleToInt32Bits(got.Scores[s][i]) || BitConverter.SingleToInt32Bits(all.Scores[s][i]) != BitConverter.SingleToInt32Bits(got.Scores[s][i]))
                            throw new Exception($"{(fp16 ? "fp16" : "fp32")}, {length} tokens, {rows} sequences, step {s}, score {i}: {got.Scores[s][i]:R}, with all chunks {all.Scores[s][i]:R}, not recorded {want.Scores[s][i]:R}");
                    notes.Add($"{(fp16 ? "fp16" : "fp32")} {length}+{steps} x {rows}, {dec.LastDecodeAttentionKernel}: {got.Live.Min()} to {got.Live.Max()} of {chunks} chunks");
                }
            }
        }
        finally { GgufBatchDecoder.HalfKvCache = half; GgufBatchDecoder.LiveChunks = live; }
        return string.Join("; ", notes);
    });

    /// <summary>
    /// The attention of a batch's step in chunks of keys, a kernel for every head (models whose heads share no keys) and one for the heads that share them, against scores, softmax and sum as three plain kernels: one chunk, over the end of the first
    /// and in the third, for one sequence and for three. From 2026-12-30 to 12-31 the first kernel put its chunks where the merge did not look, and only a test with a large model had more than one chunk there.
    /// </summary>
    [TestMethod(Timeout = 240000)]
    public async Task<string> GgufBatchDecoder_ChunksOfKeys_MatchPlainAttention() => await RunTestWithResult(async accelerator =>
    {
        var http = GetHttpClient() ?? throw new UnsupportedTestException("HttpClient not available"); var file = await http.GetByteArrayAsync("test-train/tiny-llama-f16.gguf"); bool half = GgufBatchDecoder.HalfKvCache; var notes = new List<string>();
        try
        {
            GgufBatchDecoder.HalfKvCache = false; using var dec = await GgufBatchDecoder.CreateAsync(accelerator, new MemoryStream(file), 640, 3); if (!dec.FusedAttention) throw new UnsupportedTestException("no attention in chunks on this accelerator");
            dec.StepKeys = false;
            async Task<List<float[]>> Run(int length, int rows, int other = 0)
            {
                var scores = new List<float[]>(); await dec.PrefillAsync(Enumerable.Range(0, length).Select(i => (i * 7 + 5 + (i == length / 2 ? other : 0)) % 32).ToArray()); if (rows > 1) dec.Fork(rows);
                for (int s = 0; s < 4; s++) { await dec.StepAsync(Enumerable.Range(0, rows).Select(r => (s * 5 + 9 + 4 * r) % 32).ToArray()); scores.Add(await dec.ReadLogitsAsync()); }
                return scores;
            }
            foreach (var (length, rows) in new[] { (40, 1), (40, 3), (254, 1), (254, 3), (530, 1), (530, 3) })
            {
                dec.FusedAttention = false; var want = await Run(length, rows); var changed = await Run(length, rows, 9); dec.FusedAttention = true;
                double Off(List<float[]> a) => Enumerable.Range(0, want.Count).Max(s => { double top = want[s].Max(v => Math.Abs((double)v)); if (!(top > 1e-6)) throw new Exception("only zeros"); return a[s].Zip(want[s], (x, y) => float.IsFinite(x) ? Math.Abs(x - (double)y) : double.PositiveInfinity).Max() / top; });
                double seen = Off(changed);
                foreach (bool shared in new[] { false, true })
                {
                    dec.GqaAttention = shared; double off = Off(await Run(length, rows)); string ran = dec.LastDecodeAttentionKernel ?? ""; if (ran.StartsWith("gqa") != shared) throw new Exception($"ran {ran}");
                    if (!(off < 1e-4)) throw new Exception($"{ran}, {length} tokens, {rows} sequences: off by {off:E1}; another token in the prompt moves the scores by {seen:E1}"); notes.Add($"{ran} {length} x {rows}: {off:E1} of {seen:E1}");
                }
            }
        }
        finally { GgufBatchDecoder.HalfKvCache = half; }
        return string.Join("; ", notes);
    });

    // fp32 values as Q8_0: blocks of 32 with a scale in fp16
    private static byte[] Q8Blocks(byte[] floats)
    {
        var x = System.Runtime.InteropServices.MemoryMarshal.Cast<byte, float>(floats); var blocks = new byte[x.Length / 32 * 34];
        for (int b = 0; b < x.Length / 32; b++)
        {
            var one = x.Slice(b * 32, 32); float top = 0f; foreach (float v in one) top = Math.Max(top, Math.Abs(v)); float step = top / 127f;
            BitConverter.TryWriteBytes(blocks.AsSpan(b * 34), (System.Half)step); for (int i = 0; i < 32; i++) blocks[b * 34 + 2 + i] = step > 0f ? (byte)(sbyte)MathF.Round(one[i] / step) : (byte)0;
        }
        return blocks;
    }

    /// <summary>The norms of the q and k heads in the launch that turns and stores them (<see cref="GgufBatchDecoder.JoinNorms"/>): every score of every step has the bits it has with two launches. The reference model of qwen3, whose norms are no ones, in both store types.</summary>
    [TestMethod(Timeout = 120000)]
    public async Task GgufBatchDecoder_JoinNorms_SameBits() => await RunTest(async accelerator =>
    {
        if (accelerator.AcceleratorType is not (AcceleratorType.Cuda or AcceleratorType.WebGPU)) throw new UnsupportedTestException("these launches are CUDA's and WebGPU's");
        var http = GetHttpClient() ?? throw new UnsupportedTestException("HttpClient not available"); using var doc = System.Text.Json.JsonDocument.Parse(await http.GetStringAsync("test-models/gguf-kinds.json")); int ran = 0; bool half = GgufBatchDecoder.HalfKvCache;
        try
        {
            foreach (var c in doc.RootElement.GetProperty("cases").EnumerateArray())
            {
                var file = KindModel(c, InF16); var header = GGUFParser.Parse(file); if (header.Architecture != "qwen3" || !GgufBatchDecoder.Supports(header, out _)) continue;
                // v in a type of its own, as in Q4_K_M files: its product is then a launch of its own, and the kernel reads it elsewhere
                var other = KindModel(c, all => InF16(all).Zip(all, (half, whole) => whole.Name.EndsWith("attn_v.weight") ? (whole.Name, whole.Ne, GGMLType.Q8_0, Q8Blocks(whole.Data)) : half).ToList());
                foreach (var (fp16, apartV) in new[] { (true, false), (false, false), (true, true) })
                {
                    GgufBatchDecoder.HalfKvCache = fp16; using var dec = await GgufBatchDecoder.CreateAsync(accelerator, new MemoryStream(apartV ? other : file), maxSeq: 64, maxBatch: 1);
                    async Task<float[]> Run(bool join) { dec.JoinNorms = join; long before = dec.JoinedNorms; var all = new List<float>(); await dec.PrefillAsync(new[] { 5, 9, 2, 31, 17 }); for (int s = 0; s < 40; s++) { await dec.StepAsync(new[] { (s * 5 + 9) % 32 }); all.AddRange(await dec.ReadLogitsAsync()); } if (dec.JoinedNorms > before != join) throw new Exception($"{join}: ran {dec.JoinedNorms - before} times"); return all.ToArray(); }
                    var apart = await Run(false); var joined = await Run(true); if (apart.Distinct().Count() < 100) throw new Exception("scores that say nothing");
                    for (int i = 0; i < apart.Length; i++) if (BitConverter.SingleToInt32Bits(apart[i]) != BitConverter.SingleToInt32Bits(joined[i])) throw new Exception($"{(fp16 ? "fp16" : "fp32")}{(apartV ? ", v by itself" : "")}, score {i}: {joined[i]:R}, in two launches {apart[i]:R}"); ran++;
                }
            }
        }
        finally { GgufBatchDecoder.HalfKvCache = half; }
        if (ran < 3) throw new Exception("no qwen3 among the reference models");
    });

    /// <summary>
    /// The same for a prompt's rows and for several sequences a step (<see cref="GgufBatchDecoder.JoinedPosts"/>): the norms of the heads, their rotation and the store in one launch have the bits of two. Heads of 64 and 128, turned by halves (Qwen) and by neighbours (Llama), with norms and
    /// without, fewer heads of keys than of queries, values with a product of their own, both store types, prompts from 2 to 90 tokens, also behind others.
    /// </summary>
    [TestMethod(Timeout = 120000)]
    public async Task<string> GgufBatchDecoder_JoinNorms_Prompts_SameBits() => await RunTestWithResult(async accelerator =>
    {
        if (accelerator.AcceleratorType != AcceleratorType.Cuda) throw new UnsupportedTestException("this launch is CUDA's"); bool half = GgufBatchDecoder.HalfKvCache; int scores = 0, models = 0;
        try
        {
            foreach (var (arch, embd, kv, norms, values) in new (string, int, int, bool, GGMLType?)[] { ("qwen3", 512, 2, true, null), ("qwen3", 512, 4, true, GGMLType.Q6_K), ("qwen3", 256, 2, true, null), ("llama", 512, 2, false, GGMLType.Q6_K), ("llama", 512, 4, false, null), ("llama", 256, 2, false, null) })
                foreach (bool fp16 in new[] { true, false })
                {
                    GgufBatchDecoder.HalfKvCache = fp16; var file = WithVocabulary(BuildTinyQuantizedLlamaGGUF(embd, 32, 512, 256, new Random(embd + kv), arch, table: GGMLType.Q6_K, kvHeads: kv, headNorms: norms, values: values)); using var dec = await GgufBatchDecoder.CreateAsync(accelerator, new MemoryStream(file), maxSeq: 128, maxBatch: 3);
                    async Task<float[]> Run(bool join)
                    {
                        dec.JoinNorms = join; long before = dec.JoinedPosts; var all = new List<float>(); var rng = new Random(5);
                        foreach (int tokens in new[] { 2, 7, 33, 90 })
                        {
                            await dec.PrefillAsync(Enumerable.Range(0, tokens).Select(_ => 3 + rng.Next(29)).ToArray()); all.AddRange(await dec.ReadLogitsAsync());
                            dec.Fork(3); for (int s = 0; s < 6; s++) { await dec.StepAsync(Enumerable.Range(0, 3).Select(q => 3 + rng.Next(29)).ToArray()); all.AddRange(await dec.ReadLogitsAsync()); }
                        }
                        if (dec.JoinedPosts > before != join) throw new Exception($"{arch} {embd}, {join}: ran {dec.JoinedPosts - before} times"); return all.ToArray();
                    }
                    var apart = await Run(false); var joined = await Run(true); if (apart.Length != joined.Length || apart.Distinct().Count() < 500 || apart.Any(v => !float.IsFinite(v))) throw new Exception("scores that say nothing"); models++; scores += apart.Length;
                    for (int i = 0; i < apart.Length; i++) if (BitConverter.SingleToInt32Bits(apart[i]) != BitConverter.SingleToInt32Bits(joined[i])) throw new Exception($"{arch}, {embd} values, {kv} heads of keys, {(fp16 ? "fp16" : "fp32")}, score {i} of {apart.Length}: {joined[i]:R}, in two launches {apart[i]:R}");
                }
        }
        finally { GgufBatchDecoder.HalfKvCache = half; }
        return $"{scores} scores of {models} models, the same bits";
    });

    /// <summary>
    /// Steps that take their token from the device have the scores of steps that are given the same token by the host, bit for bit: a recorded step of the first kind leaves the position of the next one on the device (three numbers), the host writes nothing between them. And a draw taken
    /// once more from the scores of the same step gives the same token, though the position has gone on.
    /// </summary>
    [TestMethod(Timeout = 120000)]
    public async Task GgufBatchDecoder_DrawnSteps_SameScores() => await RunTest(async accelerator =>
    {
        if (accelerator.AcceleratorType is not (AcceleratorType.Cuda or AcceleratorType.WebGPU or AcceleratorType.OpenCL)) throw new UnsupportedTestException("the device draws on CUDA, OpenCL and WebGPU");
        using var dec = await GgufBatchDecoder.CreateAsync(accelerator, new MemoryStream(Con_BatchModel()), maxSeq: 128, maxBatch: 1); var prompt = new[] { 5, 9, 2, 31, 17 }; var said = new List<int>(); var scores = new List<float[]>(); int replays = dec.CaptureStats.Replays;
        await dec.PrefillAsync(prompt); var first = await dec.ReadLogitsAsync(); float T = (first.Max() - first.Min()) / 2f;      // so that many tokens have a chance
        await dec.PrefillAsync(prompt, T); dec.Draw(1f, 11);
        for (int step = 0; step < 60; step++)
        {
            int once = (await dec.ReadDrawnAsync())[0], again = once; if (step % 4 == 2) { dec.Draw(1f, 11); again = (await dec.ReadDrawnAsync())[0]; } if (once != again) throw new Exception($"step {step}: drew {once}, and from the same scores {again}");
            said.Add(once); await dec.StepDrawnAsync(new[] { 0 }, T); if (step % 3 != 0) scores.Add(await dec.ReadLogitsAsync()); else scores.Add([]);      // now and then nothing is read between two steps
        }
        if (said.Distinct().Count() < 8) throw new Exception($"only {said.Distinct().Count()} different tokens, this tests nothing"); if (accelerator.AcceleratorType == AcceleratorType.Cuda && dec.CaptureStats.Replays - replays < 50) throw new Exception("no recorded steps ran");
        await dec.PrefillAsync(prompt, T);
        for (int step = 0; step < said.Count; step++)
        {
            await dec.StepAsync(new[] { said[step] }, T); var want = await dec.ReadLogitsAsync(); var got = scores[step];
            for (int i = 0; i < got.Length; i++) if (BitConverter.SingleToInt32Bits(got[i]) != BitConverter.SingleToInt32Bits(want[i])) throw new Exception($"step {step}, score {i}: {got[i]:R}, with the token from the host {want[i]:R}");
        }
    });

    /// <summary>
    /// A recorded step in which a second stream reads a part of the next matrix ahead has the scores of one without, bit for bit: that stream only loads, and the step waits for it at its end. Small matrices and prompts are left alone.
    /// </summary>
    [TestMethod(Timeout = 120000)]
    public async Task GgufBatchDecoder_FetchAhead_SameScores() => await RunTest(async accelerator =>
    {
        if (accelerator.AcceleratorType != AcceleratorType.Cuda) throw new UnsupportedTestException("recorded steps with a second stream are CUDA's");
        long from = GgufBatchDecoder.FetchFrom; var want = new List<float[]>(); long launches = 0;
        try
        {
            foreach (var (ahead, least) in new[] { (false, 1024L), (true, 1024L), (true, 1L << 40) })
            {
                GgufBatchDecoder.FetchFrom = least; using var dec = await GgufBatchDecoder.CreateAsync(accelerator, new MemoryStream(Con_BatchModel()), maxSeq: 128, maxBatch: 1); dec.FetchAhead = ahead; var got = new List<float[]>();
                await dec.PrefillAsync(new[] { 5, 9, 2, 31, 17 }); if (dec.FetchLaunches != 0) throw new Exception("a prompt fetched ahead");
                for (int s = 0; s < 40; s++) { await dec.StepAsync(new[] { (s * 7 + 3) % 32 }); got.Add(await dec.ReadLogitsAsync()); }
                string what = $"ahead {ahead}, from {least} bytes"; if (dec.LastCudaCaptureRefusal is { } refusal) throw new Exception($"{what}: {refusal}"); if (dec.CaptureStats.Replays < 30) throw new Exception($"{what}: {dec.CaptureStats.Replays} recorded steps ran");
                if (dec.FetchLaunches > 0 != (ahead && least == 1024)) throw new Exception($"{what}: {dec.FetchLaunches} launches"); launches += dec.FetchLaunches;
                if (!ahead) { want = got; if (want.SelectMany(x => x).Distinct().Count() < 500) throw new Exception("scores that say nothing"); continue; }
                for (int s = 0; s < got.Count; s++) for (int i = 0; i < got[s].Length; i++) if (BitConverter.SingleToInt32Bits(got[s][i]) != BitConverter.SingleToInt32Bits(want[s][i])) throw new Exception($"{what}, step {s}, score {i}: {got[s][i]:R}, without {want[s][i]:R}");
            }
        }
        finally { GgufBatchDecoder.FetchFrom = from; }
        return $"{launches} launches recorded, 40 steps with the same bits";
    });
}
