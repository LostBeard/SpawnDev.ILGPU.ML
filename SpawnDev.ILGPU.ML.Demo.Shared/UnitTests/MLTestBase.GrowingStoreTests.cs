using ILGPU.Runtime;
using ILGPU.Runtime.Cuda;
using SpawnDev.ILGPU.ML.GGUF;
using SpawnDev.ILGPU.ML.Kernels;
using SpawnDev.ILGPU.ML.Pipelines;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.ML.Demo.Shared.UnitTests;

public abstract partial class MLTestBase
{
    /// <summary>
    /// A K/V store that takes its memory as the chat grows gives the bits of an ordinary one: a prompt that ends one token before the memory does, single tokens over that edge, another prompt, a recorded step and its replays, also after the store has
    /// grown under it. Without spare rows (RowsBehind = 0), so that a kernel that reads one row too far meets an address without memory and ends the accelerator. Every attention kernel, fp16 and fp32.
    /// </summary>
    [TestMethod(Timeout = 300000)]
    public async Task<string> GrowingStore_SameBits() => await RunTestWithResult(async accelerator =>
    {
        if (accelerator.AcceleratorType != AcceleratorType.Cuda || !accelerator.SupportsGrowingBuffers()) throw new UnsupportedTestException("stores grow on CUDA");
        const int vocab = 32, edge = 4096, max = 4 * edge; int spare = GGUFDecodeKVCache.RowsBehind, runs = 0; var notes = new HashSet<string>();
        try
        {
            GGUFDecodeKVCache.RowsBehind = 0;
            foreach (var precision in new[] { KVCachePrecision.F16, KVCachePrecision.F32 })
            {
                var bytes = BuildTinyQuantizedLlamaGGUF(1024, vocab, 1024, max, new Random(5)); var header = GGUFParser.Parse(bytes); var (heads, widths) = GGUFGraphBuilder.GetKvCacheGeometry(header);
                int row = heads[0] * widths[0] * (precision == KVCachePrecision.F32 ? 4 : 2); if ((long)edge * row % GGUFDecodeKVCache.GrowsBy != 0) throw new Exception($"{row} bytes a row: the test's model no longer fits it");
                var rng = new Random(3); var text = Enumerable.Range(0, max).Select(_ => (float)rng.Next(1, vocab)).ToArray();
                async Task<List<float[]>> Run(bool grows, string what)
                {
                    using var session = InferenceSession.CreateFromGGUF(accelerator, bytes); session.Parts = null; using var kv = GGUFDecodeKVCache.ForModel(accelerator, header, max, precision, grows ? edge : 0); session.EnableGGUFDecode(kv); var got = new List<float[]>(); int at = 0;
                    void There(int tokens) { if (kv.MappedTokens != (grows ? tokens : max)) throw new Exception($"{what}: memory for {kv.MappedTokens} tokens at {at}, {tokens} expected"); }
                    async Task Read(int n) { var l = await Qwen4DecodeStep(accelerator, session, text[at..(at + n)], vocab); got.Add(l[^vocab..]); at += n; }
                    if (kv.Grows != grows) throw new Exception($"{what}: grows {kv.Grows}"); There(edge); long least = kv.DeviceBytes;
                    await Read(edge - 1); There(edge); await Read(1); There(edge); if (grows && kv.BytesToGrow(edge) != 0) throw new Exception("wants more for what is there");
                    long asks = kv.BytesToGrow(2 * edge); await Read(1); There(2 * edge); if (grows && (asks == 0 || kv.DeviceBytes - least != asks)) throw new Exception($"{what}: said {asks} bytes, took {kv.DeviceBytes - least}"); await Read(1); await Read(300);
                    using var argmax = new GpuArgMax(accelerator); int keys = Math.Min(max, grows ? Math.Min(2 * (at + 1), at + 1 + 8192) : 2 * (at + 1)); var plan = await CudaDecodeCapture.TryCaptureAsync(session, text[at], argmax) ?? throw new Exception($"{what}: not recorded: {CudaDecodeCapture.LastRefusal}");
                    try
                    {
                        There((keys + edge - 1) / edge * edge); at++; for (int i = 0; i < 4; i++, at++) got.Add(await plan.PatchAndReadLogitsAsync((int)text[at], at));
                        kv.Grow(max); There(max); if (grows && kv.BytesToGrow(max) != 0) throw new Exception("full, and wants more"); for (int i = 0; i < 4; i++, at++) got.Add(await plan.PatchAndReadLogitsAsync((int)text[at], at));
                    }
                    finally { plan.Dispose(); }
                    // a new chat in the store after it gave its memory back
                    long before = kv.DeviceBytes, given = kv.Shrink(0); if (grows ? given <= 0 || before - kv.DeviceBytes != given : given != 0) throw new Exception($"{what}: gave {given} of {before}, holds {kv.DeviceBytes}"); session.EnableGGUFDecode(kv); at = 0; await Read(edge + 5); await Read(1); There(2 * edge); if (kv.GrownUnasked != 0) throw new Exception($"{what}: {kv.GrownUnasked} writes took memory nobody asked for");
                    session.DisableGGUFDecode(); runs++; return got;
                }
                await OnEachAttentionKernel(async kernels =>
                {
                    string what = $"{precision}, {kernels}"; var want = await Run(false, what); var got = await Run(true, what); notes.Add($"{precision}"); if (want.SelectMany(x => x).Distinct().Count() < 100) throw new Exception($"{what}: scores that say nothing");
                    for (int s = 0; s < want.Count; s++) for (int i = 0; i < want[s].Length; i++) if (BitConverter.SingleToInt32Bits(want[s][i]) != BitConverter.SingleToInt32Bits(got[s][i])) throw new Exception($"{what}, answer {s}, token {i}: {got[s][i]:R}, {want[s][i]:R} from an ordinary store");
                });
            }
        }
        finally { GGUFDecodeKVCache.RowsBehind = spare; }
        return $"{runs} runs, edge at {edge}, {string.Join(", ", notes)}";
    });

    /// <summary>Rows from a file go into a store that has to grow for them, and come out again; where nothing can grow the store is an ordinary one.</summary>
    [TestMethod(Timeout = 120000)]
    public async Task GrowingStore_TakesRowsFromAFile() => await RunTest(async accelerator =>
    {
        bool can = accelerator.AcceleratorType == AcceleratorType.Cuda && accelerator.SupportsGrowingBuffers(); using var kv = new GGUFDecodeKVCache(accelerator, new[] { 2, 0, 2 }, new[] { 256, 0, 256 }, 6000, KVCachePrecision.F16, firstTokens: 2048);
        if (kv.Grows != can) throw new Exception($"grows {kv.Grows}, expected {can}"); if (!can && (kv.MappedTokens != 6000 || kv.BytesToGrow(6000) != 0 || kv.Shrink(0) != 0)) throw new Exception("an ordinary store that says it has something to grow");
        IPrefixRows rows = kv; int bytes = rows.RowBytes[0]; if (rows.RowBytes.Length != 4 || bytes != 1024) throw new Exception("another layout"); var from = new byte[bytes * 3]; new Random(1).NextBytes(from); int at = 3000;
        for (int a = 0; a < 4; a++) { if (a == 0 && can && kv.MappedTokens != 2048 - GGUFDecodeKVCache.RowsBehind) throw new Exception($"{kv.MappedTokens} tokens at the beginning"); rows.Write(a, at, from); var back = new byte[from.Length]; await rows.ReadAsync(a, at, back); if (!back.AsSpan().SequenceEqual(from)) throw new Exception($"array {a}: other bytes"); }
        if (kv.GrownUnasked != (can ? 1 : 0)) throw new Exception($"{kv.GrownUnasked} writes that took memory"); if (can && (kv.MappedTokens < at + 3 || kv.MappedTokens >= 6000)) throw new Exception($"memory for {kv.MappedTokens} tokens");
        bool refused = false; try { kv.Grow(6001); } catch (ArgumentOutOfRangeException) { refused = true; } if (!refused) throw new Exception("grew past its length");
    });

    /// <summary>
    /// A long prompt is read in larger parts with memory the experts' pool lends (GgufGenerator.BorrowForPromptAsync): the answer of the smaller parts, with and without drafts, also for a second long prompt behind a recorded answer, whose recording holds
    /// working memory. (The memory itself moves in pieces that are larger than this model: ExpertStore_AnotherSizeBetweenSteps, and GGUFGROWS for a real one.) Afterwards the pool has its size and the session its parts again, and a prompt that is given up in the middle gives everything back as well.
    /// </summary>
    [TestMethod(Timeout = 300000)]
    public async Task<string> GrowingStore_LendsToALongPrompt() => await RunTestWithResult(async accelerator =>
    {
        RequireAtomicsAndScatter(accelerator); using var _simt = PinSimtGemm();
        var http = GetHttpClient() ?? throw new UnsupportedTestException("HttpClient not available"); var bytes = await http.GetByteArrayAsync("test-models/qwen4exp-tiny-mtp.gguf"); int part = ExpertStore.LongPart; var notes = new List<string>();
        try
        {
            foreach (bool drafts in accelerator.AcceleratorType == AcceleratorType.CPU ? new[] { true } : new[] { false, true })
            {
                long pool = 0; var answers = new List<string>();
                foreach (int large in new[] { 0, 48 })
                {
                    ExpertStore.LongPart = large; var rnd = new Random(7); int[] Ids(int n) => Enumerable.Range(0, n).Select(_ => rnd.Next(4, 512)).ToArray();
                    using var g = await GgufGenerator.CreateAsync(accelerator, new MemoryStream(bytes), 256, ownsStream: true, drafts: drafts, expertCacheBytes: 1 << 16); g.PromptNeeds = 0; var store = g.Session.Experts ?? throw new Exception("no store of experts");
                    if (store.HoldsAll) throw new Exception($"{store.Slots} experts on the device: nothing to lend"); g.Session.PromptChunk = 12; pool = store.DeviceBytes;
                    async Task<GenerationResult> Ask(int[] p, CancellationToken ct = default) => await g.GenerateAsync(p, new SpawnDev.ILGPU.ML.Preprocessing.GenerationConfig { MaxNewTokens = 12, IgnoreEos = true }, ct: ct);
                    void Back(string when) { if (store.DeviceBytes != pool || g.Session.PromptChunk != 12 || g.Session.PromptPartsTogether != null) throw new Exception($"{when}: pool {store.DeviceBytes} of {pool}, parts of {g.Session.PromptChunk}, together {g.Session.PromptPartsTogether}"); }
                    var first = Ids(60); var a = await Ask(first); Back("the first prompt"); var longer = first.Concat(a.GeneratedTokenIds).Concat(Ids(70)).ToArray(); var b = await Ask(longer); Back("the second"); var c = await Ask(longer.Concat(b.GeneratedTokenIds).Concat(Ids(5)).ToArray()); Back("a short one");
                    if (g.PromptLoans != (large == 0 ? 0 : 2)) throw new Exception($"{g.PromptLoans} loans with parts of {large}");
                    using (var stop = new CancellationTokenSource()) { g.Session.BeforePromptNode = (_, node) => { if (node == 3) stop.Cancel(); }; var d = await Ask(Ids(80), stop.Token); g.Session.BeforePromptNode = null; if (d.Stop != StopReason.Cancelled) throw new Exception($"not cancelled: {d.Stop}"); Back("a prompt given up"); }
                    var e = await Ask(first); Back("behind it"); if (!e.GeneratedTokenIds.SequenceEqual(a.GeneratedTokenIds)) throw new Exception("another answer behind a prompt that was given up");
                    answers.Add(string.Join(" ", a.GeneratedTokenIds.Concat(b.GeneratedTokenIds).Concat(c.GeneratedTokenIds)));
                }
                if (answers[0] != answers[1]) throw new Exception($"drafts {drafts}: {answers[1]}, in small parts {answers[0]}"); notes.Add($"drafts {drafts}: the same {answers[0].Split(' ').Length} tokens, pool {pool >> 10} KB");
            }
        }
        finally { ExpertStore.LongPart = part; }
        return string.Join("; ", notes);
    });
}
