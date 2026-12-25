using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.Kernels;
using SpawnDev.ILGPU.ML.Operators;
using SpawnDev.ILGPU.ML.Tensors;
using SpawnDev.ILGPU.ML.Trellis2;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.ML.Demo.Shared.UnitTests;

public abstract partial class MLTestBase
{
    /// <summary>
    /// Every head's largest |value| from one launch (<see cref="MmaAttentionWidths.MaxAbsHeads"/>): one value above the rest is planted in each head, at the first, the last and random places, for fewer values than a warp
    /// has lanes, fewer and more than a head has threads, a stride with an offset, and with a mean taken off. CUDA.
    /// </summary>
    [TestMethod]
    public async Task Attn_MaxAbsHeads_FindsEveryHeadsLargest() => await RunTest(async accelerator =>
    {
        if (!CudaCaps.TuringTensorCores(accelerator)) throw new UnsupportedTestException("CUDA sm_75+ tensor cores");
        var kernel = accelerator.LoadStreamKernel<ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<uint, Stride1D.Dense>, int, int, int, int, int, int, int, int>(MmaAttentionWidths.MaxAbsHeads);
        var rnd = new Random(3); var wrong = new List<string>();
        foreach (var (H, D, rows, gap, off) in new[] { (1, 8, 1, 0, 0), (3, 40, 1, 0, 0), (16, 72, 7, 0, 0), (16, 72, 700, 0, 0), (5, 64, 900, 24, 10), (32, 64, 1000, 64, 0) })
            foreach (int place in new[] { 0, 1, 2 })
                foreach (bool centre in new[] { false, true })
                {
                    int stride = H * D + gap; var data = new float[off + rows * stride]; var mean = new float[H * D]; var want = new float[H];
                    for (int i = 0; i < data.Length; i++) data[i] = 1e6f;      // outside the heads' values: must not be read
                    for (int c = 0; c < mean.Length; c++) mean[c] = (float)(rnd.NextDouble() * 8 - 4);
                    for (int r = 0; r < rows; r++) for (int c = 0; c < H * D; c++) data[off + r * stride + c] = (float)(rnd.NextDouble() * 2 - 1) + (centre ? mean[c] : 0f);
                    for (int h = 0; h < H; h++)
                    {
                        int r = place == 0 ? 0 : place == 1 ? rows - 1 : rnd.Next(rows), c = h * D + (place == 0 ? 0 : place == 1 ? D - 1 : rnd.Next(D));
                        float v = (h % 2 == 0 ? 1 : -1) * (3f + h); data[off + r * stride + c] = v + (centre ? mean[c] : 0f); want[h] = Math.Abs(data[off + r * stride + c] - (centre ? mean[c] : 0f));
                    }
                    using var src = accelerator.Allocate1D(data); using var means = accelerator.Allocate1D(mean); using var max = accelerator.Allocate1D<uint>(3 * H); max.MemSetToZero();
                    int perHead = MmaAttentionWidths.MaxAbsThreadsPerHead(H, (long)rows * D);
                    for (int part = 1; part < 3; part++) kernel(new KernelConfig((H * perHead + 255) / 256, 256), src.View, means.View, max.View, part, rows, stride, off, H, D, perHead, centre ? 1 : 0);
                    await accelerator.SynchronizeAsync(); var got = await max.CopyToHostAsync<uint>();
                    for (int h = 0; h < H; h++)
                        if (got[3 * h] != 0 || got[3 * h + 1] != BitConverter.SingleToUInt32Bits(want[h]) || got[3 * h + 2] != got[3 * h + 1])
                            wrong.Add($"{H} heads of {D}, {rows} rows, place {place}, mean {centre}, head {h}: {BitConverter.UInt32BitsToSingle(got[3 * h + 1])}, wanted {want[h]}");
                }
        if (wrong.Count > 0) throw new Exception($"{wrong.Count} wrong: " + string.Join("; ", wrong.Take(6)));
    });

    /// <summary>
    /// The tensor-core width kernels over seq-major q, k and v in buffers of their own (<see cref="DiTKernels.TryAttentionSeqMajor"/>), through the FusedAttention operator as a vision tower runs it: the bits of the head-major
    /// route, which Attn_WidthTensorCores_MatchFloat64 holds against float64, also cut into launches of one query tile, at a scale of its own, and on the Turing kernels. The phases show that the operator took the route. CUDA.
    /// </summary>
    [TestMethod]
    public async Task Attn_WidthTensorCores_SeqMajorHasTheHeadMajorBits() => await RunTest(async accelerator =>
    {
        if (!CudaCaps.TuringTensorCores(accelerator)) throw new UnsupportedTestException("CUDA sm_75+ tensor cores");
        bool turing = DiTKernels.ForceSm75WidthKernels, width64 = DiTKernels.TensorCoreWidth64; long pairs = DiTKernels.MaxAttentionPairsPerDispatch; using var _any = Width64AtAnyLength(); var wrong = new List<string>();
        try
        {
            DiTKernels.TensorCoreWidth64 = true;
            foreach (var (H, Sq, Sk, D, scale) in new[] { (16, 300, 300, 72, 0f), (3, 260, 45, 72, 0.05f), (2, 150, 161, 64, 0f), (3, 129, 130, 40, 0f) })
                foreach (bool sm75 in CudaCaps.TensorCores(accelerator) ? new[] { false, true } : new[] { true })
                {
                    DiTKernels.ForceSm75WidthKernels = sm75; DiTKernels.MaxAttentionPairsPerDispatch = pairs;
                    var rnd = new Random(H + D + Sq);
                    float[] Fill(int seq, float common) { var a = new float[H * seq * D]; for (int i = 0; i < a.Length; i++) a[i] = (float)(rnd.NextDouble() * 3 - 1.5) + common; return a; }
                    float[] SeqMajor(float[] a, int seq) { var b = new float[a.Length]; for (int h = 0; h < H; h++) for (int s = 0; s < seq; s++) Array.Copy(a, (h * seq + s) * D, b, (s * H + h) * D, D); return b; }
                    float[] q = Fill(Sq, 0f), k = Fill(Sk, 2f), v = Fill(Sk, 0f);
                    using var qh = accelerator.Allocate1D(q); using var kh = accelerator.Allocate1D(k); using var vh = accelerator.Allocate1D(v); using var oh = accelerator.Allocate1D<float>(q.Length);
                    if (!new DiTKernels(accelerator).TryAttentionHeadMajor(qh.View, kh.View, vh.View, oh.View, H, Sq, Sk, D, scale)) throw new Exception($"width {D}: the head-major route declined");
                    var want = SeqMajor(await oh.CopyToHostAsync<float>(), Sq);
                    using var qs = accelerator.Allocate1D(SeqMajor(q, Sq)); using var ks = accelerator.Allocate1D(SeqMajor(k, Sk)); using var vs = accelerator.Allocate1D(SeqMajor(v, Sk)); using var os = accelerator.Allocate1D<float>(q.Length);
                    foreach (bool slices in new[] { false, true })
                    {
                        if (slices) DiTKernels.MaxAttentionPairsPerDispatch = 1;
                        os.MemSetToZero(); using var registry = new OperatorRegistry(accelerator); using var pool = new BufferPool(accelerator); DiTKernels.PhaseMs = new Dictionary<string, double>();
                        registry.Resolve("FusedAttention").Execute(new OnnxOpContext
                        {
                            Inputs = new[] { new Tensor(qs.View, new[] { 1, Sq, H, D }), new Tensor(ks.View, new[] { 1, Sk, H, D }), new Tensor(vs.View, new[] { 1, Sk, H, D }) },
                            Outputs = new[] { new Tensor(os.View, new[] { 1, Sq, H, D }) }, Pool = pool, InputNames = new[] { "q", "k", "v" },
                            Attributes = new Dictionary<string, object> { ["n_heads"] = (long)H, ["n_kv_heads"] = (long)H, ["head_dim"] = (long)D, ["causal"] = 0L, ["scale"] = (double)scale, ["seq_major_q"] = 1L, ["seq_major_kv"] = 1L, ["seq_major_out"] = 1L },
                        });
                        bool taken = DiTKernels.PhaseMs.ContainsKey("kernel"); DiTKernels.PhaseMs = null;
                        var got = await os.CopyToHostAsync<float>(); int differ = 0;
                        for (int i = 0; i < got.Length; i++) if (BitConverter.SingleToInt32Bits(got[i]) != BitConverter.SingleToInt32Bits(want[i])) differ++;
                        if (!taken || differ > 0) wrong.Add($"{H} heads of {D}, {Sq} x {Sk}, {(sm75 ? "sm_75" : "sm_80")}{(slices ? ", a tile a launch" : "")}: {(taken ? "" : "another route, ")}{differ} of {got.Length} values differ");
                    }
                }
        }
        finally { DiTKernels.ForceSm75WidthKernels = turing; DiTKernels.TensorCoreWidth64 = width64; DiTKernels.MaxAttentionPairsPerDispatch = pairs; DiTKernels.PhaseMs = null; }
        if (wrong.Count > 0) throw new Exception(string.Join("; ", wrong));
    });

    /// <summary>
    /// The split copy of k and v that the width kernels need, on a device without room for even one head's (<see cref="DiTKernels.SplitReserveBytes"/> larger than any card, <see cref="DiTKernels.SplitAlwaysBytes"/> 0): the kernels
    /// that need no copy run and give the same attention, and nothing is allocated. CUDA.
    /// </summary>
    [TestMethod]
    public async Task Attn_WidthTensorCores_WithoutRoomTheOthersRun() => await RunTest(async accelerator =>
    {
        if (!CudaCaps.TuringTensorCores(accelerator)) throw new UnsupportedTestException("CUDA sm_75+ tensor cores");
        long reserve = DiTKernels.SplitReserveBytes, always = DiTKernels.SplitAlwaysBytes; var fill = accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<float, Stride1D.Dense>, uint>(LtxAttnFillImpl);
        try
        {
            foreach (var (H, D) in new[] { (16, 72), (8, 80) })
            {
                int Sq = 64, Sk = 1500; using var q = accelerator.Allocate1D<float>(Sq * H * D); using var k = accelerator.Allocate1D<float>(Sk * H * D); using var v = accelerator.Allocate1D<float>(Sk * H * D);
                using var o = accelerator.Allocate1D<float>(Sq * H * D); fill((int)q.Length, q.View, 1); fill((int)k.Length, k.View, 2); fill((int)v.Length, v.View, 3);
                async Task<(float[] Out, bool Taken)> Run(bool room, bool seqMajor)
                {
                    DiTKernels.SplitReserveBytes = room ? 0 : long.MaxValue / 4; DiTKernels.SplitAlwaysBytes = room ? always : 0; using var registry = new OperatorRegistry(accelerator); using var pool = new BufferPool(accelerator); long major = seqMajor ? 1L : 0L; o.MemSetToZero();
                    int[] Shape(int seq) => seqMajor ? new[] { 1, seq, H, D } : new[] { 1, H, seq, D };
                    DiTKernels.PhaseMs = new Dictionary<string, double>();
                    registry.Resolve("FusedAttention").Execute(new OnnxOpContext
                    {
                        Inputs = new[] { new Tensor(q.View, Shape(Sq)), new Tensor(k.View, Shape(Sk)), new Tensor(v.View, Shape(Sk)) }, Outputs = new[] { new Tensor(o.View, Shape(Sq)) }, Pool = pool, InputNames = new[] { "q", "k", "v" },
                        Attributes = new Dictionary<string, object> { ["n_heads"] = (long)H, ["n_kv_heads"] = (long)H, ["head_dim"] = (long)D, ["causal"] = 0L, ["seq_major_q"] = major, ["seq_major_kv"] = major, ["seq_major_out"] = major },
                    });
                    bool taken = DiTKernels.PhaseMs.ContainsKey("kernel"); DiTKernels.PhaseMs = null; return (await o.CopyToHostAsync<float>(), taken);
                }
                foreach (bool seqMajor in new[] { false, true })
                {
                    var (with, taken) = await Run(true, seqMajor); var (without, takenToo) = await Run(false, seqMajor); double off = 0, all = 0;
                    for (int i = 0; i < with.Length; i++) { off += Math.Pow(with[i] - without[i], 2); all += Math.Pow(with[i], 2); }
                    if (!taken || takenToo || !(Math.Sqrt(off / all) < 1e-4)) throw new Exception($"{H} heads of {D}, {(seqMajor ? "seq" : "head")}-major: tensor cores with room {taken}, without {takenToo}, relative difference {Math.Sqrt(off / all):E1}");
                }
            }
        }
        finally { DiTKernels.SplitReserveBytes = reserve; DiTKernels.SplitAlwaysBytes = always; DiTKernels.PhaseMs = null; }
    });

    /// <summary>
    /// Room for the split k and v of only some of the heads: the width kernels take that many at a time (<see cref="DiTKernels.SplitAlwaysBytes"/>) and give the bits they give for all heads in one go, in each of the three
    /// layouts, at a scale of their own too, cut into launches of one query tile, and on the Turing kernels. The copy never grows past the room. 12-23 (Lore, RTX 2060): without this a 2048 x 2048 picture beside the
    /// full Qwen4 took 145 s on the per-query kernel. CUDA.
    /// </summary>
    [TestMethod]
    public async Task Attn_WidthTensorCores_FewHeadsAtATime_SameBits() => await RunTest(async accelerator =>
    {
        if (!CudaCaps.TuringTensorCores(accelerator)) throw new UnsupportedTestException("CUDA sm_75+ tensor cores");
        bool turing = DiTKernels.ForceSm75WidthKernels, width64 = DiTKernels.TensorCoreWidth64; long pairs = DiTKernels.MaxAttentionPairsPerDispatch, reserve = DiTKernels.SplitReserveBytes, always = DiTKernels.SplitAlwaysBytes;
        using var _any = Width64AtAnyLength(); var wrong = new List<string>(); var fill = accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<float, Stride1D.Dense>, uint>(LtxAttnFillImpl);
        try
        {
            DiTKernels.TensorCoreWidth64 = true;
            foreach (var (H, Sq, keys, D, scale, atOnce) in new[] { (16, 300, 170, 72, 0f, 6), (16, 150, 190, 72, 0.05f, 1), (5, 130, 260, 64, 0f, 2), (3, 129, 45, 40, 0f, 2) })
                foreach (string layout in new[] { "seq-major", "head-major", "packed q k v" })
                    foreach (bool sm75 in CudaCaps.TensorCores(accelerator) ? new[] { false, true } : new[] { true })
                    {
                        bool packed = layout == "packed q k v"; int row = H * D, n = Sq * row, Sk = packed ? Sq : keys;
                        using var q = accelerator.Allocate1D<float>(packed ? 3 * n : n); using var k = accelerator.Allocate1D<float>(Sk * row); using var v = accelerator.Allocate1D<float>(Sk * row); using var o = accelerator.Allocate1D<float>(n);
                        fill((int)q.Length, q.View, 1); fill((int)k.Length, k.View, 2); fill((int)v.Length, v.View, 3);
                        async Task<(float[] Out, bool Taken, long Copy)> Run(int heads, bool slices)
                        {
                            DiTKernels.ForceSm75WidthKernels = sm75; DiTKernels.MaxAttentionPairsPerDispatch = slices ? 1 : pairs; o.MemSetToZero();
                            DiTKernels.SplitReserveBytes = long.MaxValue / 4; DiTKernels.SplitAlwaysBytes = 2L * Sk * heads * D * sizeof(uint); DiTKernels.PhaseMs = new Dictionary<string, double>();
                            var kernels = new DiTKernels(accelerator);
                            bool ran = layout == "seq-major" ? kernels.TryAttentionSeqMajor(q.View, k.View, v.View, o.View, H, Sq, Sk, D, scale)
                                : layout == "head-major" ? kernels.TryAttentionHeadMajor(q.View, k.View, v.View, o.View, H, Sq, Sk, D, scale)
                                : kernels.TryAttentionTokenMajor(q.View, 3 * row, 0, q.View, 3 * row, row, 2 * row, o.View, H, Sq, Sk, D, scale);
                            bool taken = ran && DiTKernels.PhaseMs.ContainsKey("kernel"); DiTKernels.PhaseMs = null; var result = await o.CopyToHostAsync<float>(); long copy = kernels.SplitCopyBytes; kernels.Dispose(); return (result, taken, copy);
                        }
                        var (want, whole, all) = await Run(H, false);
                        foreach (bool slices in new[] { false, true })
                        {
                            var (got, taken, copy) = await Run(atOnce, slices); int differ = 0;
                            for (int i = 0; i < got.Length; i++) if (BitConverter.SingleToInt32Bits(got[i]) != BitConverter.SingleToInt32Bits(want[i])) differ++;
                            long room = 2L * Sk * atOnce * D * sizeof(uint);
                            if (!whole || !taken || differ > 0 || copy <= 0 || copy > room || all <= room || want.All(x => x == 0f))
                                wrong.Add($"{H} heads of {D}, {atOnce} at a time, {layout}, {(sm75 ? "sm_75" : "sm_80")}{(slices ? ", a tile a launch" : "")}: tensor cores {whole} / {taken}, {differ} of {got.Length} values differ, copy {copy} of {room} bytes (all heads {all})");
                        }
                    }
        }
        finally { DiTKernels.ForceSm75WidthKernels = turing; DiTKernels.TensorCoreWidth64 = width64; DiTKernels.MaxAttentionPairsPerDispatch = pairs; DiTKernels.SplitReserveBytes = reserve; DiTKernels.SplitAlwaysBytes = always; DiTKernels.PhaseMs = null; }
        if (wrong.Count > 0) throw new Exception($"{wrong.Count} wrong: " + string.Join("; ", wrong.Take(8)));
    });

    /// <summary>Heads of 64 take the width kernels however short they are, until this is disposed (<see cref="DiTKernels.Width64MinPairs"/>).</summary>
    private static IDisposable Width64AtAnyLength()
    {
        long pairs = DiTKernels.Width64MinPairs, seqMajor = DiTKernels.Width64MinPairsSeqMajor; DiTKernels.Width64MinPairs = DiTKernels.Width64MinPairsSeqMajor = 0;
        return new Restore(() => { DiTKernels.Width64MinPairs = pairs; DiTKernels.Width64MinPairsSeqMajor = seqMajor; });
    }
    private sealed class Restore(Action undo) : IDisposable { public void Dispose() => undo(); }

    /// <summary>Which attention the width kernels take by themselves: heads of 64 only from the length on that they were measured to be faster for (Attn_WidthTensorCores_Benchmark), in either layout, and only when they are on;
    /// heads of 72 always. CUDA.</summary>
    [TestMethod]
    public async Task Attn_WidthTensorCores_Heads64GoWhereTheyAreFaster() => await RunTest(async accelerator =>
    {
        if (!CudaCaps.TuringTensorCores(accelerator)) throw new UnsupportedTestException("CUDA sm_75+ tensor cores");
        bool width64 = DiTKernels.TensorCoreWidth64; var wrong = new List<string>();
        try
        {
            foreach (var (on, H, D, S, seqMajor, want) in new[]
            {
                (true, 12, 64, 64, true, false), (true, 12, 64, 128, true, true), (true, 12, 64, 257, false, false), (true, 12, 64, 512, false, true), (false, 12, 64, 512, true, false), (false, 12, 64, 512, false, false),
                (true, 16, 72, 16, true, true), (true, 16, 72, 16, false, true),
            })
            {
                DiTKernels.TensorCoreWidth64 = on; int n = H * S * D; long major = seqMajor ? 1L : 0L; int[] shape = seqMajor ? new[] { 1, S, H, D } : new[] { 1, H, S, D };
                using var q = accelerator.Allocate1D<float>(n); using var k = accelerator.Allocate1D<float>(n); using var v = accelerator.Allocate1D<float>(n); using var o = accelerator.Allocate1D<float>(n); q.MemSetToZero(); k.MemSetToZero(); v.MemSetToZero();
                using var registry = new OperatorRegistry(accelerator); using var pool = new BufferPool(accelerator); DiTKernels.PhaseMs = new Dictionary<string, double>();
                registry.Resolve("FusedAttention").Execute(new OnnxOpContext
                {
                    Inputs = new[] { new Tensor(q.View, shape), new Tensor(k.View, shape), new Tensor(v.View, shape) }, Outputs = new[] { new Tensor(o.View, shape) }, Pool = pool, InputNames = new[] { "q", "k", "v" },
                    Attributes = new Dictionary<string, object> { ["n_heads"] = (long)H, ["n_kv_heads"] = (long)H, ["head_dim"] = (long)D, ["causal"] = 0L, ["seq_major_q"] = major, ["seq_major_kv"] = major, ["seq_major_out"] = major },
                });
                bool taken = DiTKernels.PhaseMs.ContainsKey("kernel"); await accelerator.SynchronizeAsync();
                if (taken != want) wrong.Add($"{H} heads of {D}, {S} tokens, {(seqMajor ? "seq" : "head")}-major, width 64 {(on ? "on" : "off")}: {(taken ? "taken" : "not taken")}");
            }
        }
        finally { DiTKernels.TensorCoreWidth64 = width64; DiTKernels.PhaseMs = null; }
        if (wrong.Count > 0) throw new Exception(string.Join("; ", wrong));
    });

    /// <summary>
    /// Plain attention without a mask, by width and length: the tensor-core width kernels (as they are and as a Turing card runs them) against what runs without them, seq-major (a vision tower) and head-major (an ONNX ViT).
    /// From where on do they pay? Medians of 5, after a warm call. CUDA. Lines start with [WidthAttention].
    /// </summary>
    [TestMethod(Timeout = 300000, Category = "Benchmark")]
    public async Task Attn_WidthTensorCores_Benchmark() => await RunTest(async accelerator =>
    {
        if (!CudaCaps.TuringTensorCores(accelerator)) throw new UnsupportedTestException("CUDA sm_75+ tensor cores");
        bool turing = DiTKernels.ForceSm75WidthKernels, width64 = DiTKernels.TensorCoreWidth64; using var _any = Width64AtAnyLength();
        var fill = accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<float, Stride1D.Dense>, uint>(LtxAttnFillImpl);
        try
        {
            foreach (var (H, D, lengths) in new[] { (16, 72, new[] { 16, 64, 144, 256, 576, 1024, 2304, 4096 }), (12, 64, new[] { 16, 64, 128, 197, 257, 512, 1370 }), (32, 64, new[] { 4096, 10395 }) })
                foreach (int S in lengths)
                {
                    int n = H * S * D;
                    using var q = accelerator.Allocate1D<float>(n); using var k = accelerator.Allocate1D<float>(n); using var v = accelerator.Allocate1D<float>(n); using var o = accelerator.Allocate1D<float>(n);
                    fill(n, q.View, 1); fill(n, k.View, 2); fill(n, v.View, 3);
                    async Task<double> Time(bool tensorCores, bool sm75, bool seqMajor)
                    {
                        DiTKernels.TensorCoreWidth64 = tensorCores; DiTKernels.ForceSm75WidthKernels = sm75; bool width = DiTKernels.DefaultWidthTensorCoreAttention; DiTKernels.DefaultWidthTensorCoreAttention = tensorCores;
                        try
                        {
                            using var registry = new OperatorRegistry(accelerator); using var pool = new BufferPool(accelerator); var op = registry.Resolve("FusedAttention"); long major = seqMajor ? 1L : 0L;
                            var shape = seqMajor ? new[] { 1, S, H, D } : new[] { 1, H, S, D };
                            var node = new OnnxOpContext
                            {
                                Inputs = new[] { new Tensor(q.View, shape), new Tensor(k.View, shape), new Tensor(v.View, shape) }, Outputs = new[] { new Tensor(o.View, shape) }, Pool = pool, InputNames = new[] { "q", "k", "v" },
                                Attributes = new Dictionary<string, object> { ["n_heads"] = (long)H, ["n_kv_heads"] = (long)H, ["head_dim"] = (long)D, ["causal"] = 0L, ["seq_major_q"] = major, ["seq_major_kv"] = major, ["seq_major_out"] = major },
                            };
                            var times = new List<double>(); int calls = 1;
                            for (int r = 0; r < 7; r++)
                            {
                                await accelerator.SynchronizeAsync(); var t = System.Diagnostics.Stopwatch.StartNew();
                                for (int i = 0; i < calls; i++) op.Execute(node);
                                await accelerator.SynchronizeAsync(); double ms = t.Elapsed.TotalMilliseconds / calls;
                                if (r > 1) times.Add(ms); else if (r == 1) calls = Math.Clamp((int)(20 / Math.Max(ms, 0.02)), 1, 100);      // round 0 compiles
                            }
                            times.Sort(); return times[2];
                        }
                        finally { DiTKernels.DefaultWidthTensorCoreAttention = width; }
                    }
                    double seqWas = await Time(false, false, true), seqNow = await Time(true, false, true), seqTuring = await Time(true, true, true), headWas = await Time(false, false, false), headNow = await Time(true, false, false);
                    double gflop = 4.0 * H * S * S * D / 1e9;
                    Console.WriteLine($"[WidthAttention] {H} heads of {D}, {S} tokens ({gflop:F1} GFLOP): seq-major {seqWas:F3} -> {seqNow:F3} ms ({gflop / seqNow:F1} TFLOPS; Turing kernels {seqTuring:F3}), head-major {headWas:F3} -> {headNow:F3} ms");
                }
        }
        finally { DiTKernels.ForceSm75WidthKernels = turing; DiTKernels.TensorCoreWidth64 = width64; }
    });
}
