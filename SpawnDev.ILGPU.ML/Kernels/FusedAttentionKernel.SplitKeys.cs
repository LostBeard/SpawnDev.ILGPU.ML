using ILGPU;
using ILGPU.Runtime;
using System.Numerics;
using System.Runtime.CompilerServices;
using W16 = SpawnDev.ILGPU.ML.Kernels.FusedDequantMatMul.W16;
using F4 = SpawnDev.ILGPU.ML.Kernels.Vec4LoadMatMul.F4;

namespace SpawnDev.ILGPU.ML.Kernels;

// Attention with the keys spread over many groups, without subgroups (2026-12-22), on WebGPU, OpenCL and CUDA. Without it a decode step gives each query a few lanes of ONE group that walks the whole context:
// 32 heads are 8 groups of 32 threads, on a card that runs thousands. Prompts run on it too, in slices of up to 128 queries. A query's result does not depend on the other queries of its step: checking drafted tokens gives the bits of single steps.
//
// A chunk is 64 keys, a group its 64 threads. 1. Thread t takes key t: its dot products with all query rows of the K/V head, so nothing is added up across threads and no shuffle is needed (Firefox and
// Safari have no subgroups, NVIDIA's OpenCL no shuffles). 2. A thread a row turns the row's 64 scores into weights. 3. Thread t adds up its 16 bytes of V over the keys, weighted, for all rows. A second
// kernel merges the chunks of a query (log-sum-exp, flash-decoding). K and V are read 16 bytes at a time in both store types. The barriers stand outside every loop and branch, and no thread holds an array: WebGPU wants
// the first, and the second keeps the registers in registers.
public partial class FusedAttentionKernel
{
    /// <summary>
    /// Queries spread their keys over many groups (WebGPU, OpenCL, CUDA). GGUF_ATTN_SPLITKEYS=0 turns it off (the A/B). CUDA had kernels of its own for heads of 64, 128 and 256
    /// until 2026-12-22 (128 keys a block, warp shuffles). MEASURED against those (FusedAttention_DecodeStep_Benchmark, bf16): RTX 4070, one query over 64 to 4,096 keys 1.3 to 4.7 times as fast, one tie
    /// (16 heads of 256 on 2, 4,096 keys: 111 -> 116 us), four queries 3.0 to 3.5 times, eight 3.9 to 8.6; RTX 2060 (Lore), one query 1.5 to 3.4 times (the tie: 204 -> 225 us), eight 5.2.
    /// </summary>
    public static bool EnableSplitKeys = Environment.GetEnvironmentVariable("GGUF_ATTN_SPLITKEYS") != "0";
    /// <summary>Also for more than eight queries: prompts, encoders. Null: where they are faster (<see cref="PromptsStay"/>). True: wherever these kernels can; false: nowhere. Env GGUF_ATTN_SPLITKEYS_PROMPTS=1 / 0.
    /// MEASURED (FusedAttention_Prompt_Benchmark, RTX 4070): Gemma 3 270M reads 1,769 tokens in 150 ms instead of 2,080 on WebGPU, 108 instead of 147 on CUDA, 126 instead of 175 on OpenCL; 16 heads of 72 over 2,304
    /// patches (Qwen4's vision tower) 16 ms instead of 197 on CUDA, 25 instead of 175 on WebGPU. Key lists (key_list_attention_bench.cs, CUDA, 16 heads of 256 on 2, 1,000 queries): 18.5 -> 11.0 ms at 1,024 tokens,
    /// 36.0 -> 17.2 at 32,000.</summary>
    public static bool? EnableSplitKeysPrompts = Environment.GetEnvironmentVariable("GGUF_ATTN_SPLITKEYS_PROMPTS") switch { "1" => true, "0" => false, _ => null };
    /// <summary>The fewest keys these kernels serve; on WebGPU the keys the store has room for (see <see cref="SplitKeysChunks"/>). MEASURED (FusedAttention_DecodeStep_Benchmark, RTX 4070, WebGPU, one query,
    /// four head layouts, bf16): at 64 keys 114-235 us instead of 134-944, at 1,024 keys 108-120 instead of 1,492-1,715, 100 keys in a store for 4,096 108-120 instead of 221-246. Tests lower it.</summary>
    public static int SplitKeysMinKeys = 64;
    /// <summary>Attentions of this instance that ran on these kernels (tests).</summary>
    public long SplitKeysCalls { get; private set; }

    private const int StKeys = 64;       // keys of a chunk = threads of its group
    private const int StMaxRows = 16;    // the most query rows (queries x heads of a K/V head) that read a chunk together; a multiple of 4
    private const int StMaxWords = 4;    // the most 16-byte words of a value that a thread adds up: heads of up to 1,024 fp32 or 2,048 16-bit values
    private const int StStepQueries = 8;       // the most a decode step has (MoEOperator.FewTokens): one launch, whatever its length
    private const int StSliceQueries = 128;    // of a prompt a launch: slices of 32 run up to a third longer, slices of 512 no faster
    private const int StSliceFloats = 1 << 24; // of scratch a slice may take (64 MB): a long context gets smaller slices, its chunks are groups enough

    /// <summary>16 bytes of a K/V store: four or eight values.</summary>
    private interface IStoreWord
    {
        static abstract int Values();
        static abstract F4 First(W16 w);
        /// <summary>Values 4 to 7, where there are eight.</summary>
        static abstract F4 Second(W16 w);
    }
    private struct Fp32Word : IStoreWord
    {
        public static int Values() => 4;
        public static F4 First(W16 w) => new F4 { A = Interop.IntAsFloat((uint)w.a), B = Interop.IntAsFloat((uint)w.b), C = Interop.IntAsFloat((uint)w.c), D = Interop.IntAsFloat((uint)w.d) };
        public static F4 Second(W16 w) => default;
    }
    /// <summary>bfloat16: the upper half of a 32-bit float; the first value of a pair in the lower half of the word.</summary>
    private struct Bf16Word : IStoreWord
    {
        public static int Values() => 8;
        public static F4 First(W16 w) => Two(w.a, w.b);
        public static F4 Second(W16 w) => Two(w.c, w.d);
        private static F4 Two(int x, int y) => new F4
        {
            A = Interop.IntAsFloat((uint)x << 16), B = Interop.IntAsFloat((uint)x & 0xFFFF0000u), C = Interop.IntAsFloat((uint)y << 16), D = Interop.IntAsFloat((uint)y & 0xFFFF0000u),
        };
    }

    /// <summary>IEEE half: the first value of a pair in the lower half of the word.</summary>
    private struct F16Word : IStoreWord
    {
        public static int Values() => 8;
        public static F4 First(W16 w) => Two(w.a, w.b);
        public static F4 Second(W16 w) => Two(w.c, w.d);
        private static F4 Two(int x, int y) => new F4 { A = One((uint)x), B = One((uint)x >> 16), C = One((uint)y), D = One((uint)y >> 16) };
        private static float One(uint bits) => PrecisionConvert.ConvertToSingle(Interop.IntAsFloat((ushort)bits));
    }

    private MemoryBuffer1D<float, Stride1D.Dense>? _splitScratch;
    private readonly List<MemoryBuffer1D<float, Stride1D.Dense>> _retiredSplitScratch = new();

    /// <summary>The chunks' results: kept between calls. The need grows with every chunk of context, and a replaced buffer stays until Dispose (a launch may still reference it), so it doubles: all the
    /// replaced ones together are smaller than the one in use. Grown by what was needed they came to 2.1 GB in a Qwen4 conversation of 32,000 tokens.</summary>
    private ArrayView1D<float, Stride1D.Dense> SplitScratch(int floats)
    {
        if (_splitScratch == null || _splitScratch.Length < floats)
        {
            if (_splitScratch != null) _retiredSplitScratch.Add(_splitScratch);
            _splitScratch = _accelerator.Allocate1D<float>(Math.Max(Math.Max(floats, 1 << 16), 2 * (_splitScratch?.Length ?? 0)));
        }
        return _splitScratch.View;
    }

    /// <summary>Frees the scratch whose size follows the context (the chunks' results here, the scores on WebGL) and the buffers it has outgrown; the next call that needs one allocates again. Only when every launch
    /// issued so far has finished, and never while a recorded plan exists: it binds them. Returns the bytes freed.</summary>
    public long ReleaseScratch()
    {
        long freed = 0;
        void Free(ref MemoryBuffer1D<float, Stride1D.Dense>? b) { if (b == null) return; freed += b.LengthInBytes; b.Dispose(); b = null; }
        Free(ref _splitScratch); Free(ref _scores); Free(ref _scoreMax); Free(ref _scoreInvSum);
        foreach (var b in _retiredSplitScratch) { freed += b.LengthInBytes; b.Dispose(); }
        foreach (var b in _retiredScores) { freed += b.LengthInBytes; b.Dispose(); }
        _retiredSplitScratch.Clear(); _retiredScores.Clear();
        return freed;
    }

    private readonly Dictionary<(Type Word, Type Keys), object> _splitKeysKernels = new();
    private readonly Dictionary<Type, Action<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<int, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int, int, int, int, int>> _splitKeysMerge = new();

    /// <summary>
    /// The chunks of 64 keys this attention is cut into; 0: these kernels do not take it. <paramref name="keys"/>: the most keys a query walks now, <paramref name="mostKeys"/>: ever, with this store.
    /// WebGPU goes by the latter: a captured decode step replays the launch it was captured with, with the same number of groups and the same kernel, while the context grows. Chunks past its end are empty
    /// groups. Prompts are not captured: they go by today's keys everywhere.
    /// </summary>
    private int SplitKeysChunks<T>(ArrayView1D<float, Stride1D.Dense> Q, ArrayView1D<T, Stride1D.Dense> K, ArrayView1D<T, Stride1D.Dense> V, int nHeads, int headDim, int kvRowStride, int seqQ, int rowsPerQuery,
        long keys, long mostKeys, bool ownKeys, bool windowed) where T : unmanaged
    {
        var type = _accelerator.AcceleratorType;
        if (!EnableSplitKeys || type is not (AcceleratorType.WebGPU or AcceleratorType.OpenCL or AcceleratorType.Cuda) || _accelerator.MaxGroupSize.X < StKeys) return 0;
        int values = typeof(T) == typeof(float) ? 4 : typeof(T) == typeof(BFloat16) || typeof(T) == typeof(global::ILGPU.Half) ? 8 : 0;
        if (values == 0 || headDim % 8 != 0 || kvRowStride % 8 != 0 || headDim / values > StMaxWords * StKeys) return 0;
        bool step = seqQ <= StStepQueries;
        if (!step && (EnableSplitKeysPrompts == false || EnableSplitKeysPrompts == null && PromptsStay(values == 4, typeof(T) == typeof(global::ILGPU.Half), nHeads, headDim, seqQ, rowsPerQuery, keys, ownKeys, windowed))) return 0;
        long walked = step && type == AcceleratorType.WebGPU ? mostKeys : keys;
        if (walked < SplitKeysMinKeys || !On16(Q) || !On16(K) || !On16(V)) return 0;
        return checked((int)((walked + StKeys - 1) / StKeys));
    }

    /// <summary>
    /// Prompts that are faster on the kernels with a few lanes a query, where those fit the heads (<see cref="UseRegister"/>, <see cref="UseLaneSplit"/>). MEASURED (FusedAttention_Prompt_Benchmark, RTX 4070; work = heads x
    /// queries x keys x width^2). bf16: short ones only, below 2^35 the split kernels took 0.9 to 2.9 times as long, above it 0.4 to 1.0 times (queries with keys of their own and four or more heads on a K/V head gain from
    /// 2^33 on); on WebGPU none, the other kernels read bf16 1 to 68 times as slowly. fp32, which those read 16 bytes at a time: heads of 64 (1.1 to 2.8 times as long here) and fewer than four heads on a K/V head
    /// (1.0 to 2.8 times; an encoder's 12 heads of 64 over 1,370 patches: 1.8 ms there, 4.1 here), short ones, and windows on
    /// CUDA and OpenCL (1.0 to 1.3 times; WebGPU gains 1.6 to 1.9 times on them); the others gain 1.2 to 2.3 times. fp16 goes as bf16 on CUDA and OpenCL. On WebGPU with shader-f16 the other kernels read it natively: heads of 64
    /// (1.1 to 1.6 times as long here), heads of 128 below 2^39 (up to 1.5 times) and wider ones below 2^35 (up to 1.4 times) stay there, the others gain 1.1 to 2.2 times;
    /// so do lists of keys for heads of 128 and wider at every length measured (1.6 to 2.3 times).
    /// </summary>
    private bool PromptsStay(bool fp32, bool fp16, int nHeads, int headDim, int seqQ, int rowsPerQuery, long keys, bool ownKeys, bool windowed)
    {
        if (!(UseRegister(headDim) || UseLaneSplit(headDim))) return false;
        double work = (double)nHeads * seqQ * keys * headDim * headDim;
        bool webGpu = _accelerator.AcceleratorType == AcceleratorType.WebGPU;
        if (fp32) return rowsPerQuery < 4 || headDim < 128 || work < 1L << 36 || windowed && !webGpu;
        if (webGpu) return fp16 && _accelerator is global::SpawnDev.ILGPU.WebGPU.WebGPUAccelerator { Backend.HasShaderF16: true }
            && (headDim < 128 || !(ownKeys && !windowed) && work < (headDim < 256 ? 1L << 39 : 1L << 35));
        return work < (ownKeys && rowsPerQuery >= 4 ? 1L << 33 : 1L << 35);
    }

    /// <summary>How many of the heads that share a K/V head read a chunk of its keys together: all of them, or the largest part of them that fits a group (10 of GLM-4.7-Flash's 20, 16 of GigaChat's 32).</summary>
    private static int HeadsTogether(int headsOfAKey) { int n = Math.Min(headsOfAKey, StMaxRows); while (headsOfAKey % n != 0) n--; return n; }

    private static bool On16<T>(ArrayView1D<T, Stride1D.Dense> view) where T : unmanaged => (((IContiguousArrayView)view.BaseView).IndexInBytes & 15) == 0;

    private void DispatchSplitKeys<T>(ArrayView1D<float, Stride1D.Dense> Q, ArrayView1D<T, Stride1D.Dense> K, ArrayView1D<T, Stride1D.Dense> V, ArrayView1D<float, Stride1D.Dense> output,
        ArrayView1D<float, Stride1D.Dense> sinks, ArrayView1D<int, Stride1D.Dense> p, ArrayView1D<float, Stride1D.Dense>? list, bool windowed, int nHeads, int kvHeads, int seqQ, int headDim, bool causal, int kvOffset, int chunks, int wanted)
        where T : unmanaged, INumber<T>
    {
        int together = HeadsTogether(nHeads / kvHeads), parts = nHeads / together;        // the heads that a group serves, and how many such parts of all heads there are
        if (typeof(T) == typeof(float)) Word<Fp32Word>(); else if (typeof(T) == typeof(BFloat16)) Word<Bf16Word>(); else Word<F16Word>();
        SplitKeysCalls++;

        void Word<TWord>() where TWord : struct, IStoreWord
        {
            if (list.HasValue) Keys<TWord, ListedKeys>(); else if (windowed) Keys<TWord, WindowKeys>(); else Keys<TWord, AllKeys>();
        }
        void Keys<TWord, TKeys>() where TWord : struct, IStoreWord where TKeys : struct, IKeyOrder
        {
            var (q, k, v) = (Q.BaseView.Cast<F4>(), K.BaseView.Cast<W16>(), V.BaseView.Cast<W16>());
            var key = (typeof(TWord), typeof(TKeys));
            if (list is { } l)
            {
                if (!_splitKeysKernels.TryGetValue(key, out var kernel))
                    _splitKeysKernels[key] = kernel = _accelerator.LoadStreamKernel<ArrayView<F4>, ArrayView<W16>, ArrayView<W16>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<int, Stride1D.Dense>,
                        ArrayView1D<float, Stride1D.Dense>, int, int, int, int>(SplitKeysListedImpl<TWord>);
                var run = (Action<KernelConfig, ArrayView<F4>, ArrayView<W16>, ArrayView<W16>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<int, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int, int, int, int>)kernel;
                Slices<TKeys>((groups, scratch, first, of) => run(new KernelConfig(groups, StKeys), q, k, v, scratch, p, l, first, of, together, wanted));
                LastListedKernel = "keys";
            }
            else
            {
                if (!_splitKeysKernels.TryGetValue(key, out var kernel))
                    _splitKeysKernels[key] = kernel = _accelerator.LoadStreamKernel<ArrayView<F4>, ArrayView<W16>, ArrayView<W16>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<int, Stride1D.Dense>, int, int, int, int>(
                        SplitKeysImpl<TWord, TKeys>);
                var run = (Action<KernelConfig, ArrayView<F4>, ArrayView<W16>, ArrayView<W16>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<int, Stride1D.Dense>, int, int, int, int>)kernel;
                Slices<TKeys>((groups, scratch, first, of) => run(new KernelConfig(groups, StKeys), q, k, v, scratch, p, first, of, together, wanted));
            }
        }
        // The two launches of each slice of queries: a decode step is one slice. A slice goes through the scratch after the one before it: the launches of a stream run in order.
        void Slices<TKeys>(Action<int, ArrayView1D<float, Stride1D.Dense>, int, int> scores) where TKeys : struct, IKeyOrder
        {
            if (!_splitKeysMerge.TryGetValue(typeof(TKeys), out var merge))
                _splitKeysMerge[typeof(TKeys)] = merge = _accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>,
                    ArrayView1D<int, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int, int, int, int, int>(SplitKeysMergeImpl<TKeys>);
            int shared = SetQueries<TKeys>(seqQ, together), slice = seqQ;
            long set = (long)nHeads * shared * (headDim + 2);      // scratch of a set of queries, a chunk
            if (seqQ > StStepQueries) slice = shared * (int)Math.Clamp(StSliceFloats / (set * chunks), 1, StSliceQueries / shared);
            var scratch = SplitScratch(checked((int)(set * ((Math.Min(slice, seqQ) + shared - 1) / shared) * chunks)));     // the largest slice's, once: a causal prompt's slices get longer
            for (int first = 0; first < seqQ; first += slice)
            {
                int count = Math.Min(slice, seqQ - first), sets = (count + shared - 1) / shared, of = chunks;
                // no query of the slice sees a key past its last one: the triangle of a prompt costs half. A window and a list have no more steps than that either (IKeyOrder.StepsTo)
                if (seqQ > StStepQueries && causal) of = Math.Clamp((kvOffset + first + count + StKeys - 1) / StKeys, 1, chunks);
                scores(checked(parts * sets * of), scratch, first, of);
                merge(nHeads * count * headDim, scratch, output, p, sinks, first, count, of, together, wanted);
            }
        }
    }

    private static void SplitKeysImpl<TWord, TKeys>(ArrayView<F4> Q, ArrayView<W16> K, ArrayView<W16> V, ArrayView1D<float, Stride1D.Dense> partials, ArrayView1D<int, Stride1D.Dense> p, int sliceFirst, int chunks,
        int together, int wanted) where TWord : struct, IStoreWord where TKeys : struct, IKeyOrder
        => SplitKeysBody<TWord, TKeys>(Q, K, V, partials, p, partials, sliceFirst, chunks, together, wanted);
    private static void SplitKeysListedImpl<TWord>(ArrayView<F4> Q, ArrayView<W16> K, ArrayView<W16> V, ArrayView1D<float, Stride1D.Dense> partials, ArrayView1D<int, Stride1D.Dense> p,
        ArrayView1D<float, Stride1D.Dense> list, int sliceFirst, int chunks, int together, int wanted) where TWord : struct, IStoreWord
        => SplitKeysBody<TWord, ListedKeys>(Q, K, V, partials, p, list, sliceFirst, chunks, together, wanted);

    /// <summary>Queries a group serves together: one where each has its own keys, else as many as its rows allow with <paramref name="together"/> heads for each. The last set of a call may have fewer.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static int SetQueries<TKeys>(int SQ, int together) where TKeys : struct, IKeyOrder => TKeys.SharedBy(IntrinsicMath.Min(SQ, StMaxRows / together));

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static float Dot(F4 x, F4 y) => x.A * y.A + x.B * y.B + x.C * y.C + x.D * y.D;
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static F4 AddTimes(F4 sum, F4 x, float w) => new F4
    {
        A = float.MultiplyAddEstimate(x.A, w, sum.A), B = float.MultiplyAddEstimate(x.B, w, sum.B), C = float.MultiplyAddEstimate(x.C, w, sum.C), D = float.MultiplyAddEstimate(x.D, w, sum.D),
    };
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void Put(ArrayView1D<float, Stride1D.Dense> to, int at, F4 x) { to[at] = x.A; to[at + 1] = x.B; to[at + 2] = x.C; to[at + 3] = x.D; }

    /// <summary>
    /// Pass 1. Group = (query set, part of the heads, chunk of 64 keys); a part is <paramref name="together"/> heads of one K/V head. Of a value only the first <paramref name="wanted"/> numbers are added up. Writes for each of its rows the chunk's max score, the sum of exp(score - max) and the sum of exp(score - max) * V to
    /// <c>partials[((set * chunks + chunk) * rows + row) * (dim + 2)]</c> (rows of a full set), set = query set * parts + part, counted from the slice's first query (<paramref name="sliceFirst"/>).
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void SplitKeysBody<TWord, TKeys>(ArrayView<F4> Q, ArrayView<W16> K, ArrayView<W16> V, ArrayView1D<float, Stride1D.Dense> partials, ArrayView1D<int, Stride1D.Dense> p,
        ArrayView1D<float, Stride1D.Dense> list, int sliceFirst, int chunks, int together, int wanted) where TWord : struct, IStoreWord where TKeys : struct, IKeyOrder
    {
        int BH = p[0], SQ = p[1], D = p[3], causal = p[5], window = p[6], kvOffset = p[7], kvFirst = p[13], qFirst = p[12];
        float scale = Interop.IntAsFloat((uint)p[4]);
        int steps = TKeys.Steps(p[2], kvOffset + SQ);
        int keyBudget = TKeys.Param(p, 15), keyShift = TKeys.Param(p, 16), lastSlot = TKeys.Param(p, 17);

        int kvHeads = BH / p[8], parts = BH / together, setQueries = SetQueries<TKeys>(SQ, together);
        int set = Grid.IdxX / chunks, chunk = Grid.IdxX % chunks, part = set % parts, kvHead = part / (parts / kvHeads), firstQuery = sliceFirst + set / parts * setQueries;
        int rows = IntrinsicMath.Min(SQ - firstQuery, setQueries) * together;
        int tid = Group.IdxX;
        int words = D / TWord.Values(), tokenWords = kvFirst == 1 ? kvHeads * words : words;            // in units of 16 bytes
        int headAt = kvHead * (kvFirst == 1 ? words : p[10] / TWord.Values());
        int firstPos = kvOffset + firstQuery, keyRow = firstQuery * keyBudget, blocks = TKeys.Blocks(keyBudget, keyShift, firstPos);
        int firstStep = chunk * StKeys, keys = IntrinsicMath.Max(IntrinsicMath.Min(steps - firstStep, StKeys), 0);      // 0: the context ends before this chunk

        var sc = SharedMemory.Allocate<float>(StMaxRows * StKeys);      // [row][key]: scores, then weights
        var top = SharedMemory.Allocate<float>(StMaxRows);
        var sum = SharedMemory.Allocate<float>(StMaxRows);

        int live = keys > 0 ? rows : 0;                                 // an empty chunk has nothing to do and nothing to write: the second kernel does not read it

        // 1. This thread's key against the rows, four at a time
        int key = 0, kAt = 0;
        if (tid < keys)
        {
            key = TKeys.Key(list, keyRow, keyShift, blocks, firstPos, firstStep + tid);
            kAt = headAt + TKeys.Slot(key, lastSlot) * tokenWords;
        }
        for (int r0 = 0; r0 < live; r0 += 4)
        {
            float s0 = 0f, s1 = 0f, s2 = 0f, s3 = 0f;
            if (tid < keys)
            {
                int q0 = RowAt(r0, rows, firstQuery, part, together, BH, SQ, D, qFirst), q1 = RowAt(r0 + 1, rows, firstQuery, part, together, BH, SQ, D, qFirst);
                int q2 = RowAt(r0 + 2, rows, firstQuery, part, together, BH, SQ, D, qFirst), q3 = RowAt(r0 + 3, rows, firstQuery, part, together, BH, SQ, D, qFirst);
                for (int w = 0; w < words; w++)
                {
                    var word = K.AsAligned16()[kAt + w];
                    var x = TWord.First(word);
                    int at = w * (TWord.Values() / 4);
                    s0 += Dot(Q.AsAligned16()[q0 + at], x); s1 += Dot(Q.AsAligned16()[q1 + at], x); s2 += Dot(Q.AsAligned16()[q2 + at], x); s3 += Dot(Q.AsAligned16()[q3 + at], x);
                    if (TWord.Values() == 8)
                    {
                        var y = TWord.Second(word);
                        s0 += Dot(Q.AsAligned16()[q0 + at + 1], y); s1 += Dot(Q.AsAligned16()[q1 + at + 1], y); s2 += Dot(Q.AsAligned16()[q2 + at + 1], y); s3 += Dot(Q.AsAligned16()[q3 + at + 1], y);
                    }
                }
            }
            // a row past the last one gets a copy of its scores: nobody reads them
            sc[r0 * StKeys + tid] = Seen(tid < keys, causal, key, firstPos + r0 / together, window) ? s0 * scale : -1e30f;
            sc[(r0 + 1) * StKeys + tid] = Seen(tid < keys, causal, key, firstPos + (r0 + 1) / together, window) ? s1 * scale : -1e30f;
            sc[(r0 + 2) * StKeys + tid] = Seen(tid < keys, causal, key, firstPos + (r0 + 2) / together, window) ? s2 * scale : -1e30f;
            sc[(r0 + 3) * StKeys + tid] = Seen(tid < keys, causal, key, firstPos + (r0 + 3) / together, window) ? s3 * scale : -1e30f;
        }
        Group.Barrier();

        // 2. Per row: the chunk's max, then the weights exp(score - max) and their sum
        if (tid < live)
        {
            float m = -1e30f, l = 0f;
            for (int j = 0; j < keys; j++) m = MathF.Max(m, sc[tid * StKeys + j]);
            for (int j = 0; j < keys; j++)
            {
                float w = m > -1e29f ? IntrinsicMath.Fast.Exp(sc[tid * StKeys + j] - m) : 0f;
                sc[tid * StKeys + j] = w;
                l += w;
            }
            top[tid] = m;
            sum[tid] = l;
        }
        Group.Barrier();

        // 3. V: this thread's 16 bytes of every key, for the rows, four at a time; of wide heads the thread has every 64th word
        int first = Grid.IdxX * setQueries * together, sums = wanted / TWord.Values();
        for (int mine = tid; mine < sums; mine += StKeys)
        {
            for (int r0 = 0; r0 < live; r0 += 4)
            {
                F4 a0 = default, a1 = default, a2 = default, a3 = default, b0 = default, b1 = default, b2 = default, b3 = default;
                for (int j = 0; j < keys; j++)
                {
                    var word = V.AsAligned16()[headAt + TKeys.Slot(TKeys.Key(list, keyRow, keyShift, blocks, firstPos, firstStep + j), lastSlot) * tokenWords + mine];
                    float w0 = sc[r0 * StKeys + j], w1 = sc[(r0 + 1) * StKeys + j], w2 = sc[(r0 + 2) * StKeys + j], w3 = sc[(r0 + 3) * StKeys + j];
                    var x = TWord.First(word);
                    a0 = AddTimes(a0, x, w0); a1 = AddTimes(a1, x, w1); a2 = AddTimes(a2, x, w2); a3 = AddTimes(a3, x, w3);
                    if (TWord.Values() == 8)
                    {
                        var y = TWord.Second(word);
                        b0 = AddTimes(b0, y, w0); b1 = AddTimes(b1, y, w1); b2 = AddTimes(b2, y, w2); b3 = AddTimes(b3, y, w3);
                    }
                }
                int at = (first + r0) * (D + 2) + mine * TWord.Values();
                Put(partials, at, a0);
                if (r0 + 1 < rows) Put(partials, at + (D + 2), a1);
                if (r0 + 2 < rows) Put(partials, at + 2 * (D + 2), a2);
                if (r0 + 3 < rows) Put(partials, at + 3 * (D + 2), a3);
                if (TWord.Values() == 8)
                {
                    Put(partials, at + 4, b0);
                    if (r0 + 1 < rows) Put(partials, at + 4 + (D + 2), b1);
                    if (r0 + 2 < rows) Put(partials, at + 4 + 2 * (D + 2), b2);
                    if (r0 + 3 < rows) Put(partials, at + 4 + 3 * (D + 2), b3);
                }
            }
        }
        if (tid < live)
        {
            int at = (first + tid) * (D + 2) + D;
            partials[at] = top[tid];
            partials[at + 1] = sum[tid];
        }
    }

    // where row r's query begins, in units of 16 bytes
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static int RowAt(int row, int rows, int firstQuery, int part, int together, int BH, int SQ, int D, int qFirst)
    {
        int r = IntrinsicMath.Min(row, rows - 1), sq = firstQuery + r / together, bh = part * together + r % together;
        return (qFirst == 1 ? sq * BH + bh : bh * SQ + sq) * (D / 4);
    }
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static bool Seen(bool there, int causal, int key, int qPos, int window) => there && (causal == 0 || key <= qPos) && key > qPos - window;

    /// <summary>Pass 2, an output value a thread of the slice's <paramref name="sliceQueries"/> queries: merges the chunks of its (query, head), and the head's sink if it has one (a score without a value). Only chunks the
    /// context reaches are read. The numbers of a row from <paramref name="wanted"/> on are zero.</summary>
    private static void SplitKeysMergeImpl<TKeys>(Index1D i, ArrayView1D<float, Stride1D.Dense> partials, ArrayView1D<float, Stride1D.Dense> output, ArrayView1D<int, Stride1D.Dense> p,
        ArrayView1D<float, Stride1D.Dense> sinks, int sliceFirst, int sliceQueries, int chunks, int together, int wanted) where TKeys : struct, IKeyOrder
    {
        int BH = p[0], SQ = p[1], D = p[3], sinkCount = p[9];
        int used = IntrinsicMath.Min((TKeys.Steps(p[2], p[7] + SQ) + StKeys - 1) / StKeys, chunks);
        int o = i / D, d = i % D, bh = o / sliceQueries, nr = o % sliceQueries, sq = sliceFirst + nr;
        int setQueries = SetQueries<TKeys>(SQ, together), rows = setQueries * together;
        int set = nr / setQueries * (BH / together) + bh / together, r = nr % setQueries * together + bh % together;
        int at = (set * chunks * rows + r) * (D + 2), step = rows * (D + 2);

        float top = -1e30f, total = 0f, acc = 0f;
        for (int c = 0; c < used; c++) top = MathF.Max(top, partials[at + c * step + D]);
        if (sinkCount > 0)
        {
            float sink = sinks[bh % sinkCount];
            top = MathF.Max(top, sink);
            total = IntrinsicMath.Fast.Exp(sink - top);
        }
        for (int c = 0; c < used; c++)
        {
            float m = partials[at + c * step + D], w = m > -1e29f ? IntrinsicMath.Fast.Exp(m - top) : 0f;
            total = float.MultiplyAddEstimate(partials[at + c * step + D + 1], w, total);
            if (d < wanted) acc = float.MultiplyAddEstimate(partials[at + c * step + d], w, acc);
        }
        output[(p[11] == 1 ? sq * BH + bh : bh * SQ + sq) * D + d] = acc / (total + 1e-10f);
    }
}
