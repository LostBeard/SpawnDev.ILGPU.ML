using ILGPU;
using ILGPU.Runtime;
using System.Numerics;

namespace SpawnDev.ILGPU.ML.Kernels;

// Attention over a list of key blocks (Qwen4's sparse attention, 2026-12-22): a query attends to the blocks its row of the list names, then to the
// incomplete block it stands in. The kernels are the dense ones: FusedAttention...Body<TKeys> is one body, and TKeys says which key comes i-th. With every
// block listed the keys come in the dense order, so the result has the bits of dense attention.
public partial class FusedAttentionKernel
{
    /// <summary>Which key a query's i-th step reads. The dense order folds to nothing: key i in slot i.</summary>
    private interface IKeyOrder
    {
        static abstract int Param(ArrayView1D<int, Stride1D.Dense> p, int index);
        /// <summary>The keys a query walks: <paramref name="most"/> (p[2]), where <paramref name="end"/> is the position after the call's last query.</summary>
        static abstract int Steps(int most, int end);
        /// <summary>The steps after which the query at <paramref name="qPos"/>, and every earlier one that reads the same keys, has seen all of its keys.</summary>
        static abstract int StepsTo(int steps, int causal, int blocks, int shift, int qPos);
        /// <summary>The listed blocks of the query at position <paramref name="qPos"/>: every complete block up to it, at most the budget.</summary>
        static abstract int Blocks(int budget, int shift, int qPos);
        /// <summary>The position of the i-th key. Past the query's last one it is a position after the query, which the causal mask drops.</summary>
        static abstract int Key(ArrayView1D<float, Stride1D.Dense> list, int row, int shift, int blocks, int qPos, int i);
        /// <summary>Where to read that key: always a slot in use.</summary>
        static abstract int Slot(int key, int last);
        /// <summary>How many of a step's queries read the same keys, so that a block can score them together.</summary>
        static abstract int SharedBy(int queries);
    }

    private struct AllKeys : IKeyOrder
    {
        public static int Param(ArrayView1D<int, Stride1D.Dense> p, int index) => 0;
        public static int Steps(int most, int end) => most;
        public static int StepsTo(int steps, int causal, int blocks, int shift, int qPos) => causal == 0 ? steps : IntrinsicMath.Min(steps, qPos + 1);
        public static int Blocks(int budget, int shift, int qPos) => 0;
        public static int Key(ArrayView1D<float, Stride1D.Dense> list, int row, int shift, int blocks, int qPos, int i) => i;
        public static int Slot(int key, int last) => key;
        public static int SharedBy(int queries) => queries;
    }

    private struct ListedKeys : IKeyOrder
    {
        public static int Param(ArrayView1D<int, Stride1D.Dense> p, int index) => p[index];
        public static int Steps(int most, int end) => most;
        public static int StepsTo(int steps, int causal, int blocks, int shift, int qPos) => (blocks << shift) + ((qPos + 1) & ((1 << shift) - 1));
        public static int Blocks(int budget, int shift, int qPos) => IntrinsicMath.Min(budget, (qPos + 1) >> shift);
        public static int Key(ArrayView1D<float, Stride1D.Dense> list, int row, int shift, int blocks, int qPos, int i)
        {
            int b = i >> shift;
            // after the listed blocks the one the query stands in, then blocks after the query; the list's entries past `blocks` are never read
            int block = b < blocks ? (int)list[row + b] : ((qPos + 1) >> shift) + b - blocks;
            return (block << shift) + (i & ((1 << shift) - 1));
        }
        // never outside the store, whatever the list holds: a NaN upstream may give a wrong answer, not a read that takes the device down
        public static int Slot(int key, int last) => IntrinsicMath.Max(IntrinsicMath.Min(key, last), 0);
        public static int SharedBy(int queries) => 1;
    }

    /// <summary>
    /// The keys inside a causal sliding window: the query at qPos starts at its own first visible key ("blocks" here) and walks the window's length (p[15] and p[2]), or all there is while the
    /// context is shorter. That bound is taken in the kernel: a captured decode step can replay values that grow with the cursor, not the smaller of two. No step is past the call's last query.
    /// </summary>
    private struct WindowKeys : IKeyOrder
    {
        public static int Param(ArrayView1D<int, Stride1D.Dense> p, int index) => p[index];
        public static int Steps(int most, int end) => IntrinsicMath.Min(most, end);
        public static int StepsTo(int steps, int causal, int blocks, int shift, int qPos) => qPos - blocks + 1;
        public static int Blocks(int budget, int shift, int qPos) => IntrinsicMath.Max(qPos - budget + 1, 0);
        public static int Key(ArrayView1D<float, Stride1D.Dense> list, int row, int shift, int blocks, int qPos, int i) => blocks + i;
        public static int Slot(int key, int last) => key;
        public static int SharedBy(int queries) => 1;
    }

    /// <summary>
    /// The keys around a query that sees both ways, all that are less than the window (p[15]) away from it: it walks 2 * window - 1 of them (p[2]) from the first one on, which lies before the text for its first queries ("blocks" here).
    /// A key outside the text (the last one is in p[16] and p[17]) stands so far back that the window's own mask drops it, and is read from a slot in use.
    /// </summary>
    private struct AroundKeys : IKeyOrder
    {
        public static int Param(ArrayView1D<int, Stride1D.Dense> p, int index) => p[index];
        public static int Steps(int most, int end) => most;
        public static int StepsTo(int steps, int causal, int blocks, int shift, int qPos) => steps;
        public static int Blocks(int budget, int shift, int qPos) => qPos - budget + 1;
        public static int Key(ArrayView1D<float, Stride1D.Dense> list, int row, int shift, int blocks, int qPos, int i)
        {
            int key = blocks + i;
            return (key | (shift - key)) < 0 ? -(1 << 30) - 1 : key;
        }
        public static int Slot(int key, int last) => IntrinsicMath.Max(IntrinsicMath.Min(key, last), 0);
        public static int SharedBy(int queries) => 1;
    }

    private static int[] AroundParams(int[] dense)
    {
        var p = new int[18];
        dense.CopyTo(p, 0);
        p[2] = checked(2 * dense[6] - 1); p[15] = dense[6]; p[16] = p[17] = dense[2] - 1;
        return p;
    }

    /// <summary>A causal window smaller than the store: each query walks its window instead of every key (2026-12-22). GGUF_ATTN_WINDOW=0 turns it off (the A/B).</summary>
    public static bool EnableWindowKeys = Environment.GetEnvironmentVariable("GGUF_ATTN_WINDOW") != "0";
    /// <summary>Attentions of this instance whose queries walked their window only (tests).</summary>
    public long WindowedCalls { get; private set; }

    /// <summary>
    /// Whether the queries walk their window instead of all keys. In a chat gpt-oss (window 128) walked 2,500 keys in its windowed blocks to use 128 of them, and the
    /// parts of a long prompt did the same for every query. The size of the STORE decides, not today's length: a captured decode step keeps the kernel it was
    /// captured with, and the context grows past the window later.
    /// </summary>
    private static bool WalksWindow(bool causal, int window, int kvOffset, int seqQ, int seqKV, long storeKeys)
        => EnableWindowKeys && causal && kvOffset >= 0 && (long)kvOffset + seqQ <= seqKV && window < storeKeys;

    private int[] WindowParams(int[] dense, int walked, bool scored)
    {
        var p = new int[18];
        dense.CopyTo(p, 0);
        p[2] = scored || _accelerator.AcceleratorType == AcceleratorType.WebGL ? walked : dense[6];   // WebGL's score passes size their launches by it (and nothing is captured there)
        p[15] = dense[6];
        return p;
    }

    /// <summary>
    /// Whether a step whose context ends after <paramref name="contextLength"/> tokens has to choose among its key blocks. Up to the budget every block is attended:
    /// dense attention gives those bits, and nobody writes or reads the list. The one place for this condition: who fills the list and who reads it both ask here.
    /// </summary>
    public static bool NeedsKeyList(long contextLength, int blockSize, int budget) => contextLength / blockSize > budget;

    private readonly Dictionary<Type, object> _registerListedKernels = new(), _laneSplitListedKernels = new(), _perQueryListedKernels = new();
    private Action<KernelConfig, ArrayView<Vec4LoadMatMul.F4>, ArrayView<Vec4LoadMatMul.F4>, ArrayView<Vec4LoadMatMul.F4>, ArrayView1D<float, Stride1D.Dense>,
        ArrayView1D<float, Stride1D.Dense>, ArrayView1D<int, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>>? _registerF32ListedKernel;
    private Action<KernelConfig, ArrayView<Vec4LoadMatMul.F4>, ArrayView<Vec4LoadMatMul.F4>, ArrayView<Vec4LoadMatMul.F4>, ArrayView1D<float, Stride1D.Dense>,
        ArrayView1D<float, Stride1D.Dense>, ArrayView1D<int, Stride1D.Dense>, int, ArrayView1D<float, Stride1D.Dense>>? _laneSplitF32ListedKernel;

    /// <summary>The kernel the last attention over a key list ran on: "keys", "register-f32", "register", "lanes-f32", "lanes" or "per-query" (tests).</summary>
    public string? LastListedKernel { get; private set; }

    /// <summary>
    /// The params of an attention over a key list: the steps a query makes in p[2], then the budget, log2 of the block size and the last key slot in use.
    /// The steps depend on the budget alone, never on the context's length: a query makes the same number whatever it can see.
    /// </summary>
    private static int[] ListedParams(int[] dense, long listLength, int budget, int blockSize)
    {
        int seqQ = dense[1], seqKV = dense[2], causal = dense[5], kvOffset = dense[7];
        if (budget <= 0 || !IsPowerOfTwo(blockSize)) throw new ArgumentOutOfRangeException(nameof(budget), $"a key list needs a budget above 0 and a block size that is a power of two; got {budget} and {blockSize}");
        if (causal == 0) throw new ArgumentException("a key list is for causal attention: the keys past a query's last one are dropped by the causal mask");
        if (listLength < (long)seqQ * budget) throw new ArgumentException($"the key list has {listLength} entries, {seqQ} queries with a budget of {budget} need {(long)seqQ * budget}");
        if (kvOffset < 0 || (long)kvOffset + seqQ > seqKV) throw new ArgumentException($"queries at positions {kvOffset} to {(long)kvOffset + seqQ - 1} attend up to themselves, but only {seqKV} keys are there");
        var p = new int[18];
        dense.CopyTo(p, 0);
        p[2] = checked((budget + 1) * blockSize - 1);
        p[15] = budget; p[16] = BitOperations.Log2((uint)blockSize); p[17] = seqKV - 1;
        return p;
    }

    private void DispatchListed<T>(ArrayView1D<float, Stride1D.Dense> Q, ArrayView1D<T, Stride1D.Dense> K, ArrayView1D<T, Stride1D.Dense> V, ArrayView1D<float, Stride1D.Dense> output,
        ArrayView1D<float, Stride1D.Dense> sinks, ArrayView1D<int, Stride1D.Dense> p, ArrayView1D<float, Stride1D.Dense> list, int queries, int steps, int headDim)
        where T : unmanaged, INumber<T>
    {
        ArrayView<Vec4LoadMatMul.F4> Vec4<TV>(ArrayView1D<TV, Stride1D.Dense> v) where TV : unmanaged => v.BaseView.Cast<Vec4LoadMatMul.F4>();
        if (UseRegister(headDim))
        {
            int perWarp = 32 / (headDim / RegTileD);
            var config = new KernelConfig((queries + perWarp - 1) / perWarp, 32);
            if (Vec4Views(Q, K, V))
            {
                _registerF32ListedKernel ??= _accelerator.LoadStreamKernel<ArrayView<Vec4LoadMatMul.F4>, ArrayView<Vec4LoadMatMul.F4>, ArrayView<Vec4LoadMatMul.F4>,
                    ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<int, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>>(FusedAttentionPerQueryRegisterF32ListedImpl);
                _registerF32ListedKernel(config, Vec4(Q), Vec4(K), Vec4(V), output, sinks, p, list);
                LastListedKernel = "register-f32";
                return;
            }
            Load(_registerListedKernels, FusedAttentionPerQueryRegisterListedImpl<T>)(config, Q, K, V, output, sinks, p, list);
            LastListedKernel = "register";
            return;
        }
        if (UseLaneSplit(headDim))
        {
            int perGroup = LsGroup / (headDim / RegTileD);
            var config = new KernelConfig((queries + perGroup - 1) / perGroup, LsGroup);
            if (EnableLaneSplitVec4 && Vec4Views(Q, K, V))
            {
                _laneSplitF32ListedKernel ??= _accelerator.LoadStreamKernel<ArrayView<Vec4LoadMatMul.F4>, ArrayView<Vec4LoadMatMul.F4>, ArrayView<Vec4LoadMatMul.F4>,
                    ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<int, Stride1D.Dense>, int, ArrayView1D<float, Stride1D.Dense>>(FusedAttentionLaneSplitF32ListedImpl);
                _laneSplitF32ListedKernel(config, Vec4(Q), Vec4(K), Vec4(V), output, sinks, p, steps, list);
                LastListedKernel = "lanes-f32";
                return;
            }
            if (!_laneSplitListedKernels.TryGetValue(typeof(T), out var ls))
                _laneSplitListedKernels[typeof(T)] = ls = _accelerator.LoadStreamKernel<ArrayView1D<float, Stride1D.Dense>, ArrayView1D<T, Stride1D.Dense>, ArrayView1D<T, Stride1D.Dense>,
                    ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<int, Stride1D.Dense>, int, ArrayView1D<float, Stride1D.Dense>>(FusedAttentionLaneSplitListedImpl<T>);
            ((Action<KernelConfig, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<T, Stride1D.Dense>, ArrayView1D<T, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>,
                ArrayView1D<float, Stride1D.Dense>, ArrayView1D<int, Stride1D.Dense>, int, ArrayView1D<float, Stride1D.Dense>>)ls)(config, Q, K, V, output, sinks, p, steps, list);
            LastListedKernel = "lanes";
            return;
        }
        if (headDim > PQSharedFloats || _accelerator.AcceleratorType == AcceleratorType.WebGL)
            throw new NotSupportedException($"attention over a key list needs shared memory and heads of at most {PQSharedFloats}; this is {_accelerator.AcceleratorType} with heads of {headDim}");
        int group = PerQueryGroup(headDim);
        Load(_perQueryListedKernels, FusedAttentionPerQueryStridedListedImpl<T>)(new KernelConfig((queries + group - 1) / group, group), Q, K, V, output, sinks, p, list);
        LastListedKernel = "per-query";

        Action<KernelConfig, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<T, Stride1D.Dense>, ArrayView1D<T, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>,
            ArrayView1D<float, Stride1D.Dense>, ArrayView1D<int, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>> Load(Dictionary<Type, object> kernels,
            Action<ArrayView1D<float, Stride1D.Dense>, ArrayView1D<T, Stride1D.Dense>, ArrayView1D<T, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>,
                ArrayView1D<float, Stride1D.Dense>, ArrayView1D<int, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>> kernel)
        {
            if (!kernels.TryGetValue(typeof(T), out var k)) kernels[typeof(T)] = k = _accelerator.LoadStreamKernel(kernel);
            return (Action<KernelConfig, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<T, Stride1D.Dense>, ArrayView1D<T, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>,
                ArrayView1D<float, Stride1D.Dense>, ArrayView1D<int, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>>)k;
        }
    }
}
