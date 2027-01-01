using ILGPU;
using ILGPU.Runtime;
using System.Runtime.CompilerServices;

namespace SpawnDev.ILGPU.ML.Kernels;

// A decode step on CUDA where every head has K and V of its own and is 64 wide (SmolLM2 1.7B: 32 of them, 786 MB of K and V behind 4,000 tokens). A chunk of 64 keys is then 16 KB, a quarter of what it is for heads of 128 that four queries share,
// and the groups of FusedAttentionKernel.LongSteps.cs, with their barriers and their four rows, do not keep the memory busy with it. Here a warp has a chunk to itself: eight lanes a key, 16 keys a lane. The sums of the dot products go through the
// warp by halves (each lane ends up with two whole scores), the weights come back the same way, and nothing goes through shared memory. Results are laid out as those of the other kernels, and the same kernel merges them.
public partial class FusedAttentionKernel
{
    /// <summary>CUDA: a step of one token over heads of 64 that share no keys runs a warp a chunk of 64 keys (stores of 16 bits), at every length. Env GGUF_ATTN_OWN_KEYS=0 is the A/B.
    /// MEASURED 2026-12-31 (RTX 4070, SmolLM2 1.7B Q4_K_M, recorded steps in a cache of 8,192): behind 4,000 tokens 96.7 -> 72.6 us a layer (451 GB/s of K and V), 183.4 -> 203.2 tokens a second; behind 256 tokens, against the chunks of 16 keys, 15.9 -> 8.0 us, 296.6 -> 316.0.</summary>
    internal static bool OwnKeySteps = Environment.GetEnvironmentVariable("GGUF_ATTN_OWN_KEYS") != "0";
    /// <summary>Attentions of this instance that ran on it (tests).</summary>
    internal long OwnKeyCalls { get; private set; }
    private const int OwnKeyThreads = 32;

    private bool OwnKeysFit(int nHeads, int kvHeads, int seqQ, int headDim, int values) => OwnKeySteps && seqQ == 1 && nHeads == kvHeads && values == 8 && headDim == 64 && LongStepFits(headDim / values);

    private static void OwnKeysImpl<TWord, TKeys>(ArrayView<F4> Q, ArrayView<W16> K, ArrayView<W16> V, ArrayView1D<float, Stride1D.Dense> partials, ArrayView1D<int, Stride1D.Dense> p, int sliceFirst, int chunks,
        int together, int wanted) where TWord : struct, IStoreWord where TKeys : struct, IKeyOrder
        => OwnKeysBody<TWord, TKeys>(Q, K, V, partials, p, partials, chunks, wanted);
    private static void OwnKeysListedImpl<TWord>(ArrayView<F4> Q, ArrayView<W16> K, ArrayView<W16> V, ArrayView1D<float, Stride1D.Dense> partials, ArrayView1D<int, Stride1D.Dense> p,
        ArrayView1D<float, Stride1D.Dense> list, int sliceFirst, int chunks, int together, int wanted) where TWord : struct, IStoreWord
        => OwnKeysBody<TWord, ListedKeys>(Q, K, V, partials, p, list, chunks, wanted);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void OwnKeysBody<TWord, TKeys>(ArrayView<F4> Q, ArrayView<W16> K, ArrayView<W16> V, ArrayView1D<float, Stride1D.Dense> partials, ArrayView1D<int, Stride1D.Dense> p,
        ArrayView1D<float, Stride1D.Dense> list, int chunks, int wanted) where TWord : struct, IStoreWord where TKeys : struct, IKeyOrder
    {
        int BH = p[0], D = p[3], causal = p[5], window = p[6], firstPos = p[7], kvFirst = p[13]; float scale = Interop.IntAsFloat((uint)p[4]);
        int keyBudget = TKeys.Param(p, 15), keyShift = TKeys.Param(p, 16), lastSlot = TKeys.Param(p, 17), steps = TKeys.Steps(p[2], firstPos + 1), blocks = TKeys.Blocks(keyBudget, keyShift, firstPos);
        // all heads of a chunk, then the next chunk: with the heads of a token side by side in the store, neighbouring groups read neighbouring memory (2 % on the kernel of LongSteps)
        int head = Grid.IdxX % BH, chunk = Grid.IdxX / BH, firstStep = chunk * StKeys, keys = IntrinsicMath.Min(steps - firstStep, StKeys), last = firstStep + keys - 1;
        if (keys <= 0) return;
        int words = D / TWord.Values(), tokenWords = kvFirst == 1 ? BH * words : words, headAt = head * (kvFirst == 1 ? words : p[10] / TWord.Values());
        int lane = Group.IdxX, col = lane & 7, own = (lane >> 3) * 16, from = firstStep + own; bool four = (lane & 4) != 0, two = (lane & 2) != 0, one = (lane & 1) != 0;

        // 1. the lane's part of 16 dot products, one word of each key; then the lanes of a key trade halves of them, three times
        int qAt = head * (D / 4) + 2 * col; F4 q0 = Q.AsAligned16()[qAt], q1 = Q.AsAligned16()[qAt + 1];
        W16 k0 = K.AsAligned16()[At<TKeys>(list, keyShift, blocks, firstPos, from, last, lastSlot, tokenWords, headAt + col, 0)]; W16 k1 = K.AsAligned16()[At<TKeys>(list, keyShift, blocks, firstPos, from, last, lastSlot, tokenWords, headAt + col, 1)]; W16 k2 = K.AsAligned16()[At<TKeys>(list, keyShift, blocks, firstPos, from, last, lastSlot, tokenWords, headAt + col, 2)]; W16 k3 = K.AsAligned16()[At<TKeys>(list, keyShift, blocks, firstPos, from, last, lastSlot, tokenWords, headAt + col, 3)];
        W16 k4 = K.AsAligned16()[At<TKeys>(list, keyShift, blocks, firstPos, from, last, lastSlot, tokenWords, headAt + col, 4)]; W16 k5 = K.AsAligned16()[At<TKeys>(list, keyShift, blocks, firstPos, from, last, lastSlot, tokenWords, headAt + col, 5)]; W16 k6 = K.AsAligned16()[At<TKeys>(list, keyShift, blocks, firstPos, from, last, lastSlot, tokenWords, headAt + col, 6)]; W16 k7 = K.AsAligned16()[At<TKeys>(list, keyShift, blocks, firstPos, from, last, lastSlot, tokenWords, headAt + col, 7)];
        W16 k8 = K.AsAligned16()[At<TKeys>(list, keyShift, blocks, firstPos, from, last, lastSlot, tokenWords, headAt + col, 8)]; W16 k9 = K.AsAligned16()[At<TKeys>(list, keyShift, blocks, firstPos, from, last, lastSlot, tokenWords, headAt + col, 9)]; W16 k10 = K.AsAligned16()[At<TKeys>(list, keyShift, blocks, firstPos, from, last, lastSlot, tokenWords, headAt + col, 10)]; W16 k11 = K.AsAligned16()[At<TKeys>(list, keyShift, blocks, firstPos, from, last, lastSlot, tokenWords, headAt + col, 11)];
        W16 k12 = K.AsAligned16()[At<TKeys>(list, keyShift, blocks, firstPos, from, last, lastSlot, tokenWords, headAt + col, 12)]; W16 k13 = K.AsAligned16()[At<TKeys>(list, keyShift, blocks, firstPos, from, last, lastSlot, tokenWords, headAt + col, 13)]; W16 k14 = K.AsAligned16()[At<TKeys>(list, keyShift, blocks, firstPos, from, last, lastSlot, tokenWords, headAt + col, 14)]; W16 k15 = K.AsAligned16()[At<TKeys>(list, keyShift, blocks, firstPos, from, last, lastSlot, tokenWords, headAt + col, 15)];
        F4 d0 = new F4 { A = OneDot<TWord>(k0, q0, q1), B = OneDot<TWord>(k1, q0, q1), C = OneDot<TWord>(k2, q0, q1), D = OneDot<TWord>(k3, q0, q1) };
        F4 d1 = new F4 { A = OneDot<TWord>(k4, q0, q1), B = OneDot<TWord>(k5, q0, q1), C = OneDot<TWord>(k6, q0, q1), D = OneDot<TWord>(k7, q0, q1) };
        F4 d2 = new F4 { A = OneDot<TWord>(k8, q0, q1), B = OneDot<TWord>(k9, q0, q1), C = OneDot<TWord>(k10, q0, q1), D = OneDot<TWord>(k11, q0, q1) };
        F4 d3 = new F4 { A = OneDot<TWord>(k12, q0, q1), B = OneDot<TWord>(k13, q0, q1), C = OneDot<TWord>(k14, q0, q1), D = OneDot<TWord>(k15, q0, q1) };
        F4 a = AddOther(four ? d2 : d0, four ? d0 : d2, 4), b = AddOther(four ? d3 : d1, four ? d1 : d3, 4);
        F4 c = AddOther(two ? b : a, two ? a : b, 2);
        float s0 = (one ? c.C : c.A) + Warp.ShuffleXor(one ? c.A : c.C, 1), s1 = (one ? c.D : c.B) + Warp.ShuffleXor(one ? c.B : c.D, 1);

        // 2. two keys a lane: their scores, the max of the warp, the weights and their sum
        int key = own + (four ? 8 : 0) + (two ? 4 : 0) + (one ? 2 : 0);
        s0 = Seen(key < keys, causal, TKeys.Key(list, 0, keyShift, blocks, firstPos, IntrinsicMath.Min(firstStep + key, last)), firstPos, window) ? s0 * scale : -1e30f;
        s1 = Seen(key + 1 < keys, causal, TKeys.Key(list, 0, keyShift, blocks, firstPos, IntrinsicMath.Min(firstStep + key + 1, last)), firstPos, window) ? s1 * scale : -1e30f;
        float most = MathF.Max(s0, s1); for (int off = 16; off > 0; off >>= 1) most = MathF.Max(most, Warp.ShuffleXor(most, off));
        s0 = most > -1e29f ? IntrinsicMath.Fast.Exp(s0 - most) : 0f; s1 = most > -1e29f ? IntrinsicMath.Fast.Exp(s1 - most) : 0f;
        float sum = s0 + s1; for (int off = 16; off > 0; off >>= 1) sum += Warp.ShuffleXor(sum, off);

        // 3. the weights of the lane's 16 keys, back the same way; V; the four lanes of a word add up their sums. A key past the last one weighs nothing
        float o0 = Warp.ShuffleXor(s0, 1), o1 = Warp.ShuffleXor(s1, 1); F4 e = new F4 { A = one ? o0 : s0, B = one ? o1 : s1, C = one ? s0 : o0, D = one ? s1 : o1 };
        F4 f = OfOther(e, 2), g0 = two ? f : e, g1 = two ? e : f, h0 = OfOther(g0, 4), h1 = OfOther(g1, 4), w0 = four ? h0 : g0, w1 = four ? h1 : g1, w2 = four ? g0 : h0, w3 = four ? g1 : h1;
        F4 x = default, y = default; bool asked = col < wanted / TWord.Values();
        if (asked)
        {
            W16 v0 = V.AsAligned16()[At<TKeys>(list, keyShift, blocks, firstPos, from, last, lastSlot, tokenWords, headAt + col, 0)]; W16 v1 = V.AsAligned16()[At<TKeys>(list, keyShift, blocks, firstPos, from, last, lastSlot, tokenWords, headAt + col, 1)]; W16 v2 = V.AsAligned16()[At<TKeys>(list, keyShift, blocks, firstPos, from, last, lastSlot, tokenWords, headAt + col, 2)]; W16 v3 = V.AsAligned16()[At<TKeys>(list, keyShift, blocks, firstPos, from, last, lastSlot, tokenWords, headAt + col, 3)];
            W16 v4 = V.AsAligned16()[At<TKeys>(list, keyShift, blocks, firstPos, from, last, lastSlot, tokenWords, headAt + col, 4)]; W16 v5 = V.AsAligned16()[At<TKeys>(list, keyShift, blocks, firstPos, from, last, lastSlot, tokenWords, headAt + col, 5)]; W16 v6 = V.AsAligned16()[At<TKeys>(list, keyShift, blocks, firstPos, from, last, lastSlot, tokenWords, headAt + col, 6)]; W16 v7 = V.AsAligned16()[At<TKeys>(list, keyShift, blocks, firstPos, from, last, lastSlot, tokenWords, headAt + col, 7)];
            W16 v8 = V.AsAligned16()[At<TKeys>(list, keyShift, blocks, firstPos, from, last, lastSlot, tokenWords, headAt + col, 8)]; W16 v9 = V.AsAligned16()[At<TKeys>(list, keyShift, blocks, firstPos, from, last, lastSlot, tokenWords, headAt + col, 9)]; W16 v10 = V.AsAligned16()[At<TKeys>(list, keyShift, blocks, firstPos, from, last, lastSlot, tokenWords, headAt + col, 10)]; W16 v11 = V.AsAligned16()[At<TKeys>(list, keyShift, blocks, firstPos, from, last, lastSlot, tokenWords, headAt + col, 11)];
            W16 v12 = V.AsAligned16()[At<TKeys>(list, keyShift, blocks, firstPos, from, last, lastSlot, tokenWords, headAt + col, 12)]; W16 v13 = V.AsAligned16()[At<TKeys>(list, keyShift, blocks, firstPos, from, last, lastSlot, tokenWords, headAt + col, 13)]; W16 v14 = V.AsAligned16()[At<TKeys>(list, keyShift, blocks, firstPos, from, last, lastSlot, tokenWords, headAt + col, 14)]; W16 v15 = V.AsAligned16()[At<TKeys>(list, keyShift, blocks, firstPos, from, last, lastSlot, tokenWords, headAt + col, 15)];
            AddOne<TWord>(v0, w0.A, ref x, ref y); AddOne<TWord>(v1, w0.B, ref x, ref y); AddOne<TWord>(v2, w0.C, ref x, ref y); AddOne<TWord>(v3, w0.D, ref x, ref y);
            AddOne<TWord>(v4, w1.A, ref x, ref y); AddOne<TWord>(v5, w1.B, ref x, ref y); AddOne<TWord>(v6, w1.C, ref x, ref y); AddOne<TWord>(v7, w1.D, ref x, ref y);
            AddOne<TWord>(v8, w2.A, ref x, ref y); AddOne<TWord>(v9, w2.B, ref x, ref y); AddOne<TWord>(v10, w2.C, ref x, ref y); AddOne<TWord>(v11, w2.D, ref x, ref y);
            AddOne<TWord>(v12, w3.A, ref x, ref y); AddOne<TWord>(v13, w3.B, ref x, ref y); AddOne<TWord>(v14, w3.C, ref x, ref y); AddOne<TWord>(v15, w3.D, ref x, ref y);
        }
        x = AddOther(x, x, 8); y = AddOther(y, y, 8); x = AddOther(x, x, 16); y = AddOther(y, y, 16);
        int at = (head * chunks + chunk) * (D + 2);
        if (lane < 8 && asked) { Put(partials, at + 8 * col, x); Put(partials, at + 8 * col + 4, y); }
        if (lane == 0) { partials[at + D] = most; partials[at + D + 1] = sum; }
    }

    // the word of the lane's key i, 0 to 15, in a store
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static int At<TKeys>(ArrayView1D<float, Stride1D.Dense> list, int keyShift, int blocks, int firstPos, int from, int last, int lastSlot, int tokenWords, int at, int i) where TKeys : struct, IKeyOrder
        => KeyAt<TKeys>(list, 0, keyShift, blocks, firstPos, IntrinsicMath.Min(from + i, last), lastSlot, tokenWords, at);
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static float OneDot<TWord>(W16 word, F4 q0, F4 q1) where TWord : struct, IStoreWord => Dot(q0, TWord.First(word)) + Dot(q1, TWord.Second(word));
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void AddOne<TWord>(W16 v, float w, ref F4 x, ref F4 y) where TWord : struct, IStoreWord { x = AddTimes(x, TWord.First(v), w); y = AddTimes(y, TWord.Second(v), w); }
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static F4 OfOther(F4 x, int off) => new F4 { A = Warp.ShuffleXor(x.A, off), B = Warp.ShuffleXor(x.B, off), C = Warp.ShuffleXor(x.C, off), D = Warp.ShuffleXor(x.D, off) };
    /// <summary>What this lane keeps and what the lane <paramref name="off"/> away gives for it.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static F4 AddOther(F4 keep, F4 give, int off) { var o = OfOther(give, off); return new F4 { A = keep.A + o.A, B = keep.B + o.B, C = keep.C + o.C, D = keep.D + o.D }; }
}
