using ILGPU;
using ILGPU.Runtime;
using ILGPU.Algorithms;
using System.Numerics;

namespace SpawnDev.ILGPU.ML.Kernels;

// The attention on the processor (Velocity). A group is eight queries of one head, a lane each: keys and values are read once for all of them, and what belongs to a query (its numbers, its sums) stands beside the others' in shared
// memory, so a load of it is one vector. No lane waits for another, and no sum goes across lanes. Eight keys a step, so that a sum is loaded and stored once for eight keys.
public partial class FusedAttentionKernel
{
    /// <summary>The processor's own attention kernel (default on; tests and comparisons turn it off; environment variable GGUF_PROCESSOR_ATTENTION=0).</summary>
    public static bool EnableProcessorAttention = Environment.GetEnvironmentVariable("GGUF_PROCESSOR_ATTENTION") != "0";
    /// <summary>A kernel of its own for a single query, the step of a chat model (default on; tests and comparisons turn it off; environment variable GGUF_PROCESSOR_ONE_QUERY=0).</summary>
    public static bool EnableProcessorOneQuery = Environment.GetEnvironmentVariable("GGUF_PROCESSOR_ONE_QUERY") != "0";
    private const int PrQueries = 8, PrMostHead = 512;
    private Action<KernelConfig, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ProcessorSizes>? _processorF32, _processorOneF32;
    private Action<KernelConfig, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<ushort, Stride1D.Dense>, ArrayView1D<ushort, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ProcessorSizes>? _processorBF16, _processorF16, _processorOneBF16, _processorOneF16;

    // Keys and values as the 16 bits they are: ILGPU's conversion of a BFloat16 made this kernel five to thirteen times slower on Velocity (12-28, ILGPU 5.4.101).
    private interface IStored<T> where T : unmanaged { static abstract float Of(T stored); }
    private struct AsIs : IStored<float> { public static float Of(float stored) => stored; }
    private struct OfBF16 : IStored<ushort> { public static float Of(ushort stored) => Interop.IntAsFloat((uint)stored << 16); }
    private struct OfF16 : IStored<ushort> { public static float Of(ushort stored) => InterleavedRows.Scale(stored); }

    // The sizes as arguments: of a number read from a buffer Velocity does not know that all lanes have the same one, nor of an address made of it.
    // Public because ILGPU makes a type around it.
    /// <summary>The sizes and switches of one launch of the processor's attention kernel; not for use from outside.</summary>
    [System.ComponentModel.EditorBrowsable(System.ComponentModel.EditorBrowsableState.Never)]
    public struct ProcessorSizes
    {
#pragma warning disable CS1591
        public int Heads, Queries, Keys, Width, Causal, Window, From, Shared, Sinks, Stride, OutBySeq, QBySeq, KvBySeq; public float Scale;
#pragma warning restore CS1591
    }

    private bool UseProcessor<T>(int headDim) => (typeof(T) == typeof(float) || typeof(T) == typeof(BFloat16) || typeof(T) == typeof(global::ILGPU.Half)) && EnableProcessorAttention && _accelerator.AcceleratorType == AcceleratorType.Velocity && headDim <= PrMostHead;

    private void DispatchProcessor<T>(ArrayView1D<float, Stride1D.Dense> Q, ArrayView1D<T, Stride1D.Dense> K, ArrayView1D<T, Stride1D.Dense> V, ArrayView1D<float, Stride1D.Dense> output,
        ArrayView1D<float, Stride1D.Dense> sinks, int[] p, int heads, int seqQ, int seqKV) where T : unmanaged, INumber<T>
    {
        var sizes = new ProcessorSizes { Heads = p[0], Queries = p[1], Keys = seqKV, Width = p[3], Scale = BitConverter.Int32BitsToSingle(p[4]), Causal = p[5], Window = p[6], From = p[7], Shared = p[8], Sinks = p[9], Stride = p[10], OutBySeq = p[11], QBySeq = p[12], KvBySeq = p[13] };
        bool one = seqQ == 1 && EnableProcessorOneQuery && sizes.Width % PrQueries == 0 && _accelerator.WarpSize == PrQueries;
        var groups = new KernelConfig(checked(heads * ((seqQ + PrQueries - 1) / PrQueries)), PrQueries);
        if (typeof(T) == typeof(float)) (one ? _processorOneF32 ??= _accelerator.LoadStreamKernel<ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ProcessorSizes>(OneQueryImpl<float, AsIs>) : _processorF32 ??= _accelerator.LoadStreamKernel<ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ProcessorSizes>(ProcessorImpl<float, AsIs>))(groups, Q, K.Cast<T, float>(), V.Cast<T, float>(), output, sinks, sizes);
        else
        {
            var kernel = typeof(T) == typeof(BFloat16) ? (one ? _processorOneBF16 ??= _accelerator.LoadStreamKernel<ArrayView1D<float, Stride1D.Dense>, ArrayView1D<ushort, Stride1D.Dense>, ArrayView1D<ushort, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ProcessorSizes>(OneQueryImpl<ushort, OfBF16>) : _processorBF16 ??= _accelerator.LoadStreamKernel<ArrayView1D<float, Stride1D.Dense>, ArrayView1D<ushort, Stride1D.Dense>, ArrayView1D<ushort, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ProcessorSizes>(ProcessorImpl<ushort, OfBF16>))
                : (one ? _processorOneF16 ??= _accelerator.LoadStreamKernel<ArrayView1D<float, Stride1D.Dense>, ArrayView1D<ushort, Stride1D.Dense>, ArrayView1D<ushort, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ProcessorSizes>(OneQueryImpl<ushort, OfF16>) : _processorF16 ??= _accelerator.LoadStreamKernel<ArrayView1D<float, Stride1D.Dense>, ArrayView1D<ushort, Stride1D.Dense>, ArrayView1D<ushort, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ProcessorSizes>(ProcessorImpl<ushort, OfF16>));
            kernel(groups, Q, K.Cast<T, ushort>(), V.Cast<T, ushort>(), output, sinks, sizes);
        }
    }

    private static void ProcessorImpl<T, TStored>(ArrayView1D<float, Stride1D.Dense> Q, ArrayView1D<T, Stride1D.Dense> K, ArrayView1D<T, Stride1D.Dense> V, ArrayView1D<float, Stride1D.Dense> output,
        ArrayView1D<float, Stride1D.Dense> sinks, ProcessorSizes p) where T : unmanaged where TStored : struct, IStored<T>
    {
        int BH = p.Heads, SQ = p.Queries, SKV = p.Keys, D = p.Width, causal = p.Causal, window = p.Window, sinkCount = p.Sinks; float scale = p.Scale;
        int groups = (SQ + PrQueries - 1) / PrQueries, bh = Grid.IdxX / groups, first = (Grid.IdxX - bh * groups) * PrQueries, lane = Group.IdxX;
        bool active = first + lane < SQ; int sq = active ? first + lane : first, qPos = p.From + sq;       // lanes past the last query do its work again and store nothing
        int hBase = (bh * SQ + sq) * D, sBase = (sq * BH + bh) * D, qBase = p.QBySeq == 1 ? sBase : hBase, oBase = p.OutBySeq == 1 ? sBase : hBase;
        int head = (bh / p.Shared) * (p.KvBySeq == 1 ? D : p.Stride), token = p.KvBySeq == 1 ? (BH / p.Shared) * D : D;
        // the keys that any query of the group sees: a causal one none after itself, and none a window or more before it
        int keys = causal != 0 ? Math.Min(SKV, p.From + Math.Min(first + PrQueries, SQ)) : SKV, start = causal != 0 ? Math.Max(0, p.From + first - window + 1) : 0;
        var q = SharedMemory.Allocate<float>(PrMostHead * PrQueries); var acc = SharedMemory.Allocate<float>(PrMostHead * PrQueries);
        for (int d = 0; d < D; d++) { q[d * PrQueries + lane] = Q[qBase + d]; acc[d * PrQueries + lane] = 0f; }
        float most = -1e10f, sum = 0f;
        for (int key = start; key < keys; key += 8)
        {
            int n0 = key, n1 = Math.Min(key + 1, keys - 1), n2 = Math.Min(key + 2, keys - 1), n3 = Math.Min(key + 3, keys - 1), n4 = Math.Min(key + 4, keys - 1), n5 = Math.Min(key + 5, keys - 1), n6 = Math.Min(key + 6, keys - 1), n7 = Math.Min(key + 7, keys - 1);
            int k0 = head + n0 * token, k1 = head + n1 * token, k2 = head + n2 * token, k3 = head + n3 * token, k4 = head + n4 * token, k5 = head + n5 * token, k6 = head + n6 * token, k7 = head + n7 * token;
            float s0 = 0f, s1 = 0f, s2 = 0f, s3 = 0f, s4 = 0f, s5 = 0f, s6 = 0f, s7 = 0f;
            for (int d = 0; d < D; d++)
            {
                float of = q[d * PrQueries + lane];
                s0 = float.MultiplyAddEstimate(of, TStored.Of(K[k0 + d]), s0); s1 = float.MultiplyAddEstimate(of, TStored.Of(K[k1 + d]), s1); s2 = float.MultiplyAddEstimate(of, TStored.Of(K[k2 + d]), s2); s3 = float.MultiplyAddEstimate(of, TStored.Of(K[k3 + d]), s3); s4 = float.MultiplyAddEstimate(of, TStored.Of(K[k4 + d]), s4); s5 = float.MultiplyAddEstimate(of, TStored.Of(K[k5 + d]), s5); s6 = float.MultiplyAddEstimate(of, TStored.Of(K[k6 + d]), s6); s7 = float.MultiplyAddEstimate(of, TStored.Of(K[k7 + d]), s7);
            }
            s0 = Seen(s0 * scale, n0, key + 0, keys, qPos, causal, window); s1 = Seen(s1 * scale, n1, key + 1, keys, qPos, causal, window); s2 = Seen(s2 * scale, n2, key + 2, keys, qPos, causal, window); s3 = Seen(s3 * scale, n3, key + 3, keys, qPos, causal, window); s4 = Seen(s4 * scale, n4, key + 4, keys, qPos, causal, window); s5 = Seen(s5 * scale, n5, key + 5, keys, qPos, causal, window); s6 = Seen(s6 * scale, n6, key + 6, keys, qPos, causal, window); s7 = Seen(s7 * scale, n7, key + 7, keys, qPos, causal, window);
            float top = MathF.Max(most, MathF.Max(MathF.Max(MathF.Max(s0, s1), MathF.Max(s2, s3)), MathF.Max(MathF.Max(s4, s5), MathF.Max(s6, s7)))), less = IntrinsicMath.Fast.Exp(most - top);
            s0 = IntrinsicMath.Fast.Exp(s0 - top); s1 = IntrinsicMath.Fast.Exp(s1 - top); s2 = IntrinsicMath.Fast.Exp(s2 - top); s3 = IntrinsicMath.Fast.Exp(s3 - top); s4 = IntrinsicMath.Fast.Exp(s4 - top); s5 = IntrinsicMath.Fast.Exp(s5 - top); s6 = IntrinsicMath.Fast.Exp(s6 - top); s7 = IntrinsicMath.Fast.Exp(s7 - top);
            most = top; sum = sum * less + (((s0 + s1) + (s2 + s3)) + ((s4 + s5) + (s6 + s7)));
            for (int d = 0; d < D; d++)
            {
                float a = acc[d * PrQueries + lane] * less;
                a = float.MultiplyAddEstimate(s0, TStored.Of(V[k0 + d]), a); a = float.MultiplyAddEstimate(s1, TStored.Of(V[k1 + d]), a); a = float.MultiplyAddEstimate(s2, TStored.Of(V[k2 + d]), a); a = float.MultiplyAddEstimate(s3, TStored.Of(V[k3 + d]), a); a = float.MultiplyAddEstimate(s4, TStored.Of(V[k4 + d]), a); a = float.MultiplyAddEstimate(s5, TStored.Of(V[k5 + d]), a); a = float.MultiplyAddEstimate(s6, TStored.Of(V[k6 + d]), a); a = float.MultiplyAddEstimate(s7, TStored.Of(V[k7 + d]), a);
                acc[d * PrQueries + lane] = a;
            }
        }
        float rest = 1f;
        if (sinkCount > 0)
        {
            float sink = sinks[bh % sinkCount], top = MathF.Max(most, sink); rest = IntrinsicMath.Fast.Exp(most - top);
            sum = sum * rest + IntrinsicMath.Fast.Exp(sink - top);
        }
        float by = rest / (sum + 1e-10f);
        if (active) for (int d = 0; d < D; d++) output[oBase + d] = acc[d * PrQueries + lane] * by;
    }

    // One query: a group is a head, and the lanes share the width. Eight keys a step, whose sums are brought together so that lane i has the score of key i: one softmax step for all eight. Then each lane adds the values of its part of the width.
    private static void OneQueryImpl<T, TStored>(ArrayView1D<float, Stride1D.Dense> Q, ArrayView1D<T, Stride1D.Dense> K, ArrayView1D<T, Stride1D.Dense> V, ArrayView1D<float, Stride1D.Dense> output,
        ArrayView1D<float, Stride1D.Dense> sinks, ProcessorSizes p) where T : unmanaged where TStored : struct, IStored<T>
    {
        int BH = p.Heads, SKV = p.Keys, D = p.Width, causal = p.Causal, window = p.Window, sinkCount = p.Sinks, bh = Grid.IdxX, lane = Group.IdxX, qPos = p.From, own = bh * D; float scale = p.Scale;
        int head = (bh / p.Shared) * (p.KvBySeq == 1 ? D : p.Stride), token = p.KvBySeq == 1 ? (BH / p.Shared) * D : D;
        int keys = causal != 0 ? Math.Min(SKV, qPos + 1) : SKV, start = causal != 0 ? Math.Max(0, qPos - window + 1) : 0;
        var acc = SharedMemory.Allocate<float>(PrMostHead);
        for (int d = 0; d < D; d += PrQueries) acc[d + lane] = 0f;
        float most = -1e10f, sum = 0f;
        for (int key = start; key < keys; key += 8)
        {
            int last = keys - 1, k0 = head + key * token, k1 = head + Math.Min(key + 1, last) * token, k2 = head + Math.Min(key + 2, last) * token, k3 = head + Math.Min(key + 3, last) * token, k4 = head + Math.Min(key + 4, last) * token, k5 = head + Math.Min(key + 5, last) * token, k6 = head + Math.Min(key + 6, last) * token, k7 = head + Math.Min(key + 7, last) * token;
            float s0 = 0f, s1 = 0f, s2 = 0f, s3 = 0f, s4 = 0f, s5 = 0f, s6 = 0f, s7 = 0f;
            for (int d = 0; d < D; d += PrQueries)
            {
                float of = Q[own + d + lane];
                s0 = float.MultiplyAddEstimate(TStored.Of(K[k0 + d + lane]), of, s0);
                s1 = float.MultiplyAddEstimate(TStored.Of(K[k1 + d + lane]), of, s1);
                s2 = float.MultiplyAddEstimate(TStored.Of(K[k2 + d + lane]), of, s2);
                s3 = float.MultiplyAddEstimate(TStored.Of(K[k3 + d + lane]), of, s3);
                s4 = float.MultiplyAddEstimate(TStored.Of(K[k4 + d + lane]), of, s4);
                s5 = float.MultiplyAddEstimate(TStored.Of(K[k5 + d + lane]), of, s5);
                s6 = float.MultiplyAddEstimate(TStored.Of(K[k6 + d + lane]), of, s6);
                s7 = float.MultiplyAddEstimate(TStored.Of(K[k7 + d + lane]), of, s7);
            }
            float score = Both(Both(Both(s0, s1, lane, 1), Both(s2, s3, lane, 1), lane, 2), Both(Both(s4, s5, lane, 1), Both(s6, s7, lane, 1), lane, 2), lane, 4);
            score = Seen(score * scale, Math.Min(key + lane, last), key + lane, keys, qPos, causal, window);
            float top = MathF.Max(score, Warp.ShuffleXor(score, 1)); top = MathF.Max(top, Warp.ShuffleXor(top, 2)); top = MathF.Max(MathF.Max(top, Warp.ShuffleXor(top, 4)), most);
            float less = IntrinsicMath.Fast.Exp(most - top), share = IntrinsicMath.Fast.Exp(score - top);
            float all = share + Warp.ShuffleXor(share, 1); all += Warp.ShuffleXor(all, 2); all += Warp.ShuffleXor(all, 4);
            most = top; sum = sum * less + all;
            s0 = Warp.Broadcast(share, 0); s1 = Warp.Broadcast(share, 1); s2 = Warp.Broadcast(share, 2); s3 = Warp.Broadcast(share, 3); s4 = Warp.Broadcast(share, 4); s5 = Warp.Broadcast(share, 5); s6 = Warp.Broadcast(share, 6); s7 = Warp.Broadcast(share, 7);
            for (int d = 0; d < D; d += PrQueries)
            {
                float a = acc[d + lane] * less;
                a = float.MultiplyAddEstimate(TStored.Of(V[k0 + d + lane]), s0, a);
                a = float.MultiplyAddEstimate(TStored.Of(V[k1 + d + lane]), s1, a);
                a = float.MultiplyAddEstimate(TStored.Of(V[k2 + d + lane]), s2, a);
                a = float.MultiplyAddEstimate(TStored.Of(V[k3 + d + lane]), s3, a);
                a = float.MultiplyAddEstimate(TStored.Of(V[k4 + d + lane]), s4, a);
                a = float.MultiplyAddEstimate(TStored.Of(V[k5 + d + lane]), s5, a);
                a = float.MultiplyAddEstimate(TStored.Of(V[k6 + d + lane]), s6, a);
                a = float.MultiplyAddEstimate(TStored.Of(V[k7 + d + lane]), s7, a);
                acc[d + lane] = a;
            }
        }
        float rest = 1f;
        if (sinkCount > 0)
        {
            float sink = sinks[bh % sinkCount], top = MathF.Max(most, sink); rest = IntrinsicMath.Fast.Exp(most - top);
            sum = sum * rest + IntrinsicMath.Fast.Exp(sink - top);
        }
        float by = rest / (sum + 1e-10f);
        for (int d = 0; d < D; d += PrQueries) output[own + d + lane] = acc[d + lane] * by;
    }

    // Two rows of numbers become one: lanes without the bit get the sum of their pair (this lane and the one across) in a, lanes with it that in b.
    private static float Both(float a, float b, int lane, int bit)
    {
        bool second = (lane & bit) != 0; float here = second ? b : a, across = second ? a : b;
        return here + Warp.ShuffleXor(across, bit);
    }

    // A score, or -1e30 for a key that the query does not see and for one that is there only to fill the eight.
    private static float Seen(float score, int kv, int step, int keys, int qPos, int causal, int window)
    {
        int valid = (1 - (causal & ((qPos - kv) >> 31) & 1)) & ((qPos - window - kv) >> 31) & ((step - keys) >> 31) & 1;
        return score * valid + -1e30f * (1 - valid);
    }
}
