using System.Runtime.CompilerServices;
using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.Tensors;
using FV = ILGPU.Runtime.ArrayView1D<float, ILGPU.Stride1D.Dense>;
using BV = ILGPU.Runtime.ArrayView1D<sbyte, ILGPU.Stride1D.Dense>;

namespace SpawnDev.ILGPU.ML.Kernels;

// The store in 8 bits (KVCachePrecision.Q8), llama.cpp's q8_0: 32 values share a step, the largest of them / 127, kept as a half; a value is a whole number of steps. 8.5 bits a value, 53 % of fp16.
// A block here is 256 values, their 256 bytes and behind them their 8 steps, 272 bytes: 17 words of 16 bytes, so that the attention kernels read it as they read the other stores (FusedAttentionKernel.Q8Word), and a store that grows
// has every token's steps beside its values. A token's row is whole blocks.
public sealed partial class GGUFDecodeKVCache
{
    internal const int EightBitBlock = 256, EightBitBlockBytes = 272;

    /// <summary>Whether a store of these heads can be kept in <see cref="KVCachePrecision.Q8"/>: a token's keys of a block are a multiple of 256 values, a head one of 32, at most 2,048.</summary>
    internal static bool EightBitsFit(int[] kvHeads, int[] headDims) => kvHeads.Zip(headDims).All(b => b.First == 0 || (long)b.First * b.Second % EightBitBlock == 0 && b.Second % 32 == 0 && b.Second <= 2048);
    /// <summary>And whether this accelerator has the kernels that read it: CUDA, OpenCL and WebGPU.</summary>
    internal static bool EightBitsFit(Accelerator accelerator, int[] kvHeads, int[] headDims) => FusedAttentionKernel.ReadsEightBits(accelerator) && EightBitsFit(kvHeads, headDims);
    /// <summary>The bytes of <paramref name="values"/> keys or values, whole rows of tokens.</summary>
    internal static long BytesOf(KVCachePrecision precision, long values) => precision switch { KVCachePrecision.F32 => 4 * values, KVCachePrecision.Q8 => values / EightBitBlock * EightBitBlockBytes, _ => 2 * values };

    private sealed class EightBitStores(GGUFDecodeKVCache cache) : INarrowStores
    {
        private readonly MemoryBuffer1D<sbyte, Stride1D.Dense>?[] _k = new MemoryBuffer1D<sbyte, Stride1D.Dense>?[cache._layers.Length], _v = new MemoryBuffer1D<sbyte, Stride1D.Dense>?[cache._layers.Length];
        private MemoryBuffer1D<sbyte, Stride1D.Dense>? _scratch;
        private Action<KernelConfig, ArrayView<float>, ArrayView<int>>? _round;
        private Action<KernelConfig, ArrayView<float>, ArrayView<float>, ArrayView<int>, ArrayView<int>, int>? _roundBoth;
        private readonly bool _straight = cache._accelerator.AcceleratorType is AcceleratorType.Cuda or AcceleratorType.OpenCL;
        private static long Bytes(long values) => BytesOf(KVCachePrecision.Q8, values);

        public long DeviceBytes => _k.Concat(_v).Distinct().Sum(b => b?.HeldBytes ?? 0) + (_scratch?.LengthInBytes ?? 0);
        public void Allocate(int layer, long values, bool once) { long row = Bytes(cache.RowValues(layer)); _k[layer] = cache.Store<sbyte>(Bytes(values), row); _v[layer] = once ? _k[layer] : cache.Store<sbyte>(Bytes(values), row); }
        public Task ReadAsync(int layer, bool isKey, long at, Memory<byte> into) => Pipelines.PrefixFile.ReadAsync((isKey ? _k : _v)[layer]!.View, Bytes(at), into);
        public void Write(int layer, bool isKey, long at, ReadOnlySpan<byte> from) => Pipelines.PrefixFile.Write((isKey ? _k : _v)[layer]!.View, Bytes(at), from);
        public Tensor Wrap(int layer, bool isKey, int[] shape, string name) => Tensor.FromBlocks((isKey ? _k : _v)[layer]!.View, TensorDataType.Int8, shape, name);
        public Task WidenAsync(int layer, bool isKey, FV to) => throw new NotSupportedException("a store in 8 bits is read where it lies");

        public async Task WriteAsync(int layer, FV k, FV v, long at, long count)
        {
            long to = Bytes(at), bytes = Bytes(count); int blocks = checked((int)(count / EightBitBlock)); bool once = _v[layer] == _k[layer]; BV kTo = _k[layer]!.View.SubView(to, bytes), vTo = _v[layer]!.View.SubView(to, bytes);
            if (_straight && !once)
            {
                (_roundBoth ??= cache._accelerator.LoadStreamKernel<ArrayView<float>, ArrayView<float>, ArrayView<int>, ArrayView<int>, int>(RoundBothImpl))(new KernelConfig(2 * blocks, EightBitBlock / 4), k.SubView(0, count).BaseView, v.SubView(0, count).BaseView, Ints(kTo), Ints(vTo), blocks); return;
            }
            _round ??= cache._accelerator.LoadStreamKernel<ArrayView<float>, ArrayView<int>>(RoundImpl); var config = new KernelConfig(blocks, EightBitBlock / 4);
            if (_straight) { _round(config, k.SubView(0, count).BaseView, Ints(kTo)); return; }
            // browsers: into a scratch, whose place never changes, then a copy, as the 16-bit stores
            var scratch = (_scratch ??= cache._accelerator.Allocate1D<sbyte>(Bytes(Enumerable.Range(0, cache._layers.Length).Max(cache.RowValues) * cache._maxSeqLen))).View.SubView(0, bytes);
            _round(config, k.SubView(0, count).BaseView, Ints(scratch)); await cache.CaptureSafeCopy(kTo, scratch).ConfigureAwait(false); if (once) return;
            _round(config, v.SubView(0, count).BaseView, Ints(scratch)); await cache.CaptureSafeCopy(vTo, scratch).ConfigureAwait(false);
        }
        private static ArrayView<int> Ints(BV bytes) => bytes.BaseView.Cast<int>();
        public void Dispose() { foreach (var b in _k.Concat(_v).Distinct()) b?.Dispose(); _scratch?.Dispose(); }
    }

    private struct Rounded { public int Codes, Steps; }

    // A group a block, each thread four of its values. Rounded as ggml rounds: the step is the largest value of 32 / 127, the codes come from that step, the half beside them is the rounded one.
    private static void RoundImpl(ArrayView<float> from, ArrayView<int> to)
    {
        int at = Grid.IdxX * EightBitBlock + 4 * Group.IdxX; var r = RoundFour(from[at], from[at + 1], from[at + 2], from[at + 3]); Put(to, Grid.IdxX, r);
    }
    private static void RoundBothImpl(ArrayView<float> k, ArrayView<float> v, ArrayView<int> kTo, ArrayView<int> vTo, int blocks)
    {
        bool key = Grid.IdxX < blocks; int block = key ? Grid.IdxX : Grid.IdxX - blocks, at = block * EightBitBlock + 4 * Group.IdxX; float a, b, c, d;
        if (key) { a = k[at]; b = k[at + 1]; c = k[at + 2]; d = k[at + 3]; } else { a = v[at]; b = v[at + 1]; c = v[at + 2]; d = v[at + 3]; }
        var r = RoundFour(a, b, c, d); if (key) Put(kTo, block, r); else Put(vTo, block, r);
    }
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void Put(ArrayView<int> to, int block, Rounded r) { int at = block * (EightBitBlockBytes / 4), tid = Group.IdxX; to[at + tid] = r.Codes; if (tid < 4) to[at + EightBitBlock / 4 + tid] = r.Steps; }
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Rounded RoundFour(float a, float b, float c, float d)
    {
        var top = SharedMemory.Allocate<float>(EightBitBlock / 4); int tid = Group.IdxX;
        top[tid] = IntrinsicMath.Max(IntrinsicMath.Max(IntrinsicMath.Abs(a), IntrinsicMath.Abs(b)), IntrinsicMath.Max(IntrinsicMath.Abs(c), IntrinsicMath.Abs(d))); Group.Barrier();
        float step = Most(top, tid >> 3) / 127f, by = step != 0f ? 1f / step : 0f; Rounded r;
        r.Codes = Code(a * by) | Code(b * by) << 8 | Code(c * by) << 16 | Code(d * by) << 24;
        int pair = 2 * (tid & 3); r.Steps = HalfBits(Most(top, pair) / 127f) | HalfBits(Most(top, pair + 1) / 127f) << 16; return r;
    }
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static float Most(ArrayView<float> top, int of32)
    {
        int i = 8 * of32; return IntrinsicMath.Max(IntrinsicMath.Max(IntrinsicMath.Max(top[i], top[i + 1]), IntrinsicMath.Max(top[i + 2], top[i + 3])), IntrinsicMath.Max(IntrinsicMath.Max(top[i + 4], top[i + 5]), IntrinsicMath.Max(top[i + 6], top[i + 7])));
    }
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static int Code(float steps) => (int)(steps + (steps >= 0f ? 0.5f : -0.5f)) & 0xFF;
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static int HalfBits(float v) => (int)Interop.FloatAsInt(PrecisionConvert.ConvertFromSingle<global::ILGPU.Half>(IntrinsicMath.Min(v, 65504f)));
}
