using ILGPU;
using ILGPU.Runtime;
using FV = ILGPU.Runtime.ArrayView1D<float, ILGPU.Stride1D.Dense>;

namespace SpawnDev.ILGPU.ML.Kernels;

/// <summary>
/// A prompt's attention over a K/V store of 16 bits a value, [key][K/V head][value], where no tensor cores are to be had: in the browser. A group takes 32 queries (the rows of a block times the heads that share a K/V head) and walks the
/// keys 64 at a time: scores, weights over the largest score so far, values. A thread scores 4 queries x 8 keys and sums 8 x 8 values (16 x 8 of heads of 256), so it fetches a value for every four products; the kernels before staged keys
/// and values in group memory and fetched five for every four. Keys and values are read as they are stored, queries and weights stay fp32.
/// <para>MEASURED (trials in WGSL, Chrome, RTX 4070, 2026-12-31; 512 rows behind 1,280, 32 heads of 128 on 8): before 4,600 us, this form 2,110. The sums lie in the output between tiles: in registers they cost 7 to 16 %. 16 or 64 queries a
/// group, 32 or 128 keys, blocks of 8 x 8 or 4 x 4 scores: all slower.</para>
/// <para>PAIRS (2027-01-01): what those trials ran into was the number of loads, in Chrome 16 words a clock and unit beside 128 products. With queries and weights in pairs of fp16 a word serves twice as many products, and then larger
/// blocks pay: 8 x 8 scores, 16 x 8 sums a thread. The same attention on an RTX 4070: 2,702 -> 2,001 us; heads of 256 (8 on 1) 1,712 -> 1,152, heads of 64 (32 on 32) 1,722 -> 1,176. Blocks of 16 x 8: twice as long. Queries in fp16 are as exact as the keys they meet, and the tensor-core kernels round them too (<see cref="PromptCores"/>). Trials: tools/browser-probes/attention_forms.js.</para>
/// <para>THE OUTPUT of the kernels in pairs is a view of fours (2027-01-01). Between tiles a thread's 128 sums lie there, and the compiler must see that a row begins at a multiple of four: with a view offset it knows nothing of, the same kernel in Chrome took
/// 1,908 instead of 1,750 us on an RTX 4070 (bf16 store 1,942, 1,717), 5,408 instead of 4,892 on an RTX 2060.</para>
/// <para>HEADS OF 512 (the global layers of Gemma 4 E2B and E4B, 2027-01-01) sum 32 x 8 values a thread: trials in Chrome on an RTX 2060, 512 rows behind 3,072, 8 heads on 1: 14,567 us, 16 x 8 with 256 keys 18,000, 16 x 16 26,333. Heads of 256 lose with 32 x 8
/// (1,558 -> 2,117).</para>
/// </summary>
internal static partial class PromptAttention
{
    /// <summary>null: on every GPU where tensor cores do not take the attention (CUDA over fp16); true: before them too; false: never. Env GGUF_PROMPT_ATTENTION.</summary>
    public static bool? Enabled = Environment.GetEnvironmentVariable("GGUF_PROMPT_ATTENTION") switch { "1" => true, "0" => false, _ => null };
    /// <summary>A group takes 32 queries, and those that are not there cost as much as others: shorter prompts stay where they were.</summary>
    public static int MinQueries = 32;
    /// <summary>The same for heads of <paramref name="headDim"/>: twice as many for heads of 256 (RTX 4070 in Chrome, 8 heads on 1: 32 rows 0.84 to 0.93 times as fast, 64 rows 0.95, 256 rows 1.8; RTX 2060 ahead from 64 on).
    /// <para>Heads of 512 in Chrome (8 on 1, behind 2,000 tokens, against the kernels before): in pairs 64 rows 0.52 times as fast on an RTX 4070 and 1.21 on an RTX 2060, 128 rows 1.09 and 2.1, 512 rows behind 3,072 2.5 and 3.2; in fp32 128 rows 0.64 and 1.36, 256 rows
    /// behind none 1.35 and 2.2. On CUDA without tensor cores (RTX 2060) 128 rows 0.62 to 0.73, 256 rows 1.18, 512 rows 1.13 to 1.33.</para></summary>
    internal static int LeastFor(Accelerator accelerator, int headDim) => MinQueries * (headDim <= 128 ? 1 : headDim <= 256 ? 2 : InPairs(accelerator) ? 4 : 8);
    public const int Queries = 32, Keys = 64, Threads = 64;
    private const float Nothing = -1e30f;
    /// <summary>Weights are at most 1; times this they keep their eleven bits in fp16 down to 1.9E-9. The sums carry the factor until they are divided by the sum of the weights.</summary>
    private const float WeightScale = 32768f;
    private static uint Pair(float a, float b) => (uint)Interop.FloatAsInt((global::ILGPU.Half)a) | ((uint)Interop.FloatAsInt((global::ILGPU.Half)b) << 16);
    private static float First(uint w) => (float)Interop.IntAsFloat((ushort)w);
    private static float Second(uint w) => (float)Interop.IntAsFloat((ushort)(w >> 16));

    /// <summary>Two values of 16 bits in a word. <see cref="Up"/>: what a value read here must be multiplied by; it goes into the other factor.</summary>
    internal interface IPair { static abstract float Low(uint w); static abstract float High(uint w); static abstract float Up(); }
    /// <summary>fp16: sign, exponent and mantissa moved to their places in an fp32 give the value times 2^-112, without a conversion. (Values below 6.1E-5 may be read as zero.)</summary>
    internal readonly struct Fp16 : IPair
    {
        public static float Low(uint w) => Interop.IntAsFloat((uint)((int)(w << 16) >> 3) & 0x8FFFE000u);
        public static float High(uint w) => Interop.IntAsFloat((uint)((int)w >> 3) & 0x8FFFE000u);
        public static float Up() => 5192296858534827628530496329220096f;
    }
    internal readonly struct Bf16 : IPair
    {
        public static float Low(uint w) => Interop.IntAsFloat(w << 16);
        public static float High(uint w) => Interop.IntAsFloat(w & 0xFFFF0000u);
        public static float Up() => 1f;
    }
    /// <summary>fp16 converted by the card: for the kernels in pairs, which need fp16 anyway. No factor for every value read (RTX 4070: 1,708 -> 1,617 us).</summary>
    internal readonly struct Card16 : IPair
    {
        public static float Low(uint w) => First(w);
        public static float High(uint w) => Second(w);
        public static float Up() => 1f;
    }
    /// <summary>Whether the query at <paramref name="to"/> (-1: none) sees the key: one comparison, no lower bound to keep for each query (RTX 4070 in Chrome: 1,750 -> 1,675 us).</summary>
    private static bool Seen(int key, int to, int window) => (uint)(to - key) < (uint)window;
    private static float Most(float a, float b) => MathF.Max(a, b);
    private static float Most(float a, float b, float c, float d) => MathF.Max(MathF.Max(a, b), MathF.Max(c, d));
    private static float Weight(float score, float most) => score <= -1e29f ? 0f : IntrinsicMath.Fast.Exp(score - most);

    /// <summary>Whether these kernels take this attention. The queries are the last <paramref name="R"/> of the keys.</summary>
    public static bool Takes<T>(Accelerator accelerator, int headDim, int H, int kvH) where T : unmanaged =>
        Enabled != false && accelerator.AcceleratorType is AcceleratorType.WebGPU or AcceleratorType.Cuda or AcceleratorType.OpenCL
        && (typeof(T) == typeof(global::ILGPU.Half) || typeof(T) == typeof(BFloat16)) && headDim is 64 or 128 or 256 or 512 && H % kvH == 0 && H / kvH <= Queries && accelerator.MaxGroupSize.X >= Threads;

    /// <summary>Queries and weights in pairs of fp16: null: in the browser, where the device has fp16 (loads are the limit there); true, false: everywhere, nowhere. Env GGUF_PROMPT_PAIRS.</summary>
    public static bool? Pairs = Environment.GetEnvironmentVariable("GGUF_PROMPT_PAIRS") switch { "1" => true, "0" => false, _ => null };
    internal static bool InPairs(Accelerator accelerator) => Pairs ?? accelerator is global::SpawnDev.ILGPU.WebGPU.WebGPUAccelerator { Backend.HasShaderF16: true };

    private const int PackThreads = 64, PackWords = 8;
    /// <summary>The queries as fp16, two in a word; what fp16 does not hold becomes its largest value.</summary>
    private static void PackQueries(FV q, ArrayView<uint> to, int words)
    {
        for (int i = 0; i < PackWords; i++)
        {
            int at = (Grid.IdxX * PackWords + i) * PackThreads + Group.IdxX; if (at >= words) return;
            to[at] = Pair(MathF.Max(-65504f, MathF.Min(65504f, q[2 * at])), MathF.Max(-65504f, MathF.Min(65504f, q[2 * at + 1])));
        }
    }

    internal interface IHasScratch { long ReleaseScratch(); }
    /// <summary>The kernels for one head width and one type of store, and the room for the queries in pairs.</summary>
    internal sealed class Blocks<T> : IDisposable, IHasScratch where T : unmanaged
    {
        private readonly Accelerator _acc; private readonly int _headDim; private MemoryBuffer1D<uint, Stride1D.Dense>? _packed;
        private Action<KernelConfig, FV, ArrayView<uint>, ArrayView<uint>, FV, int, int, int, int, int, float>? _plain;
        private Action<KernelConfig, ArrayView<uint>, ArrayView<uint>, ArrayView<uint>, ArrayView<F4>, int, int, int, int, int, float>? _pairs; private Action<KernelConfig, FV, ArrayView<uint>, int>? _pack;
        public Blocks(Accelerator accelerator, int headDim) { _acc = accelerator; _headDim = headDim; }

        // groups of 32 threads (heads of 64 and 128) pay when there are enough of them: RTX 4070, heads of 128: 64 groups 0.88 to 0.93 times as fast as those of 64 threads, 128 groups 0.98 to 1.12, 256 groups 1.17; heads of 64: 32 groups 0.98 to 1.09, 64 groups 1.03 to 1.12. Heads of 256: from four rows on
        private bool PairsPay(int R, int H, int kvH) => Pairs == true || _headDim > 128 || Launch(R, H, kvH).GridDim.X >= _headDim;
        /// <summary>R queries (H heads each) behind p keys.</summary>
        public void Run(FV q, ArrayView<uint> keys, ArrayView<uint> values, FV output, int R, int H, int kvH, int p, int window, float scale)
        {
            if (!InPairs(_acc) || !PairsPay(R, H, kvH) || (((IContiguousArrayView)output.BaseView).IndexInBytes & 15) != 0) { (_plain ??= Load<T>(_acc, _headDim))(Launch(R, H, kvH), q, keys, values, output, R, H, kvH, p, window, scale); return; }
            int words = checked((int)((long)R * H * _headDim / 2));
            if (_packed == null || _packed.Length < words) { _packed?.Dispose(); _packed = null; _packed = _acc.Allocate1D<uint>(words); }      // (ILGPU releases it after the launches that still use it)
            var packed = _packed.View.SubView(0, words).BaseView;
            (_pack ??= _acc.LoadStreamKernel<FV, ArrayView<uint>, int>(PackQueries))(new((words + PackThreads * PackWords - 1) / (PackThreads * PackWords), PackThreads), q, packed, words);
            (_pairs ??= LoadPairs(_acc, _headDim))(Launch(R, H, kvH, _headDim > 128 ? 64 : 32), packed, keys, values, output.BaseView.SubView(0, (long)R * H * _headDim).Cast<F4>(), R, H, kvH, p, window, scale);
        }
        private static Action<KernelConfig, ArrayView<uint>, ArrayView<uint>, ArrayView<uint>, ArrayView<F4>, int, int, int, int, int, float> LoadPairs(Accelerator a, int headDim) => typeof(T) == typeof(BFloat16) ? LoadPairs<Bf16>(a, headDim) : LoadPairs<Card16>(a, headDim);
        private static Action<KernelConfig, ArrayView<uint>, ArrayView<uint>, ArrayView<uint>, ArrayView<F4>, int, int, int, int, int, float> LoadPairs<TPair>(Accelerator a, int headDim) where TPair : struct, IPair =>
            a.LoadStreamKernel<ArrayView<uint>, ArrayView<uint>, ArrayView<uint>, ArrayView<F4>, int, int, int, int, int, float>(headDim switch { 64 => Pairs64<TPair>, 128 => Pairs128<TPair>, 256 => Pairs256<TPair>, _ => Pairs512<TPair> });
        /// <summary>Frees the room for the queries; the next prompt makes it again.</summary>
        public long ReleaseScratch() { long bytes = _packed?.LengthInBytes ?? 0; _packed?.Dispose(); _packed = null; return bytes; }
        public void Dispose() => ReleaseScratch();
    }

    public static Action<KernelConfig, FV, ArrayView<uint>, ArrayView<uint>, FV, int, int, int, int, int, float> Load<T>(Accelerator accelerator, int headDim) where T : unmanaged =>
        typeof(T) == typeof(BFloat16) ? LoadPair<Bf16>(accelerator, headDim) : LoadPair<Fp16>(accelerator, headDim);
    private static Action<KernelConfig, FV, ArrayView<uint>, ArrayView<uint>, FV, int, int, int, int, int, float> LoadPair<TPair>(Accelerator accelerator, int headDim) where TPair : struct, IPair =>
        accelerator.LoadStreamKernel<FV, ArrayView<uint>, ArrayView<uint>, FV, int, int, int, int, int, float>(headDim switch { 64 => D64<TPair>, 128 => D128<TPair>, 256 => D256<TPair>, _ => D512<TPair> });
    public static KernelConfig Launch(int R, int H, int kvH, int threads = Threads) { int rows = Queries / (H / kvH); return new((R + rows - 1) / rows * kvH, threads); }
}
