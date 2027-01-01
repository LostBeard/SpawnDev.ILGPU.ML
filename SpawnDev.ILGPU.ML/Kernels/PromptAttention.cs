using ILGPU;
using ILGPU.Runtime;
using FV = ILGPU.Runtime.ArrayView1D<float, ILGPU.Stride1D.Dense>;

namespace SpawnDev.ILGPU.ML.Kernels;

/// <summary>
/// A prompt's attention over a K/V store of 16 bits a value, [key][K/V head][value], where no tensor cores are to be had: in the browser. A group takes 32 queries (the rows of a block times the heads that share a K/V head) and walks the
/// keys 64 at a time: scores, weights over the largest score so far, values. A thread scores 4 queries x 8 keys and sums 8 x 8 values (16 x 8 of heads of 256), so it fetches a value for every four products; the kernels before staged keys
/// and values in group memory and fetched five for every four. Keys and values are read as they are stored, queries and weights stay fp32.
/// <para>MEASURED (trials in WGSL, Chrome, RTX 4070, 2026-12-31; 512 rows behind 1,280, 32 heads of 128 on 8): before 4,600 us, this form 2,110. The sums lie in the output between tiles: in registers they cost 7 to 16 %. 16 or 64 queries a
/// group, 32 or 128 keys, blocks of 8 x 8 or 4 x 4 scores: all slower, the caches are the limit.</para>
/// </summary>
internal static partial class PromptAttention
{
    /// <summary>null: on every GPU where tensor cores do not take the attention (CUDA over fp16); true: before them too; false: never. Env GGUF_PROMPT_ATTENTION.</summary>
    public static bool? Enabled = Environment.GetEnvironmentVariable("GGUF_PROMPT_ATTENTION") switch { "1" => true, "0" => false, _ => null };
    /// <summary>A group takes 32 queries, and those that are not there cost as much as others: shorter prompts stay where they were.</summary>
    public static int MinQueries = 32;
    /// <summary>The same for heads of <paramref name="headDim"/>: twice as many for heads of 256 (RTX 4070 in Chrome, 8 heads on 1: 32 rows 0.84 to 0.93 times as fast, 64 rows 0.95, 256 rows 1.8; RTX 2060 ahead from 64 on).</summary>
    internal static int LeastFor(int headDim) => headDim > 128 ? 2 * MinQueries : MinQueries;
    public const int Queries = 32, Keys = 64, Threads = 64;
    private const float Nothing = -1e30f;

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
    private static bool Seen(int key, int from, int to) => key > from && key <= to;
    private static float Most(float a, float b) => MathF.Max(a, b);
    private static float Most(float a, float b, float c, float d) => MathF.Max(MathF.Max(a, b), MathF.Max(c, d));
    private static float Weight(float score, float most) => score <= -1e29f ? 0f : IntrinsicMath.Fast.Exp(score - most);

    /// <summary>Whether these kernels take this attention. The queries are the last <paramref name="R"/> of the keys.</summary>
    public static bool Takes<T>(Accelerator accelerator, int headDim, int H, int kvH) where T : unmanaged =>
        Enabled != false && accelerator.AcceleratorType is AcceleratorType.WebGPU or AcceleratorType.Cuda or AcceleratorType.OpenCL
        && (typeof(T) == typeof(global::ILGPU.Half) || typeof(T) == typeof(BFloat16)) && headDim is 64 or 128 or 256 && H % kvH == 0 && H / kvH <= Queries && accelerator.MaxGroupSize.X >= Threads;

    public static Action<KernelConfig, FV, ArrayView<uint>, ArrayView<uint>, FV, int, int, int, int, int, float> Load<T>(Accelerator accelerator, int headDim) where T : unmanaged =>
        typeof(T) == typeof(BFloat16) ? LoadPair<Bf16>(accelerator, headDim) : LoadPair<Fp16>(accelerator, headDim);
    private static Action<KernelConfig, FV, ArrayView<uint>, ArrayView<uint>, FV, int, int, int, int, int, float> LoadPair<TPair>(Accelerator accelerator, int headDim) where TPair : struct, IPair =>
        accelerator.LoadStreamKernel<FV, ArrayView<uint>, ArrayView<uint>, FV, int, int, int, int, int, float>(headDim switch { 64 => D64<TPair>, 128 => D128<TPair>, _ => D256<TPair> });
    public static KernelConfig Launch(int R, int H, int kvH) { int rows = Queries / (H / kvH); return new((R + rows - 1) / rows * kvH, Threads); }
}
