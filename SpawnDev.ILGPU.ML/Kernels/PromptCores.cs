using ILGPU;
using ILGPU.Runtime;

namespace SpawnDev.ILGPU.ML.Kernels;

using FV = ArrayView1D<float, Stride1D.Dense>;
using Attend = Action<KernelConfig, ArrayView1D<float, Stride1D.Dense>, ArrayView<uint>, ArrayView<uint>, ArrayView1D<float, Stride1D.Dense>, int, int, int, int, int, float>;

/// <summary>
/// A prompt's attention over an fp16 K/V store on CUDA's tensor cores, for both engines: <see cref="MmaDirectHeads"/> for many keys, <see cref="MmaFlashHeads"/> for few.
/// </summary>
internal sealed class PromptCores
{
    /// <summary>The kernels that read the store straight into registers: true for every prompt, false for none, null: where they are faster. Env GGUF_ATTN_DIRECT=1 / 0.</summary>
    internal static bool? Direct = Environment.GetEnvironmentVariable("GGUF_ATTN_DIRECT") switch { "1" => true, "0" => false, _ => null };
    /// <summary>The values are added up in fp32 (true) or fp16 (false) whatever <see cref="FusedDequantMatMul.Rounding"/> says; null: as it says. For measurements.</summary>
    internal static bool? ExactSums;
    /// <summary>Attentions that ran on <see cref="MmaDirectHeads"/>.</summary>
    internal static long DirectCalls;

    private readonly Accelerator _acc;
    private readonly Dictionary<(int HeadDim, bool Turing, bool Direct, bool Exact), Attend> _loaded = new(), _eight = new();
    public PromptCores(Accelerator accelerator) => _acc = accelerator;

    /// <summary>The card has the instructions and there is a kernel for this head width.</summary>
    public static bool Takes(Accelerator accelerator, int headDim) => MmaFlashHeads.RowsOf(headDim) > 0 && CudaCaps.TuringTensorCores(accelerator);

    // by the keys a query sees on average. MEASURED (RTX 4070, tools/llm-bench/prompt_cores_bench.cs, 2026-12-31): 1,024 queries behind 3,072 keys 1,487 -> 1,036 us (Qwen3 4B), 922 -> 668 (Gemma 4 E4B), with fp32 sums 1,298 and 851; 256 behind none 47 -> 54. Not on Turing (RTX 2060): 2,721 -> 3,210 and 1,831 -> 1,853 us
    private static bool DirectFaster(int headDim, int R, int p, int window, bool exact) => Math.Min(window, p + R / 2) >= (headDim <= 128 ? 384 : exact ? 1200 : 512);

    /// <summary>The same over a store in 8 bits (<see cref="KVCachePrecision.Q8"/>), always on <see cref="MmaDirectHeads"/>.</summary>
    public void RunEight(FV q, ArrayView<uint> k, ArrayView<uint> v, FV output, int R, int H, int kvH, int headDim, int p, int window, float scale)
    {
        bool turing = !CudaCaps.TensorCores(_acc) || FusedDequantMatMul.ForceSm75Mma, exact = ExactSums ?? FusedDequantMatMul.Rounding == ProductRounding.Exact;
        if (!_eight.TryGetValue((headDim, turing, true, exact), out var kernel))
            _eight[(headDim, turing, true, exact)] = kernel = _acc.LoadStreamKernel<FV, ArrayView<uint>, ArrayView<uint>, FV, int, int, int, int, int, float>((headDim, turing, exact) switch
            {
                (64, false, false) => MmaDirectHeads.EightD64, (64, false, true) => MmaDirectHeads.EightD64Exact, (64, true, false) => MmaDirectHeads.EightD64Sm75, (64, true, true) => MmaDirectHeads.EightD64ExactSm75,
                (128, false, false) => MmaDirectHeads.EightD128, (128, false, true) => MmaDirectHeads.EightD128Exact, (128, true, false) => MmaDirectHeads.EightD128Sm75, (128, true, true) => MmaDirectHeads.EightD128ExactSm75,
                (256, false, false) => MmaDirectHeads.EightD256, (256, false, true) => MmaDirectHeads.EightD256Exact, (256, true, false) => MmaDirectHeads.EightD256Sm75, (256, true, true) => MmaDirectHeads.EightD256ExactSm75,
                (512, false, false) => MmaDirectHeads.EightD512, (512, false, true) => MmaDirectHeads.EightD512Exact, (512, true, false) => MmaDirectHeads.EightD512Sm75, (512, true, true) => MmaDirectHeads.EightD512ExactSm75,
                _ => throw new ArgumentOutOfRangeException(nameof(headDim), $"no tensor-core attention for heads of {headDim}"),
            });
        int rows = MmaDirectHeads.RowsOf(headDim); kernel(new KernelConfig((R + rows - 1) / rows * H, MmaDirectHeads.ThreadsOf(headDim)), q, k, v, output, R, H, kvH, p, window, (float)(scale * 1.4426950408889634)); DirectCalls++;
    }

    /// <summary>R queries (H heads each) behind p keys. The values are added up in fp16, as llama.cpp does, or in fp32 (<see cref="ProductRounding.Exact"/>, and always in <see cref="MmaFlashHeads"/>).</summary>
    public void Run(FV q, ArrayView<uint> k, ArrayView<uint> v, FV output, int R, int H, int kvH, int headDim, int p, int window, float scale)
    {
        bool turing = !CudaCaps.TensorCores(_acc) || FusedDequantMatMul.ForceSm75Mma, exact = ExactSums ?? FusedDequantMatMul.Rounding == ProductRounding.Exact, direct = Direct ?? (!turing && DirectFaster(headDim, R, p, window, exact)); exact &= direct;
        if (!_loaded.TryGetValue((headDim, turing, direct, exact), out var kernel))
            _loaded[(headDim, turing, direct, exact)] = kernel = _acc.LoadStreamKernel<FV, ArrayView<uint>, ArrayView<uint>, FV, int, int, int, int, int, float>(direct
                ? (headDim, turing, exact) switch
                {
                    (64, false, false) => MmaDirectHeads.KernelD64, (64, false, true) => MmaDirectHeads.KernelD64Exact, (64, true, false) => MmaDirectHeads.KernelD64Sm75, (64, true, true) => MmaDirectHeads.KernelD64ExactSm75,
                    (128, false, false) => MmaDirectHeads.KernelD128, (128, false, true) => MmaDirectHeads.KernelD128Exact, (128, true, false) => MmaDirectHeads.KernelD128Sm75, (128, true, true) => MmaDirectHeads.KernelD128ExactSm75,
                    (256, false, false) => MmaDirectHeads.KernelD256, (256, false, true) => MmaDirectHeads.KernelD256Exact, (256, true, false) => MmaDirectHeads.KernelD256Sm75, (256, true, true) => MmaDirectHeads.KernelD256ExactSm75,
                    (512, false, false) => MmaDirectHeads.KernelD512, (512, false, true) => MmaDirectHeads.KernelD512Exact, (512, true, false) => MmaDirectHeads.KernelD512Sm75, (512, true, true) => MmaDirectHeads.KernelD512ExactSm75,
                    _ => throw new ArgumentOutOfRangeException(nameof(headDim), $"no tensor-core attention for heads of {headDim}"),
                }
                : (headDim, turing) switch
                {
                    (64, false) => MmaFlashHeads.KernelD64, (64, _) => MmaFlashHeads.KernelD64Sm75, (128, false) => MmaFlashHeads.KernelD128, (128, _) => MmaFlashHeads.KernelD128Sm75,
                    (256, false) => MmaFlashHeads.KernelD256, (256, _) => MmaFlashHeads.KernelD256Sm75, (512, false) => MmaFlashHeads.KernelD512, (512, _) => MmaFlashHeads.KernelD512Sm75,
                    _ => throw new ArgumentOutOfRangeException(nameof(headDim), $"no tensor-core attention for heads of {headDim}"),
                });
        int rows = direct ? MmaDirectHeads.RowsOf(headDim) : MmaFlashHeads.RowsOf(headDim);
        kernel(new KernelConfig((R + rows - 1) / rows * H, direct ? MmaDirectHeads.ThreadsOf(headDim) : MmaFlashHeads.Threads), q, k, v, output, R, H, kvH, p, window, (float)(scale * 1.4426950408889634));
        if (direct) DirectCalls++;
    }
}
