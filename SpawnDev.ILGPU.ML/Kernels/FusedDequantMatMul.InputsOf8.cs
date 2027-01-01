using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.GGUF;

namespace SpawnDev.ILGPU.ML.Kernels;

using FV = ArrayView1D<float, Stride1D.Dense>;

public partial class FusedDequantMatMul
{
    /// <summary>
    /// For measurements of quality only: with <see cref="Int8ActGemv"/> the inputs of Q4_0, Q5_K and Q8_0 products are rounded to 8 bits too, any number of rows, and the product is the exact one of the rounded rows. llama.cpp's CUDA kernels round
    /// the inputs of every quantized type so (q8_1); <see cref="Int8ActGemv"/> by itself does it for Q4_K and Q6_K, so a Q4_0 file measured with it came out as exact as without (2026-12-31).
    /// A prompt's rows of Q4_K and Q6_K too where there are no int8 tensor cores: <see cref="Int8ActGemm"/> needs an RTX 40 card, and on an RTX 2060 a measurement without this rounded the single tokens only and called that llama.cpp's way.
    /// </summary>
    internal static bool Int8ActOthers;
    /// <summary>How many products of each type had their inputs rounded by <see cref="Int8ActOthers"/>.</summary>
    internal static readonly Dictionary<GGMLType, int> RoundedInputs = new();
    /// <summary>
    /// For measurements of quality only: the yardstick for llama.cpp's rounding without any kernel of ours that rounds. The inputs of every quantized product are rounded as ggml's q8_1 (1: of several rows, 2: of single rows, 3: both), and no launch
    /// takes two products at once, so that none is left out; the exact kernels do the rest. <see cref="RoundedInputs"/> counts.
    /// </summary>
    internal static int RoundAll;
    private bool RoundsInputs(GGMLType type, int M) => RoundAll != 0 && (RoundAll & (M > 1 ? 1 : 2)) != 0 && type is not (GGMLType.F32 or GGMLType.F16 or GGMLType.BF16) || Int8ActOthers && Int8ActGemv && (type is GGMLType.Q4_0 or GGMLType.Q5_K or GGMLType.Q8_0 or GGMLType.Q8_0G || M > 1 && type is GGMLType.Q4_K or GGMLType.Q6_K && !CudaCaps.TensorCores(_accelerator));
    private MemoryBuffer1D<uint, Stride1D.Dense>? _roundedInput;
    private Action<Index1D, FV, FV>? _roundInput;

    private FV WithRoundedInput(FV input, long values, GGMLType type)
    {
        var rounded = GrowScratch(ref _roundedInput, values).View.SubView(0, values).Cast<uint, float>(); RoundedInputs[type] = RoundedInputs.GetValueOrDefault(type) + 1;
        (_roundInput ??= _accelerator.LoadAutoGroupedStreamKernel<Index1D, FV, FV>(RoundInputImpl))((int)(values / 32), input.SubView(0, values), rounded); return rounded;
    }

    // ggml's q8_1: 32 values share the step largest / 127, halves away from zero
    private static void RoundInputImpl(Index1D block, FV x, FV rounded)
    {
        long at = (long)(int)block * 32; float most = 0f; for (int i = 0; i < 32; i++) most = MathF.Max(most, MathF.Abs(x[at + i])); float d = most / 127f;
        for (int i = 0; i < 32; i++) { float v = 0f; if (d > 0f) { float t = x[at + i] / d; v = (int)(t + (t >= 0f ? .5f : -.5f)) * d; } rounded[at + i] = v; }
    }
}
