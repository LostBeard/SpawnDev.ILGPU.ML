using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.GGUF;

namespace SpawnDev.ILGPU.ML.Kernels;

using FV = ArrayView1D<float, Stride1D.Dense>;

// A prompt's feed-forward: gate and up in one product whose tiles hold the same columns of both, so that act(gate) * up is written and the two never reach memory. They are the largest matrices a feed-forward writes: 256 rows of
// Gemma 4 E2B are 25 MB a layer, written once and read once more by the activation.
public partial class FusedDequantMatMul
{
    /// <summary>Prompts compute a feed-forward's activation inside the product (CUDA with tensor cores), and so does a token where its rows run on packed dot products (<see cref="TryPackedGatedRow"/>). Env GGUF_GATED_PRODUCTS=0 is the A/B; read when a session is made and at every product.</summary>
    public static bool GatedProducts = Environment.GetEnvironmentVariable("GGUF_GATED_PRODUCTS") != "0";

    /// <summary>For <see cref="GGUF.StepFusion"/>: the types a gate and an up matrix may have to be joined with their activation; null where nothing is.</summary>
    internal static Func<string, GGMLType?>? GatedTypes(Accelerator accelerator, Func<string, GGMLType?> typeOf)
        => GatedProducts && accelerator.AcceleratorType == AcceleratorType.Cuda && CudaCaps.TuringTensorCores(accelerator)
            ? name => typeOf(name) is GGMLType.Q4_K or GGMLType.Q5_K or GGMLType.Q6_K or GGMLType.Q8_0 or GGMLType.Q4_0 ? typeOf(name) : null
            : GatedProducts && accelerator.AcceleratorType == AcceleratorType.WebGPU && (PackedRows ?? PacksByItself(accelerator)) ? name => typeOf(name) is GGMLType.Q4_K or GGMLType.Q4_0 ? typeOf(name) : null : null;

    /// <summary>
    /// output [M, N] = act(input wGate^T) * (input wUp^T) for matrices [N, K] of one type, in the kernel the two products would take by themselves, with the same numbers. False, and nothing launched, where it does not apply: one row, a
    /// type or size without such a kernel. A tile holds 64 columns of each matrix.
    /// </summary>
    internal bool ForwardGated(FV input, ArrayView1D<byte, Stride1D.Dense> wGate, ArrayView1D<byte, Stride1D.Dense> wUp, GGMLType type, FV output, int M, int K, int N, GateKind gate)
        => GatedProducts && RoundAll == 0 && _accelerator.AcceleratorType == AcceleratorType.Cuda && M > RowsMax && gate != GateKind.None && (TryFewOfQ40(input, wGate, output, M, K, N, type, wUp, gate) || TryRestOfQ40(input, wGate, output, M, K, N, type, wUp, gate) || TryRows8Of8(input, wGate, output, M, K, N, type, wUp, gate) || TryPacked16(input, wGate, output, M, K, N, type, wUp, gate) || TryAct16(input, wGate, output, M, K, N, type, wUp, gate));
}
