using ILGPU;
using ILGPU.Runtime;

namespace SpawnDev.ILGPU.ML.Kernels;

using FV = ArrayView1D<float, Stride1D.Dense>;
using AttendListed = Action<KernelConfig, ArrayView1D<float, Stride1D.Dense>, ArrayView<uint>, ArrayView<uint>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int, int, int, int, int, int, float>;

public partial class FusedAttentionKernel
{
    /// <summary>
    /// A prompt's attention over a list of key blocks (Qwen4) on CUDA's tensor cores (<see cref="MmaListedHeads"/>), for heads of 256 over an fp16 store: the heads of a position that share keys read them together. null = from
    /// <see cref="ListedCoresMinQueries"/> queries on, unless <see cref="FlashPrompts"/> is false; true: for any number; false: never. Env GGUF_ATTN_LISTED_CORES. Queries and weights are rounded to fp16, as in <see cref="FlashPrompts"/>.
    /// </summary>
    public static bool? ListedCores = Environment.GetEnvironmentVariable("GGUF_ATTN_LISTED_CORES") switch { "1" => true, "0" => false, _ => null };
    /// <summary>Fewer queries than this (the steps that write an answer) stay on the kernels before.</summary>
    public static int ListedCoresMinQueries = 9;
    /// <summary>Attentions that ran on this kernel.</summary>
    public long ListedCoresCalls { get; private set; }
    private readonly Dictionary<bool, AttendListed> _listedCores = new();

    private bool TryListedCores<T>(FV Q, ArrayView1D<T, Stride1D.Dense> K, ArrayView1D<T, Stride1D.Dense> V, FV output, FV list, int nHeads, int kvHeads, int seqQ, int seqKV, int headDim, int window, int kvOffset, float scale,
        int budget, int blockSize, bool seqMajor, long storeKeys) where T : unmanaged
    {
        if (ListedCores == false || ListedCores == null && (FlashPrompts == false || seqQ < ListedCoresMinQueries) || typeof(T) != typeof(global::ILGPU.Half) || headDim != MmaListedHeads.HeadDim || !seqMajor || nHeads / kvHeads > MmaListedHeads.MostSharing) return false;
        if (window < seqKV || seqKV > storeKeys || !CudaCaps.TuringTensorCores(_accelerator)) return false;
        if (((((IContiguousArrayView)K.BaseView).IndexInBytes | ((IContiguousArrayView)V.BaseView).IndexInBytes) & 15) != 0) return false;     // it reads 16 bytes at a time
        bool turing = !CudaCaps.TensorCores(_accelerator) || FusedDequantMatMul.ForceSm75Mma;
        if (!_listedCores.TryGetValue(turing, out var kernel))
            _listedCores[turing] = kernel = _accelerator.LoadStreamKernel<FV, ArrayView<uint>, ArrayView<uint>, FV, FV, int, int, int, int, int, int, float>(turing ? MmaListedHeads.KernelD256Sm75 : MmaListedHeads.KernelD256);
        kernel(new KernelConfig((seqQ * kvHeads + MmaListedHeads.Units - 1) / MmaListedHeads.Units, MmaListedHeads.Threads), Q, K.BaseView.Cast<uint>(), V.BaseView.Cast<uint>(), output, list, seqQ, nHeads, kvHeads, kvOffset,
            budget, System.Numerics.BitOperations.Log2((uint)blockSize), (float)(scale * 1.4426950408889634));
        LastListedKernel = "cores"; ListedCoresCalls++;
        return true;
    }
}
