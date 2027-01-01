using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.Tensors;

namespace SpawnDev.ILGPU.ML.Kernels;

// Gemma 4 E2B and E4B: a block takes a row down to 256 values, through a gelu, times the block's part of the per-layer row. Three launches a block for 256 values; here the last two are done where the product adds up its shares.
internal sealed partial class DenseRows
{
    /// <summary>A/B: false = the product, the slice and the gelu stay three launches (env GGUF_DENSE_GATE=0). Read when a session is made.</summary>
    internal static bool GateEnabled = Environment.GetEnvironmentVariable("GGUF_DENSE_GATE") != "0";
    /// <summary>One-row launches made with the gate since the program started (tests).</summary>
    internal static int GatedRuns;

    /// <summary>Which matrices <see cref="GGUF.StepFusion"/> may join with the gate behind them: those that are not quantized, on CUDA (WebGPU: NOT MEASURED). Null: none.</summary>
    internal static Func<string, bool>? Joins(Accelerator accelerator, Func<string, bool> quantized) => GateEnabled && Enabled != false && accelerator.AcceleratorType == AcceleratorType.Cuda ? name => !quantized(name) : null;

    /// <summary>output [N] = gelu(x [K] times w [K, N]) * up [N], with the bits of the product and the GeGLU one after the other. False, and nothing launched, where the kernel does not serve.</summary>
    internal bool TryRunGated(ArrayView1D<float, Stride1D.Dense> x, Tensor w, ArrayView1D<float, Stride1D.Dense> up, ArrayView1D<float, Stride1D.Dense> output, int K, int N, bool tanh)
    {
        if (accelerator.AcceleratorType != AcceleratorType.Cuda || Enabled == false || accelerator.MaxGroupSize.X < Threads || N <= Few || N % 4 != 0 || (long)K * N > int.MaxValue) return false;
        switch (w.DType)
        {
            case TensorDataType.Float32 when (((IContiguousArrayView)w.Data.BaseView).IndexInBytes & 15) == 0: Gate(x, w.Data.SubView(0, (long)K * N).BaseView.Cast<Vec4LoadMatMul.F4>(), up, output, K, N, tanh, _gate32); return true;
            case TensorDataType.Float16 when Takes16(w.HalfData, K, N): Gate(x, w.HalfData.SubView(0, (long)K * N).BaseView.Cast<ulong>(), up, output, K, N, tanh, _gate16); return true;
            case TensorDataType.BFloat16 when Takes16(w.AsView<BFloat16>(), K, N): Gate(x, w.AsView<BFloat16>().SubView(0, (long)K * N).BaseView.Cast<ulong>(), up, output, K, N, tanh, _gateBrain); return true;
            default: return false;
        }
    }

    private sealed class Gated<TW, TRead> where TW : unmanaged where TRead : unmanaged, IQuads<TW> { public Action<KernelConfig, ArrayView1D<float, Stride1D.Dense>, ArrayView<TW>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int, int, int, int>? Tanh, Erf; }
    private readonly Gated<Vec4LoadMatMul.F4, Quads32> _gate32 = new(); private readonly Gated<ulong, Quads16> _gate16 = new(); private readonly Gated<ulong, QuadsBrain> _gateBrain = new();

    private void Gate<TW, TRead>(ArrayView1D<float, Stride1D.Dense> x, ArrayView<TW> w4, ArrayView1D<float, Stride1D.Dense> up, ArrayView1D<float, Stride1D.Dense> output, int K, int N, bool tanh, Gated<TW, TRead> kernels) where TW : unmanaged where TRead : unmanaged, IQuads<TW>
    {
        int parts = Parts(K, N), quads = Threads / parts;
        var kernel = tanh ? kernels.Tanh ??= accelerator.LoadStreamKernel<ArrayView1D<float, Stride1D.Dense>, ArrayView<TW>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int, int, int, int>(GatedKernel<TW, TRead, Gates.GeluTanh>)
                          : kernels.Erf ??= accelerator.LoadStreamKernel<ArrayView1D<float, Stride1D.Dense>, ArrayView<TW>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int, int, int, int>(GatedKernel<TW, TRead, Gates.Gelu>);
        kernel(new KernelConfig((N / 4 + quads - 1) / quads, Threads), x.SubView(0, K), w4, up.SubView(0, N), output.SubView(0, N), K, N / 4, parts, quads); GatedRuns++;
    }

    private static void GatedKernel<TW, TRead, TGate>(ArrayView1D<float, Stride1D.Dense> x, ArrayView<TW> w, ArrayView1D<float, Stride1D.Dense> up, ArrayView1D<float, Stride1D.Dense> output, int K, int N4, int parts, int quads) where TW : unmanaged where TRead : unmanaged, IQuads<TW> where TGate : unmanaged, IGate
    {
        var sums = SharedMemory.Allocate<float>(Threads * 4);
        int tid = Group.IdxX, part = tid / quads, q = Grid.IdxX * quads + tid - part * quads; var s = new Vec4LoadMatMul.F4();
        if (q < N4) s = SumOf<TW, TRead>(x, w, K, N4, part, parts, q);
        sums[4 * tid] = s.A; sums[4 * tid + 1] = s.B; sums[4 * tid + 2] = s.C; sums[4 * tid + 3] = s.D;
        Group.Barrier();
        for (int i = tid; i < 4 * quads; i += Threads)
        {
            int n = Grid.IdxX * quads * 4 + i;
            if (n >= 4 * N4) break;
            float o = 0f;
            for (int p = 0; p < parts; p++) o += sums[4 * p * quads + i];
            output[n] = default(TGate).Of(o, up[n]);
        }
    }
}
