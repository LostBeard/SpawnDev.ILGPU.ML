using ILGPU;
using ILGPU.Algorithms;
using ILGPU.Algorithms.ScanReduceOperations;
using ILGPU.Runtime;
using ILGPU.Runtime.Cuda;
using U4 = SpawnDev.ILGPU.ML.Trellis2.U4;

namespace SpawnDev.ILGPU.ML.Kernels;

using FV = ArrayView1D<float, Stride1D.Dense>;

// Prompts over weights written out as fp16, with the tensor cores' sums in fp16 over 32 products and in fp32 from there (MmaHalf): GeForce cards run fp32 sums at half the rate (NVIDIA Ada GPU Architecture whitepaper, appendix A).
public partial class FusedDequantMatMul
{
    /// <summary>Which kernels multiply fp16 rows with fp16 weights: 0 = sums in fp32 (<see cref="Trellis2.MmaGemm"/>), 1 = sums in fp16 over 32 products, 2 = the same with narrower warp tiles (Turing: with taller groups). Env GGUF_HALF_SUMS.</summary>
    public static int HalfSums = int.TryParse(Environment.GetEnvironmentVariable("GGUF_HALF_SUMS"), out int half) ? half : 0;

    private Action<KernelConfig, FV, ArrayView<uint>, FV, int, int>? _packScaled;
    private readonly Action<KernelConfig, ArrayView1D<U4, Stride1D.Dense>, ArrayView1D<U4, Stride1D.Dense>, FV, FV, int, int, int>?[] _halfSums = new Action<KernelConfig, ArrayView1D<U4, Stride1D.Dense>, ArrayView1D<U4, Stride1D.Dense>, FV, FV, int, int, int>?[4];
    private MemoryBuffer1D<uint, Stride1D.Dense>? _scratchRowScale;

    // output = rows times the fp16 weights in w16
    private void HalfSumProduct(FV input, MemoryBuffer1D<uint, Stride1D.Dense> w16, FV output, int M, int K, int N, bool turing)
    {
        long aWords = (long)M * K / 2; var a16 = GrowScratch(ref _scratchA16, aWords); var scale = GrowScratch(ref _scratchRowScale, M).View.SubView(0, M).Cast<uint, float>();
        (_packScaled ??= _accelerator.LoadStreamKernel<FV, ArrayView<uint>, FV, int, int>(PackScaledImpl))(new KernelConfig(M, 256), input.SubView(0, (long)M * K), a16.View.BaseView, scale, K, HalfTop);
        bool second = HalfSums == 2; int which = (turing ? 2 : 0) + (second ? 1 : 0), tall = turing && second ? 256 : 128;
        var kernel = _halfSums[which] ??= _accelerator.LoadStreamKernel<ArrayView1D<U4, Stride1D.Dense>, ArrayView1D<U4, Stride1D.Dense>, FV, FV, int, int, int>(which switch { 0 => MmaHalf.Product, 1 => MmaHalf.ProductNarrow, 2 => MmaHalf.ProductSm75, _ => MmaHalf.ProductSm75Tall });
        kernel(new KernelConfig((M + tall - 1) / tall * ((N + 127) / 128), second ? 256 : 128), a16.View.SubView(0, aWords).Cast<uint, U4>(), w16.View.SubView(0, (long)N * K / 2).Cast<uint, U4>(), scale, output, M, K, N);
    }

    // A row's largest value comes to lie in [2^HalfTop, 2^(HalfTop + 1)), below 8: 32 products with weights below 255 then stay under fp16's 65,504. Not lower: a sum below 6E-5 loses digits (fp16 steps of 6E-8), and
    // with the largest value at 4 or more such a loss is below 1E-7 of |row| for each 32 products
    private const int HalfTop = 2;

    // a group a row: its largest value, then the row times a power of two, rounded to fp16
    private static void PackScaledImpl(FV x, ArrayView<uint> o, FV scale, int K, int top)
    {
        int m = Grid.IdxX, tid = Group.IdxX, threads = Group.Dimension.X; long row = (long)m * K; float most = 0f;
        for (int k = tid; k < K; k += threads) most = MathF.Max(most, MathF.Abs(x[row + k]));
        most = GroupExtensions.AllReduce<float, MaxFloat>(most);
        int e = (int)((Interop.FloatAsInt(most) >> 23) & 255); bool scales = e > 8 && e < 250;          // zero, next to nothing, or no number: as it is
        float up = scales ? Interop.IntAsFloat((uint)((254 + top - e) << 23)) : 1f, down = scales ? Interop.IntAsFloat((uint)((e - top) << 23)) : 1f;
        if (tid == 0) scale[m] = down;
        for (int i = tid; i < K >> 1; i += threads) o[(row >> 1) + i] = Halves(x[row + 2 * i] * up, x[row + 2 * i + 1] * up);
    }
}
