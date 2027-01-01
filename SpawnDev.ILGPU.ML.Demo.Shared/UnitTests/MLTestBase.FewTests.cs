using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.GGUF;
using SpawnDev.ILGPU.ML.Kernels;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.ML.Demo.Shared.UnitTests;

public abstract partial class MLTestBase
{
    /// <summary>
    /// Gate and up of a short prompt in one launch of <see cref="MmaFew"/>, every weight read once, have the bits of the two products and the activation by themselves: 9 to 64 rows, every number of warps that share K, all three activations. Nothing is written behind the outputs.
    /// The products themselves: <see cref="Gemm_Rows8_RoundsAsGgmlDoes"/> and <see cref="Gemm_Rows8OfQ6K_RoundsAsGgmlDoes"/>.
    /// </summary>
    [TestMethod(Timeout = 120000)]
    public async Task<string> Gemm_Few_GatedHasTheSameBits() => await RunTestWithResult(async accelerator =>
    {
        if (accelerator.AcceleratorType != AcceleratorType.Cuda || !CudaCaps.TensorCores(accelerator)) throw new UnsupportedTestException("the tensor-core products run on CUDA sm_80+");
        using var mm = new FusedDequantMatMul(accelerator); using var element = new ElementWiseKernels(accelerator); var activations = new ActivationKernels(accelerator); var saved = (FusedDequantMatMul.Few, FusedDequantMatMul.Rows8); var ran = new SortedSet<string>(); int products = 0;
        try
        {
            (FusedDequantMatMul.Few, FusedDequantMatMul.Rows8) = (true, true);
            foreach (var (K, N) in new[] { (512, 320), (1536, 1088), (2560, 704), (2048, 1024), (3072, 192) })
            {
                var rng = new Random(K); int rowBytes = RowBytes(GGMLType.Q4_K, K); byte[] Matrix() { var raw = new byte[N * rowBytes]; for (int n = 0; n < N; n++) Buffer.BlockCopy(MakeBlocks(GGMLType.Q4_K, K, rng), 0, raw, n * rowBytes, rowBytes); return raw; }
                using var wg = AllocatePadded(accelerator, Matrix()); using var wu = AllocatePadded(accelerator, Matrix());
                foreach (int M in new[] { 9, 16, 17, 24, 25, 32, 33, 48, 49, 64 })
                {
                    int n = M * N; using var x = accelerator.Allocate1D(Enumerable.Range(0, M * K).Select(i => (rng.NextSingle() - .5f) * (i / K == M / 2 ? 4000f : i / K == 1 ? 0f : 4f)).ToArray()); using var g = accelerator.Allocate1D<float>(n); using var u = accelerator.Allocate1D<float>(n); using var a = accelerator.Allocate1D<float>(n);
                    mm.Forward(x.View, wg.View, g.View, M, K, N, GGMLType.Q4_K); string by = mm.LastGemmKernel; mm.Forward(x.View, wu.View, u.View, M, K, N, GGMLType.Q4_K); if (!by.Contains("-few") || mm.LastGemmKernel != by) throw new Exception($"{M} x {K}: ran {by}, {mm.LastGemmKernel}");
                    foreach (var gate in new[] { GateKind.Silu, GateKind.GeluTanh, GateKind.Gelu })
                    {
                        if (gate == GateKind.Silu) activations.SwiGLU(g.View, u.View, a.View, n); else element.Binary(g.View, u.View, a.View, n, gate == GateKind.Gelu ? ElementWiseKernels.Functions.GatedGelu : ElementWiseKernels.Functions.GatedGeluTanh);
                        using var both = accelerator.Allocate1D(Enumerable.Repeat(-77f, n + 16).ToArray()); if (!mm.ForwardGated(x.View, wg.View, wu.View, GGMLType.Q4_K, both.View.SubView(0, n), M, K, N, gate) || mm.LastGemmKernel != by + "-gated") throw new Exception($"{M} x {K} -> {N}, {gate}: ran {mm.LastGemmKernel}");
                        await accelerator.SynchronizeAsync(); var want = await a.CopyToHostAsync<float>(0, n); var got = await both.CopyToHostAsync<float>(0, n + 16); if (want.Any(v => !float.IsFinite(v)) || want.Count(v => v != 0f) < n / 3) throw new Exception($"{M} x {K}: nothing to compare");
                        for (int i = 0; i < n + 16; i++) if (BitConverter.SingleToInt32Bits(got[i]) != BitConverter.SingleToInt32Bits(i < n ? want[i] : -77f)) throw new Exception($"{mm.LastGemmKernel} {gate}, {M} x {K} -> {N}: [{i / N}, {i % N}] = {got[i]:G9}, by three launches {(i < n ? want[i] : -77f):G9}");
                        ran.Add(mm.LastGemmKernel); products++;
                    }
                }
            }
        }
        finally { (FusedDequantMatMul.Few, FusedDequantMatMul.Rows8) = saved; }
        if (ran.Count != 5) throw new Exception($"only {string.Join(", ", ran)} ran"); return $"{products} products, the same bits: {string.Join(", ", ran)}";
    });
}
