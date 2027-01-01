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
    public async Task<string> Gemm_Few_GatedHasTheSameBits() => await FewGated(GGMLType.Q4_K);

    /// <summary>The same over Q4_0.</summary>
    [TestMethod(Timeout = 120000)]
    public async Task<string> Gemm_FewOfQ40_GatedHasTheSameBits() => await FewGated(GGMLType.Q4_0);

    private async Task<string> FewGated(GGMLType type) => await RunTestWithResult(async accelerator =>
    {
        if (accelerator.AcceleratorType != AcceleratorType.Cuda || !CudaCaps.TensorCores(accelerator)) throw new UnsupportedTestException("the tensor-core products run on CUDA sm_80+");
        using var mm = new FusedDequantMatMul(accelerator); using var element = new ElementWiseKernels(accelerator); var activations = new ActivationKernels(accelerator); var saved = (FusedDequantMatMul.Few, FusedDequantMatMul.Rows8); var ran = new SortedSet<string>(); int products = 0;
        try
        {
            (FusedDequantMatMul.Few, FusedDequantMatMul.Rows8) = (true, true);
            foreach (var (K, N) in new[] { (512, 320), (1536, 1088), (2560, 704), (2048, 1024), (3072, 192) })
            {
                var rng = new Random(K); int rowBytes = RowBytes(type, K); byte[] Matrix() { var raw = new byte[N * rowBytes]; for (int n = 0; n < N; n++) Buffer.BlockCopy(MakeBlocks(type, K, rng), 0, raw, n * rowBytes, rowBytes); return raw; }
                using var wg = AllocatePadded(accelerator, Matrix()); using var wu = AllocatePadded(accelerator, Matrix());
                foreach (int M in new[] { 9, 16, 17, 24, 25, 32, 33, 48, 49, 64 })
                {
                    int n = M * N; using var x = accelerator.Allocate1D(Enumerable.Range(0, M * K).Select(i => (rng.NextSingle() - .5f) * (i / K == M / 2 ? 4000f : i / K == 1 ? 0f : 4f)).ToArray()); using var g = accelerator.Allocate1D<float>(n); using var u = accelerator.Allocate1D<float>(n); using var a = accelerator.Allocate1D<float>(n);
                    mm.Forward(x.View, wg.View, g.View, M, K, N, type); string by = mm.LastGemmKernel; mm.Forward(x.View, wu.View, u.View, M, K, N, type); if (!by.Contains("-few") || mm.LastGemmKernel != by) throw new Exception($"{M} x {K}: ran {by}, {mm.LastGemmKernel}");
                    foreach (var gate in new[] { GateKind.Silu, GateKind.GeluTanh, GateKind.Gelu })
                    {
                        if (gate == GateKind.Silu) activations.SwiGLU(g.View, u.View, a.View, n); else element.Binary(g.View, u.View, a.View, n, gate == GateKind.Gelu ? ElementWiseKernels.Functions.GatedGelu : ElementWiseKernels.Functions.GatedGeluTanh);
                        using var both = accelerator.Allocate1D(Enumerable.Repeat(-77f, n + 16).ToArray()); if (!mm.ForwardGated(x.View, wg.View, wu.View, type, both.View.SubView(0, n), M, K, N, gate) || mm.LastGemmKernel != by + "-gated") throw new Exception($"{M} x {K} -> {N}, {gate}: ran {mm.LastGemmKernel}");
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

    /// <summary>The rows behind the last whole tile of 128 (up to 128 rows: of 64) have a launch of their own: whole tiles and rest have the bits of two products by themselves, gated too, and nothing is written behind them.</summary>
    [TestMethod(Timeout = 120000)]
    public async Task<string> Gemm_RestOfRows_HasTheSameBits() => await RunTestWithResult(async accelerator =>
    {
        if (accelerator.AcceleratorType != AcceleratorType.Cuda || !CudaCaps.TensorCores(accelerator)) throw new UnsupportedTestException("the tensor-core products run on CUDA sm_80+");
        using var mm = new FusedDequantMatMul(accelerator); var saved = (FusedDequantMatMul.RestApart, FusedDequantMatMul.Rows8); var ran = new SortedSet<string>(); int products = 0; const int K = 2560, N = 1088;
        try
        {
            foreach (var type in new[] { GGMLType.Q4_K, GGMLType.Q4_0 })
            {
                FusedDequantMatMul.Rows8 = type == GGMLType.Q4_K ? true : null; var rng = new Random(7); int rowBytes = RowBytes(type, K); byte[] Matrix() { var raw = new byte[N * rowBytes]; for (int n = 0; n < N; n++) Buffer.BlockCopy(MakeBlocks(type, K, rng), 0, raw, n * rowBytes, rowBytes); return raw; }
                using var wg = AllocatePadded(accelerator, Matrix()); using var wu = AllocatePadded(accelerator, Matrix()); const int Most = 336;
                using var x = accelerator.Allocate1D(Enumerable.Range(0, Most * K).Select(i => (rng.NextSingle() - .5f) * (i / K % 16 == 5 ? 4000f : 4f)).ToArray());
                foreach (var (M, whole) in new[] { (66, 64), (88, 64), (100, 100), (131, 128), (152, 128), (192, 128), (200, 200), (264, 256), (320, 256) })
                    foreach (var gate in new[] { GateKind.None, GateKind.GeluTanh })
                    {
                        // a product by itself has nine rows or more: each row is computed without the others, so those behind the rest change nothing
                        async Task<(float[] Values, string Kernel)> Run(bool? apart, int from, int rows)
                        {
                            FusedDequantMatMul.RestApart = apart; using var o = accelerator.Allocate1D(Enumerable.Repeat(-77f, rows * N + 16).ToArray()); var rowsOf = x.View.SubView((long)from * K, (long)rows * K); var to = o.View.SubView(0, rows * N);
                            if (gate == GateKind.None) mm.Forward(rowsOf, wg.View, to, rows, K, N, type); else if (!mm.ForwardGated(rowsOf, wg.View, wu.View, type, to, rows, K, N, gate)) throw new Exception($"{type} {rows} rows, {gate}: not taken");
                            await accelerator.SynchronizeAsync(); var got = await o.CopyToHostAsync<float>(0, rows * N + 16); for (int i = rows * N; i < got.Length; i++) if (got[i] != -77f) throw new Exception($"{mm.LastGemmKernel}, {rows} rows: written past the output"); return (got, mm.LastGemmKernel!);
                        }
                        var (all, kernel) = await Run(null, 0, M); bool split = whole < M; if (kernel.Contains(" + ") != split) throw new Exception($"{type} {M} rows, {gate}: ran {kernel}"); var (first, _) = await Run(false, 0, whole); var (rest, _) = split ? await Run(false, whole, Math.Max(9, M - whole)) : ([], "");
                        if (first.Any(v => !float.IsFinite(v)) || first.Count(v => v != 0f) < whole * N / 3) throw new Exception($"{type} {M} rows: nothing to compare");
                        for (int i = 0; i < M * N; i++) { float want = i < whole * N ? first[i] : rest[i - whole * N]; if (BitConverter.SingleToInt32Bits(all[i]) != BitConverter.SingleToInt32Bits(want)) throw new Exception($"{kernel}, {M} rows, {gate}: [{i / N}, {i % N}] = {all[i]:G9}, by itself {want:G9}"); }
                        if (split) ran.Add(kernel); products++;
                    }
            }
        }
        finally { (FusedDequantMatMul.RestApart, FusedDequantMatMul.Rows8) = saved; }
        return $"{products} products, the same bits: {string.Join(", ", ran)}";
    });

    /// <summary>
    /// 9 to 64 rows over Q4_0 on <see cref="MmaFew"/>: inputs rounded as ggml rounds them, then exact products (float64, off by 1E-6 of the sizes at most, far less than the rounding itself does); nothing written behind the outputs; not taken where the inputs are to stay exact.
    /// </summary>
    [TestMethod(Timeout = 120000)]
    public async Task<string> Gemm_FewOfQ40_RoundsAsGgmlDoes() => await RunTestWithResult(async accelerator =>
    {
        if (accelerator.AcceleratorType != AcceleratorType.Cuda || !CudaCaps.TensorCores(accelerator)) throw new UnsupportedTestException("the tensor-core products run on CUDA sm_80+");
        using var mm = new FusedDequantMatMul(accelerator); var saved = (FusedDequantMatMul.Few, FusedDequantMatMul.Rounding, FusedDequantMatMul.FewPartsAsked); var ran = new SortedSet<string>(); double worst = 0, least = double.MaxValue;
        try
        {
            foreach (var (M, K, N) in new[] { (9, 512, 128), (16, 1536, 2100), (17, 1536, 300), (24, 12288, 64), (25, 2048, 1000), (32, 1536, 131), (33, 2048, 300), (48, 1536, 1024), (49, 1536, 300), (64, 2048, 515) })
            {
                var rng = new Random(M + K + N); int rowBytes = RowBytes(GGMLType.Q4_0, K); var raw = new byte[N * rowBytes]; var rows = new float[N][]; for (int n = 0; n < N; n++) { var one = MakeBlocks(GGMLType.Q4_0, K, rng); Buffer.BlockCopy(one, 0, raw, n * rowBytes, rowBytes); rows[n] = ReferenceDequant(GGMLType.Q4_0, one, K); }
                var x = new float[M * K]; for (int i = 0; i < x.Length; i++) x[i] = i / K == 5 ? 0f : (float)(rng.NextDouble() * 2 - .8) * (i % K / 32 % 7 == 3 ? 0f : i % 611 == 0 ? 1000f : 1f) * (i / K == M / 2 ? 400000f : i / K == 7 ? 1e-6f : 1f);
                var rounded = RoundedAsGgmlDoes(x); var want = new double[M * N]; var size = new double[M * N]; var exact = new double[M * N];
                Parallel.For(0, M, m => { for (int n = 0; n < N; n++) { double s = 0, e = 0, a = 0, c = 0; var w = rows[n]; for (int k = 0; k < K; k++) { double p = rounded[m * K + k], q = w[k]; s += p * q; e += x[m * K + k] * q; a += p * p; c += q * q; } want[m * N + n] = s; exact[m * N + n] = e; size[m * N + n] = Math.Sqrt(a * c); } });
                least = Math.Min(least, want.Select((v, j) => size[j] > 0 ? Math.Abs(v - exact[j]) / size[j] : 0).Max());
                using var wb = AllocatePadded(accelerator, raw); using var xb = accelerator.Allocate1D(x); using var ob = accelerator.Allocate1D<float>(M * N + 8);
                foreach (int? parts in M <= 32 ? new int?[] { null, 1, 2, 4 } : new int?[] { null })
                {
                    (FusedDequantMatMul.Few, FusedDequantMatMul.Rounding, FusedDequantMatMul.FewPartsAsked) = (true, ProductRounding.LikeLlamaCpp, parts); ob.View.CopyFromCPU(Enumerable.Repeat(-7f, M * N + 8).ToArray()); mm.Forward(xb.View, wb.View, ob.View.SubView(0, M * N), M, K, N, GGMLType.Q4_0);
                    await accelerator.SynchronizeAsync(); var got = await ob.CopyToHostAsync<float>(0, M * N + 8); if (!mm.LastGemmKernel.StartsWith("mma-s8-q40-rows-few")) throw new Exception($"{M} x {K} -> {N}: ran {mm.LastGemmKernel}"); ran.Add(mm.LastGemmKernel);
                    for (int i = 0; i < want.Length; i++) { double off = size[i] > 0 ? Math.Abs(got[i] - want[i]) / size[i] : Math.Abs(got[i]); if (!(off < 1e-6)) throw new Exception($"{mm.LastGemmKernel}, {M} x {K} -> {N}, {parts} parts, row {i / N}, output {i % N}: {got[i]:G7}, float64 {want[i]:G7}, off by {off:E1}"); worst = Math.Max(worst, off); }
                    for (int i = want.Length; i < got.Length; i++) if (got[i] != -7f) throw new Exception($"{mm.LastGemmKernel}, {M} x {K} -> {N}: wrote behind its outputs");
                }
                FusedDequantMatMul.Rounding = ProductRounding.Exact; mm.Forward(xb.View, wb.View, ob.View.SubView(0, M * N), M, K, N, GGMLType.Q4_0); if (mm.LastGemmKernel.Contains("-few")) throw new Exception($"exact inputs were asked for, {mm.LastGemmKernel} ran");
            }
        }
        finally { (FusedDequantMatMul.Few, FusedDequantMatMul.Rounding, FusedDequantMatMul.FewPartsAsked) = saved; }
        if (ran.Count != 5) throw new Exception($"only {string.Join(", ", ran)} ran"); if (least < 2 * worst) throw new Exception($"the rounding of the inputs ({least:E1}) is not told apart from the kernel's own ({worst:E1})");
        return $"off by {worst:E1} at most, the rounding itself {least:E1} or more; {string.Join(", ", ran)}";
    });

    /// <summary>
    /// Products that share their input (q, k and v of a layer) round it once for those that take one order (<see cref="FusedDequantMatMul.SameInput"/>), with the bits each has by itself. Another input between them, a product that writes over the rounded rows, and the end of the group make the next one round again.
    /// </summary>
    [TestMethod(Timeout = 120000)]
    public async Task<string> Gemm_SameInput_IsRoundedOnce() => await RunTestWithResult(async accelerator =>
    {
        if (accelerator.AcceleratorType != AcceleratorType.Cuda || !CudaCaps.TensorCores(accelerator)) throw new UnsupportedTestException("the tensor-core products run on CUDA sm_80+");
        using var mm = new FusedDequantMatMul(accelerator); var saved = (FusedDequantMatMul.Few, FusedDequantMatMul.Rows8, FusedDequantMatMul.Rows8OfQ6K, FusedDequantMatMul.Rounding, FusedDequantMatMul.RoundShared); int compared = 0;
        try
        {
            (FusedDequantMatMul.Few, FusedDequantMatMul.Rows8, FusedDequantMatMul.Rows8OfQ6K, FusedDequantMatMul.Rounding, FusedDequantMatMul.RoundShared) = (true, true, true, ProductRounding.LikeLlamaCpp, true); const int K = 1536, N = 256; var rng = new Random(77);
            MemoryBuffer1D<byte, Stride1D.Dense> Matrix(GGMLType type) { int rowBytes = RowBytes(type, K); var raw = new byte[N * rowBytes]; for (int n = 0; n < N; n++) Buffer.BlockCopy(MakeBlocks(type, K, rng), 0, raw, n * rowBytes, rowBytes); return AllocatePadded(accelerator, raw); }
            using var q = Matrix(GGMLType.Q4_K); using var k = Matrix(GGMLType.Q4_K); using var v = Matrix(GGMLType.Q6_K); using var z = Matrix(GGMLType.Q4_0); using var eight = Matrix(GGMLType.Q8_0);
            foreach (int M in new[] { 9, 24, 40, 64, 100, 400 })
            {
                using var x = accelerator.Allocate1D(RandomFloats(M * K, seed: M)); using var other = accelerator.Allocate1D(RandomFloats(M * K, seed: M + 1)); using var o = accelerator.Allocate1D<float>(M * N);
                // what is multiplied, and whether it finds the rows of the one before: q, k, k of another input, q of the first again (its rows are gone), v and a Q4_0 matrix in the other order, q once more, a product of another kernel that writes its own rows and scales there, q once more
                var order = new List<(MemoryBuffer1D<byte, Stride1D.Dense> W, GGMLType Type, bool Other, bool Finds)> { (q, GGMLType.Q4_K, false, false), (k, GGMLType.Q4_K, false, true), (k, GGMLType.Q4_K, true, false), (q, GGMLType.Q4_K, false, false), (v, GGMLType.Q6_K, false, false), (z, GGMLType.Q4_0, false, M <= 32), (q, GGMLType.Q4_K, false, false), (eight, GGMLType.Q8_0, false, false), (q, GGMLType.Q4_K, false, false) };
                async Task<float[][]> Run(bool together)
                {
                    var all = new List<float[]>(); if (together) mm.SameInput = true;
                    try
                    {
                        foreach (var (w, type, second, finds) in order)
                        {
                            long before = mm.RoundedSharedUsed; mm.Forward(second ? other.View : x.View, w.View, o.View, M, K, N, type); bool found = mm.RoundedSharedUsed != before;
                            if (found != (together && finds)) { if (!(together && type == GGMLType.Q4_0 && M <= 64)) throw new Exception($"{M} rows, {type}, together {together}: found the rounded rows: {found}, {mm.LastGemmKernel}"); }
                            await accelerator.SynchronizeAsync(); all.Add(await o.CopyToHostAsync<float>(0, M * N));
                        }
                    }
                    finally { if (together) mm.SameInput = false; }
                    return all.ToArray();
                }
                var alone = await Run(false); var shared = await Run(true); long used = mm.RoundedSharedUsed; mm.Forward(x.View, q.View, o.View, M, K, N, GGMLType.Q4_K); if (mm.RoundedSharedUsed != used) throw new Exception("the end of the group was not noticed");
                for (int p = 0; p < alone.Length; p++) for (int i = 0; i < alone[p].Length; i++, compared++) if (BitConverter.SingleToInt32Bits(alone[p][i]) != BitConverter.SingleToInt32Bits(shared[p][i])) throw new Exception($"{M} rows, product {p} of {order[p].Type}: [{i / N}, {i % N}] = {shared[p][i]:G9}, by itself {alone[p][i]:G9}");
                if (alone[0].SequenceEqual(alone[1]) || alone[1].SequenceEqual(alone[2])) throw new Exception("the products are alike, this tests nothing");
            }
        }
        finally { (FusedDequantMatMul.Few, FusedDequantMatMul.Rows8, FusedDequantMatMul.Rows8OfQ6K, FusedDequantMatMul.Rounding, FusedDequantMatMul.RoundShared) = saved; }
        return $"{compared:N0} values with the same bits";
    });
}
