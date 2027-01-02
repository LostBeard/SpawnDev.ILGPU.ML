using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.GGUF;
using SpawnDev.ILGPU.ML.Kernels;
using SpawnDev.ILGPU.WebGPU;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.ML.Demo.Shared.UnitTests;

public abstract partial class MLTestBase
{
    private static void NeedsPackedTokens(Accelerator accelerator)
    {
        if (accelerator.AcceleratorType is not (AcceleratorType.Cuda or AcceleratorType.OpenCL or AcceleratorType.WebGPU) || accelerator.MaxGroupSize.X < 160) throw new UnsupportedTestException("groups of 160 threads and more, and not WebGL, Wasm or a processor");
    }

    /// <summary>The head of a draft model, Q8_0 rows of 256 weights, on the kernel laid out by shape where that is the faster one: against the sum worked out here, also with a number of rows that leaves a group unfilled.</summary>
    [TestMethod(Timeout = 120000)]
    public async Task DraftModelHead_Q8_0_MatchesTheSum() => await RunTest(async accelerator =>
    {
        if (accelerator.AcceleratorType is AcceleratorType.WebGL) throw new UnsupportedTestException("no shared memory");
        const int K = 256; using var mm = new FusedDequantMatMul(accelerator); var rng = new Random(5); var kernels = new List<string?>();
        foreach (int N in new[] { 16384, 16384 + 20 })
        {
            var raw = new byte[N * K / 32 * 34]; rng.NextBytes(raw); var scales = new[] { (System.Half)1, (System.Half).25, (System.Half)(-.5), (System.Half)2 };
            for (int b = 0; b < raw.Length / 34; b++) { BitConverter.TryWriteBytes(raw.AsSpan(b * 34), scales[rng.Next(4)]); for (int i = 2; i < 34; i++) if (raw[b * 34 + i] == 128) raw[b * 34 + i] = 127; }
            var input = Enumerable.Range(0, K).Select(i => (float)(rng.NextDouble() - .5) * (i / 32 + 1)).ToArray(); var want = new double[N]; double wide = 0;
            for (int n = 0; n < N; n++) { double square = 0; for (int k = 0; k < K; k++) { int at = (n * (K / 32) + k / 32) * 34; double w = (double)BitConverter.ToHalf(raw, at) * (sbyte)raw[at + 2 + k % 32]; want[n] += w * input[k]; square += w * w; } wide = Math.Max(wide, Math.Sqrt(square)); }
            wide *= Math.Sqrt(input.Sum(v => (double)v * v)); using var x = accelerator.Allocate1D(input); using var weights = accelerator.Allocate1D(raw); using var o = accelerator.Allocate1D<float>(N);
            mm.ForwardRows(x.View, weights.View, o.View, 1, K, N, GGMLType.Q8_0); await accelerator.SynchronizeAsync(); var got = await o.View.CopyToHostAsync(); kernels.Add(mm.LastRowsKernel);
            double off = got.Zip(want, (p, q) => Math.Abs(p - q)).Max() / wide; if (!(off < 1e-5)) throw new Exception($"{N} rows ({mm.LastRowsKernel}): off by {off:E1} of |row| |input|");
            if (accelerator.AcceleratorType is AcceleratorType.Cuda or AcceleratorType.WebGPU && mm.LastRowsKernel?.StartsWith("shaped-") != true) throw new Exception($"{N} rows: ran on {mm.LastRowsKernel}");
        }
        Console.WriteLine($"[DraftHead] {accelerator.AcceleratorType}: {string.Join(", ", kernels)}");
    });

    /// <summary>
    /// 2 to 8 rows times a Q4_0 matrix, or a gate and an up matrix with their activation, on the kernels that read the weights once (FusedDequantMatMul.PackedTokens.cs): each row has the bits that one row has on the same kernel, so that a check of drafts
    /// chooses what single steps would (not those of another kernel for one row: OpenCL's compiler fuses the two differently). Also Q4_K and Q6_K, the kernel by shape for the small matrices, numbers of outputs that do not fill the last group, what lies behind the outputs, and
    /// the sums against float64.
    /// </summary>
    [TestMethod(Timeout = 240000)]
    public async Task PackedTokens_HaveTheBitsOfOneRow() => await RunTest(async accelerator =>
    {
        NeedsPackedTokens(accelerator); using var mm = new FusedDequantMatMul(accelerator); bool? packed = FusedDequantMatMul.PackedRows, shaped = FusedDequantMatMul.ShapedRows; const GGMLType type = GGMLType.Q4_0; double worst8 = 0, worst16 = 0; var seen = new HashSet<string>(); var wrong = new List<string>();
        try
        {
            FusedDequantMatMul.ShapedRows = null; FusedDequantMatMul.PackedRows = true;
            foreach (var (K, N) in new[] { (1024, 40), (1536, 1027), (2048, 130), (2560, 77), (6144, 65), (12288, 36), (16384, 9), (256, 1536), (512, 64) })
            {
                var rng = new Random(K + N); int rowBytes = RowBytes(type, K); byte[] rawG = new byte[N * rowBytes], rawU = new byte[N * rowBytes]; var rows = new float[N][]; byte[] raw6 = new byte[N * RowBytes(GGMLType.Q6_K, K)], raw4 = new byte[N * RowBytes(GGMLType.Q4_K, K)], up4 = new byte[raw4.Length]; float[][] rows6 = new float[N][], rows4 = new float[N][];
                for (int n = 0; n < N; n++) { var one = MakeBlocks(type, K, rng); Buffer.BlockCopy(one, 0, rawG, n * rowBytes, rowBytes); rows[n] = ReferenceDequant(type, one, K); Buffer.BlockCopy(MakeBlocks(type, K, rng), 0, rawU, n * rowBytes, rowBytes); one = MakeBlocks(GGMLType.Q6_K, K, rng); Buffer.BlockCopy(one, 0, raw6, n * one.Length, one.Length); rows6[n] = ReferenceDequant(GGMLType.Q6_K, one, K);
                    one = MakeBlocks(GGMLType.Q4_K, K, rng); Buffer.BlockCopy(one, 0, raw4, n * one.Length, one.Length); rows4[n] = ReferenceDequant(GGMLType.Q4_K, one, K); one = MakeBlocks(GGMLType.Q4_K, K, rng); Buffer.BlockCopy(one, 0, up4, n * one.Length, one.Length); }
                double size = Math.Sqrt(rows[0].Sum(v => (double)v * v)); var x = new float[8 * K]; for (int i = 0; i < x.Length; i++) x[i] = i / 32 % 7 == 3 ? 0f : (float)((rng.NextDouble() * 2 - 1) * 3 / size) * (i % 611 == 0 ? 100f : 1f);
                using var gb = AllocatePadded(accelerator, rawG); using var ub = AllocatePadded(accelerator, rawU); using var sb = AllocatePadded(accelerator, raw6); using var kb = AllocatePadded(accelerator, raw4); using var vb = AllocatePadded(accelerator, up4); using var xb = accelerator.Allocate1D(x); using var alone = accelerator.Allocate1D<float>(8L * N + 8); using var together = accelerator.Allocate1D<float>(8L * N + 8);
                bool wide = FusedDequantMatMul.PackedSets(K, accelerator.MaxGroupSize.X) > 0;
                var ways = new List<(string Name, Func<ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, bool> One, Func<int, bool> Many)>();
                if (wide)
                {
                    foreach (bool eight in new[] { false, true })
                    {
                        string bits = eight ? "8 bits" : "16 bits"; ways.Add((bits, (i, o) => mm.PackedTokensQ40(i, gb.View, o, 1, K, N, eight), M => mm.PackedTokensQ40(xb.View, gb.View, together.View, M, K, N, eight)));
                        foreach (var kind in new[] { GateKind.Silu, GateKind.GeluTanh }) ways.Add(($"gated {kind}, {bits}", (i, o) => mm.PackedGatedTokensQ40(i, gb.View, ub.View, o, 1, K, N, kind, eight), M => mm.PackedGatedTokensQ40(xb.View, gb.View, ub.View, together.View, M, K, N, kind, eight)));
                        ways.Add(($"Q4_K, {bits}", (i, o) => mm.PackedTokensQ4K(i, kb.View, o, 1, K, N, eight), M => mm.PackedTokensQ4K(xb.View, kb.View, together.View, M, K, N, eight)));
                        ways.Add(($"gated Q4_K, {bits}", (i, o) => mm.PackedGatedTokensQ4K(i, kb.View, vb.View, o, 1, K, N, GateKind.GeluTanh, eight), M => mm.PackedGatedTokensQ4K(xb.View, kb.View, vb.View, together.View, M, K, N, GateKind.GeluTanh, eight)));
                        ways.Add(($"Q6_K, {bits}", (i, o) => mm.PackedTokensQ6(i, sb.View, o, 1, K, N, eight), M => mm.PackedTokensQ6(xb.View, sb.View, together.View, M, K, N, eight)));
                    }
                }
                if (N % 4 == 0)
                    ways.Add(("by shape", (i, o) => mm.ShapedTokensQ40(i, gb.View, o, 1, K, N), M => mm.ShapedTokensQ40(xb.View, gb.View, together.View, M, K, N)));
                foreach (var (name, one, many) in ways)
                {
                    for (int m = 0; m < 8; m++) if (!one(xb.View.SubView(m * K, K), alone.View.SubView(m * N, N))) throw new Exception($"{name}, {K} -> {N}: one row ran {mm.LastRowsKernel}");
                    await accelerator.SynchronizeAsync(); var want = await alone.CopyToHostAsync<float>(0, 8 * N);
                    foreach (int M in new[] { 2, 3, 5, 8 })
                    {
                        together.View.CopyFromCPU(Enumerable.Repeat(-7f, 8 * N + 8).ToArray()); if (!many(M)) throw new Exception($"{name}, {M} rows, {K} -> {N}: not taken, or by {mm.LastRowsKernel}");
                        await accelerator.SynchronizeAsync(); seen.Add(mm.LastRowsKernel!); var got = await together.CopyToHostAsync<float>(0, 8 * N + 8);
                        int differ = 0, at = -1; for (int i = 0; i < M * N; i++) if (BitConverter.SingleToInt32Bits(got[i]) != BitConverter.SingleToInt32Bits(want[i])) { differ++; if (at < 0) at = i; }
                        if (differ > 0) wrong.Add($"{mm.LastRowsKernel} {name}, {M} rows, {K} -> {N}: {differ} of {M * N} differ, first {at}: {got[at]:G9}, alone {want[at]:G9}");
                        for (int i = M * N; i < got.Length; i++) if (got[i] != -7f) throw new Exception($"{name}, {M} rows, {K} -> {N}: wrote behind its outputs");
                    }
                    if (name.StartsWith("gated")) continue;
                    bool rough = name.EndsWith(" 8 bits") || name == "8 bits"; var matrix = name.StartsWith("Q6") ? rows6 : name.StartsWith("Q4_K") ? rows4 : rows;
                    for (int m = 0; m < 8; m++)
                        for (int n = 0; n < N; n++)
                        {
                            double s = 0, a = 0, b = 0; for (int k = 0; k < K; k++) { double p = x[m * K + k], q = matrix[n][k]; s += p * q; a += p * p; b += q * q; }
                            double off = Math.Abs(want[m * N + n] - s) / Math.Max(Math.Sqrt(a * b), 1e-9); if (rough) worst8 = Math.Max(worst8, off); else worst16 = Math.Max(worst16, off);
                            if (!(off < (rough ? 1e-2 : 1e-4))) throw new Exception($"{name}, {K} -> {N}: row {m}, output {n} = {want[m * N + n]:G9}, expected {s:G9}, off by {off:E1}");
                        }
                }
            }
            if (wrong.Count > 0) throw new Exception($"{wrong.Count}: {string.Join("; ", wrong.Take(6))}");
            Console.WriteLine($"[PackedTokens] {accelerator.AcceleratorType}: the bits of one row; off by {worst16:E1} of |row| |matrix row| at most, with 8 bits {worst8:E1}; {string.Join(", ", seen)}");
        }
        finally { FusedDequantMatMul.PackedRows = packed; FusedDequantMatMul.ShapedRows = shaped; }
    });

    /// <summary>One token times a Q5_K matrix on packed dot products, its inputs in 8 bits: against the sum in float64 of the same rounded inputs (a step for 32 of them, the largest / 127), also where the outputs do not fill the last group, and what lies behind them stays.</summary>
    [TestMethod(Timeout = 120000)]
    public async Task PackedTokenQ5K_MatchesTheSumOfRoundedInputs() => await RunTest(async accelerator =>
    {
        NeedsPackedTokens(accelerator); using var mm = new FusedDequantMatMul(accelerator); double worst = 0; var ran = new List<string>(); const GGMLType type = GGMLType.Q5_K;
        foreach (var (K, N) in new[] { (1024, 40), (1024, 6144), (1536, 1027), (2048, 1024), (2560, 77), (6144, 65), (12288, 9) })
        {
            var rng = new Random(K + N); int rowBytes = RowBytes(type, K); var raw = new byte[N * rowBytes]; var rows = new float[N][];
            for (int n = 0; n < N; n++) { var one = MakeBlocks(type, K, rng); Buffer.BlockCopy(one, 0, raw, n * rowBytes, rowBytes); rows[n] = ReferenceDequant(type, one, K); }
            var x = new float[K]; for (int i = 0; i < K; i++) x[i] = i / 32 % 7 == 3 ? 0f : (float)(rng.NextDouble() * 2 - 1) * (i % 611 == 0 ? 100f : 1f); var rounded = new double[K];
            for (int b = 0; b < K; b += 32) { float most = 0; for (int i = b; i < b + 32; i++) most = Math.Max(most, Math.Abs(x[i])); if (most > 0) for (int i = b; i < b + 32; i++) rounded[i] = Math.Round(x[i] * (127f / most)) * (double)(most / 127f); }
            using var w = AllocatePadded(accelerator, raw); using var xb = accelerator.Allocate1D(x); using var o = accelerator.Allocate1D(Enumerable.Repeat(-7f, N + 8).ToArray());
            if (!mm.PackedTokenQ5K(xb.View, w.View, o.View, K, N)) throw new Exception($"{K} -> {N}: not taken"); await accelerator.SynchronizeAsync(); ran.Add(mm.LastRowsKernel!); var got = await o.View.CopyToHostAsync(); double size = Math.Sqrt(rounded.Sum(v => v * v));
            for (int n = 0; n < N; n++)
            {
                double s = 0, q = 0; for (int k = 0; k < K; k++) { s += rounded[k] * rows[n][k]; q += (double)rows[n][k] * rows[n][k]; }
                double off = Math.Abs(got[n] - s) / Math.Max(Math.Sqrt(q) * size, 1e-9); worst = Math.Max(worst, off); if (!(off < 1e-5)) throw new Exception($"{K} -> {N}: output {n} = {got[n]:G9}, expected {s:G9}, off by {off:E1} of |row| |input|");
            }
            for (int i = N; i < N + 8; i++) if (got[i] != -7f) throw new Exception($"{K} -> {N}: wrote behind its outputs");
        }
        Console.WriteLine($"[PackedTokens] {accelerator.AcceleratorType} Q5_K: off by {worst:E1} of |row| |input| at most; {string.Join(", ", ran)}");
    });

    /// <summary>The four products of a delta net layer in one launch on packed dot products, inputs in 8 bits: against the sums in float64 of the same rounded inputs, with outputs that do not fill the last group of each matrix, and what lies behind them stays.</summary>
    [TestMethod(Timeout = 120000)]
    public async Task PackedDelta_MatchesTheSumsOfRoundedInputs() => await RunTest(async accelerator =>
    {
        NeedsPackedTokens(accelerator); if (accelerator is WebGPUAccelerator { MaxStorageBufferBindings: < 10 }) throw new UnsupportedTestException("ten buffers a launch"); using var mm = new FusedDequantMatMul(accelerator); double worst = 0; var ran = new List<string>(); const GGMLType four = GGMLType.Q4_K, five = GGMLType.Q5_K;
        foreach (var (K, a, na, b, nb, n2, n3) in new[] { (1024, five, 6144, four, 2048, 16, 16), (2560, four, 131, five, 77, 32, 20), (1536, four, 50, four, 9, 4, 33), (4096, five, 40, five, 7, 32, 32) })
        {
            var rng = new Random(K + na); GGMLType[] types = { a, b, GGMLType.Q8_0, GGMLType.Q8_0 }; int[] ns = { na, nb, n2, n3 }; var x = new float[K]; for (int i = 0; i < K; i++) x[i] = i / 32 % 7 == 3 ? 0f : (float)(rng.NextDouble() * 2 - 1) * (i % 611 == 0 ? 100f : 1f); var rounded = new double[K];
            for (int k = 0; k < K; k += 32) { float most = 0; for (int i = k; i < k + 32; i++) most = Math.Max(most, Math.Abs(x[i])); if (most > 0) for (int i = k; i < k + 32; i++) rounded[i] = Math.Round(x[i] * (127f / most)) * (double)(most / 127f); }
            double size = Math.Sqrt(rounded.Sum(v => v * v)); var rows = new float[4][][]; var ws = new List<MemoryBuffer1D<byte, Stride1D.Dense>>(); var os = new List<MemoryBuffer1D<float, Stride1D.Dense>>(); using var xb = accelerator.Allocate1D(x);
            try
            {
                for (int m = 0; m < 4; m++)
                {
                    int rowBytes = RowBytes(types[m], K); var raw = new byte[ns[m] * rowBytes]; rows[m] = new float[ns[m]][]; for (int n = 0; n < ns[m]; n++) { var one = MakeBlocks(types[m], K, rng); Buffer.BlockCopy(one, 0, raw, n * rowBytes, rowBytes); rows[m][n] = ReferenceDequant(types[m], one, K); }
                    ws.Add(AllocatePadded(accelerator, raw)); os.Add(accelerator.Allocate1D(Enumerable.Repeat(-7f, ns[m] + 8).ToArray()));
                }
                if (!mm.PackedDelta(xb.View, ws.Select(w => (ArrayView1D<byte, Stride1D.Dense>)w.View).ToList(), types, ns, os.Select(o => (ArrayView1D<float, Stride1D.Dense>)o.View).ToList(), K)) throw new Exception($"{K}: not taken"); await accelerator.SynchronizeAsync(); ran.Add(mm.LastRowsKernel!);
                for (int m = 0; m < 4; m++)
                {
                    var got = await os[m].View.CopyToHostAsync();
                    for (int n = 0; n < ns[m]; n++)
                    {
                        double s = 0, q = 0; var w = rows[m][n]; for (int k = 0; k < K; k++) { s += rounded[k] * w[k]; q += (double)w[k] * w[k]; }
                        double off = Math.Abs(got[n] - s) / Math.Max(Math.Sqrt(q) * size, 1e-9); worst = Math.Max(worst, off); if (!(off < 1e-5)) throw new Exception($"{K}, matrix {m} ({types[m]} -> {ns[m]}): output {n} = {got[n]:G9}, expected {s:G9}, off by {off:E1} of |row| |input|");
                    }
                    for (int i = ns[m]; i < ns[m] + 8; i++) if (got[i] != -7f) throw new Exception($"{K}, matrix {m}: wrote behind its outputs");
                }
            }
            finally { foreach (var w in ws) w.Dispose(); foreach (var o in os) o.Dispose(); }
        }
        Console.WriteLine($"[PackedTokens] {accelerator.AcceleratorType} four products in one launch: off by {worst:E1} of |row| |input| at most; {string.Join(", ", ran)}");
    });

    /// <summary>1 to 8 tokens times the matrices of Gemma 4 E2B and E4B: the kernel for one row, and the ones for several with inputs of 16 and 8 bits. In a browser the launches are recorded and replayed, so the page's own work is not in the times. Lines start with [PackedTokens].</summary>
    [TestMethod(Timeout = 300000, Category = "Benchmark")]
    public async Task Benchmark_PackedTokens() => await RunTest(async accelerator =>
    {
        NeedsPackedTokens(accelerator); using var mm = new FusedDequantMatMul(accelerator); bool? packed = FusedDequantMatMul.PackedRows, shaped = FusedDequantMatMul.ShapedRows; var rng = new Random(5); var web = accelerator as WebGPUAccelerator;
        async Task<double> TimeAsync(Action<int> launch, int copies)
        {
            const int launches = 32; launch(0); await accelerator.SynchronizeAsync(); WebGPUDispatchPlan? plan = null; var us = new List<double>();
            if (web != null) { plan = web.BeginDispatchCapture(); try { for (int i = 0; i < launches; i++) launch(i % copies); } finally { web.EndDispatchCapture(); } await accelerator.SynchronizeAsync(); }
            for (int round = 0; round < 7; round++)
            {
                var clock = System.Diagnostics.Stopwatch.StartNew(); if (plan != null) { for (int r = 0; r < 4; r++) await plan.ReplayAsync(); } else for (int i = 0; i < 4 * launches; i++) launch(i % copies);
                await accelerator.SynchronizeAsync(); us.Add(clock.Elapsed.TotalMilliseconds * 1000 / (4 * launches));
            }
            plan?.Dispose(); us.Sort(); return us[us.Count / 2];
        }
        try
        {
            FusedDequantMatMul.ShapedRows = null; FusedDequantMatMul.PackedRows = true;
            {
                const int K = 1536, N = 262144; const GGMLType six = GGMLType.Q6_K; var raw = new byte[(long)N * RowBytes(six, K)]; rng.NextBytes(raw); for (int b = 208; b < raw.Length; b += 210) raw[b + 1] = 0x10;
                using var w = AllocatePadded(accelerator, raw); using var x = accelerator.Allocate1D(Enumerable.Range(0, 8 * K).Select(_ => rng.NextSingle() - .5f).ToArray()); using var o = accelerator.Allocate1D<float>(8L * N); var line = new List<string>();
                double one = await TimeAsync(_ => mm.ForwardRows(x.View, w.View, o.View, 1, K, N, six), 1); line.Add($"one {one:F1} us ({mm.LastRowsKernel}, {raw.Length / one / 1000:F0} GB/s)");
                foreach (int M in new[] { 1, 2, 3, 5, 8 })
                {
                    double[] both = new double[2]; for (int e = 0; e < 2; e++) both[e] = await TimeAsync(_ => { if (!mm.PackedTokensQ6(x.View, w.View, o.View, M, K, N, e == 1, "x")) throw new Exception("not taken"); }, 1);
                    line.Add($"{M}: 16 bits {both[0]:F1} ({both[0] / one:F2}), 8 bits {both[1]:F1} ({both[1] / one:F2})");
                }
                Console.WriteLine($"[PackedTokens] {accelerator.AcceleratorType} Q6_K {K} -> {N}: {string.Join("; ", line)}");
            }
            foreach (var (type, K, N, gated) in new[] { (GGMLType.Q4_K, 2560, 10240, true), (GGMLType.Q4_K, 10240, 2560, false), (GGMLType.Q4_K, 2560, 2048, false), (GGMLType.Q4_K, 2048, 2560, false) }.Concat(new[] { (1536, 12288, true), (12288, 1536, false), (1536, 6144, true), (6144, 1536, false), (1536, 2048, false), (2048, 1536, false), (1536, 256, false), (256, 1536, false) }.Select(s => (GGMLType.Q4_0, s.Item1, s.Item2, s.Item3))))
            {
                var raw = new byte[(long)N * RowBytes(type, K)]; rng.NextBytes(raw); int block = type == GGMLType.Q4_K ? 144 : 18; for (int b = 0; b < raw.Length; b += block) { raw[b + 1] = 0x10; if (block == 144) raw[b + 3] = 0x10; }
                int copies = (int)Math.Clamp((96L << 20) / raw.Length, 2, 16); var ws = Enumerable.Range(0, copies).Select(_ => AllocatePadded(accelerator, raw)).ToArray();
                try
                {
                    using var x = accelerator.Allocate1D(Enumerable.Range(0, 8 * K).Select(_ => rng.NextSingle() - .5f).ToArray()); using var o = accelerator.Allocate1D<float>(8L * N); var line = new List<string>(); bool wide = K >= 1024 && N > 256;
                    var gate = GateKind.GeluTanh; ArrayView1D<byte, Stride1D.Dense> Up(int i) => ws[(i + copies / 2) % copies].View;
                    double one = wide ? await TimeAsync(i => { if (gated) mm.TryPackedGatedRow(x.View, ws[i].View, Up(i), type, o.View.SubView(0, N), K, N, gate, "x"); else mm.ForwardRows(x.View, ws[i].View, o.View, 1, K, N, type, null, "x"); }, copies)
                        : await TimeAsync(i => { FusedDequantMatMul.ShapedRows = true; mm.ForwardRows(x.View, ws[i].View, o.View, 1, K, N, type); FusedDequantMatMul.ShapedRows = null; }, copies);
                    line.Add($"one {one:F1} us ({mm.LastRowsKernel}, {raw.Length * (gated ? 2 : 1) / one / 1000:F0} GB/s)");
                    foreach (int M in new[] { 1, 2, 3, 5, 8 })
                    {
                        if (!wide) { double t = await TimeAsync(i => mm.ShapedTokensQ40(x.View, ws[i].View, o.View, M, K, N), copies); line.Add($"{M}: {t:F1} ({t / one:F2})"); continue; }
                        double[] both = new double[2];
                        for (int e = 0; e < 2; e++) both[e] = await TimeAsync(i => { bool q4 = type == GGMLType.Q4_K, eight = e == 1; if (!(gated ? q4 ? mm.PackedGatedTokensQ4K(x.View, ws[i].View, Up(i), o.View, M, K, N, gate, eight, "x") : mm.PackedGatedTokensQ40(x.View, ws[i].View, Up(i), o.View, M, K, N, gate, eight, "x") : q4 ? mm.PackedTokensQ4K(x.View, ws[i].View, o.View, M, K, N, eight, "x") : mm.PackedTokensQ40(x.View, ws[i].View, o.View, M, K, N, eight, "x"))) throw new Exception("not taken"); }, copies);
                        line.Add($"{M}: 16 bits {both[0]:F1} ({both[0] / one:F2}), 8 bits {both[1]:F1} ({both[1] / one:F2})");
                    }
                    Console.WriteLine($"[PackedTokens] {accelerator.AcceleratorType} {type} {K} -> {N}{(gated ? " gated" : "")}: {string.Join("; ", line)}");
                }
                finally { foreach (var w in ws) w.Dispose(); }
            }
        }
        finally { FusedDequantMatMul.PackedRows = packed; FusedDequantMatMul.ShapedRows = shaped; }
    });
}
