using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU;
using SpawnDev.ILGPU.ML.GGUF;
using SpawnDev.ILGPU.ML.Kernels;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.ML.Demo.Shared.UnitTests;

public abstract partial class MLTestBase
{
    /// <summary>
    /// One row times a Q4_K matrix with the row rounded to 16 bits inside the kernel (FusedDequantMatMul.Row16, 4 and 8 outputs a warp) against float64: outputs that do not fill the last warp, a block of zeros, large values beside small
    /// ones, a row far from zero (the weights' minimum times the sum of the inputs). An output's error as a part of |row| |matrix row|, as in the test of the prompts; the fp32 kernel's is printed beside it.
    /// </summary>
    [TestMethod(Timeout = 240000)]
    public async Task Gemv_Row16_MatchesFloat64() => await RunTest(async accelerator =>
    {
        if (accelerator.AcceleratorType != AcceleratorType.Cuda || !CudaCaps.Dp4a(accelerator)) throw new UnsupportedTestException("dp2a needs CUDA sm_61+");
        using var _rows = PinShapedRows(false); using var mm = new FusedDequantMatMul(accelerator); int saved = FusedDequantMatMul.Row16; bool? even = FusedDequantMatMul.EvenRows; double worst = 0, mean = 0, before = 0; int n32 = 0;
        try
        {
            FusedDequantMatMul.EvenRows = false;      // Gemv_EvenRows_MatchesFloat64 has those
            foreach (var (K, N) in new[] { (256, 1), (256, 1000), (512, 131), (1536, 9), (2560, 1026), (4096, 203), (10240, 64), (14336, 37) })
                foreach (float shift in new[] { 0f, 3f })
                {
                    var rng = new Random(K + N); int rowBytes = RowBytes(GGMLType.Q4_K, K); var raw = new byte[N * rowBytes]; var rows = new float[N][];
                    for (int n = 0; n < N; n++) { var one = MakeBlocks(GGMLType.Q4_K, K, rng); Buffer.BlockCopy(one, 0, raw, n * rowBytes, rowBytes); rows[n] = ReferenceDequant(GGMLType.Q4_K, one, K); }
                    var x = new float[K]; for (int i = 0; i < K; i++) x[i] = i / 32 % 7 == 3 ? 0f : (float)(rng.NextDouble() * 2 - 1) * (i % 611 == 0 ? 1000f : i % 5 == 0 ? 1e-3f : 1f) + shift;
                    using var wb = AllocatePadded(accelerator, raw); using var xb = accelerator.Allocate1D(x); using var ob = accelerator.Allocate1D<float>(N + 8);
                    foreach (int outputs in new[] { 0, 4, 8 })
                    {
                        FusedDequantMatMul.Row16 = outputs; ob.View.CopyFromCPU(Enumerable.Repeat(-7f, N + 8).ToArray()); mm.ForwardRows(xb.View, wb.View, ob.View.SubView(0, N), 1, K, N, GGMLType.Q4_K); await accelerator.SynchronizeAsync();
                        if (mm.LastRowsKernel != (outputs == 0 ? "q4k-vec-shuffle" : $"q4k-row16-{outputs}")) throw new Exception($"{K} -> {N}: ran {mm.LastRowsKernel}"); var got = await ob.CopyToHostAsync<float>(0, N + 8);
                        for (int n = 0; n < N; n++)
                        {
                            double s = 0, a = 0, b = 0; for (int k = 0; k < K; k++) { double p = x[k], q = rows[n][k]; s += p * q; a += p * p; b += q * q; } double off = Math.Abs(got[n] - s) / Math.Max(Math.Sqrt(a * b), 1e-9);
                            if (!(off < 1e-4)) throw new Exception($"{mm.LastRowsKernel}, {K} -> {N}, shift {shift}: output {n} = {got[n]:G9}, expected {s:G9}, off by {off:E1}"); if (outputs == 0) before = Math.Max(before, off); else { worst = Math.Max(worst, off); mean += off; n32++; }
                        }
                        for (int n = N; n < N + 8; n++) if (got[n] != -7f) throw new Exception($"{mm.LastRowsKernel}, {K} -> {N}: wrote behind its outputs");
                    }
                }
        }
        finally { FusedDequantMatMul.Row16 = saved; FusedDequantMatMul.EvenRows = even; }
        Console.WriteLine($"[Row16] off by {worst:E1} of |row| |matrix row| at most, {mean / n32:E1} on average; the fp32 kernel {before:E1} at most");
    });

    /// <summary>The same for Q6_K (<see cref="FusedDequantMatMul.Row16Of6"/>), whose every second block does not begin at a multiple of four bytes.</summary>
    [TestMethod(Timeout = 240000)]
    public async Task Gemv_Row16Of6_MatchesFloat64() => await RunTest(async accelerator =>
    {
        if (accelerator.AcceleratorType != AcceleratorType.Cuda || !CudaCaps.Dp4a(accelerator)) throw new UnsupportedTestException("dp2a needs CUDA sm_61+");
        using var mm = new FusedDequantMatMul(accelerator); bool? saved = FusedDequantMatMul.Row16Of6; double worst = 0, mean = 0, before = 0; int n32 = 0;
        try
        {
            foreach (var (K, N) in new[] { (256, 1), (256, 1000), (512, 131), (1536, 9), (2560, 1026), (4096, 203), (10240, 64), (14336, 37) })
                foreach (float shift in new[] { 0f, 3f })
                {
                    var rng = new Random(K + N); int rowBytes = RowBytes(GGMLType.Q6_K, K); var raw = new byte[N * rowBytes]; var rows = new float[N][];
                    for (int n = 0; n < N; n++) { var one = MakeBlocks(GGMLType.Q6_K, K, rng); Buffer.BlockCopy(one, 0, raw, n * rowBytes, rowBytes); rows[n] = ReferenceDequant(GGMLType.Q6_K, one, K); }
                    var x = new float[K]; for (int i = 0; i < K; i++) x[i] = i / 32 % 7 == 3 ? 0f : (float)(rng.NextDouble() * 2 - 1) * (i % 611 == 0 ? 1000f : i % 5 == 0 ? 1e-3f : 1f) + shift;
                    using var wb = AllocatePadded(accelerator, raw); using var xb = accelerator.Allocate1D(x); using var ob = accelerator.Allocate1D<float>(N + 8);
                    foreach (int outputs in new[] { 0, 8 })
                    {
                        FusedDequantMatMul.Row16Of6 = outputs == 8; ob.View.CopyFromCPU(Enumerable.Repeat(-7f, N + 8).ToArray()); mm.ForwardRows(xb.View, wb.View, ob.View.SubView(0, N), 1, K, N, GGMLType.Q6_K); await accelerator.SynchronizeAsync();
                        if ((mm.LastRowsKernel == "q6k-row16-8") != (outputs == 8)) throw new Exception($"{K} -> {N}: ran {mm.LastRowsKernel}"); var got = await ob.CopyToHostAsync<float>(0, N + 8);
                        for (int n = 0; n < N; n++)
                        {
                            double s = 0, a = 0, b = 0; for (int k = 0; k < K; k++) { double p = x[k], q = rows[n][k]; s += p * q; a += p * p; b += q * q; } double off = Math.Abs(got[n] - s) / Math.Max(Math.Sqrt(a * b), 1e-9);
                            if (!(off < 1e-4)) throw new Exception($"{mm.LastRowsKernel}, {K} -> {N}, shift {shift}: output {n} = {got[n]:G9}, expected {s:G9}, off by {off:E1}"); if (outputs == 0) before = Math.Max(before, off); else { worst = Math.Max(worst, off); mean += off; n32++; }
                        }
                        for (int n = N; n < N + 8; n++) if (got[n] != -7f) throw new Exception($"{mm.LastRowsKernel}, {K} -> {N}: wrote behind its outputs");
                    }
                }
        }
        finally { FusedDequantMatMul.Row16Of6 = saved; }
        Console.WriteLine($"[Row16Of6] off by {worst:E1} of |row| |matrix row| at most, {mean / n32:E1} on average; the fp32 kernel {before:E1} at most");
    });

    /// <summary>One row times Q6_K with 16-bit inputs and on the kernels before, us a product; the matrix is another one each time, 200 MB of them, so that none is in the card's cache (<see cref="FusedDequantMatMul.Row16Of6Faster"/>).</summary>
    [TestMethod(Timeout = 120000)]
    public async Task<string> Benchmark_Row16Of6() => await RunTestWithResult(async accelerator =>
    {
        if (accelerator.AcceleratorType != AcceleratorType.Cuda || !CudaCaps.Dp4a(accelerator)) throw new UnsupportedTestException("dp2a needs CUDA sm_61+");
        using var mm = new FusedDequantMatMul(accelerator); bool? saved = FusedDequantMatMul.Row16Of6; var said = new List<string>();
        try
        {
            foreach (var (K, N) in new[] { (8192, 2048), (2048, 2048), (1024, 1024), (3584, 1024), (2048, 6144), (9216, 2304), (9728, 2560), (10240, 2560), (14336, 4096), (2560, 2560), (2048, 49152), (1024, 65536) })
            {
                int rowBytes = RowBytes(GGMLType.Q6_K, K), one = (N * rowBytes + 255) / 256 * 256, copies = Math.Max(1, 200_000_000 / one); var rng = new Random(3); var block = MakeBlocks(GGMLType.Q6_K, K, rng); var raw = new byte[one]; for (int n = 0; n < N; n++) Buffer.BlockCopy(block, 0, raw, n * rowBytes, rowBytes);
                using var wb = accelerator.Allocate1D<byte>((long)one * copies + 64); for (int c = 0; c < copies; c++) wb.View.SubView((long)c * one, one).CopyFromCPU(raw);
                using var xb = accelerator.Allocate1D(Enumerable.Range(0, K).Select(_ => (float)(rng.NextDouble() * 2 - 1)).ToArray()); using var ob = accelerator.Allocate1D<float>(N); var best = new[] { double.MaxValue, double.MaxValue }; string other = "";
                for (int turn = 0; turn < 6; turn++) for (int way = 0; way < 2; way++)
                {
                    FusedDequantMatMul.Row16Of6 = way == 1; int runs = Math.Max(200, copies); void Run(int i) => mm.ForwardRows(xb.View, wb.View.SubView((long)(i % copies) * one, one), ob.View, 1, K, N, GGMLType.Q6_K);
                    Run(0); await accelerator.SynchronizeAsync(); var t = System.Diagnostics.Stopwatch.StartNew(); for (int i = 0; i < runs; i++) Run(i); await accelerator.SynchronizeAsync(); best[way] = Math.Min(best[way], t.Elapsed.TotalMilliseconds * 1000 / runs); if (way == 0) other = mm.LastRowsKernel;
                }
                said.Add($"{K} -> {N} {best[0]:F1} / {best[1]:F1}"); Console.WriteLine($"[Row16Of6] {said[^1]} us, {best[1] / best[0]:F2}; {(double)N * rowBytes / best[0] / 1000:F0} / {(double)N * rowBytes / best[1] / 1000:F0} GB/s, without: {other}");
            }
        }
        finally { FusedDequantMatMul.Row16Of6 = saved; }
        return string.Join("; ", said);
    });

    /// <summary>
    /// One row times Q4_K and Q5_K with the row in 16 bits, in every shape of group (<see cref="FusedDequantMatMul.Shape16"/>: 4 or 8 outputs a thread, 1 to 8 sets) against float64, as in Gemv_Row16_MatchesFloat64: outputs that do not fill the last group, a block of zeros, large values beside small ones,
    /// a row far from zero, nothing written behind the outputs; and by itself in the shape of the rule. Then the rule: no shape in which a group could not add its sums.
    /// </summary>
    [TestMethod(Timeout = 240000)]
    public async Task Gemv_Shaped16_MatchesFloat64() => await RunTest(async accelerator =>
    {
        if (accelerator.AcceleratorType != AcceleratorType.Cuda || !CudaCaps.Dp4a(accelerator)) throw new UnsupportedTestException("dp2a needs CUDA sm_61+");
        for (int K = 256; K <= 16384; K += 256)
            foreach (int N in new[] { 1, 256, 512, 513, 1024, 1025, 2048, 6144, 65536 })
                foreach (int even in new[] { 0, 1, 2 })
                    foreach (var (type, cores) in new[] { (GGMLType.Q4_K, false), (GGMLType.Q5_K, false), (GGMLType.Q4_K, true), (GGMLType.Q5_K, true) })
                    {
                        var (o, sets) = FusedDequantMatMul.Shape16(type, K, N, even, cores); if (o == 0) continue; int threads = sets * K / 64, fours = sets * o / 4;
                        if (o is not (4 or 8) || sets < 1 || threads < 8 * fours || threads > 256 || fours * (K / 64) > 512) throw new Exception($"{type} {K} -> {N}: {sets} sets of {o} outputs do not fit a group");
                    }
        using var mm = new FusedDequantMatMul(accelerator); int saved = FusedDequantMatMul.Row16; var shape = FusedDequantMatMul.Row16Shape; bool? shaped = FusedDequantMatMul.ShapedRows, evenRows = FusedDequantMatMul.EvenRows, packed = FusedDequantMatMul.PackedRows, tokens = FusedDequantMatMul.TokenRows; bool on = FusedDequantMatMul.Row16Shapes;
        double worst = 0; var ran = new HashSet<string>();
        try
        {
            FusedDequantMatMul.Row16 = 8; FusedDequantMatMul.Row16Shapes = true; FusedDequantMatMul.ShapedRows = FusedDequantMatMul.EvenRows = FusedDequantMatMul.PackedRows = null; FusedDequantMatMul.TokenRows = false;
            foreach (var type in new[] { GGMLType.Q4_K, GGMLType.Q5_K })
                foreach (var (K, N) in new[] { (512, 131), (1024, 2061), (1536, 77), (2560, 2049), (4096, 203), (10240, 64), (14336, 37) })
                {
                    var rng = new Random(K + N); int rowBytes = RowBytes(type, K); var raw = new byte[N * rowBytes]; var rows = new float[N][];
                    for (int n = 0; n < N; n++) { var one = MakeBlocks(type, K, rng); Buffer.BlockCopy(one, 0, raw, n * rowBytes, rowBytes); rows[n] = ReferenceDequant(type, one, K); }
                    using var wb = AllocatePadded(accelerator, raw); using var xb = accelerator.Allocate1D<float>(K); using var ob = accelerator.Allocate1D<float>(N + 8);
                    foreach (float shift in new[] { 0f, 3f })
                    {
                        var x = new float[K]; for (int i = 0; i < K; i++) x[i] = i / 32 % 7 == 3 ? 0f : (float)(rng.NextDouble() * 2 - 1) * (i % 611 == 0 ? 1000f : i % 5 == 0 ? 1e-3f : 1f) + shift; xb.View.CopyFromCPU(x);
                        var right = new (double Sum, double Size)[N]; for (int n = 0; n < N; n++) { double s = 0, a = 0, b = 0; for (int k = 0; k < K; k++) { double p = x[k], q = rows[n][k]; s += p * q; a += p * p; b += q * q; } right[n] = (s, Math.Max(Math.Sqrt(a * b), 1e-9)); }
                        foreach (var way in new (int, int)?[] { null, (4, 1), (4, 2), (4, 4), (8, 1), (8, 2), (8, 4), (8, 8) })
                        {
                            if (way is { } w && !FusedDequantMatMul.Fits16(K, w.Item1, w.Item2)) continue;
                            FusedDequantMatMul.Row16Shape = way; ob.View.CopyFromCPU(Enumerable.Repeat(-7f, N + 8).ToArray()); mm.ForwardRows(xb.View, wb.View, ob.View.SubView(0, N), 1, K, N, type); await accelerator.SynchronizeAsync();
                            string name = $"{(type == GGMLType.Q5_K ? "q5k" : "q4k")}-shaped16-"; if (way is { } v ? mm.LastRowsKernel != $"{name}{v.Item1}x{v.Item2}x{K / 64}" : type == GGMLType.Q5_K && !mm.LastRowsKernel!.StartsWith(name)) throw new Exception($"{type} {K} -> {N}, {way}: ran {mm.LastRowsKernel}");
                            ran.Add(mm.LastRowsKernel!); var got = await ob.CopyToHostAsync<float>(0, N + 8);
                            for (int n = 0; n < N; n++) { double off = Math.Abs(got[n] - right[n].Sum) / right[n].Size; if (!(off < 1e-4)) throw new Exception($"{mm.LastRowsKernel}, {K} -> {N}, shift {shift}: output {n} = {got[n]:G9}, expected {right[n].Sum:G9}, off by {off:E1}"); worst = Math.Max(worst, off); }
                            for (int n = N; n < N + 8; n++) if (got[n] != -7f) throw new Exception($"{mm.LastRowsKernel}, {K} -> {N}: wrote behind its outputs");
                        }
                    }
                }
        }
        finally { FusedDequantMatMul.Row16 = saved; FusedDequantMatMul.Row16Shape = shape; FusedDequantMatMul.Row16Shapes = on; FusedDequantMatMul.ShapedRows = shaped; FusedDequantMatMul.EvenRows = evenRows; FusedDequantMatMul.PackedRows = packed; FusedDequantMatMul.TokenRows = tokens; }
        Console.WriteLine($"[Shaped16] {ran.Count} shapes, off by {worst:E1} of |row| |matrix row| at most");
    });

    /// <summary>
    /// One row times a Q4_K matrix in groups without idle lanes (<see cref="FusedDequantMatMul.EvenRows"/>), in fp32 and with 16-bit inputs, against float64: widths whose units need two and four sets a group, and numbers of
    /// outputs that do not fill the last group, whose neighbours in memory must stay as they are. A width that divides evenly must not come here in fp32; with 16-bit inputs every width up to 16,384 can. And the kernel on packed dot products (<see cref="FusedDequantMatMul.PackedRows"/>),
    /// which has the same layout for every width from 1,024 to 16,384.
    /// </summary>
    [TestMethod(Timeout = 240000)]
    public async Task Gemv_EvenRows_MatchesFloat64() => await RunTest(async accelerator =>
    {
        if (accelerator.AcceleratorType is not (AcceleratorType.Cuda or AcceleratorType.OpenCL or AcceleratorType.WebGPU) || accelerator.MaxGroupSize.X < 160) throw new UnsupportedTestException("groups of 160 threads and more, and not WebGL, Wasm or a processor");
        using var _rows = PinShapedRows(false); using var mm = new FusedDequantMatMul(accelerator); int saved = FusedDequantMatMul.Row16; bool? even = FusedDequantMatMul.EvenRows; bool? packed = FusedDequantMatMul.PackedRows; double worst = 0; var seen = new HashSet<string>();
        bool can16 = accelerator.AcceleratorType == AcceleratorType.Cuda && CudaCaps.Dp4a(accelerator);
        try
        {
            FusedDequantMatMul.EvenRows = true;
            foreach (var (K, N, sets) in new[] { (1536, 1024, 4), (1536, 1027, 4), (2560, 1024, 4), (2560, 1090, 4), (3072, 1033, 2), (5120, 1025, 2), (2048, 1024, 0), (2560, 900, 0), (4096, 1029, 0), (8960, 1024, 0), (9728, 1026, 0), (16384, 1025, 0), (512, 40, 0), (1024, 1, 0), (10240, 77, 0), (16384, 9, 0) })
            {
                var rng = new Random(K + N); int rowBytes = RowBytes(GGMLType.Q4_K, K); var raw = new byte[N * rowBytes]; var rows = new float[N][];
                for (int n = 0; n < N; n++) { var one = MakeBlocks(GGMLType.Q4_K, K, rng); Buffer.BlockCopy(one, 0, raw, n * rowBytes, rowBytes); rows[n] = ReferenceDequant(GGMLType.Q4_K, one, K); }
                var x = new float[K]; for (int i = 0; i < K; i++) x[i] = i / 32 % 7 == 3 ? 0f : (float)(rng.NextDouble() * 2 - 1) * (i % 611 == 0 ? 1000f : i % 5 == 0 ? 1e-3f : 1f);
                using var wb = AllocatePadded(accelerator, raw); using var xb = accelerator.Allocate1D(x); using var ob = accelerator.Allocate1D<float>(N + 8);
                foreach (int bits in can16 ? new[] { 0, 8, 16 } : new[] { 0, 16 })          // 16: packed dot products
                {
                    FusedDequantMatMul.PackedRows = bits == 16; FusedDequantMatMul.Row16 = bits == 8 ? 8 : 0; ob.View.CopyFromCPU(Enumerable.Repeat(-7f, N + 8).ToArray()); mm.ForwardRows(xb.View, wb.View, ob.View.SubView(0, N), 1, K, N, GGMLType.Q4_K); await accelerator.SynchronizeAsync();
                    int some = bits == 0 ? sets : N < 1024 || K < 1024 ? 0 : K <= 8192 ? 2 : 1;      // 16-bit rows: every width up to 256 units, by EvenRows = true
                    string wanted = $"q4k-even{(bits > 0 ? "16" : "")}-{some}x{K / 64}", ran = mm.LastRowsKernel ?? ""; int group = FusedDequantMatMul.PackedSets(K, accelerator.MaxGroupSize.X);
                    if (bits == 16) { if (group > 0 ? ran != $"q4k-packed16-{group}x{K / 64}" : ran.Contains("packed")) throw new Exception($"{K} -> {N}: ran {ran}, expected {(group > 0 ? $"{group} sets" : "another one")}"); }
                    else if (some > 0 ? ran != wanted : ran.Contains("even")) throw new Exception($"{K} -> {N}: ran {ran}, expected {(some > 0 ? wanted : "another one")}");
                    seen.Add(ran); var got = await ob.CopyToHostAsync<float>(0, N + 8);
                    for (int n = 0; n < N; n++)
                    {
                        double s = 0, a = 0, b = 0; for (int k = 0; k < K; k++) { double p = x[k], q = rows[n][k]; s += p * q; a += p * p; b += q * q; } double off = Math.Abs(got[n] - s) / Math.Max(Math.Sqrt(a * b), 1e-9);
                        if (!(off < (bits > 0 ? 1e-4 : 1e-5))) throw new Exception($"{ran}, {K} -> {N}: output {n} = {got[n]:G9}, expected {s:G9}, off by {off:E1}"); worst = Math.Max(worst, off);
                    }
                    for (int n = N; n < N + 8; n++) if (got[n] != -7f) throw new Exception($"{ran}, {K} -> {N}: wrote behind its outputs");
                }
            }
        }
        finally { FusedDequantMatMul.Row16 = saved; FusedDequantMatMul.EvenRows = even; FusedDequantMatMul.PackedRows = packed; }
        Console.WriteLine($"[EvenRows] {accelerator.AcceleratorType}: off by {worst:E1} of |row| |matrix row| at most; {string.Join(", ", seen)}");
    });

    /// <summary>
    /// One row times a Q4_0 matrix with 16-bit inputs on packed dot products against float64: units that begin at each of the four words of 16 bytes, one to several sets a group, numbers of outputs that do not fill
    /// the last group, whose neighbours in memory must stay as they are, and widths the kernel must leave to others.
    /// </summary>
    [TestMethod(Timeout = 240000)]
    public async Task Gemv_PackedQ40_MatchesFloat64() => await RunTest(async accelerator =>
    {
        if (accelerator.AcceleratorType is not (AcceleratorType.Cuda or AcceleratorType.OpenCL or AcceleratorType.WebGPU) || accelerator.MaxGroupSize.X < 160) throw new UnsupportedTestException("groups of 160 threads and more, and not WebGL, Wasm or a processor");
        using var mm = new FusedDequantMatMul(accelerator); bool? packed = FusedDequantMatMul.PackedRows, shaped = FusedDequantMatMul.ShapedRows; double worst = 0; var seen = new HashSet<string>();
        try
        {
            FusedDequantMatMul.ShapedRows = null;
            foreach (var (K, N) in new[] { (1024, 40), (1536, 1), (1536, 1027), (2048, 1033), (2560, 77), (6144, 65), (12288, 260), (16384, 9), (3328, 70), (1088, 64), (512, 64) })
            {
                const GGMLType type = GGMLType.Q4_0; var rng = new Random(K + N); int rowBytes = RowBytes(type, K); var raw = new byte[N * rowBytes]; var rows = new float[N][];
                for (int n = 0; n < N; n++) { var one = MakeBlocks(type, K, rng); Buffer.BlockCopy(one, 0, raw, n * rowBytes, rowBytes); rows[n] = ReferenceDequant(type, one, K); }
                var x = new float[K]; for (int i = 0; i < K; i++) x[i] = i / 32 % 7 == 3 ? 0f : (float)(rng.NextDouble() * 2 - 1) * (i % 611 == 0 ? 1000f : i % 5 == 0 ? 1e-3f : 1f);
                using var wb = AllocatePadded(accelerator, raw); using var xb = accelerator.Allocate1D(x); using var ob = accelerator.Allocate1D<float>(N + 8);
                {
                    FusedDequantMatMul.PackedRows = true; ob.View.CopyFromCPU(Enumerable.Repeat(-7f, N + 8).ToArray()); mm.ForwardRows(xb.View, wb.View, ob.View.SubView(0, N), 1, K, N, type); await accelerator.SynchronizeAsync();
                    int sets = FusedDequantMatMul.PackedSets(K, accelerator.MaxGroupSize.X); string ran = mm.LastRowsKernel ?? "", wanted = $"q40-packed-{sets}x{K / 64}";
                    if (sets > 0 ? ran != wanted : ran.Contains("packed")) throw new Exception($"{K} -> {N}: ran {ran}, expected {(sets > 0 ? wanted : "another one")}"); if (sets == 0) continue;
                    seen.Add(ran); var got = await ob.CopyToHostAsync<float>(0, N + 8);
                    for (int n = 0; n < N; n++)
                    {
                        double s = 0, a = 0, b = 0; for (int k = 0; k < K; k++) { double p = x[k], q = rows[n][k]; s += p * q; a += p * p; b += q * q; } double off = Math.Abs(got[n] - s) / Math.Max(Math.Sqrt(a * b), 1e-9);
                        if (!(off < 1e-4)) throw new Exception($"{ran}, {K} -> {N}: output {n} = {got[n]:G9}, expected {s:G9}, off by {off:E1}"); worst = Math.Max(worst, off);
                    }
                    for (int n = N; n < N + 8; n++) if (got[n] != -7f) throw new Exception($"{ran}, {K} -> {N}: wrote behind its outputs");
                }
            }
            if (seen.Count < 8) throw new Exception($"only {string.Join(", ", seen)} ran");
        }
        finally { FusedDequantMatMul.PackedRows = packed; FusedDequantMatMul.ShapedRows = shaped; }
        Console.WriteLine($"[PackedQ40] {accelerator.AcceleratorType}: off by {worst:E1} of |row| |matrix row| at most; {string.Join(", ", seen)}");
    });

    /// <summary>
    /// A feed-forward's gate and up products and their activation in one launch for one row (<see cref="FusedDequantMatMul.TryPackedGatedRow"/>) against the activation in float64 of the two sums in float64: both types, the three activations, several sets a
    /// group, and numbers of outputs that do not fill the last set, whose neighbours in memory must stay as they are.
    /// </summary>
    [TestMethod(Timeout = 240000)]
    public async Task Gemv_PackedGated_MatchesFloat64() => await RunTest(async accelerator =>
    {
        if (accelerator.AcceleratorType is not (AcceleratorType.Cuda or AcceleratorType.OpenCL or AcceleratorType.WebGPU) || accelerator.MaxGroupSize.X < 160) throw new UnsupportedTestException("groups of 160 threads and more, and not WebGL, Wasm or a processor");
        using var mm = new FusedDequantMatMul(accelerator); bool? packed = FusedDequantMatMul.PackedRows, shaped = FusedDequantMatMul.ShapedRows; double worst = 0; var seen = new HashSet<string>();
        static double Act(GateKind kind, double g) => kind == GateKind.Silu ? g / (1 + Math.Exp(-g)) : kind == GateKind.GeluTanh ? .5 * g * (1 + Math.Tanh(Math.Sqrt(2 / Math.PI) * (g + .044715 * g * g * g))) : throw new NotSupportedException();
        try
        {
            FusedDequantMatMul.ShapedRows = null; FusedDequantMatMul.PackedRows = true;
            foreach (var type in new[] { GGMLType.Q4_K, GGMLType.Q4_0 })
                foreach (var (K, N) in new[] { (1024, 40), (1536, 1), (1536, 1027), (2048, 130), (2560, 1030), (6144, 9), (16384, 7) })
                {
                    var rng = new Random(K + N); int rowBytes = RowBytes(type, K); byte[] rawG = new byte[N * rowBytes], rawU = new byte[N * rowBytes]; float[][] g = new float[N][], u = new float[N][];
                    for (int n = 0; n < N; n++) { var one = MakeBlocks(type, K, rng); Buffer.BlockCopy(one, 0, rawG, n * rowBytes, rowBytes); g[n] = ReferenceDequant(type, one, K); one = MakeBlocks(type, K, rng); Buffer.BlockCopy(one, 0, rawU, n * rowBytes, rowBytes); u[n] = ReferenceDequant(type, one, K); }
                    // sums of a few units, where the activations bend
                    double size = Math.Sqrt(g[0].Sum(v => (double)v * v)); var x = new float[K]; for (int i = 0; i < K; i++) x[i] = i / 32 % 7 == 3 ? 0f : (float)((rng.NextDouble() * 2 - 1) * 3 / size);
                    double len = Math.Sqrt(x.Sum(v => (double)v * v)), most = size * len;
                    using var gb = AllocatePadded(accelerator, rawG); using var ub = AllocatePadded(accelerator, rawU); using var xb = accelerator.Allocate1D(x); using var ob = accelerator.Allocate1D<float>(N + 8);
                    foreach (var kind in new[] { GateKind.Silu, GateKind.GeluTanh })
                    {
                        ob.View.CopyFromCPU(Enumerable.Repeat(-7f, N + 8).ToArray()); if (!mm.TryPackedGatedRow(xb.View, gb.View, ub.View, type, ob.View.SubView(0, N), K, N, kind)) throw new Exception($"{type} {K} -> {N}: not taken");
                        await accelerator.SynchronizeAsync(); seen.Add(mm.LastRowsKernel!); var got = await ob.CopyToHostAsync<float>(0, N + 8);
                        for (int n = 0; n < N; n++)
                        {
                            double a = 0, b = 0; for (int k = 0; k < K; k++) { a += (double)x[k] * g[n][k]; b += (double)x[k] * u[n][k]; } double want = Act(kind, a) * b, off = Math.Abs(got[n] - want) / (most * (1 + Math.Abs(a) + Math.Abs(b)));      // an error of a sum is a part of |row| |matrix row|
                            if (!(off < 1e-5)) throw new Exception($"{mm.LastRowsKernel} {kind}, {K} -> {N}: output {n} = {got[n]:G9}, expected {want:G9} (gate {a:G5}, up {b:G5}), off by {off:E1}"); worst = Math.Max(worst, off);
                        }
                        for (int n = N; n < N + 8; n++) if (got[n] != -7f) throw new Exception($"{mm.LastRowsKernel}, {K} -> {N}: wrote behind its outputs");
                    }
                }
            if (seen.Count < 12) throw new Exception($"only {string.Join(", ", seen)} ran");
        }
        finally { FusedDequantMatMul.PackedRows = packed; FusedDequantMatMul.ShapedRows = shaped; }
        Console.WriteLine($"[PackedGated] {accelerator.AcceleratorType}: off by {worst:E1} at most; {string.Join(", ", seen)}");
    });

    /// <summary>
    /// A prompt's rows times a Q4_K matrix with 16-bit activations on the int8 tensor cores against float64: every way the kernel is launched (a 32-row and a 128-row tile, K split over the card or not), rows and outputs that do not
    /// fill the last tile, a block of zeros, and values a thousand times as large as their neighbours, as real activations have them. An output's error is taken as a part of
    /// |row| |matrix row|: the 32 values of a block share one step, so beside a value a thousand times as large the others are rounded more coarsely than in fp16, but by less than fp16 rounds the large one. By that measure it must be no less
    /// exact than the product with fp16 activations. What real models make of it: GGUFKVDIST stores=in16,act16 (12-29: closer to fp32 than fp16 activations in Gemma 3 4B, Gemma 4 E4B, Mistral 7B and Qwen3 4B).
    /// </summary>
    [TestMethod(Timeout = 240000)]
    public async Task Gemm_Act16_MatchesFloat64_AndIsNoLessExact() => await RunTest(async accelerator =>
    {
        if (accelerator.AcceleratorType != AcceleratorType.Cuda || !CudaCaps.TensorCores(accelerator)) throw new UnsupportedTestException("the tensor-core products run on CUDA sm_80+");
        using var mm = new FusedDequantMatMul(accelerator); bool? saved = FusedDequantMatMul.Act16; bool tiles = FusedDequantMatMul.EvenTiles, rows16 = FusedDequantMatMul.Rows16, half = FusedDequantMatMul.Rows16Half; var rounding = FusedDequantMatMul.Rounding; FusedDequantMatMul.Rounding = ProductRounding.Exact; var ways = new HashSet<string>(); double worst16 = 0, worstBefore = 0, sum16 = 0, sumBefore = 0;
        try
        {
            foreach (var (M, K, N) in new[] { (9, 256, 64), (12, 256, 200), (29, 1536, 256), (33, 512, 131), (64, 2048, 1536), (65, 2560, 1024), (128, 1024, 2048), (200, 2560, 1000), (256, 768, 6144), (300, 1536, 2100) })
            {
                var rng = new Random(M + K + N); int rowBytes = RowBytes(GGMLType.Q4_K, K); var raw = new byte[N * rowBytes]; var rows = new float[N][];
                for (int n = 0; n < N; n++) { var one = MakeBlocks(GGMLType.Q4_K, K, rng); Buffer.BlockCopy(one, 0, raw, n * rowBytes, rowBytes); rows[n] = ReferenceDequant(GGMLType.Q4_K, one, K); }
                var x = new float[M * K];
                for (int i = 0; i < x.Length; i++) x[i] = (float)(rng.NextDouble() * 2 - 1) * (i % K / 32 % 7 == 3 ? 0f : i % 611 == 0 ? 1000f : i % 5 == 0 ? 1e-3f : 1f);
                var want = new double[M * N]; var size = new double[M * N];
                Parallel.For(0, M, m => { for (int n = 0; n < N; n++) { double s = 0, a = 0, b = 0; var w = rows[n]; for (int k = 0; k < K; k++) { double p = x[m * K + k], q = w[k]; s += p * q; a += p * p; b += q * q; } want[m * N + n] = s; size[m * N + n] = Math.Sqrt(a * b); } });
                using var wb = AllocatePadded(accelerator, raw); using var xb = accelerator.Allocate1D(x); using var ob = accelerator.Allocate1D(Enumerable.Repeat(-7f, M * N + 8).ToArray());
                FusedDequantMatMul.Act16 = null; mm.Forward(xb.View, wb.View, ob.View.SubView(0, M * N), M, K, N, GGMLType.Q4_K); bool large = (long)M * K * N >= 190_000_000 && M <= 256;
                if (FusedDequantMatMul.MmaScratchMinRows == null && mm.LastGemmKernel.StartsWith("mma-s16") != large) throw new Exception($"{M} x {K} -> {N}: chose {mm.LastGemmKernel}");
                async Task<(double Worst, double Mean)> Run(bool act16)
                {
                    FusedDequantMatMul.Act16 = act16; mm.Forward(xb.View, wb.View, ob.View.SubView(0, M * N), M, K, N, GGMLType.Q4_K); await accelerator.SynchronizeAsync(); var got = await ob.CopyToHostAsync<float>(0, M * N + 8);
                    if (mm.LastGemmKernel.StartsWith("mma-s16") != act16) throw new Exception($"{M} x {K} -> {N}: ran {mm.LastGemmKernel}"); if (act16) ways.Add(mm.LastGemmKernel);
                    double worst = 0, mean = 0;
                    for (int i = 0; i < want.Length; i++) { double off = Math.Abs(got[i] - want[i]) / Math.Max(size[i], 1e-9); if (!(off < (act16 ? 1e-4 : 1e-3))) throw new Exception($"{mm.LastGemmKernel}, {M} x {K} -> {N}, row {i / N}, output {i % N}: {got[i]:G7}, float64 {want[i]:G7}"); worst = Math.Max(worst, off); mean += off / want.Length; }
                    for (int i = want.Length; i < got.Length; i++) if (got[i] != -7f) throw new Exception($"{mm.LastGemmKernel}, {M} x {K} -> {N}: wrote behind its outputs");
                    return (worst, mean);
                }
                // more than 64 rows: the kernel that takes the rows as fragments has the bits of the one that stages them, a group a tile and with the tiles cut in the middle of a block of 256 weights
                if (M > 64) foreach (int? groups in new int?[] { null, 3, 7 })
                {
                    float[]? staged = null; (FusedDequantMatMul.Act16, FusedDequantMatMul.EvenTiles, FusedDequantMatMul.ProductGroups) = (true, groups != null, groups);
                    foreach (bool fragments in new[] { false, true })
                    {
                        FusedDequantMatMul.Rows16 = fragments; ob.View.CopyFromCPU(Enumerable.Repeat(-7f, M * N + 8).ToArray()); mm.Forward(xb.View, wb.View, ob.View.SubView(0, M * N), M, K, N, GGMLType.Q4_K); await accelerator.SynchronizeAsync(); var got = await ob.CopyToHostAsync<float>(0, M * N + 8);
                        if (mm.LastGemmKernel.Contains("-rows") != fragments) throw new Exception($"{M} x {K} -> {N}: ran {mm.LastGemmKernel}"); if (staged == null) { staged = got; continue; }
                        for (int i = 0; i < got.Length; i++) if (BitConverter.SingleToInt32Bits(got[i]) != BitConverter.SingleToInt32Bits(staged[i])) throw new Exception($"{mm.LastGemmKernel}, {M} x {K} -> {N}, {groups} parts, row {i / N}, output {i % N}: {got[i]:G9}, staged {staged[i]:G9}");
                    }
                    (FusedDequantMatMul.EvenTiles, FusedDequantMatMul.ProductGroups, FusedDequantMatMul.Rows16) = (tiles, null, rows16);
                }
                // the same rows in fp16 with sums in fp16 over 32 products: off by less than 1E-3 as well, whole tiles and shared ones
                if (M > 64) foreach (int? groups in new int?[] { null, 7 })
                {
                    (FusedDequantMatMul.Act16, FusedDequantMatMul.EvenTiles, FusedDequantMatMul.ProductGroups, FusedDequantMatMul.Rows16Half) = (true, groups != null, groups, true);
                    ob.View.CopyFromCPU(Enumerable.Repeat(-7f, M * N + 8).ToArray()); mm.Forward(xb.View, wb.View, ob.View.SubView(0, M * N), M, K, N, GGMLType.Q4_K); await accelerator.SynchronizeAsync(); var got = await ob.CopyToHostAsync<float>(0, M * N + 8);
                    if (!mm.LastGemmKernel.StartsWith("mma-h16")) throw new Exception($"{M} x {K} -> {N}: ran {mm.LastGemmKernel}"); double most = 0;
                    for (int i = 0; i < want.Length; i++) { double off = Math.Abs(got[i] - want[i]) / Math.Max(size[i], 1e-9); if (!(off < 1e-3)) throw new Exception($"{mm.LastGemmKernel}, {M} x {K} -> {N}, row {i / N}, output {i % N}: {got[i]:G7}, float64 {want[i]:G7}"); most = Math.Max(most, off); }
                    for (int i = want.Length; i < got.Length; i++) if (got[i] != -7f) throw new Exception($"{mm.LastGemmKernel}, {M} x {K} -> {N}: wrote behind its outputs");
                    (FusedDequantMatMul.EvenTiles, FusedDequantMatMul.ProductGroups, FusedDequantMatMul.Rows16Half) = (tiles, null, half); Console.WriteLine($"[Act16] {M} x {K} -> {N}: {mm.LastGemmKernel} off by {most:E1} at most");
                }
                var before = await Run(false); var now = await Run(true); worst16 = Math.Max(worst16, now.Worst); worstBefore = Math.Max(worstBefore, before.Worst); sum16 += now.Mean; sumBefore += before.Mean;
                Console.WriteLine($"[Act16] {M} x {K} -> {N}: off by {now.Worst:E1} at most, {now.Mean:E1} on average ({mm.LastGemmKernel}); fp16 activations {before.Worst:E1}, {before.Mean:E1}");
            }
        }
        finally { FusedDequantMatMul.Act16 = saved; FusedDequantMatMul.Rounding = rounding; (FusedDequantMatMul.EvenTiles, FusedDequantMatMul.ProductGroups, FusedDequantMatMul.Rows16, FusedDequantMatMul.Rows16Half) = (tiles, null, rows16, half); }
        if (ways.Count != 4) throw new Exception($"only these ran: {string.Join(", ", ways)}");
        if (sum16 > sumBefore || worst16 > worstBefore) throw new Exception($"less exact than fp16 activations: {worst16:E1} at most and {sum16 / 10:E1} on average, before {worstBefore:E1} and {sumBefore / 10:E1}");
        Console.WriteLine($"[Act16] {worst16:E1} at most, {sum16 / 10:E1} on average; fp16 activations {worstBefore:E1}, {sumBefore / 10:E1}");
    });

    /// <summary>
    /// The rounded inputs that packed products share (<see cref="FusedDequantMatMul.PackedInputLaunches"/>): made once for the matrices that name the same row, and made again for another name, another place, another run of the graph and without a name,
    /// each time with other numbers in the same memory, where a stale copy would give the last answer. The same bits as a product that rounds for itself.
    /// </summary>
    [TestMethod(Timeout = 120000)]
    public async Task Gemv_PackedInputs_AreSharedAndNeverStale() => await RunTest(async accelerator =>
    {
        if (accelerator.AcceleratorType is not (AcceleratorType.Cuda or AcceleratorType.OpenCL or AcceleratorType.WebGPU)) throw new UnsupportedTestException("packed rows do not run here");
        const int K = 2560, N = 64; using var _rows = PinShapedRows(false); var rng = new Random(3); bool? packed = FusedDequantMatMul.PackedRows; using var mm = new FusedDequantMatMul(accelerator); using var fresh = new FusedDequantMatMul(accelerator);
        byte[] Weights() { var raw = new byte[N * K / 256 * 144]; rng.NextBytes(raw); for (int b = 0; b < raw.Length; b += 144) raw[b + 1] = raw[b + 3] = 0x10; return raw; }
        float[] Row() => Enumerable.Range(0, K).Select(_ => rng.NextSingle() - .5f).ToArray();
        using var one = accelerator.Allocate1D(Weights()); using var two = accelerator.Allocate1D(Weights()); using var x = accelerator.Allocate1D<float>(2 * K); using var y = accelerator.Allocate1D<float>(N); using var z = accelerator.Allocate1D<float>(N);
        try
        {
            FusedDequantMatMul.PackedRows = true;
            async Task Product(string what, MemoryBuffer1D<byte, Stride1D.Dense> w, string? row, int at, bool other, int launches)
            {
                if (other) { await accelerator.SynchronizeAsync(); x.View.SubView(at, K).CopyFromCPU(Row()); }
                long before = mm.PackedInputLaunches; mm.ForwardRows(x.View.SubView(at, K), w.View, y.View, 1, K, N, GGMLType.Q4_K, null, row); fresh.ForwardRows(x.View.SubView(at, K), w.View, z.View, 1, K, N, GGMLType.Q4_K);
                await accelerator.SynchronizeAsync(); var a = await y.CopyToHostAsync<float>(); var b = await z.CopyToHostAsync<float>();
                if (!mm.LastRowsKernel!.Contains("packed")) throw new Exception($"{what}: ran {mm.LastRowsKernel}"); if (mm.PackedInputLaunches - before != launches) throw new Exception($"{what}: rounded {mm.PackedInputLaunches - before} times, expected {launches}");
                for (int i = 0; i < N; i++) if (a[i] != b[i]) throw new Exception($"{what}, output {i}: {a[i]}, and {b[i]} when it rounds for itself");
            }
            await Product("the first", one, "h", 0, true, 1); await Product("the same row, another matrix", two, "h", 0, false, 0); await Product("another name", one, "g", 0, true, 1); await Product("another place", one, "g", K, true, 1);
            await Product("no name", one, null, K, true, 1); await Product("no name again", one, null, K, true, 1); await Product("a name behind no name", one, "g", K, true, 1);
            // what a run of a graph does first
            SpawnDev.ILGPU.ML.Graph.GraphExecutor.ForwardGeneration++; await Product("the same name in another run", one, "g", K, true, 1); await Product("and shared there", two, "g", K, false, 0);
        }
        finally { FusedDequantMatMul.PackedRows = packed; }
    });
}
