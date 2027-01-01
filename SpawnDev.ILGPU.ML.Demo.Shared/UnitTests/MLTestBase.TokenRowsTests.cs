using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.GGUF;
using SpawnDev.ILGPU.ML.Kernels;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.ML.Demo.Shared.UnitTests;

public abstract partial class MLTestBase
{
    /// <summary>
    /// A few tokens times a quantized matrix with the weights read once for all of them (<see cref="FusedDequantMatMul.TokenRows"/>): every type and layout of a group against the products in double precision, and each token with the bits it has
    /// alone, whatever stands beside it and wherever it stands. Outputs that are no multiple of a thread's, one output, and tokens a million times as large as their neighbours are among them.
    /// </summary>
    [TestMethod(Timeout = 120000)]
    public async Task TokenRows_MatchTheReference_AndEachTokenAlone() => await RunTest(async accelerator =>
    {
        using var mm = new FusedDequantMatMul(accelerator); bool? saved = FusedDequantMatMul.TokenRows; bool cores = FusedDequantMatMul.TokenCores, sm75 = FusedDequantMatMul.ForceSm75Mma; var wrong = new List<string>(); double worst = 0; int ran = 0;
        try
        {
            FusedDequantMatMul.TokenRows = true;
            foreach (var (onCores, turing) in new[] { (true, false), (true, true), (false, false) })      // the tensor cores, where there are any, Turing's form of them, and the ordinary ones
            foreach (var type in new[] { GGMLType.Q4_K, GGMLType.Q5_K, GGMLType.Q6_K, GGMLType.Q4_0, GGMLType.Q8_0 })
                foreach (var (K, N) in new[] { (256, 1536), (512, 7), (1536, 256), (2048, 203), (2560, 1), (2560, 333), (10240, 64), (12288, 9), (128, 40) })
                {
                    if (K % 256 != 0 && type is not (GGMLType.Q4_0 or GGMLType.Q8_0)) continue;
                    if (turing && accelerator.AcceleratorType != AcceleratorType.Cuda) continue; FusedDequantMatMul.TokenCores = onCores; FusedDequantMatMul.ForceSm75Mma = turing || sm75; var rng = new Random(29 + K + N); int width = RowBytes(type, K); var bytes = new byte[N * width]; var rows = new float[N][];
                    for (int n = 0; n < N; n++) { var one = MakeBlocks(type, K, rng); Buffer.BlockCopy(one, 0, bytes, n * width, width); rows[n] = ReferenceDequant(type, one, K); }
                    const int most = FusedDequantMatMul.RowsMax; var x = new float[most * K]; for (int i = 0; i < x.Length; i++) x[i] = (float)(rng.NextDouble() * 2 - 1) * (i / K == 2 ? 1e6f : i / K == 4 ? 1e-6f : 1f);
                    for (int k = 0; k < 32; k++) x[k] = 0f;      // a block of 32 inputs that has no largest one
                    using var w = AllocatePadded(accelerator, bytes); using var input = accelerator.Allocate1D(x); using var output = accelerator.Allocate1D<float>((long)most * N + 4);
                    async Task<float[]?> Run(int first, int count)
                    {
                        output.View.MemSet((byte)0xFF);      // not a number
                        mm.ForwardRows(input.View.SubView((long)first * K, (long)count * K), w.View, output.View, count, K, N, type);
                        if (mm.LastRowsKernel?.StartsWith("tokens-", StringComparison.Ordinal) != true) return null;
                        var got = await output.View.CopyToHostAsync(); if (got.Skip(count * N).Any(v => !float.IsNaN(v))) wrong.Add($"{type} {K} -> {N}, {count} tokens: wrote behind its last output"); return got[..(count * N)];
                    }
                    var all = await Run(0, most); if (all == null) { if (accelerator.AcceleratorType == AcceleratorType.Cuda && mm.CanShuffle32) wrong.Add($"{type} {K} -> {N}: ran on {mm.LastRowsKernel}"); continue; }
                    ran++;
                    for (int m = 0; m < most; m++)
                    {
                        double size = 0, off = 0;
                        for (int n = 0; n < N; n++)
                        {
                            double want = 0, parts = 0; for (int k = 0; k < K; k++) { double p = (double)x[m * K + k] * rows[n][k]; want += p; parts += p * p; }
                            size = Math.Max(size, Math.Sqrt(parts)); double d = Math.Abs(all[m * N + n] - want); off = double.IsNaN(d) ? double.PositiveInfinity : Math.Max(off, d);
                        }
                        worst = Math.Max(worst, off / size); if (!(off <= 2e-4 * size)) wrong.Add($"{type} {K} -> {N}, token {m}: {off:E1} off, the products' size is {size:E1}");
                    }
                    foreach (var (first, count) in new[] { (0, 1), (2, 1), (7, 1), (1, 2), (0, 5), (3, 5) })
                    {
                        var got = (await Run(first, count))!; int at = Enumerable.Range(0, got.Length).FirstOrDefault(i => BitConverter.SingleToInt32Bits(got[i]) != BitConverter.SingleToInt32Bits(all[first * N + i]), -1);
                        if (at >= 0) wrong.Add($"{type} {K} -> {N}: token {first + at / N} of tokens {first} to {first + count - 1} has {got[at]:R} at {at % N}, among eight {all[first * N + at]:R}");
                    }
                }
        }
        finally { FusedDequantMatMul.TokenRows = saved; FusedDequantMatMul.TokenCores = cores; FusedDequantMatMul.ForceSm75Mma = sm75; }
        if (wrong.Count > 0) throw new Exception($"{wrong.Count}: {string.Join("; ", wrong.Take(8))}");
        if (ran == 0) throw new UnsupportedTestException("no kernel for several tokens with 16-bit inputs here");
        Console.WriteLine($"[TokenRows] {accelerator.AcceleratorType}: {ran} matrices, at most {worst:E1} of the products' size from the reference");
    });

    /// <summary>
    /// 1 to 8 tokens times the matrices of Gemma 4 E4B and E2B, the kernels before and the one that reads the weights once (<see cref="FusedDequantMatMul.TokenRows"/>), by turns; "of one": against one token on the kernel before. Lines start with [TokenRows].
    /// </summary>
    [TestMethod(Timeout = 300000, Category = "Benchmark")]
    public async Task Benchmark_TokenRows_ByTurns() => await RunTest(async accelerator =>
    {
        if (accelerator.AcceleratorType is AcceleratorType.WebGL or AcceleratorType.Wasm or AcceleratorType.CPU or AcceleratorType.Velocity) throw new UnsupportedTestException("these kernels do not run here, or not for speed");
        bool? saved = FusedDequantMatMul.TokenRows; const int calls = 40, rounds = 8; var rng = new Random(5); using var mm = new FusedDequantMatMul(accelerator);
        try
        {
            foreach (var (type, K, N) in new[] {
                (GGMLType.Q4_K, 2560, 10240), (GGMLType.Q4_K, 10240, 2560), (GGMLType.Q4_K, 2560, 2048), (GGMLType.Q4_K, 2048, 2560), (GGMLType.Q4_K, 2560, 512), (GGMLType.Q4_K, 2560, 262144), (GGMLType.Q4_K, 4096, 12288),
                (GGMLType.Q6_K, 10240, 2560), (GGMLType.Q6_K, 2560, 512), (GGMLType.Q6_K, 1536, 262144), (GGMLType.Q6_K, 2560, 262144),
                (GGMLType.Q4_0, 1536, 12288), (GGMLType.Q4_0, 12288, 1536), (GGMLType.Q4_0, 1536, 6144), (GGMLType.Q4_0, 6144, 1536), (GGMLType.Q4_0, 1536, 2048), (GGMLType.Q4_0, 1536, 256), (GGMLType.Q4_0, 256, 1536),
                (GGMLType.Q5_K, 2048, 12288), (GGMLType.Q5_K, 2560, 10240), (GGMLType.Q5_K, 2048, 512), (GGMLType.Q8_0, 2048, 12288), (GGMLType.Q8_0, 12288, 2048), (GGMLType.Q8_0, 1024, 3072), (GGMLType.Q8_0, 256, 2048), (GGMLType.Q8_0, 256, 262144) })
            {
                if (OperatingSystem.IsBrowser() && (long)N * RowBytes(type, K) > 400L << 20) continue;      // written here first: too much for a page's own memory (gate 578)
                var raw = new byte[(long)N * RowBytes(type, K)]; rng.NextBytes(raw); int block = RowBytes(type, 256);
                for (long b = 0; b < raw.Length; b += type is GGMLType.Q4_0 ? 18 : type is GGMLType.Q8_0 ? 34 : block) foreach (int at in type is GGMLType.Q4_0 or GGMLType.Q8_0 ? new[] { 0 } : type == GGMLType.Q6_K ? new[] { 208 } : new[] { 0, 2 }) raw[b + at + 1] = 0x10;      // scales that are small ordinary numbers
                int copies = (int)Math.Clamp((160L << 20) / raw.Length, 1, calls), times = raw.Length > 100 << 20 ? 8 : calls; var ws = Enumerable.Range(0, copies).Select(_ => AllocatePadded(accelerator, raw)).ToArray();
                try
                {
                    using var x = accelerator.Allocate1D(Enumerable.Range(0, 8 * K).Select(_ => rng.NextSingle() - .5f).ToArray()); using var o = accelerator.Allocate1D<float>(8L * N); var line = new List<string>(); double one = 0;
                    foreach (int M in new[] { 1, 2, 5, 8 })
                    {
                        var us = new[] { new List<double>(), new List<double>() }; var names = new string?[2];
                        for (int r = 0; r < rounds; r++)
                            for (int way = 0; way < 2; way++)
                            {
                                FusedDequantMatMul.TokenRows = way == 1; var t = System.Diagnostics.Stopwatch.StartNew(); for (int i = 0; i < times; i++) mm.ForwardRows(x.View, ws[i % copies].View, o.View, M, K, N, type); await accelerator.SynchronizeAsync();
                                names[way] = mm.LastRowsKernel; if (r > 1) us[way].Add(t.Elapsed.TotalMilliseconds * 1000 / times);
                            }
                        double Middle(List<double> v) => v.Order().ElementAt(v.Count / 2); double before = Middle(us[0]), now = Middle(us[1]); if (M == 1) one = before;
                        line.Add($"{M}: {before:F0} ({names[0]}) / {now:F0} us, {before / now:F2}x, {now / one:F2} of one{(M == 1 ? $", {raw.Length / now / 1000:F0} GB/s" : "")}"); if (names[1]?.StartsWith("tokens-") != true) line.Add("not taken");
                    }
                    Console.WriteLine($"[TokenRows] {accelerator.AcceleratorType} {type} {K} -> {N}: {string.Join("; ", line)}");
                }
                finally { foreach (var w in ws) w.Dispose(); }
            }
        }
        finally { FusedDequantMatMul.TokenRows = saved; }
    });
}
