using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.GGUF;
using SpawnDev.ILGPU.ML.Kernels;
using SpawnDev.UnitTesting;
using static SpawnDev.ILGPU.ML.Kernels.FusedDequantMatMul;

namespace SpawnDev.ILGPU.ML.Demo.Shared.UnitTests;

public abstract partial class MLTestBase
{
    /// <summary>
    /// Rows with numbers past fp16's 65,504 (the tensor cores take rows as fp16): such a row's outputs are right in every kernel a prompt can take, and the rows beside it keep their bits. 2026-12-29: a tiny LFM2 with random weights gave a product
    /// 2E9, which became infinity and then no number at all.
    /// </summary>
    [TestMethod(Timeout = 300000)]
    public async Task<string> PromptProducts_RowsPastFp16_AreRight() => await RunTestWithResult(async accelerator =>
    {
        bool cuda = accelerator.AcceleratorType == AcceleratorType.Cuda; const float Big = 1 << 24;
        var saved = (EnableMmaGemm, Packed16, Packed16SmallTiles, HalfSums, Act16, MmaScratchMinRows, ForceSm75Mma, EnableWrittenOutAll, Rows8, Rounding, Rows8Of8);
        void Set(bool mma = true, int? packed = null, int? small = null, int half = 0, bool? act = null, int? written = null, bool turing = false, bool all = true, bool? eight = null, ProductRounding rounding = ProductRounding.LikeLlamaCpp, bool? of8 = null) =>
            (EnableMmaGemm, Packed16, Packed16SmallTiles, HalfSums, Act16, MmaScratchMinRows, ForceSm75Mma, EnableWrittenOutAll, Rows8, Rounding, Rows8Of8) = (mma, packed, small, half, act, written, turing, all, eight, rounding, of8);
        var ways = new List<(string Name, Action Set)> { ("default", () => Set()) };
        if (cuda) ways.AddRange(new (string, Action)[]
        {
            ("no tensor cores", () => Set(mma: false)), ("exact", () => Set(rounding: ProductRounding.Exact)), ("8 bits", () => Set(act: true, eight: true)), ("int8 weights", () => Set(of8: true)), ("unpacked inside", () => Set(packed: 1, small: 0, act: false)), ("inside, 32 rows", () => Set(packed: 1, small: int.MaxValue, act: false)), ("inside, fp16 sums", () => Set(packed: 2, act: false)),
            ("written out", () => Set(packed: 0, act: false, written: 1)), ("written out, fp16 sums", () => Set(packed: 0, act: false, written: 1, half: 1)), ("packed weights", () => Set(packed: 0, act: false, written: int.MaxValue, all: false)),
            ("16 bits", () => Set(packed: 0, act: true)), ("Turing", () => Set(turing: true)), ("Turing inside", () => Set(packed: 1, act: false, turing: true)), ("Turing written out", () => Set(packed: 0, act: false, written: 1, turing: true)),
            ("Turing packed weights", () => Set(packed: 0, act: false, written: int.MaxValue, turing: true, all: false)),
        });
        var random = new Random(3); using var kernels = new FusedDequantMatMul(accelerator); var used = new SortedSet<string>(); int products = 0; double worst = 0; var wrong = new List<string>();
        try
        {
            foreach (var type in new[] { GGMLType.Q4_K, GGMLType.Q6_K, GGMLType.Q5_K, GGMLType.Q8_0, GGMLType.Q4_0, GGMLType.F16 })
                foreach (var (K, N) in cuda ? new[] { (256, 256), (1536, 640), (2560, 2048) } : new[] { (256, 64) })
                {
                    if (!Supports(type)) continue;
                    var bytes = new byte[type == GGMLType.F16 ? N * K * 2 : N * K / 256 * (int)GGMLTypes.TypeSize(type, 256)]; random.NextBytes(bytes);
                    if (type == GGMLType.F16) for (int i = 0; i < N * K; i++) BitConverter.TryWriteBytes(bytes.AsSpan(2 * i), (System.Half)(random.NextSingle() - .5f));
                    else { int block = type is GGMLType.Q8_0 or GGMLType.Q4_0 ? bytes.Length / (N * K / 32) : bytes.Length / (N * K / 256); for (int b = 0; b < bytes.Length; b += block) foreach (int at in type switch { GGMLType.Q6_K => new[] { 208 }, GGMLType.Q4_K or GGMLType.Q5_K => new[] { 0, 2 }, _ => new[] { 0 } }) bytes[b + at + 1] = 0x10; }
                    using var weights = accelerator.Allocate1D(bytes); double[][]? rounded6 = null;
                    foreach (int M in cuda ? new[] { 1, 2, 8, 9, 24, 70, 300 } : new[] { 1, 8, 24 })
                    {
                        var plainRows = new float[M * K]; for (int i = 0; i < plainRows.Length; i++) plainRows[i] = random.NextSingle() - .5f; var bigRows = new HashSet<int> { M - 1, M / 3 };
                        var mixed = plainRows.Select((v, i) => bigRows.Contains(i / K) ? v * Big : v).ToArray(); using var x = accelerator.Allocate1D(plainRows); using var y = accelerator.Allocate1D(mixed); using var output = accelerator.Allocate1D<float>(M * N);
                        // the rows as those of one expert, in tiles of its own size
                        int tileRows = type == GGMLType.F16 ? 0 : kernels.ExpertTileRows(type, K), tiles = tileRows == 0 ? 0 : (M + tileRows - 1) / tileRows; var plan = new int[Math.Max(1, tiles) * ExpertTileInts];
                        for (int i = 0; i < tiles; i++) (plan[i * ExpertTileInts + 3], plan[i * ExpertTileInts + 4]) = (i * tileRows, Math.Min(tileRows, M - i * tileRows)); using var planOnDevice = accelerator.Allocate1D(plan); bool experts = false;
                        async Task<float[]> Run(MemoryBuffer1D<float, Stride1D.Dense> input)
                        {
                            if (experts) kernels.ForwardExpertRows(input.View, weights.View, output.View, planOnDevice.View, 0, tiles, K, N, type); else kernels.Forward(input.View, weights.View, output.View, M, K, N, type);
                            await accelerator.SynchronizeAsync(); return await output.CopyToHostAsync<float>(0, M * N);
                        }
                        if (cuda) Set(mma: false); var right = await Run(x); double top = right.Max(v => (double)Math.Abs(v));
                        // kernels that round their inputs to 8 bits (ProductRounding.LikeLlamaCpp) are held to the product of the rounded rows, no less closely
                        float[]? rightOf8 = null; if (cuda && type is GGMLType.Q4_K or GGMLType.Q5_K or GGMLType.Q8_0 or GGMLType.Q4_0 && M > RowsMax) { using var x8 = accelerator.Allocate1D(Array.ConvertAll(RoundedAsGgmlDoes(plainRows), v => (float)v)); rightOf8 = await Run(x8); }
                        if (cuda && type == GGMLType.Q6_K && M > RowsMax)      // its weights are rounded too
                        {
                            rounded6 ??= Enumerable.Range(0, N).AsParallel().AsOrdered().Select(n => { var one = bytes.AsSpan(n * (bytes.Length / N), bytes.Length / N).ToArray(); return WeightsOfRows8Of8(type, one, ReferenceDequant(type, one, K)); }).ToArray();
                            var x8 = RoundedAsGgmlDoes(plainRows); var sums = new float[M * N]; int wide = System.Numerics.Vector<double>.Count;
                            Parallel.For(0, M * N, i => { var sum = System.Numerics.Vector<double>.Zero; var row = rounded6[i % N]; for (int k = 0, at = i / N * K; k < K; k += wide) sum += new System.Numerics.Vector<double>(x8, at + k) * new System.Numerics.Vector<double>(row, k); sums[i] = (float)System.Numerics.Vector.Sum(sum); }); rightOf8 = sums;
                        }
                        foreach (var (name, set) in tiles == 0 ? ways : ways.Append(("experts", () => { Set(); experts = true; })).Concat(cuda ? new (string, Action)[] { ("Turing experts", () => { Set(turing: true); experts = true; }) } : []))
                        {
                            experts = false; set(); var without = await Run(x); var with = await Run(y); string kernel = M <= RowsMax && !experts ? kernels.LastRowsKernel : kernels.LastGemmKernel; used.Add(kernel); products++; double off = 0; int changed = 0;
                            // "a + b": the whole tiles of 128 rows (64 with fewer) and the rows behind them, each by its own kernel
                            static bool In8(string k) => k.StartsWith("mma-s8-q4k-rows") || k.StartsWith("mma-s8-q5k-rows") || k.StartsWith("mma-s8-q40-rows") || k.StartsWith("mma-s8-w8-rows"); var parts = kernel.Split(" + "); int whole = parts.Length == 1 ? M : M > 128 ? M / 128 * 128 : M / 64 * 64;
                            for (int i = 0; i < with.Length; i++) if (bigRows.Contains(i / N)) { double d = Math.Abs(with[i] / (double)Big - (In8(parts[i / N < whole ? 0 : ^1]) ? rightOf8! : right)[i]) / top; off = d <= off ? off : double.IsNaN(d) ? double.PositiveInfinity : d; } else if (BitConverter.SingleToInt32Bits(with[i]) != BitConverter.SingleToInt32Bits(without[i])) changed++;
                            worst = Math.Max(worst, off); if (off > 1e-3 || changed > 0) wrong.Add($"{type} {M} x {K} -> {N}, {name} ({kernel}): off by {off:E1} of the largest output, {changed} values of other rows changed");
                        }
                    }
                }
        }
        finally { (EnableMmaGemm, Packed16, Packed16SmallTiles, HalfSums, Act16, MmaScratchMinRows, ForceSm75Mma, EnableWrittenOutAll, Rows8, Rounding, Rows8Of8) = saved; }
        if (wrong.Count > 0) throw new Exception($"{wrong.Count} of {products} products wrong: {string.Join("; ", wrong.Take(12))}");
        return $"{products} products, largest error {worst:E1} of the largest output; kernels: {string.Join(", ", used)}";
    });
}
