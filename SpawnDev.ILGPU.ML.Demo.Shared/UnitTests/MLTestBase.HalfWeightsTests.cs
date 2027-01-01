using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.Kernels;
using SpawnDev.ILGPU.ML.Operators;
using SpawnDev.ILGPU.ML.Tensors;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.ML.Demo.Shared.UnitTests;

public abstract partial class MLTestBase
{
    // fp32 values that a BF16 file can hold: the low half of the word is 0
    private static float[] LikeBF16(int count, int seed, float scale)
    {
        var v = RandomFloats(count, seed); for (int i = 0; i < count; i++) v[i] = BitConverter.Int32BitsToSingle(BitConverter.SingleToInt32Bits(v[i] * scale) & unchecked((int)0xffff0000)); return v;
    }

    /// <summary>One to fifteen rows times an fp16 and a bf16 matrix (<see cref="DenseRows"/>): the bits of the fp32 matrix with the same values, tiny and subnormal ones among them, and nothing written past the end.
    /// WebGPU leaves it to the driver whether a product and a sum are rounded once or twice, in each kernel anew: there the sums may differ by a millionth of |row| |matrix column|.</summary>
    [TestMethod(Timeout = 240000)]
    public async Task DenseRows_Fp16_HasTheBitsOfFp32() => await RunTest(async accelerator =>
    {
        if (accelerator.AcceleratorType is not (AcceleratorType.Cuda or AcceleratorType.OpenCL or AcceleratorType.WebGPU)) throw new UnsupportedTestException("the fp16 form runs on CUDA, OpenCL and WebGPU");
        bool? saved = DenseRows.Enabled;
        try
        {
            DenseRows.Enabled = true; var dense = new DenseRows(accelerator);
            foreach (bool brain in new[] { false, true })
            foreach (var (K, N) in new[] { (2560, 256), (256, 2560), (300, 136), (7, 600), (64, 8192), (2560, 10752) })
            {
                // the 16 bits of each value, and the value they stand for
                var h = RandomFloats(K * N, seed: 780 + N).Select((v, i) => { v = i % 97 == 0 ? v * 1e-6f : v; return brain ? (short)(BitConverter.SingleToInt32Bits(v) >> 16) : BitConverter.HalfToInt16Bits((System.Half)v); }).ToArray();
                float[] w = h.Select(v => brain ? BitConverter.Int32BitsToSingle(v << 16) : (float)BitConverter.Int16BitsToHalf(v)).ToArray(), x = RandomFloats(15 * K, seed: 790 + K);
                using var xb = accelerator.Allocate1D(x); using var wb = accelerator.Allocate1D(w); using var ob = accelerator.Allocate1D<float>(15 * N + 16); using var hb = accelerator.Allocate1D<short>(K * N);
                hb.View.BaseView.CopyFromCPU(h);
                var expected = new float[15 * N]; bool bits = accelerator.AcceleratorType != AcceleratorType.WebGPU; double most = w.Max(v => Math.Abs((double)v)) * Math.Sqrt(K); var room = Enumerable.Range(0, 15).Select(m => 1e-6 * most * Math.Sqrt(x.Skip(m * K).Take(K).Sum(v => (double)v * v))).ToArray();
                for (int m = 0; m < 15; m++)
                {
                    if (!dense.TryRun(xb.View.SubView(m * K, K), wb.View, ob.View, 1, K, N)) throw new Exception($"{K} -> {N}: fp32 did not run");
                    await accelerator.SynchronizeAsync(); (await ob.CopyToHostAsync<float>(0, N)).CopyTo(expected, m * N);
                }
                foreach (int M in new[] { 1, 2, 8, 9, 15 })
                {
                    ob.View.CopyFromCPU(Enumerable.Repeat(-7f, 15 * N + 16).ToArray());
                    if (!(brain ? dense.TryRun(xb.View, hb.View.Cast<short, BFloat16>(), ob.View, M, K, N) : dense.TryRun(xb.View, hb.View.Cast<short, global::ILGPU.Half>(), ob.View, M, K, N))) throw new Exception($"{K} -> {N}: {(brain ? "bf16" : "fp16")} did not run");
                    await accelerator.SynchronizeAsync(); var got = await ob.CopyToHostAsync<float>(0, 15 * N + 16);
                    for (int i = 0; i < got.Length; i++)
                        if (bits || i >= M * N ? BitConverter.SingleToInt32Bits(got[i]) != BitConverter.SingleToInt32Bits(i < M * N ? expected[i] : -7f) : !(Math.Abs((double)got[i] - expected[i]) <= room[i / N])) throw new Exception($"{K} -> {N}, {M} rows{(brain ? " (bf16)" : "")}: output {i} is {got[i]:G9}, with fp32 {(i < M * N ? expected[i] : -7f):G9}");
                }
            }
        }
        finally { DenseRows.Enabled = saved; }
    });

    /// <summary>A matrix becomes fp16 when it is loaded only if it loses nothing (<see cref="HalfWeights"/>): BF16 values do, stored as BF16 or as fp32, and arrive transposed with their values; real fp32 values, one that is too large and a NaN do not.</summary>
    [TestMethod(Timeout = 120000)]
    public async Task HalfWeights_OnlyWhereNothingIsLost() => await RunTest(async accelerator =>
    {
        if (!CudaCaps.TuringTensorCores(accelerator)) throw new UnsupportedTestException("CUDA with tensor cores");
        const int K = 256, N = 2560; using var registry = new OperatorRegistry(accelerator); var owned = new List<IDisposable>();
        try
        {
            Tensor? Take(float[] file) { using var b = accelerator.Allocate1D(file); return HalfWeights.TryTake(accelerator, registry.Transpose, b.View, new[] { K, N }, "w", owned); }
            async Task Check(Tensor? t, float[] file, string what)
            {
                if (t == null || !t.IsHalf) throw new Exception($"{what}: not taken"); var got = await t.HalfData.CopyToHostAsync();
                for (int k = 0; k < K; k++) for (int n = 0; n < N; n++)
                { float want = (float)(System.Half)file[n * K + k], is_ = (float)got[k * N + n]; if (want != is_) throw new Exception($"{what}: [{k}, {n}] is {is_:G9}, not {want:G9}"); }
            }
            var file = LikeBF16(K * N, 81, 0.02f); file[5] = BitConverter.Int32BitsToSingle(0x33910000);            // 6.75e-8, not a value of fp16
            await Check(Take(file), file, "BF16 values as fp32");
            using (var bytes = accelerator.Allocate1D(file.Select(v => (short)(BitConverter.SingleToInt32Bits(v) >> 16)).ToArray()))
                await Check(HalfWeights.TryTake(accelerator, registry.Transpose, bytes.View.Cast<short, global::ILGPU.BFloat16>(), new[] { K, N }, "w", owned), file, "BF16");
            int before = owned.Count;
            if (Take(RandomFloats(K * N, 82)) != null) throw new Exception("fp32 values were rounded to fp16");
            foreach (float bad in new[] { 1e6f, float.NaN, float.PositiveInfinity }) { var one = (float[])file.Clone(); one[K * N - 1] = bad; if (Take(one) != null) throw new Exception($"a matrix with {bad} was taken"); }
            if (owned.Count != before) throw new Exception("a matrix that was not taken left a buffer");
        }
        finally { foreach (var o in owned) o.Dispose(); }
    });
}
