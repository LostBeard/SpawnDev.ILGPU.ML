using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.Operators;
using SpawnDev.ILGPU.ML.Tensors;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.ML.Demo.Shared.UnitTests;

public abstract partial class MLTestBase
{
    /// <summary>
    /// DynamicQuantizeLinear on the DEVICE against ONNX's definition on the host (round half to even): Op_DynamicQuantizeLinear_MatchesCpu hands its input over as a
    /// constant and so only runs the host shortcut. Sizes on both sides of the two-stage reduction, all values positive / all negative / all zero, the extremes at the
    /// ends, and values that land exactly between two steps.
    /// </summary>
    [TestMethod(Timeout = 60000)]
    public async Task DynamicQuantizeLinear_OnTheDevice_MatchesOnnxDefinition() => await RunTest(async accelerator =>
    {
        using var reg = new OperatorRegistry(accelerator); using var pool = new BufferPool(accelerator);
        var rnd = new Random(41);
        var cases = new List<(string Name, float[] X)>();
        foreach (int n in new[] { 1, 5, 4095, 4096, 4097, 100_003 })
        {
            var x = Enumerable.Range(0, n).Select(_ => (float)(rnd.NextDouble() * 5 - 2)).ToArray();
            x[^1] = 7.5f; x[0] = n > 1 ? -6.25f : 7.5f;
            cases.Add(($"{n} values", x));
        }
        cases.Add(("positive", Enumerable.Range(0, 5000).Select(_ => 1f + (float)rnd.NextDouble()).ToArray()));
        cases.Add(("negative", Enumerable.Range(0, 5000).Select(_ => -1f - (float)rnd.NextDouble()).ToArray()));
        cases.Add(("zero", new float[300]));
        cases.Add(("halves", Enumerable.Range(0, 511).Select(i => i * 0.5f).ToArray()));   // 0 .. 255 in halves: the scale is exactly 1
        foreach (var (name, x) in cases)
        {
            float max = Math.Max(0, x.Max()), min = Math.Min(0, x.Min()), scale = (max - min) / 255f; if (scale == 0) scale = 1;
            float zero = Math.Clamp(MathF.Round(-min / scale, MidpointRounding.ToEven), 0, 255);
            using var xB = accelerator.Allocate1D(x); using var y = accelerator.Allocate1D<float>(x.Length); using var s = accelerator.Allocate1D<float>(1); using var z = accelerator.Allocate1D<float>(1);
            await reg.Resolve("DynamicQuantizeLinear")!.ExecuteAsync(new OnnxOpContext
            {
                Inputs = new[] { new Tensor(xB.View, new[] { x.Length }) },
                Outputs = new[] { new Tensor(y.View, new[] { x.Length }), new Tensor(s.View, new[] { 1 }), new Tensor(z.View, new[] { 1 }) },
                Attributes = new Dictionary<string, object>(), Pool = pool, InputNames = new[] { "x" }, ConstantValues = new Dictionary<string, float[]>(),
            });
            await accelerator.SynchronizeAsync();
            var gotY = await y.CopyToHostAsync<float>(0, x.Length); float gotS = (await s.CopyToHostAsync<float>(0, 1))[0], gotZ = (await z.CopyToHostAsync<float>(0, 1))[0];
            if (Math.Abs(gotS - scale) > 1e-6f * scale || gotZ != zero) throw new Exception($"{name}: scale {gotS:G8} / zero point {gotZ}, expected {scale:G8} / {zero}");
            int wrong = 0, first = -1;
            for (int i = 0; i < x.Length; i++)
            {
                float q = x[i] / scale, want = Math.Clamp(MathF.Round(q, MidpointRounding.ToEven) + zero, 0, 255);
                bool tie = Math.Abs(q - MathF.Floor(q) - 0.5f) < 1e-4f;                       // a division's last bit may put it on either side ...
                if (gotY[i] != want && !(tie && name != "halves" && Math.Abs(gotY[i] - want) == 1)) { wrong++; if (first < 0) first = i; }   // ... unless it is exact
            }
            if (wrong > 0) throw new Exception($"{name}: {wrong} of {x.Length} values differ; x[{first}] = {x[first]:G8} became {gotY[first]}");
        }
    });
}
