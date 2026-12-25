using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.Operators;
using SpawnDev.ILGPU.ML.Tensors;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.ML.Demo.Shared.UnitTests;

// Operands whose element count fits more than one axis. A layer norm over 32 tokens of a model that is 32 wide divides [1, 32, 32] by [1, 32, 1]: Div took the 32 deviations for one value a
// column, because their count is the last dimension's (found 2026-12-25, TextGen_Past_InPieces_AndToTheEnd). Real models: 768 tokens in GPT-2 or BERT.
public abstract partial class MLTestBase
{
    // numpy's broadcasting, by the definition
    private static float[] Broadcast(int[] outShape, (float[] V, int[] S)[] inputs, Func<float[], float> f)
    {
        var r = new float[outShape.Aggregate(1, (x, y) => x * y)]; var at = new int[outShape.Length]; var v = new float[inputs.Length];
        for (int i = 0; i < r.Length; i++)
        {
            for (int k = 0; k < inputs.Length; k++)
            {
                int p = 0, skip = outShape.Length - inputs[k].S.Length;
                for (int d = skip; d < outShape.Length; d++) p = p * inputs[k].S[d - skip] + (inputs[k].S[d - skip] == 1 ? 0 : at[d]);
                v[k] = inputs[k].V[p];
            }
            r[i] = f(v);
            for (int d = outShape.Length - 1; d >= 0 && ++at[d] == outShape[d]; d--) at[d] = 0;
        }
        return r;
    }

    private static async Task<string?> RunBroadcast(Accelerator accelerator, OperatorRegistry reg, BufferPool pool, string type, (float[] V, int[] S)[] inputs, Func<float[], float> f, float tolerance, bool integers = false)
    {
        var op = reg.Resolve(type); var attributes = new Dictionary<string, object>(); var outShape = op.InferOutputShapes(inputs.Select(i => i.S).ToArray(), attributes)[0];
        var want = Broadcast(outShape, inputs, f); var names = inputs.Select((_, i) => "in" + i).ToArray(); var buffers = inputs.Select(i => accelerator.Allocate1D(i.V)).ToArray();
        using var output = accelerator.Allocate1D(Enumerable.Repeat(-77.5f, want.Length).ToArray());
        var context = new OnnxOpContext
        {
            Inputs = buffers.Select((b, i) => new Tensor(b.View, inputs[i].S)).ToArray(), Outputs = new[] { new Tensor(output.View, outShape) }, Attributes = attributes, Pool = pool, InputNames = names,
            ConstantValues = new(), IntegerTensorNames = integers ? names.ToHashSet() : null,
        };
        op.Execute(context); await accelerator.SynchronizeAsync();
        var got = await output.CopyToHostAsync<float>(0, want.Length); foreach (var b in buffers) b.Dispose();
        for (int i = 0; i < want.Length; i++)
            if (!(got[i].Equals(want[i]) || MathF.Abs(got[i] - want[i]) <= tolerance * MathF.Max(1f, MathF.Abs(want[i]))))
                return $"{type} {string.Join(" with ", inputs.Select(x => "[" + string.Join(",", x.S) + "]"))}: value {i} is {got[i]}, want {want[i]}";
        return null;
    }

    [TestMethod(Timeout = 300000)]
    public async Task Broadcast_ACountThatFitsSeveralAxes_TheShapeDecides() => await RunTest(async accelerator =>
    {
        const int n = 4; using var reg = new OperatorRegistry(accelerator); using var pool = new BufferPool(accelerator); var wrong = new List<string>(); int cases = 0;
        int[][] shapes = { new[] { n, n, n }, new[] { 1, n, n }, new[] { n, 1, n }, new[] { n, n, 1 }, new[] { n, n }, new[] { n, 1, 1 }, new[] { 1, n, 1 }, new[] { 1, 1, n }, new[] { n, 1 }, new[] { 1, n }, new[] { n }, new[] { 1 } };
        var ops = new (string Type, Func<float[], float> F, float Tolerance)[]
        {
            ("Add", v => v[0] + v[1], 0), ("Sub", v => v[0] - v[1], 0), ("Mul", v => v[0] * v[1], 0), ("Div", v => v[0] / v[1], 1e-6f), ("Pow", v => MathF.Pow(v[0], v[1]), 1e-4f),
            ("Min", v => MathF.Min(v[0], v[1]), 0), ("Max", v => MathF.Max(v[0], v[1]), 0), ("Less", v => v[0] < v[1] ? 1 : 0, 0), ("Greater", v => v[0] > v[1] ? 1 : 0, 0),
            ("LessOrEqual", v => v[0] <= v[1] ? 1 : 0, 0), ("GreaterOrEqual", v => v[0] >= v[1] ? 1 : 0, 0), ("Equal", v => v[0] == v[1] ? 1 : 0, 0),
        };
        float[] Values(int[] shape, float from, float step) => Enumerable.Range(0, shape.Aggregate(1, (x, y) => x * y)).Select(i => from + step * (i * 7 % 64)).ToArray();
        foreach (var (type, f, tolerance) in ops)
            foreach (var a in shapes)
                foreach (var b in shapes)
                {
                    if (a.Length + b.Length < 4) continue;
                    cases++; if (await RunBroadcast(accelerator, reg, pool, type, new[] { (Values(a, 1f, 0.125f), a), (Values(b, 0.5f, 0.0625f), b) }, f, tolerance) is { } error) wrong.Add(error);
                }
        if (wrong.Count > 0) throw new Exception($"{wrong.Count} of {cases} cases: {string.Join("; ", wrong.Take(6))}");
    });

    /// <summary>41 / 41 was 0: a quotient of integers was a * (1 / b), cut off. And a division by 0 in fp32 is infinite, whichever kernel does it.</summary>
    [TestMethod(Timeout = 120000)]
    public async Task Div_Integers_AreExact_AndZeroGivesInfinity() => await RunTest(async accelerator =>
    {
        using var reg = new OperatorRegistry(accelerator); using var pool = new BufferPool(accelerator); var wrong = new List<string>();
        async Task Check((float[] V, int[] S) a, (float[] V, int[] S) b)
        { if (await RunBroadcast(accelerator, reg, pool, "Div", new[] { a, b }, v => v[1] == 0 ? 0 : (long)v[0] / (long)v[1], 0, integers: true) is { } error) wrong.Add(error); }
        var all = Enumerable.Range(-2048, 4096).Select(i => (float)i).ToArray();
        foreach (int d in new[] { 1, 3, 7, 41, 47, 48, 55, 61, 83, 97, 255, 1000, -41, 0 }) await Check((all, new[] { all.Length }), (new float[] { d }, new[] { 1 }));
        var row = Enumerable.Range(1, 64).Select(i => (float)i).ToArray();
        await Check((all, new[] { 64, 64 }), (row, new[] { 64 })); await Check((all, new[] { 64, 64 }), (row, new[] { 64, 1 })); await Check((all, new[] { 1, 4096 }), (all.Reverse().ToArray(), new[] { 1, 4096 }));
        await Check((new[] { 16777215f, 3e9f, -3e9f, 2147483520f }, new[] { 4 }), (new[] { 1f }, new[] { 1 }));
        if (wrong.Count > 0) throw new Exception(string.Join("; ", wrong));
        foreach (var (a, b) in new[] { (new[] { 2, 3 }, new[] { 2, 3 }), (new[] { 2, 3 }, new[] { 3 }), (new[] { 2, 3 }, new[] { 2, 1 }), (new[] { 2, 3 }, new[] { 1 }) })
        {
            var divisor = new float[b.Aggregate(1, (x, y) => x * y)];
            if (await RunBroadcast(accelerator, reg, pool, "Div", new[] { (new[] { 1f, -2f, 3f, -4f, 5f, 6f }, a), (divisor, b) }, v => v[0] / v[1], 0) is { } error) wrong.Add(error);
        }
        if (wrong.Count > 0) throw new Exception(string.Join("; ", wrong));
    });

    /// <summary>Where: a column and a row give a matrix, which is none of the inputs' own shapes; and equal counts are not equal shapes.</summary>
    [TestMethod(Timeout = 120000)]
    public async Task Where_AllThreeBroadcast() => await RunTest(async accelerator =>
    {
        const int n = 4; using var reg = new OperatorRegistry(accelerator); using var pool = new BufferPool(accelerator); var wrong = new List<string>();
        int[][] shapes = { new[] { n, n, n }, new[] { n, 1, n }, new[] { n, 1 }, new[] { 1, n }, new[] { n, 1, 1 }, new[] { n }, new[] { 1 } };
        float[] Values(int[] shape, int from) => Enumerable.Range(0, shape.Aggregate(1, (x, y) => x * y)).Select(i => (float)(from + i)).ToArray();
        foreach (var c in shapes)
            foreach (var x in shapes)
                foreach (var y in shapes)
                {
                    var condition = Values(c, 0).Select(v => v % 3 == 0 ? 1f : 0f).ToArray();
                    if (await RunBroadcast(accelerator, reg, pool, "Where", new[] { (condition, c), (Values(x, 100), x), (Values(y, 200), y) }, v => v[0] != 0 ? v[1] : v[2], 0) is { } error) wrong.Add(error);
                }
        if (wrong.Count > 0) throw new Exception($"{wrong.Count} of {shapes.Length * shapes.Length * shapes.Length} cases: {string.Join("; ", wrong.Take(6))}");
    });
}
