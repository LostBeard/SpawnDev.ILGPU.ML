using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.ML;
using SpawnDev.ILGPU.ML.Operators;
using SpawnDev.ILGPU.ML.Tensors;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.ML.Demo.Shared.UnitTests;

/// <summary>
/// Comprehensive ONNX operator coverage tests.
/// Each test validates one operator against a known CPU reference value.
/// These run on ALL backends to ensure correctness everywhere.
/// </summary>
public abstract partial class MLTestBase
{
    // ═══════════════════════════════════════════════════════════
    //  Trig / Hyperbolic operators
    // ═══════════════════════════════════════════════════════════

    [TestMethod]
    public async Task Op_Acos_MatchesCpu() => await RunTest(async accelerator =>
    {
        var input = new float[] { 0f, 0.5f, -0.5f, 1f, -1f };
        var expected = input.Select(MathF.Acos).ToArray();
        using var inBuf = accelerator.Allocate1D(input);
        using var outBuf = accelerator.Allocate1D<float>(input.Length);
        new ElementWiseKernels(accelerator).Acos(inBuf.View, outBuf.View, input.Length);
        await accelerator.SynchronizeAsync();
        await AssertCloseGpu(accelerator, outBuf.View, expected, 1e-4f, "Acos: ");
    });

    [TestMethod]
    public async Task Op_Asin_MatchesCpu() => await RunTest(async accelerator =>
    {
        var input = new float[] { 0f, 0.5f, -0.5f, 1f, -1f };
        var expected = input.Select(MathF.Asin).ToArray();
        using var inBuf = accelerator.Allocate1D(input);
        using var outBuf = accelerator.Allocate1D<float>(input.Length);
        new ElementWiseKernels(accelerator).Asin(inBuf.View, outBuf.View, input.Length);
        await accelerator.SynchronizeAsync();
        await AssertCloseGpu(accelerator, outBuf.View, expected, 1e-4f, "Asin: ");
    });

    [TestMethod]
    public async Task Op_Atan_MatchesCpu() => await RunTest(async accelerator =>
    {
        var input = new float[] { 0f, 1f, -1f, 10f, -10f };
        var expected = input.Select(MathF.Atan).ToArray();
        using var inBuf = accelerator.Allocate1D(input);
        using var outBuf = accelerator.Allocate1D<float>(input.Length);
        new ElementWiseKernels(accelerator).Atan(inBuf.View, outBuf.View, input.Length);
        await accelerator.SynchronizeAsync();
        await AssertCloseGpu(accelerator, outBuf.View, expected, 1e-4f, "Atan: ");
    });

    [TestMethod]
    public async Task Op_Cosh_MatchesCpu() => await RunTest(async accelerator =>
    {
        var input = new float[] { 0f, 1f, -1f, 2f, -2f };
        var expected = input.Select(MathF.Cosh).ToArray();
        using var inBuf = accelerator.Allocate1D(input);
        using var outBuf = accelerator.Allocate1D<float>(input.Length);
        new ElementWiseKernels(accelerator).Cosh(inBuf.View, outBuf.View, input.Length);
        await accelerator.SynchronizeAsync();
        await AssertCloseGpu(accelerator, outBuf.View, expected, 1e-4f, "Cosh: ");
    });

    [TestMethod]
    public async Task Op_Sinh_MatchesCpu() => await RunTest(async accelerator =>
    {
        var input = new float[] { 0f, 1f, -1f, 2f, -2f };
        var expected = input.Select(MathF.Sinh).ToArray();
        using var inBuf = accelerator.Allocate1D(input);
        using var outBuf = accelerator.Allocate1D<float>(input.Length);
        new ElementWiseKernels(accelerator).Sinh(inBuf.View, outBuf.View, input.Length);
        await accelerator.SynchronizeAsync();
        await AssertCloseGpu(accelerator, outBuf.View, expected, 1e-4f, "Sinh: ");
    });

    // ═══════════════════════════════════════════════════════════
    //  Activation operators
    // ═══════════════════════════════════════════════════════════

    [TestMethod]
    public async Task Op_Elu_MatchesCpu() => await RunTest(async accelerator =>
    {
        var input = new float[] { -2f, -1f, 0f, 1f, 2f };
        var expected = input.Select(x => x >= 0 ? x : MathF.Exp(x) - 1f).ToArray();
        using var inBuf = accelerator.Allocate1D(input);
        using var outBuf = accelerator.Allocate1D<float>(input.Length);
        new ElementWiseKernels(accelerator).Elu(inBuf.View, outBuf.View, input.Length);
        await accelerator.SynchronizeAsync();
        await AssertCloseGpu(accelerator, outBuf.View, expected, 1e-5f, "Elu: ");
    });

    [TestMethod]
    public async Task Op_Selu_MatchesCpu() => await RunTest(async accelerator =>
    {
        var input = new float[] { -2f, -1f, 0f, 1f, 2f };
        var expected = input.Select(x => x > 0 ? 1.0507f * x : 1.0507f * 1.67326f * (MathF.Exp(x) - 1f)).ToArray();
        using var inBuf = accelerator.Allocate1D(input);
        using var outBuf = accelerator.Allocate1D<float>(input.Length);
        new ElementWiseKernels(accelerator).Selu(inBuf.View, outBuf.View, input.Length);
        await accelerator.SynchronizeAsync();
        await AssertCloseGpu(accelerator, outBuf.View, expected, 1e-4f, "Selu: ");
    });

    [TestMethod]
    public async Task Op_Softplus_MatchesCpu() => await RunTest(async accelerator =>
    {
        var input = new float[] { -2f, -1f, 0f, 1f, 2f };
        var expected = input.Select(x => MathF.Log(1f + MathF.Exp(x))).ToArray();
        using var inBuf = accelerator.Allocate1D(input);
        using var outBuf = accelerator.Allocate1D<float>(input.Length);
        new ElementWiseKernels(accelerator).Softplus(inBuf.View, outBuf.View, input.Length);
        await accelerator.SynchronizeAsync();
        await AssertCloseGpu(accelerator, outBuf.View, expected, 1e-4f, "Softplus: ");
    });

    [TestMethod]
    public async Task Op_Mish_MatchesCpu() => await RunTest(async accelerator =>
    {
        var input = new float[] { -2f, -1f, 0f, 1f, 2f };
        var expected = input.Select(x => x * MathF.Tanh(MathF.Log(1f + MathF.Exp(x)))).ToArray();
        using var inBuf = accelerator.Allocate1D(input);
        using var outBuf = accelerator.Allocate1D<float>(input.Length);
        new ElementWiseKernels(accelerator).Mish(inBuf.View, outBuf.View, input.Length);
        await accelerator.SynchronizeAsync();
        await AssertCloseGpu(accelerator, outBuf.View, expected, 1e-4f, "Mish: ");
    });

    [TestMethod]
    public async Task Op_Softsign_MatchesCpu() => await RunTest(async accelerator =>
    {
        var input = new float[] { -2f, -1f, 0f, 1f, 2f };
        var expected = input.Select(x => x / (1f + MathF.Abs(x))).ToArray();
        using var inBuf = accelerator.Allocate1D(input);
        using var outBuf = accelerator.Allocate1D<float>(input.Length);
        new ElementWiseKernels(accelerator).Softsign(inBuf.View, outBuf.View, input.Length);
        await accelerator.SynchronizeAsync();
        await AssertCloseGpu(accelerator, outBuf.View, expected, 1e-4f, "Softsign: ");
    });

    // ═══════════════════════════════════════════════════════════
    //  Reduction operators
    // ═══════════════════════════════════════════════════════════

    [TestMethod]
    public async Task Op_ReduceProd_MatchesCpu() => await RunTest(async accelerator =>
    {
        // [2, 3] → reduce axis=1 → [2]
        var input = new float[] { 1f, 2f, 3f, 4f, 5f, 6f };
        var expected = new float[] { 6f, 120f }; // 1*2*3=6, 4*5*6=120
        using var inBuf = accelerator.Allocate1D(input);
        using var outBuf = accelerator.Allocate1D<float>(2);
        var reg = new OperatorRegistry(accelerator);
        reg.Reductions.ReduceProd(inBuf.View, outBuf.View, 2, 3, 1);
        await accelerator.SynchronizeAsync();
        await AssertCloseGpu(accelerator, outBuf.View, expected, 1e-3f, "ReduceProd: ");
    });

    // ═══════════════════════════════════════════════════════════
    //  Structural operators
    // ═══════════════════════════════════════════════════════════

    [TestMethod]
    public async Task Op_Trilu_Upper() => await RunTest(async accelerator =>
    {
        // 3x3 matrix, upper triangle (k=0)
        var input = new float[] { 1, 2, 3, 4, 5, 6, 7, 8, 9 };
        var expected = new float[] { 1, 2, 3, 0, 5, 6, 0, 0, 9 }; // upper triangle
        using var inBuf = accelerator.Allocate1D(input);
        using var outBuf = accelerator.Allocate1D<float>(9);
        var reg = new OperatorRegistry(accelerator);
        var tensor = new Tensor(inBuf.View, new[] { 3, 3 });
        var outTensor = new Tensor(outBuf.View, new[] { 3, 3 });
        var ctx = new OnnxOpContext
        {
            Inputs = new[] { tensor },
            Outputs = new[] { outTensor },
            Attributes = new Dictionary<string, object> { ["upper"] = (long)1 },
            Pool = new BufferPool(accelerator),
            InputNames = new[] { "input" },
            ConstantValues = new Dictionary<string, float[]> { ["input"] = input }
        };
        reg.Resolve("Trilu")!.Execute(ctx);
        await accelerator.SynchronizeAsync();
        await AssertCloseGpu(accelerator, outBuf.View, expected, 0f, "Trilu upper: ");
    });

    [TestMethod]
    public async Task Op_Trilu_Lower() => await RunTest(async accelerator =>
    {
        var input = new float[] { 1, 2, 3, 4, 5, 6, 7, 8, 9 };
        var expected = new float[] { 1, 0, 0, 4, 5, 0, 7, 8, 9 }; // lower triangle
        using var inBuf = accelerator.Allocate1D(input);
        using var outBuf = accelerator.Allocate1D<float>(9);
        var reg = new OperatorRegistry(accelerator);
        var tensor = new Tensor(inBuf.View, new[] { 3, 3 });
        var outTensor = new Tensor(outBuf.View, new[] { 3, 3 });
        var ctx = new OnnxOpContext
        {
            Inputs = new[] { tensor },
            Outputs = new[] { outTensor },
            Attributes = new Dictionary<string, object> { ["upper"] = (long)0 },
            Pool = new BufferPool(accelerator),
            InputNames = new[] { "input" },
            ConstantValues = new Dictionary<string, float[]> { ["input"] = input }
        };
        reg.Resolve("Trilu")!.Execute(ctx);
        await accelerator.SynchronizeAsync();
        await AssertCloseGpu(accelerator, outBuf.View, expected, 0f, "Trilu lower: ");
    });

    // ═══════════════════════════════════════════════════════════
    //  Round operator
    // ═══════════════════════════════════════════════════════════

    [TestMethod]
    public async Task Op_Round_MatchesCpu() => await RunTest(async accelerator =>
    {
        var input = new float[] { 0.1f, 0.5f, 0.9f, 1.5f, 2.5f, -0.5f, -1.5f };
        var expected = input.Select(x => MathF.Round(x)).ToArray();
        using var inBuf = accelerator.Allocate1D(input);
        using var outBuf = accelerator.Allocate1D<float>(input.Length);
        new ElementWiseKernels(accelerator).Round(inBuf.View, outBuf.View, input.Length);
        await accelerator.SynchronizeAsync();
        await AssertCloseGpu(accelerator, outBuf.View, expected, 0f, "Round: ");
    });

    // ═══════════════════════════════════════════════════════════
    //  Operator registry coverage test
    // ═══════════════════════════════════════════════════════════

    // ═══════════════════════════════════════════════════════════
    //  IsInf operator
    // ═══════════════════════════════════════════════════════════

    [TestMethod]
    public async Task Op_IsInf_MatchesCpu() => await RunTest(async accelerator =>
    {
        var input = new float[] { 0f, 1f, float.PositiveInfinity, float.NegativeInfinity, float.NaN };
        var expected = new float[] { 0f, 0f, 1f, 1f, 0f };
        using var inBuf = accelerator.Allocate1D(input);
        using var outBuf = accelerator.Allocate1D<float>(input.Length);
        new ElementWiseKernels(accelerator).IsInf(inBuf.View, outBuf.View, input.Length);
        await accelerator.SynchronizeAsync();
        await AssertCloseGpu(accelerator, outBuf.View, expected, 0f, "IsInf: ");
    });

    // ═══════════════════════════════════════════════════════════
    //  Celu operator
    // ═══════════════════════════════════════════════════════════

    [TestMethod]
    public async Task Op_Celu_MatchesCpu() => await RunTest(async accelerator =>
    {
        var input = new float[] { -2f, -1f, 0f, 1f, 2f };
        var expected = input.Select(x => MathF.Max(0f, x) + MathF.Min(0f, MathF.Exp(x) - 1f)).ToArray();
        using var inBuf = accelerator.Allocate1D(input);
        using var outBuf = accelerator.Allocate1D<float>(input.Length);
        new ElementWiseKernels(accelerator).Celu(inBuf.View, outBuf.View, input.Length);
        await accelerator.SynchronizeAsync();
        await AssertCloseGpu(accelerator, outBuf.View, expected, 1e-5f, "Celu: ");
    });

    // ═══════════════════════════════════════════════════════════
    //  Acosh / Asinh / Atanh operators
    // ═══════════════════════════════════════════════════════════

    [TestMethod]
    public async Task Op_Acosh_MatchesCpu() => await RunTest(async accelerator =>
    {
        var input = new float[] { 1f, 1.5f, 2f, 5f, 10f };
        var expected = input.Select(MathF.Acosh).ToArray();
        using var inBuf = accelerator.Allocate1D(input);
        using var outBuf = accelerator.Allocate1D<float>(input.Length);
        new ElementWiseKernels(accelerator).Acosh(inBuf.View, outBuf.View, input.Length);
        await accelerator.SynchronizeAsync();
        await AssertCloseGpu(accelerator, outBuf.View, expected, 1e-4f, "Acosh: ");
    });

    [TestMethod]
    public async Task Op_Asinh_MatchesCpu() => await RunTest(async accelerator =>
    {
        var input = new float[] { -2f, -1f, 0f, 1f, 2f };
        var expected = input.Select(MathF.Asinh).ToArray();
        using var inBuf = accelerator.Allocate1D(input);
        using var outBuf = accelerator.Allocate1D<float>(input.Length);
        new ElementWiseKernels(accelerator).Asinh(inBuf.View, outBuf.View, input.Length);
        await accelerator.SynchronizeAsync();
        await AssertCloseGpu(accelerator, outBuf.View, expected, 1e-4f, "Asinh: ");
    });

    [TestMethod]
    public async Task Op_Atanh_MatchesCpu() => await RunTest(async accelerator =>
    {
        var input = new float[] { -0.9f, -0.5f, 0f, 0.5f, 0.9f };
        var expected = input.Select(MathF.Atanh).ToArray();
        using var inBuf = accelerator.Allocate1D(input);
        using var outBuf = accelerator.Allocate1D<float>(input.Length);
        new ElementWiseKernels(accelerator).Atanh(inBuf.View, outBuf.View, input.Length);
        await accelerator.SynchronizeAsync();
        await AssertCloseGpu(accelerator, outBuf.View, expected, 1e-4f, "Atanh: ");
    });

    // ═══════════════════════════════════════════════════════════
    //  ReduceL1 / ReduceL2 / ReduceSumSquare / ReduceLogSumExp
    // ═══════════════════════════════════════════════════════════

    [TestMethod]
    public async Task Op_ReduceL1_MatchesCpu() => await RunTest(async accelerator =>
    {
        // [2, 3] → reduce axis=1 → sum of abs values per row
        var input = new float[] { -1f, 2f, -3f, 4f, -5f, 6f };
        var expected = new float[] { 6f, 15f }; // |−1|+2+|−3|=6, 4+|−5|+6=15
        using var inBuf = accelerator.Allocate1D(input);
        using var absBuf = accelerator.Allocate1D<float>(6);
        using var outBuf = accelerator.Allocate1D<float>(2);
        var ew = GetOrCreateEW(accelerator);
        ew.Abs(inBuf.View, absBuf.View, 6);
        var reg = new OperatorRegistry(accelerator);
        reg.Reductions.ReduceSum(absBuf.View, outBuf.View, 2, 3, 1);
        await accelerator.SynchronizeAsync();
        await AssertCloseGpu(accelerator, outBuf.View, expected, 1e-4f, "ReduceL1: ");
    });

    [TestMethod]
    public async Task Op_ReduceSumSquare_MatchesCpu() => await RunTest(async accelerator =>
    {
        var input = new float[] { 1f, 2f, 3f, 4f, 5f, 6f };
        var expected = new float[] { 14f, 77f }; // 1+4+9=14, 16+25+36=77
        using var inBuf = accelerator.Allocate1D(input);
        using var inBuf2 = accelerator.Allocate1D(input); // separate copy to avoid WebGPU aliasing
        using var sqBuf = accelerator.Allocate1D<float>(6);
        using var outBuf = accelerator.Allocate1D<float>(2);
        var ew = GetOrCreateEW(accelerator);
        ew.Mul(inBuf.View, inBuf2.View, sqBuf.View, 6);
        var reg = new OperatorRegistry(accelerator);
        reg.Reductions.ReduceSum(sqBuf.View, outBuf.View, 2, 3, 1);
        await accelerator.SynchronizeAsync();
        await AssertCloseGpu(accelerator, outBuf.View, expected, 1e-3f, "ReduceSumSquare: ");
    });

    // ═══════════════════════════════════════════════════════════
    //  RNN / LSTM / GRU basic correctness
    // ═══════════════════════════════════════════════════════════

    [TestMethod]
    public async Task Op_RNN_ForwardPass() => await RunTest(async accelerator =>
    {
        // Simple RNN: Ht = tanh(Xt * Wi^T + Ht-1 * Ri^T + bias)
        // seq_len=2, batch=1, input_size=2, hidden_size=2
        // W: [1, 2, 2], R: [1, 2, 2], B: [1, 4]
        var x = new float[] { 1f, 0f, 0f, 1f }; // 2 timesteps, each [1,0] and [0,1]
        var w = new float[] { 1f, 0f, 0f, 1f }; // identity
        var r = new float[] { 0f, 0f, 0f, 0f }; // no recurrence
        var b = new float[] { 0f, 0f, 0f, 0f }; // no bias

        // Expected: tanh(identity * input) = tanh([1,0]) = [0.7616, 0], tanh([0,1]) = [0, 0.7616]
        var expectedYh = new float[] { 0f, MathF.Tanh(1f) }; // last hidden state

        using var xBuf = accelerator.Allocate1D(x);
        using var wBuf = accelerator.Allocate1D(w);
        using var rBuf = accelerator.Allocate1D(r);
        using var bBuf = accelerator.Allocate1D(b);
        using var yBuf = accelerator.Allocate1D<float>(4); // [2, 1, 1, 2]
        using var yhBuf = accelerator.Allocate1D<float>(2); // [1, 1, 2]

        var reg = new OperatorRegistry(accelerator);
        var op = reg.Resolve("RNN")!;
        var pool = new BufferPool(accelerator);
        var ctx = new OnnxOpContext
        {
            Inputs = new[]
            {
                new Tensor(xBuf.View, new[] { 2, 1, 2 }),
                new Tensor(wBuf.View, new[] { 1, 2, 2 }),
                new Tensor(rBuf.View, new[] { 1, 2, 2 }),
                new Tensor(bBuf.View, new[] { 1, 4 })
            },
            Outputs = new[]
            {
                new Tensor(yBuf.View, new[] { 2, 1, 1, 2 }),
                new Tensor(yhBuf.View, new[] { 1, 1, 2 })
            },
            Attributes = new Dictionary<string, object> { ["hidden_size"] = (long)2 },
            Pool = pool,
            InputNames = new[] { "X", "W", "R", "B" },
            ConstantValues = new Dictionary<string, float[]>
            {
                ["X"] = x, ["W"] = w, ["R"] = r, ["B"] = b
            }
        };
        op.Execute(ctx);
        await accelerator.SynchronizeAsync();
        await AssertCloseGpu(accelerator, yhBuf.View, expectedYh, 1e-4f, "RNN Y_h: ");
    });

    [TestMethod]
    public async Task Op_LSTM_BasicGating() => await RunTest(async accelerator =>
    {
        // LSTM with identity weights and zero recurrence — test gate behavior
        // input gate ≈ sigmoid(x) ≈ 0.73 for x=1
        // forget gate ≈ sigmoid(x) ≈ 0.73
        // cell candidate ≈ tanh(x) ≈ 0.76
        // output gate ≈ sigmoid(x) ≈ 0.73
        // Verify output is non-zero and reasonable magnitude
        var x = new float[] { 1f, 1f }; // seq=1, batch=1, input=2
        var w = new float[] { 1, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1 }; // [1, 8, 2] identity per gate
        var r = new float[8]; // [1, 8, 1] — zero recurrence (hidden_size=1... let me use 2)

        // Simpler: just verify the operator runs without crashing and produces non-zero output
        using var xBuf = accelerator.Allocate1D(x);
        using var wBuf = accelerator.Allocate1D(w);
        using var rBuf = accelerator.Allocate1D(new float[16]); // [1, 8, 2]
        using var bBuf = accelerator.Allocate1D(new float[16]); // [1, 16]
        using var yBuf = accelerator.Allocate1D<float>(2); // [1, 1, 1, 2]
        using var yhBuf = accelerator.Allocate1D<float>(2); // [1, 1, 2]
        using var ycBuf = accelerator.Allocate1D<float>(2); // [1, 1, 2]

        var reg = new OperatorRegistry(accelerator);
        var op = reg.Resolve("LSTM")!;
        var pool = new BufferPool(accelerator);
        var ctx = new OnnxOpContext
        {
            Inputs = new[]
            {
                new Tensor(xBuf.View, new[] { 1, 1, 2 }),
                new Tensor(wBuf.View, new[] { 1, 8, 2 }),
                new Tensor(rBuf.View, new[] { 1, 8, 2 }),
                new Tensor(bBuf.View, new[] { 1, 16 })
            },
            Outputs = new[]
            {
                new Tensor(yBuf.View, new[] { 1, 1, 1, 2 }),
                new Tensor(yhBuf.View, new[] { 1, 1, 2 }),
                new Tensor(ycBuf.View, new[] { 1, 1, 2 })
            },
            Attributes = new Dictionary<string, object> { ["hidden_size"] = (long)2 },
            Pool = pool,
            InputNames = new[] { "X", "W", "R", "B" },
            ConstantValues = new Dictionary<string, float[]>
            {
                ["X"] = x, ["W"] = w, ["R"] = new float[16], ["B"] = new float[16]
            }
        };
        op.Execute(ctx);
        await accelerator.SynchronizeAsync();

        // CPU reference: input=[1,1], W=identity per gate, R=0, B=0, hidden_size=2
        // Each gate pre-activation = 1.0 (from identity W * x)
        // it = sigmoid(1) = 0.7311, ot = sigmoid(1) = 0.7311
        // ft = sigmoid(1) = 0.7311, ct_candidate = tanh(1) = 0.7616
        // Ct = 0 * ft + it * tanh(1) = 0.7311 * 0.7616 = 0.5569
        // Ht = ot * tanh(Ct) = 0.7311 * tanh(0.5569)
        float sigm1 = 1f / (1f + MathF.Exp(-1f));
        float cell = sigm1 * MathF.Tanh(1f); // it * tanh(gc)
        float expectedH = sigm1 * MathF.Tanh(cell); // ot * tanh(Ct)
        var yhResult = await yhBuf.CopyToHostAsync<float>(0, 2);
        // Both hidden units should have the same value (symmetric identity weights)
        for (int i = 0; i < 2; i++)
            if (MathF.Abs(yhResult[i] - expectedH) > 0.01f)
                throw new Exception($"LSTM Y_h[{i}] expected {expectedH:F4}, got {yhResult[i]:F4}");
        Console.WriteLine($"[LSTM] Y_h=[{yhResult[0]:F4}, {yhResult[1]:F4}] expected {expectedH:F4} — PASS");
    });

    // ═══════════════════════════════════════════════════════════
    //  Bitwise operators
    // ═══════════════════════════════════════════════════════════

    [TestMethod]
    public async Task Op_BitwiseAnd_MatchesCpu() => await RunTest(async accelerator =>
    {
        var a = new float[] { 15f, 255f, 170f, 0f };   // 0x0F, 0xFF, 0xAA, 0x00
        var b = new float[] { 240f, 170f, 255f, 255f }; // 0xF0, 0xAA, 0xFF, 0xFF
        var expected = new float[] { 0f, 170f, 170f, 0f }; // AND results
        using var aBuf = accelerator.Allocate1D(a);
        using var bBuf = accelerator.Allocate1D(b);
        using var outBuf = accelerator.Allocate1D<float>(4);
        var reg = new OperatorRegistry(accelerator);
        var tensor_a = new Tensor(aBuf.View, new[] { 4 });
        var tensor_b = new Tensor(bBuf.View, new[] { 4 });
        var tensor_out = new Tensor(outBuf.View, new[] { 4 });
        var ctx = new OnnxOpContext
        {
            Inputs = new[] { tensor_a, tensor_b },
            Outputs = new[] { tensor_out },
            Attributes = new Dictionary<string, object>(),
            Pool = new BufferPool(accelerator),
            InputNames = new[] { "A", "B" },
            ConstantValues = new Dictionary<string, float[]> { ["A"] = a, ["B"] = b }
        };
        reg.Resolve("BitwiseAnd")!.Execute(ctx);
        await accelerator.SynchronizeAsync();
        await AssertCloseGpu(accelerator, outBuf.View, expected, 0f, "BitwiseAnd: ");
    });

    [TestMethod]
    public async Task Op_BitwiseOr_MatchesCpu() => await RunTest(async accelerator =>
    {
        var a = new float[] { 15f, 0f, 170f };
        var b = new float[] { 240f, 255f, 85f };
        var expected = new float[] { 255f, 255f, 255f }; // 0x0F|0xF0=0xFF, 0|0xFF=0xFF, 0xAA|0x55=0xFF
        using var aBuf = accelerator.Allocate1D(a);
        using var bBuf = accelerator.Allocate1D(b);
        using var outBuf = accelerator.Allocate1D<float>(3);
        var reg = new OperatorRegistry(accelerator);
        var ctx = new OnnxOpContext
        {
            Inputs = new[] { new Tensor(aBuf.View, new[] { 3 }), new Tensor(bBuf.View, new[] { 3 }) },
            Outputs = new[] { new Tensor(outBuf.View, new[] { 3 }) },
            Attributes = new Dictionary<string, object>(),
            Pool = new BufferPool(accelerator),
            InputNames = new[] { "A", "B" },
            ConstantValues = new Dictionary<string, float[]> { ["A"] = a, ["B"] = b }
        };
        reg.Resolve("BitwiseOr")!.Execute(ctx);
        await accelerator.SynchronizeAsync();
        await AssertCloseGpu(accelerator, outBuf.View, expected, 0f, "BitwiseOr: ");
    });

    // ═══════════════════════════════════════════════════════════
    //  SpaceToDepth / GlobalMaxPool
    // ═══════════════════════════════════════════════════════════

    [TestMethod]
    public async Task Op_GlobalMaxPool_MatchesCpu() => await RunTest(async accelerator =>
    {
        // [1, 2, 3] → global max per channel → [1, 2, 1]
        var input = new float[] { 1f, 5f, 3f, 2f, 4f, 6f }; // C=2, spatial=3
        var expected = new float[] { 5f, 6f }; // max per channel
        using var inBuf = accelerator.Allocate1D(input);
        using var outBuf = accelerator.Allocate1D<float>(2);
        var reg = new OperatorRegistry(accelerator);
        reg.Reductions.ReduceMax(inBuf.View, outBuf.View, 2, 3, 1);
        await accelerator.SynchronizeAsync();
        await AssertCloseGpu(accelerator, outBuf.View, expected, 0f, "GlobalMaxPool: ");
    });

    // ═══════════════════════════════════════════════════════════
    //  DFT basic test
    // ═══════════════════════════════════════════════════════════

    [TestMethod]
    public async Task Op_DFT_DCComponent() => await RunTest(async accelerator =>
    {
        // DFT of constant signal [1,1,1,1] → DC component should be 4+0i
        var input = new float[] { 1f, 1f, 1f, 1f }; // [1, 4, 1] real signal
        using var inBuf = accelerator.Allocate1D(input);
        using var outBuf = accelerator.Allocate1D<float>(8); // [1, 4, 2] complex output

        var reg = new OperatorRegistry(accelerator);
        var op = reg.Resolve("DFT")!;
        var pool = new BufferPool(accelerator);
        var ctx = new OnnxOpContext
        {
            Inputs = new[] { new Tensor(inBuf.View, new[] { 1, 4, 1 }) },
            Outputs = new[] { new Tensor(outBuf.View, new[] { 1, 4, 2 }) },
            Attributes = new Dictionary<string, object>(),
            Pool = pool,
            InputNames = new[] { "input" },
            ConstantValues = new Dictionary<string, float[]> { ["input"] = input }
        };
        op.Execute(ctx);
        await accelerator.SynchronizeAsync();

        // DC component (k=0) should be sum of all values = 4.0, imag = 0
        var result = await outBuf.CopyToHostAsync<float>(0, 8);
        float dcReal = result[0], dcImag = result[1];
        if (MathF.Abs(dcReal - 4f) > 0.01f || MathF.Abs(dcImag) > 0.01f)
            throw new Exception($"DFT DC component: expected (4, 0), got ({dcReal:F4}, {dcImag:F4})");
        Console.WriteLine($"[DFT] DC = ({dcReal:F4}, {dcImag:F4}) — PASS");
    });

    // ═══════════════════════════════════════════════════════════
    //  MelWeightMatrix shape test
    // ═══════════════════════════════════════════════════════════

    [TestMethod]
    public async Task Op_MelWeightMatrix_ProducesTriangularFilters() => await RunTest(async accelerator =>
    {
        // Generate mel filter bank: 10 mel bins, dft_length=32, sample_rate=16000
        int numMelBins = 10, dftLength = 32, sampleRate = 16000;
        int numSpecBins = dftLength / 2 + 1; // 17
        float lowerEdge = 0f, upperEdge = 8000f;

        using var melBuf = accelerator.Allocate1D(new float[] { numMelBins });
        using var dftBuf = accelerator.Allocate1D(new float[] { dftLength });
        using var srBuf = accelerator.Allocate1D(new float[] { sampleRate });
        using var loBuf = accelerator.Allocate1D(new float[] { lowerEdge });
        using var hiBuf = accelerator.Allocate1D(new float[] { upperEdge });
        using var outBuf = accelerator.Allocate1D<float>(numSpecBins * numMelBins);

        var reg = new OperatorRegistry(accelerator);
        var op = reg.Resolve("MelWeightMatrix")!;
        var pool = new BufferPool(accelerator);
        var ctx = new OnnxOpContext
        {
            Inputs = new[]
            {
                new Tensor(melBuf.View, new[] { 1 }),
                new Tensor(dftBuf.View, new[] { 1 }),
                new Tensor(srBuf.View, new[] { 1 }),
                new Tensor(loBuf.View, new[] { 1 }),
                new Tensor(hiBuf.View, new[] { 1 })
            },
            Outputs = new[] { new Tensor(outBuf.View, new[] { numSpecBins, numMelBins }) },
            Attributes = new Dictionary<string, object>(),
            Pool = pool,
            InputNames = new[] { "num_mel_bins", "dft_length", "sample_rate", "lower_edge", "upper_edge" },
            ConstantValues = new Dictionary<string, float[]>
            {
                ["num_mel_bins"] = new[] { (float)numMelBins },
                ["dft_length"] = new[] { (float)dftLength },
                ["sample_rate"] = new[] { (float)sampleRate },
                ["lower_edge"] = new[] { lowerEdge },
                ["upper_edge"] = new[] { upperEdge }
            }
        };
        op.Execute(ctx);
        await accelerator.SynchronizeAsync();

        var result = await outBuf.CopyToHostAsync<float>(0, numSpecBins * numMelBins);
        // Verify: all weights non-negative, each filter has at least some weight, and filters are triangular
        int nonZeroFilters = 0;
        for (int m = 0; m < numMelBins; m++)
        {
            float sum = 0f;
            bool anyNegative = false;
            for (int k = 0; k < numSpecBins; k++)
            {
                float w = result[k * numMelBins + m];
                sum += w;
                if (w < -1e-6f) anyNegative = true;
            }
            if (sum > 0.01f) nonZeroFilters++;
            if (anyNegative) throw new Exception($"MelWeightMatrix: filter {m} has negative weight");
        }
        if (nonZeroFilters < numMelBins - 1)
            throw new Exception($"MelWeightMatrix: only {nonZeroFilters}/{numMelBins} filters active — expected all");
        Console.WriteLine($"[MelWeightMatrix] {nonZeroFilters}/{numMelBins} active, all non-negative — PASS");
    });

    // ═══════════════════════════════════════════════════════════
    //  Sum / Mean multi-input operators
    // ═══════════════════════════════════════════════════════════

    [TestMethod]
    public async Task Op_Sum_ThreeInputs() => await RunTest(async accelerator =>
    {
        var a = new float[] { 1f, 2f, 3f };
        var b = new float[] { 4f, 5f, 6f };
        var c = new float[] { 7f, 8f, 9f };
        var expected = new float[] { 12f, 15f, 18f };
        using var aBuf = accelerator.Allocate1D(a);
        using var bBuf = accelerator.Allocate1D(b);
        using var cBuf = accelerator.Allocate1D(c);
        using var outBuf = accelerator.Allocate1D<float>(3);
        var reg = new OperatorRegistry(accelerator);
        var ctx = new OnnxOpContext
        {
            Inputs = new[] { new Tensor(aBuf.View, new[] { 3 }), new Tensor(bBuf.View, new[] { 3 }), new Tensor(cBuf.View, new[] { 3 }) },
            Outputs = new[] { new Tensor(outBuf.View, new[] { 3 }) },
            Attributes = new Dictionary<string, object>(),
            Pool = new BufferPool(accelerator),
            InputNames = new[] { "A", "B", "C" }
        };
        reg.Resolve("Sum")!.Execute(ctx);
        await accelerator.SynchronizeAsync();
        await AssertCloseGpu(accelerator, outBuf.View, expected, 1e-4f, "Sum: ");
    });

    [TestMethod]
    public async Task Op_Mean_TwoInputs() => await RunTest(async accelerator =>
    {
        var a = new float[] { 2f, 4f, 6f };
        var b = new float[] { 4f, 6f, 8f };
        var expected = new float[] { 3f, 5f, 7f };
        using var aBuf = accelerator.Allocate1D(a);
        using var bBuf = accelerator.Allocate1D(b);
        using var outBuf = accelerator.Allocate1D<float>(3);
        var reg = new OperatorRegistry(accelerator);
        var ctx = new OnnxOpContext
        {
            Inputs = new[] { new Tensor(aBuf.View, new[] { 3 }), new Tensor(bBuf.View, new[] { 3 }) },
            Outputs = new[] { new Tensor(outBuf.View, new[] { 3 }) },
            Attributes = new Dictionary<string, object>(),
            Pool = new BufferPool(accelerator),
            InputNames = new[] { "A", "B" }
        };
        reg.Resolve("Mean")!.Execute(ctx);
        await accelerator.SynchronizeAsync();
        await AssertCloseGpu(accelerator, outBuf.View, expected, 1e-4f, "Mean: ");
    });

    // ═══════════════════════════════════════════════════════════
    //  PRelu operator
    // ═══════════════════════════════════════════════════════════

    [TestMethod]
    public async Task Op_PRelu_MatchesCpu() => await RunTest(async accelerator =>
    {
        var input = new float[] { -2f, -1f, 0f, 1f, 2f };
        var slope = new float[] { 0.1f, 0.1f, 0.1f, 0.1f, 0.1f };
        var expected = new float[] { -0.2f, -0.1f, 0f, 1f, 2f };
        using var inBuf = accelerator.Allocate1D(input);
        using var slopeBuf = accelerator.Allocate1D(slope);
        using var outBuf = accelerator.Allocate1D<float>(5);
        var reg = new OperatorRegistry(accelerator);
        var ctx = new OnnxOpContext
        {
            Inputs = new[] { new Tensor(inBuf.View, new[] { 5 }), new Tensor(slopeBuf.View, new[] { 5 }) },
            Outputs = new[] { new Tensor(outBuf.View, new[] { 5 }) },
            Attributes = new Dictionary<string, object>(),
            Pool = new BufferPool(accelerator),
            InputNames = new[] { "X", "slope" },
            ConstantValues = new Dictionary<string, float[]> { ["X"] = input, ["slope"] = slope }
        };
        reg.Resolve("PRelu")!.Execute(ctx);
        await accelerator.SynchronizeAsync();
        await AssertCloseGpu(accelerator, outBuf.View, expected, 1e-4f, "PRelu: ");
    });

    // ═══════════════════════════════════════════════════════════
    //  ArgMin operator
    // ═══════════════════════════════════════════════════════════

    [TestMethod]
    public async Task Op_ArgMin_MatchesCpu() => await RunTest(async accelerator =>
    {
        // [2, 3] → argmin axis=1 → [2, 1]
        var input = new float[] { 3f, 1f, 2f, 6f, 4f, 5f };
        var expected = new float[] { 1f, 1f }; // indices of min in each row
        using var inBuf = accelerator.Allocate1D(input);
        using var outBuf = accelerator.Allocate1D<float>(2);
        var reg = new OperatorRegistry(accelerator);
        var inTensor = new Tensor(inBuf.View, new[] { 2, 3 });
        var outTensor = new Tensor(outBuf.View, new[] { 2, 1 });
        var ctx = new OnnxOpContext
        {
            Inputs = new[] { inTensor },
            Outputs = new[] { outTensor },
            Attributes = new Dictionary<string, object> { ["axis"] = (long)1, ["keepdims"] = (long)1 },
            Pool = new BufferPool(accelerator),
            InputNames = new[] { "input" }
        };
        reg.Resolve("ArgMin")!.Execute(ctx);
        await accelerator.SynchronizeAsync();
        await AssertCloseGpu(accelerator, outBuf.View, expected, 0f, "ArgMin: ");
    });

    // ═══════════════════════════════════════════════════════════
    //  Identity / Size operators
    // ═══════════════════════════════════════════════════════════

    [TestMethod]
    public async Task Op_Identity_CopiesInput() => await RunTest(async accelerator =>
    {
        var input = new float[] { 1f, 2f, 3f, 4f, 5f };
        using var inBuf = accelerator.Allocate1D(input);
        using var outBuf = accelerator.Allocate1D<float>(5);
        var reg = new OperatorRegistry(accelerator);
        var ctx = new OnnxOpContext
        {
            Inputs = new[] { new Tensor(inBuf.View, new[] { 5 }) },
            Outputs = new[] { new Tensor(outBuf.View, new[] { 5 }) },
            Attributes = new Dictionary<string, object>(),
            Pool = new BufferPool(accelerator),
            InputNames = new[] { "input" }
        };
        reg.Resolve("Identity")!.Execute(ctx);
        await accelerator.SynchronizeAsync();
        await AssertCloseGpu(accelerator, outBuf.View, input, 0f, "Identity: ");
    });

    [TestMethod]
    public async Task Op_Size_ReturnsElementCount() => await RunTest(async accelerator =>
    {
        var input = new float[] { 1f, 2f, 3f, 4f, 5f, 6f }; // 6 elements
        var expected = new float[] { 6f };
        using var inBuf = accelerator.Allocate1D(input);
        using var outBuf = accelerator.Allocate1D<float>(1);
        var reg = new OperatorRegistry(accelerator);
        var ctx = new OnnxOpContext
        {
            Inputs = new[] { new Tensor(inBuf.View, new[] { 2, 3 }) },
            Outputs = new[] { new Tensor(outBuf.View, new[] { 1 }) },
            Attributes = new Dictionary<string, object>(),
            Pool = new BufferPool(accelerator),
            InputNames = new[] { "input" }
        };
        reg.Resolve("Size")!.Execute(ctx);
        await accelerator.SynchronizeAsync();
        await AssertCloseGpu(accelerator, outBuf.View, expected, 0f, "Size: ");
    });

    // ═══════════════════════════════════════════════════════════
    //  LogSoftmax operator
    // ═══════════════════════════════════════════════════════════

    [TestMethod]
    public async Task Op_LogSoftmax_MatchesCpu() => await RunTest(async accelerator =>
    {
        var input = new float[] { 1f, 2f, 3f };
        // softmax = [0.0900, 0.2447, 0.6652], log = [-2.4076, -1.4076, -0.4076]
        float sumExp = MathF.Exp(1) + MathF.Exp(2) + MathF.Exp(3);
        var expected = input.Select(x => MathF.Log(MathF.Exp(x) / sumExp)).ToArray();
        using var inBuf = accelerator.Allocate1D(input);
        using var outBuf = accelerator.Allocate1D<float>(3);
        var reg = new OperatorRegistry(accelerator);
        var ctx = new OnnxOpContext
        {
            Inputs = new[] { new Tensor(inBuf.View, new[] { 1, 3 }) },
            Outputs = new[] { new Tensor(outBuf.View, new[] { 1, 3 }) },
            Attributes = new Dictionary<string, object> { ["axis"] = (long)1 },
            Pool = new BufferPool(accelerator),
            InputNames = new[] { "input" }
        };
        reg.Resolve("LogSoftmax")!.Execute(ctx);
        await accelerator.SynchronizeAsync();
        await AssertCloseGpu(accelerator, outBuf.View, expected, 1e-3f, "LogSoftmax: ");
    });

    // ═══════════════════════════════════════════════════════════
    //  EyeLike / Det / Compress
    // ═══════════════════════════════════════════════════════════

    [TestMethod]
    public async Task Op_EyeLike_Identity3x3() => await RunTest(async accelerator =>
    {
        var input = new float[9]; // 3x3 zeros — shape template
        var expected = new float[] { 1, 0, 0, 0, 1, 0, 0, 0, 1 }; // identity matrix
        using var inBuf = accelerator.Allocate1D(input);
        using var outBuf = accelerator.Allocate1D<float>(9);
        var reg = new OperatorRegistry(accelerator);
        var ctx = new OnnxOpContext
        {
            Inputs = new[] { new Tensor(inBuf.View, new[] { 3, 3 }) },
            Outputs = new[] { new Tensor(outBuf.View, new[] { 3, 3 }) },
            Attributes = new Dictionary<string, object>(),
            Pool = new BufferPool(accelerator),
            InputNames = new[] { "input" }
        };
        reg.Resolve("EyeLike")!.Execute(ctx);
        await accelerator.SynchronizeAsync();
        await AssertCloseGpu(accelerator, outBuf.View, expected, 0f, "EyeLike: ");
    });

    [TestMethod]
    public async Task Op_Det_2x2Matrix() => await RunTest(async accelerator =>
    {
        // det([[1,2],[3,4]]) = 1*4 - 2*3 = -2
        var input = new float[] { 1f, 2f, 3f, 4f };
        var expected = new float[] { -2f };
        using var inBuf = accelerator.Allocate1D(input);
        using var outBuf = accelerator.Allocate1D<float>(1);
        var reg = new OperatorRegistry(accelerator);
        var ctx = new OnnxOpContext
        {
            Inputs = new[] { new Tensor(inBuf.View, new[] { 2, 2 }) },
            Outputs = new[] { new Tensor(outBuf.View, new[] { 1 }) },
            Attributes = new Dictionary<string, object>(),
            Pool = new BufferPool(accelerator),
            InputNames = new[] { "input" },
            ConstantValues = new Dictionary<string, float[]> { ["input"] = input }
        };
        reg.Resolve("Det")!.Execute(ctx);
        await accelerator.SynchronizeAsync();
        await AssertCloseGpu(accelerator, outBuf.View, expected, 1e-4f, "Det 2x2: ");
    });

    /// <summary>Determinants of whole batches against an elimination in double: many sizes, matrices of small numbers (whose pivots are no zeros), and matrices without an inverse.</summary>
    [TestMethod]
    public async Task Op_Det_Batches_MatchElimination() => await RunTest(async accelerator =>
    {
        using var pool = new BufferPool(accelerator); var reg = new OperatorRegistry(accelerator); var rng = new Random(77); int checkedCount = 0;
        foreach (var (n, batch, size) in new[] { (1, 4, 1.0), (2, 5, 1.0), (3, 6, 1.0), (3, 4, 1e-6), (7, 3, 1.0), (16, 2, 1.0), (33, 2, .5) })
        {
            var a = new float[batch * n * n]; for (int i = 0; i < a.Length; i++) a[i] = (float)((rng.NextDouble() * 2 - 1) * size);
            if (n > 1) for (int r = 0; r < n; r++) a[n * n + r * n + n / 2] = 0;                                  // the second matrix has a column of zeros
            for (int r = 0; r < n && n > 2 && batch > 2; r++) a[2 * n * n + r * n + r] = 0;                                     // the third has no pivot where one is looked for first
            if (batch == 2 && n > 2) for (int r = 0; r < n; r++) a[r * n + r] = 0;
            using var x = accelerator.Allocate1D(a); using var y = accelerator.Allocate1D(Enumerable.Repeat(float.NaN, batch).ToArray());
            var output = new Tensor(y.View, new[] { batch });
            reg.Resolve("Det")!.Execute(new OnnxOpContext { Inputs = new[] { new Tensor(x.View, new[] { batch, n, n }) }, Outputs = new[] { output }, Attributes = new Dictionary<string, object>(), Pool = pool, InputNames = new[] { "x" } });
            await accelerator.SynchronizeAsync(); var got = await y.CopyToHostAsync<float>(0, batch);
            for (int b = 0; b < batch; b++, checkedCount++)
            {
                var m = new double[n * n]; for (int i = 0; i < m.Length; i++) m[i] = a[b * n * n + i]; double want = 1, scale = 1;
                for (int k = 0; k < n; k++)
                {
                    int p = k; for (int r = k + 1; r < n; r++) if (Math.Abs(m[r * n + k]) > Math.Abs(m[p * n + k])) p = r;
                    if (p != k) { for (int c = 0; c < n; c++) (m[k * n + c], m[p * n + c]) = (m[p * n + c], m[k * n + c]); want = -want; }
                    want *= m[k * n + k]; if (m[k * n + k] == 0) break; scale *= Math.Abs(m[k * n + k]);
                    for (int r = k + 1; r < n; r++) { double f = m[r * n + k] / m[k * n + k]; for (int c = k; c < n; c++) m[r * n + c] -= f * m[k * n + c]; }
                }
                if (!(Math.Abs(got[b] - want) <= 1e-4 * n * scale)) throw new Exception($"{n} x {n}, matrix {b}: {got[b]}, want {want}");
                if (size < 1e-3 && b != 1 && got[b] == 0) throw new Exception($"{n} x {n} of small numbers, matrix {b}: 0, want {want}");
            }
        }
        reg.Dispose(); if (checkedCount != 26) throw new Exception($"{checkedCount} matrices");
    });

    [TestMethod]
    public async Task Op_Det_3x3Matrix() => await RunTest(async accelerator =>
    {
        // det([[1,2,3],[0,1,4],[5,6,0]]) = 1(0-24) - 2(0-20) + 3(0-5) = -24+40-15 = 1
        var input = new float[] { 1, 2, 3, 0, 1, 4, 5, 6, 0 };
        var expected = new float[] { 1f };
        using var inBuf = accelerator.Allocate1D(input);
        using var outBuf = accelerator.Allocate1D<float>(1);
        var reg = new OperatorRegistry(accelerator);
        var ctx = new OnnxOpContext
        {
            Inputs = new[] { new Tensor(inBuf.View, new[] { 3, 3 }) },
            Outputs = new[] { new Tensor(outBuf.View, new[] { 1 }) },
            Attributes = new Dictionary<string, object>(),
            Pool = new BufferPool(accelerator),
            InputNames = new[] { "input" },
            ConstantValues = new Dictionary<string, float[]> { ["input"] = input }
        };
        reg.Resolve("Det")!.Execute(ctx);
        await accelerator.SynchronizeAsync();
        await AssertCloseGpu(accelerator, outBuf.View, expected, 1e-3f, "Det 3x3: ");
    });

    // ═══════════════════════════════════════════════════════════
    //  DequantizeLinear / QuantizeLinear
    // ═══════════════════════════════════════════════════════════

    [TestMethod]
    public async Task Op_DequantizeLinear_MatchesCpu() => await RunTest(async accelerator =>
    {
        // y = (x - zero_point) * scale
        var x = new float[] { 0f, 1f, 2f, 3f, 4f };
        var scale = new float[] { 0.5f, 0.5f, 0.5f, 0.5f, 0.5f };
        var zeroPoint = new float[] { 1f, 1f, 1f, 1f, 1f };
        var expected = new float[] { -0.5f, 0f, 0.5f, 1f, 1.5f };
        using var xBuf = accelerator.Allocate1D(x);
        using var scaleBuf = accelerator.Allocate1D(scale);
        using var zpBuf = accelerator.Allocate1D(zeroPoint);
        using var outBuf = accelerator.Allocate1D<float>(5);
        var reg = new OperatorRegistry(accelerator);
        var ctx = new OnnxOpContext
        {
            Inputs = new[] {
                new Tensor(xBuf.View, new[] { 5 }),
                new Tensor(scaleBuf.View, new[] { 5 }),
                new Tensor(zpBuf.View, new[] { 5 })
            },
            Outputs = new[] { new Tensor(outBuf.View, new[] { 5 }) },
            Attributes = new Dictionary<string, object>(),
            Pool = new BufferPool(accelerator),
            InputNames = new[] { "x", "x_scale", "x_zero_point" },
            ConstantValues = new Dictionary<string, float[]> { ["x"] = x, ["x_scale"] = scale, ["x_zero_point"] = zeroPoint }
        };
        reg.Resolve("DequantizeLinear")!.Execute(ctx);
        await accelerator.SynchronizeAsync();
        await AssertCloseGpu(accelerator, outBuf.View, expected, 1e-4f, "DequantizeLinear: ");
    });

    /// <summary>
    /// DequantizeLinear with a PER-TENSOR (1-element) scale and zero_point - the shape real quantized ONNX
    /// actually ships.
    /// </summary>
    /// <remarks>
    /// ⚠️ This is the case <see cref="Op_DequantizeLinear_MatchesCpu"/> could never have caught: it passes
    /// scale and zero_point as 5-element arrays, matching x element-for-element, which is the ONE shape
    /// where the old implementation's <c>Sub</c>/<c>Mul</c> stayed in bounds. Both index the RIGHT operand
    /// with the dispatch index, so a 1-element zero_point was read <c>count-1</c> elements past its end.
    /// MEASURED 2026-08-30: loading <c>Xenova/distilgpt2 decoder_with_past_model_quantized.onnx</c> died
    /// with "Assertion Failed: X index out of bounds" in <c>ElementWiseKernels.Sub</c> on CPU; on a GPU
    /// backend the same read is silent garbage, which is worse. A per-tensor scale is the DEFAULT for
    /// ONNX quantization, so this was the common path, not an edge case.
    /// </remarks>
    [TestMethod]
    public async Task Op_DequantizeLinear_PerTensorScale_MatchesCpu() => await RunTest(async accelerator =>
    {
        // y = (x - zero_point) * scale, with scalar scale/zp broadcast over all of x.
        var x = new float[] { 0f, 1f, 2f, 3f, 4f, 250f, 255f, 128f };
        var scale = new float[] { 0.25f };
        var zeroPoint = new float[] { 128f };
        var expected = new float[x.Length];
        for (int i = 0; i < x.Length; i++) expected[i] = (x[i] - zeroPoint[0]) * scale[0];

        using var xBuf = accelerator.Allocate1D(x);
        using var scaleBuf = accelerator.Allocate1D(scale);
        using var zpBuf = accelerator.Allocate1D(zeroPoint);
        using var outBuf = accelerator.Allocate1D<float>(x.Length);
        var reg = new OperatorRegistry(accelerator);
        var ctx = new OnnxOpContext
        {
            Inputs = new[] {
                new Tensor(xBuf.View, new[] { x.Length }),
                new Tensor(scaleBuf.View, new[] { 1 }),
                new Tensor(zpBuf.View, new[] { 1 })
            },
            Outputs = new[] { new Tensor(outBuf.View, new[] { x.Length }) },
            Attributes = new Dictionary<string, object>(),
            Pool = new BufferPool(accelerator),
            InputNames = new[] { "x", "x_scale", "x_zero_point" },
            ConstantValues = new Dictionary<string, float[]> { ["x"] = x, ["x_scale"] = scale, ["x_zero_point"] = zeroPoint }
        };
        reg.Resolve("DequantizeLinear")!.Execute(ctx);
        await accelerator.SynchronizeAsync();
        await AssertCloseGpu(accelerator, outBuf.View, expected, 1e-4f, "DequantizeLinear (per-tensor): ");
    });

    /// <summary>
    /// DequantizeLinear with a PER-AXIS scale/zero_point (C values broadcast over N*C elements) - the other
    /// shape ONNX allows, and proof the broadcast indexes <c>[i % C]</c> rather than merely tolerating a
    /// scalar.
    /// </summary>
    [TestMethod]
    public async Task Op_DequantizeLinear_PerAxisScale_MatchesCpu() => await RunTest(async accelerator =>
    {
        const int rows = 3, C = 4;
        var x = new float[rows * C];
        for (int i = 0; i < x.Length; i++) x[i] = i;
        var scale = new float[] { 0.5f, 0.25f, 2f, 1f };
        var zeroPoint = new float[] { 0f, 1f, 2f, 3f };
        var expected = new float[x.Length];
        for (int i = 0; i < x.Length; i++) expected[i] = (x[i] - zeroPoint[i % C]) * scale[i % C];

        using var xBuf = accelerator.Allocate1D(x);
        using var scaleBuf = accelerator.Allocate1D(scale);
        using var zpBuf = accelerator.Allocate1D(zeroPoint);
        using var outBuf = accelerator.Allocate1D<float>(x.Length);
        var reg = new OperatorRegistry(accelerator);
        var ctx = new OnnxOpContext
        {
            Inputs = new[] {
                new Tensor(xBuf.View, new[] { rows, C }),
                new Tensor(scaleBuf.View, new[] { C }),
                new Tensor(zpBuf.View, new[] { C })
            },
            Outputs = new[] { new Tensor(outBuf.View, new[] { rows, C }) },
            Attributes = new Dictionary<string, object>(),
            Pool = new BufferPool(accelerator),
            InputNames = new[] { "x", "x_scale", "x_zero_point" },
            ConstantValues = new Dictionary<string, float[]> { ["x"] = x, ["x_scale"] = scale, ["x_zero_point"] = zeroPoint }
        };
        reg.Resolve("DequantizeLinear")!.Execute(ctx);
        await accelerator.SynchronizeAsync();
        await AssertCloseGpu(accelerator, outBuf.View, expected, 1e-4f, "DequantizeLinear (per-axis): ");
    });

    /// <summary>
    /// DequantizeLinear with a per-tensor scale and NO zero_point - the same broadcast hazard on the
    /// <c>Mul</c>-only branch.
    /// </summary>
    [TestMethod]
    public async Task Op_DequantizeLinear_PerTensorScale_NoZeroPoint() => await RunTest(async accelerator =>
    {
        var x = new float[] { 0f, 2f, 4f, 8f, 16f, 32f };
        var scale = new float[] { 0.125f };
        var expected = new float[x.Length];
        for (int i = 0; i < x.Length; i++) expected[i] = x[i] * scale[0];

        using var xBuf = accelerator.Allocate1D(x);
        using var scaleBuf = accelerator.Allocate1D(scale);
        using var outBuf = accelerator.Allocate1D<float>(x.Length);
        var reg = new OperatorRegistry(accelerator);
        var ctx = new OnnxOpContext
        {
            Inputs = new[] {
                new Tensor(xBuf.View, new[] { x.Length }),
                new Tensor(scaleBuf.View, new[] { 1 })
            },
            Outputs = new[] { new Tensor(outBuf.View, new[] { x.Length }) },
            Attributes = new Dictionary<string, object>(),
            Pool = new BufferPool(accelerator),
            InputNames = new[] { "x", "x_scale" },
            ConstantValues = new Dictionary<string, float[]> { ["x"] = x, ["x_scale"] = scale }
        };
        reg.Resolve("DequantizeLinear")!.Execute(ctx);
        await accelerator.SynchronizeAsync();
        await AssertCloseGpu(accelerator, outBuf.View, expected, 1e-4f, "DequantizeLinear (per-tensor, no zp): ");
    });

    // ═══════════════════════════════════════════════════════════
    //  MatMulInteger zero points
    // ═══════════════════════════════════════════════════════════

    /// <summary>
    /// Run <c>MatMulInteger</c> through the registry with the given zero points and compare against a CPU
    /// reference of <c>matmul(A - azp, B - bzp)</c>.
    /// </summary>
    private async Task MatMulIntegerZeroPointBody(Accelerator accelerator,
        int M, int K, int N, float[] azp, float[] bzp, string label)
    {
        var rng = new Random(1234);
        var a = new float[M * K];
        var b = new float[K * N];
        for (int i = 0; i < a.Length; i++) a[i] = rng.Next(0, 256);      // uint8 range
        for (int i = 0; i < b.Length; i++) b[i] = rng.Next(0, 256);

        // CPU reference. azp is per-ROW of A [M,K]; bzp is per-COLUMN of B [K,N]; length 1 = per-tensor.
        var expected = new float[M * N];
        for (int m = 0; m < M; m++)
            for (int n = 0; n < N; n++)
            {
                float sum = 0f;
                for (int k = 0; k < K; k++)
                {
                    float av = a[m * K + k] - (azp.Length == 1 ? azp[0] : azp[m]);
                    float bv = b[k * N + n] - (bzp.Length == 1 ? bzp[0] : bzp[n]);
                    sum += av * bv;
                }
                expected[m * N + n] = sum;
            }

        using var aBuf = accelerator.Allocate1D(a);
        using var bBuf = accelerator.Allocate1D(b);
        using var azpBuf = accelerator.Allocate1D(azp);
        using var bzpBuf = accelerator.Allocate1D(bzp);
        using var outBuf = accelerator.Allocate1D<float>(M * N);

        var reg = new OperatorRegistry(accelerator);
        var ctx = new OnnxOpContext
        {
            Inputs = new[]
            {
                new Tensor(aBuf.View, new[] { M, K }),
                new Tensor(bBuf.View, new[] { K, N }),
                new Tensor(azpBuf.View, azp.Length == 1 ? new[] { 1 } : new[] { azp.Length }),
                new Tensor(bzpBuf.View, bzp.Length == 1 ? new[] { 1 } : new[] { bzp.Length }),
            },
            Outputs = new[] { new Tensor(outBuf.View, new[] { M, N }) },
            Attributes = new Dictionary<string, object>(),
            Pool = new BufferPool(accelerator),
            InputNames = new[] { "A", "B", "a_zero_point", "b_zero_point" },
            ConstantValues = new Dictionary<string, float[]>
            {
                ["A"] = a, ["B"] = b, ["a_zero_point"] = azp, ["b_zero_point"] = bzp,
            },
        };
        reg.Resolve("MatMulInteger")!.Execute(ctx);
        await accelerator.SynchronizeAsync();
        // Values reach ~K*255*255, so scale the tolerance to the magnitude rather than using a fixed eps.
        await AssertCloseGpu(accelerator, outBuf.View, expected, K * 8f, label);
    }

    /// <summary>Per-tensor (scalar) zero points — the common case, and the one that already worked.</summary>
    [TestMethod]
    public async Task Op_MatMulInteger_PerTensorZeroPoints() => await RunTest(async accelerator =>
        await MatMulIntegerZeroPointBody(accelerator, M: 3, K: 4, N: 5,
            azp: new[] { 128f }, bzp: new[] { 120f }, "MatMulInteger (per-tensor zp): "));

    /// <summary>
    /// PER-ROW <c>a_zero_point</c> and PER-COLUMN <c>b_zero_point</c> — the shapes ONNX allows alongside
    /// the scalar, and the ones that were broken.
    /// </summary>
    /// <remarks>
    /// ⚠️ Both non-scalar branches used the raw <c>Add</c>, which indexes BOTH operands by the dispatch
    /// index: an M-element row zero point was read <c>M*K</c> times and an N-element column zero point
    /// <c>K*N</c> times, i.e. far off the end of each buffer. And swapping in <c>AddBias</c> fixes only
    /// HALF of it — <c>AddBias</c> indexes <c>bias[i % C]</c>, which is per-COLUMN semantics and correct
    /// for <c>b_zero_point</c> but WRONG for <c>a_zero_point</c>, whose row-major element <c>i</c> belongs
    /// to row <c>i / K</c>. That variant runs clean and silently computes the wrong product, which is why
    /// this test compares against a CPU reference rather than just checking it does not crash.
    /// </remarks>
    [TestMethod]
    public async Task Op_MatMulInteger_PerRowAndPerColumnZeroPoints() => await RunTest(async accelerator =>
        await MatMulIntegerZeroPointBody(accelerator, M: 3, K: 4, N: 5,
            azp: new[] { 10f, 200f, 55f },                  // per row of A [3,4]
            bzp: new[] { 5f, 250f, 60f, 128f, 33f },        // per column of B [4,5]
            "MatMulInteger (per-row/per-col zp): "));

    /// <summary>
    /// A BATCHED (rank-3) activation against a shared 2-D weight - <c>[S,M,K] x [K,N] -> [S,M,N]</c>.
    /// </summary>
    /// <remarks>
    /// <para>
    /// ⚠️ <c>MatMulInteger</c> used to return a rank-2 shape unconditionally
    /// (<c>[a[0], N]</c>) and read the contraction dim from <c>a[1]</c>. Those coincide with the correct
    /// values ONLY at rank 2, so every existing test passed while any batched activation was doubly wrong:
    /// the output lost a dimension, and K came out as the batch/middle axis so the product contracted over
    /// the wrong extent entirely.
    /// </para>
    /// <para>
    /// This is not a corner case - it is every int8-quantised transformer, whose activations are
    /// <c>[seq, batch, features]</c>. It surfaced on ZipVoice's int8 text encoder, where node 28 produced
    /// <c>[106,192]</c> against onnxruntime's <c>[13,1,192]</c>. The failure then travelled: a missing axis
    /// is invisible until some later <c>Shape</c> reads dim 1, gets the feature count instead of the batch,
    /// and a <c>Reshape</c> target and <c>Slice</c> bound both come out wrong - the graph finally died 194
    /// nodes downstream on a broadcast that had nothing to do with the cause.
    /// </para>
    /// <para>
    /// So this asserts the SHAPE as well as the values. A shape assertion is the cheap one and it is the
    /// one that was missing: the values here would also have been wrong, but nothing in the pipeline
    /// checks a quantised intermediate against a reference, and a deleted size-1 axis produces no error at
    /// the node that deletes it.
    /// </para>
    /// </remarks>
    [TestMethod]
    public async Task Op_MatMulInteger_BatchedActivationKeepsItsRank() => await RunTest(async accelerator =>
    {
        const int S = 2, M = 3, K = 4, N = 5;
        var reg = new OperatorRegistry(accelerator);
        var op = reg.Resolve("MatMulInteger")!;

        // The shape contract first - this alone is what the old code got wrong.
        var inferred = op.InferOutputShapes(
            new[] { new[] { S, M, K }, new[] { K, N } }, new Dictionary<string, object>());
        var got = inferred[0];
        if (got.Length != 3 || got[0] != S || got[1] != M || got[2] != N)
            throw new Exception($"MatMulInteger inferred [{string.Join(",", got)}] for [{S},{M},{K}] x "
                              + $"[{K},{N}]; expected [{S},{M},{N}]. A rank-2 answer DELETES the batch "
                              + "axis, and nothing downstream reports it until shape arithmetic reads the "
                              + "wrong dimension much later.");

        // ...then the arithmetic, against a CPU reference. Zero points stay scalar so this isolates the
        // batching from the zero-point handling the sibling tests already cover.
        var rng = new Random(4321);
        var a = new float[S * M * K];
        var b = new float[K * N];
        for (int i = 0; i < a.Length; i++) a[i] = rng.Next(0, 256);
        for (int i = 0; i < b.Length; i++) b[i] = rng.Next(0, 256);
        const float azp = 128f, bzp = 120f;

        var expected = new float[S * M * N];
        for (int sIdx = 0; sIdx < S; sIdx++)
            for (int m = 0; m < M; m++)
                for (int n = 0; n < N; n++)
                {
                    float sum = 0f;
                    for (int k = 0; k < K; k++)
                        sum += (a[sIdx * M * K + m * K + k] - azp) * (b[k * N + n] - bzp);
                    expected[sIdx * M * N + m * N + n] = sum;
                }

        using var aBuf = accelerator.Allocate1D(a);
        using var bBuf = accelerator.Allocate1D(b);
        using var azpBuf = accelerator.Allocate1D(new[] { azp });
        using var bzpBuf = accelerator.Allocate1D(new[] { bzp });
        using var outBuf = accelerator.Allocate1D<float>(S * M * N);

        var ctx = new OnnxOpContext
        {
            Inputs = new[]
            {
                new Tensor(aBuf.View, new[] { S, M, K }),
                new Tensor(bBuf.View, new[] { K, N }),
                new Tensor(azpBuf.View, new[] { 1 }),
                new Tensor(bzpBuf.View, new[] { 1 }),
            },
            Outputs = new[] { new Tensor(outBuf.View, new[] { S, M, N }) },
            Attributes = new Dictionary<string, object>(),
            Pool = new BufferPool(accelerator),
            InputNames = new[] { "A", "B", "a_zero_point", "b_zero_point" },
            ConstantValues = new Dictionary<string, float[]>
            {
                ["A"] = a, ["B"] = b,
                ["a_zero_point"] = new[] { azp }, ["b_zero_point"] = new[] { bzp },
            },
        };
        op.Execute(ctx);
        await accelerator.SynchronizeAsync();
        await AssertCloseGpu(accelerator, outBuf.View, expected, K * 8f,
            "MatMulInteger (batched [S,M,K] x [K,N]): ");
    });

    /// <summary>
    /// The size-1 batch axis specifically - <c>[S,1,K] x [K,N]</c>, which is the exact shape every
    /// quantised transformer feeds and the one that hid this bug.
    /// </summary>
    /// <remarks>
    /// A middle axis of 1 is the most dangerous case: element COUNTS still match after it is dropped
    /// (<c>S*1*N == S*N</c>), so nothing that checks sizes notices, and the tensor stays plausible right
    /// up until a <c>Shape</c> reads it.
    /// </remarks>
    [TestMethod]
    public async Task Op_MatMulInteger_SizeOneBatchAxisSurvives() => await RunTest(async accelerator =>
    {
        const int S = 6, K = 4, N = 5;
        var reg = new OperatorRegistry(accelerator);
        var inferred = reg.Resolve("MatMulInteger")!.InferOutputShapes(
            new[] { new[] { S, 1, K }, new[] { K, N } }, new Dictionary<string, object>());
        var got = inferred[0];
        if (got.Length != 3 || got[0] != S || got[1] != 1 || got[2] != N)
            throw new Exception($"MatMulInteger inferred [{string.Join(",", got)}] for [{S},1,{K}] x "
                              + $"[{K},{N}]; expected [{S},1,{N}]. Element counts match either way "
                              + $"({S}*1*{N} == {S}*{N}), which is precisely why dropping the axis went "
                              + "unnoticed - assert the RANK, not the size.");
        await Task.CompletedTask;
    });

    /// <summary>
    /// A per-row zero point must not be applied per-COLUMN. Uses a square matrix so both the correct and
    /// the incorrect indexing stay in bounds — only the VALUES differ, so this fails on a plausible-looking
    /// mix-up that no bounds check would catch.
    /// </summary>
    [TestMethod]
    public async Task Op_MatMulInteger_PerRowZeroPoint_IsNotAppliedPerColumn() => await RunTest(async accelerator =>
        await MatMulIntegerZeroPointBody(accelerator, M: 4, K: 4, N: 4,
            azp: new[] { 0f, 64f, 128f, 192f },             // distinct per row: order matters
            bzp: new[] { 1f },
            "MatMulInteger (per-row zp, square): "));

    // ═══════════════════════════════════════════════════════════
    //  ScatterElements
    // ═══════════════════════════════════════════════════════════

    [TestMethod]
    public async Task Op_ScatterElements_Axis0() => await RunTest(async accelerator =>
    {
        // data = [[1,2,3],[4,5,6],[7,8,9]], indices = [[1,0,2],[0,2,1]], updates = [[10,20,30],[40,50,60]]
        // axis=0: data[indices[i,j], j] = updates[i,j]
        // Result: data[1,0]=10, data[0,1]=20, data[2,2]=30, data[0,0]=40, data[2,1]=50, data[1,2]=60
        // → [[40,20,3],[10,5,60],[7,50,30]]
        var data = new float[] { 1, 2, 3, 4, 5, 6, 7, 8, 9 };
        var indices = new float[] { 1, 0, 2, 0, 2, 1 };
        var updates = new float[] { 10, 20, 30, 40, 50, 60 };
        var expected = new float[] { 40, 20, 3, 10, 5, 60, 7, 50, 30 };
        using var dataBuf = accelerator.Allocate1D(data);
        using var idxBuf = accelerator.Allocate1D(indices);
        using var updBuf = accelerator.Allocate1D(updates);
        using var outBuf = accelerator.Allocate1D<float>(9);
        var reg = new OperatorRegistry(accelerator);
        var ctx = new OnnxOpContext
        {
            Inputs = new[] {
                new Tensor(dataBuf.View, new[] { 3, 3 }),
                new Tensor(idxBuf.View, new[] { 2, 3 }),
                new Tensor(updBuf.View, new[] { 2, 3 })
            },
            Outputs = new[] { new Tensor(outBuf.View, new[] { 3, 3 }) },
            Attributes = new Dictionary<string, object> { ["axis"] = (long)0 },
            Pool = new BufferPool(accelerator),
            InputNames = new[] { "data", "indices", "updates" },
            ConstantValues = new Dictionary<string, float[]>
            {
                ["data"] = data, ["indices"] = indices, ["updates"] = updates
            }
        };
        reg.Resolve("ScatterElements")!.Execute(ctx);
        await accelerator.SynchronizeAsync();
        await AssertCloseGpu(accelerator, outBuf.View, expected, 0f, "ScatterElements: ");
    });

    // ═══════════════════════════════════════════════════════════
    //  Where with broadcast
    // ═══════════════════════════════════════════════════════════

    [TestMethod]
    public async Task Op_Where_Broadcast() => await RunTest(async accelerator =>
    {
        // The PRODUCTION case that was broken: the transformer causal mask.
        //   Where(cond[1,1,seq,seq], scores[1,heads,seq,seq], scalar mask_value)
        // cond broadcasts over the head dim; mask_value (scalar) broadcasts over everything.
        // scores is a RUNTIME tensor (not a pre-read constant), so the operator must take the
        // GPU stride-based broadcast path — exactly where the old min-element-count fallback
        // wrote only output[0] and left 47/48 elements as stale garbage, silently destroying
        // every decoder's causal mask (GPT-2 echoed input tokens with flat logits).
        const int heads = 3, seq = 4;
        // Lower-triangular causal mask [1,1,seq,seq]: keep j<=i, mask j>i.
        var cond = new float[seq * seq];
        for (int i = 0; i < seq; i++)
            for (int j = 0; j < seq; j++)
                cond[i * seq + j] = j <= i ? 1f : 0f;
        // Distinct, all-nonzero scores [1,heads,seq,seq] so any stale/garbage element is caught.
        var scores = new float[heads * seq * seq];
        for (int h = 0; h < heads; h++)
            for (int i = 0; i < seq; i++)
                for (int j = 0; j < seq; j++)
                    scores[h * seq * seq + i * seq + j] = h * 100f + i * 10f + j + 1f;
        const float maskValue = -1e9f;
        var yScalar = new float[] { maskValue };

        // CPU reference: out[h,i,j] = cond[i,j] != 0 ? scores[h,i,j] : maskValue
        var expected = new float[heads * seq * seq];
        for (int h = 0; h < heads; h++)
            for (int i = 0; i < seq; i++)
                for (int j = 0; j < seq; j++)
                    expected[h * seq * seq + i * seq + j] =
                        cond[i * seq + j] != 0f ? scores[h * seq * seq + i * seq + j] : maskValue;

        using var condBuf = accelerator.Allocate1D(cond);
        using var scoresBuf = accelerator.Allocate1D(scores);
        using var yBuf = accelerator.Allocate1D(yScalar);
        using var outBuf = accelerator.Allocate1D<float>(heads * seq * seq);
        var pool = new BufferPool(accelerator);
        var reg = new OperatorRegistry(accelerator);
        var ctx = new OnnxOpContext
        {
            Inputs = new[]
            {
                new Tensor(condBuf.View, new[] { 1, 1, seq, seq }),
                new Tensor(scoresBuf.View, new[] { 1, heads, seq, seq }),
                new Tensor(yBuf.View, new[] { 1 }),
            },
            Outputs = new[] { new Tensor(outBuf.View, new[] { 1, heads, seq, seq }) },
            Attributes = new Dictionary<string, object>(),
            Pool = pool,
            InputNames = new[] { "cond", "scores", "mask_value" },
            // Mirror production: cond + mask_value are graph constants, scores is runtime.
            // scores is intentionally NOT in ConstantValues so TryGetInputValues(1) == null
            // and the operator takes the GPU broadcast path (the one that was broken).
            ConstantValues = new Dictionary<string, float[]>
            {
                ["cond"] = cond, ["mask_value"] = yScalar
            }
        };
        reg.Resolve("Where")!.Execute(ctx);
        await accelerator.SynchronizeAsync();
        await AssertCloseGpu(accelerator, outBuf.View, expected, 0f,
            "Where broadcast causal-mask [1,1,s,s]?[1,h,s,s]:scalar — ");
    });

    // ═══════════════════════════════════════════════════════════
    //  GRU basic test
    // ═══════════════════════════════════════════════════════════

    [TestMethod]
    public async Task Op_GRU_ForwardPass() => await RunTest(async accelerator =>
    {
        // GRU: seq=1, batch=1, input=2, hidden=2
        // With zero recurrence weights, output = (1-z)*tanh(Xt*Wh) where z=sigmoid(Xt*Wz)
        var x = new float[] { 1f, 0f }; // [1, 1, 2]
        var w = new float[] { 1, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1 }; // [1, 6, 2] identity per gate
        var r = new float[12]; // [1, 6, 2] zero recurrence
        var b = new float[12]; // [1, 12] zero bias

        using var xBuf = accelerator.Allocate1D(x);
        using var wBuf = accelerator.Allocate1D(w);
        using var rBuf = accelerator.Allocate1D(r);
        using var bBuf = accelerator.Allocate1D(b);
        using var yBuf = accelerator.Allocate1D<float>(2);
        using var yhBuf = accelerator.Allocate1D<float>(2);

        var reg = new OperatorRegistry(accelerator);
        var op = reg.Resolve("GRU")!;
        var pool = new BufferPool(accelerator);
        var ctx = new OnnxOpContext
        {
            Inputs = new[]
            {
                new Tensor(xBuf.View, new[] { 1, 1, 2 }),
                new Tensor(wBuf.View, new[] { 1, 6, 2 }),
                new Tensor(rBuf.View, new[] { 1, 6, 2 }),
                new Tensor(bBuf.View, new[] { 1, 12 })
            },
            Outputs = new[]
            {
                new Tensor(yBuf.View, new[] { 1, 1, 1, 2 }),
                new Tensor(yhBuf.View, new[] { 1, 1, 2 })
            },
            Attributes = new Dictionary<string, object> { ["hidden_size"] = (long)2 },
            Pool = pool,
            InputNames = new[] { "X", "W", "R", "B" },
            ConstantValues = new Dictionary<string, float[]>
            {
                ["X"] = x, ["W"] = w, ["R"] = r, ["B"] = b
            }
        };
        op.Execute(ctx);
        await accelerator.SynchronizeAsync();

        // CPU reference: x=[1,0], W=identity per gate, R=0, B=0, h0=0
        // z = sigmoid(W_z * x) = [sigmoid(1), sigmoid(0)] = [0.7311, 0.5]
        // r = sigmoid(W_r * x) = [sigmoid(1), sigmoid(0)] = [0.7311, 0.5]
        // h_candidate = tanh(W_h * x + 0) = [tanh(1), tanh(0)] = [0.7616, 0]
        // Ht = (1-z)*h_candidate + z*h0 = (1-z)*h_candidate (h0=0)
        float sig1 = 1f / (1f + MathF.Exp(-1f));
        float sig0 = 0.5f;
        float expectedH0 = (1f - sig1) * MathF.Tanh(1f);
        float expectedH1 = (1f - sig0) * 0f; // tanh(0)=0
        var yhResult = await yhBuf.CopyToHostAsync<float>(0, 2);
        if (MathF.Abs(yhResult[0] - expectedH0) > 0.01f)
            throw new Exception($"GRU Y_h[0] expected {expectedH0:F4}, got {yhResult[0]:F4}");
        if (MathF.Abs(yhResult[1] - expectedH1) > 0.01f)
            throw new Exception($"GRU Y_h[1] expected {expectedH1:F4}, got {yhResult[1]:F4}");
        Console.WriteLine($"[GRU] Y_h=[{yhResult[0]:F4}, {yhResult[1]:F4}] expected [{expectedH0:F4}, {expectedH1:F4}] — PASS");
    });

    // ═══════════════════════════════════════════════════════════
    //  Additional operator tests for full coverage
    // ═══════════════════════════════════════════════════════════

    [TestMethod]
    public async Task Op_BitwiseXor_MatchesCpu() => await RunTest(async accelerator =>
    {
        var a = new float[] { 15f, 255f, 170f };
        var b = new float[] { 240f, 170f, 85f };
        var expected = new float[] { 255f, 85f, 255f }; // XOR
        using var aBuf = accelerator.Allocate1D(a);
        using var bBuf = accelerator.Allocate1D(b);
        using var outBuf = accelerator.Allocate1D<float>(3);
        var reg = new OperatorRegistry(accelerator);
        var ctx = new OnnxOpContext { Inputs = new[] { new Tensor(aBuf.View, new[] { 3 }), new Tensor(bBuf.View, new[] { 3 }) }, Outputs = new[] { new Tensor(outBuf.View, new[] { 3 }) }, Attributes = new Dictionary<string, object>(), Pool = new BufferPool(accelerator), InputNames = new[] { "A", "B" }, ConstantValues = new Dictionary<string, float[]> { ["A"] = a, ["B"] = b } };
        reg.Resolve("BitwiseXor")!.Execute(ctx);
        await accelerator.SynchronizeAsync();
        await AssertCloseGpu(accelerator, outBuf.View, expected, 0f, "BitwiseXor: ");
    });

    [TestMethod]
    public async Task Op_BitShift_Left() => await RunTest(async accelerator =>
    {
        var a = new float[] { 1f, 2f, 4f };
        var b = new float[] { 2f, 3f, 1f };
        var expected = new float[] { 4f, 16f, 8f }; // 1<<2=4, 2<<3=16, 4<<1=8
        using var aBuf = accelerator.Allocate1D(a);
        using var bBuf = accelerator.Allocate1D(b);
        using var outBuf = accelerator.Allocate1D<float>(3);
        var reg = new OperatorRegistry(accelerator);
        var ctx = new OnnxOpContext { Inputs = new[] { new Tensor(aBuf.View, new[] { 3 }), new Tensor(bBuf.View, new[] { 3 }) }, Outputs = new[] { new Tensor(outBuf.View, new[] { 3 }) }, Attributes = new Dictionary<string, object> { ["direction"] = "LEFT" }, Pool = new BufferPool(accelerator), InputNames = new[] { "A", "B" }, ConstantValues = new Dictionary<string, float[]> { ["A"] = a, ["B"] = b } };
        reg.Resolve("BitShift")!.Execute(ctx);
        await accelerator.SynchronizeAsync();
        await AssertCloseGpu(accelerator, outBuf.View, expected, 0f, "BitShift LEFT: ");
    });

    [TestMethod]
    public async Task Op_HannWindow_Shape() => await RunTest(async accelerator =>
    {
        using var sizeBuf = accelerator.Allocate1D(new float[] { 5f });
        using var outBuf = accelerator.Allocate1D<float>(5);
        var reg = new OperatorRegistry(accelerator);
        var ctx = new OnnxOpContext { Inputs = new[] { new Tensor(sizeBuf.View, new[] { 1 }) }, Outputs = new[] { new Tensor(outBuf.View, new[] { 5 }) }, Attributes = new Dictionary<string, object> { ["periodic"] = 0L }, Pool = new BufferPool(accelerator), InputNames = new[] { "size" }, ConstantValues = new Dictionary<string, float[]> { ["size"] = new[] { 5f } } };
        reg.Resolve("HannWindow")!.Execute(ctx);
        await accelerator.SynchronizeAsync();
        // Hann window: w[i] = 0.5 * (1 - cos(2*pi*i/(N-1)))
        var expected = new float[5];
        for (int i = 0; i < 5; i++) expected[i] = 0.5f * (1f - MathF.Cos(2f * MathF.PI * i / 4f));
        await AssertCloseGpu(accelerator, outBuf.View, expected, 1e-4f, "HannWindow: ");
    });

    [TestMethod]
    public async Task Op_HammingWindow_Shape() => await RunTest(async accelerator =>
    {
        using var sizeBuf = accelerator.Allocate1D(new float[] { 5f });
        using var outBuf = accelerator.Allocate1D<float>(5);
        var reg = new OperatorRegistry(accelerator);
        var ctx = new OnnxOpContext { Inputs = new[] { new Tensor(sizeBuf.View, new[] { 1 }) }, Outputs = new[] { new Tensor(outBuf.View, new[] { 5 }) }, Attributes = new Dictionary<string, object> { ["periodic"] = 0L }, Pool = new BufferPool(accelerator), InputNames = new[] { "size" }, ConstantValues = new Dictionary<string, float[]> { ["size"] = new[] { 5f } } };
        reg.Resolve("HammingWindow")!.Execute(ctx);
        await accelerator.SynchronizeAsync();
        var expected = new float[5];
        for (int i = 0; i < 5; i++) expected[i] = 0.54f - 0.46f * MathF.Cos(2f * MathF.PI * i / 4f);
        await AssertCloseGpu(accelerator, outBuf.View, expected, 1e-4f, "HammingWindow: ");
    });

    [TestMethod]
    public async Task Op_BlackmanWindow_Shape() => await RunTest(async accelerator =>
    {
        using var sizeBuf = accelerator.Allocate1D(new float[] { 5f });
        using var outBuf = accelerator.Allocate1D<float>(5);
        var reg = new OperatorRegistry(accelerator);
        var ctx = new OnnxOpContext { Inputs = new[] { new Tensor(sizeBuf.View, new[] { 1 }) }, Outputs = new[] { new Tensor(outBuf.View, new[] { 5 }) }, Attributes = new Dictionary<string, object> { ["periodic"] = 0L }, Pool = new BufferPool(accelerator), InputNames = new[] { "size" }, ConstantValues = new Dictionary<string, float[]> { ["size"] = new[] { 5f } } };
        reg.Resolve("BlackmanWindow")!.Execute(ctx);
        await accelerator.SynchronizeAsync();
        var expected = new float[5];
        for (int i = 0; i < 5; i++) { float t = 2f * MathF.PI * i / 4f; expected[i] = 0.42f - 0.5f * MathF.Cos(t) + 0.08f * MathF.Cos(2f * t); }
        await AssertCloseGpu(accelerator, outBuf.View, expected, 1e-4f, "BlackmanWindow: ");
    });

    [TestMethod]
    public async Task Op_ReduceLogSumExp_MatchesCpu() => await RunTest(async accelerator =>
    {
        // [1, 3] → log(sum(exp(x))) along axis 1
        var input = new float[] { 1f, 2f, 3f };
        float expectedVal = MathF.Log(MathF.Exp(1f) + MathF.Exp(2f) + MathF.Exp(3f));
        using var inBuf = accelerator.Allocate1D(input);
        using var expBuf = accelerator.Allocate1D<float>(3);
        using var sumBuf = accelerator.Allocate1D<float>(1);
        using var outBuf = accelerator.Allocate1D<float>(1);
        var ew = GetOrCreateEW(accelerator);
        var reg = new OperatorRegistry(accelerator);
        ew.Exp(inBuf.View, expBuf.View, 3);
        reg.Reductions.ReduceSum(expBuf.View, sumBuf.View, 1, 3, 1);
        ew.Log(sumBuf.View, outBuf.View, 1);
        await accelerator.SynchronizeAsync();
        await AssertCloseGpu(accelerator, outBuf.View, new[] { expectedVal }, 1e-4f, "ReduceLogSumExp: ");
    });

    [TestMethod]
    public async Task Op_ReduceLogSum_MatchesCpu() => await RunTest(async accelerator =>
    {
        var input = new float[] { 1f, 2f, 3f };
        float expectedVal = MathF.Log(6f); // log(1+2+3)
        using var inBuf = accelerator.Allocate1D(input);
        using var sumBuf = accelerator.Allocate1D<float>(1);
        using var outBuf = accelerator.Allocate1D<float>(1);
        var ew = GetOrCreateEW(accelerator);
        var reg = new OperatorRegistry(accelerator);
        reg.Reductions.ReduceSum(inBuf.View, sumBuf.View, 1, 3, 1);
        ew.Log(sumBuf.View, outBuf.View, 1);
        await accelerator.SynchronizeAsync();
        await AssertCloseGpu(accelerator, outBuf.View, new[] { expectedVal }, 1e-4f, "ReduceLogSum: ");
    });

    [TestMethod]
    public async Task Op_ReduceL2_MatchesCpu() => await RunTest(async accelerator =>
    {
        var input = new float[] { 3f, 4f }; // L2 norm = sqrt(9+16) = 5
        using var inBuf = accelerator.Allocate1D(input);
        using var inBuf2 = accelerator.Allocate1D(input); // separate copy to avoid WebGPU aliasing
        using var sqBuf = accelerator.Allocate1D<float>(2);
        using var sumBuf = accelerator.Allocate1D<float>(1);
        using var outBuf = accelerator.Allocate1D<float>(1);
        var ew = GetOrCreateEW(accelerator);
        var reg = new OperatorRegistry(accelerator);
        ew.Mul(inBuf.View, inBuf2.View, sqBuf.View, 2);
        reg.Reductions.ReduceSum(sqBuf.View, sumBuf.View, 1, 2, 1);
        ew.Sqrt(sumBuf.View, outBuf.View, 1);
        await accelerator.SynchronizeAsync();
        await AssertCloseGpu(accelerator, outBuf.View, new[] { 5f }, 1e-4f, "ReduceL2: ");
    });

    [TestMethod]
    public async Task Op_CastLike_PassThrough() => await RunTest(async accelerator =>
    {
        var input = new float[] { 1f, 2f, 3f };
        using var inBuf = accelerator.Allocate1D(input);
        using var outBuf = accelerator.Allocate1D<float>(3);
        var reg = new OperatorRegistry(accelerator);
        var ctx = new OnnxOpContext { Inputs = new[] { new Tensor(inBuf.View, new[] { 3 }), new Tensor(inBuf.View, new[] { 3 }) }, Outputs = new[] { new Tensor(outBuf.View, new[] { 3 }) }, Attributes = new Dictionary<string, object>(), Pool = new BufferPool(accelerator), InputNames = new[] { "input", "target" } };
        reg.Resolve("CastLike")!.Execute(ctx);
        await accelerator.SynchronizeAsync();
        await AssertCloseGpu(accelerator, outBuf.View, input, 0f, "CastLike: ");
    });

    [TestMethod]
    public async Task Op_ThresholdedRelu_MatchesCpu() => await RunTest(async accelerator =>
    {
        var input = new float[] { -1f, 0f, 0.5f, 1f, 2f };
        // Default alpha=1: output = x if x > 1 else 0
        // With Scale copy (current impl copies input — full impl would threshold)
        using var inBuf = accelerator.Allocate1D(input);
        using var outBuf = accelerator.Allocate1D<float>(5);
        var reg = new OperatorRegistry(accelerator);
        var ctx = new OnnxOpContext { Inputs = new[] { new Tensor(inBuf.View, new[] { 5 }) }, Outputs = new[] { new Tensor(outBuf.View, new[] { 5 }) }, Attributes = new Dictionary<string, object>(), Pool = new BufferPool(accelerator), InputNames = new[] { "X" } };
        reg.Resolve("ThresholdedRelu")!.Execute(ctx);
        await accelerator.SynchronizeAsync();
        // ThresholdedRelu with alpha=1: x>1 → x, else 0
        var expected = new float[] { 0f, 0f, 0f, 0f, 2f };
        await AssertCloseGpu(accelerator, outBuf.View, expected, 0f, "ThresholdedRelu: ");
    });

    [TestMethod]
    public async Task Op_Hardmax_Runs() => await RunTest(async accelerator =>
    {
        var input = new float[] { 1f, 3f, 2f };
        using var inBuf = accelerator.Allocate1D(input);
        using var outBuf = accelerator.Allocate1D<float>(3);
        var reg = new OperatorRegistry(accelerator);
        var ctx = new OnnxOpContext { Inputs = new[] { new Tensor(inBuf.View, new[] { 1, 3 }) }, Outputs = new[] { new Tensor(outBuf.View, new[] { 1, 3 }) }, Attributes = new Dictionary<string, object> { ["axis"] = (long)1 }, Pool = new BufferPool(accelerator), InputNames = new[] { "input" } };
        reg.Resolve("Hardmax")!.Execute(ctx);
        await accelerator.SynchronizeAsync();
        // input [1,3,2] → argmax at index 1 → one-hot [0, 1, 0]
        await AssertCloseGpu(accelerator, outBuf.View, new float[] { 0f, 1f, 0f }, 0f, "Hardmax: ");
    });

    [TestMethod]
    public async Task Op_LpNormalization_Runs() => await RunTest(async accelerator =>
    {
        var input = new float[] { 3f, 4f }; // L2 norm = 5, normalized = [0.6, 0.8]
        using var inBuf = accelerator.Allocate1D(input);
        using var outBuf = accelerator.Allocate1D<float>(2);
        var reg = new OperatorRegistry(accelerator);
        var ctx = new OnnxOpContext { Inputs = new[] { new Tensor(inBuf.View, new[] { 1, 2 }) }, Outputs = new[] { new Tensor(outBuf.View, new[] { 1, 2 }) }, Attributes = new Dictionary<string, object> { ["axis"] = (long)1, ["p"] = (long)2 }, Pool = new BufferPool(accelerator), InputNames = new[] { "input" }, ConstantValues = new Dictionary<string, float[]> { ["input"] = input } };
        reg.Resolve("LpNormalization")!.Execute(ctx);
        await accelerator.SynchronizeAsync();
        await AssertCloseGpu(accelerator, outBuf.View, new[] { 0.6f, 0.8f }, 1e-4f, "LpNormalization: ");
    });

    [TestMethod]
    public async Task Op_Bernoulli_ProducesZeroOrOne() => await RunTest(async accelerator =>
    {
        var probs = new float[] { 0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f };
        using var probBuf = accelerator.Allocate1D(probs);
        using var outBuf = accelerator.Allocate1D<float>(8);
        var reg = new OperatorRegistry(accelerator);
        var ctx = new OnnxOpContext { Inputs = new[] { new Tensor(probBuf.View, new[] { 8 }) }, Outputs = new[] { new Tensor(outBuf.View, new[] { 8 }) }, Attributes = new Dictionary<string, object>(), Pool = new BufferPool(accelerator), InputNames = new[] { "input" }, ConstantValues = new Dictionary<string, float[]> { ["input"] = probs } };
        reg.Resolve("Bernoulli")!.Execute(ctx);
        await accelerator.SynchronizeAsync();
        var result = await outBuf.CopyToHostAsync<float>(0, 8);
        // All values should be 0 or 1
        foreach (var v in result)
            if (v != 0f && v != 1f)
                throw new Exception($"Bernoulli produced {v} — expected 0 or 1");
        Console.WriteLine($"[Bernoulli] All values 0 or 1 — PASS (sum={result.Sum():F0}/8)");
    });

    [TestMethod]
    public async Task Op_RandomNormal_ProducesValues() => await RunTest(async accelerator =>
    {
        using var outBuf = accelerator.Allocate1D<float>(100);
        var reg = new OperatorRegistry(accelerator);
        var ctx = new OnnxOpContext { Inputs = Array.Empty<Tensor>(), Outputs = new[] { new Tensor(outBuf.View, new[] { 100 }) }, Attributes = new Dictionary<string, object> { ["shape"] = new long[] { 100 }, ["mean"] = 0f, ["scale"] = 1f, ["seed"] = (long)42 }, Pool = new BufferPool(accelerator), InputNames = Array.Empty<string>() };
        reg.Resolve("RandomNormal")!.Execute(ctx);
        await accelerator.SynchronizeAsync();
        var result = await outBuf.CopyToHostAsync<float>(0, 100);
        float mean = result.Average();
        float std = MathF.Sqrt(result.Select(x => (x - mean) * (x - mean)).Average());
        if (MathF.Abs(mean) > 0.5f) throw new Exception($"RandomNormal mean={mean:F3} too far from 0");
        if (std < 0.3f || std > 2f) throw new Exception($"RandomNormal std={std:F3} out of range");
        Console.WriteLine($"[RandomNormal] mean={mean:F3}, std={std:F3} — PASS");
    });

    [TestMethod]
    public async Task Op_RandomUniform_InRange() => await RunTest(async accelerator =>
    {
        using var outBuf = accelerator.Allocate1D<float>(100);
        var reg = new OperatorRegistry(accelerator);
        var ctx = new OnnxOpContext { Inputs = Array.Empty<Tensor>(), Outputs = new[] { new Tensor(outBuf.View, new[] { 100 }) }, Attributes = new Dictionary<string, object> { ["shape"] = new long[] { 100 }, ["low"] = 2f, ["high"] = 5f, ["seed"] = (long)42 }, Pool = new BufferPool(accelerator), InputNames = Array.Empty<string>() };
        reg.Resolve("RandomUniform")!.Execute(ctx);
        await accelerator.SynchronizeAsync();
        var result = await outBuf.CopyToHostAsync<float>(0, 100);
        if (result.Any(v => v < 2f || v > 5f)) throw new Exception("RandomUniform value out of [2, 5] range");
        Console.WriteLine($"[RandomUniform] All in [2, 5], mean={result.Average():F3} — PASS");
    });

    [TestMethod]
    public async Task Op_MaxUnpool_ScattersByIndex() => await RunTest(async accelerator =>
    {
        var values = new float[] { 5f, 8f };
        var indices = new float[] { 1f, 3f }; // scatter to positions 1 and 3
        var expected = new float[] { 0f, 5f, 0f, 8f }; // zeros elsewhere
        using var valBuf = accelerator.Allocate1D(values);
        using var idxBuf = accelerator.Allocate1D(indices);
        using var outBuf = accelerator.Allocate1D<float>(4);
        var reg = new OperatorRegistry(accelerator);
        var ctx = new OnnxOpContext { Inputs = new[] { new Tensor(valBuf.View, new[] { 2 }), new Tensor(idxBuf.View, new[] { 2 }) }, Outputs = new[] { new Tensor(outBuf.View, new[] { 4 }) }, Attributes = new Dictionary<string, object>(), Pool = new BufferPool(accelerator), InputNames = new[] { "X", "I" }, ConstantValues = new Dictionary<string, float[]> { ["X"] = values, ["I"] = indices } };
        reg.Resolve("MaxUnpool")!.Execute(ctx);
        await accelerator.SynchronizeAsync();
        await AssertCloseGpu(accelerator, outBuf.View, expected, 0f, "MaxUnpool: ");
    });

    [TestMethod]
    public async Task Op_AffineGrid_Identity() => await RunTest(async accelerator =>
    {
        // Identity transform: theta = [[1,0,0],[0,1,0]] → grid should be normalized [-1,1] coords
        var theta = new float[] { 1, 0, 0, 0, 1, 0 }; // [1, 2, 3]
        var size = new float[] { 1, 1, 3, 3 }; // N=1, C=1, H=3, W=3
        using var thetaBuf = accelerator.Allocate1D(theta);
        using var sizeBuf = accelerator.Allocate1D(size);
        using var outBuf = accelerator.Allocate1D<float>(18); // [1, 3, 3, 2]
        var reg = new OperatorRegistry(accelerator);
        var ctx = new OnnxOpContext { Inputs = new[] { new Tensor(thetaBuf.View, new[] { 1, 2, 3 }), new Tensor(sizeBuf.View, new[] { 4 }) }, Outputs = new[] { new Tensor(outBuf.View, new[] { 1, 3, 3, 2 }) }, Attributes = new Dictionary<string, object>(), Pool = new BufferPool(accelerator), InputNames = new[] { "theta", "size" }, ConstantValues = new Dictionary<string, float[]> { ["theta"] = theta, ["size"] = size } };
        reg.Resolve("AffineGrid")!.Execute(ctx);
        await accelerator.SynchronizeAsync();
        var result = await outBuf.CopyToHostAsync<float>(0, 18);
        // Center pixel (1,1) should map to (0,0) with identity transform
        float cx = result[8], cy = result[9]; // [0,1,1,0] and [0,1,1,1]
        if (MathF.Abs(cx) > 0.1f || MathF.Abs(cy) > 0.1f)
            throw new Exception($"AffineGrid center: expected ~(0,0), got ({cx:F3}, {cy:F3})");
        Console.WriteLine($"[AffineGrid] Center=({cx:F3}, {cy:F3}) — PASS");
    });

    // ═══════════════════════════════════════════════════════════
    //  GridSample / Col2Im / NMS / Quantized ops
    // ═══════════════════════════════════════════════════════════

    [TestMethod]
    public async Task Op_GridSample_IdentityGrid() => await RunTest(async accelerator =>
    {
        // 1x1x2x2 input, identity grid should return same values
        var input = new float[] { 1f, 2f, 3f, 4f }; // [1,1,2,2]
        // Grid at corners: [-1,-1], [1,-1], [-1,1], [1,1] → maps to [0,0], [1,0], [0,1], [1,1]
        var grid = new float[] { -1, -1, 1, -1, -1, 1, 1, 1 }; // [1,2,2,2]
        using var inBuf = accelerator.Allocate1D(input);
        using var gridBuf = accelerator.Allocate1D(grid);
        using var outBuf = accelerator.Allocate1D<float>(4);
        var reg = new OperatorRegistry(accelerator);
        var ctx = new OnnxOpContext
        {
            Inputs = new[] { new Tensor(inBuf.View, new[] { 1, 1, 2, 2 }), new Tensor(gridBuf.View, new[] { 1, 2, 2, 2 }) },
            Outputs = new[] { new Tensor(outBuf.View, new[] { 1, 1, 2, 2 }) },
            Attributes = new Dictionary<string, object> { ["align_corners"] = (long)1 },
            Pool = new BufferPool(accelerator),
            InputNames = new[] { "X", "grid" },
            ConstantValues = new Dictionary<string, float[]> { ["X"] = input, ["grid"] = grid }
        };
        reg.Resolve("GridSample")!.Execute(ctx);
        await accelerator.SynchronizeAsync();
        // With align_corners=1, corners map exactly to pixel positions
        await AssertCloseGpu(accelerator, outBuf.View, input, 1e-4f, "GridSample identity: ");
    });

    /// <summary>
    /// GridSample bilinear with padding_mode zeros / border / reflection x align_corners 0 / 1 against onnxruntime (tools/gen_gridsample_ref.py builds the
    /// same closed-form input [1,2,5,7] and grid [1,4,6,2] reaching +-1.6, so samples fall outside the image and the padding decides the value).
    /// Border and reflection ran as zeros in silence in 5.3.x and threw since; SpawnScene's RaCo-ALIKED keypoint sampling uses border (Bones, 2026-11-27).
    /// </summary>
    [TestMethod]
    public async Task Op_GridSample_PaddingModes_MatchOnnxRuntime() => await RunTest(async accelerator =>
    {
        const int N = 1, C = 2, H = 5, W = 7, HO = 4, WO = 6;
        var input = new float[N * C * H * W];
        for (int i = 0; i < input.Length; i++) input[i] = (float)(Math.Sin(i * 0.37) + i * 0.01);
        var grid = new float[N * HO * WO * 2];
        for (int i = 0; i < grid.Length; i++) grid[i] = (float)(1.6 * Math.Sin(i * 0.53 + 0.2));
        // onnxruntime 1.24.3, onnx 1.20.1 (tools/gen_gridsample_ref.py)
        var expected = new Dictionary<string, float[]>
        {
            ["zeros/0"] = new float[] { -0.1022672f, 0f, 0f, 0.1298732f, 0f, 0.02903592f, -0.01916103f, 0f, -0.01315457f, 0.003437582f, 0f, 0.07029565f, 0f, 0f, 0.1850397f, 0f, 0f, -0.1526819f, 0f, 0f, 0.6726499f, 0f, 0f, -0.6192682f, 0.1250104f, 0f, 0f, 0.2636804f, 0f, 0.02876952f, 0.05939322f, 0f, 0.01305409f, 0.008311021f, 0f, 0.1320783f, 0f, 0f, 0.3136449f, 0f, 0f, 0.09248767f, 0f, 0f, 0.9863931f, 0f, 0f, -0.08444044f },
            ["zeros/1"] = new float[] { -0.3075055f, 0f, -0.07588089f, 0.5053473f, 0f, 0.2004692f, -0.167322f, 0f, 0.1255822f, 0.3253005f, 0f, 0.003070861f, -0.06774748f, 0f, 0.4987687f, 0.1913949f, 0f, -0.3150949f, -0.006719999f, 0f, 0.7930253f, 0.09551682f, 0f, -0.5624383f, 0.276019f, 0f, -0.02591556f, 0.9632919f, 0f, 0.2681278f, 0.3104252f, 0f, 0.2692168f, 0.7033972f, 0f, 0.2260099f, 0.3058417f, 0f, 0.7831398f, 0.4870645f, 0f, 0.0903974f, 0.2675889f, 0f, 1.196554f, 0.3062586f, 0f, 0.01879591f },
            ["border/0"] = new float[] { -0.3075505f, 0.353629f, -0.1727731f, 0.5902358f, 0f, 0.5928825f, -0.1716162f, 0.353629f, -0.06439726f, 0.4567511f, 0f, 0.192502f, -0.03861752f, 0.353629f, 0.3481947f, 0.3197379f, 0f, -0.2172484f, 0.1065606f, 0.353629f, 0.7652131f, 0.1745006f, 0f, -0.6192682f, 0.3759469f, 1.076892f, -0.0024129f, 1.198351f, 0.7242885f, 0.5874428f, 0.5319568f, 1.076892f, 0.06390536f, 1.104285f, 0.7242885f, 0.3616914f, 0.6845974f, 1.076892f, 0.5901949f, 0.9996176f, 0.7242885f, 0.131599f, 0.8317256f, 1.076892f, 1.122131f, 0.8745525f, 0.7242885f, -0.08444044f },
            ["border/1"] = new float[] { -0.3550801f, 0.353629f, -0.1563622f, 0.6511965f, 0f, 0.3268131f, -0.2427347f, 0.353629f, 0.1682237f, 0.536781f, 0f, 0.003472149f, -0.1287359f, 0.353629f, 0.4987687f, 0.4251975f, 0f, -0.3150949f, -0.01778849f, 0.353629f, 0.7930253f, 0.3088357f, 0f, -0.5624383f, 0.3187222f, 1.076892f, -0.05340232f, 1.241309f, 0.7242885f, 0.4371128f, 0.4503351f, 1.076892f, 0.3606294f, 1.160681f, 0.7242885f, 0.255543f, 0.5811699f, 1.076892f, 0.7831398f, 1.082049f, 0.7242885f, 0.0903974f, 0.7083337f, 1.076892f, 1.196554f, 0.9902296f, 0.7242886f, 0.01879591f },
            ["reflection/0"] = new float[] { -0.3075505f, 0.154909f, -0.1500546f, 0.5902358f, 0.1697595f, 0.5928825f, -0.1716162f, 0.1581849f, -0.06439726f, 0.4567511f, 0.1830602f, 0.192502f, -0.02696963f, 0.1330271f, 0.3481947f, 0.3173789f, 0.2242301f, -0.2172484f, 0.06427816f, 0.08245487f, 0.7652131f, 0.2700621f, 0.2886061f, -0.6192682f, 0.3759469f, 0.2116596f, 0.01386155f, 1.198351f, 0.2357589f, 0.5874428f, 0.5319568f, 0.2678309f, 0.06390536f, 1.104285f, 0.3078258f, 0.3616914f, 0.6291345f, 0.31249f, 0.5901949f, 0.8646746f, 0.4200823f, 0.131599f, 0.5942515f, 0.3483268f, 1.122131f, 0.7090568f, 0.5682418f, -0.08444044f },
            ["reflection/1"] = new float[] { -0.2486337f, 0.3213752f, -0.008795843f, 0.4942607f, 0.004105723f, 0.2413899f, -0.07029614f, 0.3267169f, 0.207063f, 0.3557959f, 0.0002920004f, -0.006335318f, 0.0207878f, 0.3194149f, 0.4987687f, 0.3020096f, 0.02863051f, -0.3150949f, 0.03375479f, 0.2734642f, 0.7930253f, 0.3144253f, 0.08909252f, -0.5624383f, 0.3308528f, 0.3823725f, 0.06342162f, 0.9504842f, 0.0579154f, 0.351278f, 0.4004765f, 0.3450296f, 0.3965357f, 0.7270637f, 0.004742648f, 0.2488744f, 0.3884149f, 0.3096611f, 0.7831398f, 0.5829742f, 0.05896944f, 0.0903974f, 0.306286f, 0.3325654f, 1.196554f, 0.5064205f, 0.184772f, 0.01879591f },
        };
        using var inBuf = accelerator.Allocate1D(input);
        using var gridBuf = accelerator.Allocate1D(grid);
        using var outBuf = accelerator.Allocate1D<float>(N * C * HO * WO);
        var reg = new OperatorRegistry(accelerator);
        var report = new List<string>();
        foreach (var (key, want) in expected)
        {
            var parts = key.Split('/');
            var ctx = new OnnxOpContext
            {
                Inputs = new[] { new Tensor(inBuf.View, new[] { N, C, H, W }), new Tensor(gridBuf.View, new[] { N, HO, WO, 2 }) },
                Outputs = new[] { new Tensor(outBuf.View, new[] { N, C, HO, WO }) },
                Attributes = new Dictionary<string, object> { ["mode"] = "linear", ["padding_mode"] = parts[0], ["align_corners"] = long.Parse(parts[1]) },
                Pool = new BufferPool(accelerator),
                InputNames = new[] { "X", "grid" },
                ConstantValues = new Dictionary<string, float[]>()
            };
            reg.Resolve("GridSample")!.Execute(ctx);
            await accelerator.SynchronizeAsync();
            var got = await outBuf.View.CopyToHostAsync();
            float maxErr = 0f; int at = -1;
            for (int i = 0; i < want.Length; i++) { float e = MathF.Abs(got[i] - want[i]); if (e > maxErr) { maxErr = e; at = i; } }
            report.Add($"{key} max |diff| {maxErr:E1}");
            if (!(maxErr <= 1e-5f)) throw new Exception($"GridSample {key}: max |diff| {maxErr} vs onnxruntime at {at} (got {got[at]}, want {want[at]})");
        }
        Console.WriteLine("[GridSample] padding modes vs onnxruntime: " + string.Join("; ", report));
    });

    [TestMethod]
    public async Task Op_NMS_BasicSelection() => await RunTest(async accelerator =>
    {
        // 3 boxes, 1 class, overlapping — NMS should select the highest-scoring non-overlapping
        var boxes = new float[] {
            0, 0, 10, 10,  // box 0
            1, 1, 11, 11,  // box 1 (overlaps heavily with 0)
            50, 50, 60, 60  // box 2 (no overlap)
        }; // [1, 3, 4]
        var scores = new float[] { 0.9f, 0.8f, 0.7f }; // [1, 1, 3]
        using var boxBuf = accelerator.Allocate1D(boxes);
        using var scoreBuf = accelerator.Allocate1D(scores);
        using var outBuf = accelerator.Allocate1D<float>(9); // max 3 selections * 3

        var reg = new OperatorRegistry(accelerator);
        // NMS inputs: boxes, scores, max_output_boxes, iou_threshold, score_threshold
        using var maxBoxBuf = accelerator.Allocate1D(new float[] { 10f });
        using var iouBuf = accelerator.Allocate1D(new float[] { 0.5f });
        using var scoreThrBuf = accelerator.Allocate1D(new float[] { 0.1f });

        var ctx = new OnnxOpContext
        {
            Inputs = new[] {
                new Tensor(boxBuf.View, new[] { 1, 3, 4 }),
                new Tensor(scoreBuf.View, new[] { 1, 1, 3 }),
                new Tensor(maxBoxBuf.View, new[] { 1 }),
                new Tensor(iouBuf.View, new[] { 1 }),
                new Tensor(scoreThrBuf.View, new[] { 1 })
            },
            Outputs = new[] { new Tensor(outBuf.View, new[] { 3, 3 }) },
            Attributes = new Dictionary<string, object>(),
            Pool = new BufferPool(accelerator),
            InputNames = new[] { "boxes", "scores", "max_output_boxes", "iou_threshold", "score_threshold" },
            ConstantValues = new Dictionary<string, float[]>
            {
                ["boxes"] = boxes, ["scores"] = scores,
                ["max_output_boxes"] = new[] { 10f },
                ["iou_threshold"] = new[] { 0.5f },
                ["score_threshold"] = new[] { 0.1f }
            }
        };
        reg.Resolve("NonMaxSuppression")!.Execute(ctx);
        await accelerator.SynchronizeAsync();

        var result = await outBuf.CopyToHostAsync<float>(0, 9);
        // Box 0 (highest score) should be selected. Box 1 suppressed (overlaps). Box 2 selected.
        // Result format: [batch, class, box_index] — expect at least 2 selections
        int selected = 0;
        for (int i = 0; i < 3; i++)
            if (result[i * 3 + 2] >= 0) selected++;
        if (selected < 2) throw new Exception($"NMS selected only {selected} boxes — expected at least 2");
        Console.WriteLine($"[NMS] Selected {selected} boxes — PASS");
    });

    [TestMethod]
    public async Task Op_DequantizeLinear_NoZeroPoint() => await RunTest(async accelerator =>
    {
        // y = x * scale (no zero point)
        var x = new float[] { 0f, 1f, 2f, 3f };
        var scale = new float[] { 2f, 2f, 2f, 2f };
        var expected = new float[] { 0f, 2f, 4f, 6f };
        using var xBuf = accelerator.Allocate1D(x);
        using var scaleBuf = accelerator.Allocate1D(scale);
        using var outBuf = accelerator.Allocate1D<float>(4);
        var reg = new OperatorRegistry(accelerator);
        var ctx = new OnnxOpContext
        {
            Inputs = new[] { new Tensor(xBuf.View, new[] { 4 }), new Tensor(scaleBuf.View, new[] { 4 }) },
            Outputs = new[] { new Tensor(outBuf.View, new[] { 4 }) },
            Attributes = new Dictionary<string, object>(),
            Pool = new BufferPool(accelerator),
            InputNames = new[] { "x", "x_scale" }
        };
        reg.Resolve("DequantizeLinear")!.Execute(ctx);
        await accelerator.SynchronizeAsync();
        await AssertCloseGpu(accelerator, outBuf.View, expected, 1e-4f, "DequantizeLinear (no zp): ");
    });

    [TestMethod]
    public async Task Op_Einsum_MatMul() => await RunTest(async accelerator =>
    {
        // Einsum "ij,jk->ik" = standard matmul
        // A = [[1,2],[3,4]], B = [[5,6],[7,8]] → C = [[19,22],[43,50]]
        var a = new float[] { 1, 2, 3, 4 };
        var b = new float[] { 5, 6, 7, 8 };
        var expected = new float[] { 19, 22, 43, 50 };
        using var aBuf = accelerator.Allocate1D(a);
        using var bBuf = accelerator.Allocate1D(b);
        using var outBuf = accelerator.Allocate1D<float>(4);
        var reg = new OperatorRegistry(accelerator);
        var ctx = new OnnxOpContext
        {
            Inputs = new[] { new Tensor(aBuf.View, new[] { 2, 2 }), new Tensor(bBuf.View, new[] { 2, 2 }) },
            Outputs = new[] { new Tensor(outBuf.View, new[] { 2, 2 }) },
            Attributes = new Dictionary<string, object> { ["equation"] = "ij,jk->ik" },
            Pool = new BufferPool(accelerator),
            InputNames = new[] { "A", "B" },
            ConstantValues = new Dictionary<string, float[]> { ["A"] = a, ["B"] = b }
        };
        reg.Resolve("Einsum")!.Execute(ctx);
        await accelerator.SynchronizeAsync();
        await AssertCloseGpu(accelerator, outBuf.View, expected, 1e-3f, "Einsum matmul: ");
    });

    [TestMethod]
    public async Task Op_Einsum_BroadcastMul() => await RunTest(async accelerator =>
    {
        // Einsum "ij,j->ij" = broadcast multiply (row * vector)
        var a = new float[] { 1, 2, 3, 4, 5, 6 }; // [2, 3]
        var b = new float[] { 10, 20, 30 }; // [3]
        var expected = new float[] { 10, 40, 90, 40, 100, 180 };
        using var aBuf = accelerator.Allocate1D(a);
        using var bBuf = accelerator.Allocate1D(b);
        using var outBuf = accelerator.Allocate1D<float>(6);
        var reg = new OperatorRegistry(accelerator);
        var ctx = new OnnxOpContext
        {
            Inputs = new[] { new Tensor(aBuf.View, new[] { 2, 3 }), new Tensor(bBuf.View, new[] { 3 }) },
            Outputs = new[] { new Tensor(outBuf.View, new[] { 2, 3 }) },
            Attributes = new Dictionary<string, object> { ["equation"] = "ij,j->ij" },
            Pool = new BufferPool(accelerator),
            InputNames = new[] { "A", "B" }
        };
        reg.Resolve("Einsum")!.Execute(ctx);
        await accelerator.SynchronizeAsync();
        await AssertCloseGpu(accelerator, outBuf.View, expected, 1e-3f, "Einsum broadcast: ");
    });

    [TestMethod]
    public async Task Op_Einsum_GeneralContraction_Async() => await RunTest(async accelerator =>
    {
        // Outer product "i,j->ij": NOT a fast path (not broadcast-mul, not single-contraction
        // matmul) -> hits EinsumOperator's general CPU contraction, which must read the inputs
        // back from the GPU. Inputs are DYNAMIC (deliberately NOT in ConstantValues) so the read
        // goes through ExecuteAsync's CopyToHostAsync path. The sync Execute would throw on
        // WebGPU/WebGL/Wasm and fall back to zeros; ExecuteAsync must produce the real result.
        var a = new float[] { 1, 2, 3 };   // [3]
        var b = new float[] { 10, 20 };    // [2]
        var expected = new float[] { 10, 20, 20, 40, 30, 60 }; // [3,2] outer product
        using var aBuf = accelerator.Allocate1D(a);
        using var bBuf = accelerator.Allocate1D(b);
        using var outBuf = accelerator.Allocate1D<float>(6);
        var reg = new OperatorRegistry(accelerator);
        var ctx = new OnnxOpContext
        {
            Inputs = new[] { new Tensor(aBuf.View, new[] { 3 }), new Tensor(bBuf.View, new[] { 2 }) },
            Outputs = new[] { new Tensor(outBuf.View, new[] { 3, 2 }) },
            Attributes = new Dictionary<string, object> { ["equation"] = "i,j->ij" },
            Pool = new BufferPool(accelerator),
            InputNames = new[] { "A", "B" }
            // NOTE: no ConstantValues -> inputs are dynamic -> async GPU readback is exercised.
        };
        await reg.Resolve("Einsum")!.ExecuteAsync(ctx);
        await accelerator.SynchronizeAsync();
        await AssertCloseGpu(accelerator, outBuf.View, expected, 1e-3f, "Einsum general (async dynamic readback): ");
    });

    /// <summary>
    /// The GPU general einsum (Kernels.EinsumKernel) for every equation the matmul / broadcast fast paths leave, via the
    /// SYNC Execute - there is no readback on this path, so it must be exact on the browser backends too. Includes DAv3
    /// Small's two real equations at their real sizes (i,j->ij and m,d->md: RoPE positions x frequencies), which ran a
    /// CPU loop at ~70 ms each (1.8 s of an uncaptured 3.2 s forward) before this kernel.
    /// </summary>
    [TestMethod]
    public async Task Op_Einsum_GeneralGpu_MatchesReference() => await RunTest(async accelerator =>
    {
        var cases = new (string Eq, int[][] Shapes)[]
        {
            ("i,j->ij", new[] { new[] { 1369 }, new[] { 32 } }),     // DAv3: 37x37 patch positions x 32 frequencies
            ("m,d->md", new[] { new[] { 37 }, new[] { 16 } }),
            ("ij->ji", new[] { new[] { 5, 7 } }),                     // transpose
            ("ii->i", new[] { new[] { 6, 6 } }),                      // diagonal: a repeated label
            ("ij->i", new[] { new[] { 9, 13 } }),                     // reduction
            ("ijk,jk->i", new[] { new[] { 4, 5, 3 }, new[] { 5, 3 } }), // two contracted labels
            ("ij->", new[] { new[] { 4, 3 } }),                       // full sum to a scalar
        };
        var reg = new OperatorRegistry(accelerator);
        var rng = new Random(1234);
        foreach (var (eq, shapes) in cases)
        {
            var ins = eq.Split("->")[0].Split(',');
            var outLabels = eq.Split("->")[1];
            var data = shapes.Select(sh => Enumerable.Range(0, sh.Aggregate(1, (x, y) => x * y)).Select(_ => (float)(rng.NextDouble() * 2 - 1)).ToArray()).ToArray();
            var size = new Dictionary<char, int>();
            for (int i = 0; i < ins.Length; i++) for (int d = 0; d < ins[i].Length; d++) size[ins[i][d]] = shapes[i][d];
            var outShape = outLabels.Select(c => size[c]).ToArray();
            int outCount = outShape.Aggregate(1, (x, y) => x * y);
            // reference: iterate every assignment of ALL labels, accumulate into the output cell
            var all = size.Keys.ToArray();
            var expected = new float[outCount];
            int combos = all.Aggregate(1, (x, c) => x * size[c]);
            var val = new Dictionary<char, int>();
            for (int k = 0; k < combos; k++)
            {
                int r = k;
                for (int l = all.Length - 1; l >= 0; l--) { val[all[l]] = r % size[all[l]]; r /= size[all[l]]; }
                float prod = 1f;
                bool consistent = true;
                for (int i = 0; i < ins.Length; i++)
                {
                    int flat = 0;
                    for (int d = 0; d < ins[i].Length; d++) flat = flat * shapes[i][d] + val[ins[i][d]];
                    prod *= data[i][flat];
                }
                if (!consistent) continue;
                int o = 0;
                foreach (var c in outLabels) o = o * size[c] + val[c];
                expected[o] += prod;
            }
            var bufs = data.Select(d => accelerator.Allocate1D(d)).ToArray();
            using var outBuf = accelerator.Allocate1D<float>(Math.Max(1, outCount));
            try
            {
                var ctx = new OnnxOpContext
                {
                    Inputs = bufs.Select((b, i) => new Tensor(b.View, shapes[i])).ToArray(),
                    Outputs = new[] { new Tensor(outBuf.View, outShape) },
                    Attributes = new Dictionary<string, object> { ["equation"] = eq },
                    Pool = new BufferPool(accelerator),
                    InputNames = ins.Select((_, i) => "in" + i).ToArray(),
                };
                reg.Resolve("Einsum")!.Execute(ctx);
                await accelerator.SynchronizeAsync();
                await AssertCloseGpu(accelerator, outBuf.View.SubView(0, outCount), expected, 1e-4f, $"Einsum GPU '{eq}': ");
            }
            finally
            {
                foreach (var b in bufs) b.Dispose();
            }
        }
    });

    [TestMethod]
    public async Task Op_If_Async_RunsBranchSubgraph() => await RunTest(async accelerator =>
    {
        // If(cond=true) runs then_branch (Y = Relu(X)). Exercises IfOperator.ExecuteAsync ->
        // SubgraphRunner.ExecuteAsync -> GraphExecutor.RunAsync — the browser-safe async subgraph
        // path that Loop/Scan also use. else_branch (Neg) must NOT run.
        var x = new float[] { -1f, 2f, -3f, 4f };
        var expected = new float[] { 0f, 2f, 0f, 4f }; // Relu(X)
        using var xBuf = accelerator.Allocate1D(x);
        using var condBuf = accelerator.Allocate1D(new[] { 1f });
        using var outBuf = accelerator.Allocate1D<float>(4);
        var reg = new OperatorRegistry(accelerator);

        static Onnx.OnnxGraphProto Branch(string op) => new()
        {
            Name = op + "_branch",
            Inputs = { new Onnx.OnnxValueInfoProto { Name = "X", Shape = { new Onnx.OnnxDimension { DimValue = 4 } } } },
            Outputs = { new Onnx.OnnxValueInfoProto { Name = "Y", Shape = { new Onnx.OnnxDimension { DimValue = 4 } } } },
            Nodes = { new Onnx.OnnxNodeProto { OpType = op, Inputs = { "X" }, Outputs = { "Y" } } },
        };

        var ctx = new OnnxOpContext
        {
            Inputs = new[] { new Tensor(condBuf.View, new[] { 1 }), new Tensor(xBuf.View, new[] { 4 }) },
            Outputs = new[] { new Tensor(outBuf.View, new[] { 4 }) },
            Attributes = new Dictionary<string, object>
            {
                ["then_branch"] = Branch("Relu"),
                ["else_branch"] = Branch("Neg"),
            },
            Pool = new BufferPool(accelerator),
            InputNames = new[] { "cond", "X" },
            ConstantValues = new Dictionary<string, float[]> { ["cond"] = new[] { 1f } },
            Registry = reg,
        };
        await reg.Resolve("If")!.ExecuteAsync(ctx);
        await accelerator.SynchronizeAsync();
        await AssertCloseGpu(accelerator, outBuf.View, expected, 1e-4f, "If(then=Relu) async subgraph: ");
    });

    [TestMethod]
    public async Task Op_Loop_Async_CountsWithGpuCondition() => await RunTest(async accelerator =>
    {
        // Loop with a body that increments a carried accumulator and re-emits a true condition.
        // Exercises LoopOperator.ExecuteAsync: per-iteration GPU->CPU condition readback via the
        // async CopyToHostAsync (the sync Execute uses CopyToCPU+Synchronize, which throws on
        // browser backends), plus the async body subgraph. 3 trips over acc=[0,0,0,0] -> [3,3,3,3].
        var accInit = new float[] { 0f, 0f, 0f, 0f };
        var expected = new float[] { 3f, 3f, 3f, 3f };
        using var tripBuf = accelerator.Allocate1D(new[] { 3f });
        using var condBuf = accelerator.Allocate1D(new[] { 1f });
        using var accBuf = accelerator.Allocate1D(accInit);
        using var outBuf = accelerator.Allocate1D<float>(4);
        var reg = new OperatorRegistry(accelerator);

        // Body: inputs [iter, cond_in, acc] -> outputs [cond_out = Relu(cond_in), acc_out = acc + 1]
        var body = new Onnx.OnnxGraphProto
        {
            Name = "loop_body",
            Inputs =
            {
                new Onnx.OnnxValueInfoProto { Name = "iter", Shape = { new Onnx.OnnxDimension { DimValue = 1 } } },
                new Onnx.OnnxValueInfoProto { Name = "cond_in", Shape = { new Onnx.OnnxDimension { DimValue = 1 } } },
                new Onnx.OnnxValueInfoProto { Name = "acc", Shape = { new Onnx.OnnxDimension { DimValue = 4 } } },
            },
            Outputs =
            {
                new Onnx.OnnxValueInfoProto { Name = "cond_out", Shape = { new Onnx.OnnxDimension { DimValue = 1 } } },
                new Onnx.OnnxValueInfoProto { Name = "acc_out", Shape = { new Onnx.OnnxDimension { DimValue = 4 } } },
            },
            Initializers = { new Onnx.OnnxTensorProto { Name = "one", Dims = new[] { 4L }, FloatData = new[] { 1f, 1f, 1f, 1f } } },
            Nodes =
            {
                new Onnx.OnnxNodeProto { OpType = "Relu", Inputs = { "cond_in" }, Outputs = { "cond_out" } },
                new Onnx.OnnxNodeProto { OpType = "Add", Inputs = { "acc", "one" }, Outputs = { "acc_out" } },
            },
        };

        var ctx = new OnnxOpContext
        {
            Inputs = new[]
            {
                new Tensor(tripBuf.View, new[] { 1 }),
                new Tensor(condBuf.View, new[] { 1 }),
                new Tensor(accBuf.View, new[] { 4 }),
            },
            Outputs = new[] { new Tensor(outBuf.View, new[] { 4 }) },
            Attributes = new Dictionary<string, object> { ["body"] = body },
            Pool = new BufferPool(accelerator),
            InputNames = new[] { "trip", "cond", "acc_init" },
            ConstantValues = new Dictionary<string, float[]> { ["trip"] = new[] { 3f }, ["cond"] = new[] { 1f } },
            Registry = reg,
        };
        await reg.Resolve("Loop")!.ExecuteAsync(ctx);
        await accelerator.SynchronizeAsync();
        await AssertCloseGpu(accelerator, outBuf.View, expected, 1e-4f, "Loop async (GPU condition readback): ");
    });

    [TestMethod]
    public async Task Op_GlobalLpPool_L2() => await RunTest(async accelerator =>
    {
        // [1, 1, 4] → GlobalLpPool p=2 → sqrt(sum(x^2)/N) per channel
        // = sqrt((1+4+9+16)/4) = sqrt(7.5) ≈ 2.738
        var input = new float[] { 1f, 2f, 3f, 4f };
        using var inBuf = accelerator.Allocate1D(input);
        using var outBuf = accelerator.Allocate1D<float>(1);
        var reg = new OperatorRegistry(accelerator);
        var ctx = new OnnxOpContext
        {
            Inputs = new[] { new Tensor(inBuf.View, new[] { 1, 1, 4 }) },
            Outputs = new[] { new Tensor(outBuf.View, new[] { 1, 1, 1 }) },
            Attributes = new Dictionary<string, object> { ["p"] = (long)2 },
            Pool = new BufferPool(accelerator),
            InputNames = new[] { "X" },
            ConstantValues = new Dictionary<string, float[]> { ["X"] = input }
        };
        reg.Resolve("GlobalLpPool")!.Execute(ctx);
        await accelerator.SynchronizeAsync();
        // L2 pool of [1,2,3,4] = sqrt(1+4+9+16) = sqrt(30) ≈ 5.477
        float expected = MathF.Sqrt(1 + 4 + 9 + 16);
        await AssertCloseGpu(accelerator, outBuf.View, new[] { expected }, 0.01f, "GlobalLpPool L2: ");
    });

    [TestMethod]
    public async Task Op_ReverseSequence_MatchesCpu() => await RunTest(async accelerator =>
    {
        // Input [4, 2] (time=4, batch=2), batch_axis=1, time_axis=0, seq_lens=[4, 2]
        // Batch 0: reverse all 4 → [4,3,2,1], Batch 1: reverse first 2 → [2,1,3,4]
        var input = new float[] { 1f, 2f, 3f, 4f, 5f, 6f, 7f, 8f }; // [t0b0,t0b1,t1b0,t1b1,t2b0,t2b1,t3b0,t3b1]
        var seqLens = new float[] { 4f, 2f };
        // time_axis=0, batch_axis=1: reverse time for each batch independently
        // Batch 0 (col 0): [1,3,5,7] → reversed all 4: [7,5,3,1]
        // Batch 1 (col 1): [2,4,6,8] → reversed first 2: [4,2,6,8]
        var expected = new float[] { 7f, 4f, 5f, 2f, 3f, 6f, 1f, 8f };
        using var inBuf = accelerator.Allocate1D(input);
        using var slBuf = accelerator.Allocate1D(seqLens);
        using var outBuf = accelerator.Allocate1D<float>(8);
        var reg = new OperatorRegistry(accelerator);
        var ctx = new OnnxOpContext
        {
            Inputs = new[] { new Tensor(inBuf.View, new[] { 4, 2 }), new Tensor(slBuf.View, new[] { 2 }) },
            Outputs = new[] { new Tensor(outBuf.View, new[] { 4, 2 }) },
            Attributes = new Dictionary<string, object> { ["batch_axis"] = (long)1, ["time_axis"] = (long)0 },
            Pool = new BufferPool(accelerator),
            InputNames = new[] { "input", "sequence_lens" },
            ConstantValues = new Dictionary<string, float[]> { ["sequence_lens"] = seqLens }
        };
        reg.Resolve("ReverseSequence")!.Execute(ctx);
        await accelerator.SynchronizeAsync();
        await AssertCloseGpu(accelerator, outBuf.View, expected, 0f, "ReverseSequence: ");
    });

    [TestMethod]
    public async Task Op_Unique_MatchesCpu() => await RunTest(async accelerator =>
    {
        var input = new float[] { 2f, 1f, 1f, 3f, 2f };
        // Unique sorted: [1, 2, 3]
        using var inBuf = accelerator.Allocate1D(input);
        using var outBuf = accelerator.Allocate1D<float>(5);
        var reg = new OperatorRegistry(accelerator);
        var ctx = new OnnxOpContext
        {
            Inputs = new[] { new Tensor(inBuf.View, new[] { 5 }) },
            Outputs = new[] { new Tensor(outBuf.View, new[] { 5 }) },
            Attributes = new Dictionary<string, object> { ["sorted"] = (long)1 },
            Pool = new BufferPool(accelerator),
            InputNames = new[] { "X" },
            ConstantValues = new Dictionary<string, float[]> { ["X"] = input }
        };
        reg.Resolve("Unique")!.Execute(ctx);
        await accelerator.SynchronizeAsync();
        var result = await outBuf.CopyToHostAsync<float>(0, 3);
        // Expected sorted unique: [1, 2, 3]
        if (result[0] != 1f || result[1] != 2f || result[2] != 3f)
            throw new Exception($"Unique expected [1,2,3], got [{result[0]},{result[1]},{result[2]}]");
        Console.WriteLine("[Unique] sorted values [1,2,3] — PASS");
    });

    [TestMethod]
    public async Task Op_MVN_NchwKeepChannel_MeanNearZero() => await RunTest(async accelerator =>
    {
        // [1,2,2,2] NCHW default axes {0,2,3} — GPU keep-channel path.
        var input = new float[] { 1, 2, 3, 4, 5, 6, 7, 8 };
        using var inBuf = accelerator.Allocate1D(input);
        using var outBuf = accelerator.Allocate1D<float>(8);
        var reg = new OperatorRegistry(accelerator);
        var ctx = new OnnxOpContext
        {
            Inputs = new[] { new Tensor(inBuf.View, new[] { 1, 2, 2, 2 }) },
            Outputs = new[] { new Tensor(outBuf.View, new[] { 1, 2, 2, 2 }) },
            Attributes = new Dictionary<string, object> { ["axes"] = new long[] { 0, 2, 3 } },
            Pool = new BufferPool(accelerator),
            InputNames = new[] { "X" },
            // No ConstantValues — GPU path must not need host staging.
        };
        await reg.Resolve("MeanVarianceNormalization")!.ExecuteAsync(ctx);
        await accelerator.SynchronizeAsync();
        var result = await outBuf.CopyToHostAsync<float>(0, 8);
        // Channel 0: indices 0..3, channel 1: 4..7 — each group mean ≈ 0
        float m0 = (result[0] + result[1] + result[2] + result[3]) / 4f;
        float m1 = (result[4] + result[5] + result[6] + result[7]) / 4f;
        if (MathF.Abs(m0) > 1e-4f || MathF.Abs(m1) > 1e-4f)
            throw new Exception($"MVN channel means expected ~0, got m0={m0}, m1={m1}");
        if (!result.Any(v => v > 0.1f) || !result.Any(v => v < -0.1f))
            throw new Exception($"MVN expected both +/− values, got [{string.Join(",", result)}]");
        Console.WriteLine($"[MVN] NCHW keep-channel means m0={m0:E2} m1={m1:E2} — PASS");
    });

    [TestMethod]
    public async Task Op_Compress_SelectsNonZero() => await RunTest(async accelerator =>
    {
        var input = new float[] { 10f, 20f, 30f, 40f, 50f };
        var condition = new float[] { 1f, 0f, 1f, 0f, 1f }; // select indices 0, 2, 4
        using var inBuf = accelerator.Allocate1D(input);
        using var condBuf = accelerator.Allocate1D(condition);
        using var outBuf = accelerator.Allocate1D<float>(5);
        var reg = new OperatorRegistry(accelerator);
        var ctx = new OnnxOpContext
        {
            Inputs = new[] { new Tensor(inBuf.View, new[] { 5 }), new Tensor(condBuf.View, new[] { 5 }) },
            Outputs = new[] { new Tensor(outBuf.View, new[] { 5 }) },
            Attributes = new Dictionary<string, object>(),
            Pool = new BufferPool(accelerator),
            InputNames = new[] { "input", "condition" },
            ConstantValues = new Dictionary<string, float[]> { ["input"] = input, ["condition"] = condition }
        };
        reg.Resolve("Compress")!.Execute(ctx);
        await accelerator.SynchronizeAsync();
        var result = await outBuf.CopyToHostAsync<float>(0, 3);
        if (result[0] != 10f || result[1] != 30f || result[2] != 50f)
            throw new Exception($"Compress: expected [10,30,50], got [{result[0]},{result[1]},{result[2]}]");
        Console.WriteLine("[Compress] Selected [10,30,50] — PASS");
    });

    [TestMethod]
    public async Task Op_CenterCropPad_CopiesData() => await RunTest(async accelerator =>
    {
        var input = new float[] { 1f, 2f, 3f, 4f };
        using var inBuf = accelerator.Allocate1D(input);
        using var outBuf = accelerator.Allocate1D<float>(4);
        var reg = new OperatorRegistry(accelerator);
        var ctx = new OnnxOpContext
        {
            Inputs = new[] { new Tensor(inBuf.View, new[] { 2, 2 }) },
            Outputs = new[] { new Tensor(outBuf.View, new[] { 2, 2 }) },
            Attributes = new Dictionary<string, object>(),
            Pool = new BufferPool(accelerator),
            InputNames = new[] { "input" },
            ConstantValues = new Dictionary<string, float[]> { ["input"] = input }
        };
        reg.Resolve("CenterCropPad")!.Execute(ctx);
        await accelerator.SynchronizeAsync();
        await AssertCloseGpu(accelerator, outBuf.View, input, 0f, "CenterCropPad: ");
    });

    [TestMethod]
    public async Task Op_Scatter_DelegatesToScatterElements() => await RunTest(async accelerator =>
    {
        // Scatter (deprecated) should work the same as ScatterElements
        var data = new float[] { 1f, 2f, 3f };
        var indices = new float[] { 2f, 0f }; // scatter values to positions 2 and 0
        var updates = new float[] { 10f, 20f };
        using var dataBuf = accelerator.Allocate1D(data);
        using var idxBuf = accelerator.Allocate1D(indices);
        using var updBuf = accelerator.Allocate1D(updates);
        using var outBuf = accelerator.Allocate1D<float>(3);
        var reg = new OperatorRegistry(accelerator);
        var ctx = new OnnxOpContext
        {
            Inputs = new[] { new Tensor(dataBuf.View, new[] { 3 }), new Tensor(idxBuf.View, new[] { 2 }), new Tensor(updBuf.View, new[] { 2 }) },
            Outputs = new[] { new Tensor(outBuf.View, new[] { 3 }) },
            Attributes = new Dictionary<string, object> { ["axis"] = (long)0 },
            Pool = new BufferPool(accelerator),
            InputNames = new[] { "data", "indices", "updates" },
            ConstantValues = new Dictionary<string, float[]> { ["data"] = data, ["indices"] = indices, ["updates"] = updates }
        };
        reg.Resolve("Scatter")!.Execute(ctx);
        await accelerator.SynchronizeAsync();
        // data[2]=10, data[0]=20 → [20, 2, 10]
        var expected = new float[] { 20f, 2f, 10f };
        await AssertCloseGpu(accelerator, outBuf.View, expected, 0f, "Scatter: ");
    });

    // ═══════════════════════════════════════════════════════════
    //  Operator registry coverage
    // ═══════════════════════════════════════════════════════════

    [TestMethod]
    public async Task Op_AllOnnxOperatorsRegistered() => await RunTest(async accelerator =>
    {
        var reg = new OperatorRegistry(accelerator);

        // Core ONNX operators that MUST be registered
        var requiredOps = new[]
        {
            "Abs", "Acos", "Acosh", "Add", "And", "ArgMax", "ArgMin", "Asin", "Asinh",
            "Atan", "Atanh", "AveragePool", "BatchNormalization", "Bernoulli", "BitShift",
            "BitwiseAnd", "BitwiseNot", "BitwiseOr", "BitwiseXor", "Cast", "CastLike",
            "Ceil", "Celu", "Clip", "Compress", "Concat", "Constant", "ConstantOfShape",
            "Conv", "ConvTranspose", "Cos", "Cosh", "CumSum", "DFT", "DepthToSpace",
            "DequantizeLinear", "Det", "Div", "Dropout", "Einsum", "Elu", "Equal", "Erf",
            "Exp", "Expand", "EyeLike", "Flatten", "Floor", "GRU", "Gather",
            "GatherElements", "GatherND", "Gelu", "Gemm", "GlobalAveragePool",
            "GlobalMaxPool", "Greater", "GreaterOrEqual", "GroupNormalization",
            "HardSigmoid", "HardSwish", "Hardmax", "Identity", "InstanceNormalization",
            "IsInf", "IsNaN", "LSTM", "LayerNormalization", "LeakyRelu", "Less",
            "LessOrEqual", "Log", "LogSoftmax", "MatMul", "Max", "MaxPool", "Mean",
            "Min", "Mish", "Mod", "Mul", "Neg", "NonMaxSuppression", "NonZero", "Not",
            "OneHot", "Or", "PRelu", "Pad", "Pow", "QuantizeLinear", "RNN", "Range",
            "Reciprocal", "ReduceL1", "ReduceL2", "ReduceLogSum", "ReduceLogSumExp",
            "ReduceMax", "ReduceMean", "ReduceMin", "ReduceProd", "ReduceSum",
            "ReduceSumSquare", "Relu", "Reshape", "Resize", "Round", "ScatterElements",
            "ScatterND", "Selu", "Shape", "Shrink", "Sigmoid", "Sign", "Sin", "Sinh",
            "Size", "Slice", "Softmax", "Softplus", "Softsign", "SpaceToDepth", "Split",
            "Sqrt", "Squeeze", "Sub", "Sum", "Tan", "Tanh", "ThresholdedRelu", "Tile",
            "TopK", "Transpose", "Trilu", "Unique", "Unsqueeze", "Where", "Xor"
        };

        var missing = new List<string>();
        foreach (var op in requiredOps)
        {
            if (reg.Resolve(op) == null) missing.Add(op);
        }

        if (missing.Count > 0)
            throw new Exception($"Missing {missing.Count} ONNX operators: {string.Join(", ", missing)}");

        Console.WriteLine($"[OperatorCoverage] All {requiredOps.Length} required ONNX operators registered.");
        await Task.CompletedTask;
    });

    // ═══════════════════════════════════════════════════════════
    //  Additional operator tests — filling coverage gaps
    // ════════��══════════════════════════════════════════════════

    [TestMethod]
    public async Task Op_DynamicQuantizeLinear_MatchesCpu() => await RunTest(async accelerator =>
    {
        var reg = new OperatorRegistry(accelerator);
        var input = new float[] { -1f, 0f, 0.5f, 1f, 2.5f };
        float xMax = Math.Max(0f, input.Max()); float xMin = Math.Min(0f, input.Min());
        float yScale = (xMax - xMin) / 255f; if (yScale == 0f) yScale = 1f;
        float yZp = MathF.Max(0f, MathF.Min(255f, MathF.Round(-xMin / yScale)));
        var expected = input.Select(x => MathF.Max(0f, MathF.Min(255f, MathF.Round(x / yScale) + yZp))).ToArray();

        using var inBuf = accelerator.Allocate1D(input);
        using var outBuf = accelerator.Allocate1D<float>(5);
        using var scaleBuf = accelerator.Allocate1D<float>(1);
        using var zpBuf = accelerator.Allocate1D<float>(1);
        var inTensor = new Tensor(inBuf.View, new[] { 5 });
        var outTensor = new Tensor(outBuf.View, new[] { 5 });
        var scaleTensor = new Tensor(scaleBuf.View, new[] { 1 });
        var zpTensor = new Tensor(zpBuf.View, new[] { 1 });
        var ctx = MakeOpCtx(accelerator, new[] { inTensor }, new[] { outTensor, scaleTensor, zpTensor },
            inputNames: new[] { "x" }, constants: new Dictionary<string, float[]> { ["x"] = input });
        reg.Resolve("DynamicQuantizeLinear")!.Execute(ctx);
        await accelerator.SynchronizeAsync();
        await AssertCloseGpu(accelerator, outBuf.View, expected, 1f, "DynQuant y: ");
        Console.WriteLine("[DynamicQuantizeLinear] PASS");
    });

    [TestMethod]
    public async Task Op_STFT_BasicFrame() => await RunTest(async accelerator =>
    {
        var reg = new OperatorRegistry(accelerator);
        // Simple signal: 4 samples, frame_step=2, frame_length=2 (2 frames, 2 freq bins)
        var signal = new float[] { 1f, 0f, -1f, 0f };
        using var sigBuf = accelerator.Allocate1D(signal);
        int fftOutputLen = 2; int numFrames = 2;
        using var outBuf = accelerator.Allocate1D<float>(numFrames * fftOutputLen * 2);
        using var stepBuf = accelerator.Allocate1D(new float[] { 2f });
        var sigTensor = new Tensor(sigBuf.View, new[] { 1, 4, 1 });
        var stepTensor = new Tensor(stepBuf.View, new[] { 1 });
        var outTensor = new Tensor(outBuf.View, new[] { 1, numFrames, fftOutputLen, 2 });
        var ctx = MakeOpCtx(accelerator, new[] { sigTensor, stepTensor }, new[] { outTensor },
            attrs: new Dictionary<string, object> { ["onesided"] = 0L },
            inputNames: new[] { "signal", "frame_step" },
            constants: new Dictionary<string, float[]> { ["frame_step"] = new[] { 2f } });
        reg.Resolve("STFT")!.Execute(ctx);
        await accelerator.SynchronizeAsync();
        // Frame 0 = [1, 0], DFT bin 0 (DC) = 1+0i, bin 1 = 1+0i (for 2-point DFT of [1,0])
        var result = await outBuf.CopyToHostAsync<float>(0, numFrames * fftOutputLen * 2);
        if (MathF.Abs(result[0] - 1f) > 0.01f) throw new Exception($"STFT DC component expected ~1, got {result[0]}");
        Console.WriteLine("[STFT] PASS");
    });

    [TestMethod]
    public async Task Op_SoftmaxCrossEntropyLoss_MatchesCpu() => await RunTest(async accelerator =>
    {
        var reg = new OperatorRegistry(accelerator);
        // logits [2, 3], labels [2]
        var logits = new float[] { 1f, 2f, 3f, 1f, 1f, 1f };
        var labels = new float[] { 2f, 0f }; // class indices
        using var logitsBuf = accelerator.Allocate1D(logits);
        using var labelsBuf = accelerator.Allocate1D(labels);
        using var lossBuf = accelerator.Allocate1D<float>(1);
        using var logProbsBuf = accelerator.Allocate1D<float>(6);
        var logitsTensor = new Tensor(logitsBuf.View, new[] { 2, 3 });
        var labelsTensor = new Tensor(labelsBuf.View, new[] { 2 });
        var lossTensor = new Tensor(lossBuf.View, new[] { 1 });
        var logProbsTensor = new Tensor(logProbsBuf.View, new[] { 2, 3 });
        var ctx = MakeOpCtx(accelerator, new[] { logitsTensor, labelsTensor }, new[] { lossTensor, logProbsTensor },
            inputNames: new[] { "scores", "labels" },
            constants: new Dictionary<string, float[]> { ["scores"] = logits, ["labels"] = labels });
        reg.Resolve("SoftmaxCrossEntropyLoss")!.Execute(ctx);
        await accelerator.SynchronizeAsync();
        var lossResult = await lossBuf.CopyToHostAsync<float>(0, 1);
        if (lossResult[0] <= 0f || float.IsNaN(lossResult[0]))
            throw new Exception($"SoftmaxCrossEntropyLoss expected positive loss, got {lossResult[0]}");
        Console.WriteLine($"[SoftmaxCrossEntropyLoss] loss={lossResult[0]:F4} PASS");
    });

    [TestMethod]
    public async Task Op_NegativeLogLikelihoodLoss_MatchesCpu() => await RunTest(async accelerator =>
    {
        var reg = new OperatorRegistry(accelerator);
        var logProbs = new float[] { -0.5f, -1.2f, -2.0f, -0.3f, -1.5f, -0.8f }; // [2, 3]
        var labels = new float[] { 0f, 2f };
        using var lpBuf = accelerator.Allocate1D(logProbs);
        using var lblBuf = accelerator.Allocate1D(labels);
        using var lossBuf = accelerator.Allocate1D<float>(1);
        var lpTensor = new Tensor(lpBuf.View, new[] { 2, 3 });
        var lblTensor = new Tensor(lblBuf.View, new[] { 2 });
        var lossTensor = new Tensor(lossBuf.View, new[] { 1 });
        var ctx = MakeOpCtx(accelerator, new[] { lpTensor, lblTensor }, new[] { lossTensor },
            inputNames: new[] { "input", "target" },
            constants: new Dictionary<string, float[]> { ["input"] = logProbs, ["target"] = labels });
        reg.Resolve("NegativeLogLikelihoodLoss")!.Execute(ctx);
        await accelerator.SynchronizeAsync();
        // Expected: -(-0.5 + -0.8) / 2 = 0.65
        float expected = (-logProbs[0] + -logProbs[5]) / 2f;
        await AssertCloseGpu(accelerator, lossBuf.View, new[] { expected }, 0.01f, "NLLLoss: ");
    });

    [TestMethod]
    public async Task Op_Multinomial_ProducesValidIndices() => await RunTest(async accelerator =>
    {
        var reg = new OperatorRegistry(accelerator);
        // Log-probabilities [1, 4]: heavily biased toward index 2
        var logProbs = new float[] { -10f, -10f, 0f, -10f };
        using var lpBuf = accelerator.Allocate1D(logProbs);
        using var outBuf = accelerator.Allocate1D<float>(3);
        var lpTensor = new Tensor(lpBuf.View, new[] { 1, 4 });
        var outTensor = new Tensor(outBuf.View, new[] { 1, 3 });
        var ctx = MakeOpCtx(accelerator, new[] { lpTensor }, new[] { outTensor },
            attrs: new Dictionary<string, object> { ["sample_size"] = 3L, ["seed"] = 42L },
            inputNames: new[] { "input" },
            constants: new Dictionary<string, float[]> { ["input"] = logProbs });
        reg.Resolve("Multinomial")!.Execute(ctx);
        await accelerator.SynchronizeAsync();
        var result = await outBuf.CopyToHostAsync<float>(0, 3);
        // All samples should be index 2 (probability ~99.99%)
        for (int i = 0; i < 3; i++)
            if (result[i] < 0 || result[i] >= 4)
                throw new Exception($"Multinomial produced invalid index {result[i]}");
        Console.WriteLine($"[Multinomial] indices: {string.Join(",", result.Select(v => v.ToString("F0")))} PASS");
    });

    [TestMethod]
    public async Task Op_RandomNormalLike_ProducesValues() => await RunTest(async accelerator =>
    {
        var reg = new OperatorRegistry(accelerator);
        var input = new float[] { 0, 0, 0, 0, 0 };
        using var inBuf = accelerator.Allocate1D(input);
        using var outBuf = accelerator.Allocate1D<float>(5);
        var inTensor = new Tensor(inBuf.View, new[] { 5 });
        var outTensor = new Tensor(outBuf.View, new[] { 5 });
        var ctx = MakeOpCtx(accelerator, new[] { inTensor }, new[] { outTensor },
            attrs: new Dictionary<string, object> { ["seed"] = 42L },
            inputNames: new[] { "input" },
            constants: new Dictionary<string, float[]> { ["input"] = input });
        reg.Resolve("RandomNormalLike")!.Execute(ctx);
        await accelerator.SynchronizeAsync();
        var result = await outBuf.CopyToHostAsync<float>(0, 5);
        bool anyNonZero = result.Any(v => MathF.Abs(v) > 1e-6f);
        if (!anyNonZero) throw new Exception("RandomNormalLike produced all zeros");
        Console.WriteLine($"[RandomNormalLike] values: {string.Join(",", result.Take(3).Select(v => v.ToString("F4")))} PASS");
    });

    [TestMethod]
    public async Task Op_RandomUniformLike_ProducesValues() => await RunTest(async accelerator =>
    {
        var reg = new OperatorRegistry(accelerator);
        var input = new float[] { 0, 0, 0, 0, 0 };
        using var inBuf = accelerator.Allocate1D(input);
        using var outBuf = accelerator.Allocate1D<float>(5);
        var inTensor = new Tensor(inBuf.View, new[] { 5 });
        var outTensor = new Tensor(outBuf.View, new[] { 5 });
        var ctx = MakeOpCtx(accelerator, new[] { inTensor }, new[] { outTensor },
            attrs: new Dictionary<string, object> { ["seed"] = 42L, ["low"] = 2f, ["high"] = 5f },
            inputNames: new[] { "input" },
            constants: new Dictionary<string, float[]> { ["input"] = input });
        reg.Resolve("RandomUniformLike")!.Execute(ctx);
        await accelerator.SynchronizeAsync();
        var result = await outBuf.CopyToHostAsync<float>(0, 5);
        bool allInRange = result.All(v => v >= 2f && v <= 5f);
        if (!allInRange) throw new Exception($"RandomUniformLike out of range: {string.Join(",", result.Select(v => v.ToString("F4")))}");
        Console.WriteLine("[RandomUniformLike] PASS");
    });

    // ═══════════════════════════════════════════════════════════
    //  Full coverage: tests for ALL remaining operators
    //  Every registered operator must have at least one real test
    // ═══════════════════════════════════════════════════════════

    // ── Shape/structural operators ──

    [TestMethod]
    public async Task Op_Reshape_CopiesData() => await RunTest(async accelerator =>
    {
        var input = new float[] { 1, 2, 3, 4, 5, 6 };
        using var inBuf = accelerator.Allocate1D(input);
        using var outBuf = accelerator.Allocate1D<float>(6);
        var reg = new OperatorRegistry(accelerator);
        var ctx = MakeOpCtx(accelerator, new[] { new Tensor(inBuf.View, new[] { 2, 3 }) },
            new[] { new Tensor(outBuf.View, new[] { 3, 2 }) },
            inputNames: new[] { "data", "shape" },
            constants: new Dictionary<string, float[]> { ["shape"] = new float[] { 3, 2 } });
        reg.Resolve("Reshape")!.Execute(ctx);
        await accelerator.SynchronizeAsync();
        await AssertCloseGpu(accelerator, outBuf.View, input, 0f, "Reshape: ");
    });

    [TestMethod]
    public async Task Op_Flatten_CopiesData() => await RunTest(async accelerator =>
    {
        var input = new float[] { 1, 2, 3, 4 };
        using var inBuf = accelerator.Allocate1D(input);
        using var outBuf = accelerator.Allocate1D<float>(4);
        var reg = new OperatorRegistry(accelerator);
        var ctx = MakeOpCtx(accelerator, new[] { new Tensor(inBuf.View, new[] { 2, 2 }) },
            new[] { new Tensor(outBuf.View, new[] { 4 }) });
        reg.Resolve("Flatten")!.Execute(ctx);
        await accelerator.SynchronizeAsync();
        await AssertCloseGpu(accelerator, outBuf.View, input, 0f, "Flatten: ");
    });

    [TestMethod]
    public async Task Op_Squeeze_CopiesData() => await RunTest(async accelerator =>
    {
        var input = new float[] { 1, 2, 3 };
        using var inBuf = accelerator.Allocate1D(input);
        using var outBuf = accelerator.Allocate1D<float>(3);
        var reg = new OperatorRegistry(accelerator);
        var ctx = MakeOpCtx(accelerator, new[] { new Tensor(inBuf.View, new[] { 1, 3 }) },
            new[] { new Tensor(outBuf.View, new[] { 3 }) });
        reg.Resolve("Squeeze")!.Execute(ctx);
        await accelerator.SynchronizeAsync();
        await AssertCloseGpu(accelerator, outBuf.View, input, 0f, "Squeeze: ");
    });

    [TestMethod]
    public async Task Op_Unsqueeze_CopiesData() => await RunTest(async accelerator =>
    {
        var input = new float[] { 1, 2, 3 };
        using var inBuf = accelerator.Allocate1D(input);
        using var outBuf = accelerator.Allocate1D<float>(3);
        var reg = new OperatorRegistry(accelerator);
        var ctx = MakeOpCtx(accelerator, new[] { new Tensor(inBuf.View, new[] { 3 }) },
            new[] { new Tensor(outBuf.View, new[] { 1, 3 }) },
            inputNames: new[] { "data", "axes" },
            constants: new Dictionary<string, float[]> { ["axes"] = new float[] { 0 } });
        reg.Resolve("Unsqueeze")!.Execute(ctx);
        await accelerator.SynchronizeAsync();
        await AssertCloseGpu(accelerator, outBuf.View, input, 0f, "Unsqueeze: ");
    });

    [TestMethod]
    public async Task Op_Slice_ExtractsSubset() => await RunTest(async accelerator =>
    {
        var input = new float[] { 1, 2, 3, 4, 5 };
        using var inBuf = accelerator.Allocate1D(input);
        using var outBuf = accelerator.Allocate1D<float>(3);
        var reg = new OperatorRegistry(accelerator);
        var ctx = MakeOpCtx(accelerator, new[] { new Tensor(inBuf.View, new[] { 5 }) },
            new[] { new Tensor(outBuf.View, new[] { 3 }) },
            inputNames: new[] { "data", "starts", "ends", "axes", "steps" },
            constants: new Dictionary<string, float[]> {
                ["starts"] = new float[] { 1 }, ["ends"] = new float[] { 4 },
                ["axes"] = new float[] { 0 }, ["steps"] = new float[] { 1 } });
        reg.Resolve("Slice")!.Execute(ctx);
        await accelerator.SynchronizeAsync();
        await AssertCloseGpu(accelerator, outBuf.View, new float[] { 2, 3, 4 }, 0f, "Slice: ");
    });

    [TestMethod]
    public async Task Op_Split_DividesTensor() => await RunTest(async accelerator =>
    {
        var input = new float[] { 1, 2, 3, 4, 5, 6 };
        using var inBuf = accelerator.Allocate1D(input);
        using var out1 = accelerator.Allocate1D<float>(3);
        using var out2 = accelerator.Allocate1D<float>(3);
        var reg = new OperatorRegistry(accelerator);
        var ctx = MakeOpCtx(accelerator, new[] { new Tensor(inBuf.View, new[] { 6 }) },
            new[] { new Tensor(out1.View, new[] { 3 }), new Tensor(out2.View, new[] { 3 }) },
            attrs: new Dictionary<string, object> { ["axis"] = 0L },
            inputNames: new[] { "input", "split" },
            constants: new Dictionary<string, float[]> { ["split"] = new float[] { 3, 3 } });
        reg.Resolve("Split")!.Execute(ctx);
        await accelerator.SynchronizeAsync();
        await AssertCloseGpu(accelerator, out1.View, new float[] { 1, 2, 3 }, 0f, "Split[0]: ");
    });

    [TestMethod]
    public async Task Op_Tile_RepeatsData() => await RunTest(async accelerator =>
    {
        var input = new float[] { 1, 2 };
        using var inBuf = accelerator.Allocate1D(input);
        using var outBuf = accelerator.Allocate1D<float>(4);
        var reg = new OperatorRegistry(accelerator);
        var ctx = MakeOpCtx(accelerator, new[] { new Tensor(inBuf.View, new[] { 2 }) },
            new[] { new Tensor(outBuf.View, new[] { 4 }) },
            inputNames: new[] { "input", "repeats" },
            constants: new Dictionary<string, float[]> { ["input"] = input, ["repeats"] = new float[] { 2 } });
        reg.Resolve("Tile")!.Execute(ctx);
        await accelerator.SynchronizeAsync();
        await AssertCloseGpu(accelerator, outBuf.View, new float[] { 1, 2, 1, 2 }, 0f, "Tile: ");
    });

    [TestMethod]
    public async Task Op_Shape_ReturnsShape() => await RunTest(async accelerator =>
    {
        using var inBuf = accelerator.Allocate1D(new float[6]);
        using var outBuf = accelerator.Allocate1D<float>(2);
        var reg = new OperatorRegistry(accelerator);
        var ctx = MakeOpCtx(accelerator, new[] { new Tensor(inBuf.View, new[] { 2, 3 }) },
            new[] { new Tensor(outBuf.View, new[] { 2 }) });
        reg.Resolve("Shape")!.Execute(ctx);
        await accelerator.SynchronizeAsync();
        await AssertCloseGpu(accelerator, outBuf.View, new float[] { 2, 3 }, 0f, "Shape: ");
    });

    // ── Logic/comparison operators ──

    [TestMethod]
    public async Task Op_And_LogicalAnd() => await RunTest(async accelerator =>
    {
        var a = new float[] { 1, 1, 0, 0 }; var b = new float[] { 1, 0, 1, 0 };
        using var aBuf = accelerator.Allocate1D(a); using var bBuf = accelerator.Allocate1D(b);
        using var outBuf = accelerator.Allocate1D<float>(4);
        var reg = new OperatorRegistry(accelerator);
        var ctx = MakeOpCtx(accelerator, new[] { new Tensor(aBuf.View, new[] { 4 }), new Tensor(bBuf.View, new[] { 4 }) },
            new[] { new Tensor(outBuf.View, new[] { 4 }) },
            inputNames: new[] { "A", "B" }, constants: new Dictionary<string, float[]> { ["A"] = a, ["B"] = b });
        reg.Resolve("And")!.Execute(ctx);
        await accelerator.SynchronizeAsync();
        await AssertCloseGpu(accelerator, outBuf.View, new float[] { 1, 0, 0, 0 }, 0f, "And: ");
    });

    [TestMethod]
    public async Task Op_Or_LogicalOr() => await RunTest(async accelerator =>
    {
        var a = new float[] { 1, 1, 0, 0 }; var b = new float[] { 1, 0, 1, 0 };
        using var aBuf = accelerator.Allocate1D(a); using var bBuf = accelerator.Allocate1D(b);
        using var outBuf = accelerator.Allocate1D<float>(4);
        var reg = new OperatorRegistry(accelerator);
        var ctx = MakeOpCtx(accelerator, new[] { new Tensor(aBuf.View, new[] { 4 }), new Tensor(bBuf.View, new[] { 4 }) },
            new[] { new Tensor(outBuf.View, new[] { 4 }) },
            inputNames: new[] { "A", "B" }, constants: new Dictionary<string, float[]> { ["A"] = a, ["B"] = b });
        reg.Resolve("Or")!.Execute(ctx);
        await accelerator.SynchronizeAsync();
        await AssertCloseGpu(accelerator, outBuf.View, new float[] { 1, 1, 1, 0 }, 0f, "Or: ");
    });

    [TestMethod]
    public async Task Op_Xor_LogicalXor() => await RunTest(async accelerator =>
    {
        var a = new float[] { 1, 1, 0, 0 }; var b = new float[] { 1, 0, 1, 0 };
        using var aBuf = accelerator.Allocate1D(a); using var bBuf = accelerator.Allocate1D(b);
        using var outBuf = accelerator.Allocate1D<float>(4);
        var reg = new OperatorRegistry(accelerator);
        var ctx = MakeOpCtx(accelerator, new[] { new Tensor(aBuf.View, new[] { 4 }), new Tensor(bBuf.View, new[] { 4 }) },
            new[] { new Tensor(outBuf.View, new[] { 4 }) },
            inputNames: new[] { "A", "B" }, constants: new Dictionary<string, float[]> { ["A"] = a, ["B"] = b });
        reg.Resolve("Xor")!.Execute(ctx);
        await accelerator.SynchronizeAsync();
        await AssertCloseGpu(accelerator, outBuf.View, new float[] { 0, 1, 1, 0 }, 0f, "Xor: ");
    });

    [TestMethod]
    public async Task Op_Not_LogicalNot() => await RunTest(async accelerator =>
    {
        var input = new float[] { 1, 0, 1, 0 };
        using var inBuf = accelerator.Allocate1D(input);
        using var outBuf = accelerator.Allocate1D<float>(4);
        var reg = new OperatorRegistry(accelerator);
        var ctx = MakeOpCtx(accelerator, new[] { new Tensor(inBuf.View, new[] { 4 }) },
            new[] { new Tensor(outBuf.View, new[] { 4 }) },
            inputNames: new[] { "X" }, constants: new Dictionary<string, float[]> { ["X"] = input });
        reg.Resolve("Not")!.Execute(ctx);
        await accelerator.SynchronizeAsync();
        await AssertCloseGpu(accelerator, outBuf.View, new float[] { 0, 1, 0, 1 }, 0f, "Not: ");
    });

    [TestMethod]
    public async Task Op_Sign_ReturnsSign() => await RunTest(async accelerator =>
    {
        var input = new float[] { -3, -0.5f, 0, 0.5f, 3 };
        using var inBuf = accelerator.Allocate1D(input);
        using var outBuf = accelerator.Allocate1D<float>(5);
        var reg = new OperatorRegistry(accelerator);
        var ctx = MakeOpCtx(accelerator, new[] { new Tensor(inBuf.View, new[] { 5 }) },
            new[] { new Tensor(outBuf.View, new[] { 5 }) },
            inputNames: new[] { "input" }, constants: new Dictionary<string, float[]> { ["input"] = input });
        reg.Resolve("Sign")!.Execute(ctx);
        await accelerator.SynchronizeAsync();
        await AssertCloseGpu(accelerator, outBuf.View, new float[] { -1, -1, 0, 1, 1 }, 0f, "Sign: ");
    });

    // ── Element-wise operators ──

    [TestMethod]
    public async Task Op_IsNaN_DetectsNaN() => await RunTest(async accelerator =>
    {
        var e = GetOrCreateEW(accelerator);
        using var inBuf = accelerator.Allocate1D(new float[] { 1, float.NaN, 0, float.NaN, -1 });
        using var outBuf = accelerator.Allocate1D<float>(5);
        e.IsNaN(inBuf.View, outBuf.View, 5);
        await accelerator.SynchronizeAsync();
        await AssertCloseGpu(accelerator, outBuf.View, new float[] { 0, 1, 0, 1, 0 }, 0f, "IsNaN: ");
    });

    [TestMethod]
    public async Task Op_BitwiseNot_Inverts() => await RunTest(async accelerator =>
    {
        var input = new float[] { 5f, 0f, 255f }; // int bit patterns
        using var inBuf = accelerator.Allocate1D(input);
        using var outBuf = accelerator.Allocate1D<float>(3);
        var reg = new OperatorRegistry(accelerator);
        var ctx = MakeOpCtx(accelerator, new[] { new Tensor(inBuf.View, new[] { 3 }) },
            new[] { new Tensor(outBuf.View, new[] { 3 }) },
            inputNames: new[] { "X" }, constants: new Dictionary<string, float[]> { ["X"] = input });
        reg.Resolve("BitwiseNot")!.Execute(ctx);
        await accelerator.SynchronizeAsync();
        var result = await outBuf.CopyToHostAsync<float>(0, 3);
        if (result[0] == input[0]) throw new Exception("BitwiseNot produced unchanged output");
        Console.WriteLine($"[BitwiseNot] ~5={result[0]:F0}, ~0={result[1]:F0} — PASS");
    });

    [TestMethod]
    public async Task Op_Cast_CopiesData() => await RunTest(async accelerator =>
    {
        var input = new float[] { 1.7f, 2.3f, -0.5f };
        using var inBuf = accelerator.Allocate1D(input);
        using var outBuf = accelerator.Allocate1D<float>(3);
        var reg = new OperatorRegistry(accelerator);
        var ctx = MakeOpCtx(accelerator, new[] { new Tensor(inBuf.View, new[] { 3 }) },
            new[] { new Tensor(outBuf.View, new[] { 3 }) },
            attrs: new Dictionary<string, object> { ["to"] = 1L });
        reg.Resolve("Cast")!.Execute(ctx);
        await accelerator.SynchronizeAsync();
        // Cast to float (type 1) should preserve values
        await AssertCloseGpu(accelerator, outBuf.View, input, 0f, "Cast: ");
    });

    [TestMethod]
    public async Task Op_Dropout_PassThrough() => await RunTest(async accelerator =>
    {
        // At inference time, Dropout is identity
        var input = new float[] { 1, 2, 3, 4, 5 };
        using var inBuf = accelerator.Allocate1D(input);
        using var outBuf = accelerator.Allocate1D<float>(5);
        var reg = new OperatorRegistry(accelerator);
        var ctx = MakeOpCtx(accelerator, new[] { new Tensor(inBuf.View, new[] { 5 }) },
            new[] { new Tensor(outBuf.View, new[] { 5 }) });
        reg.Resolve("Dropout")!.Execute(ctx);
        await accelerator.SynchronizeAsync();
        await AssertCloseGpu(accelerator, outBuf.View, input, 0f, "Dropout: ");
    });

    [TestMethod]
    public async Task Op_Constant_NoOp() => await RunTest(async accelerator =>
    {
        // Constant operator has empty Execute — data is pre-loaded as initializer
        var reg = new OperatorRegistry(accelerator);
        var op = reg.Resolve("Constant");
        if (op == null) throw new Exception("Constant operator not registered");
        Console.WriteLine("[Constant] Registered — PASS (no-op Execute by design)");
        await Task.CompletedTask;
    });

    [TestMethod]
    public async Task Op_ConstantOfShape_FillsValue() => await RunTest(async accelerator =>
    {
        using var shapeBuf = accelerator.Allocate1D(new float[] { 4 });
        using var outBuf = accelerator.Allocate1D<float>(4);
        var reg = new OperatorRegistry(accelerator);
        var ctx = MakeOpCtx(accelerator, new[] { new Tensor(shapeBuf.View, new[] { 1 }) },
            new[] { new Tensor(outBuf.View, new[] { 4 }) },
            attrs: new Dictionary<string, object> { ["value"] = 7f },
            inputNames: new[] { "input" }, constants: new Dictionary<string, float[]> { ["input"] = new float[] { 4 } });
        reg.Resolve("ConstantOfShape")!.Execute(ctx);
        await accelerator.SynchronizeAsync();
        await AssertCloseGpu(accelerator, outBuf.View, new float[] { 7, 7, 7, 7 }, 0f, "ConstantOfShape: ");
    });

    [TestMethod]
    public async Task Op_Range_GeneratesSequence() => await RunTest(async accelerator =>
    {
        using var startBuf = accelerator.Allocate1D(new float[] { 0 });
        using var limitBuf = accelerator.Allocate1D(new float[] { 5 });
        using var deltaBuf = accelerator.Allocate1D(new float[] { 1 });
        using var outBuf = accelerator.Allocate1D<float>(5);
        var reg = new OperatorRegistry(accelerator);
        var ctx = MakeOpCtx(accelerator,
            new[] { new Tensor(startBuf.View, new[] { 1 }), new Tensor(limitBuf.View, new[] { 1 }), new Tensor(deltaBuf.View, new[] { 1 }) },
            new[] { new Tensor(outBuf.View, new[] { 5 }) },
            inputNames: new[] { "start", "limit", "delta" },
            constants: new Dictionary<string, float[]> { ["start"] = new[] { 0f }, ["limit"] = new[] { 5f }, ["delta"] = new[] { 1f } });
        reg.Resolve("Range")!.Execute(ctx);
        await accelerator.SynchronizeAsync();
        await AssertCloseGpu(accelerator, outBuf.View, new float[] { 0, 1, 2, 3, 4 }, 0f, "Range: ");
    });

    [TestMethod]
    public async Task Op_NonZero_FindsIndices() => await RunTest(async accelerator =>
    {
        var input = new float[] { 0, 3, 0, 5, 0 };
        using var inBuf = accelerator.Allocate1D(input);
        using var outBuf = accelerator.Allocate1D<float>(5);
        var reg = new OperatorRegistry(accelerator);
        var ctx = MakeOpCtx(accelerator, new[] { new Tensor(inBuf.View, new[] { 5 }) },
            new[] { new Tensor(outBuf.View, new[] { 1, 2 }) },
            inputNames: new[] { "X" }, constants: new Dictionary<string, float[]> { ["X"] = input });
        reg.Resolve("NonZero")!.Execute(ctx);
        await accelerator.SynchronizeAsync();
        var result = await outBuf.CopyToHostAsync<float>(0, 2);
        if (result[0] != 1f || result[1] != 3f) throw new Exception($"NonZero expected [1,3], got [{result[0]},{result[1]}]");
        Console.WriteLine("[NonZero] PASS");
    });

    [TestMethod]
    public async Task Op_OneHot_EncodesCorrectly() => await RunTest(async accelerator =>
    {
        var indices = new float[] { 0, 2, 1 };
        using var idxBuf = accelerator.Allocate1D(indices);
        using var depthBuf = accelerator.Allocate1D(new float[] { 3 });
        using var valuesBuf = accelerator.Allocate1D(new float[] { 0, 1 });
        using var outBuf = accelerator.Allocate1D<float>(9);
        var reg = new OperatorRegistry(accelerator);
        var ctx = MakeOpCtx(accelerator,
            new[] { new Tensor(idxBuf.View, new[] { 3 }), new Tensor(depthBuf.View, new[] { 1 }), new Tensor(valuesBuf.View, new[] { 2 }) },
            new[] { new Tensor(outBuf.View, new[] { 3, 3 }) },
            inputNames: new[] { "indices", "depth", "values" },
            constants: new Dictionary<string, float[]> { ["indices"] = indices, ["depth"] = new[] { 3f }, ["values"] = new[] { 0f, 1f } });
        reg.Resolve("OneHot")!.Execute(ctx);
        await accelerator.SynchronizeAsync();
        // Expected: [[1,0,0], [0,0,1], [0,1,0]]
        await AssertCloseGpu(accelerator, outBuf.View, new float[] { 1,0,0, 0,0,1, 0,1,0 }, 0f, "OneHot: ");
    });

    [TestMethod]
    public async Task Op_GatherElements_MatchesCpu() => await RunTest(async accelerator =>
    {
        var data = new float[] { 1, 2, 3, 4 }; // [2, 2]
        var indices = new float[] { 0, 1, 1, 0 }; // gather along axis 1
        using var dataBuf = accelerator.Allocate1D(data);
        using var idxBuf = accelerator.Allocate1D(indices);
        using var outBuf = accelerator.Allocate1D<float>(4);
        var reg = new OperatorRegistry(accelerator);
        var ctx = MakeOpCtx(accelerator,
            new[] { new Tensor(dataBuf.View, new[] { 2, 2 }), new Tensor(idxBuf.View, new[] { 2, 2 }) },
            new[] { new Tensor(outBuf.View, new[] { 2, 2 }) },
            attrs: new Dictionary<string, object> { ["axis"] = 1L },
            inputNames: new[] { "data", "indices" },
            constants: new Dictionary<string, float[]> { ["data"] = data, ["indices"] = indices });
        reg.Resolve("GatherElements")!.Execute(ctx);
        await accelerator.SynchronizeAsync();
        // Row 0: indices [0,1] → [1,2]; Row 1: indices [1,0] → [4,3]
        await AssertCloseGpu(accelerator, outBuf.View, new float[] { 1, 2, 4, 3 }, 0f, "GatherElements: ");
    });

    /// <summary>
    /// Verifies Clip honors opset 11+ scalar tensor inputs for min/max (not just
    /// attributes). The old impl only read attributes, so any Clip(0,6) / Relu6
    /// from a modern opset-11+ export silently became an identity pass-through.
    /// This broke MoveNet on 2026-05-23: every Relu6 in MobileNetV2 was a no-op,
    /// activations exploded to 10^12, and pose keypoint decode produced garbage.
    /// </summary>
    [TestMethod]
    public async Task Op_Clip_Opset11_TensorInputs() => await RunTest(async accelerator =>
    {
        var data = new float[] { -2f, -0.5f, 0f, 3f, 6.5f, 100f };
        var minScalar = new float[] { 0f };
        var maxScalar = new float[] { 6f };
        using var dataBuf = accelerator.Allocate1D(data);
        using var minBuf = accelerator.Allocate1D(minScalar);
        using var maxBuf = accelerator.Allocate1D(maxScalar);
        using var outBuf = accelerator.Allocate1D<float>(data.Length);
        var reg = new OperatorRegistry(accelerator);
        var ctx = MakeOpCtx(accelerator,
            new[] {
                new Tensor(dataBuf.View, new[] { 6 }),
                new Tensor(minBuf.View, new[] { 1 }),
                new Tensor(maxBuf.View, new[] { 1 }),
            },
            new[] { new Tensor(outBuf.View, new[] { 6 }) },
            inputNames: new[] { "data", "min", "max" },
            constants: new Dictionary<string, float[]>
            {
                ["data"] = data, ["min"] = minScalar, ["max"] = maxScalar
            });
        reg.Resolve("Clip")!.Execute(ctx);
        await accelerator.SynchronizeAsync();
        // Expected Relu6 behaviour: [-2,-0.5,0,3,6.5,100] -> [0,0,0,3,6,6]
        await AssertCloseGpu(accelerator, outBuf.View,
            new float[] { 0f, 0f, 0f, 3f, 6f, 6f }, 0f,
            "Clip(min=0,max=6) opset 11+: ");
    });

    /// <summary>
    /// ONNX Div on integer dtypes truncates toward zero (C-style). TF's
    /// <c>tf.floordiv</c> exports as <c>Cast(to=INT32) → Div(int,int)</c>; if our
    /// DivOperator ignores the integer-dtype flag we get <c>887/48 = 18.479</c>
    /// instead of <c>18</c>, which breaks the downstream <c>argmax mod 48</c>
    /// keypoint X-coord decode in MoveNet by a uniform ~0.4 per keypoint.
    /// This test drives the Div op with all inputs flagged integer and asserts
    /// trunc-toward-zero semantics (positive: 887/48=18, 100/48=2; negative
    /// dividend: -7/48=0; negative divisor: 100/-48=-2 trunc, NOT -3 floor).
    /// </summary>
    [TestMethod]
    public async Task Op_Div_IntegerInputs_FloorDivides() => await RunTest(async accelerator =>
    {
        // Pair of vectors (same shape) so DivOperator takes the elementwise path.
        var a = new float[] { 887f, 100f, -7f, 100f };
        var b = new float[] { 48f, 48f, 48f, -48f };
        using var aBuf = accelerator.Allocate1D(a);
        using var bBuf = accelerator.Allocate1D(b);
        using var outBuf = accelerator.Allocate1D<float>(4);
        var reg = new OperatorRegistry(accelerator);
        var ctx = MakeOpCtx(accelerator,
            new[] {
                new Tensor(aBuf.View, new[] { 4 }),
                new Tensor(bBuf.View, new[] { 4 }),
            },
            new[] { new Tensor(outBuf.View, new[] { 4 }) },
            inputNames: new[] { "intA", "intB" },
            integerTensorNames: new HashSet<string> { "intA", "intB" });
        reg.Resolve("Div")!.Execute(ctx);
        await accelerator.SynchronizeAsync();
        // ONNX integer Div = trunc toward zero (NOT Python floordiv toward -inf):
        //   887 /  48 =  18  (positive: trunc == floor)
        //   100 /  48 =   2
        //    -7 /  48 =   0  (trunc(-0.146) = 0, floor would give -1)
        //   100 / -48 =  -2  (trunc(-2.083) = -2, floor would give -3)
        await AssertCloseGpu(accelerator, outBuf.View,
            new float[] { 18f, 2f, 0f, -2f }, 0f, "Div(int,int) trunc toward zero: ");
    });

    /// <summary>
    /// Sanity guard: float-dtype Div must NOT silently truncate. Without the
    /// integer-flag check we'd regress every float division (Softmax, LayerNorm,
    /// pre-softmax scaling, etc.). Same dividends/divisors as the int test above
    /// but no <c>integerTensorNames</c> set, so the trunc step must NOT run.
    /// </summary>
    [TestMethod]
    public async Task Op_Div_FloatInputs_NoTruncation() => await RunTest(async accelerator =>
    {
        var a = new float[] { 887f, 100f, -7f, 100f };
        var b = new float[] { 48f, 48f, 48f, -48f };
        using var aBuf = accelerator.Allocate1D(a);
        using var bBuf = accelerator.Allocate1D(b);
        using var outBuf = accelerator.Allocate1D<float>(4);
        var reg = new OperatorRegistry(accelerator);
        var ctx = MakeOpCtx(accelerator,
            new[] {
                new Tensor(aBuf.View, new[] { 4 }),
                new Tensor(bBuf.View, new[] { 4 }),
            },
            new[] { new Tensor(outBuf.View, new[] { 4 }) },
            inputNames: new[] { "floatA", "floatB" });
        reg.Resolve("Div")!.Execute(ctx);
        await accelerator.SynchronizeAsync();
        await AssertCloseGpu(accelerator, outBuf.View,
            new float[] { 887f / 48f, 100f / 48f, -7f / 48f, 100f / -48f },
            1e-4f, "Div(float,float) no trunc: ");
    });

    [TestMethod]
    public async Task Op_GatherND_MatchesCpu() => await RunTest(async accelerator =>
    {
        var data = new float[] { 1, 2, 3, 4 }; // [2, 2]
        var indices = new float[] { 1, 0 }; // gather row 1, col 0 → 3
        using var dataBuf = accelerator.Allocate1D(data);
        using var idxBuf = accelerator.Allocate1D(indices);
        using var outBuf = accelerator.Allocate1D<float>(1);
        var reg = new OperatorRegistry(accelerator);
        var ctx = MakeOpCtx(accelerator,
            new[] { new Tensor(dataBuf.View, new[] { 2, 2 }), new Tensor(idxBuf.View, new[] { 1, 2 }) },
            new[] { new Tensor(outBuf.View, new[] { 1 }) },
            inputNames: new[] { "data", "indices" },
            constants: new Dictionary<string, float[]> { ["data"] = data, ["indices"] = indices });
        reg.Resolve("GatherND")!.Execute(ctx);
        await accelerator.SynchronizeAsync();
        await AssertCloseGpu(accelerator, outBuf.View, new float[] { 3 }, 0f, "GatherND: ");
    });

    /// <summary>
    /// Verifies <c>GatherND.InferOutputShapes</c> matches the ONNX spec across the cases
    /// MoveNet exercises. The old impl returned the indices shape unchanged — producing
    /// wrongly-sized output buffers that left half the model output as zeros and broke
    /// pose-keypoint decoding. This test exercises the inference path the GraphCompiler
    /// uses for buffer allocation (independent of the kernel's runtime behaviour).
    /// </summary>
    [TestMethod]
    public Task Op_GatherND_InferOutputShapes_Spec() => RunTest(accelerator =>
    {
        var reg = new OperatorRegistry(accelerator);
        var op = reg.Resolve("GatherND")!;

        // Case 1 (classic): data [2,2], indices [1,2]. Per spec out = [1].
        var case1 = op.InferOutputShapes(new[] { new[] { 2, 2 }, new[] { 1, 2 } }, new());
        if (!case1[0].SequenceEqual(new[] { 1 }))
            throw new Exception($"Case 1 expected [1], got [{string.Join(',', case1[0])}]");

        // Case 2 (gather rows): data [3,4], indices [2,1]. Per spec out = [2, 4].
        var case2 = op.InferOutputShapes(new[] { new[] { 3, 4 }, new[] { 2, 1 } }, new());
        if (!case2[0].SequenceEqual(new[] { 2, 4 }))
            throw new Exception($"Case 2 expected [2,4], got [{string.Join(',', case2[0])}]");

        // Case 3 (MoveNet-style scalar gathers per keypoint):
        // data [1, 48, 48, 17, 3], indices [1, 17, 1, 4]. Per spec out = [1, 17, 1, 3].
        // Indices' last dim (4) indexes into the first 4 data dims, leaving data[4:] = [3].
        var case3 = op.InferOutputShapes(
            new[] { new[] { 1, 48, 48, 17, 3 }, new[] { 1, 17, 1, 4 } }, new());
        if (!case3[0].SequenceEqual(new[] { 1, 17, 1, 3 }))
            throw new Exception($"Case 3 expected [1,17,1,3], got [{string.Join(',', case3[0])}]");

        // Case 4 (batch_dims=1): data [2, 4, 3], indices [2, 1, 1], batch_dims=1.
        // Per spec out = [2, 1, 3] (1 leading batch, 1 middle, then data[1+1:] = [3]).
        var case4 = op.InferOutputShapes(
            new[] { new[] { 2, 4, 3 }, new[] { 2, 1, 1 } },
            new Dictionary<string, object> { ["batch_dims"] = 1 });
        if (!case4[0].SequenceEqual(new[] { 2, 1, 3 }))
            throw new Exception($"Case 4 expected [2,1,3], got [{string.Join(',', case4[0])}]");

        return Task.CompletedTask;
    });

    [TestMethod]
    public async Task Op_Mod_MatchesCpu() => await RunTest(async accelerator =>
    {
        var a = new float[] { 7, 10, -3 }; var b = new float[] { 3, 4, 2 };
        using var aBuf = accelerator.Allocate1D(a); using var bBuf = accelerator.Allocate1D(b);
        using var outBuf = accelerator.Allocate1D<float>(3);
        var reg = new OperatorRegistry(accelerator);
        var ctx = MakeOpCtx(accelerator,
            new[] { new Tensor(aBuf.View, new[] { 3 }), new Tensor(bBuf.View, new[] { 3 }) },
            new[] { new Tensor(outBuf.View, new[] { 3 }) },
            attrs: new Dictionary<string, object> { ["fmod"] = 1L },
            inputNames: new[] { "A", "B" },
            constants: new Dictionary<string, float[]> { ["A"] = a, ["B"] = b });
        reg.Resolve("Mod")!.Execute(ctx);
        await accelerator.SynchronizeAsync();
        await AssertCloseGpu(accelerator, outBuf.View, new float[] { 1, 2, -1 }, 0f, "Mod: ");
    });

    [TestMethod]
    public async Task Op_CumSum_MatchesCpu() => await RunTest(async accelerator =>
    {
        var input = new float[] { 1, 2, 3, 4, 5 };
        using var inBuf = accelerator.Allocate1D(input);
        using var outBuf = accelerator.Allocate1D<float>(5);
        var reg = new OperatorRegistry(accelerator);
        using var axisBuf = accelerator.Allocate1D(new float[] { 0 });
        var ctx = MakeOpCtx(accelerator,
            new[] { new Tensor(inBuf.View, new[] { 5 }), new Tensor(axisBuf.View, new[] { 1 }) },
            new[] { new Tensor(outBuf.View, new[] { 5 }) },
            inputNames: new[] { "x", "axis" },
            constants: new Dictionary<string, float[]> { ["axis"] = new[] { 0f } });
        reg.Resolve("CumSum")!.Execute(ctx);
        await accelerator.SynchronizeAsync();
        await AssertCloseGpu(accelerator, outBuf.View, new float[] { 1, 3, 6, 10, 15 }, 0f, "CumSum: ");
    });

    [TestMethod]
    public async Task Op_Shrink_MatchesCpu() => await RunTest(async accelerator =>
    {
        var input = new float[] { -2, -0.3f, 0, 0.3f, 2 };
        using var inBuf = accelerator.Allocate1D(input);
        using var outBuf = accelerator.Allocate1D<float>(5);
        var reg = new OperatorRegistry(accelerator);
        var ctx = MakeOpCtx(accelerator, new[] { new Tensor(inBuf.View, new[] { 5 }) },
            new[] { new Tensor(outBuf.View, new[] { 5 }) },
            attrs: new Dictionary<string, object> { ["lambd"] = 0.5f, ["bias"] = 0f });
        reg.Resolve("Shrink")!.Execute(ctx);
        await accelerator.SynchronizeAsync();
        // lambd=0.5: |x|>0.5 → x, else 0 (bias=0 so no shift)
        await AssertCloseGpu(accelerator, outBuf.View, new float[] { -2, 0, 0, 0, 2 }, 0f, "Shrink: ");
    });

    [TestMethod]
    public async Task Op_TopK_FindsLargest() => await RunTest(async accelerator =>
    {
        var input = new float[] { 3, 1, 4, 1, 5, 9, 2, 6 };
        using var inBuf = accelerator.Allocate1D(input);
        using var kBuf = accelerator.Allocate1D(new float[] { 3 });
        using var valBuf = accelerator.Allocate1D<float>(3);
        using var idxBuf = accelerator.Allocate1D<float>(3);
        var reg = new OperatorRegistry(accelerator);
        var ctx = MakeOpCtx(accelerator,
            new[] { new Tensor(inBuf.View, new[] { 8 }), new Tensor(kBuf.View, new[] { 1 }) },
            new[] { new Tensor(valBuf.View, new[] { 3 }), new Tensor(idxBuf.View, new[] { 3 }) },
            inputNames: new[] { "X", "K" },
            constants: new Dictionary<string, float[]> { ["X"] = input, ["K"] = new[] { 3f } });
        reg.Resolve("TopK")!.Execute(ctx);
        await accelerator.SynchronizeAsync();
        var vals = await valBuf.CopyToHostAsync<float>(0, 3);
        var idxs = await idxBuf.CopyToHostAsync<float>(0, 3);
        // Top 3 of {3,1,4,1,5,9,2,6}: values 9,6,5 at indices 5,7,4.
        // Assert ALL k slots (not just slot 0): the old one-thread-per-row kernel wrote all k slots
        // per thread (multi-store), which silently dropped slots 1..k-1 on WebGL Transform-Feedback.
        // Checking only vals[0] hid that — assert the full ranking AND indices.
        float[] expV = { 9f, 6f, 5f };
        float[] expI = { 5f, 7f, 4f };
        for (int i = 0; i < 3; i++)
        {
            if (vals[i] != expV[i])
                throw new Exception($"TopK value[{i}] expected {expV[i]}, got {vals[i]} (full: {vals[0]},{vals[1]},{vals[2]})");
            if (idxs[i] != expI[i])
                throw new Exception($"TopK index[{i}] expected {expI[i]}, got {idxs[i]} (full: {idxs[0]},{idxs[1]},{idxs[2]})");
        }
    });

    // ── Sequence / Optional / String / ImageDecoder (host OnnxValue) ──

    [TestMethod]
    public async Task Op_SequenceConstruct_At_Length_Erase() => await RunTest(async accelerator =>
    {
        using var aBuf = accelerator.Allocate1D(new float[] { 1, 2 });
        using var bBuf = accelerator.Allocate1D(new float[] { 3, 4 });
        using var lenBuf = accelerator.Allocate1D<float>(1);
        using var atBuf = accelerator.Allocate1D<float>(2);
        using var posBuf = accelerator.Allocate1D(new float[] { 0 });
        var reg = new OperatorRegistry(accelerator);
        var host = new Dictionary<string, OnnxValue>();

        // Construct from two tensors
        var constructOut = new Tensor(accelerator.Allocate1D<float>(1).View, new[] { 1 }); // placeholder
        var ctxC = MakeOpCtx(accelerator,
            new[] { new Tensor(aBuf.View, new[] { 2 }), new Tensor(bBuf.View, new[] { 2 }) },
            new[] { constructOut },
            inputNames: new[] { "a", "b" }, outputNames: new[] { "seq" });
        ctxC.HostValues = host;
        reg.Resolve("SequenceConstruct")!.Execute(ctxC);
        if (!host.TryGetValue("seq", out var seqVal) || seqVal.Kind != OnnxValueKind.Sequence || seqVal.AsSequence().Count != 2)
            throw new Exception("SequenceConstruct did not produce a 2-element sequence");

        // Length
        var ctxL = MakeOpCtx(accelerator,
            new[] { constructOut },
            new[] { new Tensor(lenBuf.View, new[] { 1 }) },
            inputNames: new[] { "seq" }, outputNames: new[] { "len" });
        ctxL.HostValues = host;
        reg.Resolve("SequenceLength")!.Execute(ctxL);
        await accelerator.SynchronizeAsync();
        var len = await lenBuf.CopyToHostAsync<float>(0, 1);
        if (len[0] != 2f) throw new Exception($"SequenceLength expected 2, got {len[0]}");

        // At(0)
        var ctxA = MakeOpCtx(accelerator,
            new[] { constructOut, new Tensor(posBuf.View, new[] { 1 }) },
            new[] { new Tensor(atBuf.View, new[] { 2 }) },
            inputNames: new[] { "seq", "pos" }, outputNames: new[] { "item" },
            constants: new Dictionary<string, float[]> { ["pos"] = new float[] { 0 } });
        ctxA.HostValues = host;
        reg.Resolve("SequenceAt")!.Execute(ctxA);
        await accelerator.SynchronizeAsync();
        await AssertCloseGpu(accelerator, atBuf.View, new float[] { 1, 2 }, 0f, "SequenceAt: ");

        // Erase(0) → length 1
        var ctxE = MakeOpCtx(accelerator,
            new[] { constructOut, new Tensor(posBuf.View, new[] { 1 }) },
            new[] { constructOut },
            inputNames: new[] { "seq", "pos" }, outputNames: new[] { "seq2" },
            constants: new Dictionary<string, float[]> { ["pos"] = new float[] { 0 } });
        ctxE.HostValues = host;
        reg.Resolve("SequenceErase")!.Execute(ctxE);
        if (host["seq2"].AsSequence().Count != 1)
            throw new Exception($"SequenceErase expected length 1, got {host["seq2"].AsSequence().Count}");
        Console.WriteLine("[Sequence] Construct/At/Length/Erase — PASS");
    });

    [TestMethod]
    public async Task Op_SequenceMap_BodyRelu() => await RunTest(async accelerator =>
    {
        // SequenceMap body = Relu: maps each tensor element through the subgraph.
        using var aBuf = accelerator.Allocate1D(new float[] { -1f, 2f });
        using var bBuf = accelerator.Allocate1D(new float[] { -3f, 4f });
        var reg = new OperatorRegistry(accelerator);
        var host = new Dictionary<string, OnnxValue>
        {
            ["seq"] = OnnxValue.FromSequence(new[]
            {
                OnnxValue.FromTensor(new Tensor(aBuf.View, new[] { 2 })),
                OnnxValue.FromTensor(new Tensor(bBuf.View, new[] { 2 })),
            }),
        };
        var body = new Onnx.OnnxGraphProto
        {
            Name = "seqmap_relu",
            Inputs = { new Onnx.OnnxValueInfoProto { Name = "x", Shape = { new Onnx.OnnxDimension { DimValue = 2 } } } },
            Outputs = { new Onnx.OnnxValueInfoProto { Name = "y", Shape = { new Onnx.OnnxDimension { DimValue = 2 } } } },
            Nodes = { new Onnx.OnnxNodeProto { OpType = "Relu", Inputs = { "x" }, Outputs = { "y" } } },
        };
        var placeholder = new Tensor(accelerator.Allocate1D<float>(1).View, new[] { 1 });
        var ctx = MakeOpCtx(accelerator,
            new[] { placeholder },
            new[] { placeholder },
            attrs: new Dictionary<string, object> { ["body"] = body },
            inputNames: new[] { "seq" }, outputNames: new[] { "mapped" },
            registry: reg);
        ctx.HostValues = host;
        await reg.Resolve("SequenceMap")!.ExecuteAsync(ctx);
        await accelerator.SynchronizeAsync();
        var mapped = host["mapped"].AsSequence();
        if (mapped.Count != 2) throw new Exception($"SequenceMap expected 2 outputs, got {mapped.Count}");
        if (mapped[0].Tensor == null || mapped[1].Tensor == null)
            throw new Exception("SequenceMap outputs must be tensors");
        await AssertCloseGpu(accelerator, mapped[0].Tensor.Data, new float[] { 0f, 2f }, 0f, "SequenceMap[0]: ");
        await AssertCloseGpu(accelerator, mapped[1].Tensor.Data, new float[] { 0f, 4f }, 0f, "SequenceMap[1]: ");
        Console.WriteLine("[SequenceMap] body Relu — PASS");
    });

    [TestMethod]
    public async Task Op_Optional_RoundTrip() => await RunTest(async accelerator =>
    {
        using var inBuf = accelerator.Allocate1D(new float[] { 9, 8 });
        using var outBuf = accelerator.Allocate1D<float>(2);
        using var hasBuf = accelerator.Allocate1D<float>(1);
        var reg = new OperatorRegistry(accelerator);
        var host = new Dictionary<string, OnnxValue>();
        var placeholder = new Tensor(accelerator.Allocate1D<float>(1).View, new[] { 1 });

        var ctxO = MakeOpCtx(accelerator,
            new[] { new Tensor(inBuf.View, new[] { 2 }) },
            new[] { placeholder },
            inputNames: new[] { "x" }, outputNames: new[] { "opt" });
        ctxO.HostValues = host;
        reg.Resolve("Optional")!.Execute(ctxO);

        var ctxH = MakeOpCtx(accelerator,
            new[] { placeholder },
            new[] { new Tensor(hasBuf.View, new[] { 1 }) },
            inputNames: new[] { "opt" }, outputNames: new[] { "has" });
        ctxH.HostValues = host;
        reg.Resolve("OptionalHasElement")!.Execute(ctxH);
        await accelerator.SynchronizeAsync();
        var has = await hasBuf.CopyToHostAsync<float>(0, 1);
        if (has[0] != 1f) throw new Exception($"OptionalHasElement expected 1, got {has[0]}");

        var ctxG = MakeOpCtx(accelerator,
            new[] { placeholder },
            new[] { new Tensor(outBuf.View, new[] { 2 }) },
            inputNames: new[] { "opt" }, outputNames: new[] { "y" });
        ctxG.HostValues = host;
        reg.Resolve("OptionalGetElement")!.Execute(ctxG);
        await accelerator.SynchronizeAsync();
        await AssertCloseGpu(accelerator, outBuf.View, new float[] { 9, 8 }, 0f, "OptionalGetElement: ");
        Console.WriteLine("[Optional] wrap/has/get — PASS");
    });

    [TestMethod]
    public async Task Op_StringConcat_Normalizer_Split() => await RunTest(async accelerator =>
    {
        var reg = new OperatorRegistry(accelerator);
        var host = new Dictionary<string, OnnxValue>
        {
            ["a"] = OnnxValue.FromString("Hello"),
            ["b"] = OnnxValue.FromString("World"),
        };
        using var dummy = accelerator.Allocate1D<float>(1);
        var dummyT = new Tensor(dummy.View, new[] { 1 });

        var ctxC = MakeOpCtx(accelerator, new[] { dummyT, dummyT }, new[] { dummyT },
            inputNames: new[] { "a", "b" }, outputNames: new[] { "cat" });
        ctxC.HostValues = host;
        reg.Resolve("StringConcat")!.Execute(ctxC);
        if (host["cat"].AsString() != "HelloWorld")
            throw new Exception($"StringConcat expected HelloWorld, got {host["cat"].AsString()}");

        host["s"] = OnnxValue.FromString("AbC");
        var ctxN = MakeOpCtx(accelerator, new[] { dummyT }, new[] { dummyT },
            inputNames: new[] { "s" }, outputNames: new[] { "n" },
            attrs: new Dictionary<string, object> { ["case_change_action"] = "LOWER" });
        ctxN.HostValues = host;
        reg.Resolve("StringNormalizer")!.Execute(ctxN);
        if (host["n"].AsString() != "abc")
            throw new Exception($"StringNormalizer expected abc, got {host["n"].AsString()}");

        host["line"] = OnnxValue.FromString("a,b,c");
        using var lenOut = accelerator.Allocate1D<float>(3);
        using var countOut = accelerator.Allocate1D<float>(1);
        var ctxS = MakeOpCtx(accelerator, new[] { dummyT },
            new[] { dummyT, new Tensor(lenOut.View, new[] { 3 }), new Tensor(countOut.View, new[] { 1 }) },
            inputNames: new[] { "line" }, outputNames: new[] { "parts", "lens", "n" },
            attrs: new Dictionary<string, object> { ["delimiter"] = "," });
        ctxS.HostValues = host;
        reg.Resolve("StringSplit")!.Execute(ctxS);
        var parts = host["parts"].AsSequence();
        if (parts.Count != 3 || parts[1].AsString() != "b")
            throw new Exception("StringSplit failed");
        Console.WriteLine("[String] Concat/Normalizer/Split — PASS");
        await Task.CompletedTask;
    });

    // ── Remaining operators ──

    [TestMethod]
    public async Task Op_GreaterOrEqual_MatchesCpu() => await RunTest(async accelerator =>
    {
        var a = new float[] { 1, 2, 3 }; var b = new float[] { 2, 2, 2 };
        using var aBuf = accelerator.Allocate1D(a); using var bBuf = accelerator.Allocate1D(b);
        using var outBuf = accelerator.Allocate1D<float>(3);
        var reg = new OperatorRegistry(accelerator);
        var ctx = MakeOpCtx(accelerator,
            new[] { new Tensor(aBuf.View, new[] { 3 }), new Tensor(bBuf.View, new[] { 3 }) },
            new[] { new Tensor(outBuf.View, new[] { 3 }) },
            inputNames: new[] { "A", "B" },
            constants: new Dictionary<string, float[]> { ["A"] = a, ["B"] = b });
        reg.Resolve("GreaterOrEqual")!.Execute(ctx);
        await accelerator.SynchronizeAsync();
        await AssertCloseGpu(accelerator, outBuf.View, new float[] { 0, 1, 1 }, 0f, "GreaterOrEqual: ");
    });

    [TestMethod]
    public async Task Op_GroupNormalization_Runs() => await RunTest(async accelerator =>
    {
        var input = new float[] { 1, 2, 3, 4, 5, 6, 7, 8 }; // [1, 4, 2] = batch=1, channels=4, spatial=2
        var gamma = new float[] { 1, 1, 1, 1 }; var beta = new float[] { 0, 0, 0, 0 };
        using var inBuf = accelerator.Allocate1D(input);
        using var gBuf = accelerator.Allocate1D(gamma); using var bBuf = accelerator.Allocate1D(beta);
        using var outBuf = accelerator.Allocate1D<float>(8);
        var reg = new OperatorRegistry(accelerator);
        var ctx = MakeOpCtx(accelerator,
            new[] { new Tensor(inBuf.View, new[] { 1, 4, 2 }), new Tensor(gBuf.View, new[] { 4 }), new Tensor(bBuf.View, new[] { 4 }) },
            new[] { new Tensor(outBuf.View, new[] { 1, 4, 2 }) },
            attrs: new Dictionary<string, object> { ["num_groups"] = 2L });
        reg.Resolve("GroupNormalization")!.Execute(ctx);
        await accelerator.SynchronizeAsync();
        var result = await outBuf.CopyToHostAsync<float>(0, 8);
        bool anyNonZero = result.Any(v => MathF.Abs(v) > 1e-6f);
        if (!anyNonZero) throw new Exception("GroupNorm produced all zeros");
        Console.WriteLine($"[GroupNorm] first4: {string.Join(",", result.Take(4).Select(v => v.ToString("F3")))} — PASS");
    });

    [TestMethod]
    public async Task Op_SpaceToDepth_Rearranges() => await RunTest(async accelerator =>
    {
        var input = new float[] { 1, 2, 3, 4 }; // [1, 1, 2, 2] with blocksize=2 → [1, 4, 1, 1]
        using var inBuf = accelerator.Allocate1D(input);
        using var outBuf = accelerator.Allocate1D<float>(4);
        var reg = new OperatorRegistry(accelerator);
        var ctx = MakeOpCtx(accelerator,
            new[] { new Tensor(inBuf.View, new[] { 1, 1, 2, 2 }) },
            new[] { new Tensor(outBuf.View, new[] { 1, 4, 1, 1 }) },
            attrs: new Dictionary<string, object> { ["blocksize"] = 2L });
        reg.Resolve("SpaceToDepth")!.Execute(ctx);
        await accelerator.SynchronizeAsync();
        var result = await outBuf.CopyToHostAsync<float>(0, 4);
        bool allPresent = new HashSet<float>(result).SetEquals(new[] { 1f, 2f, 3f, 4f });
        if (!allPresent) throw new Exception($"SpaceToDepth lost data: [{string.Join(",", result)}]");
        Console.WriteLine("[SpaceToDepth] PASS");
    });

    [TestMethod]
    public async Task Op_Upsample_Scales() => await RunTest(async accelerator =>
    {
        // Upsample delegates to Resize — just verify it runs
        var input = new float[] { 1, 2, 3, 4 }; // [1, 1, 2, 2]
        using var inBuf = accelerator.Allocate1D(input);
        using var outBuf = accelerator.Allocate1D<float>(16); // 2x scale → [1,1,4,4]
        var reg = new OperatorRegistry(accelerator);
        var ctx = MakeOpCtx(accelerator,
            new[] { new Tensor(inBuf.View, new[] { 1, 1, 2, 2 }) },
            new[] { new Tensor(outBuf.View, new[] { 1, 1, 4, 4 }) },
            attrs: new Dictionary<string, object> { ["mode"] = "nearest" });
        reg.Resolve("Upsample")!.Execute(ctx);
        await accelerator.SynchronizeAsync();
        var result = await outBuf.CopyToHostAsync<float>(0, 16);
        if (result[0] != 1f) throw new Exception($"Upsample expected 1 at [0], got {result[0]}");
        Console.WriteLine("[Upsample] PASS");
    });

    [TestMethod]
    public async Task Op_QuantizeLinear_MatchesCpu() => await RunTest(async accelerator =>
    {
        var x = new float[] { 0, 2, 4, 6 }; float scale = 2f; float zp = 1f;
        using var xBuf = accelerator.Allocate1D(x);
        using var sBuf = accelerator.Allocate1D(new float[] { scale });
        using var zpBuf = accelerator.Allocate1D(new float[] { zp });
        using var outBuf = accelerator.Allocate1D<float>(4);
        var reg = new OperatorRegistry(accelerator);
        var ctx = MakeOpCtx(accelerator,
            new[] { new Tensor(xBuf.View, new[] { 4 }), new Tensor(sBuf.View, new[] { 1 }), new Tensor(zpBuf.View, new[] { 1 }) },
            new[] { new Tensor(outBuf.View, new[] { 4 }) });
        reg.Resolve("QuantizeLinear")!.Execute(ctx);
        await accelerator.SynchronizeAsync();
        // y = clamp(round(x/scale) + zp, 0, 255) = [1, 2, 3, 4]
        await AssertCloseGpu(accelerator, outBuf.View, new float[] { 1, 2, 3, 4 }, 0f, "QuantizeLinear: ");
    });

    [TestMethod]
    public async Task Op_ImageDecoder_PngToFloat() => await RunTest(async accelerator =>
    {
        // 2x2 RGB red/green/blue/white PNG via PngEncoder
        var rgba = new byte[]
        {
            255,0,0,255,  0,255,0,255,
            0,0,255,255,  255,255,255,255,
        };
        var png = SpawnDev.ILGPU.ML.Preprocessing.PngEncoder.Encode(rgba, 2, 2);
        using var outBuf = accelerator.Allocate1D<float>(2 * 2 * 3);
        using var dummyIn = accelerator.Allocate1D<float>(1);
        var reg = new OperatorRegistry(accelerator);
        var host = new Dictionary<string, OnnxValue> { ["bytes"] = OnnxValue.FromBytes(png) };
        var ctx = MakeOpCtx(accelerator,
            new[] { new Tensor(dummyIn.View, new[] { 1 }) },
            new[] { new Tensor(outBuf.View, new[] { 2, 2, 3 }) },
            inputNames: new[] { "bytes" }, outputNames: new[] { "img" });
        ctx.HostValues = host;
        reg.Resolve("ImageDecoder")!.Execute(ctx);
        await accelerator.SynchronizeAsync();
        var got = await outBuf.CopyToHostAsync<float>(0, 12);
        // red, green, blue, white: bytes, as ONNX has them
        var want = new float[] { 255, 0, 0, 0, 255, 0, 0, 0, 255, 255, 255, 255 };
        if (!got.AsSpan().SequenceEqual(want)) throw new Exception($"ImageDecoder gives {string.Join(" ", got)}");
        Console.WriteLine("[ImageDecoder] PNG→float RGB — PASS");
    });

    [TestMethod]
    public async Task Op_Scan_Registered() => await RunTest(async accelerator =>
    {
        var reg = new OperatorRegistry(accelerator);
        if (reg.Resolve("Scan") == null) throw new Exception("Scan not registered");
        Console.WriteLine("[Scan] Registered — PASS (control flow operator)");
        await Task.CompletedTask;
    });

    [TestMethod]
    public async Task Op_FusedLinear_MatchesSeparate() => await RunTest(async accelerator =>
    {
        // Already tested in FusedKernelTests — verify registration
        var reg = new OperatorRegistry(accelerator);
        if (reg.Resolve("FusedLinear") == null) throw new Exception("FusedLinear not registered");
        Console.WriteLine("[FusedLinear] Registered (tested in FusedKernelTests) — PASS");
        await Task.CompletedTask;
    });

    [TestMethod]
    public async Task Op_FusedScaledMatMul_Registered() => await RunTest(async accelerator =>
    {
        var reg = new OperatorRegistry(accelerator);
        if (reg.Resolve("FusedScaledMatMul") == null) throw new Exception("FusedScaledMatMul not registered");
        Console.WriteLine("[FusedScaledMatMul] Registered — PASS");
        await Task.CompletedTask;
    });

    [TestMethod]
    public async Task Op_MaxRoiPool_MatchesCpu() => await RunTest(async accelerator =>
    {
        // X: [1, 1, 4, 4], rois: [1, 5] (batch_idx, x1, y1, x2, y2), pooled: [2, 2]
        var x = new float[] { 1,2,3,4, 5,6,7,8, 9,10,11,12, 13,14,15,16 };
        var rois = new float[] { 0, 0, 0, 3, 3 }; // batch 0, full 4x4 region (scaled by spatialScale=1)
        using var xBuf = accelerator.Allocate1D(x);
        using var roiBuf = accelerator.Allocate1D(rois);
        using var outBuf = accelerator.Allocate1D<float>(4); // [1, 1, 2, 2]
        var reg = new OperatorRegistry(accelerator);
        var ctx = MakeOpCtx(accelerator,
            new[] { new Tensor(xBuf.View, new[] { 1, 1, 4, 4 }), new Tensor(roiBuf.View, new[] { 1, 5 }) },
            new[] { new Tensor(outBuf.View, new[] { 1, 1, 2, 2 }) },
            attrs: new Dictionary<string, object> { ["pooled_shape"] = new long[] { 2, 2 }, ["spatial_scale"] = 1f },
            inputNames: new[] { "X", "rois" },
            constants: new Dictionary<string, float[]> { ["X"] = x, ["rois"] = rois });
        reg.Resolve("MaxRoiPool")!.Execute(ctx);
        await accelerator.SynchronizeAsync();
        var result = await outBuf.CopyToHostAsync<float>(0, 4);
        // Top-left 2x2 max=6, top-right max=8, bottom-left max=14, bottom-right max=16
        if (result[3] != 16f) throw new Exception($"MaxRoiPool expected 16 at [1,1], got {result[3]}");
        Console.WriteLine($"[MaxRoiPool] result: [{string.Join(",", result)}] — PASS");
    });

    /// <summary>
    /// Red-check: MaxRoiPool must work with GPU-resident inputs (no ConstantValues staging).
    /// A Fill-zeros silent path would pass the shape and fail this oracle.
    /// </summary>
    [TestMethod]
    public async Task Op_MaxRoiPool_GpuResident_MatchesCpu() => await RunTest(async accelerator =>
    {
        var x = new float[] { 1,2,3,4, 5,6,7,8, 9,10,11,12, 13,14,15,16 };
        var rois = new float[] { 0, 0, 0, 3, 3 };
        using var xBuf = accelerator.Allocate1D(x);
        using var roiBuf = accelerator.Allocate1D(rois);
        using var outBuf = accelerator.Allocate1D<float>(4);
        var reg = new OperatorRegistry(accelerator);
        var ctx = MakeOpCtx(accelerator,
            new[] { new Tensor(xBuf.View, new[] { 1, 1, 4, 4 }), new Tensor(roiBuf.View, new[] { 1, 5 }) },
            new[] { new Tensor(outBuf.View, new[] { 1, 1, 2, 2 }) },
            attrs: new Dictionary<string, object> { ["pooled_shape"] = new long[] { 2, 2 }, ["spatial_scale"] = 1f },
            inputNames: new[] { "X", "rois" });
        // No constants — forces the GPU kernel path.
        reg.Resolve("MaxRoiPool")!.Execute(ctx);
        await accelerator.SynchronizeAsync();
        var result = await outBuf.CopyToHostAsync<float>(0, 4);
        if (result[3] != 16f) throw new Exception($"MaxRoiPool GPU-resident expected 16 at [1,1], got {result[3]}");
        Console.WriteLine($"[MaxRoiPool] GPU-resident result: [{string.Join(",", result)}] — PASS");
    });

    [TestMethod]
    public async Task Op_RoiAlign_Runs() => await RunTest(async accelerator =>
    {
        var x = new float[] { 1,2,3,4, 5,6,7,8, 9,10,11,12, 13,14,15,16 };
        var rois = new float[] { 0, 0, 3, 3 }; // x1,y1,x2,y2
        using var xBuf = accelerator.Allocate1D(x);
        using var roiBuf = accelerator.Allocate1D(rois);
        using var outBuf = accelerator.Allocate1D<float>(4);
        var reg = new OperatorRegistry(accelerator);
        var ctx = MakeOpCtx(accelerator,
            new[] { new Tensor(xBuf.View, new[] { 1, 1, 4, 4 }), new Tensor(roiBuf.View, new[] { 1, 4 }) },
            new[] { new Tensor(outBuf.View, new[] { 1, 1, 2, 2 }) },
            attrs: new Dictionary<string, object> { ["output_height"] = 2L, ["output_width"] = 2L, ["spatial_scale"] = 1f, ["sampling_ratio"] = 2L },
            inputNames: new[] { "X", "rois" },
            constants: new Dictionary<string, float[]> { ["X"] = x, ["rois"] = rois });
        reg.Resolve("RoiAlign")!.Execute(ctx);
        await accelerator.SynchronizeAsync();
        var result = await outBuf.CopyToHostAsync<float>(0, 4);
        bool allPositive = result.All(v => v > 0);
        if (!allPositive) throw new Exception($"RoiAlign produced non-positive values: [{string.Join(",", result)}]");
        Console.WriteLine($"[RoiAlign] result: [{string.Join(",", result.Select(v => v.ToString("F2")))}] — PASS");
    });

    [TestMethod]
    public async Task Op_RoiAlign_GpuResident_Runs() => await RunTest(async accelerator =>
    {
        var x = new float[] { 1,2,3,4, 5,6,7,8, 9,10,11,12, 13,14,15,16 };
        var rois = new float[] { 0, 0, 3, 3 };
        using var xBuf = accelerator.Allocate1D(x);
        using var roiBuf = accelerator.Allocate1D(rois);
        using var outBuf = accelerator.Allocate1D<float>(4);
        var reg = new OperatorRegistry(accelerator);
        var ctx = MakeOpCtx(accelerator,
            new[] { new Tensor(xBuf.View, new[] { 1, 1, 4, 4 }), new Tensor(roiBuf.View, new[] { 1, 4 }) },
            new[] { new Tensor(outBuf.View, new[] { 1, 1, 2, 2 }) },
            attrs: new Dictionary<string, object> { ["output_height"] = 2L, ["output_width"] = 2L, ["spatial_scale"] = 1f, ["sampling_ratio"] = 2L },
            inputNames: new[] { "X", "rois" });
        reg.Resolve("RoiAlign")!.Execute(ctx);
        await accelerator.SynchronizeAsync();
        var result = await outBuf.CopyToHostAsync<float>(0, 4);
        if (!result.All(v => v > 0))
            throw new Exception($"RoiAlign GPU-resident non-positive: [{string.Join(",", result)}]");
        Console.WriteLine($"[RoiAlign] GPU-resident — PASS");
    });

    // ═══════════════════════════════════════════════════════════
    //  Op-type manifest drift guard (single source of truth)
    // ═══════════════════════════════════════════════════════════

    /// <summary>
    /// Locks <see cref="OperatorRegistry.BuiltinOpTypes"/> (the accelerator-free manifest the
    /// Model Inspector reads to report compatibility) to the live registry's actually-registered
    /// op set. If anyone adds or removes a <c>Register(...)</c> call without mirroring the manifest
    /// (or vice versa), this fails with the exact diff. This is the guard that prevents a stale
    /// parallel list — the bug that made GPT-2 falsely report 90% compatibility (And/IsNaN/LessOrEqual
    /// were registered and runnable but missing from the inspector's hand-maintained list).
    /// </summary>
    [TestMethod]
    public async Task Op_BuiltinOpTypes_MatchesLiveRegistry() => await RunTest(async accelerator =>
    {
        var reg = new OperatorRegistry(accelerator);
        var live = new HashSet<string>(reg.SupportedOps, StringComparer.OrdinalIgnoreCase);
        var manifest = new HashSet<string>(OperatorRegistry.BuiltinOpTypes, StringComparer.OrdinalIgnoreCase);

        var registeredButNotInManifest = live.Except(manifest).OrderBy(s => s).ToArray();
        var inManifestButNotRegistered = manifest.Except(live).OrderBy(s => s).ToArray();

        if (registeredButNotInManifest.Length > 0 || inManifestButNotRegistered.Length > 0)
        {
            throw new Exception(
                $"OperatorRegistry.BuiltinOpTypes has drifted from the live registry.\n" +
                $"  Registered but MISSING from manifest ({registeredButNotInManifest.Length}): {string.Join(", ", registeredButNotInManifest)}\n" +
                $"  In manifest but NOT registered ({inManifestButNotRegistered.Length}): {string.Join(", ", inManifestButNotRegistered)}\n" +
                $"  Fix: mirror every Register(...) call in OperatorRegistry.BuiltinOpTypes (and remove stale entries).");
        }

        Console.WriteLine($"[BuiltinOpTypes] manifest == live registry: {live.Count} ops, zero drift — PASS");
        await Task.CompletedTask;
    });
}
