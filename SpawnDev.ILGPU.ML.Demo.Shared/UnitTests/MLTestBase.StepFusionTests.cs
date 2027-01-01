using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.GGUF;
using SpawnDev.ILGPU.ML.Kernels;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.ML.Demo.Shared.UnitTests;

public abstract partial class MLTestBase
{
    /// <summary>A session built without <see cref="StepFusion"/>, for tests that look at the single steps.</summary>
    private static async Task<InferenceSession> WithSingleSteps(Func<Task<InferenceSession>> make)
    {
        bool saved = StepFusion.Enabled; StepFusion.Enabled = false;
        try { return await make(); } finally { StepFusion.Enabled = saved; }
    }

    /// <summary>
    /// The three norms that also round their row for the packed products behind them (FusedDequantMatMul.RoundedRows.cs): bit for bit what the norm alone and a launch that rounds give, in 16 and in 8 bits, for one and several rows, with a block of zeros.
    /// Asked for only where a product took the row rounded before, not made again by the product, and never used in another run.
    /// </summary>
    [TestMethod(Timeout = 120000)]
    public async Task<string> NormsRoundForPackedProducts_SameBits() => await RunTest(async accelerator =>
    {
        if (accelerator.AcceleratorType is not (AcceleratorType.Cuda or AcceleratorType.OpenCL or AcceleratorType.WebGPU)) throw new UnsupportedTestException("packed rows do not run here");
        using var norm = new NormalizationKernels(accelerator); bool wide = NormalizationKernels.WideNorms, inNorms = FusedDequantMatMul.RoundInNorms; bool? tree = NormalizationKernels.WideTreeNorms; int ran = 0;
        try
        {
            (NormalizationKernels.WideNorms, NormalizationKernels.WideTreeNorms, FusedDequantMatMul.RoundInNorms) = (false, true, true);
            foreach (var (rows, C) in new[] { (1, 1536), (1, 2560), (5, 2560), (3, 128), (2, 4096) })
            {
                if (C / 4 > accelerator.MaxGroupSize.X) continue;
                int count = rows * C; var rng = new Random(C + rows); float[] Some(int n, float by) => Enumerable.Range(0, n).Select(_ => (rng.NextSingle() - .5f) * by).ToArray(); var gain = Some(C, 40f); System.Array.Clear(gain, 32, 32);
                using var x = accelerator.Allocate1D(Some(count, 6f)); using var r = accelerator.Allocate1D(Some(count, 20f)); using var w = accelerator.Allocate1D(Some(C, 3f)); using var w2 = accelerator.Allocate1D(gain);
                foreach (string which in new[] { "norm", "add, norm", "norm, add, norm" }) foreach (bool eight in new[] { false, true })
                {
                    string what = $"{which}, {rows} x {C}, {(eight ? 8 : 16)} bits"; using var alone = new FusedDequantMatMul(accelerator); using var joined = new FusedDequantMatMul(accelerator);
                    using var sumA = accelerator.Allocate1D<float>(count); using var normedA = accelerator.Allocate1D<float>(count); using var sumB = accelerator.Allocate1D<float>(count); using var normedB = accelerator.Allocate1D<float>(count);
                    sumA.MemSetToZero(); sumB.MemSetToZero(); normedB.MemSetToZero();
                    void Norm(MemoryBuffer1D<float, Stride1D.Dense> sum, MemoryBuffer1D<float, Stride1D.Dense> normed, FusedDequantMatMul.RoundedRow? also)
                    {
                        if (which == "norm") norm.RMSNorm(x.View, normed.View, w2.View, rows, C, 1e-6f, 1, also);
                        else if (!(which == "add, norm" ? norm.AddRMSNormFused(x.View, r.View, sum.View, normed.View, w2.View, rows, C, 1e-6f, 1, also) : norm.NormAdd(x.View, w.View, r.View, sum.View, w2.View, normed.View, rows, C, 1e-6f, 1e-5f, .37f, also))) throw new Exception($"{what}: no kernel");
                    }
                    async Task<int[]> Bits(ArrayView<W16> of) { using var copy = accelerator.Allocate1D<int>(of.Length * 4); copy.View.BaseView.CopyFrom(of.Cast<int>()); await accelerator.SynchronizeAsync(); return await copy.CopyToHostAsync<int>(); }
                    void Same(string part, float[] a, float[] b) { for (int i = 0; i < a.Length; i++) if (BitConverter.SingleToInt32Bits(a[i]) != BitConverter.SingleToInt32Bits(b[i])) throw new Exception($"{what}: {part}[{i}] is {b[i]:G9}, {a[i]:G9} without rounding"); }

                    Norm(sumA, normedA, null); var want = await Bits(alone.TokenInputs(normedA.View, count, eight, null));
                    if (joined.RoundsToo("h", normedB.View, count) != null) throw new Exception($"{what}: rounded although no product asked for it"); joined.TokenInputs(normedB.View, count, eight, "h"); await accelerator.SynchronizeAsync();
                    SpawnDev.ILGPU.ML.Graph.GraphExecutor.ForwardGeneration++; var also = joined.RoundsToo("h", normedB.View, count); if (also is not { } row || row.Eight != eight) throw new Exception($"{what}: not asked for, or in other bits");
                    if (joined.RoundsToo("g", normedB.View, count) != null || joined.RoundsToo("h", normedB.View, count + 128 > normedB.Length ? count - 64 : count + 128) != null) throw new Exception($"{what}: asked for another row");
                    Norm(sumB, normedB, also); if (joined.RowsRoundedByNorms != 1) throw new Exception($"{what}: the norm did not round"); long launches = joined.PackedInputLaunches; var got = await Bits(joined.TokenInputs(normedB.View, count, eight, "h"));
                    if (joined.PackedInputLaunches != launches) throw new Exception($"{what}: rounded once more by the product"); if (got.Length != want.Length) throw new Exception($"{what}: {got.Length} words, {want.Length} expected");
                    for (int i = 0; i < want.Length; i++) if (got[i] != want[i]) throw new Exception($"{what}: word {i} (block {i / 20}, {i % 20}) is {got[i]:X8}, {want[i]:X8} from a launch of its own");
                    if (which != "norm") Same("sum", await sumA.CopyToHostAsync<float>(), await sumB.CopyToHostAsync<float>()); Same("normed", await normedA.CopyToHostAsync<float>(), await normedB.CopyToHostAsync<float>());
                    SpawnDev.ILGPU.ML.Graph.GraphExecutor.ForwardGeneration++; joined.TokenInputs(normedB.View, count, eight, "h"); if (joined.PackedInputLaunches != launches + 1) throw new Exception($"{what}: a row of the run before was taken");
                    FusedDequantMatMul.RoundInNorms = false; if (joined.RoundsToo("h", normedB.View, count) != null) throw new Exception($"{what}: asked for although switched off"); FusedDequantMatMul.RoundInNorms = true; ran++;
                    await accelerator.SynchronizeAsync();
                }
            }
        }
        finally { (NormalizationKernels.WideNorms, NormalizationKernels.WideTreeNorms, FusedDequantMatMul.RoundInNorms) = (wide, tree, inNorms); }
        if (ran == 0) throw new UnsupportedTestException("the groups are too small for these norms"); return $"{ran} forms with the same bits";
    });

    /// <summary>
    /// Norm, add, factor and the next norm in one launch (NormalizationKernels.NormAdd), against the same in f64: one and several rows, with and without the factor and the second norm, on the kernel with
    /// shuffles (CUDA) and the one without.
    /// </summary>
    [TestMethod]
    public async Task<string> NormAdd_MatchesCpu() => await RunTest(async accelerator =>
    {
        using var norm = new NormalizationKernels(accelerator); var notes = new List<string>(); bool saved = NormalizationKernels.AddRmsShuffle, savedWide = NormalizationKernels.WideNorms; bool? savedTree = NormalizationKernels.WideTreeNorms;
        try
        {
            foreach (var (rows, C, scale, two) in new[] { (1, 1536, 1f, true), (1, 1536, 0.37f, true), (1, 2560, 1f, false), (3, 1000, 1.7f, true), (5, 48, 0.5f, false), (4, 4096, 1f, true), (8, 128, 2f, false) })
            {
                var rng = new Random(rows * 31 + C); float Value(double wide) => (float)((rng.NextDouble() - 0.5) * wide); const float e1 = 1e-6f, e2 = 1e-5f; int count = rows * C;
                float[] x = new float[count], r = new float[count], w = new float[C], w2 = new float[C]; for (int i = 0; i < count; i++) { x[i] = Value(6) * (1 + i / C); r[i] = Value(20); }
                for (int i = 0; i < C; i++) { w[i] = Value(3); w2[i] = Value(40); }
                double[] sum = new double[count], normed = new double[count];
                for (int row = 0; row < rows; row++)
                {
                    double squares = 0; for (int i = 0; i < C; i++) squares += (double)x[row * C + i] * x[row * C + i];
                    double inverse = 1 / Math.Sqrt(squares / C + e1); squares = 0;
                    for (int i = 0; i < C; i++) { double y = sum[row * C + i] = (r[row * C + i] + x[row * C + i] * inverse * w[i]) * scale; squares += y * y; }
                    inverse = 1 / Math.Sqrt(squares / C + e2); for (int i = 0; i < C; i++) normed[row * C + i] = sum[row * C + i] * inverse * w2[i];
                }
                using var xb = accelerator.Allocate1D(x); using var rb = accelerator.Allocate1D(r); using var wb = accelerator.Allocate1D(w); using var w2b = accelerator.Allocate1D(w2);
                using var sb = accelerator.Allocate1D<float>(count); using var nb = accelerator.Allocate1D<float>(count);
                foreach (var (shuffle, wide, tree) in new[] { (false, false, false), (true, false, false), (true, true, false), (false, false, true) })
                {
                    if (shuffle && (accelerator.AcceleratorType != AcceleratorType.Cuda || !wide && C % 128 != 0) || tree && !((accelerator.AcceleratorType is AcceleratorType.WebGPU or AcceleratorType.OpenCL or AcceleratorType.Cuda) && C % 128 == 0 && C / 4 <= accelerator.MaxGroupSize.X)) continue;
                    (NormalizationKernels.AddRmsShuffle, NormalizationKernels.WideNorms, NormalizationKernels.WideTreeNorms) = (shuffle, wide, tree); sb.MemSetToZero(); nb.MemSetToZero();
                    if (!norm.NormAdd(xb.View, wb.View, rb.View, sb.View, two ? w2b.View : null, two ? nb.View : null, rows, C, e1, e2, scale)) throw new UnsupportedTestException("no kernel for it on this backend: the single steps run");
                    string route = norm.LastNormAddKernel, want = accelerator.AcceleratorType == AcceleratorType.Wasm ? "row" : tree ? "wide-tree" : wide && C % 128 == 0 ? "wide" : shuffle ? "shuffle" : "tree"; if (route != want) throw new Exception($"ran on '{route}', not '{want}'");
                    await accelerator.SynchronizeAsync(); double worst = 0;
                    void Check(string what, float[] got, double[] expected, double size)
                    {
                        for (int i = 0; i < count; i++) { double off = Math.Abs(got[i] - expected[i]) / size; if (!(off < 1e-6)) throw new Exception($"{route} {rows}x{C} x{scale}: {what}[{i}] = {got[i]:G9}, expected {expected[i]:G9}"); worst = Math.Max(worst, off); }
                    }
                    Check("sum", await sb.CopyToHostAsync<float>(0, count), sum, 14 * scale); if (two) Check("normed", await nb.CopyToHostAsync<float>(0, count), normed, 40);
                    notes.Add($"{route} {rows}x{C}{(two ? " two norms" : "")} {worst:E1}");
                }
            }
        }
        finally { (NormalizationKernels.AddRmsShuffle, NormalizationKernels.WideNorms, NormalizationKernels.WideTreeNorms) = (saved, savedWide, savedTree); }
        return string.Join("; ", notes);
    });

    /// <summary>What <see cref="StepFusion"/> joins in a Gemma 4 block with its four norms, and that a value somebody else reads, or the graph gives out, stays.</summary>
    [TestMethod]
    public async Task StepFusion_JoinsWhatNobodyElseReads() => await RunTest(async accelerator =>
    {
        var (graph, weights, _, _, _) = GGUFGraphBuilder.BuildGraph(MakeGemma4Model(withPostNorms: true)); int before = graph.Nodes.Count;
        int gone = StepFusion.Apply(graph, weights); string ops = string.Join(" ", graph.Nodes.Select(n => n.OpType));
        int Count(string op) => graph.Nodes.Count(n => n.OpType == op);
        if (gone != before - graph.Nodes.Count || Count("RMSNormAdd") != 2 || Count("GeGLU") != 1 || Count("Gelu") != 0 || Count("RoPEPair") != 1 || Count("RoPE") != 0) throw new Exception($"{gone} steps gone: {ops}");
        var first = graph.Nodes.First(n => n.OpType == "RMSNormAdd");       // post attention norm, residual, feed-forward norm
        if (first.Inputs.Count != 4 || first.Outputs.Count != 2 || first.Outputs[1] != "blk.0_ffn_norm") throw new Exception($"the first pair of norms: {string.Join(",", first.Inputs)} -> {string.Join(",", first.Outputs)}");
        var made = new HashSet<string>(graph.Inputs.Select(i => i.Name).Concat(graph.Initializers.Keys));
        foreach (var n in graph.Nodes) { foreach (string i in n.Inputs) if (i != "" && !made.Contains(i)) throw new Exception($"{n.OpType} reads {i} before it is made"); made.UnionWith(n.Outputs); }

        var (watched, watchedWeights, _, _, _) = GGUFGraphBuilder.BuildGraph(MakeGemma4Model(withPostNorms: true));
        foreach (string name in new[] { "blk.0_gate_gelu", "blk.0_post_attn_norm", "blk.0_post_ffw_norm" }) watched.Outputs.Add(new Graph.GraphValueInfo { Name = name, Shape = new[] { 1, -1, 8 } });
        StepFusion.Apply(watched, watchedWeights);
        if (watched.Nodes.Any(n => n.OpType is "RMSNormAdd" or "GeGLU")) throw new Exception("a step was joined whose value the graph gives out");
        var (turned, turnedWeights, _, _, _) = GGUFGraphBuilder.BuildGraph(MakeGemma4Model(withPostNorms: true)); string queries = turned.Nodes.First(n => n.OpType == "FusedAttention").Inputs[0];
        turned.Outputs.Add(new Graph.GraphValueInfo { Name = queries, Shape = new[] { 1, -1, 8 } }); StepFusion.Apply(turned, turnedWeights);
        if (turned.Nodes.Any(n => n.OpType == "RoPEPair") || turned.Nodes.Count(n => n.OpType == "RoPE") != 2) throw new Exception("the queries' turn was joined although the graph gives them out");
        await Task.CompletedTask;
    });

    /// <summary>The RoPE of queries and keys in one launch (RoPEKernel.ApplyPair) has the bits of two calls: heads turned whole and in part, both pairings, with and without factors, one position and several, a prompt whose angles have a launch of their own, far into a context.</summary>
    [TestMethod]
    public async Task RoPEPair_HasTheBitsOfTwoCalls() => await RunTest(async accelerator =>
    {
        using var rope = new RoPEKernel(accelerator); var rng = new Random(17); float[] R(int n) => Enumerable.Range(0, n).Select(_ => rng.NextSingle() * 6 - 3).ToArray();
        foreach (var (positions, H, KvH, D, turned, neighbours, start, theta, withFactors) in new[]
            { (1, 8, 4, 256, 256, false, 300, 1e6f, false), (1, 8, 1, 256, 256, false, 4097, 1e4f, false), (5, 32, 8, 128, 128, true, 0, 1e6f, false), (3, 4, 2, 64, 16, false, 77, 1e4f, false), (2, 8, 1, 512, 512, false, 1000, 1e6f, true), (7, 2, 2, 48, 24, true, 9, 1e4f, true),
              (33, 8, 2, 64, 64, false, 1000, 1e6f, true), (40, 32, 8, 128, 128, true, 0, 1e6f, false), (64, 4, 1, 48, 24, false, 4097, 1e4f, false), (36, 2, 2, 48, 24, true, 9, 1e4f, true), (300, 32, 8, 128, 128, false, 70, 1e6f, false), (40, 4, 4, 72, 72, false, 0, 1e4f, true),
              (7, 8, 2, 128, 128, false, 50, 1e6f, false), (8, 8, 2, 128, 128, false, 50, 1e6f, false), (16, 32, 8, 128, 128, false, 0, 1e6f, false), (24, 8, 1, 256, 256, false, 300, 1e4f, true), (31, 4, 2, 64, 16, true, 77, 1e4f, false) })      // from RoPEKernel.AnglesFirstPositions (8) on the angles come from a table
        {
            int qRows = positions * H, kRows = positions * KvH; using var q = accelerator.Allocate1D(R(qRows * D)); using var k = accelerator.Allocate1D(R(kRows * D)); using var f = accelerator.Allocate1D(Enumerable.Range(0, turned / 2).Select(i => 1f + i % 9).ToArray());
            using var q1 = accelerator.Allocate1D<float>(qRows * D); using var k1 = accelerator.Allocate1D<float>(kRows * D); using var q2 = accelerator.Allocate1D<float>(qRows * D); using var k2 = accelerator.Allocate1D<float>(kRows * D);
            ArrayView1D<float, Stride1D.Dense>? factors = withFactors ? f.View : null;
            using var q3 = accelerator.Allocate1D<float>(qRows * D); bool table = RoPEKernel.AnglesFirst;
            try { RoPEKernel.AnglesFirst = false; rope.Apply(q.View, q1.View, qRows, D, start, theta, turned, neighbours, H, factors); rope.Apply(k.View, k1.View, kRows, D, start, theta, turned, neighbours, KvH, factors); } finally { RoPEKernel.AnglesFirst = table; }
            long wideBefore = rope.WideTurnCalls; rope.Apply(q.View, q3.View, qRows, D, start, theta, turned, neighbours, H, factors); bool wide = accelerator.AcceleratorType == AcceleratorType.Cuda && positions >= RoPEKernel.AnglesFirstPositions && turned == D && !neighbours;
            if (rope.WideTurnCalls - wideBefore != (wide ? 1 : 0)) throw new Exception($"{positions} positions, heads of {D}, {turned} turned: {rope.WideTurnCalls - wideBefore} turns with four pairs a thread, expected {wide}");
            rope.ApplyPair(q.View, k.View, q2.View, k2.View, qRows, kRows, D, start, theta, turned, neighbours, H, KvH, factors); await accelerator.SynchronizeAsync();
            foreach (var (what, one, both, count) in new[] { ("queries", q1, q2, qRows * D), ("keys", k1, k2, kRows * D), ("queries by themselves", q1, q3, qRows * D) })
            {
                var a = await one.CopyToHostAsync<float>(0, count); var b = await both.CopyToHostAsync<float>(0, count); if (a.All(v => v == 0f)) throw new Exception("only zeros");
                for (int i = 0; i < count; i++) if (BitConverter.SingleToInt32Bits(a[i]) != BitConverter.SingleToInt32Bits(b[i])) throw new Exception($"{positions} positions, {H}/{KvH} heads of {D}, {turned} turned, from {start}: {what}[{i}] = {b[i]:R}, alone {a[i]:R}");
            }
        }
    });

    /// <summary>A prompt's turn with Mistral 3's stretch in the table of angles against the turn and the stretch one after the other, by itself and as a pair; the table serves the next layer and is made anew for another place, other factors and another stretch.</summary>
    [TestMethod]
    public async Task RoPE_StretchInTheTable_AndTheTableIsKept() => await RunTest(async accelerator =>
    {
        if (accelerator.AcceleratorType == AcceleratorType.WebGL) throw new UnsupportedTestException("no table of angles on WebGL");
        const int positions = 90, H = 8, KvH = 2, D = 64, every = 16; using var rope = new RoPEKernel(accelerator); var rng = new Random(18); float[] R(int n) => Enumerable.Range(0, n).Select(_ => rng.NextSingle() * 6 - 3).ToArray();
        using var q = accelerator.Allocate1D(R(positions * H * D)); using var k = accelerator.Allocate1D(R(positions * KvH * D)); using var f = accelerator.Allocate1D(Enumerable.Range(0, D / 2).Select(i => 1f + i % 9).ToArray());
        using var q1 = accelerator.Allocate1D<float>(q.Length); using var k1 = accelerator.Allocate1D<float>(k.Length); using var q2 = accelerator.Allocate1D<float>(q.Length); using var k2 = accelerator.Allocate1D<float>(k.Length); using var q3 = accelerator.Allocate1D<float>(q.Length);
        long tables = 0;
        foreach (var (start, stretch, withFactors) in new[] { (0, .1f, false), (70, .1f, false), (70, .3f, false), (70, .3f, true), (70, 0f, true), (0, .1f, false) })      // the first kind again: five kinds and four places, so it is made anew
        {
            ArrayView1D<float, Stride1D.Dense>? factors = withFactors ? f.View : null; bool table = RoPEKernel.AnglesFirst;
            try { RoPEKernel.AnglesFirst = false; rope.Apply(q.View, q1.View, positions * H, D, start, 1e6f, D, false, H, factors); rope.Apply(k.View, k1.View, positions * KvH, D, start, 1e6f, D, false, KvH, factors); } finally { RoPEKernel.AnglesFirst = table; }
            if (stretch > 0f) { rope.Stretch(q1.View, positions * H, D, start, H, stretch, every); rope.Stretch(k1.View, positions * KvH, D, start, KvH, stretch, every); }
            for (int layer = 0; layer < 2; layer++)
                if (!rope.TurnPair(q.View, k.View, q2.View, k2.View, positions * H, positions * KvH, D, start, 1e6f, D, false, H, KvH, factors, stretch, every, true) || !rope.Turn(q.View, q3.View, positions * H, D, start, 1e6f, D, false, H, factors, stretch, every, true)) throw new Exception("the stretch was left to the caller");
            if (rope.AnglesKept != ++tables) throw new Exception($"{rope.AnglesKept} tables for {tables} kinds of turns"); await accelerator.SynchronizeAsync();
            foreach (var (what, one, both) in new[] { ("queries", q1, q2), ("keys", k1, k2), ("queries by themselves", q1, q3) })
            {
                var a = await one.CopyToHostAsync<float>(0, one.Length); var b = await both.CopyToHostAsync<float>(0, both.Length); if (a.All(v => v == 0f)) throw new Exception("only zeros");
                for (int i = 0; i < a.Length; i++) if (!(Math.Abs(a[i] - b[i]) < 5e-6f)) throw new Exception($"from {start}, stretch {stretch}, factors {withFactors}: {what}[{i}] = {b[i]:R}, one after the other {a[i]:R}");
            }
        }
    });
}
