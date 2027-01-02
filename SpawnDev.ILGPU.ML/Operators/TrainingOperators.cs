using SpawnDev.ILGPU.ML.Tensors;
using SpawnDev.ILGPU.ML.Training;

namespace SpawnDev.ILGPU.ML.Operators;

// Gradient operators emitted by the graph autograd (Plans/training-autograd-lora-2026-11-04.md, M1.3). Each takes the forward
// op's inputs (and output where the math needs it) plus the incoming gradient, and carries the forward op's attributes.

/// <summary>RMSNormGrad(x, w, dy) -> dx. Attributes as RMSNormalization (epsilon, axis).</summary>
public class RMSNormGradOperator(OperatorRegistry reg) : IOnnxOperator
{
    public string OpType => "RMSNormGrad";
    public int[][] InferOutputShapes(int[][] inputs, Dictionary<string, object> attrs) => new[] { inputs[0] };
    public void Execute(OnnxOpContext ctx)
    {
        int axis = ctx.GetInt("axis", -1);
        float eps = ctx.GetFloat("epsilon", 1e-6f);
        var shape = ctx.Inputs[0].Shape;
        if (axis < 0) axis += shape.Length;
        int rows = 1; for (int i = 0; i < axis; i++) rows *= shape[i];
        int C = 1; for (int i = axis; i < shape.Length; i++) C *= shape[i];
        var scratch = ctx.Pool.Rent(new[] { 2 * rows }, "_rmsnorm_grad_stats");
        reg.Backward.RMSNorm(ctx.Inputs[0].Data, ctx.Inputs[1].Data, ctx.Inputs[2].Data, ctx.Outputs[0].Data, scratch.Data, rows, C, eps);
        ctx.Pool.Return(scratch);
    }
}

/// <summary>
/// MatMulGradInput(dy [..., N], W [K, N] [, accumulate [..., K]]) -> dx [..., K] = dy W^T (+ accumulate: the autograd folds a gradient sum here): the input gradient of <c>MatMul(x, W)</c> through a FROZEN weight in
/// whatever form the loader kept it - GGUF-quantized bytes (decoded in-register, never expanded), native low precision (F16/BF16/FP8), or f32.
/// </summary>
public class MatMulGradInputOperator(OperatorRegistry reg) : IOnnxOperator
{
    public string OpType => "MatMulGradInput";
    public int[][] InferOutputShapes(int[][] inputs, Dictionary<string, object> attrs)
    {
        var dy = inputs[0]; var w = inputs[1];
        var o = (int[])dy.Clone();
        o[^1] = w[0];
        return new[] { o };
    }
    public void Execute(OnnxOpContext ctx)
    {
        var dy = ctx.Inputs[0]; var w = ctx.Inputs[1];
        int K = w.Shape[0], N = w.Shape[1];
        int M = dy.ElementCount / N;
        var dx = ctx.Outputs[0].Data.SubView(0, M * K);
        if (w.Name != null && ctx.QuantizedWeights != null && ctx.QuantizedWeights.TryGetValue(w.Name, out var q))
        {
            if (reg.QuantizedWeightTypes == null || !reg.QuantizedWeightTypes.TryGetValue(w.Name, out var type))
                throw new InvalidOperationException($"MatMulGradInput: quantized weight '{w.Name}' has no GGML type registered");
            reg.Backward.MatMulTransposedQuant(dy.Data.SubView(0, M * N), q, dx, M, K, N, type, Accumulate(ctx, M * K));
            return;
        }
        // The forward's B is [K, N]; dx = dy [M, N] x B^T [N, K] is the "transB" product of B stored [K, N] viewed as [N', K'] = [K, N].
        if (LowPWeightDispatch.IsLowP(w))
        {
            LowPWeightDispatch.MatMulTransB(reg.MatMul, dy.Data, w, dx, M, N, K);
            if (ctx.Inputs.Length > 2) reg.Backward.AddInto(dx, Accumulate(ctx, M * K), (long)M * K);
            return;
        }
        var wT = ctx.Pool.Rent(new[] { N, K }, "_matmul_grad_wT");
        reg.Transpose.Transpose(w.Data, wT.Data, new[] { K, N }, new[] { 1, 0 });
        reg.MatMul.MatMul(dy.Data, wT.Data, dx, M, N, K);
        ctx.Pool.Return(wT);
        if (ctx.Inputs.Length > 2) reg.Backward.AddInto(dx, Accumulate(ctx, M * K), (long)M * K);
    }

    private static global::ILGPU.Runtime.ArrayView1D<float, global::ILGPU.Stride1D.Dense> Accumulate(OnnxOpContext ctx, int count)
        => ctx.Inputs.Length > 2 ? ctx.Inputs[2].Data.SubView(0, count) : default;
}

/// <summary>
/// HeadLossAndGrad(h [..., K] of R rows, W [K, C], labels [R]) -> (loss [1], dh like h): the language model's head, the mean cross entropy of its rows and the gradient for h. The same as MatMul, SoftmaxCrossEntropyLoss,
/// SoftmaxCrossEntropyLossGrad and MatMulGradInput one after the other, but the logits exist for a few rows at a time (<see cref="PartBytes"/>) and the gradient is written over them: 825 rows of a vocabulary of 151,936 took three
/// buffers of 512 MB, now one of 64 MB. Every row counts.
/// </summary>
public class HeadLossAndGradOperator(OperatorRegistry reg) : IOnnxOperator
{
    /// <summary>The most the logits of one part may take, at least one row.</summary>
    internal static long PartBytes = 64L << 20;
    public string OpType => "HeadLossAndGrad";
    public int[][] InferOutputShapes(int[][] inputs, Dictionary<string, object> attrs) => new[] { new[] { 1 }, inputs[0] };

    /// <summary>Rows of a part: what fits, in whole eights where that many fit (the products work on blocks of rows).</summary>
    internal static int RowsPerPart(int rows, int C)
    {
        long fit = Math.Max(1, PartBytes / (4L * C));
        return (int)Math.Min(rows, fit >= 8 ? fit / 8 * 8 : fit);
    }

    public void Execute(OnnxOpContext ctx)
    {
        var h = ctx.Inputs[0]; var w = ctx.Inputs[1];
        int K = w.Shape[0], C = w.Shape[1], rows = h.ElementCount / K, most = RowsPerPart(rows, C);
        var logits = ctx.Pool.Rent(new[] { most, C }, "_head_logits"); var stats = ctx.Pool.Rent(new[] { 1 + most }, "_head_stats"); var losses = ctx.Pool.Rent(new[] { rows }, "_head_losses");
        var product = reg.Resolve("MatMul"); var back = reg.Resolve("MatMulGradInput");
        string head = ctx.InputNames.Length > 1 ? ctx.InputNames[1] : w.Name ?? "";
        OnnxOpContext Part(Tensor x, Tensor y) => new()
        {
            Inputs = new[] { x, w }, Outputs = new[] { y }, Attributes = new Dictionary<string, object>(), Pool = ctx.Pool, Format = ctx.Format, InputNames = new[] { x.Name ?? "", head }, OutputNames = new[] { y.Name ?? "" },
            ConstantValues = ctx.ConstantValues, IsInputTainted = ctx.IsInputTainted, HostValues = ctx.HostValues, QuantizedWeights = ctx.QuantizedWeights, Registry = ctx.Registry, ScopeTensors = ctx.ScopeTensors,
            IntegerTensorNames = ctx.IntegerTensorNames,
        };
        for (int at = 0, n; at < rows; at += n)
        {
            n = Math.Min(most, rows - at);
            var x = new Tensor(h.Data.SubView((long)at * K, (long)n * K), new[] { n, K }, "_head_rows");
            var y = new Tensor(logits.Data.SubView(0, (long)n * C), new[] { n, C }, "_head_logits");
            product.Execute(Part(x, y));
            reg.Backward.SoftmaxCrossEntropyInPlace(y.Data, ctx.Inputs[2].Data.SubView(at, n), stats.Data, losses.Data.SubView(at, n), n, C, rows);
            back.Execute(Part(y, new Tensor(ctx.Outputs[1].Data.SubView((long)at * K, (long)n * K), new[] { n, K }, "_head_grad")));
        }
        reg.Backward.MeanOf(losses.Data, ctx.Outputs[0].Data, rows);
        ctx.Pool.Return(losses); ctx.Pool.Return(stats); ctx.Pool.Return(logits);
    }
}

/// <summary>
/// LoraLinear(x [..., F], A_T [F, R], B_T [R, N], yBase [..., N]) -> (y = yBase + scale (x A_T) B_T, xa = x A_T [..., R]): a LoRA adapter on a
/// projection whose base output is yBase (<see cref="GraphAutograd.AddLora"/>). Attribute <c>scale</c> (alpha / rank). xa is kept for the backward.
/// </summary>
public class LoraLinearOperator(OperatorRegistry reg) : IOnnxOperator
{
    public string OpType => "LoraLinear";
    public int[][] InferOutputShapes(int[][] inputs, Dictionary<string, object> attrs)
    {
        var xa = (int[])inputs[0].Clone();
        xa[^1] = inputs[1][1];
        return new[] { inputs[3], xa };
    }
    public void Execute(OnnxOpContext ctx)
    {
        var x = ctx.Inputs[0]; var aT = ctx.Inputs[1]; var bT = ctx.Inputs[2]; var yBase = ctx.Inputs[3];
        int F = aT.Shape[0], R = aT.Shape[1], N = bT.Shape[1];
        int M = x.ElementCount / F;
        reg.Backward.LoraForward(x.Data, aT.Data, bT.Data, yBase.Data, ctx.Outputs[0].Data, ctx.Outputs[1].Data, M, F, N, R, ctx.GetFloat("scale", 1f));
    }
}

/// <summary>
/// LoraLinearGrad(x, A_T, B_T, dy, xa [, accumulate]) -> (dx [+ accumulate], dA_T, dB_T) for <see cref="LoraLinearOperator"/> (dy is the gradient of y; yBase's gradient is dy
/// itself). Attributes <c>scale</c>, <c>need_dx</c> (0: dx is not computed - the adapter's input carries no gradient).
/// </summary>
public class LoraLinearGradOperator(OperatorRegistry reg) : IOnnxOperator
{
    public string OpType => "LoraLinearGrad";
    public int[][] InferOutputShapes(int[][] inputs, Dictionary<string, object> attrs) => new[] { inputs[0], inputs[1], inputs[2] };
    public void Execute(OnnxOpContext ctx)
    {
        var x = ctx.Inputs[0]; var aT = ctx.Inputs[1]; var bT = ctx.Inputs[2]; var dy = ctx.Inputs[3]; var xa = ctx.Inputs[4];
        int F = aT.Shape[0], R = aT.Shape[1], N = bT.Shape[1];
        int M = x.ElementCount / F;
        reg.Backward.LoraBackward(x.Data, aT.Data, bT.Data, dy.Data, xa.Data, ctx.Outputs[0].Data, ctx.Outputs[1].Data, ctx.Outputs[2].Data,
            M, F, N, R, ctx.GetFloat("scale", 1f), ctx.GetInt("need_dx", 1) == 1, ctx.Inputs.Length > 5 ? ctx.Inputs[5].Data : default);
    }
}

/// <summary>
/// MatMulGroup(x, W_1, ..., W_n) -> (x W_1, ..., x W_n), n = 2 or 3: sibling projections of one input (q | k | v, gate | up) that
/// GraphAutograd.GroupSiblingMatMuls joined. Q4_K / Q6_K weights on CUDA sm_80+ run as ONE scratch GEMM (FusedDequantMatMul.ForwardGroup:
/// the input packed once, the weights dequantized side by side, each output's columns written to its own tensor; bit-identical to separate
/// MatMuls); anything else runs the MatMul operator once per weight, exactly as the separate nodes did.
/// Attribute <c>one_row</c> = 1 (GGUF.StepFusion, for a chat): only one row runs together (FusedDequantMatMul.ForwardJoinedRow; up to four matrices of different types: ForwardMixedRow), several rows run as the separate nodes.
/// </summary>
public class MatMulGroupOperator(OperatorRegistry reg) : IOnnxOperator
{
    public string OpType => "MatMulGroup";
    public int[][] InferOutputShapes(int[][] inputs, Dictionary<string, object> attrs)
    {
        var outs = new int[inputs.Length - 1][];
        for (int i = 1; i < inputs.Length; i++)
        {
            var o = (int[])inputs[0].Clone();
            o[^1] = inputs[i][^1];
            outs[i - 1] = o;
        }
        return outs;
    }
    public void Execute(OnnxOpContext ctx)
    {
        var x = ctx.Inputs[0];
        int n = ctx.Inputs.Length - 1;
        int K = ctx.Inputs[1].Shape[0];
        int M = x.ElementCount / K;
        int[] done = Array.Empty<int>();
        if (ctx.QuantizedWeights != null && reg.QuantizedWeightTypes != null && ctx.InputNames.Length == n + 1)
        {
            var ws = new List<global::ILGPU.Runtime.ArrayView1D<byte, global::ILGPU.Stride1D.Dense>>();
            var types = new List<GGUF.GGMLType>();
            var ns = new List<int>();
            var outs = new List<global::ILGPU.Runtime.ArrayView1D<float, global::ILGPU.Stride1D.Dense>>();
            for (int i = 0; i < n; i++)
            {
                string w = ctx.InputNames[1 + i];
                if (!ctx.QuantizedWeights.TryGetValue(w, out var q) || !reg.QuantizedWeightTypes.TryGetValue(w, out var t) || ctx.Inputs[1 + i].Shape[0] != K) break;
                ws.Add(q); types.Add(t); ns.Add(ctx.Inputs[1 + i].Shape[1]); outs.Add(ctx.Outputs[i].Data);
            }
            if (ctx.GetInt("one_row", 0) == 1) { if (M == 1 && ws.Count == n && (types.All(t => t == types[0]) ? reg.FusedDequant.ForwardJoinedRow(x.Data, ws, types[0], ns, outs, K, ctx.InputNames[0]) : reg.FusedDequant.ForwardMixedRow(x.Data, ws, types, ns, outs, K, ctx.InputNames[0]))) return; }
            else if (ws.Count == n && reg.FusedDequant.ForwardGroup(x.Data, ws, types, ns, outs, M, K)) return;
            // what does not run in one launch as a whole may hold two that do: the small matrices of a wide delta net layer
            if (ctx.GetInt("one_row", 0) == 1 && M == 1 && ws.Count == n && n > 2)
            {
                var small = Enumerable.Range(0, n).Where(i => types[i] == GGUF.GGMLType.Q8_0 && ns[i] <= Kernels.FusedDequantMatMul.JoinedQ8Most).ToArray();
                if (small.Length is 2 or 3 && reg.FusedDequant.ForwardJoinedRow(x.Data, small.Select(i => ws[i]).ToArray(), GGUF.GGMLType.Q8_0, small.Select(i => ns[i]).ToArray(), small.Select(i => outs[i]).ToArray(), K)) done = small;
            }
        }
        var mm = reg.Resolve("MatMul"); var quantized = reg.FusedDequant; bool alike = M > 1 && ctx.QuantizedWeights != null; if (alike) quantized.SameInput = true;
        try
        {
        for (int i = 0; i < n; i++)
            if (!done.Contains(i)) mm.Execute(new OnnxOpContext
            {
                Inputs = new[] { x, ctx.Inputs[1 + i] },
                Outputs = new[] { ctx.Outputs[i] },
                Attributes = new Dictionary<string, object>(),
                Pool = ctx.Pool,
                Format = ctx.Format,
                InputNames = ctx.InputNames.Length == n + 1 ? new[] { ctx.InputNames[0], ctx.InputNames[1 + i] } : Array.Empty<string>(),
                ConstantValues = ctx.ConstantValues,
                IsInputTainted = ctx.IsInputTainted,
                HostValues = ctx.HostValues,
                OutputNames = ctx.OutputNames.Length == n ? new[] { ctx.OutputNames[i] } : Array.Empty<string>(),
                QuantizedWeights = ctx.QuantizedWeights,
                Registry = ctx.Registry,
                ScopeTensors = ctx.ScopeTensors,
                IntegerTensorNames = ctx.IntegerTensorNames,
            });
        }
        finally { if (alike) quantized.SameInput = false; }
    }
}

/// <summary>
/// GatedMatMul(x, W_gate, W_up) -> act(x W_gate) * (x W_up), attribute <c>activation</c> = silu, gelu_tanh or gelu: a feed-forward's gate and up products with their activation (GGUF.StepFusion). Several rows on CUDA's tensor cores are one
/// launch (FusedDequantMatMul.ForwardGated), and so is one row on packed dot products (TryPackedGatedRow); everything else runs as MatMulGroup and the activation did.
/// </summary>
public class GatedMatMulOperator(OperatorRegistry reg) : IOnnxOperator
{
    public string OpType => "GatedMatMul";
    public int[][] InferOutputShapes(int[][] inputs, Dictionary<string, object> attrs) { var o = (int[])inputs[0].Clone(); o[^1] = inputs[1][^1]; return new[] { o }; }
    private static Kernels.GateKind Kind(string act) => act switch { "gelu_tanh" => Kernels.GateKind.GeluTanh, "gelu" => Kernels.GateKind.Gelu, _ => Kernels.GateKind.Silu };
    private static readonly Dictionary<string, object> _oneRow = new() { ["one_row"] = 1L }, _none = new(), _tanh = new() { ["approximate"] = "tanh" };
    public void Execute(OnnxOpContext ctx)
    {
        var x = ctx.Inputs[0]; int K = ctx.Inputs[1].Shape[0], N = ctx.Inputs[1].Shape[1], M = x.ElementCount / K; string act = ctx.GetString("activation", "silu"); bool named = ctx.InputNames.Length == 3;
        if (named && ctx.QuantizedWeights != null && reg.QuantizedWeightTypes != null
            && ctx.QuantizedWeights.TryGetValue(ctx.InputNames[1], out var qg) && reg.QuantizedWeightTypes.TryGetValue(ctx.InputNames[1], out var type)
            && ctx.QuantizedWeights.TryGetValue(ctx.InputNames[2], out var qu) && reg.QuantizedWeightTypes.TryGetValue(ctx.InputNames[2], out var typeUp) && type == typeUp
            && (M > 1 || reg.FusedDequant.TokensAlike ? reg.FusedDequant.ForwardGated(x.Data, qg, qu, type, ctx.Outputs[0].Data, M, K, N, Kind(act)) || reg.FusedDequant.TryPackedGatedTokens(x.Data, qg, qu, type, ctx.Outputs[0].Data, M, K, N, Kind(act), ctx.InputNames[0]) : reg.FusedDequant.TryPackedGatedRow(x.Data, qg, qu, type, ctx.Outputs[0].Data, K, N, Kind(act), ctx.InputNames[0])))
            return;
        var shape = ctx.Outputs[0].Shape; var g = ctx.Pool.Rent(shape, "_gated_g"); var u = ctx.Pool.Rent(shape, "_gated_u");
        try
        {
            OnnxOpContext Sub(SpawnDev.ILGPU.ML.Tensors.Tensor[] ins, string[] names, SpawnDev.ILGPU.ML.Tensors.Tensor[] outs, Dictionary<string, object> attributes, string[]? outNames = null) => new OnnxOpContext
            {
                Inputs = ins, Outputs = outs, Attributes = attributes, Pool = ctx.Pool, Format = ctx.Format, InputNames = names, OutputNames = outNames ?? Array.Empty<string>(), ConstantValues = ctx.ConstantValues, IsInputTainted = ctx.IsInputTainted, HostValues = ctx.HostValues,
                QuantizedWeights = ctx.QuantizedWeights, Registry = ctx.Registry, ScopeTensors = ctx.ScopeTensors, IntegerTensorNames = ctx.IntegerTensorNames,
            };
            reg.Resolve("MatMulGroup").Execute(Sub(new[] { x, ctx.Inputs[1], ctx.Inputs[2] }, named ? ctx.InputNames : Array.Empty<string>(), new[] { g, u }, _oneRow));
            reg.Resolve(act == "silu" ? "SwiGLU" : "GeGLU").Execute(Sub(new[] { g, u }, new[] { "", "" }, new[] { ctx.Outputs[0] }, act == "gelu_tanh" ? _tanh : _none, ctx.OutputNames));
        }
        finally { ctx.Pool.Return(g); ctx.Pool.Return(u); }
    }
}

/// <summary>
/// GateUpSwiGLUDown(x, W_gate, W_up, W_down) -> y = SwiGLU(x W_gate, x W_up) W_down: a transformer FFN forward whose gate / up / SwiGLU outputs
/// nothing else reads (GraphAutograd.FuseSwiGLUDown). Q4_K / Q6_K on CUDA sm_80+: FusedDequantMatMul.ForwardGateUpSwiGLUDown (SwiGLU in the
/// gate | up GEMM's epilogue, bit-identical); otherwise MatMulGroup, SwiGLU and MatMul run as the separate nodes did.
/// </summary>
public class GateUpSwiGLUDownOperator(OperatorRegistry reg) : IOnnxOperator
{
    public string OpType => "GateUpSwiGLUDown";
    public int[][] InferOutputShapes(int[][] inputs, Dictionary<string, object> attrs)
    {
        var o = (int[])inputs[0].Clone();
        o[^1] = inputs[3][^1];
        return new[] { o };
    }
    public void Execute(OnnxOpContext ctx)
    {
        var x = ctx.Inputs[0];
        int K = ctx.Inputs[1].Shape[0], Nff = ctx.Inputs[1].Shape[1], Nout = ctx.Inputs[3].Shape[1];
        int M = x.ElementCount / K;
        if (ctx.QuantizedWeights != null && reg.QuantizedWeightTypes != null && ctx.InputNames.Length == 4
            && ctx.QuantizedWeights.TryGetValue(ctx.InputNames[1], out var qg) && reg.QuantizedWeightTypes.TryGetValue(ctx.InputNames[1], out var tg)
            && ctx.QuantizedWeights.TryGetValue(ctx.InputNames[2], out var qu) && reg.QuantizedWeightTypes.TryGetValue(ctx.InputNames[2], out var tu)
            && ctx.QuantizedWeights.TryGetValue(ctx.InputNames[3], out var qd) && reg.QuantizedWeightTypes.TryGetValue(ctx.InputNames[3], out var td)
            && ctx.Inputs[2].Shape[0] == K && ctx.Inputs[2].Shape[1] == Nff && ctx.Inputs[3].Shape[0] == Nff
            && reg.FusedDequant.ForwardGateUpSwiGLUDown(x.Data, qg, tg, qu, tu, qd, td, ctx.Outputs[0].Data, M, K, Nff, Nout))
            return;
        // the separate nodes' path: gate | up, SwiGLU, down
        var shapeFf = (int[])x.Shape.Clone(); shapeFf[^1] = Nff;
        var g = ctx.Pool.Rent(shapeFf, "_gusd_g"); var u = ctx.Pool.Rent(shapeFf, "_gusd_u"); var s = ctx.Pool.Rent(shapeFf, "_gusd_s");
        try
        {
            OnnxOpContext Sub(SpawnDev.ILGPU.ML.Tensors.Tensor[] ins, string[] inNames, SpawnDev.ILGPU.ML.Tensors.Tensor[] outs) => new OnnxOpContext
            {
                Inputs = ins, Outputs = outs, Attributes = new Dictionary<string, object>(), Pool = ctx.Pool, Format = ctx.Format, InputNames = inNames,
                ConstantValues = ctx.ConstantValues, IsInputTainted = ctx.IsInputTainted, HostValues = ctx.HostValues, QuantizedWeights = ctx.QuantizedWeights,
                Registry = ctx.Registry, ScopeTensors = ctx.ScopeTensors, IntegerTensorNames = ctx.IntegerTensorNames,
            };
            string N(int i) => ctx.InputNames.Length == 4 ? ctx.InputNames[i] : "";
            reg.Resolve("MatMulGroup").Execute(Sub(new[] { x, ctx.Inputs[1], ctx.Inputs[2] }, new[] { N(0), N(1), N(2) }, new[] { g, u }));
            reg.Resolve("SwiGLU").Execute(Sub(new[] { g, u }, new[] { "", "" }, new[] { s }));
            reg.Resolve("MatMul").Execute(Sub(new[] { s, ctx.Inputs[3] }, new[] { "", N(3) }, new[] { ctx.Outputs[0] }));
        }
        finally { ctx.Pool.Return(g); ctx.Pool.Return(u); ctx.Pool.Return(s); }
    }
}

/// <summary>
/// GatherRowsGrad(dy [1, n, C], positions [n], like [1, T, C]) -> dx shaped like <c>like</c>: the gradient of Gather(like, positions, axis=1)
/// for DISTINCT positions (rows not gathered get zero).
/// </summary>
public class GatherRowsGradOperator(OperatorRegistry reg) : IOnnxOperator
{
    public string OpType => "GatherRowsGrad";
    public int[][] InferOutputShapes(int[][] inputs, Dictionary<string, object> attrs) => new[] { inputs[2] };
    public void Execute(OnnxOpContext ctx)
    {
        var dy = ctx.Inputs[0]; var pos = ctx.Inputs[1]; var like = ctx.Inputs[2];
        int C = like.Shape[^1];
        int rows = like.ElementCount / C, n = pos.ElementCount;
        reg.Backward.GatherRowsGrad(dy.Data, pos.Data, ctx.Outputs[0].Data, rows, n, C);
    }
}

/// <summary>SwiGLUGrad(g, u, dy) -> (dg, du) for SwiGLU(g, u) = silu(g) * u.</summary>
public class SwiGLUGradOperator(OperatorRegistry reg) : IOnnxOperator
{
    public string OpType => "SwiGLUGrad";
    public int[][] InferOutputShapes(int[][] inputs, Dictionary<string, object> attrs) => new[] { inputs[0], inputs[1] };
    public void Execute(OnnxOpContext ctx)
        => reg.Backward.SwiGLU(ctx.Inputs[0].Data, ctx.Inputs[1].Data, ctx.Inputs[2].Data, ctx.Outputs[0].Data, ctx.Outputs[1].Data,
            ctx.Outputs[0].ElementCount);
}

/// <summary>RoPEGrad(dy, [freq_factors]) -> dx: the adjoint rotation of RoPE with the same attributes and inputs.</summary>
public class RoPEGradOperator(OperatorRegistry reg) : IOnnxOperator
{
    public string OpType => "RoPEGrad";
    public int[][] InferOutputShapes(int[][] inputs, Dictionary<string, object> attrs) => new[] { inputs[0] };
    public void Execute(OnnxOpContext ctx)
    {
        var dy = ctx.Inputs[0];
        int headDim = dy.Shape[^1];
        int rows = dy.ElementCount / headDim;
        int rotaryDim = ctx.GetInt("rotary_dim", 0);
        if (rotaryDim <= 0) rotaryDim = headDim;
        // Optional 2nd input = the forward's per-pair frequency factors (llama 3.x long-context scaling), as RoPE takes them.
        int perPosition = ctx.GetInt("rows_per_position", 1); var ff = RoPEOperator.Factors(ctx, "RoPEGrad", rotaryDim, rows / perPosition);
        reg.Backward.RoPE(dy.Data, ctx.Outputs[0].Data, ff, rows, headDim, ctx.GetInt("kv_offset", 0), ctx.GetFloat("rope_base", 10000f),
            rotaryDim, ctx.GetInt("interleaved", 0) == 1, perPosition);
        RoPEOperator.Lengthen(reg, ctx, rows, headDim, rotaryDim, ctx.GetInt("kv_offset", 0), perPosition);
    }
}

/// <summary>
/// SoftmaxCrossEntropyLossGrad(scores [N..., C], labels [N...]) -> dscores, for ONNX SoftmaxCrossEntropyLoss with reduction=mean
/// and ignore_index (default -100): rows whose label is ignore_index get zero gradient and do not count in the mean.
/// </summary>
public class SoftmaxCrossEntropyLossGradOperator(OperatorRegistry reg) : IOnnxOperator
{
    public string OpType => "SoftmaxCrossEntropyLossGrad";
    public int[][] InferOutputShapes(int[][] inputs, Dictionary<string, object> attrs) => new[] { inputs[0] };
    public void Execute(OnnxOpContext ctx)
    {
        var scores = ctx.Inputs[0];
        if (ctx.GetString("reduction", "mean") != "mean")
            throw new NotSupportedException("SoftmaxCrossEntropyLossGrad: only reduction=mean");
        int C = scores.Shape[^1];
        int rows = scores.ElementCount / C;
        var scratch = ctx.Pool.Rent(new[] { 1 + rows }, "_ce_grad_stats");
        int ignore = ctx.Attributes.ContainsKey("ignore_index") ? ctx.GetInt("ignore_index", int.MinValue) : int.MinValue;   // ONNX: absent = none
        reg.Backward.SoftmaxCrossEntropy(scores.Data, ctx.Inputs[1].Data, ctx.Outputs[0].Data, scratch.Data, rows, C, ignore);
        ctx.Pool.Return(scratch);
    }
}

/// <summary>
/// FusedAttentionGrad(q, k, v, out, dout) -> (dq, dk, dv) for FusedAttention with the same attributes. Seq-major q/k/v/out only
/// (the layout GGUFGraphBuilder emits); no attention sinks.
/// </summary>
public class FusedAttentionGradOperator(OperatorRegistry reg) : IOnnxOperator
{
    public string OpType => "FusedAttentionGrad";
    public int[][] InferOutputShapes(int[][] inputs, Dictionary<string, object> attrs) => new[] { inputs[0], inputs[1], inputs[2] };
    public void Execute(OnnxOpContext ctx)
    {
        if (ctx.GetInt("seq_major_q", 0) != 1 || ctx.GetInt("seq_major_kv", 0) != 1 || ctx.GetInt("seq_major_out", 0) != 1)
            throw new NotSupportedException("FusedAttentionGrad: only the seq-major layout (seq_major_q/kv/out = 1)");
        if (ctx.GetFloat("score_cap", 0f) > 0f) throw new NotSupportedException("FusedAttentionGrad: training a model with capped attention scores (Gemma 2)");
        if (ctx.GetFloat("max_alibi_bias", 0f) > 0f) throw new NotSupportedException("FusedAttentionGrad: training a model whose attention scores fall with the distance (jina-bert-v2) is not built");
        if (ctx.GetInt("relative_extent", 0) > 0) throw new NotSupportedException("FusedAttentionGrad: training a model whose attention scores know the distance (Inkling 2)");
        var q = ctx.Inputs[0]; var k = ctx.Inputs[1];
        int heads = ctx.GetInt("n_heads", 0), hd = ctx.GetInt("head_dim", 0);
        if (heads <= 0 || hd <= 0) throw new NotSupportedException("FusedAttentionGrad: n_heads and head_dim attributes are required");
        int kvHeads = ctx.GetInt("n_kv_heads", heads);
        float scale = ctx.GetFloat("scale", 0f);
        var d = new BackwardKernels.AttnDims
        {
            Heads = heads, KvHeads = kvHeads, HeadDim = hd,
            SeqQ = q.ElementCount / (heads * hd), SeqKV = k.ElementCount / (kvHeads * hd),
            Causal = ctx.GetInt("causal", 1), Window = Math.Max(0, ctx.GetInt("window", 0)), KvOffset = ctx.GetInt("kv_offset", 0),
            Scale = scale > 0f ? scale : 1f / MathF.Sqrt(hd),
        };
        var stats = ctx.Pool.Rent(new[] { 2 * heads * d.SeqQ }, "_attn_grad_stats");
        reg.Backward.Attention(q.Data, k.Data, ctx.Inputs[2].Data, ctx.Inputs[3].Data, ctx.Inputs[4].Data,
            ctx.Outputs[0].Data, ctx.Outputs[1].Data, ctx.Outputs[2].Data, stats.Data, d);
        ctx.Pool.Return(stats);
    }
}
