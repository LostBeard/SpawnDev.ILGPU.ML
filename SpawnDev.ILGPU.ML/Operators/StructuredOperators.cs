using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.Tensors;

namespace SpawnDev.ILGPU.ML.Operators;

// ── MatMul ──

public partial class MatMulOperator(OperatorRegistry reg) : IOnnxOperator
{
    public string OpType => "MatMul";
    private static readonly bool ChecksBuffers = System.Environment.GetEnvironmentVariable("GGUF_MM_CHECK") == "1";
    public int[][] InferOutputShapes(int[][] inputs, Dictionary<string, object> attrs)
        => new[] { OutputShape(inputs[0], inputs[1]) };

    /// <summary>
    /// ONNX (numpy) MatMul output shape. Batch dims broadcast aligned from the RIGHT: [7,37] x [1,384,37,37] ->
    /// [1,384,7,37], [2,M,K] x [3,2,K,N] -> [3,2,M,N]. A rank-1 A is promoted to [1,K] and a rank-1 B to [K,1], and
    /// the promoted dim is REMOVED from the result: [S,K] x [K] -> [S], [K] x [K,N] -> [N], [K] x [K] -> [].
    /// </summary>
    /// <remarks>
    /// 🔴 The rank-1 rules are not a corner case. MEASURED 2026-11-08 on D-FINE-N (Riker, AssistZ): the box head's
    /// distribution integral is <c>MatMul(softmax [1200,33], project [33])</c> -> [1200]. Reading B's last dim as N
    /// gave [1200,33], the following Reshape(-1, 300, 4) turned the 33 into a batch, and the decoder failed two
    /// layers later at "MatMul: batch dims do not broadcast (a=[264,300,300], b=[8,300,16])" - 264 = 8 x 33.
    /// </remarks>
    public static int[] OutputShape(int[] a, int[] b)
    {
        if (a.Length == 0 || b.Length == 0)
            throw new InvalidOperationException($"MatMul: rank-0 operand (a=[{string.Join(",", a)}], b=[{string.Join(",", b)}]); ONNX requires rank >= 1.");
        var a2 = a.Length == 1 ? new[] { 1, a[0] } : a;
        var b2 = b.Length == 1 ? new[] { b[0], 1 } : b;
        var outShape = new List<int>(BroadcastBatch(a2, b2));
        if (a.Length > 1) outShape.Add(a2[^2]);
        if (b.Length > 1) outShape.Add(b2[^1]);
        return outShape.ToArray();
    }

    public void Execute(OnnxOpContext ctx)
    {
        var a = ctx.Inputs[0]; var b = ctx.Inputs[1];
        if (a.ElementCount == 0 || b.ElementCount == 0) { SumOfNothing(ctx.Outputs[0]); return; }
        // Rank-1 operands: A as [1, K], B as [K, 1] (see OutputShape). The output's ELEMENT layout is the same with or
        // without the promoted dim, so the kernels below write it unchanged.
        int M = a.Rank >= 2 ? a.Shape[^2] : 1;
        int K = a.Shape[^1];
        int N = b.Rank >= 2 ? b.Shape[^1] : 1;

        // FAIL LOUDLY on an undersized output view: every path below writes one float per
        // (input row x N) - (a.ElementCount/K) rows in total (= M*N rank-2, batch*M*N batched).
        // M/N come from the RUNTIME input shapes, but the output buffer was allocated from the
        // COMPILE-TIME shape; if a compiler bug pins the output smaller (e.g. the declared-
        // output -1 -> 1 override, 2026-06-12) the kernel silently corrupts pool memory past
        // the buffer - or traps, backend-dependent. Name the cause instead.
        long requiredOut = (long)(a.ElementCount / K) * N;
        if (ctx.Outputs[0].Data.Length < requiredOut)
            throw new InvalidOperationException(
                $"MatMul: output '{ctx.Outputs[0].Name ?? "?"}' view holds {ctx.Outputs[0].Data.Length} " +
                $"elements but the kernel writes {requiredOut} (a=[{string.Join(",", a.Shape)}], " +
                $"b=[{string.Join(",", b.Shape)}], M={M},K={K},N={N}). The output buffer was sized " +
                "from a stale/wrong compile-time shape - shape inference and runtime disagree.");

        // Quantized weight B — use the fused dequant kernel for its GGML type. The type
        // is MANDATORY: every GGML layout decodes differently, and decoding one as
        // another (the old hardcoded-Q4_0 behavior) produces silent garbage for every
        // K-quant model. The GGUF loader sets reg.QuantizedWeightTypes alongside the
        // byte views and only admits FusedDequantMatMul.Supports types.
        string? bName = ctx.InputNames.Length > 1 ? ctx.InputNames[1] : null;
        if (bName != null && ctx.QuantizedWeights != null
            && ctx.QuantizedWeights.TryGetValue(bName, out var qData))
        {
            if (reg.QuantizedWeightTypes == null
                || !reg.QuantizedWeightTypes.TryGetValue(bName, out var qType))
                throw new InvalidOperationException(
                    $"MatMul: quantized weight '{bName}' has no GGML type registered " +
                    "(OperatorRegistry.QuantizedWeightTypes). Refusing to guess a block " +
                    "layout - the loader must record the type with the bytes.");
            // DIAGNOSTIC (env GGUF_MM_CHECK=1): catch an undersized activation/output buffer (a recompile
            // that didn't resize) vs an in-kernel index bug — the M*K input / M*N output must fit.
            // Checks the PHYSICAL view lengths (Data.Length), not just shape-derived ElementCount:
            // Tensor.Shape is settable post-construction, so ElementCount can claim more elements
            // than the view actually backs — the exact blind spot that hid the 2026-06-12 recompile
            // fault (ElementCount said 20480, and the real problem was elsewhere entirely).
            if (ChecksBuffers
                && (a.Data.Length < (long)M * K || ctx.Outputs[0].Data.Length < (long)M * N))
                Console.WriteLine($"[MatMul-Q] BUFFER MISMATCH '{bName}': a.Data={a.Data.Length} (need M*K={(long)M * K}), " +
                    $"out.Data={ctx.Outputs[0].Data.Length} (need M*N={(long)M * N}), M={M},K={K},N={N}, " +
                    $"aShape=[{string.Join(",", a.Shape)}], outShape=[{string.Join(",", ctx.Outputs[0].Shape)}]");
            reg.FusedDequant.Forward(a.Data, qData, ctx.Outputs[0].Data, M, K, N, qType, null, ctx.InputNames[0]);
            return;
        }

        // FAIL LOUDLY before the F32 kernels: a ShapeOnly B (quantized weight whose floats never
        // exist) reaching this point means the quantized byte-view map was not wired into this
        // executor (e.g. a shape-recompiled executor constructed without quantizedWeights — the
        // gemma4 seq>1 CUDA illegal-access, 2026-06-12). Dispatching the empty view is a GPU
        // null-pointer read; this exception names the actual cause instead.
        if (!LowPWeightDispatch.IsLowP(b) && b.Data.Length < (long)K * N)
            throw new InvalidOperationException(
                $"MatMul: B '{bName ?? b.Name ?? "?"}' has no usable F32 data (view length {b.Data.Length}, " +
                $"needs K*N={(long)K * N}). " +
                (ctx.QuantizedWeights == null
                    ? "ctx.QuantizedWeights is NULL — this executor was constructed without the session's " +
                      "quantized byte-view map (shape-recompiled executor missing quantizedWeights?)."
                    : $"ctx.QuantizedWeights has {ctx.QuantizedWeights.Count} entries but not '{bName}'."));

        ExecuteDense(a, b, ctx.Outputs[0], M, K, N);
    }

    /// <summary>
    /// The F32 / native-low-p MatMul for any ONNX operand ranks (rank-1 A or B, broadcast batches, a shared 2-D B).
    /// Shared with <see cref="FusedScaledMatMulOperator"/> so the fused attention form cannot drift from MatMul.
    /// </summary>
    internal void ExecuteDense(Tensor a, Tensor b, Tensor c)
    {
        if (a.ElementCount == 0 || b.ElementCount == 0) { SumOfNothing(c); return; }
        int M = a.Rank >= 2 ? a.Shape[^2] : 1;
        int K = a.Shape[^1];
        int N = b.Rank >= 2 ? b.Shape[^1] : 1;
        ExecuteDense(a, b, c, M, K, N);
    }

    // rows and columns that have no values in common: a result with elements, all of them 0
    private Kernels.DenseRows? _denseRows;
    void SumOfNothing(Tensor c) { if (c.ElementCount > 0) reg.ElementWise.Fill(c.Data, c.ElementCount, 0f); }

    void ExecuteDense(Tensor a, Tensor b, Tensor c, int M, int K, int N)
    {
        // Native low-p weights: if B is a low-p-backed weight (Half/bf16/FP8, no float buffer), route to the
        // generic low-p-weight kernel (reads the native type, converts in-register, fp32 accumulate, no f32
        // temp). Activations (A) stay fp32. fp32 weights take the all-fp32 path.
        // Batch dims that differ between A and B (other than B being a plain 2-D weight) broadcast.
        if (b.Rank > 2 && !SameBatch(a.Shape, b.Shape))
        {
            if (LowPWeightDispatch.IsLowP(b))
                throw new NotSupportedException($"MatMul: broadcast batch with a low-precision B is not implemented " +
                    $"(a=[{string.Join(",", a.Shape)}], b=[{string.Join(",", b.Shape)}]).");
            BroadcastMatMul(a, b, c, M, K, N);
            return;
        }

        if (b.Rank <= 2)
        {
            // A rank-1 B is the [K, 1] weight of OutputShape: the same flattened-rows GEMM with N = 1. (It used to fall
            // to BatchedMatMul below, which strides B by K*N per batch entry and reads past a single vector.)
            // Shared 2-D weight (a Linear): flatten ALL of a's rows into M — [totalRows, K] @ [K, N]. Covers
            // a.Rank==2 (M unchanged) AND a.Rank>2 (batched activations = DAv3 multi-view num_images>1): the
            // extra batch is just more rows sharing ONE weight. Previously batched-A @ 2-D-B was routed to
            // BatchedMatMul, which strides the 2-D weight by batch and reads off its end → the multi-view qkv
            // Linear blew up to ~1e19. Flattening rows is the correct + zero-risk form (batch=1 → mRows==M).
            int mRows = K > 0 ? a.ElementCount / K : M;
            // an fp16 weight on a tensor-core card (12-22): two MMAs a step at fp32 accuracy, the weight read as it lies
            // a token's row, and the few rows of checked drafts: the tensor cores took 85 us for five rows times 2560 x 256 values, one row takes 13 (RTX 4070, Gemma 4 E4B has 84 of them)
            if (b.DType == TensorDataType.Float32 && mRows is >= 1 and <= Kernels.FusedDequantMatMul.RowsMax
                && (_denseRows ??= new Kernels.DenseRows(reg.Accelerator)).TryRun(a.Data, b.Data, c.Data, mRows, K, N)) return;
            if (b.DType == TensorDataType.Float16 && mRows is >= 1 and <= Kernels.DenseRows.MostRows16
                && (_denseRows ??= new Kernels.DenseRows(reg.Accelerator)).TryRun(a.Data, b.HalfData, c.Data, mRows, K, N)) return;
            if (b.DType == TensorDataType.BFloat16 && mRows is >= 1 and <= Kernels.DenseRows.MostRows16
                && (_denseRows ??= new Kernels.DenseRows(reg.Accelerator)).TryRun(a.Data, b.AsView<BFloat16>(), c.Data, mRows, K, N)) return;
            if (b.DType == TensorDataType.Float16 && reg.ConvGemm.SupportsLinearF16TensorCores(a.Data, b.HalfData, mRows, K, N))
                reg.ConvGemm.TryLinearF16TensorCores(a.Data, b.HalfData, reg.GetOrCreateZeroBias(N), c.Data, mRows, K, N);
            else if (LowPWeightDispatch.IsLowP(b)) LowPWeightDispatch.MatMul(reg.MatMul, a.Data, b, c.Data, mRows, K, N);
            // fp32 on a tensor-core card (12-08): the fp32-accurate tensor-core linear (activations and weights fp16 hi + lo, three MMAs a step) with a zero
            // bias; the SD 1.5 UNet's bias-less q / k / v projections were 24 ms of a 0.30 s 768 call on the kernel below
            else if (reg.ConvGemm.SupportsLinearF32TensorCores(mRows, K, N))
                reg.ConvGemm.LinearF32TensorCores(a.Data.SubView(0, (long)mRows * K), b.Data.SubView(0, (long)K * N), true, reg.GetOrCreateZeroBias(N), c.Data.SubView(0, (long)mRows * N), mRows, K, N);
            else reg.MatMul.MatMul(a.Data, b.Data, c.Data, mRows, K, N);
        }
        else
        {
            int batch = a.ElementCount / (M * K);
            if (LowPWeightDispatch.IsLowP(b))
                LowPWeightDispatch.BatchedMatMul(reg.MatMul, a.Data, b, c.Data, batch, M, K, N);
            else
                reg.MatMul.BatchedMatMul(a.Data, b.Data, c.Data, batch, M, K, N);
        }
    }
}

// ── MatMul broadcasting ──

public partial class MatMulOperator
{
    /// <summary>Right-aligned numpy broadcast of the batch dims (all but the last two) of two MatMul operands.</summary>
    public static int[] BroadcastBatch(int[] a, int[] b)
    {
        int ra = Math.Max(a.Length - 2, 0), rb = Math.Max(b.Length - 2, 0), r = Math.Max(ra, rb);
        var o = new int[r];
        for (int i = 0; i < r; i++)
        {
            int da = i - (r - ra) >= 0 ? a[i - (r - ra)] : 1;
            int db = i - (r - rb) >= 0 ? b[i - (r - rb)] : 1;
            if (da != db && da != 1 && db != 1)
                throw new InvalidOperationException($"MatMul: batch dims do not broadcast " +
                    $"(a=[{string.Join(",", a)}], b=[{string.Join(",", b)}]).");
            o[i] = da == 1 ? db : da;
        }
        return o;
    }

    static bool SameBatch(int[] a, int[] b)
    {
        int ra = Math.Max(a.Length - 2, 0), rb = Math.Max(b.Length - 2, 0);
        // Leading 1s do not change the layout: [1,H,M,K] x [H,K,N] is an equal batch.
        int pa = 0, pb = 0;
        while (pa < ra && a[pa] == 1) pa++;
        while (pb < rb && b[pb] == 1) pb++;
        if (ra - pa != rb - pb) return false;
        for (int i = 0; i < ra - pa; i++) if (a[pa + i] != b[pb + i]) return false;
        return true;
    }

    /// <summary>
    /// MatMul whose batch dims broadcast. B shared by every batch entry (all of its batch dims 1) is the
    /// flattened-rows GEMM; anything else goes to the strided broadcast kernel. Batch dims of size 1 in the
    /// output are dropped and adjacent dims that broadcast the same way are merged; past the kernel's three,
    /// the outer dims are walked one dispatch each.
    /// </summary>
    void BroadcastMatMul(Tensor a, Tensor b, Tensor c, int M, int K, int N)
    {
        int[] aS = a.Rank >= 2 ? a.Shape : new[] { 1, a.Shape[0] };
        int[] bS = b.Shape;
        var outB = BroadcastBatch(aS, bS);
        int r = outB.Length, ra = aS.Length - 2, rb = bS.Length - 2;

        // Contiguous per-dim strides of each operand's own batch, right-aligned onto the output batch;
        // 0 where the operand has size 1 (or no dim) and so broadcasts.
        var aStr = new long[r]; var bStr = new long[r];
        long sa = (long)M * K, sb = (long)K * N;
        for (int i = r - 1; i >= 0; i--)
        {
            int ia = i - (r - ra), ib = i - (r - rb);
            int da = ia >= 0 ? aS[ia] : 1, db = ib >= 0 ? bS[ib] : 1;
            aStr[i] = da == 1 ? 0 : sa; bStr[i] = db == 1 ? 0 : sb;
            sa *= da; sb *= db;
        }

        // Drop size-1 output dims; merge neighbours that broadcast alike (both strides contiguous-adjacent).
        var dims = new List<int>(); var sA = new List<long>(); var sB = new List<long>();
        for (int i = 0; i < r; i++)
        {
            if (outB[i] == 1) continue;
            int last = dims.Count - 1;
            if (last >= 0 && sA[last] == aStr[i] * outB[i] && sB[last] == bStr[i] * outB[i])
            {
                dims[last] *= outB[i];
                sA[last] = aStr[i]; sB[last] = bStr[i];
            }
            else { dims.Add(outB[i]); sA.Add(aStr[i]); sB.Add(bStr[i]); }
        }

        if (sB.All(v => v == 0) && sA.All(v => v != 0))
        {
            // B is one shared matrix and A is a dense batch: every row of A multiplies the same B.
            reg.MatMul.MatMul(a.Data, b.Data, c.Data, a.ElementCount / K, K, N);
            return;
        }
        // The kernel takes the innermost three batch dims; any further outer dims (rare: four or more batch
        // dims that broadcast differently from their neighbours) are walked here, one dispatch per outer index.
        int outer = Math.Max(dims.Count - 3, 0);
        var innerDims = dims.Skip(outer).ToArray();
        var innerA = sA.Skip(outer).Select(v => checked((int)v)).ToArray();
        var innerB = sB.Skip(outer).Select(v => checked((int)v)).ToArray();
        long innerOut = (long)innerDims.Aggregate(1, (x, y) => x * y) * M * N;
        int outerCount = dims.Take(outer).Aggregate(1, (x, y) => x * y);
        var oi = new int[outer];
        for (int o = 0; o < outerCount; o++)
        {
            for (int t = o, d = outer - 1; d >= 0; d--) { oi[d] = t % dims[d]; t /= dims[d]; }
            long aOff = 0, bOff = 0;
            for (int d = 0; d < outer; d++) { aOff += oi[d] * sA[d]; bOff += oi[d] * sB[d]; }
            reg.MatMul.BroadcastBatchedMatMul(a.Data.SubView(aOff, a.Data.Length - aOff), b.Data.SubView(bOff, b.Data.Length - bOff),
                c.Data.SubView(o * innerOut, innerOut),
                M, K, N, innerDims, innerA, innerB);
        }
    }
}

// ── Softmax ──

public class SoftmaxOperator(OperatorRegistry reg) : IOnnxOperator
{
    public string OpType => "Softmax";
    public int[][] InferOutputShapes(int[][] inputs, Dictionary<string, object> attrs)
        => new[] { inputs[0] };
    public void Execute(OnnxOpContext ctx)
    {
        int axis = ctx.GetInt("axis", -1);
        var shape = ctx.Inputs[0].Shape;
        if (axis < 0) axis += shape.Length;
        // Clamp axis to valid range when it exceeds rank (e.g., ONNX compiled axis=-1
        // stored as positive value from higher-rank context, but runtime tensor is lower rank).
        // Still throw for genuinely invalid shapes (zero-rank, zero-dim).
        if (shape.Length == 0 || shape.Any(d => d <= 0))
            throw new InvalidOperationException(
                $"Softmax: invalid shape [{string.Join(",", shape)}] (rank={shape.Length})");
        if (axis >= shape.Length) axis = shape.Length - 1;
        if (axis < 0) axis = 0;

        // Copy input to output first
        ctx.Outputs[0].Data.SubView(0, ctx.Inputs[0].ElementCount).CopyFrom(ctx.Inputs[0].Data.SubView(0, ctx.Inputs[0].ElementCount));

        // ONNX opset 13+: Softmax operates on a SINGLE axis.
        // For shape [A, B, C, D] with axis=2: softmax over C for each (A*B) × D combination.
        // We reshape to [outer, axisDim, inner] and run softmax on rows of size axisDim.
        int outer = 1; for (int i = 0; i < axis; i++) outer *= shape[i];
        int axisDim = shape[axis];
        int inner = 1; for (int i = axis + 1; i < shape.Length; i++) inner *= shape[i];

        if (ctx.GetInt(Onnx.OnnxOpsets.FromAxisOn, 0) != 0) { axisDim *= inner; inner = 1; }

        if (axisDim <= 0)
            throw new InvalidOperationException($"Softmax axis {axis} has dimension {axisDim} in shape [{string.Join(",", shape)}]. " +
                $"This indicates a shape inference bug upstream — a 0-dimension tensor should not reach Softmax.");

        if (inner == 1)
        {
            // Simple case: softmax over the last dim — standard row softmax
            reg.Softmax.Forward(ctx.Outputs[0].Data, outer, axisDim);
        }
        else
        {
            // General case: axis is not the last dim.
            // Transpose so axis becomes last: [outer, axisDim, inner] → [outer, inner, axisDim]
            // Then softmax over rows of axisDim, then transpose back.
            int totalElems = ctx.Inputs[0].ElementCount;
            var transposed = ctx.Pool.Rent(new[] { totalElems });

            // Transpose [outer, axisDim, inner] → [outer, inner, axisDim]
            // Input layout:  [o][a][i] at offset o*(axisDim*inner) + a*inner + i
            // Output layout: [o][i][a] at offset o*(inner*axisDim) + i*axisDim + a
            reg.Transpose.Transpose(ctx.Outputs[0].Data, transposed.Data,
                new[] { outer, axisDim, inner }, new[] { 0, 2, 1 });

            // Softmax over rows of axisDim (now contiguous)
            reg.Softmax.Forward(transposed.Data, outer * inner, axisDim);

            // Transpose back: [outer, inner, axisDim] → [outer, axisDim, inner]
            reg.Transpose.Transpose(transposed.Data, ctx.Outputs[0].Data,
                new[] { outer, inner, axisDim }, new[] { 0, 2, 1 });
            ctx.Pool.Return(transposed);
        }
    }
}

// ── RMSNormalization ──
//
// True RMSNorm (NO mean-centering): output = x / sqrt(mean(x^2) + eps) * weight.
// This is what every RMS decoder (llama/mistral/qwen/gemma via GGUF) needs. The 2-input
// "LayerNormalization" the GGUF builder used to emit routed to the MEAN-CENTERED LayerNorm
// kernel (wrong math) AND crashed reading the absent bias Inputs[2]; structural-only tests
// never executed it so it went unnoticed. The kernel (NormalizationKernels.RMSNorm) already
// existed unwrapped — this operator wires it.
//
//   inputs: x [..., C]    (required)
//           weight [C]    (optional — absent = WEIGHTLESS unit-gain, e.g. gemma4's V-norm)
//   attrs:  axis:i (default -1), epsilon:f (default 1e-6 — the RMS-decoder convention; gemma = 1e-6)
//           groups:i (default 1), ours: the last dimension in that many equal parts, each normed on its own (K2-Horizon)
//   out:    same shape as x
public class RMSNormOperator(OperatorRegistry reg) : IOnnxOperator
{
    public string OpType => "RMSNormalization";
    public int[][] InferOutputShapes(int[][] inputs, Dictionary<string, object> attrs)
        => new[] { inputs[0] };
    public void Execute(OnnxOpContext ctx)
        => RmsNormExecute.Run(reg, ctx, allowOptionalBias: false);
}

/// <summary>
/// Microsoft ONNX Runtime contrib op — mathematically identical to <c>RMSNormalization</c>
/// (no mean subtraction): <c>Y = (X / sqrt(Mean(X^2)+eps)) * scale [+ B]</c>.
/// Vision encoders (Florence / Phi / similar) export this name instead of the ONNX-standard
/// <c>RMSNormalization</c>. Optional bias (3rd input) is applied via <c>AddBias</c> after the norm.
/// </summary>
public class SimplifiedLayerNormalizationOperator(OperatorRegistry reg) : IOnnxOperator
{
    public string OpType => "SimplifiedLayerNormalization";
    public int[][] InferOutputShapes(int[][] inputs, Dictionary<string, object> attrs)
        => new[] { inputs[0] };
    public void Execute(OnnxOpContext ctx)
        => RmsNormExecute.Run(reg, ctx, allowOptionalBias: true);
}

/// <summary>Shared Execute body for <see cref="RMSNormOperator"/> and
/// <see cref="SimplifiedLayerNormalizationOperator"/>.</summary>
file static class RmsNormExecute
{
    public static void Run(OperatorRegistry reg, OnnxOpContext ctx, bool allowOptionalBias)
    {
        int axis = ctx.GetInt("axis", -1);
        float eps = ctx.GetFloat("epsilon", 1e-6f);
        var shape = ctx.Inputs[0].Shape;
        if (axis < 0) axis += shape.Length;
        int rows = 1; for (int i = 0; i < axis; i++) rows *= shape[i];
        int C = 1; for (int i = axis; i < shape.Length; i++) C *= shape[i];
        int whole = C, groups = Groups(ctx, C); rows *= groups; C /= groups;

        bool hasWeight = ctx.Inputs.Length > 1 && ctx.Inputs[1] != null;
        bool hasBias = allowOptionalBias && ctx.Inputs.Length > 2 && ctx.Inputs[2] != null;

        var outData = ctx.Outputs[0].Data;
        if (hasWeight)
            reg.Normalization.RMSNorm(ctx.Inputs[0].Data, outData, ctx.Inputs[1].Data, rows, C, eps, groups, hasBias || ctx.OutputNames.Length == 0 ? null : reg.FusedDequant.RoundsToo(ctx.OutputNames[0], outData, rows * C));
        else
            reg.Normalization.RMSNorm(ctx.Inputs[0].Data, outData, rows, C, eps);

        // ORT contrib SimplifiedLayerNormalization optional B: last-dim broadcast add.
        // AddBias is in-place on outData (separate dispatch from RMSNorm — no aliasing).
        if (hasBias)
            reg.ElementWise.AddBias(outData, ctx.Inputs[2].Data, (int)outData.Length, whole);
    }

    /// <summary>In how many equal parts a row of <paramref name="wide"/> values is normed, each part on its own (the attribute "groups"; 1 without it).</summary>
    public static int Groups(OnnxOpContext ctx, int wide)
    {
        int groups = ctx.GetInt("groups", 1); if (groups < 1 || wide % groups != 0) throw new InvalidDataException($"{ctx.OpType}: {wide} values cannot be normed in {groups} groups"); return groups;
    }
}

// ── AddRMSNorm (fused residual-add + RMSNorm) ──

/// <summary>Fused residual `Add` + `RMSNormalization`: inputs (a, b, [weight]); outputs (residual = a+b, normed =
/// rmsnorm(a+b)·weight). Replaces the Add→RMSNorm pair (2 graph nodes → 1; biggest on WebGPU dispatch overhead).
/// One cooperative pass on non-WebGL (reads a+b, writes both); WebGL falls back to ElementWise.Add + two-pass norm.</summary>
public class AddRMSNormOperator(OperatorRegistry reg) : IOnnxOperator
{
    public string OpType => "AddRMSNorm";
    public int[][] InferOutputShapes(int[][] inputs, Dictionary<string, object> attrs)
        => new[] { inputs[0], inputs[0] };   // residual + normed, both the input shape
    public void Execute(OnnxOpContext ctx)
    {
        float eps = ctx.GetFloat("epsilon", 1e-6f);
        int axis = ctx.GetInt("axis", -1);
        var a = ctx.Inputs[0]; var b = ctx.Inputs[1];
        var shape = a.Shape;
        if (axis < 0) axis += shape.Length;
        int rows = 1; for (int i = 0; i < axis; i++) rows *= shape[i];
        int C = 1; for (int i = axis; i < shape.Length; i++) C *= shape[i];
        int groups = RmsNormExecute.Groups(ctx, C); rows *= groups; C /= groups;
        bool hasWeight = ctx.Inputs.Length > 2 && ctx.Inputs[2] != null;
        var residual = ctx.Outputs[0].Data; var normed = ctx.Outputs[1].Data;
        var wView = hasWeight ? ctx.Inputs[2].Data : a.Data; // ignored by the fused path when hasWeight==0

        if (reg.Normalization.AddRMSNormFused(a.Data, b.Data, residual, normed, wView, rows, C, eps, hasWeight ? groups : 0,
                ctx.OutputNames.Length > 1 ? reg.FusedDequant.RoundsToo(ctx.OutputNames[1], normed, rows * C) : null))
            return;

        // WebGL / tiny-group fallback: residual = a+b, then the two-pass RMSNorm on residual.
        reg.ElementWise.Add(a.Data, b.Data, residual, a.ElementCount);
        if (hasWeight) reg.Normalization.RMSNorm(residual, normed, ctx.Inputs[2].Data, rows, C, eps, groups);
        else reg.Normalization.RMSNorm(residual, normed, rows, C, eps);
    }
}

// ── BatchNormalization ──

// ── Conv ──

public class ConvOperator(OperatorRegistry reg) : IOnnxOperator, IPrecisionAwareOperator
{
    public string OpType => "Conv";

    /// <summary>Resolve the 2D conv spatial params (stride, asymmetric pads [top,left,bottom,right], dilations)
    /// from ctx attributes + input/weight shapes. Shared by <see cref="Execute"/> and the precision-aware path so
    /// the SAME_UPPER/SAME_LOWER and asymmetric-pad logic has a single source of truth.</summary>
    internal static (int stride, int strideW, int padTop, int padLeft, int padBottom, int padRight, int dilationH, int dilationW)
        ResolveConv2DSpatialParams(OnnxOpContext ctx, int[] xShape, int[] wShape, DataFormat fmt)
    {
        // `stride` is the H (first spatial) stride, `strideW` the W one. They were collapsed to strides[0], so a
        // non-square stride like (2,1) - common in OCR/audio convs - computed the W axis with the H stride.
        var strides = ctx.GetInts("strides"); int stride = strides.Length > 0 ? strides[0] : 1;
        int strideW = strides.Length > 1 ? strides[1] : stride;
        // ONNX `pads` = [x1_begin, x2_begin, x1_end, x2_end] = [top, left, bottom, right] for 2D.
        // Stride-2 SAME convs export asymmetric pads like [0,0,1,1] — keep all four (collapsing shears the grid).
        var autoPad = ctx.Attributes.TryGetValue("auto_pad", out var ap) ? ap.ToString()! : "NOTSET";
        int padTop, padLeft, padBottom, padRight;
        if (autoPad == "SAME_UPPER" || autoPad == "SAME_LOWER")
        {
            int inH = xShape.Length >= 4 ? xShape[LayoutHelper.HeightAxis(fmt)] : (xShape.Length >= 3 ? xShape[2] : 1);
            int inW = xShape.Length >= 4 ? xShape[LayoutHelper.WidthAxis(fmt)] : 1;
            int kHa = wShape.Length >= 4 ? wShape[LayoutHelper.HeightAxis(fmt)] : (wShape.Length >= 3 ? wShape[2] : 1);
            int kWa = wShape.Length >= 4 ? wShape[LayoutHelper.WidthAxis(fmt)] : (wShape.Length >= 3 ? (wShape.Length > 3 ? wShape[3] : 1) : 1);
            var apart = ctx.GetInts("dilations"); int apartH = apart.Length > 0 ? apart[0] : 1, apartW = apart.Length > 1 ? apart[1] : apartH;      // a dilated kernel covers more, as InferOutputShapes counts it
            kHa = apartH * (kHa - 1) + 1; kWa = apartW * (kWa - 1) + 1;
            int padH = Math.Max(0, ((int)Math.Ceiling((double)inH / stride) - 1) * stride + kHa - inH);
            int padW = Math.Max(0, ((int)Math.Ceiling((double)inW / strideW) - 1) * strideW + kWa - inW);
            if (autoPad == "SAME_UPPER") { padTop = padH / 2; padBottom = padH - padH / 2; padLeft = padW / 2; padRight = padW - padW / 2; }
            else { padTop = padH - padH / 2; padBottom = padH / 2; padLeft = padW - padW / 2; padRight = padW / 2; }
        }
        else
        {
            var pads = ctx.GetInts("pads");
            padTop    = pads.Length > 0 ? pads[0] : 0;
            padLeft   = pads.Length > 1 ? pads[1] : 0;
            padBottom = pads.Length > 2 ? pads[2] : padTop;
            padRight  = pads.Length > 3 ? pads[3] : padLeft;
        }
        var dilationsAttr = ctx.GetInts("dilations");
        int dilationH = dilationsAttr.Length > 0 ? dilationsAttr[0] : 1;
        int dilationW = dilationsAttr.Length > 1 ? dilationsAttr[1] : dilationH;
        return (stride, strideW, padTop, padLeft, padBottom, padRight, dilationH, dilationW);
    }

    /// <summary>Precision-aware (F16) path: standard group-1 NCHW 2D Conv with a low-p activation input and an
    /// fp32 weight/bias → low-p output, double-accumulate, NO fp32 temp. Returns false (→ fp32 fallback) for any
    /// other case (Conv1D, depthwise, grouped, NHWC, fp16 weight, fp32 input).</summary>
    public bool TryExecuteHalf(OnnxOpContext ctx, PrecisionAwareInput[] inputs, HalfTensor output, Kernels.PrecisionAwareKernels pak)
    {
        // a folded BatchNorm is applied by Execute (fp32: the unfused BatchNorm had no low-precision path either)
        if (ctx.Attributes.ContainsKey(FusedBatchNormEpsilon)) return false;
        if (!TryExecuteHalfCore(ctx, inputs, output, pak)) return false;
        // a fused activation on the low-precision output, in place: declining here instead sent every Conv -> Relu of a mixed-precision graph back to fp32
        // (MixedPrecision_Executor_F16MatchesF32_AllBackends: the f16 working set stopped dropping)
        pak.ActivationInPlace<global::ILGPU.Half>(output.Data, output.ElementCount, ctx.GetInt(FusedActivation, Conv2DKernel.ActNone));
        return true;
    }

    private bool TryExecuteHalfCore(OnnxOpContext ctx, PrecisionAwareInput[] inputs, HalfTensor output, Kernels.PrecisionAwareKernels pak)
    {
        if (ctx.Format != DataFormat.NCHW) return false;
        if (inputs.Length < 2) return false;
        var xIn = inputs[0]; var wIn = inputs[1];
        // Activation input must be low-p; weight must be a Tensor (fp32 .Data OR fp16 .HalfData — both handled).
        if (!xIn.IsHalf || wIn.Float == null) return false;
        // This precision-aware path only handles an fp32 OR fp16 weight (pak.Conv2DHalfWeight is Half-typed).
        // A non-fp16 low-p weight (bf16/FP8) falls back to the main ConvOperator.Execute path, which routes it
        // natively via LowPWeightDispatch — so it stays native, just not on this F16-activation fast path.
        if (LowPWeightDispatch.IsLowP(wIn.Float) && !wIn.Float.IsHalf) return false;
        var xShape = xIn.Half!.Shape; var wShape = wIn.Float.Shape;
        if (xShape.Length != 4 || wShape.Length != 4) return false;

        int group = ctx.GetInt("group", 1);
        var (halfBatch, inC, inH, inW) = LayoutHelper.GetDims(xShape, ctx.Format);
        if (group == -1) group = inC;
        int outC = wShape[0];
        if (group != 1) return false;               // only standard (non-grouped, non-depthwise) here
        var (_, _, kH, kW) = LayoutHelper.GetWeightDims(wShape, ctx.Format);
        var (stride, strideW, padTop, padLeft, padBottom, padRight, dilationH, dilationW) =
            ResolveConv2DSpatialParams(ctx, xShape, wShape, ctx.Format);
        // The precision-aware kernels take one stride; a non-square one runs the fp32 path (exact, convert-around).
        if (strideW != stride) return false;

        // Bias: fp32 input[2] if present (and fp32 — fall back if it's a fp16-stored bias, which is rare/tiny),
        // else the shared zero-bias buffer.
        ArrayView1D<float, Stride1D.Dense> bias;
        if (inputs.Length > 2 && inputs[2].Float != null)
        {
            if (LowPWeightDispatch.IsLowP(inputs[2].Float!)) return false;   // any low-p bias has no fp32 Data — fall back to fp32 conv
            bias = inputs[2].Float!.Data;
        }
        else bias = reg.GetOrCreateZeroBias(outC);

        // The VAE loads most conv weights as fp16: a Tensor with IsHalf=true has an EMPTY .Data (fp32) and a
        // populated .HalfData. Route to the half-weight kernel; only genuinely fp32 weights use Conv2D<T>.
        if (wIn.Float.IsHalf && halfBatch == 1)
        {
            int gOutH = (inH + padTop + padBottom - (dilationH * (kH - 1) + 1)) / stride + 1, gOutW = (inW + padLeft + padRight - (dilationW * (kW - 1) + 1)) / strideW + 1;
            // Wasm: its CPU kernel (Conv2DKernel.WasmPacked.cs), not the implicit GEMM's 256-thread groups emulated on CPU workers (SD-Turbo 256x256: 293 of 303 s, run 249)
            if (gOutH > 0 && gOutW > 0 && reg.Conv2D.TryWasmPackedHalf(xIn.Half!.Data, wIn.Float.HalfData, bias, output.Data, inC, inH, inW, outC, kH, kW, stride, strideW,
                    padTop, padLeft, gOutH, gOutW, dilationH, dilationW))
                return true;
            if (gOutH > 0 && gOutW > 0 && reg.ConvGemm.Supports(1, inC, inH, inW, outC, kH, kW, gOutH, gOutW))
            {
                // implicit GEMM (tensor cores on CUDA, the tiled kernel elsewhere): about 10x the direct kernel below on a 512x512 VAE decode
                reg.ConvGemm.Run<global::ILGPU.Half>(xIn.Half!.Data, wIn.Float.HalfData, bias, output.Data, 1, inC, inH, inW, outC, kH, kW, stride, strideW,
                    padTop, padLeft, dilationH, dilationW, gOutH, gOutW);
                return true;
            }
        }
        if (!wIn.Float.IsHalf && halfBatch == 1 && !LowPWeightDispatch.IsLowP(wIn.Float))
        {
            int gOutH = (inH + padTop + padBottom - (dilationH * (kH - 1) + 1)) / stride + 1, gOutW = (inW + padLeft + padRight - (dilationW * (kW - 1) + 1)) / strideW + 1;
            if (gOutH > 0 && gOutW > 0 && reg.ConvGemm.SupportsExact(1, inC, inH, inW, outC, kH, kW, gOutH, gOutW))
            {
                // fp32 weights: split into two fp16 halves, two tiled GEMMs with fp32 activations (float precision)
                reg.ConvGemm.RunF32<global::ILGPU.Half>(xIn.Half!.Data, wIn.Float.Data, bias, output.Data, 1, inC, inH, inW, outC, kH, kW, stride, strideW,
                    padTop, padLeft, dilationH, dilationW, gOutH, gOutW);
                return true;
            }
        }
        if (wIn.Float.IsHalf)
            pak.Conv2DHalfWeight<global::ILGPU.Half>(xIn.Half!.Data, wIn.Float.HalfData, bias, output.Data,
                inC, inH, inW, outC, kH, kW, stride, padTop, padLeft, padBottom, padRight, dilationH, dilationW);
        else
            pak.Conv2D<global::ILGPU.Half>(xIn.Half!.Data, wIn.Float.Data, bias, output.Data,
                inC, inH, inW, outC, kH, kW, stride, padTop, padLeft, padBottom, padRight, dilationH, dilationW);
        return true;
    }
    /// <summary>A convolution over more than two dimensions, for each of them: stride, dilation, padding before it, length of the result.</summary>
    private static (int Stride, int Dilation, int Before, int Out)[] Volume(int[] x, int[] w, Dictionary<string, object> attrs)
    {
        int rank = x.Length - 2; if (rank > 3 || w.Length != x.Length) throw new NotSupportedException($"Conv of [{string.Join(",", x)}] with weights [{string.Join(",", w)}]: there are one to three spatial dimensions");
        int[] none = System.Array.Empty<int>(), strides = AttributeLists.Ints(attrs, "strides") ?? none, dilations = AttributeLists.Ints(attrs, "dilations") ?? none, pads = AttributeLists.Ints(attrs, "pads") ?? none;
        string auto = attrs.TryGetValue("auto_pad", out var a) ? a.ToString()! : "NOTSET"; var plan = new (int, int, int, int)[rank];
        for (int d = 0; d < rank; d++)
        {
            int size = x[2 + d], stride = strides.Length > d ? strides[d] : 1, dilation = dilations.Length > d ? dilations[d] : 1, covers = dilation * (w[2 + d] - 1) + 1, before = 0, after = 0;
            if (auto.StartsWith("SAME")) { int all = Math.Max(0, ((size + stride - 1) / stride - 1) * stride + covers - size); before = auto == "SAME_UPPER" ? all / 2 : all - all / 2; after = all - before; }
            else if (auto != "VALID" && pads.Length == 2 * rank) (before, after) = (pads[d], pads[rank + d]);
            plan[d] = (stride, dilation, before, Math.Max(0, size + before + after - covers + stride) / stride);
        }
        return plan;
    }

    public int[][] InferOutputShapes(int[][] inputs, Dictionary<string, object> attrs)
    {
        var x = inputs[0]; var w = inputs[1];
        if (x.Length >= 5) return new[] { Volume(x, w, attrs).Select(d => d.Out).Prepend(w[0]).Prepend(x[0]).ToArray() };
        var fmt = attrs.ContainsKey("_data_format") && attrs["_data_format"].ToString() == "NHWC"
            ? DataFormat.NHWC : DataFormat.NCHW;
        var strides = attrs.ContainsKey("strides") ? ((long[])attrs["strides"]).Select(s => (int)s).ToArray() : new[] { 1, 1 };
        var (_, xC_dim, xH_dim, xW_dim) = x.Length >= 4 ? LayoutHelper.GetDims(x, fmt) : (1, 1, 1, 1);
        var (wOutC, _, wKH, wKW) = w.Length >= 4 ? LayoutHelper.GetWeightDims(w, fmt) : (w[0], 1, w.Length > 2 ? w[2] : 1, w.Length > 3 ? w[3] : 1);
        int outC = wOutC;
        // TFLite-style depthwise (NHWC weight [1, kH, kW, inC]) lands here as wOutC=1.
        // Execute() detects depthwise via group==inC AND (outC==1 || group==outC) and
        // dispatches inC*outH*outW threads writing to the output buffer. Without this
        // override InferOutputShapes returns [N, outH, outW, 1] = inC-times-too-small
        // and the dispatch OOBs (Wasm trap; CUDA/CPU silent overrun). Fix: when group
        // attribute matches input channel count, treat as depthwise and report the
        // actual output channel count (= inC) so the buffer pool allocates the right
        // size.
        int groupAttr = attrs.ContainsKey("group")
            ? (int)((long)attrs["group"])
            : 1;
        // Resolve TFLite depthwise sentinel: group=-1 means group=inC (per ConvOperator.Execute).
        if (groupAttr == -1) groupAttr = xC_dim;
        if (groupAttr > 1 && groupAttr == xC_dim && (wOutC == 1 || wOutC == groupAttr))
            outC = xC_dim;

        // Handle auto_pad (SAME_UPPER/SAME_LOWER from TFLite models)
        string autoPad = attrs.ContainsKey("auto_pad") ? attrs["auto_pad"].ToString()! : "NOTSET";
        int[] pads;
        if (autoPad == "SAME_UPPER" || autoPad == "SAME_LOWER")
        {
            if (x.Length == 3)
            {
                int outL = (int)Math.Ceiling((double)x[2] / strides[0]);
                int apart = AttributeLists.Ints(attrs, "dilations") is { Length: > 0 } given ? given[0] : 1, padTotal = Math.Max(0, (outL - 1) * strides[0] + apart * (w[2] - 1) + 1 - x[2]);
                pads = new[] { padTotal / 2, padTotal - padTotal / 2 };
            }
            else
            {
                // Use layout-aware dims — x[2]/x[3] are H/W only in NCHW, not NHWC
                var sameDilations = attrs.ContainsKey("dilations") ? ((long[])attrs["dilations"]).Select(d => (int)d).ToArray() : new[] { 1, 1 };
                int sdH = sameDilations.Length > 0 ? sameDilations[0] : 1;
                int sdW = sameDilations.Length > 1 ? sameDilations[1] : sdH;
                int sameEffKH = sdH * (wKH - 1) + 1;
                int sameEffKW = sdW * (wKW - 1) + 1;
                int sH = strides[0], sW = strides.Length > 1 ? strides[1] : 1;
                int targetOutH = (int)Math.Ceiling((double)xH_dim / sH);
                int targetOutW = (int)Math.Ceiling((double)xW_dim / sW);
                int padH = Math.Max(0, (targetOutH - 1) * sH + sameEffKH - xH_dim);
                int padW = Math.Max(0, (targetOutW - 1) * sW + sameEffKW - xW_dim);
                pads = autoPad == "SAME_UPPER"
                    ? new[] { padH / 2, padW / 2, padH - padH / 2, padW - padW / 2 }
                    : new[] { padH - padH / 2, padW - padW / 2, padH / 2, padW / 2 };
            }
        }
        else
        {
            pads = attrs.ContainsKey("pads") ? ((long[])attrs["pads"]).Select(p => (int)p).ToArray() : new int[x.Length == 3 ? 2 : 4];
        }

        if (x.Length == 3)
        {
            int kL = w[2];
            var dilations = attrs.ContainsKey("dilations") ? ((long[])attrs["dilations"]).Select(d => (int)d).ToArray() : new[] { 1 };
            int dilation = dilations.Length > 0 ? dilations[0] : 1;
            int outL = (x[2] + (pads.Length >= 2 ? pads[0] + pads[1] : 0) - dilation * (kL - 1) - 1) / strides[0] + 1;
            return new[] { new[] { x[0], outC, outL } };
        }
        else
        {
            var (_, _, xH, xW) = LayoutHelper.GetDims(x, fmt);
            var dilations2d = attrs.ContainsKey("dilations") ? ((long[])attrs["dilations"]).Select(d => (int)d).ToArray() : new[] { 1, 1 };
            int dH = dilations2d.Length > 0 ? dilations2d[0] : 1;
            int dW = dilations2d.Length > 1 ? dilations2d[1] : dH;
            int effectiveKH = dH * (wKH - 1) + 1;
            int effectiveKW = dW * (wKW - 1) + 1;
            int outH = (xH + pads[0] + (pads.Length > 2 ? pads[2] : 0) - effectiveKH) / strides[0] + 1;
            int outW = (xW + (pads.Length > 1 ? pads[1] : 0) + (pads.Length > 3 ? pads[3] : 0) - effectiveKW) / (strides.Length > 1 ? strides[1] : 1) + 1;
            return fmt == DataFormat.NHWC
                ? new[] { new[] { x[0], outH, outW, outC } }
                : new[] { new[] { x[0], outC, outH, outW } };
        }
    }
    /// <summary>
    /// Attribute GraphOptimizer's "convbn" pass sets on a Conv that absorbed the BatchNormalization after it: the BatchNorm's epsilon. Such a Conv has seven inputs,
    /// [X, W, B (or none), scale, beta, mean, var], and writes the BatchNorm's output.
    /// </summary>
    internal const string FusedBatchNormEpsilon = "_bn_epsilon";

    /// <summary>Test switch: run every fused Conv + BatchNorm through the unfolded path (convolution, then BatchNorm), the one half and low-precision weights take.</summary>
    internal static bool ForceBatchNormUnfolded;

    /// <summary>
    /// Attribute GraphOptimizer's "convact" pass sets on a Conv that absorbed the Relu / Clip(0, 6) after it: the activation code (<see cref="Conv2DKernel.ActRelu"/>,
    /// <see cref="Conv2DKernel.ActRelu6"/>). The NCHW direct, implicit-GEMM and depthwise kernels apply it in their stores; every other path applies it in place after.
    /// </summary>
    internal const string FusedActivation = "_activation";

    /// <summary>Test switch: apply a fused activation as a separate in-place pass after every convolution (the path the kernels without the epilogue take).</summary>
    internal static bool ForceActivationInPlace;

    [ThreadStatic] private static bool t_activationApplied;     // set by the kernel paths that applied the activation in their stores (ExecuteCore is synchronous)

    public void Execute(OnnxOpContext ctx)
    {
        int act = ctx.GetInt(FusedActivation, Conv2DKernel.ActNone);
        if (ctx.Attributes.TryGetValue(FusedBatchNormEpsilon, out var epsObj) && ctx.Inputs.Length >= 7)
        {
            ExecuteWithBatchNorm(ctx, Convert.ToSingle(epsObj), act);
            return;
        }
        RunConv(ctx, act);
    }

    // the convolution with its activation: in the kernel's stores where it can, else one in-place pass after
    private void RunConv(OnnxOpContext ctx, int act)
    {
        t_activationApplied = false;
        ExecuteCore(ctx, ForceActivationInPlace ? Conv2DKernel.ActNone : act);
        if (act != Conv2DKernel.ActNone && !t_activationApplied) reg.Conv2D.ApplyActivationInPlace(ctx.Outputs[0].Data, act);
    }

    // Conv + BatchNorm. fp32 weights in the ONNX layout: the BatchNorm is folded into the weight (in place, once) and a folded bias, so the convolution alone gives the BatchNorm's
    // output. Anything else (half or low-precision weights, a channel-last layout): the convolution into a temporary, then the BatchNorm, as the unfused graph did.
    private void ExecuteWithBatchNorm(OnnxOpContext ctx, float eps, int act)
    {
        var w = ctx.Inputs[1];
        int outC = w.Shape[0];
        if (!ForceBatchNormUnfolded && !w.IsHalf && !LowPWeightDispatch.IsLowP(w) && ctx.Format == DataFormat.NCHW && w.Shape.Length >= 3 && w.Data.Length == w.ElementCount)
        {
            (MemoryBuffer, long) key = (((IArrayView)w.Data.BaseView).Buffer!, ((IContiguousArrayView)w.Data.BaseView).IndexInBytes);
            if (!reg.FoldedConvBias.TryGetValue(key, out var folded))
            {
                folded = reg.Accelerator.Allocate1D<float>(outC);
                var bias = ctx.Inputs[2]?.Data ?? reg.GetOrCreateZeroBias(outC);
                reg.Normalization.FoldBatchNormIntoConv(w.Data, bias, folded.View, ctx.Inputs[3].Data, ctx.Inputs[4].Data, ctx.Inputs[5].Data, ctx.Inputs[6].Data, outC, eps);
                reg.FoldedConvBias[key] = folded;
            }
            ctx.Inputs[2] = new Tensor(folded.View, new[] { outC });
            RunConv(ctx, act);
            return;
        }
        var output = ctx.Outputs[0];
        var tmp = ctx.Pool.Rent(output.Shape);
        try
        {
            ctx.Outputs[0] = tmp;
            ExecuteCore(ctx, Conv2DKernel.ActNone);                          // the activation comes after the BatchNorm, not in the convolution
        }
        finally { ctx.Outputs[0] = output; }
        var shape = output.Shape;
        var (N, C, _, _) = shape.Length >= 4 ? LayoutHelper.GetDims(shape, ctx.Format) : (shape[0], shape.Length > 1 ? shape[1] : 1, 1, 1);
        reg.Normalization.BatchNorm(tmp.Data, output.Data, ctx.Inputs[3].Data, ctx.Inputs[4].Data, ctx.Inputs[5].Data, ctx.Inputs[6].Data, N, C, output.ElementCount / (N * C), eps);
        ctx.Pool.Return(tmp);
        reg.Conv2D.ApplyActivationInPlace(output.Data, act);
    }

    private void ExecuteCore(OnnxOpContext ctx, int act)
    {
        var x = ctx.Inputs[0]; var w = ctx.Inputs[1];
        if (x.Shape.Length >= 5)
        {
            var plan = Volume(x.Shape, w.Shape, ctx.Attributes); int groups = ctx.GetInt("group", 1); if (groups < 1 || x.Shape[1] % groups != 0 || w.Shape[0] % groups != 0 || w.Shape[1] != x.Shape[1] / groups) throw new InvalidDataException($"Conv of [{string.Join(",", x.Shape)}] with weights [{string.Join(",", w.Shape)}] in {groups} groups");
            if (LowPWeightDispatch.IsLowP(w)) throw new NotSupportedException($"Conv over three dimensions with {w.DType} weights");
            reg.ConvND.Forward(x.Data, w.Data, ctx.Inputs.Length > 2 && ctx.Inputs[2] != null ? ctx.Inputs[2].Data : reg.GetOrCreateZeroBias(w.Shape[0]), ctx.Outputs[0].Data, x.Shape[0], x.Shape[1], w.Shape[0], groups, x.Shape[2..], plan.Select(d => d.Out).ToArray(), w.Shape[2..],
                plan.Select(d => d.Stride).ToArray(), plan.Select(d => d.Dilation).ToArray(), plan.Select(d => d.Before).ToArray());
            return;
        }
        var fmt = ctx.Format;
        var (stride, strideW, padTop, padLeft, padBottom, padRight, dilationH, dilationW) =
            ResolveConv2DSpatialParams(ctx, x.Shape, w.Shape, fmt);
        int pad = padTop; // Conv1D below uses the (symmetric) begin pad
        int group = ctx.GetInt("group", 1);
        var (_, inC_from_x, _, _) = x.Shape.Length >= 4 ? LayoutHelper.GetDims(x.Shape, fmt) : (1, x.Shape.Length > 1 ? x.Shape[1] : 1, 1, 1);
        // group = -1 is the TFLite depthwise sentinel — resolve to inC
        if (group == -1) group = inC_from_x;
        int outC = w.Shape[0];

        // f16 weights are wired only for the standard NCHW group-1 2D Conv path so far. The loader gates
        // which fp16 weights load as half (only those whose consumer is half-capable), so this should never
        // fire — it's a hard guard so a half weight can't silently reach a path with no half kernel (its
        // float Data is empty). Add depthwise/NHWC/grouped/Conv1D half kernels to widen this.
        if (LowPWeightDispatch.IsLowP(w) && (group != 1 || fmt != DataFormat.NCHW || x.Shape.Length != 4))
            throw new NotSupportedException(
                $"low-p ({w.DType}) Conv weight reached an unsupported path (group={group}, fmt={fmt}, rank={x.Shape.Length}); " +
                "only standard NCHW group-1 2D Conv has a low-p-weight kernel so far.");

        // Always provide a valid bias buffer (zero-filled if no bias input)
        ArrayView1D<float, Stride1D.Dense> bias;
        if (ctx.Inputs.Length > 2 && ctx.Inputs[2] != null)
        {
            bias = ctx.Inputs[2].Data;
        }
        else
        {
            // Cached zero-bias buffer per outC, owned by the OperatorRegistry.
            // Was: AllocatePermanent on every call — leaked one buffer per biasless-Conv invocation.
            // One filter a channel with the weights as [1, height, width, channels]: outC is 1 there, and the kernel reads a bias for every channel.
            bias = reg.GetOrCreateZeroBias(Math.Max(outC, group));
        }

        // (Debug diagnostics removed)

        if (x.Shape.Length == 3)
        {
            // Conv1D: [N, C, L]
            int inC = x.Shape[1]; int inL = x.Shape[2];
            int kL = w.Shape[2];
            var dilations = ctx.GetInts("dilations"); int dilation = dilations.Length > 0 ? dilations[0] : 1;
            reg.Conv1D.Forward(x.Data, w.Data, bias, ctx.Outputs[0].Data,
                inC, inL, outC, kL, stride, pad, dilation, group, x.Shape[0], ctx.Outputs[0].Shape[^1]);
        }
        else
        {
            // Conv2D: layout-aware dim extraction (batchN = num images/views — DAv3 multi-view feeds N>1)
            var (batchN, inC, inH, inW) = LayoutHelper.GetDims(x.Shape, fmt);
            var (_, _, kH, kW) = LayoutHelper.GetWeightDims(w.Shape, fmt);

            if (group == inC && (group == outC || outC == 1))
            {
                // Depthwise conv
                if (fmt == DataFormat.NHWC)
                    reg.Conv2D.ForwardDepthwiseNHWCPadded(x.Data, w.Data, bias, ctx.Outputs[0].Data,
                        inC, inH, inW, kH, kW, stride, padTop, padLeft, padBottom, padRight, dilationH, dilationW, batchN, strideW);
                else
                {
                    reg.Conv2D.ForwardDepthwisePadded(x.Data, w.Data, bias, ctx.Outputs[0].Data,
                        inC, inH, inW, kH, kW, stride, padTop, padLeft, padBottom, padRight, dilationH, dilationW, batchN, strideW, act);
                    t_activationApplied = act != Conv2DKernel.ActNone;   // only an activation it was given counts as applied
                }
            }
            else if (group == 1)
            {
                if (fmt == DataFormat.NHWC)
                    reg.Conv2D.ForwardNHWCPadded(x.Data, w.Data, bias, ctx.Outputs[0].Data,
                        inC, inH, inW, outC, kH, kW, stride, padTop, padLeft, padBottom, padRight, dilationH, dilationW, batchN, strideW);
                // Wasm: its CPU kernel on this conv's weights widened, not the implicit GEMM's emulated 256-thread groups (SD-Turbo 256x256 on Wasm: these convolutions
                // were 291 of the picture's 304 s, run 250)
                else if (w.IsHalf && ctx.Outputs[0].Shape.Length == 4 && reg.Conv2D.TryWasmPackedHalfWeight(x.Data, w.HalfData, bias, ctx.Outputs[0].Data, batchN, inC, inH, inW,
                    outC, kH, kW, stride, strideW, padTop, padLeft, ctx.Outputs[0].Shape[2], ctx.Outputs[0].Shape[3], dilationH, dilationW)) { }
                else if (w.IsHalf && ctx.Outputs[0].Shape.Length == 4 && reg.ConvGemm.Supports(batchN, inC, inH, inW, outC, kH, kW, ctx.Outputs[0].Shape[2], ctx.Outputs[0].Shape[3]))
                    reg.ConvGemm.Run<float>(x.Data, w.HalfData, bias, ctx.Outputs[0].Data, batchN, inC, inH, inW, outC, kH, kW, stride, strideW,
                        padTop, padLeft, dilationH, dilationW, ctx.Outputs[0].Shape[2], ctx.Outputs[0].Shape[3]);
                // fp32 activations and fp32 weights take ForwardPadded's implicit GEMM, not Conv2DGemm.RunF32 (removed here 2026-11-25). MEASURED, RTX 4070, one backend at a time,
                // Conv_DirectVsTiled_Crossover over MobileNetV2's 1x1, ResNet 3x3 and SD-VAE-sized 3x3 convolutions: ForwardPadded as fast or faster on CUDA, OpenCL and WebGPU
                // (512->512 at 64x64: 4.25 / 3.71 / 4.37 ms against 4.91 / 4.02 / 5.68), the one exception 320->1280 at 7x7 by 0.1 ms on the desktop. And RunF32's 308 KB
                // TiledGemm shader was 3.9 s of Chrome's cold compile: MobileNetV2's first run in the browser 2388 -> 907 ms, its second 94 -> 30 ms.
                // fp32 weights on a tensor-core card (12-08): Conv2DGemm.RunF32TensorCores, fp16 hi + lo activations AND weights, three MMAs a step: fp32 accuracy.
                // The direct kernel below was the SD 1.5 ONNX export's whole conv cost (its VAE 3.1x slower than the fp16-weight export's tensor-core convs).
                else if (!w.IsHalf && !LowPWeightDispatch.IsLowP(w) && ctx.Outputs[0].Shape.Length == 4
                    && reg.ConvGemm.SupportsF32TensorCores(batchN, inC, inH, inW, outC, kH, kW, ctx.Outputs[0].Shape[2], ctx.Outputs[0].Shape[3]))
                    reg.ConvGemm.RunF32TensorCores<float>(x.Data, w.Data, bias, ctx.Outputs[0].Data, batchN, inC, inH, inW, outC, kH, kW, stride, strideW,
                        padTop, padLeft, dilationH, dilationW, ctx.Outputs[0].Shape[2], ctx.Outputs[0].Shape[3]);
                else if (LowPWeightDispatch.IsLowP(w)) // native low-p weight (NCHW group-1) -> generic low-p kernel, fp32 accumulate
                    LowPWeightDispatch.Conv2DPadded(reg.Conv2D, x.Data, w, bias, ctx.Outputs[0].Data,
                        inC, inH, inW, outC, kH, kW, stride, padTop, padLeft, padBottom, padRight, dilationH, dilationW, batchN, strideW);
                else
                {
                    reg.Conv2D.ForwardPadded(x.Data, w.Data, bias, ctx.Outputs[0].Data,
                        inC, inH, inW, outC, kH, kW, stride, padTop, padLeft, padBottom, padRight, dilationH, dilationW, batchN, strideW, act);
                    t_activationApplied = act != Conv2DKernel.ActNone;   // only an activation it was given counts as applied
                }
            }
            else if (group > 1 && inC % group == 0 && outC % group == 0)
            {
                // General grouped convolution: split into groups, conv each, concat
                if (fmt == DataFormat.NHWC) throw new NotSupportedException($"Conv with group={group} and the channels last: a group is no slice of the picture there; transpose it");
                int inCPerGroup = inC / group;
                int outCPerGroup = outC / group;
                // Per IMAGE as well as per group: a group's channels are contiguous only within one image, so the
                // group slices below covered image 0 alone and left the rest of a batch unwritten.
                int outHW = ctx.Outputs[0].Shape[2] * ctx.Outputs[0].Shape[3];
                for (int b = 0; b < batchN; b++)
                for (int g = 0; g < group; g++)
                {
                    int inOffset = (b * inC + g * inCPerGroup) * inH * inW;
                    int wOffset = g * outCPerGroup * inCPerGroup * kH * kW;
                    int outOffset = (b * outC + g * outCPerGroup) * outHW;
                    // Use standard conv for each group slice
                    reg.Conv2D.ForwardPadded(
                        x.Data.SubView(inOffset, inCPerGroup * inH * inW),
                        w.Data.SubView(wOffset, outCPerGroup * inCPerGroup * kH * kW),
                        bias.SubView(g * outCPerGroup, outCPerGroup),
                        ctx.Outputs[0].Data.SubView(outOffset, outCPerGroup * ctx.Outputs[0].Shape[2] * ctx.Outputs[0].Shape[3]),
                        inCPerGroup, inH, inW, outCPerGroup, kH, kW, stride, padTop, padLeft, padBottom, padRight, dilationH, dilationW, 1, strideW);
                }
            }
            else
            {
                // Group doesn't evenly divide channels — likely shape inference error
                throw new NotSupportedException($"Conv with group={group} (inC={inC}, outC={outC}) not supported — group must divide both inC and outC");
            }
        }
    }
}

// ── ConvTranspose ──

// ── Pooling ──

public class GlobalAvgPoolOperator(OperatorRegistry reg) : IOnnxOperator
{
    public string OpType => "GlobalAveragePool";
    public int[][] InferOutputShapes(int[][] inputs, Dictionary<string, object> attrs)
    {
        var s = inputs[0];
        var fmt = attrs.ContainsKey("_data_format") && attrs["_data_format"].ToString() == "NHWC"
            ? DataFormat.NHWC : DataFormat.NCHW;
        var (n, c, _, _) = s.Length >= 4 ? LayoutHelper.GetDims(s, fmt) : (s[0], s.Length > 1 ? s[1] : 1, 1, 1);
        return fmt == DataFormat.NHWC
            ? new[] { new[] { n, 1, 1, c } }
            : new[] { new[] { n, c, 1, 1 } };
    }
    public void Execute(OnnxOpContext ctx)
    {
        var s = ctx.Inputs[0].Shape;
        var (N, C, _, _) = s.Length >= 4 ? LayoutHelper.GetDims(s, ctx.Format)
            : (s[0], s.Length > 1 ? s[1] : 1, 1, 1);
        int spatial = ctx.Inputs[0].ElementCount / (N * C);
        reg.Pooling.GlobalAvgPool(ctx.Inputs[0].Data, ctx.Outputs[0].Data, N, C, spatial);
    }
}

// ── Gather ──

public class GatherOperator(OperatorRegistry reg) : IOnnxOperator
{
    public string OpType => "Gather";
    public int[][] InferOutputShapes(int[][] inputs, Dictionary<string, object> attrs)
    {
        // ONNX Gather spec: output shape = data.shape[:axis] + indices.shape + data.shape[axis+1:]
        var dataShape = inputs[0];
        var idxShape = inputs[1];
        int axis = attrs.ContainsKey("axis") ? Convert.ToInt32(attrs["axis"]) : 0;
        if (axis < 0) axis += dataShape.Length;
        // Clamp axis for rank-1 tensors (constant-folded Shape→Gather chains)
        if (axis >= dataShape.Length) axis = Math.Max(0, dataShape.Length - 1);

        // For multi-dimensional data with single-element [1] indices, treat the index
        // as scalar [] to avoid adding an extra dimension. This is critical for:
        // - Token extraction: Gather(data=[1,seq,hidden], idx=[0], axis=1) → [1,hidden] not [1,1,hidden]
        // - Attention reshaping: prevents 5D shapes like [1,1,257,257,0] from cascading
        // Shape extraction on 1D vectors (axis=0 on [N]) keeps [1] for Concat compatibility.
        var effectiveIdxShape = (dataShape.Length > 1 && idxShape.Length == 1 && idxShape[0] == 1)
            ? Array.Empty<int>() : idxShape;

        var outShape = new List<int>();
        // Dims before axis
        for (int i = 0; i < axis; i++) outShape.Add(dataShape[i]);
        // Index shape dims (replaces the gathered axis)
        foreach (var d in effectiveIdxShape) outShape.Add(d);
        // Dims after axis
        for (int i = axis + 1; i < dataShape.Length; i++) outShape.Add(dataShape[i]);

        return new[] { outShape.ToArray() };
    }
    public void Execute(OnnxOpContext ctx)
    {
        if (ctx.Inputs.Length < 2)
            throw new InvalidOperationException($"Gather requires 2 inputs, got {ctx.Inputs.Length}");

        var data = ctx.Inputs[0]; var indices = ctx.Inputs[1];
        int rawAxis = ctx.GetInt("axis", 0);
        int axis = rawAxis < 0 ? rawAxis + data.Shape.Length : rawAxis;
        // Clamp axis for constant-folded tensors: Shape→Gather chains produce rank-1
        // vectors where the original axis referenced a higher-rank tensor's dimension.
        // The constant-folded result is flat, so axis must be 0.
        if (axis >= data.Shape.Length)
            axis = 0;

        // Quantized table (GGUF embedding lookup) — fused dequant-Gather keeps the
        // table COMPRESSED in GPU memory and decodes only the gathered rows in-register.
        // Never expand a quantized embedding table to F32 (VRAM blow-up) and never
        // CPU-dequantize it (interpreted Blazor WASM cannot afford the pass).
        string? dataName = ctx.InputNames.Length > 0 ? ctx.InputNames[0] : null;
        if (dataName != null && ctx.QuantizedWeights != null
            && ctx.QuantizedWeights.TryGetValue(dataName, out var qTable))
        {
            if (reg.QuantizedWeightTypes == null
                || !reg.QuantizedWeightTypes.TryGetValue(dataName, out var qType))
                throw new InvalidOperationException(
                    $"Gather: quantized table '{dataName}' has no GGML type registered " +
                    "(OperatorRegistry.QuantizedWeightTypes).");
            if (axis != 0 || data.Shape.Length != 2)
                throw new NotSupportedException(
                    $"Gather on a quantized table supports axis=0 over a 2-D [rows, rowLength] " +
                    $"table only (embedding lookup); got axis={axis}, rank={data.Shape.Length}.");

            int rows = data.Shape[0];
            int rowLength = data.Shape[1];
            int numIdx = indices.ElementCount;

            // Indices may be a runtime GPU tensor (token IDs) or pre-read constants;
            // constants go through a small GPU upload (CopyFromCPU = immediate
            // writeBuffer, safe) so ONE kernel serves both.
            var idxConst = ctx.TryGetInputValues(1);
            var idxView = indices.Data;
            if (idxConst != null)
            {
                var idxTensor = ctx.Pool.Rent(new[] { numIdx }, "gather_idx_const");
                idxTensor.Data.CopyFromCPU(idxConst);
                idxView = idxTensor.Data;
            }
            reg.FusedDequantGather.GatherAxis0(qTable, idxView, ctx.Outputs[0].Data,
                numIdx, rowLength, rows, qType);
            return;
        }

        // FAIL LOUDLY before the F32 paths: a ShapeOnly data tensor (quantized table whose floats
        // never exist) here means the quantized byte-view map was not wired into this executor —
        // same failure class as the MatMul guard above. Every path below reads data.Data.
        if (data.Data.Length < data.ElementCount)
            throw new InvalidOperationException(
                $"Gather: data '{dataName ?? data.Name ?? "?"}' has no usable F32 data (view length " +
                $"{data.Data.Length}, shape [{string.Join(",", data.Shape)}] = {data.ElementCount} elements). " +
                (ctx.QuantizedWeights == null
                    ? "ctx.QuantizedWeights is NULL — this executor was constructed without the session's " +
                      "quantized byte-view map (shape-recompiled executor missing quantizedWeights?)."
                    : $"ctx.QuantizedWeights has {ctx.QuantizedWeights.Count} entries but not '{dataName}'."));

        // Get index values from pre-read constants (avoids GPU→CPU readback)
        var idxFloats = ctx.TryGetInputValues(1);
        if (idxFloats == null && axis == 0)
        {
            // GPU-side Gather: indices are runtime tensors on GPU (e.g., NLP token IDs).
            // Use float-index kernel that casts to int inside the GPU kernel.
            int numIdx = indices.ElementCount;
            int innerSize = 1;
            for (int i = 1; i < data.Shape.Length; i++) innerSize *= data.Shape[i];
            int dataRows = data.Shape[0];
            if (numIdx <= 0 || innerSize <= 0)
                throw new InvalidOperationException($"Gather axis=0 invalid dims: numIdx={numIdx} innerSize={innerSize} dataRows={dataRows} data=[{string.Join(",", data.Shape)}] indices=[{string.Join(",", indices.Shape)}] output=[{string.Join(",", ctx.Outputs[0].Shape)}]");
            reg.Gather.GatherAxis0Float(data.Data, indices.Data, ctx.Outputs[0].Data,
                numIdx, innerSize, dataRows);
            return;
        }
        else if (idxFloats == null)
        {
            // Non-axis-0: use GPU kernel with runtime indices
            int numIdx = indices.ElementCount;
            int axisSize = data.Shape[axis];
            int innerSize = 1;
            for (int i = axis + 1; i < data.Shape.Length; i++) innerSize *= data.Shape[i];
            int outerSize = 1;
            for (int i = 0; i < axis; i++) outerSize *= data.Shape[i];
            reg.Gather.GatherGenericFloat(data.Data, indices.Data, ctx.Outputs[0].Data,
                numIdx, innerSize, outerSize, axisSize);
            return;
        }

        int numIdx2 = idxFloats.Length;
        int innerSize2 = 1;
        for (int i = axis + 1; i < data.Shape.Length; i++) innerSize2 *= data.Shape[i];
        int outerSize2 = 1;
        for (int i = 0; i < axis; i++) outerSize2 *= data.Shape[i];
        int axisSize2 = data.Shape[axis];

        // Constant-indices path: use the fused GPU Gather kernel rather than a
        // CPU-side loop dispatching one Scale per (outer, idx) pair. The
        // existing per-pair loop pays Wasm worker-pool round-trip overhead per
        // call and accumulates to >440s for a single Gather node in DA3-Small's
        // depth head (node 2541 /head/Gather_57, identified via the
        // BREAK_AT-based bisection 2026-05-05). The indices tensor is already
        // GPU-resident on .Data; dispatch one parallel kernel covering all
        // outer*numIdx*inner output elements.
        if (axis == 0)
        {
            reg.Gather.GatherAxis0Float(data.Data, indices.Data, ctx.Outputs[0].Data,
                numIdx2, innerSize2, axisSize2);
        }
        else
        {
            reg.Gather.GatherGenericFloat(data.Data, indices.Data, ctx.Outputs[0].Data,
                numIdx2, innerSize2, outerSize2, axisSize2);
        }
    }
}

// ── Concat ──

public class ConcatOperator(OperatorRegistry reg) : IOnnxOperator
{
    public string OpType => "Concat";
    public int[][] InferOutputShapes(int[][] inputs, Dictionary<string, object> attrs)
    {
        if (inputs.Length == 0 || inputs[0].Length == 0)
            return new[] { inputs.Length > 0 ? inputs[0] : Array.Empty<int>() };
        int axis = attrs.ContainsKey("axis") ? Convert.ToInt32(attrs["axis"]) : 0;
        if (axis < 0) axis += inputs[0].Length;
        if (axis < 0 || axis >= inputs[0].Length) return new[] { inputs[0] };
        var outShape = (int[])inputs[0].Clone();
        for (int i = 1; i < inputs.Length; i++)
            if (inputs[i].Length > axis) outShape[axis] += inputs[i][axis];
        return new[] { outShape };
    }
    public void Execute(OnnxOpContext ctx)
    {
        // Normalize scalar inputs: treat rank-0 tensors as [1] for concat purposes.
        // Common in Shape→Gather→Unsqueeze→Concat chains where Gather outputs a scalar.
        for (int n = 0; n < ctx.Inputs.Length; n++)
        {
            if (ctx.Inputs[n].Shape.Length == 0 && ctx.Inputs[n].ElementCount > 0)
                ctx.Inputs[n] = new Tensors.Tensor(ctx.Inputs[n].Data, new[] { ctx.Inputs[n].ElementCount }, ctx.Inputs[n].Name);
        }

        int axis = ctx.GetInt("axis", 0);
        if (axis < 0) axis += ctx.Inputs[0].Shape.Length;

        // General concat: copy each input's blocks to the output at the correct offset.
        // For axis=1 (NCHW channel concat): outer=N, concat dim=C, inner=H*W
        var shape0 = ctx.Inputs[0].Shape;
        // Handle rank mismatch: if axis >= some input's rank, treat as flat concat (axis=0)
        // This handles CLIP's pattern where [768] and [1,4,...] are concatenated on axis=1
        bool rankMismatch = ctx.Inputs.Any(t => axis >= t.Shape.Length);
        if (rankMismatch && axis > 0)
            axis = 0; // Fall back to flat concat

        int outer = 1; for (int i = 0; i < axis; i++) outer *= shape0[i];
        int inner = 1; for (int i = axis + 1; i < shape0.Length; i++) inner *= shape0[i];

        int totalConcatDim = 0;
        for (int n = 0; n < ctx.Inputs.Length; n++)
        {
            if (axis >= ctx.Inputs[n].Shape.Length)
                throw new InvalidOperationException(
                    $"Concat axis={axis} out of range for input[{n}] shape=[{string.Join(",", ctx.Inputs[n].Shape)}] (rank={ctx.Inputs[n].Shape.Length}). " +
                    $"All inputs: [{string.Join("; ", ctx.Inputs.Select(t => $"[{string.Join(",", t.Shape)}]"))}]");
            totalConcatDim += ctx.Inputs[n].Shape[axis];
        }

        // Fused-kernel fast path for 2/3/4-input concats: ONE GPU dispatch
        // instead of N*outer separate Scale calls. 2026-05-05 diagnosis showed
        // RoPE Concat nodes 1500-2271ms each on Wasm dominated by per-dispatch
        // overhead; this path collapses to a single dispatch + zero param upload.
        // Falls through to the per-pair Scale loop for >4 inputs (rare).
        if (Kernels.ConcatKernel.CanHandle(ctx.Inputs.Length))
        {
            var output = ctx.Outputs[0].Data;

            // WebGPU forbids binding the same GPU buffer to multiple read_write storage
            // slots in one dispatch. ONNX models can list the same tensor twice in a
            // Concat input (e.g. DA3-Small node ~196). Detect aliasing by comparing
            // Tensor object references; copy any duplicate to a fresh pool buffer.
            // Pool.Rent without a name: buffer lives in pool._allBuffers until session
            // end — never disposed early, so WebGPU command-encoder references stay valid.
            var views = new ArrayView1D<float, Stride1D.Dense>[ctx.Inputs.Length];
            for (int n = 0; n < ctx.Inputs.Length; n++)
                views[n] = ctx.Inputs[n].Data;
            for (int i = 1; i < ctx.Inputs.Length; i++)
            {
                for (int j = 0; j < i; j++)
                {
                    if (object.ReferenceEquals(ctx.Inputs[i], ctx.Inputs[j]))
                    {
                        var src = ctx.Inputs[i];
                        var copy = ctx.Pool.Rent(src.Shape);
                        copy.Data.SubView(0, src.ElementCount).CopyFrom(src.Data.SubView(0, src.ElementCount));
                        views[i] = copy.Data;
                        break;
                    }
                }
            }

            // The fused kernel writes output[idx] for idx in [0, launchTotal); launchTotal must fit the
            // output buffer. It can overrun when an upstream shape op (e.g. a Reshape that failed to
            // resolve its target) leaves the concat inputs with mismatched non-axis dims — outer/inner
            // are taken from input0 alone, so a differing input1 makes launchTotal != the true output
            // size. The CPU backend caught this as a hard "X index out of bounds" abort; the GPU
            // backends wrote out of bounds SILENTLY. Fail loud with a precise diagnostic instead.
            long launchTotal = (long)outer * totalConcatDim * inner;
            if (launchTotal > output.Length)
                throw new InvalidOperationException(
                    $"Concat fused launch extent {launchTotal} (outer={outer} * totalConcatDim={totalConcatDim} * inner={inner}) " +
                    $"exceeds output buffer {output.Length}. Inputs [{string.Join("; ", ctx.Inputs.Select(t => "[" + string.Join(",", t.Shape) + "]"))}] " +
                    $"axis={axis} -> output [{string.Join(",", ctx.Outputs[0].Shape)}]. An upstream shape op did not resolve " +
                    "its target shape (mismatched concat inputs). Failing loud instead of writing out of bounds.");

            switch (ctx.Inputs.Length)
            {
                case 2:
                    reg.Concat.Concat2(output,
                        views[0], views[1],
                        outer, inner,
                        ctx.Inputs[0].Shape[axis], ctx.Inputs[1].Shape[axis]);
                    return;
                case 3:
                    reg.Concat.Concat3(output,
                        views[0], views[1], views[2],
                        outer, inner,
                        ctx.Inputs[0].Shape[axis], ctx.Inputs[1].Shape[axis], ctx.Inputs[2].Shape[axis]);
                    return;
                case 4:
                    reg.Concat.Concat4(output,
                        views[0], views[1], views[2], views[3],
                        outer, inner,
                        ctx.Inputs[0].Shape[axis], ctx.Inputs[1].Shape[axis],
                        ctx.Inputs[2].Shape[axis], ctx.Inputs[3].Shape[axis]);
                    return;
            }
        }

        // More than 4 inputs: one strided block copy per input into its slot (it used to be one copy per outer index per input).
        if ((long)outer * totalConcatDim * inner > ctx.Outputs[0].Data.Length)
            throw new InvalidOperationException($"Concat: output view holds {ctx.Outputs[0].Data.Length} values, the result is {(long)outer * totalConcatDim * inner}.");
        int outOffset = 0;
        for (int n = 0; n < ctx.Inputs.Length; n++)
        {
            var inp = ctx.Inputs[n];
            int concatDim = inp.Shape[axis];
            int blockSize = concatDim * inner;
            if ((long)outer * blockSize > inp.Data.Length)
                throw new InvalidOperationException($"Concat input {n} [{string.Join(",", inp.Shape)}]: view holds {inp.Data.Length} values, needs {(long)outer * blockSize}.");
            reg.Concat.BlockCopy(inp.Data, ctx.Outputs[0].Data, outer, blockSize, blockSize, 0, totalConcatDim * inner, outOffset);
            outOffset += blockSize;
        }
    }
}

// ── GroupNormalization ──

public class GroupNormOperator(OperatorRegistry reg) : IOnnxOperator
{
    public string OpType => "GroupNormalization";
    public int[][] InferOutputShapes(int[][] inputs, Dictionary<string, object> attrs)
        => new[] { inputs[0] };
    public void Execute(OnnxOpContext ctx)
    {
        var shape = ctx.Inputs[0].Shape;
        int N = shape[0]; int C = shape[1];
        int spatial = 1; for (int i = 2; i < shape.Length; i++) spatial *= shape[i];
        int numGroups = ctx.GetInt("num_groups", 32);
        float eps = ctx.GetFloat("epsilon", 1e-5f);
        // Two passes (stats per (n, group) with a cooperative reduction, then an elementwise apply). The one-thread-per-
        // element GroupNormKernel recomputed the group's statistics in EVERY element's thread: O(elements x group size).
        reg.Normalization.GroupNorm(ctx.Inputs[0].Data, ctx.Outputs[0].Data,
            ctx.Inputs[1].Data, ctx.Inputs[2].Data,
            N, C, spatial, numGroups, eps);
    }
}

// ── InstanceNormalization ──

public class InstanceNormOperator(OperatorRegistry reg) : IOnnxOperator, IPrecisionAwareOperator
{
    public string OpType => "InstanceNormalization";
    public int[][] InferOutputShapes(int[][] inputs, Dictionary<string, object> attrs)
        => new[] { inputs[0] };
    public void Execute(OnnxOpContext ctx)
    {
        var shape = ctx.Inputs[0].Shape;
        var (N, C, _, _) = shape.Length >= 4 ? LayoutHelper.GetDims(shape, ctx.Format)
            : (shape[0], shape.Length > 1 ? shape[1] : 1, 1, 1);
        int spatial = ctx.Inputs[0].ElementCount / (N * C);
        // ONNX declares `epsilon` (default 1e-5) and it used to be dropped on the floor here.
        reg.Normalization.InstanceNorm(ctx.Inputs[0].Data, ctx.Outputs[0].Data,
            ctx.Inputs[1].Data, ctx.Inputs[2].Data, N, C, spatial, ctx.GetFloat("epsilon", 1e-5f));
    }
    /// <summary>Precision-aware (F16) path: InstanceNorm == GroupNorm with one group per channel (G=C). Reads the
    /// low-p activation, accumulates mean/var in fp32, writes low-p; scale/bias stay fp32. eps=1e-5f matches the
    /// fp32 InstanceNorm kernel. Returns false unless input[0] is low-p and scale/bias are fp32.</summary>
    public bool TryExecuteHalf(OnnxOpContext ctx, PrecisionAwareInput[] inputs, HalfTensor output, Kernels.PrecisionAwareKernels pak)
    {
        if (inputs.Length < 3 || !inputs[0].IsHalf) return false;
        // scale/bias must be fp32 Tensors (any low-p Tensor has empty .Data → fall back; they're tiny anyway).
        if (inputs[1].Float is not { } s || LowPWeightDispatch.IsLowP(s)
            || inputs[2].Float is not { } b || LowPWeightDispatch.IsLowP(b)) return false;
        var shape = inputs[0].Half!.Shape;
        var (N, C, _, _) = shape.Length >= 4 ? LayoutHelper.GetDims(shape, ctx.Format)
            : (shape[0], shape.Length > 1 ? shape[1] : 1, 1, 1);
        int spatial = inputs[0].ElementCount / (N * C);
        pak.GroupNorm<global::ILGPU.Half>(inputs[0].Half!.Data, output.Data,
            inputs[1].Float!.Data, inputs[2].Float!.Data, N, C, spatial, numGroups: C, epsilon: 1e-5f);
        return true;
    }
}

/// <summary>
/// <c>FusedInstanceNorm(x, scale, bias)</c> - the nine-node "normalise the last axes, then scale and shift
/// per CHANNEL" chain exporters write out longhand, collapsed into one node.
/// </summary>
/// <remarks>
/// <para>
/// ⭐ WHY IT IS WORTH MORE THAN THE NODE COUNT SUGGESTS. This engine costs roughly 1 ms per REAL node in a
/// browser - per-node host orchestration IS the browser wall - and the chain below is nine real dispatches
/// with nine sets of pool traffic. MEASURED on Kokoro-82M: <b>65 of these chains, 585 nodes, 24% of a
/// 2,463-node graph</b>. The precedent is Whisper's decode step, where collapsing the LayerNorm form
/// (20% fewer nodes) took it 491 -> 357 ms, <b>27% faster</b>.
/// </para>
/// <para>
/// ⚠️ THIS IS NOT LayerNormalization, and the difference is the whole reason it needs its own pass.
/// LayerNorm's scale and bias are shaped like the NORMALISED axes; here they are per-CHANNEL - one value
/// for each row of the axis BEFORE the normalised one - and broadcast along the normalised axis. That is
/// InstanceNormalization's shape, which is why this delegates to that kernel. In an adaptive-norm model
/// (AdaIN) the scale and bias are computed at RUNTIME from a style vector rather than being weights, so
/// the LayerNorm pass's "both must be initializers" rule also excludes it.
/// </para>
/// <para>
/// ⚠️ It VALIDATES rather than assuming. The fusion runs before shape inference, so it cannot check that
/// scale has one value per channel - only this can, at execute time, and a mismatch throws with both
/// shapes named instead of indexing off the end of a buffer into whatever the pool left there.
/// </para>
/// </remarks>
public class FusedInstanceNormOperator(OperatorRegistry reg) : IOnnxOperator
{
    public string OpType => "FusedInstanceNorm";

    public int[][] InferOutputShapes(int[][] inputs, Dictionary<string, object> attrs)
        => new[] { inputs[0] };

    public void Execute(OnnxOpContext ctx)
    {
        var shape = ctx.Inputs[0].Shape;
        var axis = ctx.GetInt("axis", -1);
        if (axis < 0) axis += shape.Length;
        if (axis < 1 || axis >= shape.Length)
            throw new InvalidOperationException(
                $"FusedInstanceNorm normalises dims [{axis}..] of [{string.Join(",", shape)}] and takes its "
                + "channels from the dim before that, so the axis must be at least 1 and inside the rank");

        var spatial = 1;
        for (var i = axis; i < shape.Length; i++) spatial *= shape[i];
        var channels = shape[axis - 1];
        var slices = spatial > 0 ? ctx.Inputs[0].ElementCount / spatial : 0;
        if (spatial <= 0 || channels <= 0 || slices <= 0 || slices % channels != 0)
            throw new InvalidOperationException(
                $"FusedInstanceNorm cannot split [{string.Join(",", shape)}] at axis {axis} into "
                + $"batch x {channels} channels x {spatial} spatial");

        // One scale and one bias PER CHANNEL. The chain this replaces broadcast them, so a tensor of any
        // shape holding exactly `channels` values is the same computation - [C], [1,C,1] and [C,1] all
        // arrive here as the same contiguous run. Anything else is a different operator.
        if (ctx.Inputs[1].ElementCount != channels || ctx.Inputs[2].ElementCount != channels)
            throw new InvalidOperationException(
                $"FusedInstanceNorm on [{string.Join(",", shape)}] axis {axis} needs {channels} scale and "
                + $"{channels} bias values, got {ctx.Inputs[1].ElementCount} and {ctx.Inputs[2].ElementCount}");

        reg.Normalization.InstanceNorm(ctx.Inputs[0].Data, ctx.Outputs[0].Data,
            ctx.Inputs[1].Data, ctx.Inputs[2].Data,
            slices / channels, channels, spatial, ctx.GetFloat("epsilon", 1e-5f));
    }
}

// ── Gemm (General Matrix Multiply) ──

// ── Resize ──

// ── Split ──

public class SplitOperator(OperatorRegistry reg) : IOnnxOperator
{
    public string OpType => "Split";
    public int[][] InferOutputShapes(int[][] inputs, Dictionary<string, object> attrs)
    {
        int axis = attrs.ContainsKey("axis") ? Convert.ToInt32(attrs["axis"]) : 0;
        if (axis < 0) axis += inputs[0].Length;
        var inShape = inputs[0];

        // Guard: if axis is out of bounds, throw with full context (don't let fallback hide the bug)
        if (axis >= inShape.Length)
            throw new InvalidOperationException(
                $"Split.InferOutputShapes: axis={axis} >= rank={inShape.Length} for input shape=[{string.Join(",", inShape)}]. " +
                $"Attrs: [{string.Join(",", attrs.Select(kv => $"{kv.Key}={kv.Value}"))}]");

        // Get split sizes from attribute (opset < 13) or default to equal splits
        int[] splitSizes;
        if (attrs.TryGetValue("split", out var splitObj) && splitObj is long[] splitLongs)
        {
            splitSizes = splitLongs.Select(s => (int)s).ToArray();
        }
        else
        {
            // Default: split into equal parts. Use num_outputs attr or input[1] length.
            int numOutputs = attrs.ContainsKey("num_outputs") ? Convert.ToInt32(attrs["num_outputs"]) : 2;
            int dimSize = inShape[axis];
            int partSize = dimSize / numOutputs;
            splitSizes = Enumerable.Repeat(partSize, numOutputs).ToArray();
            // Handle remainder
            if (dimSize % numOutputs != 0)
                splitSizes[numOutputs - 1] = dimSize - partSize * (numOutputs - 1);
        }

        var result = new int[splitSizes.Length][];
        for (int i = 0; i < splitSizes.Length; i++)
        {
            result[i] = (int[])inShape.Clone();
            result[i][axis] = splitSizes[i];
        }
        return result;
    }
    public void Execute(OnnxOpContext ctx)
    {
        int axis = ctx.GetInt("axis", 0);
        if (axis < 0) axis += ctx.Inputs[0].Shape.Length;
        var inShape = ctx.Inputs[0].Shape;

        // Guard: validate axis is in bounds
        if (axis >= inShape.Length)
            throw new InvalidOperationException(
                $"Split: axis={axis} but input shape=[{string.Join(",", inShape)}] (rank={inShape.Length}). " +
                $"Inputs={ctx.Inputs.Length}, Outputs={ctx.Outputs.Length}. " +
                $"Input shapes: {string.Join("; ", ctx.Inputs.Select(t => $"[{string.Join(",", t.Shape)}]"))}. " +
                $"Output shapes: {string.Join("; ", ctx.Outputs.Select(t => $"[{string.Join(",", t.Shape)}]"))}. " +
                $"InputNames: {string.Join(",", ctx.InputNames)}");

        // Compute strides for the split
        int outer = 1; for (int i = 0; i < axis; i++) outer *= inShape[i];
        int inner = 1; for (int i = axis + 1; i < inShape.Length; i++) inner *= inShape[i];
        int axisDim = inShape[axis];

        // The sizes the model gives, as values: a part of size 0 is one of them, which a shape the compiler predicted cannot say.
        var sizes = ctx.Attributes.TryGetValue("split", out var given) && given is long[] fixedSizes ? Array.ConvertAll(fixedSizes, s => (int)s)
            : ctx.TryGetInputValues(1) is { } values ? Array.ConvertAll(values, s => (int)s) : null;
        if (sizes != null && sizes.Length == ctx.Outputs.Length && sizes.Sum() == axisDim)
            for (int i = 0; i < sizes.Length; i++) { if (ctx.Outputs[i] == null) continue; var part = (int[])inShape.Clone(); part[axis] = sizes[i]; OutputShape.Set(ctx, i, part); }

        // Split into each output
        int axisOffset = 0;
        for (int outIdx = 0; outIdx < ctx.Outputs.Length; outIdx++)
        {
            // Skipping a missing output would leave axisOffset short and put every LATER output on the wrong slice. The executor binds
            // every output (unnamed ones get a pool name), so this only fires if that ever changes.
            if (ctx.Outputs[outIdx] == null)
                throw new InvalidOperationException($"Split: output {outIdx} is not bound; the slice offsets of the outputs after it depend on its size.");
            var outShape = ctx.Outputs[outIdx].Shape;
            if (axis >= outShape.Length)
                throw new InvalidOperationException(
                    $"Split axis={axis} but output[{outIdx}] shape=[{string.Join(",", outShape)}] (len={outShape.Length}). " +
                    $"Input shape=[{string.Join(",", inShape)}], {ctx.Outputs.Length} outputs.");
            int splitSize = outShape[axis];
            int blockSize = splitSize * inner;
            // One strided block copy per output (see ConcatKernel.BlockCopy: one copy per outer index made D-FINE's 10 Splits 25,208 dispatches).
            if ((long)outer * blockSize > ctx.Outputs[outIdx].Data.Length || axisOffset + splitSize > axisDim)
                throw new InvalidOperationException($"Split output {outIdx} [{string.Join(",", outShape)}] does not fit input [{string.Join(",", inShape)}] "
                    + $"at axis offset {axisOffset} (view {ctx.Outputs[outIdx].Data.Length}).");
            if (outer * blockSize > 0) reg.Concat.BlockCopy(ctx.Inputs[0].Data, ctx.Outputs[outIdx].Data, outer, blockSize, axisDim * inner, axisOffset * inner, blockSize, 0);
            axisOffset += splitSize;
        }
    }
}

// ── Slice ──

public class SliceOperator(OperatorRegistry reg) : IOnnxOperator
{
    public string OpType => "Slice";

    /// <summary>Whether a Slice whose arguments are attributes takes every value of this shape in its order, so that the output may be the input.</summary>
    internal static bool TakesAll(int[] shape, IReadOnlyDictionary<string, object> attrs)
    {
        if (!attrs.TryGetValue("starts", out var s) || s is not long[] starts || !attrs.TryGetValue("ends", out var e) || e is not long[] ends || starts.Length != ends.Length) return false;
        long[]? axes = attrs.TryGetValue("axes", out var a) ? a as long[] : null, steps = attrs.TryGetValue("steps", out var t) ? t as long[] : null; if (attrs.ContainsKey("axes") && axes?.Length != starts.Length || attrs.ContainsKey("steps") && steps?.Length != starts.Length) return false;
        for (int i = 0; i < starts.Length; i++)
        {
            long axis = axes?[i] ?? i; if (axis < 0) axis += shape.Length; if (axis < 0 || axis >= shape.Length || steps != null && steps[i] != 1) return false;
            int size = shape[axis]; if (starts[i] != 0 && starts[i] > -size || ends[i] < size) return false;
        }
        return true;
    }

    // Param conversions as plain loops: Execute runs per Slice node per forward, and LINQ over value types partly
    // runs in the interpreter under Blazor WASM AOT (2026-10-02 DAv3 CPU profile). Same arithmetic as before.
    private static int[] Iota(int n) { var r = new int[n]; for (int i = 0; i < n; i++) r[i] = i; return r; }
    private static int[] Ones(int n) { var r = new int[n]; System.Array.Fill(r, 1); return r; }
    private static int[] ToInt(float[] a) { var r = new int[a.Length]; for (int i = 0; i < a.Length; i++) r[i] = (int)a[i]; return r; }
    // ONNX uses INT64_MAX (9.2e18) as the "to the end" sentinel: clamp to the int range.
    private static int[] SaturateToInt(float[] a)
    {
        var r = new int[a.Length];
        for (int i = 0; i < a.Length; i++) { float v = a[i]; r[i] = v < int.MinValue ? int.MinValue : v > int.MaxValue ? int.MaxValue : (int)v; }
        return r;
    }

    /// <summary>
    /// A slice of values that are known on the host: the values and the shape. Any number of axes, forwards and backwards; the ends that mean "to the end" and "past the front" (INT64_MAX, INT64_MIN) in any form that keeps their size.
    /// Null: the arguments do not fit the shape, and the node is left to the operator. The optimizer, the compiler and the executor all ask here: they had a rule each, one read several axes as the first alone, one walked forwards
    /// whatever the step.
    /// </summary>
    internal static (T[] Values, int[] Shape)? OfList<T>(T[] data, int[] shape, long[] starts, long[] ends, long[]? axes, long[]? steps)
    {
        int rank = shape.Length, given = starts.Length; long total = 1; foreach (int d in shape) total *= d;
        if (total != data.Length || given == 0 || ends.Length != given || axes != null && axes.Length != given || steps != null && steps.Length != given) return null;
        var first = new long[rank]; var step = new long[rank]; var count = (int[])shape.Clone(); System.Array.Fill(step, 1);
        for (int i = 0; i < given; i++)
        {
            long axis = axes?[i] ?? i, by = steps?[i] ?? 1; if (axis < 0) axis += rank; if (axis < 0 || axis >= rank || by == 0) return null;
            long side = shape[axis], from = starts[i] < 0 ? starts[i] + side : starts[i], to = ends[i] < 0 ? ends[i] + side : ends[i];
            if (side == 0) continue;
            from = Math.Clamp(from, 0, by > 0 ? side : side - 1); to = Math.Clamp(to, by > 0 ? 0 : -1, by > 0 ? side : side - 1);
            first[axis] = from; step[axis] = by; count[axis] = (int)Math.Max(0, by > 0 ? (to - from + by - 1) / by : (from - to - by - 1) / -by);
        }
        long size = 1; foreach (int d in count) size *= d; var values = new T[size]; var at = new int[rank];
        for (long k = 0; k < size; k++)
        {
            long place = 0; for (int d = 0; d < rank; d++) place = place * shape[d] + first[d] + at[d] * step[d];
            values[k] = data[place]; for (int d = rank - 1; d >= 0 && ++at[d] == count[d]; d--) at[d] = 0;
        }
        return (values, count);
    }

    /// <summary>DIAGNOSTIC: GPU Slices that took the per-run copy fallback (<c>SliceGPU</c>: one dispatch per contiguous run,
    /// per ELEMENT on a reversed last axis) instead of the fused SliceKernel. Only rank &gt; SliceKernel.MAX_RANK should.</summary>
    public static int FallbackCalls;

    /// <summary>DIAGNOSTIC: when non-null, records every Slice's RESOLVED params + which resolution
    /// path produced them (1=compiler _resolved_*, 2=runtime ConstantValues, 3=attributes/defaults),
    /// keyed by the joined input names. The WebGPU range-deviation hunt uses this to tell a
    /// param-resolution divergence (path/params differ per backend) from a kernel execution bug
    /// (identical params, wrong output). Off by default; zero cost when null.</summary>
    public static Dictionary<string, string>? CaptureResolvedParams { get; set; }

    /// <summary>Print each Slice's resolved params + resolution path (<c>ML_TRACE_SLICE=1</c>).</summary>
    private static readonly bool _traceSlice =
        Environment.GetEnvironmentVariable("ML_TRACE_SLICE") is "1" or "true";

    public int[][] InferOutputShapes(int[][] inputs, Dictionary<string, object> attrs)
    {
        // Try to compute output shape from attributes (opset < 10)
        if (attrs.TryGetValue("starts", out var startsObj) && startsObj is long[] starts
            && attrs.TryGetValue("ends", out var endsObj) && endsObj is long[] ends)
        {
            var axes = attrs.TryGetValue("axes", out var axObj) && axObj is long[] ax
                ? ax.Select(a => (int)a).ToArray()
                : Enumerable.Range(0, starts.Length).ToArray();
            var steps = attrs.TryGetValue("steps", out var stObj) && stObj is long[] st
                ? st.Select(s => (int)s).ToArray()
                : Enumerable.Repeat(1, starts.Length).ToArray();

            var outShape = (int[])inputs[0].Clone();
            for (int idx = 0; idx < axes.Length; idx++)
            {
                int dim = axes[idx] < 0 ? axes[idx] + outShape.Length : axes[idx];
                // SATURATE long->int: ONNX uses INT64_MAX (9223372036854775807) as the "to the end" ends
                // sentinel; a plain (int) truncates it to -1 → collapses the slice. Clamp to int range (mirrors
                // Execute path-2, lines ~1897-1899, and the runtime-interp SatFloatToInt). opset<10 attr path.
                int s2 = starts[idx] < int.MinValue ? int.MinValue : starts[idx] > int.MaxValue ? int.MaxValue : (int)starts[idx];
                int e2 = ends[idx] < int.MinValue ? int.MinValue : ends[idx] > int.MaxValue ? int.MaxValue : (int)ends[idx];
                int st2 = steps[idx];
                if (st2 == 0) st2 = 1;
                int axDim = outShape[dim];
                if (s2 < 0) s2 += axDim;
                if (e2 < 0) e2 += axDim;
                if (axDim <= 0)
                {
                    outShape[dim] = 0;
                }
                else if (st2 > 0)
                {
                    s2 = Math.Clamp(s2, 0, axDim);
                    e2 = Math.Clamp(e2, 0, axDim);
                    outShape[dim] = e2 > s2 ? (e2 - s2 + st2 - 1) / st2 : 0;
                }
                else
                {
                    // Matches GraphCompiler's resolution and Execute's clamp: a reversed slice ends one
                    // BEFORE index 0, and the forward formula returns an empty axis for it.
                    s2 = Math.Clamp(s2, 0, axDim - 1);
                    e2 = Math.Clamp(e2, -1, axDim - 1);
                    outShape[dim] = s2 > e2 ? (s2 - e2 - 1) / (-st2) + 1 : 0;
                }
            }
            return new[] { outShape };
        }
        return new[] { inputs[0] }; // Dynamic — resolved at runtime
    }
    public void Execute(OnnxOpContext ctx)
    {
        var input = ctx.Inputs[0];
        var inShape = input.Shape;
        int rank = inShape.Length;

        // Resolve starts, ends, axes, steps — priority order:
        // 1. Compiler-resolved attributes (_resolved_starts etc.) — most reliable
        // 2. Pre-read constant values from tensor inputs (opset >= 10)
        // 3. Attributes (opset < 10)
        // 4. Full copy fallback
        int[] starts, ends, axes, steps;
        int resolutionPath;

        var resolvedStarts = ctx.GetInts("_resolved_starts");
        var resolvedEnds = ctx.GetInts("_resolved_ends");

        // ⚠️ The RUNTIME values (path 2) outrank the compile-time ones (path 1) whenever they are present.
        // Getting the output SHAPE right in the executor's cascade is not enough on its own - if the operator
        // then slices with the compile-time window it fills that correct buffer from the wrong place. Both
        // have to agree on which source is authoritative, and the answer is: this run's values.
        // See the cascade in GraphExecutor for the ZipVoice fm_decoder measurement behind this.
        bool runtimeParamsAvailable = ctx.TryGetInputValues(1) is not null && ctx.TryGetInputValues(2) is not null;

        if (resolvedStarts.Length > 0 && resolvedEnds.Length > 0 && !runtimeParamsAvailable)
        {
            resolutionPath = 1;
            // Path 1: compiler resolved at compile time — handles opset >= 10 with constant params
            starts = new int[rank]; ends = new int[rank]; steps = new int[rank];
            for (int d = 0; d < rank; d++) { starts[d] = 0; ends[d] = inShape[d]; steps[d] = 1; }
            var rAxes = ctx.GetInts("_resolved_axes");
            var rSteps = ctx.GetInts("_resolved_steps");
            for (int ri = 0; ri < rAxes.Length; ri++)
            {
                int rax = rAxes[ri] < 0 ? rAxes[ri] + rank : rAxes[ri];
                if (rax < 0 || rax >= rank) continue; // Skip out-of-range axes
                starts[rax] = resolvedStarts[ri];
                ends[rax] = resolvedEnds[ri];
                if (ri < rSteps.Length) steps[rax] = rSteps[ri];
            }
            axes = Iota(rank);
        }
        else if (ctx.TryGetInputValues(1) is float[] startsF && ctx.TryGetInputValues(2) is float[] endsF)
        {
            resolutionPath = 2;
            // Path 2: runtime constant values from tensor inputs
            // Clamp to int range — ONNX uses INT64_MAX (9.2e18) as "to end" sentinel
            starts = SaturateToInt(startsF);
            ends = SaturateToInt(endsF);
            axes = ctx.Inputs.Length > 3 && ctx.TryGetInputValues(3) is float[] axF
                ? ToInt(axF) : Iota(starts.Length);
            steps = ctx.Inputs.Length > 4 && ctx.TryGetInputValues(4) is float[] stF
                ? ToInt(stF) : Ones(starts.Length);
        }
        else
        {
            resolutionPath = 3;
            // Path 3: attributes (opset < 10)
            var attrStarts = ctx.GetInts("starts");
            var attrEnds = ctx.GetInts("ends");
            var attrAxes = ctx.GetInts("axes");
            var attrSteps = ctx.GetInts("steps");
            starts = attrStarts.Length > 0 ? attrStarts : new int[rank];
            ends = attrEnds.Length > 0 ? attrEnds : inShape.ToArray();
            axes = attrAxes.Length > 0 ? attrAxes : Iota(starts.Length);
            steps = attrSteps.Length > 0 ? attrSteps : Ones(starts.Length);
        }

        // DIAGNOSTIC (ML_TRACE_SLICE=1): which resolution path produced these params, and what they are,
        // against the RUNTIME input shape. Path 1 is compile-time resolution, and a Slice downstream of an
        // If cannot be resolved at compile time - the branch, and therefore the input's length, is a runtime
        // fact. Printing the path beside the shape is what separates "resolved from the wrong branch" from
        // "kernel wrote nothing".
        if (_traceSlice)
            Console.WriteLine($"[slice] {(ctx.InputNames.Length > 0 ? ctx.InputNames[0] : "?")} path={resolutionPath} "
                + $"in=[{string.Join(",", inShape)}] starts=[{string.Join(",", starts)}] ends=[{string.Join(",", ends)}] "
                + $"axes=[{string.Join(",", axes)}] steps=[{string.Join(",", steps)}] "
                + $"out=[{string.Join(",", ctx.Outputs.Length > 0 && ctx.Outputs[0] != null ? ctx.Outputs[0].Shape : Array.Empty<int>())}]");

        // Normalize negative indices and clamp
        var sliceStarts = new int[rank];
        var sliceEnds = new int[rank];
        var sliceSteps = new int[rank];
        for (int i = 0; i < rank; i++) { sliceStarts[i] = 0; sliceEnds[i] = inShape[i]; sliceSteps[i] = 1; }
        for (int i = 0; i < axes.Length; i++)
        {
            int ax = axes[i] < 0 ? axes[i] + rank : axes[i];
            if (ax < 0 || ax >= rank) continue; // Skip out-of-range axes
            int s = i < starts.Length ? starts[i] : 0;
            int e = i < ends.Length ? ends[i] : inShape[ax];
            int st = i < steps.Length ? steps[i] : 1;
            if (st == 0) st = 1;
            if (s < 0) s += inShape[ax];
            if (e < 0) e += inShape[ax];
            if (inShape[ax] <= 0)
            {
                // Nothing to take. Written explicitly because the negative-step clamp below would other-
                // wise ask Math.Clamp for the range [0, -1], which throws.
                s = 0; e = st > 0 ? 0 : -1;
            }
            else if (st > 0)
            {
                s = Math.Clamp(s, 0, inShape[ax]);
                e = Math.Clamp(e, 0, inShape[ax]);
            }
            else
            {
                // ONNX clamps a REVERSED slice differently, and this is not a detail: the start may sit ON
                // the last element, and the end may legitimately fall one BEFORE index 0 - which is exactly
                // what the INT64_MIN sentinel means in `x[..., ::-1]`. Clamping the end up to 0 the way the
                // forward case does left SliceCPU/SliceGPU running `for (i = 2; i < 0; i += -1)`: zero
                // iterations, output buffer never written, all zeros, and no error anywhere.
                // MEASURED on Silero VAD, whose adaptive_normalization reverses a [1,1,3] axis twice - the
                // detector produced a plausible probability that was simply wrong.
                // GraphCompiler and the shape interpreter already got this right, so the SHAPE was [1,1,3]
                // while the VALUES were zeros - which is why nothing downstream complained.
                s = Math.Clamp(s, 0, inShape[ax] - 1);
                e = Math.Clamp(e, -1, inShape[ax] - 1);
            }
            sliceStarts[ax] = s;
            sliceEnds[ax] = e;
            sliceSteps[ax] = st;
        }

        if (CaptureResolvedParams != null)
            CaptureResolvedParams[string.Join("|", ctx.InputNames)] =
                $"path={resolutionPath} starts=[{string.Join(",", sliceStarts)}] ends=[{string.Join(",", sliceEnds)}] steps=[{string.Join(",", sliceSteps)}] inShape=[{string.Join(",", inShape)}] outShape=[{string.Join(",", ctx.Outputs[0].Shape)}]";

        // Compute output shape and strides
        var outShape = ctx.Outputs[0].Shape;
        var inStrides = new int[rank];
        inStrides[rank - 1] = 1;
        for (int i = rank - 2; i >= 0; i--) inStrides[i] = inStrides[i + 1] * inShape[i + 1];

        // CPU-side index computation, GPU copy per contiguous block
        // For simplicity with small tensors, compute full index mapping on CPU
        int outCount = ctx.Outputs[0].ElementCount;
        if (outCount <= 65536)
        {
            // Small tensor: compute on CPU via pre-read values
            var inVals = ctx.TryGetInputValues(0);
            if (inVals != null)
            {
                var result = new float[outCount];
                int outIdx = 0;
                SliceCPU(inVals, result, inShape, sliceStarts, sliceEnds, sliceSteps, inStrides, rank, 0, 0, ref outIdx);
                // Direct CPU->GPU upload (was AllocatePermanent + Scale leak). Under CUDA-graph capture: arena
                // stable-slot + captured GPU CopyFrom so replay reproduces the write.
                if (SpawnDev.ILGPU.ML.Graph.GraphExecutor.UseCaptureParamSlots)
                    Kernels.CaptureParamArena.CaptureConstWrite(reg.Accelerator, ctx.Outputs[0].Data.SubView(0, outCount), result);
                else
                    ctx.Outputs[0].Data.SubView(0, outCount).CopyFromCPU(result);
                return;
            }
        }

        // Fused-kernel fast path: ONE GPU dispatch instead of N recursive Scale
        // calls per contiguous run. Engaged when all steps are positive and rank
        // is within SliceKernel.MAX_RANK (covers the vast majority of ONNX
        // slice patterns; transformer attention RoPE blocks specifically).
        // 2026-05-05 diagnosis (commit `54d3eae`) showed Slice nodes 700-1100ms
        // each on Wasm in DA3-Small RoPE blocks driven by per-dispatch overhead;
        // this path collapses that to one dispatch + small param upload.
        // NEGATIVE steps too (2026-10-01): the kernel's input index is start + outCoord * step, which walks a reversed
        // axis backwards from its clamped start (dim-1 at most) - nothing in it assumes a positive step. Until then a
        // reversed slice took the per-run fallback below, one dispatch per row and one per ELEMENT when the reversed axis
        // is the last: LightGlue's rotary "flip" Slices cost ~40 ms each on WebGPU (18 per pair, 30% of the matcher).
        if (rank <= Kernels.SliceKernel.MAX_RANK)
        {
            reg.Slice.Slice(input.Data, ctx.Outputs[0].Data,
                sliceStarts, sliceSteps, outShape, inStrides, rank, outCount);
            return;
        }

        // Fallback for extreme rank: copy contiguous slices along the last axis.
        System.Threading.Interlocked.Increment(ref FallbackCalls);
        int outIdx2 = 0;
        SliceGPU(input.Data, ctx.Outputs[0].Data, inShape, sliceStarts, sliceEnds, sliceSteps, inStrides, rank, 0, 0, ref outIdx2, reg);
    }

    private static void SliceCPU(float[] input, float[] output, int[] shape,
        int[] starts, int[] ends, int[] steps, int[] strides, int rank, int dim, int inOffset, ref int outIdx)
    {
        if (dim == rank)
        {
            if (outIdx < output.Length && inOffset < input.Length)
                output[outIdx++] = input[inOffset];
            return;
        }
        // `i < ends[dim]` is false from the first iteration when the step is negative, so a reversed axis
        // silently produced NOTHING. The bound belongs to the direction of travel.
        int st = steps[dim];
        for (int i = starts[dim]; st > 0 ? i < ends[dim] : i > ends[dim]; i += st)
            SliceCPU(input, output, shape, starts, ends, steps, strides, rank, dim + 1, inOffset + i * strides[dim], ref outIdx);
    }

    private void SliceGPU(ArrayView1D<float, Stride1D.Dense> input,
        ArrayView1D<float, Stride1D.Dense> output, int[] shape,
        int[] starts, int[] ends, int[] steps, int[] strides, int rank, int dim, int inOffset, ref int outIdx,
        OperatorRegistry reg2)
    {
        if (dim == rank - 1)
        {
            // Copy contiguous run along last axis
            int start = starts[dim]; int end = ends[dim]; int step = steps[dim];
            if (step == 1)
            {
                int len = end - start;
                if (len > 0 && outIdx + len <= (int)output.Length)
                {
                    reg2.ElementWise.Scale(input.SubView(inOffset + start, len), output.SubView(outIdx, len), len, 1f);
                    outIdx += len;
                }
            }
            else
            {
                // Direction-aware for the same reason as SliceCPU: a negative step never entered this loop.
                for (int i = start; step > 0 ? i < end : i > end; i += step)
                {
                    if (outIdx < (int)output.Length)
                        reg2.ElementWise.Scale(input.SubView(inOffset + i, 1), output.SubView(outIdx, 1), 1, 1f);
                    outIdx++;
                }
            }
            return;
        }
        int stepOuter = steps[dim];
        for (int i = starts[dim]; stepOuter > 0 ? i < ends[dim] : i > ends[dim]; i += stepOuter)
            SliceGPU(input, output, shape, starts, ends, steps, strides, rank, dim + 1, inOffset + i * strides[dim], ref outIdx, reg2);
    }
}

// ── Transpose ──

public class TransposeOperator(OperatorRegistry reg) : IOnnxOperator
{
    public string OpType => "Transpose";
    public int[][] InferOutputShapes(int[][] inputs, Dictionary<string, object> attrs)
    {
        if (inputs.Length == 0 || inputs[0].Length == 0) return new[] { inputs.Length > 0 ? inputs[0] : Array.Empty<int>() };
        var perm = attrs.ContainsKey("perm") ? ((long[])attrs["perm"]).Select(p => (int)p).ToArray()
                 : Enumerable.Range(0, inputs[0].Length).Reverse().ToArray();
        // Guard: perm must match input rank
        if (perm.Length != inputs[0].Length || perm.Any(p => p >= inputs[0].Length))
            return new[] { inputs[0] }; // Fallback
        var outShape = new int[inputs[0].Length];
        for (int i = 0; i < perm.Length; i++) outShape[i] = inputs[0][perm[i]];
        return new[] { outShape };
    }
    public void Execute(OnnxOpContext ctx)
    {
        var perm = ctx.GetInts("perm");
        if (perm.Length == 0)
            perm = Enumerable.Range(0, ctx.Inputs[0].Rank).Reverse().ToArray();
        // Guard: perm length must match input rank — if not, fall back to reverse
        if (perm.Length != ctx.Inputs[0].Rank)
        {
            if (InferenceSession.VerboseLogging)
                Console.WriteLine($"[Transpose] WARN: perm[{perm.Length}] != rank[{ctx.Inputs[0].Rank}], shape=[{string.Join(",", ctx.Inputs[0].Shape)}], attrs={string.Join(",", ctx.Attributes.Select(kv => $"{kv.Key}={kv.Value}"))}");
            perm = Enumerable.Range(0, ctx.Inputs[0].Rank).Reverse().ToArray();
        }
        if (IsOrderPreserving(ctx.Inputs[0].Shape, perm))
        {
            // Only size-1 axes move: the element order is unchanged, so this is a copy, not a permutation - a
            // native device copy (WebGPU copyBufferToBuffer), no kernel. (The executor usually avoids even this by
            // handing the input buffer over as a view; see GraphExecutor's zero-copy view-op block.)
            int count = ctx.Inputs[0].ElementCount;
            if (count > 0) ctx.Outputs[0].Data.SubView(0, count).CopyFrom(ctx.Inputs[0].Data.SubView(0, count));
            return;
        }
        reg.Transpose.Transpose(ctx.Inputs[0].Data, ctx.Outputs[0].Data,
            ctx.Inputs[0].Shape, perm);
    }

    /// <summary>
    /// True when transposing <paramref name="shape"/> by <paramref name="perm"/> leaves the elements in the SAME memory
    /// order - i.e. only size-1 axes move (the axes larger than 1 keep their relative order). Such a Transpose is a
    /// reshape. Common in streaming / batch-1 graphs: torch's (b f) d c -> (b d) f c rearrange with f = 1 exports as
    /// one (MEASURED, Video Depth Anything: many of its 89 Transposes per frame).
    /// </summary>
    public static bool IsOrderPreserving(int[] shape, int[] perm)
    {
        if (perm.Length != shape.Length) return false;
        int last = -1;
        foreach (var p in perm)
        {
            if (p < 0 || p >= shape.Length) return false;
            if (shape[p] == 1) continue;
            if (p < last) return false;
            last = p;
        }
        return true;
    }
}

// ═══════════════════════════════════════════════════════════
//  New operators — full ONNX coverage (batch 2)
// ═══════════════════════════════════════════════════════════

// ── GlobalMaxPool ──

public class GlobalMaxPoolOperator(OperatorRegistry reg) : IOnnxOperator
{
    public string OpType => "GlobalMaxPool";
    public int[][] InferOutputShapes(int[][] inputs, Dictionary<string, object> attrs)
    {
        // [N, C, H, W] → [N, C, 1, 1]
        var shape = inputs[0].ToArray();
        for (int i = 2; i < shape.Length; i++) shape[i] = 1;
        return new[] { shape };
    }
    public void Execute(OnnxOpContext ctx)
    {
        // GlobalMaxPool = ReduceMax over spatial dims
        var shape = ctx.Inputs[0].Shape;
        int N = shape[0], C = shape[1];
        int spatial = 1;
        for (int i = 2; i < shape.Length; i++) spatial *= shape[i];
        reg.Reductions.ReduceMax(ctx.Inputs[0].Data, ctx.Outputs[0].Data, N * C, spatial, 1);
    }
}

// ── Trilu (triangular part of a matrix) ──

public class TriluOperator(OperatorRegistry reg) : IOnnxOperator
{
    public string OpType => "Trilu";
    public int[][] InferOutputShapes(int[][] inputs, Dictionary<string, object> attrs) => new[] { inputs[0] };
    public void Execute(OnnxOpContext ctx)
    {
        int upper = ctx.GetInt("upper", 1);
        int k = 0;
        if (ctx.Inputs.Length > 1)
        {
            var kVals = ctx.TryGetInputValues(1);
            if (kVals != null && kVals.Length > 0) k = (int)kVals[0];
        }

        var shape = ctx.Inputs[0].Shape;
        int rows = shape[^2], cols = shape[^1];
        int total = ctx.Inputs[0].ElementCount;
        int batchStride = rows * cols;

        // GPU path: params buffer [rows, cols, k, upper, batchStride]
        var paramsData = new float[] { rows, cols, k, upper, batchStride };
        var paramsBuf = reg.ParamsView(paramsData);
        reg.ElementWise.Trilu(ctx.Inputs[0].Data, ctx.Outputs[0].Data, paramsBuf, total);
    }
}

// ── NonMaxSuppression ──

