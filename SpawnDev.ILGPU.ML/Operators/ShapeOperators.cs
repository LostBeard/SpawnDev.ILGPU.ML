using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.Tensors;
using static SpawnDev.ILGPU.ML.Operators.BroadcastHelper;

namespace SpawnDev.ILGPU.ML.Operators;

/// <summary>
/// Zero-copy shape manipulation operators.
/// When input and output share the same buffer, no GPU work is needed.
/// When they don't (graph executor allocated a separate output), we do a trivial copy.
/// </summary>

public class ReshapeOperator(OperatorRegistry reg) : IOnnxOperator
{
    public string OpType => "Reshape";
    public int[][] InferOutputShapes(int[][] inputs, Dictionary<string, object> attrs)
    {
        // opset-1 form: the target shape is a "shape" ATTRIBUTE (the GGUF builder emits this).
        // opset-5+ form: it's a second input tensor, resolved at compile time elsewhere → keep inputs[0].
        var attrShape = GetShapeAttr(attrs);
        if (attrShape != null)
        {
            int inputElems = inputs[0].Aggregate(1, (a, b) => a * b);
            var resolved = ResolveReshape(attrShape, inputs[0], inputElems);
            if (resolved != null) return new[] { resolved };
        }
        return new[] { inputs[0] }; // resolved from the shape input at graph compile time
    }
    public void Execute(OnnxOpContext ctx)
    {
        // Reshape only relabels dimensions — the element order is identical — so move the data with a native
        // device-to-device CopyFrom (WebGPU CopyBufferToBuffer / queue-ordered on every backend) instead of a
        // Scale(×1) KERNEL dispatch (shader compile + bind group + dispatch). Reshape runs ~4×/layer (~112×/decode
        // step on qwen); this drops that many shader dispatches to native copies. Sync CopyFrom of a kernel output
        // is correct + ordered on all 6 backends (SpawnDev.ILGPU local.7+; the device→device throw was removed).
        int count = Math.Min(ctx.Inputs[0].ElementCount, ctx.Outputs[0].ElementCount);
        if (count > 0)
            ctx.Outputs[0].Data.SubView(0, count).CopyFrom(ctx.Inputs[0].Data.SubView(0, count));

        // Target shape: the opset-5 shape INPUT (from a Concat of Shape values) takes precedence; otherwise
        // the opset-1 "shape" ATTRIBUTE (the GGUF builder's form — e.g. attention reshapes to [1,seq,heads,dim]).
        // Without this the output keeps its compiled rank and a downstream Transpose's perm length no longer
        // matches the rank → it falls back to a reverse permutation and silently corrupts the result.
        var targetShape = ctx.TryGetInputValues(1); // float[] from a runtime shape input, if present
        long[]? target = (targetShape != null && targetShape.Length > 0)
            ? targetShape.Select(v => (long)v).ToArray()
            : GetShapeAttr(ctx.Attributes);
        if (target != null && target.Length > 0)
        {
            var resolved = ResolveReshape(target, ctx.Inputs[0].Shape, ctx.Inputs[0].ElementCount);
            if (resolved != null) ctx.Outputs[0].Shape = resolved;
        }
    }

    private static long[]? GetShapeAttr(Dictionary<string, object> attrs)
    {
        if (!attrs.TryGetValue("shape", out var v)) return null;
        return v switch
        {
            long[] l => l,
            int[] i => i.Select(x => (long)x).ToArray(),
            System.Text.Json.JsonElement je when je.ValueKind == System.Text.Json.JsonValueKind.Array
                => je.EnumerateArray().Select(e => e.GetInt64()).ToArray(),
            _ => null,
        };
    }

    /// <summary>Resolve a reshape target against the input (handle -1 infer and 0 copy-from-input);
    /// returns null if it doesn't divide the element count evenly.</summary>
    private static int[]? ResolveReshape(long[] target, int[] inShape, int inputElems)
    {
        var resolved = target.Select(v => (int)v).ToArray();
        for (int j = 0; j < resolved.Length; j++)
            if (resolved[j] == 0 && j < inShape.Length) resolved[j] = inShape[j];
        int negIdx = Array.IndexOf(resolved, -1);
        if (negIdx >= 0)
        {
            int known = 1;
            for (int j = 0; j < resolved.Length; j++) if (j != negIdx && resolved[j] > 0) known *= resolved[j];
            resolved[negIdx] = known > 0 ? inputElems / known : 1;
        }
        // d >= 0, not > 0: an EMPTY input reshapes to a shape with a zero dim ([1,0,4] -> [1,0,2,2], SAM 2's no-box path). Safe: with a
        // non-empty input any zero makes the product 0 != inputElems, so a zero only passes when the input really is empty.
        return resolved.All(d => d >= 0) && resolved.Aggregate(1L, (a, b) => a * b) == inputElems ? resolved : null;
    }
}

public class UnsqueezeOperator(OperatorRegistry reg) : IOnnxOperator
{
    public string OpType => "Unsqueeze";
    public int[][] InferOutputShapes(int[][] inputs, Dictionary<string, object> attrs)
    {
        // Unsqueeze inserts size-1 dimensions at the specified axes
        if (attrs.TryGetValue("axes", out var axesObj) && axesObj is long[] axes)
        {
            var inShape = inputs[0];
            int outRank = inShape.Length + axes.Length;
            var outShape = new int[outRank];

            // Normalize negative axes
            var normalizedAxes = new HashSet<int>();
            foreach (var ax in axes)
            {
                int a = (int)ax;
                if (a < 0) a += outRank;
                normalizedAxes.Add(a);
            }

            int inIdx = 0;
            for (int i = 0; i < outRank; i++)
            {
                if (normalizedAxes.Contains(i))
                    outShape[i] = 1;
                else
                    outShape[i] = inIdx < inShape.Length ? inShape[inIdx++] : 1;
            }
            return new[] { outShape };
        }
        // If axes come from input[1] (opset >= 13), shape resolved at runtime
        return new[] { inputs[0] };
    }
    public void Execute(OnnxOpContext ctx)
    {
        // Unsqueeze changes shape but data is identical — copy input to output
        int count = Math.Min(ctx.Inputs[0].ElementCount, ctx.Outputs[0].ElementCount);
        if (count > 0)
            reg.ElementWise.Scale(ctx.Inputs[0].Data.SubView(0, count),
                ctx.Outputs[0].Data.SubView(0, count), count, 1f);
    }
}

public class SqueezeOperator(OperatorRegistry reg) : IOnnxOperator
{
    public string OpType => "Squeeze";
    public int[][] InferOutputShapes(int[][] inputs, Dictionary<string, object> attrs)
    {
        // Squeeze removes size-1 dimensions at the specified axes
        if (attrs.TryGetValue("axes", out var axesObj) && axesObj is long[] axes)
        {
            var inShape = inputs[0];
            var normalizedAxes = new HashSet<int>();
            foreach (var ax in axes)
            {
                int a = (int)ax;
                if (a < 0) a += inShape.Length;
                normalizedAxes.Add(a);
            }
            var outShape = new List<int>();
            for (int i = 0; i < inShape.Length; i++)
            {
                if (!normalizedAxes.Contains(i))
                    outShape.Add(inShape[i]);
            }
            return new[] { outShape.ToArray() };
        }
        // No axes specified: remove all size-1 dims
        return new[] { inputs[0].Where(d => d != 1).ToArray() };
    }
    public void Execute(OnnxOpContext ctx)
    {
        int count = Math.Min(ctx.Inputs[0].ElementCount, ctx.Outputs[0].ElementCount);
        if (count > 0)
            reg.ElementWise.Scale(ctx.Inputs[0].Data.SubView(0, count),
                ctx.Outputs[0].Data.SubView(0, count), count, 1f);
    }
}

/// <summary>Constant: output is a constant value (stored as initializer). No-op at runtime.</summary>
public class ConstantOperator : IOnnxOperator
{
    public string OpType => "Constant";
    public int[][] InferOutputShapes(int[][] inputs, Dictionary<string, object> attrs)
        => new[] { new[] { 1 } };
    public void Execute(OnnxOpContext ctx) { }
}

/// <summary>Cast: type conversion. For float→float, this is a copy.
/// For float→int, truncates toward zero (matching numpy/ONNX behavior).</summary>
public class CastOperator(OperatorRegistry reg) : IOnnxOperator
{
    public string OpType => "Cast";
    public int[][] InferOutputShapes(int[][] inputs, Dictionary<string, object> attrs)
        => new[] { inputs[0] };
    public void Execute(OnnxOpContext ctx)
    {
        // ONNX 'to' attribute: 1=float, 6=int32, 7=int64, 9=bool, 11=double
        int targetType = ctx.GetInt("to", 1);
        int count = ctx.Inputs[0].ElementCount;

        // For small tensors (shape vectors, scalars), use pre-read constant values.
        // Shape tensors may only exist in ConstantData/runtime constants — their GPU buffers
        // can be empty if they were produced by folded/eliminated nodes.
        var inVals = ctx.TryGetInputValues(0);
        // Only the CPU fast path when the constant value length matches the tensor's element count. The runtime
        // CPU shape interpreter can publish a (correct) shape value whose length differs from a mis-inferred
        // input buffer's ElementCount; copying that into the count-sized output view would throw. In that case
        // fall through to the GPU path (operates on the actual buffer), which stays self-consistent.
        if (inVals != null && inVals.Length == count && count <= 64)
        {
            float[] result;
            if (targetType == 6 || targetType == 7 || targetType == 12 || targetType == 5 || targetType == 3 || targetType == 2)
                result = inVals.Select(v => (float)Math.Truncate(v)).ToArray();
            else
                result = inVals.ToArray();
            // Direct CPU->GPU upload (was AllocatePermanent + Scale leak). Under CUDA-graph capture route it
            // through the arena stable-slot + captured GPU CopyFrom (see CaptureConstWrite) so replay reproduces it.
            if (SpawnDev.ILGPU.ML.Graph.GraphExecutor.UseCaptureParamSlots)
                Kernels.CaptureParamArena.CaptureConstWrite(reg.Accelerator, ctx.Outputs[0].Data.SubView(0, count), result);
            else
                ctx.Outputs[0].Data.SubView(0, count).CopyFromCPU(result);
            return;
        }

        if (targetType == 6 || targetType == 7 || targetType == 12 || targetType == 5 || targetType == 3 || targetType == 2)
        {
            // Cast to integer type: truncate toward zero (like C-style cast)
            reg.ElementWise.Truncate(ctx.Inputs[0].Data, ctx.Outputs[0].Data, count);
        }
        else
        {
            // Float-to-float or other: just copy (native GPU→GPU, not Scale×1)
            ctx.Outputs[0].Data.SubView(0, count).CopyFrom(ctx.Inputs[0].Data.SubView(0, count));
        }
    }
}

public class FloorOperator(OperatorRegistry reg) : IOnnxOperator
{
    public string OpType => "Floor";
    public int[][] InferOutputShapes(int[][] inputs, Dictionary<string, object> attrs)
        => new[] { inputs[0] };
    public void Execute(OnnxOpContext ctx)
    {
        reg.ElementWise.Floor(ctx.Inputs[0].Data, ctx.Outputs[0].Data, ctx.Inputs[0].ElementCount);
    }
}

public class CeilOperator(OperatorRegistry reg) : IOnnxOperator
{
    public string OpType => "Ceil";
    public int[][] InferOutputShapes(int[][] inputs, Dictionary<string, object> attrs)
        => new[] { inputs[0] };
    public void Execute(OnnxOpContext ctx)
    {
        reg.ElementWise.Ceil(ctx.Inputs[0].Data, ctx.Outputs[0].Data, ctx.Inputs[0].ElementCount);
    }
}

public class LogOperator(OperatorRegistry reg) : IOnnxOperator
{
    public string OpType => "Log";
    public int[][] InferOutputShapes(int[][] inputs, Dictionary<string, object> attrs)
        => new[] { inputs[0] };
    public void Execute(OnnxOpContext ctx)
    {
        reg.ElementWise.Log(ctx.Inputs[0].Data, ctx.Outputs[0].Data, ctx.Inputs[0].ElementCount);
    }
}

public class MinOperator(OperatorRegistry reg) : IOnnxOperator
{
    public string OpType => "Min";
    public int[][] InferOutputShapes(int[][] inputs, Dictionary<string, object> attrs)
        => new[] { TensorHelpers.BroadcastShape(inputs[0], inputs[1]) };
    public void Execute(OnnxOpContext ctx)
    {
        var a = ctx.Inputs[0]; var b = ctx.Inputs[1];
        if (a.ElementCount == b.ElementCount && a.ElementCount == ctx.Outputs[0].ElementCount)
            reg.ElementWise.Min(a.Data, b.Data, ctx.Outputs[0].Data, a.ElementCount);
        else
            BroadcastBinaryOp(ctx, reg, (x, y) => MathF.Min(x, y), BroadcastOp.Min);
    }
}

public class MaxOnnxOperator(OperatorRegistry reg) : IOnnxOperator
{
    public string OpType => "Max";
    public int[][] InferOutputShapes(int[][] inputs, Dictionary<string, object> attrs)
        => new[] { TensorHelpers.BroadcastShape(inputs[0], inputs[1]) };
    public void Execute(OnnxOpContext ctx)
    {
        var a = ctx.Inputs[0]; var b = ctx.Inputs[1];
        if (a.ElementCount == b.ElementCount && a.ElementCount == ctx.Outputs[0].ElementCount)
            reg.ElementWise.Max(a.Data, b.Data, ctx.Outputs[0].Data, a.ElementCount);
        else
            BroadcastBinaryOp(ctx, reg, (x, y) => MathF.Max(x, y), BroadcastOp.Max);
    }
}

/// <summary>Upsample: resize using nearest or linear mode. Scales from second input.</summary>
public class UpsampleOperator(OperatorRegistry reg) : IOnnxOperator
{
    public string OpType => "Upsample";
    public int[][] InferOutputShapes(int[][] inputs, Dictionary<string, object> attrs)
        => new[] { inputs[0] }; // Actual shape depends on scales tensor — resolved at runtime
    public void Execute(OnnxOpContext ctx)
    {
        var input = ctx.Inputs[0];
        var output = ctx.Outputs[0];
        string mode = ctx.GetString("mode", "nearest");

        // For nearest mode: each output element copies from the nearest input element
        // Output shape should already be allocated by the executor based on compiled shapes
        if (mode == "nearest")
        {
            // Use the Resize operator's nearest-neighbor implementation
            reg.ElementWise.NearestUpsample(input.Data, output.Data,
                input.Shape, output.Shape);
        }
        else
        {
            // Linear mode — use bilinear upsample
            int inH = input.Shape.Length >= 4 ? input.Shape[2] : input.Shape[0];
            int inW = input.Shape.Length >= 4 ? input.Shape[3] : input.Shape[1];
            int outH = output.Shape.Length >= 4 ? output.Shape[2] : output.Shape[0];
            int outW = output.Shape.Length >= 4 ? output.Shape[3] : output.Shape[1];
            int channels = input.ElementCount / (inH * inW);
            reg.ElementWise.BilinearUpsample(input.Data, output.Data,
                channels, inH, inW, outH, outW);
        }
    }
}

/// <summary>Shape: outputs the shape of the input as a 1D tensor of dimension values (stored as float).</summary>
public class ShapeOperator(OperatorRegistry reg) : IOnnxOperator
{
    public string OpType => "Shape";

    /// <summary>
    /// The [start, end) window of the shape this node returns. Opset 15 added <c>start</c> / <c>end</c> (negative = from
    /// the back, clamped to [0, rank]): <c>Shape(x, start=0, end=1)</c> is x's batch dim alone. Ignoring them returned
    /// the WHOLE shape - RaCo-ALIKED's patch Reshape (batch x 512 from Shape(images)[0:1]) then became [2,3,1,1] and two
    /// valid 3x3 convs made [2,12,-3,-3], "Slice crashed" at load (2026-09-30). Every Shape path uses this one rule:
    /// the operator, the compile-time fold (GraphCompiler) and the runtime output shape (GraphExecutor).
    /// </summary>
    public static (int Start, int End) Window(int rank, IReadOnlyDictionary<string, object>? attrs)
    {
        static long Get(IReadOnlyDictionary<string, object>? a, string k, long dflt)
            => a != null && a.TryGetValue(k, out var v) && v != null ? Convert.ToInt64(v) : dflt;
        long start = Get(attrs, "start", 0), end = Get(attrs, "end", rank);
        if (start < 0) start += rank;
        if (end < 0) end += rank;
        start = Math.Clamp(start, 0, rank);
        end = Math.Clamp(end, 0, rank);
        if (end < start) end = start;
        return ((int)start, (int)end);
    }

    /// <summary><see cref="Window(int, IReadOnlyDictionary{string, object}?)"/> for the compiler's JSON attributes.</summary>
    public static (int Start, int End) Window(int rank, IReadOnlyDictionary<string, System.Text.Json.JsonElement>? attrs)
    {
        var boxed = new Dictionary<string, object>();
        if (attrs != null)
            foreach (var k in new[] { "start", "end" })
                if (attrs.TryGetValue(k, out var v) && v.ValueKind == System.Text.Json.JsonValueKind.Number) boxed[k] = v.GetInt64();
        return Window(rank, boxed);
    }

    public int[][] InferOutputShapes(int[][] inputs, Dictionary<string, object> attrs)
    {
        var (s, e) = Window(inputs[0].Length, attrs);
        return new[] { new[] { e - s } };
    }

    public void Execute(OnnxOpContext ctx)
    {
        // Output the input's shape dimensions (the [start, end) window) as float values.
        var shape = ctx.Inputs[0].Shape;
        var (s, e) = Window(shape.Length, ctx.Attributes);
        var shapeData = new float[e - s];
        for (int i = 0; i < shapeData.Length; i++)
            shapeData[i] = shape[s + i];
        if (shapeData.Length == 0) return;
        // Direct CPU->GPU upload (was AllocatePermanent + Scale leak).
        ctx.Outputs[0].Data.SubView(0, shapeData.Length).CopyFromCPU(shapeData);
    }
}

public class FlattenOperator(OperatorRegistry reg) : IOnnxOperator
{
    public string OpType => "Flatten";
    public int[][] InferOutputShapes(int[][] inputs, Dictionary<string, object> attrs)
    {
        int axis = attrs.ContainsKey("axis") ? Convert.ToInt32(attrs["axis"]) : 1;
        if (axis < 0) axis += inputs[0].Length;
        int dim0 = 1; for (int i = 0; i < axis; i++) dim0 *= inputs[0][i];
        int dim1 = 1; for (int i = axis; i < inputs[0].Length; i++) dim1 *= inputs[0][i];
        return new[] { new[] { dim0, dim1 } };
    }
    public void Execute(OnnxOpContext ctx)
    {
        // Flatten is just a reshape — data layout doesn't change, just copy input to output
        int count = Math.Min(ctx.Inputs[0].ElementCount, ctx.Outputs[0].ElementCount);
        if (count > 0)
            reg.ElementWise.Scale(ctx.Inputs[0].Data.SubView(0, count),
                ctx.Outputs[0].Data.SubView(0, count), count, 1f);
    }
}

/// <summary>Tile: repeat a tensor along each dimension by specified counts.</summary>
public class TileOperator(OperatorRegistry reg) : IOnnxOperator
{
    public string OpType => "Tile";

    /// <summary>ONNX Tile: <c>out[i] = in[i] * repeats[i]</c>.</summary>
    /// <remarks>
    /// The compiler resolves this properly in <c>GraphCompiler</c> (it needs the repeats VALUES, which are a
    /// tensor input, and the output buffer is allocated from the shape it computes). This override only has
    /// the shapes, so it can still do the right thing when the repeats were folded into an attribute; the
    /// input shape is the last-resort answer, NOT a silent "no tiling" as it used to be.
    /// </remarks>
    public int[][] InferOutputShapes(int[][] inputs, Dictionary<string, object> attrs)
    {
        if (attrs.TryGetValue("_resolved_repeats", out var rObj) && rObj is long[] reps && inputs.Length > 0)
        {
            var shape = (int[])inputs[0].Clone();
            for (int i = 0; i < shape.Length; i++)
                shape[i] *= (int)Math.Max(0, i < reps.Length ? reps[i] : 1);
            return new[] { shape };
        }
        return new[] { inputs[0] };
    }

    public void Execute(OnnxOpContext ctx)
    {
        var input = ctx.Inputs[0];
        var output = ctx.Outputs[0];
        int inCount = input.ElementCount;
        int outCount = output.ElementCount;
        var inShape = input.Shape;
        var outShape = output.Shape;

        // Repeats, in the same precedence order Slice uses for its params: compiler-resolved attribute
        // first (most reliable - it is what the output buffer was SIZED from), then the runtime constant.
        int[]? repeats = null;
        var resolved = ctx.GetInts("_resolved_repeats");
        if (resolved.Length > 0) repeats = resolved;
        else if (ctx.TryGetInputValues(1) is float[] rf) repeats = rf.Select(v => (int)v).ToArray();

        // Whisper's decoder gets its repeats from a Concat of runtime dims, so the COMPILER cannot resolve
        // them and the output was sized from whatever shape the graph happened to be compiled for. Recompute
        // the true shape here from the runtime repeats and publish it - Tensor.Shape is settable for exactly
        // this. Anything else means writing the right values into a tensor that still claims the wrong shape,
        // and every downstream node reads Shape.
        if (repeats != null && inShape.Length > 0)
        {
            var trueShape = (int[])inShape.Clone();
            for (int d = 0; d < trueShape.Length; d++)
                trueShape[d] = inShape[d] * Math.Max(0, d < repeats.Length ? repeats[d] : 1);
            int trueCount = 1;
            foreach (var d in trueShape) trueCount *= d;

            if (trueCount != outCount)
            {
                if (output.Data.Length >= trueCount)
                {
                    output.Shape = trueShape;      // buffer is big enough; just correct the metadata
                }
                else
                {
                    // The whole mask subgraph is dynamic (repeats come from a Concat of runtime dims), so
                    // static inference sized this output from a placeholder - here, 1 element for a [1,4]
                    // tile. Rent the real thing and hand it back: the executor registers ctx.Outputs AFTER
                    // Execute, so replacing the entry is how a dynamically-sized op publishes its result.
                    output = ctx.Pool.Rent(trueShape, "tile_out");
                    ctx.Outputs[0] = output;
                }
                outShape = trueShape;
                outCount = trueCount;
            }
        }

        // Nothing to do when the output is the same size as the input: repeats are all 1 (or absent).
        if (inCount == outCount)
        {
            reg.ElementWise.Scale(input.Data.SubView(0, inCount), output.Data.SubView(0, outCount), inCount, 1f);
            return;
        }

        // Tiling ONLY on the outermost axis is a straight run of copies of the whole flat buffer, which
        // stays on the GPU. Any inner-axis repeat is NOT: [1,1,4,1] tiled by [1,1,1,4] must become
        // 0,0,0,0, 1,1,1,1, ... and a block copy would produce 0,1,2,3, 0,1,2,3 - the old code took this
        // path for ANY outCount % inCount == 0 and quietly produced that wrong answer.
        bool outerAxisOnly = true;
        if (repeats != null)
            for (int d = 1; d < inShape.Length && d < repeats.Length; d++)
                if (repeats[d] != 1) { outerAxisOnly = false; break; }

        if (outerAxisOnly && inCount > 0 && outCount % inCount == 0)
        {
            int tiles = outCount / inCount;
            for (int t = 0; t < tiles; t++)
                reg.ElementWise.Scale(input.Data.SubView(0, inCount),
                    output.Data.SubView((long)t * inCount, inCount), inCount, 1f);
            return;
        }

        // General N-D tile on the DEVICE: every output coordinate maps back to the input by modulo per axis. This
        // used to need the input's values on the host (TryGetInputValues, which only exists for small constants), so
        // a tile of a COMPUTED tensor - Parakeet's relative-position index, [1,1,T] tiled by [1,T,1] - threw
        // "input values are not available on the CPU". The input is already where the kernel reads it.
        if (inShape.Length > 0 && outShape.Length == inShape.Length)
        {
            reg.MissingElementWise.Tile(input.Data, output.Data, inShape, outShape);
            return;
        }

        // Refuse rather than emit a partial copy. A wrong Tile does not throw downstream - it produces a
        // plausible tensor of the right shape and the model quietly returns nonsense, which is exactly how
        // this operator hid a broken causal mask. Failing here names the node instead.
        throw new InvalidOperationException(
            $"Tile cannot produce [{string.Join(",", outShape)}] from [{string.Join(",", inShape)}]: "
            + $"repeats={(repeats == null ? "unresolved" : string.Join(",", repeats))}, and the input values are "
            + "not available on the CPU for a general N-D tile. A partial copy here would silently corrupt the graph.");
    }
}

/// <summary>CumSum: cumulative sum along an axis.</summary>
public class CumSumOperator(OperatorRegistry reg) : IOnnxOperator
{
    public string OpType => "CumSum";
    public int[][] InferOutputShapes(int[][] inputs, Dictionary<string, object> attrs)
        => new[] { inputs[0] };
    public void Execute(OnnxOpContext ctx)
    {
        var input = ctx.Inputs[0];
        var output = ctx.Outputs[0];
        var shape = input.Shape;
        var axisVals = ctx.TryGetInputValues(1);
        int axis = axisVals != null && axisVals.Length > 0 ? (int)axisVals[0] : 0;
        if (axis < 0) axis += shape.Length;
        int exclusive = ctx.GetInt("exclusive", 0);
        int reverse = ctx.GetInt("reverse", 0);

        int outer = 1; for (int i = 0; i < axis; i++) outer *= shape[i];
        int axisSize = shape[axis];
        int inner = 1; for (int i = axis + 1; i < shape.Length; i++) inner *= shape[i];

        // GPU path: one thread per output element (gather, not scatter — WebGL TF compatible)
        var paramsData = new float[] { axisSize, inner, exclusive, reverse };
        var paramsBuf = reg.ParamsView(paramsData);
        reg.ElementWise.CumSum(input.Data, output.Data, paramsBuf, outer * axisSize * inner);
    }
}

/// <summary>OneHot: generate one-hot encoded tensor from indices.</summary>
public class OneHotOperator(OperatorRegistry reg) : IOnnxOperator
{
    public string OpType => "OneHot";
    public int[][] InferOutputShapes(int[][] inputs, Dictionary<string, object> attrs)
        => new[] { inputs[0] }; // Dynamic — depends on depth
    public void Execute(OnnxOpContext ctx)
    {
        var indices = ctx.Inputs[0];
        var output = ctx.Outputs[0];
        int axis = ctx.GetInt("axis", -1);

        var idxVals = ctx.TryGetInputValues(0);
        var depthVals = ctx.TryGetInputValues(1);
        var valueVals = ctx.TryGetInputValues(2);

        if (idxVals != null && depthVals != null && valueVals != null)
        {
            int depth = (int)depthVals[0];
            float offValue = valueVals.Length > 0 ? valueVals[0] : 0f;
            float onValue = valueVals.Length > 1 ? valueVals[1] : 1f;

            int outCount = output.ElementCount;
            var result = new float[outCount];
            Array.Fill(result, offValue);

            for (int i = 0; i < idxVals.Length; i++)
            {
                int idx = (int)idxVals[i];
                if (idx < 0) idx += depth;
                if (idx >= 0 && idx < depth && i * depth + idx < outCount)
                    result[i * depth + idx] = onValue;
            }

            output.Data.SubView(0, outCount).CopyFromCPU(result);
        }
    }
}

/// <summary>GatherElements: index into data along an axis using indices tensor.</summary>
public class GatherElementsOperator(OperatorRegistry reg) : IOnnxOperator
{
    public string OpType => "GatherElements";
    public int[][] InferOutputShapes(int[][] inputs, Dictionary<string, object> attrs)
        => new[] { inputs[1] }; // output shape = indices shape
    public void Execute(OnnxOpContext ctx)
    {
        var data = ctx.Inputs[0];
        var indices = ctx.Inputs[1];
        var output = ctx.Outputs[0];
        int axis = ctx.GetInt("axis", 0);
        if (axis < 0) axis += data.Shape.Length;

        int outCount = output.ElementCount;
        var idxVals = ctx.TryGetInputValues(1);
        var dataVals = ctx.TryGetInputValues(0);

        if (idxVals != null && dataVals != null)
        {
            var result = new float[outCount];
            var shape = data.Shape;
            var idxShape = indices.Shape;
            var strides = new int[shape.Length];
            strides[^1] = 1;
            for (int i = shape.Length - 2; i >= 0; i--) strides[i] = strides[i + 1] * shape[i + 1];

            for (int i = 0; i < outCount; i++)
            {
                int remaining = i;
                int srcIdx = 0;
                for (int d = idxShape.Length - 1; d >= 0; d--)
                {
                    int coord = remaining % idxShape[d];
                    remaining /= idxShape[d];
                    if (d == axis)
                    {
                        int gatherIdx = (int)idxVals[i];
                        if (gatherIdx < 0) gatherIdx += shape[d];
                        srcIdx += gatherIdx * strides[d];
                    }
                    else
                        srcIdx += coord * strides[d];
                }
                result[i] = srcIdx >= 0 && srcIdx < dataVals.Length ? dataVals[srcIdx] : 0f;
            }
            output.Data.SubView(0, outCount).CopyFromCPU(result);
        }
        else
        {
            // ⚠️ This used to be `output = data` - copy the input, IGNORE the indices. A silently wrong
            // answer of exactly the right shape, and the ONLY branch that ran for any model computing its
            // indices at runtime, which is what relative-position attention does. ZipVoice's text encoder
            // has four of these and diverged from onnxruntime by 18.6% of peak because of it.
            var idxShape = indices.Shape;
            int outer = 1, inner = 1;
            for (int d = 0; d < axis; d++) outer *= idxShape[d];
            for (int d = axis + 1; d < idxShape.Length; d++) inner *= idxShape[d];
            int idxAxis = axis < idxShape.Length ? idxShape[axis] : 1;
            int dataAxis = axis < data.Shape.Length ? data.Shape[axis] : 1;

            reg.Gather.GatherElements(indices: indices.Data, data: data.Data, output: output.Data,
                outer: outer, idxAxis: idxAxis, inner: inner, dataAxis: dataAxis);
        }
    }
}

/// <summary>
/// ONNX Mod. fmod=1: truncated remainder (sign of the dividend, C fmod). fmod=0 (the default, integer inputs):
/// floored remainder (sign of the DIVISOR, Python %). Both paths used to be truncated, so -4096 came out where
/// ONNX says 61440: RaCo-ALIKED's DKD pad amount, (-H*W) mod 65536, was wrong and every keypoint with it
/// (2026-10-01). The host-constant path also flattened broadcasting to `i % len`; BroadcastBinaryOp's is
/// shape-aware, so both paths go through it.
/// </summary>
public class ModOperator(OperatorRegistry reg) : IOnnxOperator
{
    public string OpType => "Mod";
    public int[][] InferOutputShapes(int[][] inputs, Dictionary<string, object> attrs)
        => new[] { Tensors.TensorHelpers.BroadcastShape(inputs[0], inputs[1]) };

    /// <summary>Floored integer remainder (see ElementWiseKernels.BroadcastFloorModOp - same formula).</summary>
    internal static float FloorMod(float a, float b)
    {
        int ia = (int)a, ib = (int)b;
        if (ib == 0) return 0f;
        int r = ia % ib;
        if (r != 0 && (r < 0) != (ib < 0)) r += ib;
        return r;
    }

    public void Execute(OnnxOpContext ctx)
    {
        if (ctx.GetInt("fmod", 0) != 0)
            BroadcastHelper.BroadcastBinaryOp(ctx, reg, (x, y) => y != 0 ? x % y : 0f, BroadcastOp.Mod);
        else
            BroadcastHelper.BroadcastBinaryOp(ctx, reg, FloorMod, BroadcastOp.FloorMod);
    }
}

// ═══════════════════════════════════════════════════════════
//  New operators — full ONNX coverage (batch 3)
// ═══════════════════════════════════════════════════════════

// ── Bitwise operators (operate on float-encoded integers) ──

public class BitwiseAndOperator(OperatorRegistry reg) : IOnnxOperator
{
    public string OpType => "BitwiseAnd";
    public int[][] InferOutputShapes(int[][] inputs, Dictionary<string, object> attrs)
        => new[] { Tensors.TensorHelpers.BroadcastShape(inputs[0], inputs[1]) };
    public void Execute(OnnxOpContext ctx) =>
        BroadcastHelper.BroadcastBinaryOp(ctx, reg, (a, b) => (float)((int)a & (int)b), BroadcastOp.BitwiseAnd);
}

public class BitwiseOrOperator(OperatorRegistry reg) : IOnnxOperator
{
    public string OpType => "BitwiseOr";
    public int[][] InferOutputShapes(int[][] inputs, Dictionary<string, object> attrs)
        => new[] { Tensors.TensorHelpers.BroadcastShape(inputs[0], inputs[1]) };
    public void Execute(OnnxOpContext ctx) =>
        BroadcastHelper.BroadcastBinaryOp(ctx, reg, (a, b) => (float)((int)a | (int)b), BroadcastOp.BitwiseOr);
}

public class BitwiseXorOperator(OperatorRegistry reg) : IOnnxOperator
{
    public string OpType => "BitwiseXor";
    public int[][] InferOutputShapes(int[][] inputs, Dictionary<string, object> attrs)
        => new[] { Tensors.TensorHelpers.BroadcastShape(inputs[0], inputs[1]) };
    public void Execute(OnnxOpContext ctx) =>
        BroadcastHelper.BroadcastBinaryOp(ctx, reg, (a, b) => (float)((int)a ^ (int)b), BroadcastOp.BitwiseXor);
}

public class BitwiseNotOperator(OperatorRegistry reg) : IOnnxOperator
{
    public string OpType => "BitwiseNot";
    public int[][] InferOutputShapes(int[][] inputs, Dictionary<string, object> attrs) => new[] { inputs[0] };
    public void Execute(OnnxOpContext ctx)
    {
        int count = ctx.Inputs[0].ElementCount;
        reg.ElementWise.UnaryOp(ctx.Inputs[0].Data, ctx.Outputs[0].Data, count,
            BitwiseNotSpec);
    }
    private static float BitwiseNotImpl(float x) => (float)(~(int)x);
    private static readonly DelegateSpecialization<Func<float, float>> BitwiseNotSpec = new(BitwiseNotImpl);
}

public class BitShiftOperator(OperatorRegistry reg) : IOnnxOperator
{
    public string OpType => "BitShift";
    public int[][] InferOutputShapes(int[][] inputs, Dictionary<string, object> attrs)
        => new[] { Tensors.TensorHelpers.BroadcastShape(inputs[0], inputs[1]) };
    public void Execute(OnnxOpContext ctx)
    {
        string direction = ctx.GetString("direction", "LEFT");
        if (direction == "LEFT")
            BroadcastHelper.BroadcastBinaryOp(ctx, reg, (a, b) => (float)((int)a << (int)b), BroadcastOp.BitShiftLeft);
        else
            BroadcastHelper.BroadcastBinaryOp(ctx, reg, (a, b) => (float)((int)a >> (int)b), BroadcastOp.BitShiftRight);
    }
}

// ── Quantization operators ──

public class DequantizeLinearOperator(OperatorRegistry reg) : IOnnxOperator
{
    public string OpType => "DequantizeLinear";
    public int[][] InferOutputShapes(int[][] inputs, Dictionary<string, object> attrs) => new[] { inputs[0] };
    public void Execute(OnnxOpContext ctx)
    {
        // y = (x - zero_point) * scale
        var x = ctx.Inputs[0]; var scale = ctx.Inputs[1];
        var zp = ctx.Inputs.Length > 2 ? ctx.Inputs[2] : null;
        int count = x.ElementCount;

        // A NATIVE int8/uint8 weight has no fp32 buffer (Data is empty) - it is stored quantized, at a
        // quarter of the fp32 bytes, and widened HERE at use. Widen into a pooled temp and continue with
        // the existing arithmetic, so scale/zero_point broadcasting behaviour is unchanged. The expanded
        // form is transient: it exists for this op, not as a resident copy alongside the weight.
        if (x.DType is Tensors.TensorDataType.Int8 or Tensors.TensorDataType.UInt8)
        {
            var widened = ctx.Pool.Rent(x.Shape);
            if (x.DType == Tensors.TensorDataType.Int8)
                reg.IntConvert.Int8ToFloat(x.AsView<sbyte>(), widened.Data, count);
            else
                reg.IntConvert.UInt8ToFloat(x.AsView<byte>(), widened.Data, count);
            x = widened;
        }
        // ⚠️ scale and zero_point are PER-TENSOR (1 element) or per-axis - almost never x's element count.
        // `Sub`/`Mul` index BOTH operands with the dispatch index, so they read `count` elements out of a
        // 1-element zero_point: OOB. MEASURED 2026-08-30 - loading Xenova/distilgpt2
        // decoder_with_past_model_quantized.onnx died with "Assertion Failed: X index out of bounds" in
        // ElementWiseKernels.Sub on the CPU backend; on a GPU backend the same read is silent garbage.
        // QuantizeLinear, the inverse op right below, already avoided exactly this ("Div reads OOB for
        // 1-element scale against count>1") - Dequantize never got the same treatment.
        // Broadcast* index the right operand as [i % C], which is identity when C == count, so this is
        // correct for per-tensor, per-axis AND fully-elementwise scales alike.
        int scaleCount = scale.ElementCount;
        if (zp != null)
        {
            // x - zero_point → temp, then temp * scale → output
            // Pool.Rent (no name) keeps buffer alive until session dispose — safe for WebGPU command batching
            var temp = ctx.Pool.Rent(x.Shape);
            reg.ElementWise.BroadcastSub(x.Data, zp.Data, temp.Data, count, zp.ElementCount);
            reg.ElementWise.BroadcastMul(temp.Data, scale.Data, ctx.Outputs[0].Data, count, scaleCount);
        }
        else
        {
            reg.ElementWise.BroadcastMul(x.Data, scale.Data, ctx.Outputs[0].Data, count, scaleCount);
        }
    }
}

public class QuantizeLinearOperator(OperatorRegistry reg) : IOnnxOperator
{
    public string OpType => "QuantizeLinear";
    public int[][] InferOutputShapes(int[][] inputs, Dictionary<string, object> attrs) => new[] { inputs[0] };
    public void Execute(OnnxOpContext ctx)
    {
        // y = clamp(round(x / scale) + zero_point, qmin, qmax)
        var x = ctx.Inputs[0]; var scale = ctx.Inputs[1];
        int count = x.ElementCount;
        int scaleCount = scale.ElementCount;
        // Use Reciprocal + BroadcastMul to divide by scale safely (Div reads OOB for 1-element scale against count>1)
        // temp avoids WebGPU aliasing: Round/Clip need separate input/output buffers (same buffer = validation error)
        var recipScale = ctx.Pool.Rent(scale.Shape);
        var temp = ctx.Pool.Rent(x.Shape);
        reg.ElementWise.Reciprocal(scale.Data, recipScale.Data, scaleCount);
        reg.ElementWise.BroadcastMul(x.Data, recipScale.Data, ctx.Outputs[0].Data, count, scaleCount);
        reg.ElementWise.Round(ctx.Outputs[0].Data, temp.Data, count);
        // AddBias broadcasts zp[i % C] so 1-element zp tensor adds correctly to all positions
        if (ctx.Inputs.Length > 2 && ctx.Inputs[2] != null)
            reg.ElementWise.AddBias(temp.Data, ctx.Inputs[2].Data, count, ctx.Inputs[2].ElementCount);
        reg.ElementWise.Clip(temp.Data, ctx.Outputs[0].Data, count, 0f, 255f);
    }
}

public class DynamicQuantizeLinearOperator(OperatorRegistry reg) : IOnnxOperator
{
    public string OpType => "DynamicQuantizeLinear";
    public int[][] InferOutputShapes(int[][] inputs, Dictionary<string, object> attrs)
        => new[] { inputs[0], new[] { 1 }, new[] { 1 } }; // y, y_scale, y_zero_point
    public void Execute(OnnxOpContext ctx)
    {
        // ONNX DynamicQuantizeLinear: compute uint8 quantization from input range
        // y_scale = (max(0, max(x)) - min(0, min(x))) / 255
        // y_zero_point = saturate(round(-min(0, min(x)) / y_scale))
        // y = saturate(round(x / y_scale) + y_zero_point, 0, 255)
        int count = ctx.Inputs[0].ElementCount;
        var input = ctx.Inputs[0].Data;

        // Try constant path first (avoids GPU→CPU readback, works on all backends)
        var xVals = ctx.TryGetInputValues(0);
        if (xVals != null)
        {
            float xMax = Math.Max(0f, xVals.Max());
            float xMin = Math.Min(0f, xVals.Min());
            float yScale = (xMax - xMin) / 255f;
            if (yScale == 0f) yScale = 1f;
            float yZeroPoint = MathF.Max(0f, MathF.Min(255f, MathF.Round(-xMin / yScale)));
            var result = xVals.Select(x => MathF.Max(0f, MathF.Min(255f, MathF.Round(x / yScale) + yZeroPoint))).ToArray();
            ctx.Outputs[0].Data.SubView(0, count).CopyFromCPU(result);
            ctx.Outputs[1].Data.SubView(0, 1).CopyFromCPU(new[] { yScale });
            ctx.Outputs[2].Data.SubView(0, 1).CopyFromCPU(new[] { yZeroPoint });
            return;
        }

        // GPU path: reductions for min/max, then fused quantize kernel
        var maxBuf = ctx.Pool.Rent(new[] { 1 });
        var minBuf = ctx.Pool.Rent(new[] { 1 });
        reg.Reductions.ReduceMax(input, maxBuf.Data, 1, count, 1);
        reg.Reductions.ReduceMin(input, minBuf.Data, 1, count, 1);
        // Fused kernel: reads max/min scalars on GPU, computes scale/zp/quantized output
        reg.ElementWise.DynamicQuantize(input, ctx.Outputs[0].Data, ctx.Outputs[1].Data,
            ctx.Outputs[2].Data, maxBuf.Data, minBuf.Data, count);
    }
}

// ── CastLike ──

public class CastLikeOperator(OperatorRegistry reg) : IOnnxOperator
{
    public string OpType => "CastLike";
    public int[][] InferOutputShapes(int[][] inputs, Dictionary<string, object> attrs) => new[] { inputs[0] };
    public void Execute(OnnxOpContext ctx)
    {
        // CastLike: cast input to same type as target_type input. Our engine is all float32.
        int count = ctx.Inputs[0].ElementCount;
        ctx.Outputs[0].Data.SubView(0, count).CopyFrom(ctx.Inputs[0].Data.SubView(0, count));
    }
}

// ── Compress ──

public class CompressOperator(OperatorRegistry reg) : IOnnxOperator
{
    public string OpType => "Compress";
    public int[][] InferOutputShapes(int[][] inputs, Dictionary<string, object> attrs)
    {
        // Output size depends on runtime condition values — estimate as input size
        return new[] { new[] { inputs[0].Aggregate(1, (a, b) => a * b) } };
    }
    public void Execute(OnnxOpContext ctx)
    {
        // Compress: select elements where condition is non-zero
        // CPU fallback — Compress is rare in inference
        var condVals = ctx.TryGetInputValues(1);
        if (condVals != null)
        {
            var inputVals = ctx.TryGetInputValues(0);
            if (inputVals != null)
            {
                var result = new List<float>();
                for (int i = 0; i < Math.Min(inputVals.Length, condVals.Length); i++)
                    if (condVals[i] != 0f) result.Add(inputVals[i]);
                if (result.Count > 0)
                {
                    ctx.Outputs[0].Data.SubView(0, result.Count).CopyFromCPU(result.ToArray());
                }
            }
        }
    }
}

// ── EyeLike ──

public class EyeLikeOperator(OperatorRegistry reg) : IOnnxOperator
{
    public string OpType => "EyeLike";
    public int[][] InferOutputShapes(int[][] inputs, Dictionary<string, object> attrs) => new[] { inputs[0] };
    public void Execute(OnnxOpContext ctx)
    {
        var shape = ctx.Inputs[0].Shape;
        int rows = shape[^2], cols = shape[^1];
        int k = ctx.GetInt("k", 0);
        var data = new float[rows * cols];
        for (int i = 0; i < rows; i++)
        {
            int j = i + k;
            if (j >= 0 && j < cols) data[i * cols + j] = 1f;
        }
        ctx.Outputs[0].Data.SubView(0, rows * cols).CopyFromCPU(data);
    }
}

// ── LRN (Local Response Normalization) ──

public class LRNOperator(OperatorRegistry reg) : IOnnxOperator
{
    public string OpType => "LRN";
    public int[][] InferOutputShapes(int[][] inputs, Dictionary<string, object> attrs) => new[] { inputs[0] };
    public void Execute(OnnxOpContext ctx)
    {
        // LRN: y[n,c,h,w] = x[n,c,h,w] / (bias + alpha/size * sum(x[n,c',h,w]^2))^beta
        int size = ctx.GetInt("size", 5);
        float alpha = ctx.GetFloat("alpha", 0.0001f);
        float beta = ctx.GetFloat("beta", 0.75f);
        float bias = ctx.GetFloat("bias", 1f);

        var shape = ctx.Inputs[0].Shape;
        int C = shape[1];
        int spatial = 1;
        for (int i = 2; i < shape.Length; i++) spatial *= shape[i];
        int halfSize = size / 2;
        int total = ctx.Inputs[0].ElementCount;

        // GPU path: params buffer [C, spatial, halfSize, size], fparams [alpha, beta, bias]
        var paramsData = new float[] { C, spatial, halfSize, size };
        var paramsBuf = reg.ParamsView(paramsData);
        var fparamsData = new float[] { alpha, beta, bias };
        var fparamsBuf = reg.ParamsView(fparamsData);
        reg.ElementWise.LRN(ctx.Inputs[0].Data, ctx.Outputs[0].Data, paramsBuf, fparamsBuf, total);
    }
}

// ── MeanVarianceNormalization ──

public class MeanVarianceNormalizationOperator(OperatorRegistry reg) : IOnnxOperator
{
    public string OpType => "MeanVarianceNormalization";
    public int[][] InferOutputShapes(int[][] inputs, Dictionary<string, object> attrs) => new[] { inputs[0] };
    public void Execute(OnnxOpContext ctx)
    {
        if (!TryGpu(ctx))
            ExecuteHost(ctx, ResolveAxes(ctx), OperatorInputReader.Require(reg, ctx, 0, OpType, "X"));
    }

    public async Task ExecuteAsync(OnnxOpContext ctx)
    {
        if (!TryGpu(ctx))
            ExecuteHost(ctx, ResolveAxes(ctx),
                await OperatorInputReader.RequireAsync(reg, ctx, 0, OpType, "X").ConfigureAwait(false));
    }

    private static (int[] shape, int[] axes, float eps) ResolveAxes(OnnxOpContext ctx)
    {
        var shape = ctx.Inputs[0].Shape;
        int rank = shape.Length;
        float eps = 1e-9f;
        int[] axes;
        if (ctx.Attributes.TryGetValue("axes", out var axObj) && axObj is long[] axLong)
            axes = axLong.Select(a => (int)(a < 0 ? a + rank : a)).ToArray();
        else
            axes = rank == 4 ? new[] { 0, 2, 3 } : Enumerable.Range(0, rank).Where(i => i != 1).ToArray();
        return (shape, axes, eps);
    }

    /// <summary>True when a GPU kernel handled the op (NCHW keep-channel or contiguous suffix).</summary>
    private bool TryGpu(OnnxOpContext ctx)
    {
        var (shape, axes, eps) = ResolveAxes(ctx);
        int rank = shape.Length;

        // GPU fast path: NCHW keep-channel (ONNX default axes {0,2,3}).
        if (rank == 4 && IsAxesSet(axes, 0, 2, 3))
        {
            int N = shape[0], C = shape[1], H = shape[2], W = shape[3];
            reg.Normalization.MeanVarianceNormNchwKeepChannel(
                ctx.Inputs[0].Data, ctx.Outputs[0].Data, N, C, H, W, eps);
            return true;
        }

        // GPU fast path: reduce over a suffix of dims → contiguous [groups, red].
        if (TryContiguousSuffix(shape, axes, out int groups, out int red))
        {
            reg.Normalization.MeanVarianceNormContiguous(
                ctx.Inputs[0].Data, ctx.Outputs[0].Data, groups, red, eps);
            return true;
        }
        return false;
    }

    private void ExecuteHost(OnnxOpContext ctx, (int[] shape, int[] axes, float eps) plan, float[] xVals)
    {
        var (shape, axes, eps) = plan;
        int rank = shape.Length;
        var axisSet = new HashSet<int>(axes);
        var strides = new int[rank];
        strides[rank - 1] = 1;
        for (int d = rank - 2; d >= 0; d--) strides[d] = strides[d + 1] * shape[d + 1];

        int reductionSize = 1;
        foreach (int a in axes) reductionSize *= shape[a];
        int totalElements = xVals.Length;
        var result = new float[totalElements];
        var keepDims = Enumerable.Range(0, rank).Where(d => !axisSet.Contains(d)).ToArray();
        var keepShape = keepDims.Select(d => shape[d]).ToArray();
        int keepTotal = keepShape.Length > 0 ? keepShape.Aggregate(1, (a, b) => a * b) : 1;

        for (int g = 0; g < keepTotal; g++)
        {
            var keepCoords = new int[keepDims.Length];
            int tmp = g;
            for (int i = keepDims.Length - 1; i >= 0; i--)
            {
                keepCoords[i] = tmp % keepShape[i];
                tmp /= keepShape[i];
            }
            var indices = new List<int>();
            CollectIndices(shape, axes, axisSet, keepDims, keepCoords, strides, 0, 0, indices);
            float mean = 0f;
            foreach (int idx in indices) mean += xVals[idx];
            mean /= indices.Count;
            float variance = 0f;
            foreach (int idx in indices)
            {
                float diff = xVals[idx] - mean;
                variance += diff * diff;
            }
            variance /= indices.Count;
            float invStd = 1f / MathF.Sqrt(variance + eps);
            foreach (int idx in indices)
                result[idx] = (xVals[idx] - mean) * invStd;
        }
        ctx.Outputs[0].Data.SubView(0, result.Length).CopyFromCPU(result);
    }

    private static bool IsAxesSet(int[] axes, params int[] expected)
    {
        if (axes.Length != expected.Length) return false;
        var set = new HashSet<int>(axes);
        foreach (var e in expected) if (!set.Contains(e)) return false;
        return true;
    }

    /// <summary>True when axes are exactly the trailing dims → layout is [groups, red] contiguous.</summary>
    private static bool TryContiguousSuffix(int[] shape, int[] axes, out int groups, out int red)
    {
        groups = 1; red = 1;
        int rank = shape.Length;
        if (axes.Length == 0 || axes.Length >= rank) return false;
        var sorted = axes.OrderBy(a => a).ToArray();
        int first = rank - axes.Length;
        for (int i = 0; i < sorted.Length; i++)
            if (sorted[i] != first + i) return false;
        for (int d = 0; d < first; d++) groups *= shape[d];
        for (int d = first; d < rank; d++) red *= shape[d];
        return groups > 0 && red > 0;
    }

    private static void CollectIndices(int[] shape, int[] axes, HashSet<int> axisSet, int[] keepDims, int[] keepCoords, int[] strides, int dim, int baseIdx, List<int> indices)
    {
        if (dim == shape.Length) { indices.Add(baseIdx); return; }
        if (axisSet.Contains(dim))
        {
            for (int i = 0; i < shape[dim]; i++)
                CollectIndices(shape, axes, axisSet, keepDims, keepCoords, strides, dim + 1, baseIdx + i * strides[dim], indices);
        }
        else
        {
            int keepIdx = Array.IndexOf(keepDims, dim);
            CollectIndices(shape, axes, axisSet, keepDims, keepCoords, strides, dim + 1, baseIdx + keepCoords[keepIdx] * strides[dim], indices);
        }
    }
}

// ── Random operators ──

public class RandomNormalOperator(OperatorRegistry reg) : IOnnxOperator
{
    public string OpType => "RandomNormal";
    public int[][] InferOutputShapes(int[][] inputs, Dictionary<string, object> attrs)
    {
        var shape = attrs.ContainsKey("shape") ? ((long[])attrs["shape"]).Select(x => (int)x).ToArray() : new[] { 1 };
        return new[] { shape };
    }
    public void Execute(OnnxOpContext ctx)
    {
        float mean = ctx.GetFloat("mean", 0f);
        float scale = ctx.GetFloat("scale", 1f);
        int count = ctx.Outputs[0].ElementCount;
        var data = new float[count];
        if (reg.RandomAtMean) { Array.Fill(data, mean); ctx.Outputs[0].Data.SubView(0, count).CopyFromCPU(data); return; }   // OperatorRegistry.RandomAtMean
        var rng = new Random(reg.SeedFor(ctx));
        for (int i = 0; i < count; i++)
        {
            // Box-Muller transform
            double u1 = 1.0 - rng.NextDouble();
            double u2 = rng.NextDouble();
            data[i] = (float)(mean + scale * Math.Sqrt(-2.0 * Math.Log(u1)) * Math.Cos(2.0 * Math.PI * u2));
        }
        ctx.Outputs[0].Data.SubView(0, count).CopyFromCPU(data);
    }
}

public class RandomNormalLikeOperator(OperatorRegistry reg) : IOnnxOperator
{
    public string OpType => "RandomNormalLike";
    public int[][] InferOutputShapes(int[][] inputs, Dictionary<string, object> attrs) => new[] { inputs[0] };
    public void Execute(OnnxOpContext ctx) => new RandomNormalOperator(reg).Execute(ctx);
}

public class RandomUniformOperator(OperatorRegistry reg) : IOnnxOperator
{
    public string OpType => "RandomUniform";
    public int[][] InferOutputShapes(int[][] inputs, Dictionary<string, object> attrs)
    {
        var shape = attrs.ContainsKey("shape") ? ((long[])attrs["shape"]).Select(x => (int)x).ToArray() : new[] { 1 };
        return new[] { shape };
    }
    public void Execute(OnnxOpContext ctx)
    {
        float low = ctx.GetFloat("low", 0f);
        float high = ctx.GetFloat("high", 1f);
        int count = ctx.Outputs[0].ElementCount;
        var data = new float[count];
        if (reg.RandomAtMean) { Array.Fill(data, (low + high) * 0.5f); ctx.Outputs[0].Data.SubView(0, count).CopyFromCPU(data); return; }   // OperatorRegistry.RandomAtMean
        var rng = new Random(reg.SeedFor(ctx));
        for (int i = 0; i < count; i++)
            data[i] = low + (float)rng.NextDouble() * (high - low);
        ctx.Outputs[0].Data.SubView(0, count).CopyFromCPU(data);
    }
}

public class RandomUniformLikeOperator(OperatorRegistry reg) : IOnnxOperator
{
    public string OpType => "RandomUniformLike";
    public int[][] InferOutputShapes(int[][] inputs, Dictionary<string, object> attrs) => new[] { inputs[0] };
    public void Execute(OnnxOpContext ctx) => new RandomUniformOperator(reg).Execute(ctx);
}

// ── ReverseSequence ──

public class ReverseSequenceOperator(OperatorRegistry reg) : IOnnxOperator
{
    public string OpType => "ReverseSequence";
    public int[][] InferOutputShapes(int[][] inputs, Dictionary<string, object> attrs) => new[] { inputs[0] };
    public void Execute(OnnxOpContext ctx)
    {
        int batchAxis = ctx.GetInt("batch_axis", 1);
        int timeAxis = ctx.GetInt("time_axis", 0);
        var shape = ctx.Inputs[0].Shape;
        int batchSize = shape[batchAxis];
        int timeSize = shape[timeAxis];
        int innerSize = 1;
        for (int d = Math.Max(batchAxis, timeAxis) + 1; d < shape.Length; d++) innerSize *= shape[d];
        int total = ctx.Inputs[0].ElementCount;

        // GPU path: one thread per element, reads seqLens from GPU
        var paramsData = new float[] { batchAxis, timeAxis, batchSize, timeSize, innerSize };
        var paramsBuf = reg.ParamsView(paramsData);
        reg.ElementWise.ReverseSequence(ctx.Inputs[0].Data, ctx.Outputs[0].Data,
            ctx.Inputs[1].Data, paramsBuf, total);
    }
}

// ── Scatter (deprecated, use ScatterElements) ──

public class ScatterOperator(OperatorRegistry reg) : IOnnxOperator
{
    public string OpType => "Scatter";
    public int[][] InferOutputShapes(int[][] inputs, Dictionary<string, object> attrs) => new[] { inputs[0] };
    public void Execute(OnnxOpContext ctx) => new ScatterElementsOperator(reg).Execute(ctx);
}

// ── Unique ──

public class UniqueOperator(OperatorRegistry reg) : IOnnxOperator
{
    public string OpType => "Unique";
    public int[][] InferOutputShapes(int[][] inputs, Dictionary<string, object> attrs)
        => new[] { inputs[0], inputs[0], inputs[0], new[] { 1 } }; // Y, indices, inverse_indices, counts
    public void Execute(OnnxOpContext ctx)
        => ExecuteCore(ctx, OperatorInputReader.Require(reg, ctx, 0, OpType, "X"));

    public async Task ExecuteAsync(OnnxOpContext ctx)
        => ExecuteCore(ctx, await OperatorInputReader.RequireAsync(reg, ctx, 0, OpType, "X").ConfigureAwait(false));

    private void ExecuteCore(OnnxOpContext ctx, float[] xVals)
    {
        int sorted = ctx.GetInt("sorted", 1);

        // Find unique values preserving first-occurrence order
        var uniqueValues = new List<float>();
        var firstIdx = new List<int>(); // index of first occurrence
        var inverseMap = new int[xVals.Length]; // maps each input to its unique index
        var valueToUniqueIdx = new Dictionary<float, int>();

        for (int i = 0; i < xVals.Length; i++)
        {
            if (!valueToUniqueIdx.TryGetValue(xVals[i], out int uid))
            {
                uid = uniqueValues.Count;
                valueToUniqueIdx[xVals[i]] = uid;
                uniqueValues.Add(xVals[i]);
                firstIdx.Add(i);
            }
            inverseMap[i] = uid;
        }

        // Sort if requested
        if (sorted != 0)
        {
            var sortOrder = Enumerable.Range(0, uniqueValues.Count)
                .OrderBy(i => uniqueValues[i]).ToArray();
            var remapping = new int[uniqueValues.Count];
            for (int i = 0; i < sortOrder.Length; i++) remapping[sortOrder[i]] = i;

            var sortedValues = sortOrder.Select(i => uniqueValues[i]).ToList();
            var sortedFirstIdx = sortOrder.Select(i => firstIdx[i]).ToList();
            uniqueValues = sortedValues;
            firstIdx = sortedFirstIdx;
            for (int i = 0; i < inverseMap.Length; i++) inverseMap[i] = remapping[inverseMap[i]];
        }

        // Compute counts
        var counts = new float[uniqueValues.Count];
        foreach (int uid in inverseMap) counts[uid]++;

        // Output 0: Y (unique values)
        int yLen = Math.Min(uniqueValues.Count, ctx.Outputs[0].ElementCount);
        if (yLen > 0)
            ctx.Outputs[0].Data.SubView(0, yLen).CopyFromCPU(uniqueValues.ToArray().AsSpan(0, yLen).ToArray());

        // Output 1: indices (first occurrence of each unique value)
        if (ctx.Outputs.Length > 1 && ctx.Outputs[1] != null)
        {
            var idxArr = firstIdx.Select(i => (float)i).ToArray();
            int idxLen = Math.Min(idxArr.Length, ctx.Outputs[1].ElementCount);
            if (idxLen > 0)
                ctx.Outputs[1].Data.SubView(0, idxLen).CopyFromCPU(idxArr.AsSpan(0, idxLen).ToArray());
        }

        // Output 2: inverse_indices (maps each input element to its unique index)
        if (ctx.Outputs.Length > 2 && ctx.Outputs[2] != null)
        {
            var invArr = inverseMap.Select(i => (float)i).ToArray();
            int invLen = Math.Min(invArr.Length, ctx.Outputs[2].ElementCount);
            if (invLen > 0)
                ctx.Outputs[2].Data.SubView(0, invLen).CopyFromCPU(invArr.AsSpan(0, invLen).ToArray());
        }

        // Output 3: counts (how many times each unique value appears)
        if (ctx.Outputs.Length > 3 && ctx.Outputs[3] != null)
        {
            int cntLen = Math.Min(counts.Length, ctx.Outputs[3].ElementCount);
            if (cntLen > 0)
                ctx.Outputs[3].Data.SubView(0, cntLen).CopyFromCPU(counts.AsSpan(0, cntLen).ToArray());
        }
    }
}

// ── Window functions ──

public class HannWindowOperator(OperatorRegistry reg) : IOnnxOperator
{
    public string OpType => "HannWindow";
    public int[][] InferOutputShapes(int[][] inputs, Dictionary<string, object> attrs)
    {
        var sizeVals = inputs.Length > 0 ? inputs[0] : new[] { 1 };
        return new[] { sizeVals };
    }
    public void Execute(OnnxOpContext ctx)
    {
        var sizeVals = ctx.TryGetInputValues(0);
        int size = sizeVals != null && sizeVals.Length > 0 ? (int)sizeVals[0] : 1;
        var data = new float[size];
        for (int i = 0; i < size; i++)
            data[i] = 0.5f * (1f - MathF.Cos(2f * MathF.PI * i / (size - 1)));
        ctx.Outputs[0].Data.SubView(0, size).CopyFromCPU(data);
    }
}

public class HammingWindowOperator(OperatorRegistry reg) : IOnnxOperator
{
    public string OpType => "HammingWindow";
    public int[][] InferOutputShapes(int[][] inputs, Dictionary<string, object> attrs) => new HannWindowOperator(reg).InferOutputShapes(inputs, attrs);
    public void Execute(OnnxOpContext ctx)
    {
        var sizeVals = ctx.TryGetInputValues(0);
        int size = sizeVals != null && sizeVals.Length > 0 ? (int)sizeVals[0] : 1;
        var data = new float[size];
        for (int i = 0; i < size; i++)
            data[i] = 0.54f - 0.46f * MathF.Cos(2f * MathF.PI * i / (size - 1));
        ctx.Outputs[0].Data.SubView(0, size).CopyFromCPU(data);
    }
}

public class BlackmanWindowOperator(OperatorRegistry reg) : IOnnxOperator
{
    public string OpType => "BlackmanWindow";
    public int[][] InferOutputShapes(int[][] inputs, Dictionary<string, object> attrs) => new HannWindowOperator(reg).InferOutputShapes(inputs, attrs);
    public void Execute(OnnxOpContext ctx)
    {
        var sizeVals = ctx.TryGetInputValues(0);
        int size = sizeVals != null && sizeVals.Length > 0 ? (int)sizeVals[0] : 1;
        var data = new float[size];
        for (int i = 0; i < size; i++)
        {
            float t = 2f * MathF.PI * i / (size - 1);
            data[i] = 0.42f - 0.5f * MathF.Cos(t) + 0.08f * MathF.Cos(2f * t);
        }
        ctx.Outputs[0].Data.SubView(0, size).CopyFromCPU(data);
    }
}

// ── Multinomial ──

public class MultinomialOperator(OperatorRegistry reg) : IOnnxOperator
{
    public string OpType => "Multinomial";
    public int[][] InferOutputShapes(int[][] inputs, Dictionary<string, object> attrs)
    {
        int sampleSize = attrs.ContainsKey("sample_size") ? Convert.ToInt32(attrs["sample_size"]) : 1;
        return new[] { new[] { inputs[0][0], sampleSize } };
    }
    public void Execute(OnnxOpContext ctx)
    {
        // Multinomial: sample indices from log-probability distribution
        // Input: [batch, num_classes] log-probabilities
        // Output: [batch, sample_size] sampled class indices
        var logProbs = ctx.TryGetInputValues(0);
        int sampleSize = ctx.GetInt("sample_size", 1);
        var rng = new Random(reg.SeedFor(ctx));

        var shape = ctx.Inputs[0].Shape;
        int batch = shape[0], numClasses = shape[1];
        var result = new float[batch * sampleSize];

        for (int b = 0; b < batch; b++)
        {
            // Convert log-probs to cumulative probabilities
            var probs = new float[numClasses];
            float maxLogProb = float.NegativeInfinity;
            for (int c = 0; c < numClasses; c++)
            {
                float lp = logProbs != null ? logProbs[b * numClasses + c] : 0f;
                if (lp > maxLogProb) maxLogProb = lp;
            }
            float sumExp = 0f;
            for (int c = 0; c < numClasses; c++)
            {
                float lp = logProbs != null ? logProbs[b * numClasses + c] : 0f;
                probs[c] = MathF.Exp(lp - maxLogProb);
                sumExp += probs[c];
            }
            // Normalize and build CDF
            float cumSum = 0f;
            for (int c = 0; c < numClasses; c++)
            {
                probs[c] /= sumExp;
                cumSum += probs[c];
                probs[c] = cumSum;
            }
            // Sample
            for (int s = 0; s < sampleSize; s++)
            {
                float u = (float)rng.NextDouble();
                int idx = 0;
                for (int c = 0; c < numClasses; c++)
                    if (u <= probs[c]) { idx = c; break; }
                result[b * sampleSize + s] = idx;
            }
        }

        int copyLen = Math.Min(result.Length, ctx.Outputs[0].ElementCount);
        if (copyLen < result.Length) { var t = new float[copyLen]; Array.Copy(result, t, copyLen); ctx.Outputs[0].Data.SubView(0, copyLen).CopyFromCPU(t); }
        else ctx.Outputs[0].Data.SubView(0, copyLen).CopyFromCPU(result);
    }
}

// ── Loss functions (training) ──

public class NegativeLogLikelihoodLossOperator(OperatorRegistry reg) : IOnnxOperator
{
    public string OpType => "NegativeLogLikelihoodLoss";
    public int[][] InferOutputShapes(int[][] inputs, Dictionary<string, object> attrs)
    {
        string reduction = attrs.ContainsKey("reduction") ? attrs["reduction"].ToString()! : "mean";
        if (reduction == "none") return new[] { inputs.Length > 1 ? inputs[1] : new[] { inputs[0][0] } };
        return new[] { new[] { 1 } };
    }
    public void Execute(OnnxOpContext ctx)
    {
        // NLLLoss: -sum(target * log_prob) / N
        // Input[0] = log-probabilities [N, C], Input[1] = target [N] (class indices)
        var logProbs = OperatorInputReader.Require(reg, ctx, 0, OpType, "log_probs");
        var targets = OperatorInputReader.Require(reg, ctx, 1, OpType, "target");
        var shape = ctx.Inputs[0].Shape;
        int N = shape[0], C = shape.Length > 1 ? shape[1] : 1;
        float loss = 0f;
        for (int n = 0; n < N; n++)
        {
            int target = (int)targets[n];
            if (target >= 0 && target < C)
                loss -= logProbs[n * C + target];
        }
        string reduction = ctx.GetString("reduction", "mean");
        if (reduction == "mean" && N > 0) loss /= N;
        ctx.Outputs[0].Data.SubView(0, 1).CopyFromCPU(new[] { loss });
    }
}

public class SoftmaxCrossEntropyLossOperator(OperatorRegistry reg) : IOnnxOperator
{
    public string OpType => "SoftmaxCrossEntropyLoss";
    public int[][] InferOutputShapes(int[][] inputs, Dictionary<string, object> attrs)
    {
        string reduction = attrs.ContainsKey("reduction") ? attrs["reduction"].ToString()! : "mean";
        if (reduction == "none") return new[] { new[] { inputs[0][0] }, inputs[0] };
        return new[] { new[] { 1 }, inputs[0] };
    }
    /// <remarks>
    /// On the device (2026-11-04, training M1). The previous body read the logits back to the host, ignored the
    /// <c>ignore_index</c> attribute, skipped out-of-range targets but still divided by every row - a mean that disagreed with
    /// the ONNX spec (mean over the rows NOT ignored) whenever a row was masked, which is how a language-model loss masks the
    /// prompt. Rank-2 scores [N, C] (a class axis of 1 with no trailing dims); class weights are not supported.
    /// </remarks>
    public void Execute(OnnxOpContext ctx)
    {
        var scores = ctx.Inputs[0];
        if (scores.Shape.Length != 2)
            throw new NotSupportedException($"SoftmaxCrossEntropyLoss: scores must be [N, C]; got [{string.Join(",", scores.Shape)}] (reshape first)");
        if (ctx.Inputs.Length > 2 && ctx.Inputs[2] != null && ctx.Inputs[2].ElementCount > 0)
            throw new NotSupportedException("SoftmaxCrossEntropyLoss: class weights are not supported");
        int N = scores.Shape[0], C = scores.Shape[1];
        int reduction = ctx.GetString("reduction", "mean") switch
        {
            "none" => 0, "mean" => 1, "sum" => 2,
            var r => throw new NotSupportedException($"SoftmaxCrossEntropyLoss: reduction '{r}'"),
        };
        // ONNX: no ignore_index attribute = nothing is ignored.
        int ignore = ctx.Attributes.ContainsKey("ignore_index") ? ctx.GetInt("ignore_index", int.MinValue) : int.MinValue;
        var scratch = ctx.Pool.Rent(new[] { 1 + N }, "_ce_loss_stats");
        reg.Backward.SoftmaxCrossEntropyLoss(scores.Data, ctx.Inputs[1].Data, ctx.Outputs[0].Data,
            ctx.Outputs.Length > 1 ? ctx.Outputs[1].Data : null, scratch.Data, N, C, ignore, reduction);
        ctx.Pool.Return(scratch);
    }
}
