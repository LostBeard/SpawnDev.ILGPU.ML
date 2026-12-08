using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.Graph;
using SpawnDev.ILGPU.ML.Tensors;

namespace SpawnDev.ILGPU.ML.Operators;

/// <summary>
/// An attention the flash fusion (<c>GraphOptimizer.FuseAttention</c>) does not take: a real mask or bias, a <c>Where</c>, a form it does not know.
/// <c>GraphOptimizer.FuseChunkableAttention</c> folds the chain scores = A·B (MatMul / FusedScaledMatMul) → elementwise steps (Mul, Div, Add, Sub, Cast,
/// Where, each with any other inputs) → Softmax(axis −1) → [Cast] → probs·V into this one node; the original nodes travel in the <c>subgraph</c> attribute.
/// <para>
/// When the scores fit (one buffer within the device's limit, and on WebGPU / WebGL one dispatch within <c>DiTKernels.MaxAttentionPairsPerDispatch</c>)
/// it runs those same operators on the whole tensors: the result is the original graph's, bit for bit. Past that (12-07, Lore: SD 1.5 at 768 x 768
/// asked for a 4 GB scores tensor; an unfused attention is the general form of that failure) it runs them per leading index and chunk of query rows,
/// each other input sliced to the chunk by its broadcast shape, each chunk its own submission in the browser. The scores are never held whole.
/// </para>
/// </summary>
public class ChunkedAttentionOperator(OperatorRegistry reg) : IOnnxOperator
{
    public string OpType => "ChunkedAttention";

    /// <summary>The most score floats one piece may hold; null: the device's buffer limit (and, on WebGPU / WebGL, the per-dispatch pair cap). Internal: tests force chunks.</summary>
    internal static long? ScoreFloatsOverride { get; set; }

    private readonly Dictionary<string, (List<GraphNode> Nodes, List<Dictionary<string, object>> Attrs)> _parsed = new(StringComparer.Ordinal);

    private (List<GraphNode> Nodes, List<Dictionary<string, object>> Attrs) Parse(Dictionary<string, object> attrs)
    {
        var json = (string)attrs["subgraph"];
        lock (_parsed)
        {
            if (_parsed.TryGetValue(json, out var p)) return p;
            var g = ModelGraph.FromJson(json);
            p = (g.Nodes, g.Nodes.Select(n => n.GetTypedAttributes()).ToList());
            _parsed[json] = p;
            return p;
        }
    }

    // a sub-node's input: "$" the previous step's output, "#k" the fused node's input k
    private static int Ref(string r) => r == "$" ? -1 : int.Parse(r.AsSpan(1));

    public int[][] InferOutputShapes(int[][] inputs, Dictionary<string, object> attrs)
    {
        var (nodes, subAttrs) = Parse(attrs);
        int[] cur = Array.Empty<int>();
        for (int i = 0; i < nodes.Count; i++)
        {
            var ins = nodes[i].Inputs.Select(r => Ref(r) is var k && k < 0 ? cur : inputs[k]).ToArray();
            cur = reg.Resolve(nodes[i].OpType).InferOutputShapes(ins, subAttrs[i])[0];
        }
        return new[] { cur };
    }

    public void Execute(OnnxOpContext ctx)
    {
        var (nodes, subAttrs) = Parse(ctx.Attributes);
        var a = ctx.Inputs[0]; var b = ctx.Inputs[1]; var v = ctx.Inputs[2];
        var sShape = reg.Resolve(nodes[0].OpType).InferOutputShapes(new[] { a.Shape, b.Shape }, subAttrs[0])[0];
        int rank = sShape.Length;
        int Sq = rank >= 2 ? sShape[^2] : 1, Sk = sShape[^1];
        long L = 1; for (int i = 0; i < rank - 2; i++) L *= sShape[i];
        var acc = reg.Accelerator;
        bool gpuBrowser = acc.AcceleratorType is AcceleratorType.WebGPU or AcceleratorType.WebGL;
        long cap = ScoreFloatsOverride ?? Math.Min(Ltx.LtxDecodeTiling.Limit(acc, null) / 4, int.MaxValue);
        if (gpuBrowser) cap = Math.Min(cap, Trellis2.DiTKernels.MaxAttentionPairsPerDispatch);

        if (L * Sq * Sk <= cap || !Chunkable(ctx, a, b, v, L, Sq, Sk))
        {
            RunChain(ctx, nodes, subAttrs, ctx.Inputs, ctx.InputNames, ctx.Outputs[0]);
            return;
        }

        int D = a.Shape[^1], Dv = v.Shape[^1];
        int rowsPer = (int)Math.Clamp(cap / Math.Max(1, Sk), 1, Sq);
        var temps = new List<Tensor>();
        bool webgpu = acc.AcceleratorType == AcceleratorType.WebGPU;
        // WebGPU binds a storage view only at a 256-byte-aligned offset: an unaligned slice goes through a pooled copy (copies need 4-byte alignment)
        Tensor In(Tensor src, long off, long len, int[] shape)
        {
            if (!webgpu || off * 4 % 256 == 0) return new Tensor(src.Data.SubView(off, len), shape);
            var t = ctx.Pool.Rent(shape, "_chunked_attn_in"); temps.Add(t);
            t.Data.SubView(0, len).CopyFrom(src.Data.SubView(off, len));
            return new Tensor(t.Data.SubView(0, len), shape);
        }
        var fin = new Tensor[ctx.Inputs.Length];
        for (long l = 0; l < L; l++)
            for (int r0 = 0; r0 < Sq; r0 += rowsPer)
            {
                int rows = Math.Min(rowsPer, Sq - r0);
                fin[0] = In(a, (l * Sq + r0) * D, (long)rows * D, new[] { rows, D });
                fin[1] = In(b, l * D * Sk, (long)D * Sk, new[] { D, Sk });
                fin[2] = In(v, l * Sk * Dv, (long)Sk * Dv, new[] { Sk, Dv });
                for (int k = 3; k < ctx.Inputs.Length; k++) fin[k] = SliceOther(ctx.Inputs[k], l, L, r0, rows, Sq, Sk, In);
                long oOff = (l * Sq + r0) * Dv, oLen = (long)rows * Dv;
                bool outAligned = !webgpu || oOff * 4 % 256 == 0;
                Tensor? ot = outAligned ? null : ctx.Pool.Rent(new[] { rows, Dv }, "_chunked_attn_out");
                var outT = outAligned ? new Tensor(ctx.Outputs[0].Data.SubView(oOff, oLen), new[] { rows, Dv }) : new Tensor(ot!.Data.SubView(0, oLen), new[] { rows, Dv });
                RunChain(ctx, nodes, subAttrs, fin, ctx.InputNames, outT);
                if (ot != null) { ctx.Outputs[0].Data.SubView(oOff, oLen).CopyFrom(outT.Data); temps.Add(ot); }
                Trellis2.DeviceSync.Submit(acc);                     // browser: a chunk per command buffer (the ~2 s GPU watchdog)
                foreach (var t in temps) ctx.Pool.Return(t);          // reused only by work queued after this chunk's
                temps.Clear();
            }
    }

    // chunkable when A, B, V each hold one matrix a leading index (no broadcasting between them) and every other input broadcasts to the scores
    // as [lead 1 or all, Sq or 1, Sk or 1] (or is one element)
    private static bool Chunkable(OnnxOpContext ctx, Tensor a, Tensor b, Tensor v, long L, int Sq, int Sk)
    {
        static long Lead(int[] s) { long p = 1; for (int i = 0; i < s.Length - 2; i++) p *= s[i]; return p; }
        if (a.Rank < 2 || b.Rank < 2 || v.Rank < 2 || Lead(a.Shape) != L || Lead(b.Shape) != L || Lead(v.Shape) != L) return false;
        if (a.Shape[^2] != Sq || b.Shape[^1] != Sk || v.Shape[^2] != Sk) return false;
        for (int k = 3; k < ctx.Inputs.Length; k++)
        {
            var o = ctx.Inputs[k].Shape;
            if (ctx.Inputs[k].ElementCount == 1) continue;
            int o1 = o.Length >= 1 ? o[^1] : 1, o2 = o.Length >= 2 ? o[^2] : 1;
            if ((o1 != Sk && o1 != 1) || (o2 != Sq && o2 != 1)) return false;
            long lead = Lead(o.Length >= 2 ? o : new[] { 1, o1 });
            if (lead != 1 && lead != L) return false;
        }
        return true;
    }

    private static Tensor SliceOther(Tensor t, long l, long L, int r0, int rows, int Sq, int Sk, Func<Tensor, long, long, int[], Tensor> slice)
    {
        if (t.ElementCount == 1) return t;
        var o = t.Shape;
        int o1 = o.Length >= 1 ? o[^1] : 1, o2 = o.Length >= 2 ? o[^2] : 1;
        long lead = 1; for (int i = 0; i < o.Length - 2; i++) lead *= o[i];
        int r = o2 == Sq ? rows : 1;
        long off = (lead == L && L > 1 ? l : 0) * o2 * o1 + (o2 == Sq ? (long)r0 * o1 : 0);
        return slice(t, off, (long)r * o1, new[] { r, o1 });
    }

    // the sub-nodes in order on these inputs: every intermediate rented and returned once the next step has read it; the last writes `output`
    private void RunChain(OnnxOpContext ctx, List<GraphNode> nodes, List<Dictionary<string, object>> attrs, Tensor[] fin, string[] finNames, Tensor output)
    {
        Tensor? cur = null; Tensor? curTemp = null;
        for (int i = 0; i < nodes.Count; i++)
        {
            var n = nodes[i];
            var ins = new Tensor[n.Inputs.Count]; var names = new string[n.Inputs.Count];
            for (int j = 0; j < ins.Length; j++)
            {
                int k = Ref(n.Inputs[j]);
                if (k < 0) { ins[j] = cur!; names[j] = "_chunked_attn_chain"; }
                else { ins[j] = fin[k]; names[j] = k < finNames.Length ? finNames[k] : ""; }
            }
            var op = reg.Resolve(n.OpType);
            bool last = i == nodes.Count - 1;
            var o = last ? output : ctx.Pool.Rent(op.InferOutputShapes(ins.Select(t => t.Shape).ToArray(), attrs[i])[0], "_chunked_attn_t");
            op.Execute(new OnnxOpContext
            {
                Inputs = ins, Outputs = new[] { o }, Attributes = attrs[i], Pool = ctx.Pool, Format = ctx.Format, InputNames = names,
                ConstantValues = ctx.ConstantValues, IsInputTainted = ctx.IsInputTainted, HostValues = ctx.HostValues, OutputNames = new[] { o.Name ?? "" },
                QuantizedWeights = ctx.QuantizedWeights, Registry = ctx.Registry, ScopeTensors = ctx.ScopeTensors, IntegerTensorNames = ctx.IntegerTensorNames,
            });
            if (curTemp != null) ctx.Pool.Return(curTemp);
            cur = o; curTemp = last ? null : o;
        }
    }
}
