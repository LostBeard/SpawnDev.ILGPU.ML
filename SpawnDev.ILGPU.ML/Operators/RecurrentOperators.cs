using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.Kernels;
using SpawnDev.ILGPU.ML.Tensors;

namespace SpawnDev.ILGPU.ML.Operators;

/// <summary>
/// ONNX's recurrent layers on the accelerator, nothing read back: a launch or a few a step, queued, never waited for. The usual form (default functions, all texts of one length, time first) takes the kernels of
/// <see cref="RecurrentKernels"/>, everything else those of <see cref="RecurrentOptionKernels"/>.
/// </summary>
public abstract class RecurrentOperator(OperatorRegistry reg, string op, int gates) : IOnnxOperator
{
    /// <inheritdoc/>
    public string OpType => op;

    private int States => gates == 4 ? 2 : 1;

    private static int Number(Dictionary<string, object> attrs, string name) => attrs.TryGetValue(name, out var value) ? Convert.ToInt32(value) : 0;
    private static string Direction(Dictionary<string, object> attrs) => attrs.TryGetValue("direction", out var value) ? value.ToString()!.ToLowerInvariant() : "forward";

    /// <inheritdoc/>
    public int[][] InferOutputShapes(int[][] inputs, Dictionary<string, object> attrs)
    {
        int[] x = inputs[0]; int hidden = Number(attrs, "hidden_size"), directions = Direction(attrs) == "bidirectional" ? 2 : 1; if (hidden == 0) hidden = inputs[1][1] / gates;
        bool first = Number(attrs, "layout") != 0; int time = first ? x[1] : x[0], batch = first ? x[0] : x[1];
        int[] y = first ? new[] { batch, time, directions, hidden } : new[] { time, directions, batch, hidden }, last = first ? new[] { batch, directions, hidden } : new[] { directions, batch, hidden };
        return gates == 4 ? new[] { y, last, last } : new[] { y, last };
    }

    /// <summary>What a layer sees besides its input at every step: AttnLSTM's attention.</summary>
    private protected interface ICompanion
    {
        int Width { get; }
        Tensor Begin(OnnxOpContext ctx, int direction, int batch);
        void After(OnnxOpContext ctx, int direction, Tensor hidden);
    }

    private protected virtual ICompanion? Companion(OnnxOpContext ctx, int hidden, int batch) => null;

    /// <inheritdoc/>
    public void Execute(OnnxOpContext ctx)
    {
        Tensor x = ctx.Inputs[0], w = ctx.Inputs[1], r = ctx.Inputs[2]; Tensor? Given(int i) => AttentionParts.Given(ctx, i) ? ctx.Inputs[i] : null; Tensor? b = Given(3), lengths = Given(4), peepholes = gates == 4 ? Given(7) : null; string way = Direction(ctx.Attributes);
        if (x.Shape.Length != 3 || way is not ("forward" or "reverse" or "bidirectional")) throw new InvalidOperationException($"{op}: x [{string.Join(",", x.Shape)}], direction '{way}'");
        var shapes = InferOutputShapes(new[] { x.Shape, w.Shape }, ctx.Attributes); bool first = ctx.GetInt("layout") != 0; int directions = way == "bidirectional" ? 2 : 1, hidden = shapes[0][3], time = first ? x.Shape[1] : x.Shape[0], batch = first ? x.Shape[0] : x.Shape[1], input = x.Shape[2], state = batch * hidden;
        var companion = Companion(ctx, hidden, batch); int fed = input + (companion?.Width ?? 0);
        if (hidden < 1 || w.ElementCount != directions * gates * hidden * fed || r.ElementCount != directions * gates * hidden * hidden || b != null && b.ElementCount != directions * 2 * gates * hidden || peepholes != null && peepholes.ElementCount != directions * 3 * hidden || lengths != null && lengths.ElementCount != batch)
            throw new InvalidOperationException($"{op}: W [{string.Join(",", w.Shape)}], R [{string.Join(",", r.Shape)}], B [{string.Join(",", b?.Shape ?? Array.Empty<int>())}] do not fit {hidden} hidden values of {fed} input values in {directions} direction(s)");
        for (int i = 0; i < shapes.Length; i++) if (ctx.Wants(i)) OutputShape.Set(ctx, i, shapes[i]);

        var (layers, usual) = Functions(ctx, directions); bool straight = !first && lengths == null; usual &= straight; int coupled = ctx.GetInt("input_forget"); if (coupled != 0 && gates == 4) usual = false;
        var ends = lengths?.Data ?? AttentionParts.NothingElse(reg); var order = new RecurrentOptionKernels.Order { Time = time, Batch = batch, Inner = hidden, Directions = directions, BatchFirst = first ? 1 : 0, Backwards = way == "reverse" ? 0 : 1, HasLengths = lengths == null ? 0 : 1 };
        // the peepholes ride behind the bias: a view of their own is one more than WebGPU promises
        int biases = directions * 2 * gates * hidden; var bias = b?.Data ?? AttentionParts.Nothing(reg);
        if (peepholes != null)
        {
            var both = ctx.Pool.Rent(new[] { biases + peepholes.ElementCount }); if (b != null) both.Data.SubView(0, biases).CopyFrom(b.Data.SubView(0, biases));
            both.Data.SubView(biases, peepholes.ElementCount).CopyFrom(peepholes.Data.SubView(0, peepholes.ElementCount)); bias = both.Data;
        }
        // two buffers in turn: the old and the new state may not be one buffer on WebGPU, however far apart they lie in it
        Tensor now = ctx.Pool.Rent(new[] { States * state }), next = ctx.Pool.Rent(new[] { States * state }), final = ctx.Pool.Rent(new[] { States, directions, batch, hidden }); var sums = usual && gates != 3 ? null : ctx.Pool.Rent(new[] { gates * state });
        bool wanted = ctx.Wants(0) && time > 0; var steps = wanted && !straight ? ctx.Pool.Rent(new[] { directions, time, batch, hidden }) : null; Tensor? rows = straight ? null : ctx.Pool.Rent(new[] { time, batch, input }), wide = companion == null ? null : ctx.Pool.Rent(new[] { batch, fed });
        for (int d = 0; d < directions && state > 0; d++)
        {
            bool backwards = d >= order.Backwards;
            for (int s = 0; s < States; s++)
            {
                var part = now.Data.SubView(s * state, state);
                if (Given(5 + s) is not { } given) reg.ElementWise.Fill(part, state, 0f);
                else if (given.ElementCount != directions * state) throw new InvalidOperationException($"{op}: an initial state [{string.Join(",", given.Shape)}] for {directions} direction(s), {batch} texts, {hidden} values");
                else if (first && directions > 1) { var turned = ctx.Pool.Rent(new[] { directions, batch, hidden }); reg.Transpose.Transpose(given.Data, turned.Data, given.Shape, new[] { 1, 0, 2 }); part.CopyFrom(turned.Data.SubView(d * state, state)); }
                else part.CopyFrom(given.Data.SubView(d * state, state));
            }
            if (rows != null && rows.ElementCount > 0) reg.RecurrentOptions.Ordered(x.Data, ends, rows.Data, order with { Inner = input, Backwards = backwards ? 0 : 1 });
            var beside = companion?.Begin(ctx, d, batch);
            for (int t = 0; t < time; t++)
            {
                int row = straight && backwards ? time - 1 - t : t, from = row * batch * input; var source = (rows ?? x).Data;
                if (beside != null)
                {
                    if (input == 0) AttentionParts.Copy(beside, wide!); else reg.Concat.Concat2(wide!.Data, source.SubView(from, batch * input), beside.Data, batch, 1, input, fed - input);
                    source = wide!.Data; from = 0;
                }
                if (usual) Usual(source, w.Data, r.Data, bias, now.Data, next.Data, sums?.Data, batch, hidden, fed, from, d, biases, b != null, peepholes != null, ctx.GetInt("linear_before_reset"));
                else
                {
                    var layer = layers[d] with
                    {
                        Batch = batch, Hidden = hidden, Input = fed, Gates = gates, Fed = gates == 3 ? 2 : gates, Ready = gates == 3 ? 2 : gates == 1 ? 1 : 0, XOff = from, WOff = d * gates * hidden * fed, ROff = d * gates * hidden * hidden, BOff = d * 2 * gates * hidden, POff = biases + d * 3 * hidden,
                        HasBias = b == null ? 0 : 1, HasPeephole = peepholes == null ? 0 : 1, Coupled = coupled, ResetLast = ctx.GetInt("linear_before_reset"), Step = t, HasLengths = order.HasLengths,
                    };
                    reg.RecurrentOptions.Sums(source, w.Data, r.Data, bias, now.Data, sums!.Data, layer);
                    if (gates == 3) reg.RecurrentOptions.NextGru(sums.Data, r.Data, bias, ends, now.Data, next.Data, layer); else reg.RecurrentOptions.Next(sums.Data, now.Data, bias, ends, next.Data, layer);
                }
                (now, next) = (next, now); var fresh = now.Data.SubView(0, state);
                if (wanted) { int at = straight ? (row * directions + d) * state : (d * time + t) * state; (steps ?? ctx.Outputs[0]).Data.SubView(at, state).CopyFrom(fresh); }
                companion?.After(ctx, d, new Tensor(fresh, new[] { batch, hidden }));
            }
            for (int s = 0; s < States; s++) final.Data.SubView((s * directions + d) * state, state).CopyFrom(now.Data.SubView(s * state, state));
        }
        if (state == 0) return;
        if (steps != null) reg.RecurrentOptions.Placed(steps.Data, ends, ctx.Outputs[0].Data, order);
        for (int s = 0; s < States; s++)
        {
            if (!ctx.Wants(1 + s)) continue; var part = final.Data.SubView(s * directions * state, directions * state);
            if (straight) ctx.Outputs[1 + s].Data.SubView(0, directions * state).CopyFrom(part); else reg.RecurrentOptions.Last(part, ends, ctx.Outputs[1 + s].Data, order);
        }
    }

    private void Usual(ArrayView1D<float, Stride1D.Dense> x, ArrayView1D<float, Stride1D.Dense> w, ArrayView1D<float, Stride1D.Dense> r, ArrayView1D<float, Stride1D.Dense> bias, ArrayView1D<float, Stride1D.Dense> now, ArrayView1D<float, Stride1D.Dense> next,
        ArrayView1D<float, Stride1D.Dense>? values, int batch, int hidden, int input, int from, int d, int biases, bool biased, bool peepholes, int resetLast)
    {
        int wAt = d * gates * hidden * input, rAt = d * gates * hidden * hidden, bAt = d * 2 * gates * hidden, has = biased ? 1 : 0;
        if (gates == 4) reg.Recurrent.LstmStep(x, w, r, bias, now, next, new RecurrentKernels.LstmStepParams { Batch = batch, Hidden = hidden, InputSize = input, XOff = from, WOff = wAt, ROff = rAt, BOff = bAt, POff = biases + d * 3 * hidden, HasBias = has, HasPeephole = peepholes ? 1 : 0 });
        else
        {
            var prm = new RecurrentKernels.RnnStepParams { Batch = batch, Hidden = hidden, InputSize = input, XOff = from, WOff = wAt, ROff = rAt, BOff = bAt, HasBias = has, LinearBeforeReset = resetLast };
            if (gates == 1) reg.Recurrent.RnnStep(x, w, r, bias, now, next, prm); else reg.Recurrent.GruStep(x, w, r, bias, now, values!.Value, next, prm);
        }
    }

    /// <summary>The functions each direction names, with their numbers, which are given in one list for all functions that take some; and whether they are the usual ones without a limit.</summary>
    private (RecurrentOptionKernels.Layer[], bool) Functions(OnnxOpContext ctx, int directions)
    {
        int each = gates == 4 ? 3 : gates == 3 ? 2 : 1; string[] normal = gates == 1 ? new[] { "Tanh" } : gates == 3 ? new[] { "Sigmoid", "Tanh" } : new[] { "Sigmoid", "Tanh", "Tanh" };
        var names = ctx.Attributes.TryGetValue("activations", out var list) && list is string[] { Length: > 0 } given ? given : Enumerable.Repeat(normal, directions).SelectMany(n => n).ToArray(); if (names.Length != each * directions) throw new InvalidOperationException($"{op}: {names.Length} activations for {directions} direction(s)");
        float[] alpha = AttributeLists.Floats(ctx.Attributes, "activation_alpha") ?? Array.Empty<float>(), beta = AttributeLists.Floats(ctx.Attributes, "activation_beta") ?? Array.Empty<float>(); int alphas = 0, betas = 0;
        var found = Array.ConvertAll(names, name =>
        {
            int kind = Array.FindIndex(RecurrentOptionKernels.Names, n => n.Name == name.ToLowerInvariant()); if (kind < 0) throw new NotSupportedException($"{op}: activation '{name}'");
            var (_, numbers, a, b) = RecurrentOptionKernels.Names[kind]; if (numbers > 0 && alphas < alpha.Length) a = alpha[alphas++]; if (numbers > 1 && betas < beta.Length) b = beta[betas++]; return (Kind: kind, A: a, B: b);
        });
        // without the attribute there is no limit
        float limit = ctx.GetFloat("clip"), cell = ctx.GetFloat("cell_clip"); bool limited = ctx.Attributes.ContainsKey("clip") && limit > 0f, kept = ctx.Attributes.ContainsKey("cell_clip") && cell > 0f;       // cell_clip is TensorFlow Lite's: a limit of the cell itself
        var layers = Enumerable.Range(0, directions).Select(d => { var f = found[d * each]; var g = each > 1 ? found[d * each + 1] : f; var h = each > 2 ? found[d * each + 2] : g; return new RecurrentOptionKernels.Layer { F = f.Kind, FA = f.A, FB = f.B, G = g.Kind, GA = g.A, GB = g.B, H = h.Kind, HA = h.A, HB = h.B, Limit = limited ? limit : float.MaxValue, CellLimit = kept ? cell : float.MaxValue }; }).ToArray();
        return (layers, !limited && !kept && names.Select((n, i) => string.Equals(n, normal[i % each], StringComparison.OrdinalIgnoreCase)).All(same => same));
    }
}

/// <summary>ONNX RNN: Ht = f(Xt W + Ht-1 R + Wb + Rb).</summary>
public class RNNOperatorImpl(OperatorRegistry reg) : RecurrentOperator(reg, "RNN", 1);

/// <summary>ONNX GRU: gates z, r, h; linear_before_reset multiplies by r after the product with R.</summary>
public class GRUOperatorImpl(OperatorRegistry reg) : RecurrentOperator(reg, "GRU", 3);

/// <summary>ONNX LSTM: gates i, o, f, c (not PyTorch's order), with peepholes and coupled gates.</summary>
public class LSTMOperatorImpl(OperatorRegistry reg) : RecurrentOperator(reg, "LSTM", 4);

/// <summary>ONNX Runtime's AttnLSTM: an LSTM that also reads what its last hidden values found in a memory (Bahdanau's attention), as speech and translation models before the transformers did.</summary>
public class AttnLSTMOperator(OperatorRegistry reg) : RecurrentOperator(reg, "AttnLSTM", 4)
{
    private protected override ICompanion? Companion(OnnxOpContext ctx, int hidden, int batch)
    {
        // query, memory and attention weights, the memory
        foreach (int i in new[] { 8, 9, 10, 11 }) if (!AttentionParts.Given(ctx, i)) throw new InvalidOperationException("AttnLSTM needs QW, MW, V and M");
        Tensor qw = ctx.Inputs[8], mw = ctx.Inputs[9], v = ctx.Inputs[10], m = ctx.Inputs[11]; var aw = AttentionParts.Given(ctx, 13) ? ctx.Inputs[13] : null; int width = qw.Shape[^1], depth = m.Shape[2];
        if (qw.Shape[^2] != hidden || mw.Shape[^2] != depth || mw.Shape[^1] != width || v.Shape[^1] != width || m.Shape[0] != batch || aw != null && aw.Shape[^2] != hidden + depth) throw new InvalidOperationException($"AttnLSTM: QW [{string.Join(",", qw.Shape)}], MW [{string.Join(",", mw.Shape)}], V [{string.Join(",", v.Shape)}], M [{string.Join(",", m.Shape)}] do not fit {hidden} hidden values");
        return new Memory(reg, hidden, batch, width, depth, aw?.Shape[^1] ?? depth);
    }

    private sealed class Memory(OperatorRegistry reg, int hidden, int batch, int width, int depth, int wide) : ICompanion
    {
        private Tensor? _seen, _keys, _query, _scores, _weights, _context, _both;
        public int Width => wide;

        private static ArrayView1D<float, Stride1D.Dense> Of(Tensor all, int direction, int count) => all.Data.SubView(direction * count, count);

        public Tensor Begin(OnnxOpContext ctx, int direction, int texts)
        {
            var m = ctx.Inputs[11]; int steps = m.Shape[1];
            _keys = ctx.Pool.Rent(new[] { batch, steps, width }); _query = ctx.Pool.Rent(new[] { batch, width }); _scores = ctx.Pool.Rent(new[] { batch, steps }); _weights = ctx.Pool.Rent(new[] { batch, steps }); _seen = ctx.Pool.Rent(new[] { batch, wide });
            if (AttentionParts.Given(ctx, 13)) { _context = ctx.Pool.Rent(new[] { batch, depth }); _both = ctx.Pool.Rent(new[] { batch, hidden + depth }); }
            reg.MatMul.BatchedMatMul(m.Data, Of(ctx.Inputs[9], direction, depth * width), _keys.Data, 1, batch * steps, depth, width); reg.ElementWise.Fill(_seen.Data, _seen.ElementCount, 0f);
            return _seen;
        }

        public void After(OnnxOpContext ctx, int direction, Tensor last)
        {
            var m = ctx.Inputs[11]; int steps = m.Shape[1]; bool ends = AttentionParts.Given(ctx, 12);
            reg.MatMul.BatchedMatMul(last.Data, Of(ctx.Inputs[8], direction, hidden * width), _query!.Data, 1, batch, hidden, width);
            reg.RecurrentOptions.Additive(_keys!.Data, _query.Data, Of(ctx.Inputs[10], direction, width), ends ? ctx.Inputs[12].Data : AttentionParts.NothingElse(reg), _scores!.Data, batch * steps, steps, width, ends);
            AttentionParts.Copy(_scores, _weights!); reg.Softmax.Forward(_weights!.Data, batch, steps);
            reg.MatMul.BatchedMatMul(_weights.Data, m.Data, (_context ?? _seen)!.Data, batch, 1, steps, depth);
            if (_context == null) return;
            reg.Concat.Concat2(_both!.Data, last.Data, _context.Data, batch, 1, hidden, depth); reg.MatMul.BatchedMatMul(_both.Data, Of(ctx.Inputs[13], direction, (hidden + depth) * wide), _seen!.Data, 1, batch, hidden + depth, wide);
        }
    }
}
