using SpawnDev.ILGPU.ML.Graph;
using SpawnDev.ILGPU.ML.Onnx;

namespace SpawnDev.ILGPU.ML.TFLite;

// Sound, complex numbers, lookups, and the operators TensorFlow Lite took over from StableHLO.
internal sealed partial class TFLiteOperators
{
    private long[]? LongList(int field)
    {
        int at = _options == 0 ? 0 : _file.ReadFieldOffset(_options, field); if (at == 0) return null;
        int n = _file.VectorLength(at); if (n > MostSides) throw new InvalidDataException($"TFLite: a list of {n} dimensions");
        var list = new long[n]; for (int i = 0; i < n; i++) list[i] = _file.ReadInt64(_file.VectorScalarOffset(at, i, 8)); return list;
    }

    private static long Product(IEnumerable<int> dims) => Product(L(dims));
    private static long Product(IEnumerable<long> dims) => dims.Aggregate(1L, (a, b) => b >= 0 && (b == 0 || a <= int.MaxValue / b) ? a * b : throw new InvalidDataException("TFLite: a tensor of more than 2,147,483,647 values"));
    private static long[] Upto(int n) => Enumerable.Range(0, n).Select(d => (long)d).ToArray();
    private InvalidDataException Wrong(string what) => new($"TFLite: {_model.GetOperatorName(_op.OpcodeIndex)} {what}");

    // ── Sound ──

    /// <summary>[samples, channels] -> [channels, frames, frequencies]: the energy of each frame under a Hann window, or its root. The transform's length is the next power of two, with zeros behind the window.</summary>
    private void Spectrogram()
    {
        var o = Options(); int window = (int)One(o, "window_size"), step = (int)One(o, "stride"), length = 1; if (window < 2 || step < 1 || window > 1 << 24 || Dims(0).Length != 2) throw No($"a window of {window} with steps of {step}"); while (length < window) length *= 2;
        var hann = new float[length]; for (int i = 0; i < window; i++) hann[i] = (float)(.5 - .5 * Math.Cos(2 * Math.PI * i / window));
        string x = Turn(In(0), L(1, 0)); if (length > window) x = Do("Pad", new[] { x, Ints(0, 0, 0, length - window) });        // as many frames as the window has places
        string parts = Do("STFT", new[] { Do("Unsqueeze", new[] { x, Ints(-1) }), Number(step, OnnxDataType.INT64), Constant(new[] { length }, hann), Number(length, OnnxDataType.INT64) }, null, ("onesided", 1L)); bool energy = One(o, "magnitude_squared") != 0;
        string y = Do("ReduceSumSquare", new[] { parts, Ints(-1) }, energy ? Out() : null, ("keepdims", 0L)); if (!energy) Do("Sqrt", new[] { y }, Out());
    }

    /// <summary>From a spectrogram of energies to the cepstrum speech models listen to: the loudness of bands that lie evenly on the mel scale, its logarithm, and a cosine transform of that.</summary>
    private void Cepstrum()
    {
        var o = Options(); double high = One(o, "upper_frequency_limit", 4000), low = One(o, "lower_frequency_limit", 20), rate = Known(1, "a sample rate")[0]; int bands = (int)One(o, "filterbank_channel_count", 40), kept = (int)One(o, "dct_coefficient_count", 13), bins = Dims(0)[^1];
        if (bands < 1 || kept < 1 || kept > bands || (long)bands * bins > 1 << 24 || bins < 2 || rate <= 0 || low < 0 || high <= low) throw Wrong($"with {bands} bands from {low} to {high} Hz of {bins} frequencies"); double each = .5 * rate / (bins - 1); int first = (int)(1.5 + low / each), last = (int)(high / each);
        if (last >= bins) throw No($"a limit of {high} Hz at {rate} samples a second");
        static double Mel(double hertz) => 1127 * Math.Log(1 + hertz / 700);
        double from = Mel(low), apart = (Mel(high) - from) / (bands + 1); var center = new double[bands + 1]; for (int b = 0; b <= bands; b++) center[b] = from + apart * (b + 1);
        var weights = new float[bins * bands]; int band = 0;
        for (int i = first; i <= last; i++)
        {
            double mel = Mel(i * each); while (band < bands && center[band] < mel) band++;      // between two centres: a part of it to the left one, the rest to the right one
            double left = band > 0 ? (center[band] - mel) / (center[band] - center[band - 1]) : (center[0] - mel) / (center[0] - from); if (band > 0) weights[i * bands + band - 1] = (float)left; if (band < bands) weights[i * bands + band] = (float)(1 - left);
        }
        var cosines = new float[bands * kept]; double scale = Math.Sqrt(2.0 / bands); for (int c = 0; c < kept; c++) for (int b = 0; b < bands; b++) cosines[b * kept + c] = (float)(scale * Math.Cos(c * Math.PI / bands * (b + .5)));
        string loud = Do("MatMul", new[] { Do("Sqrt", new[] { In(0) }), Constant(new[] { bins, bands }, weights) }); Do("MatMul", new[] { Do("Log", new[] { Do("Max", new[] { loud, Number(1e-12) }) }), Constant(new[] { bands, kept }, cosines) }, Out());
    }

    // ── Complex numbers: in the graph two real ones in a last dimension of their own ──

    private readonly HashSet<int> _complex = new();
    private string Complex(int k) => _complex.Contains(Tensor(_op.Inputs, k)) ? _values[_op.Inputs[k]] : throw No("complex numbers that no Fourier transform of the model gives");

    /// <summary>The upper half of the spectrum of a real picture, cut off or filled up with zeros to the given size.</summary>
    private void Fourier()
    {
        var size = Known(1, "a size"); int rank = Dims(0).Length, t = Tensor(_op.Outputs, 0); if (rank < 2 || size.Length != 2 || size.Any(n => n < 1 || (n & (n - 1)) != 0)) throw No($"a transform of [{string.Join(",", size)}]"); if (_outputs.Contains(t)) throw No("complex numbers as an output of the model");
        string rows = Do("DFT", new[] { Do("Unsqueeze", new[] { In(0), Ints(-1) }), Number(size[1], OnnxDataType.INT64), Number(rank - 1, OnnxDataType.INT64) }, null, ("onesided", 1L));
        if (!_written.Add(t)) throw Wrong("writes a value that is there already"); _values[t] = Do("DFT", new[] { rows, Number(size[0], OnnxDataType.INT64), Number(rank - 2, OnnxDataType.INT64) }); _complex.Add(t);
    }

    private void PartOf(int part) => Do("Squeeze", new[] { Slice(Complex(0), L(part), L(part + 1), L(-1)), Ints(-1) }, Out());

    // ── Lookups ──

    /// <summary>The rows of a table for keys: a row of zeros where the key is not in it, and a 0 in the second output.</summary>
    private void KeyLookup()
    {
        // the graph has these numbers as floats: larger ones could meet a key that is only near
        if (Dims(0).Length != 1 || Dims(1).Length != 1) throw Wrong("of something other than two lists"); int n = Dims(0)[0], rank = Dims(2).Length; if (IsConstant(_model, _part.Tensors[Tensor(_op.Inputs, 1)]) && _model.GetTensorData(_part.Tensors[_op.Inputs[1]])!.Any(k => Math.Abs(k) >= 1 << 24)) throw No("a key above 16777215");
        string same = Do("Cast", new[] { Do("Equal", new[] { Do("Unsqueeze", new[] { In(0), Ints(1) }), Do("Unsqueeze", new[] { In(1), Ints(0) }) }) }, null, ("to", OnnxDataType.INT32)), hit = Do("ReduceMax", new[] { same, Ints(1) }, null, ("keepdims", 0L));
        string rows = Do("Gather", new[] { In(2), Do("ArgMax", new[] { same }, null, ("axis", 1L), ("keepdims", 0L)) }, null, ("axis", 0L)); var t = _part.Tensors[_op.Inputs[2]]; double zero = TFLiteModel.IsQuantized(t) ? -(double)(t.Quantization!.ZeroPoint is { Length: > 0 } z ? z[0] : 0) * t.Quantization.Scale![0] : 0;     // the code 0
        Do("Where", new[] { Reshape(Do("Cast", new[] { hit }, null, ("to", OnnxDataType.BOOL)), Enumerable.Repeat(1L, rank - 1).Prepend(n).ToArray()), Reshape(rows, L(Dims(2).Skip(1).Prepend(n))), Number(zero, InType(2)) }, Out(0)); Do("Cast", new[] { hit }, Out(1), ("to", OutType(1)));
    }

    /// <summary>For every example the sum of its rows of the table, each times its weight; or their mean, or the sum over the length of the weights.</summary>
    private void WeightedLookup()
    {
        int n = Dims(0)[0], sides = Dims(1)[^1], how = Small(0); var shape = Known(2, "a shape"); int[] table = Dims(4), row = table.Skip(1).ToArray(); if (Dims(1).Length != 2 || shape.Length != sides || table.Length < 2 || sides < 1) throw Wrong("with other dimensions"); if (how > 2) throw No($"the combination {how}");
        var examples = shape.Take(sides - 1).ToArray(); long count = Product(examples), wide = Product(row); string places = sides == 1 ? Do("Expand", new[] { Number(0, OnnxDataType.INT64), Ints(n, 1) }) : null!;
        if (sides > 1)
        {
            var step = new float[sides - 1]; step[^1] = 1; for (int d = sides - 3; d >= 0; d--) step[d] = step[d + 1] * examples[d + 1];
            string own = Slice(In(1), L(0), L(sides - 1), L(1)); places = sides == 2 ? own : Do("ReduceSum", new[] { Do("Mul", new[] { own, Constant(new[] { sides - 1 }, step, InType(1)) }), Ints(1) }, null, ("keepdims", 1L));
        }
        string Total(string values, long[] of) => Do("ScatterND", new[] { Do("Expand", new[] { Number(0), Ints(of) }), places, values }, null, ("reduction", "add"));
        string weights = Reshape(In(3), L(n, 1)), sum = Total(Do("Mul", new[] { Do("Gather", new[] { Reshape(In(4), L(table[0], wide)), In(0) }, null, ("axis", 0L)), weights }), L(count, wide));
        if (how != 0)
        {
            string by = Total(how == 1 ? weights : Do("Mul", new[] { weights, weights }), L(count, 1)), some = Total(Do("Expand", new[] { Number(1), Ints(n, 1) }), L(count, 1)); if (how == 2) by = Do("Sqrt", new[] { by });
            sum = Do("Div", new[] { sum, Do("Where", new[] { Do("Greater", new[] { some, Number(0) }), by, Number(1) }) });       // an example without a row stays 0
        }
        Reshape(sum, examples.Concat(L(row)).ToArray(), Out());
    }

    // ── StableHLO ──

    /// <summary>The elements of <paramref name="x"/> <paramref name="by"/> places from each other, with <paramref name="value"/> between them.</summary>
    private string Apart(string x, int[] shape, long[] by, string value, string? output = null)
    {
        int rank = shape.Length; if (by.All(b => b == 1)) return output == null ? x : Do("Identity", new[] { x }, output);
        string wide = Do("Pad", new[] { Reshape(x, shape.SelectMany(d => new long[] { d, 1 }).ToArray()), Ints(Enumerable.Range(0, 4 * rank).Select(i => i >= 2 * rank && i % 2 == 1 ? by[(i - 2 * rank) / 2] - 1 : 0).ToArray()), value });
        return Slice(Reshape(wide, shape.Select((d, i) => d * by[i]).ToArray()), new long[rank], shape.Select((d, i) => Math.Max(0, (d - 1) * by[i] + 1)).ToArray(), Upto(rank), null, output);
    }

    /// <summary>More places around it, or fewer where a number is negative.</summary>
    private string Around(string x, long[] shape, long[] before, long[] behind, string value, string? output = null)
    {
        int rank = shape.Length; bool cut = before.Concat(behind).Any(p => p < 0), more = before.Concat(behind).Any(p => p > 0); if (!cut && !more) return output == null ? x : Do("Identity", new[] { x }, output);
        if (cut) x = Slice(x, before.Select(p => Math.Max(0, -p)).ToArray(), shape.Select((d, i) => Math.Max(0, d + Math.Min(0, behind[i]))).ToArray(), Upto(rank), null, more ? null : output);
        return more ? Do("Pad", new[] { x, Ints(before.Concat(behind).Select(p => Math.Max(0, p)).ToArray()), value }, output) : x;
    }

    private void PadBetween()
    {
        int[] x = Dims(0); int rank = x.Length; long[] low = LongList(0) ?? new long[rank], high = LongList(1) ?? new long[rank], between = LongList(2) ?? new long[rank]; if (low.Length != rank || high.Length != rank || between.Length != rank || between.Any(b => b < 0)) throw Wrong("with other dimensions");
        var by = between.Select(b => b + 1).ToArray(); var apart = x.Select((d, i) => Math.Max(0, (d - 1) * by[i] + 1)).ToArray(); Around(Apart(In(0), x, by, In(1)), apart, low, high, In(1), Out());
    }

    /// <summary>What a part of the file with one operator does to two values: the code of that operator, or -1 for a part that only gives back its second one.</summary>
    private int Joins(int part) => Part(part).Operators is var o && o.Length == 0 ? -1 : o.Length == 1 && o[0].OpcodeIndex >= 0 && o[0].OpcodeIndex < _model.OperatorCodes.Length ? _model.OperatorCodes[o[0].OpcodeIndex].BuiltinCode : throw No($"a function of {o.Length} operators");

    /// <summary>One value for each place of a window that moves over the tensor, and once the initial value.</summary>
    private void Windows(string x, long[] shape, long[] window, long[] steps, long[] apart, string join, string reduce)
    {
        int rank = shape.Length; if (new[] { window, steps, apart }.Any(l => l.Length != rank || l.Any(v => v < 1))) throw Wrong("with other dimensions");
        for (int d = 0; d < rank; d++)
        {
            if (window[d] == 1 && steps[d] == 1) continue; long full = (window[d] - 1) * apart[d] + 1, places = shape[d] < full ? 0 : (shape[d] - full) / steps[d] + 1; if (places * window[d] > 1 << 24) throw No($"a window of {window[d]} over {shape[d]} places");
            var at = new float[places * window[d]]; for (long p = 0; p < places; p++) for (long w = 0; w < window[d]; w++) at[p * window[d] + w] = p * steps[d] + w * apart[d];
            x = Do(reduce, new[] { Do("Gather", new[] { x, Constant(new[] { (int)places, (int)window[d] }, at, OnnxDataType.INT64) }, null, ("axis", d)), Ints(d + 1) }, null, ("keepdims", 0L));
        }
        Do(join, new[] { In(1), x }, Out());
    }

    private void ReduceWindow()
    {
        int[] x = Dims(0); int rank = x.Length;
        if (_code == 205)
        {
            var (old, by) = Int(0) switch { 1 => ("Add", "ReduceSum"), 2 => ("Mul", "ReduceProd"), 3 => ("Min", "ReduceMin"), 4 => ("Max", "ReduceMax"), 5 => ("And", "ReduceMin"), 6 => ("Or", "ReduceMax"), var f => throw No($"the function {f}") };
            Windows(In(0), L(x), Known(2, "a window"), Known(3, "steps"), Known(4, "distances"), old, by); return;
        }
        long[] ones = Enumerable.Repeat(1L, rank).ToArray(), between = LongList(2) ?? ones, pads = LongList(4) ?? new long[2 * rank]; if (between.Length != rank || between.Any(b => b < 1) || pads.Length != 2 * rank) throw Wrong("with other dimensions");
        var (join, reduce) = Joins(Int(5)) switch { 0 or 163 => ("Add", "ReduceSum"), 18 or 165 => ("Mul", "ReduceProd"), 55 or 166 => ("Max", "ReduceMax"), 57 or 181 => ("Min", "ReduceMin"), 86 or 176 => ("And", "ReduceMin"), 84 or 183 => ("Or", "ReduceMax"), var c => throw No($"the function {c}") };
        var wide = x.Select((d, i) => Math.Max(0, (d - 1) * between[i] + 1)).ToArray(); long[] before = Enumerable.Range(0, rank).Select(i => pads[2 * i]).ToArray(), behind = Enumerable.Range(0, rank).Select(i => pads[2 * i + 1]).ToArray();
        Windows(Around(Apart(In(0), x, between, In(1)), wide, before, behind, In(1)), wide.Select((d, i) => Math.Max(0, d + before[i] + behind[i])).ToArray(), LongList(0) ?? ones, LongList(1) ?? ones, LongList(3) ?? ones, join, reduce);
    }

    /// <summary>One of several parts of the file, by number; a number that none of them has stands for the last.</summary>
    private void Case()
    {
        var parts = IntList(0) is { Length: > 0 } list ? list : throw Wrong("without a branch"); var given = Rest(1); string which = Reshape(In(0), L()), name = Temporary(); int type = InType(0); var none = Array.Empty<(string, int, int[])>();
        string[] Choose(TFLiteOperators w, int k)
        {
            if (k == parts.Length - 1) return w.Inline((int)parts[k], given); string here = $"{name}.{k}"; var y = _op.Outputs.Select((_, i) => $"{here}/{i}").ToArray();
            var then = w.Body(here + ".then", none, b => Results(b.Inline((int)parts[k], given))); var other = w.Body(here + ".else", none, b => Results(Choose(b, k + 1)));
            w.Add("If", new[] { w.Do("Equal", new[] { which, w.Number(k, type) }) }, y); w.With(("then_branch", then), ("else_branch", other)); return y;
        }
        var result = Choose(this, 0); for (int i = 0; i < result.Length; i++) Do("Identity", new[] { result[i] }, Out(i));
    }

    /// <summary>The places of windows in a tensor: [windows, places in the window, <paramref name="sides"/>], from where each begins (<paramref name="starts"/>: [windows, listed dimensions]).</summary>
    private string Places(string starts, int windows, long[] listed, long[] window, int sides, int type)
    {
        long count = Product(window.Take(sides)); if (count * sides > 1 << 24) throw No($"windows of {count} separate places"); int have = listed.Length;
        // a column for each dimension: the start it is listed with, or zeros
        string columns = Do("Pad", new[] { starts, Ints(0, 0, 0, 1) }), full = Do("Gather", new[] { columns, Constant(new[] { sides }, Enumerable.Range(0, sides).Select(d => Array.IndexOf(listed, (long)d) is var c && c >= 0 ? (float)c : have).ToArray(), OnnxDataType.INT64) }, null, ("axis", 1L));
        if (count == 1) return Reshape(full, L(windows, 1, sides));
        var inside = new float[count * sides]; for (long i = 0; i < count; i++) { long rest = i; for (int d = sides - 1; d >= 0; d--) { inside[i * sides + d] = rest % window[d]; rest /= window[d]; } }
        return Do("Add", new[] { Reshape(full, L(windows, 1, sides)), Constant(new[] { 1, (int)count, sides }, inside, type) });
    }

    /// <summary>The list of places with the dimension that holds a place's numbers last and all others as one.</summary>
    private (string List, int Count, int[] Shape) Starts(int input, int vector, int listed)
    {
        int[] s = Dims(input); int rank = s.Length; string at = In(input); if (vector < 0 || vector > rank || (vector == rank ? 1 : s[vector]) != listed) throw Wrong($"with places of [{string.Join(",", s)}] for {listed} dimensions");
        if (vector < rank - 1) at = Turn(at, Enumerable.Range(0, rank).Where(d => d != vector).Append(vector).Select(d => (long)d).ToArray());
        var others = s.Where((_, d) => d != vector).ToArray(); int count = (int)Product(others); return (Reshape(at, L(count, listed)), count, others);
    }

    private void GatherWindows()
    {
        int[] x = Dims(0); int rank = x.Length, type = InType(1); long[] offsets = LongList(0) ?? Array.Empty<long>(), dropped = LongList(1) ?? Array.Empty<long>(), listed = LongList(2) ?? Array.Empty<long>(), window = LongList(4) ?? Array.Empty<long>();
        if (rank == 0 || window.Length != rank || listed.Any(d => d < 0 || d >= rank) || listed.Distinct().Count() != listed.Length || Enumerable.Range(0, rank).Any(d => window[d] < 0 || window[d] > x[d]) || dropped.Any(d => d < 0 || d >= rank || window[d] != 1) || offsets.Length != rank - dropped.Length) throw Wrong("with other dimensions");
        var (starts, count, batch) = Starts(1, Int(3), listed.Length); int sides = rank; while (sides > 1 && window[sides - 1] == x[sides - 1]) sides--;        // whole dimensions at the end stay together
        // a window that would stand over the edge is moved back
        if (listed.Length > 0) starts = Do("Max", new[] { Do("Min", new[] { starts, Constant(new[] { listed.Length }, listed.Select(d => (float)(x[d] - window[d])).ToArray(), type) }), Number(0, type) });
        string found = Do("GatherND", new[] { In(0), Places(starts, count, listed, window, sides, type) }); int all = batch.Length + offsets.Length; if (offsets.Any(d => d < 0 || d >= all) || offsets.Distinct().Count() != offsets.Length) throw Wrong("with other dimensions");
        int next = 0; var order = Enumerable.Range(0, all).Select(d => Array.IndexOf(offsets, (long)d) is var k && k >= 0 ? batch.Length + k : next++).ToArray(); bool turn = !order.SequenceEqual(Enumerable.Range(0, all));
        string y = Reshape(found, L(batch).Concat(window.Where((_, d) => !dropped.Contains(d))).ToArray(), turn ? null : Out()); if (turn) Turn(y, L(order), Out());
    }

    private void ScatterWindows()
    {
        int[] x = Dims(0), u = Dims(2); int rank = x.Length, type = InType(1); long[] windowed = LongList(1) ?? Array.Empty<long>(), added = LongList(2) ?? Array.Empty<long>(), listed = LongList(3) ?? Array.Empty<long>();
        if (rank == 0 || windowed.Length + added.Length != rank || windowed.Any(d => d < 0 || d >= u.Length) || added.Concat(listed).Any(d => d < 0 || d >= rank) || listed.Distinct().Count() != listed.Length || added.Distinct().Count() != added.Length) throw Wrong("with other dimensions");
        string? how = Joins(Int(6)) switch { -1 => null, 163 => "add", 165 => "mul", 166 => "max", 181 => "min", var c => throw No($"the function {c}") };
        var (starts, count, batch) = Starts(1, Int(4), listed.Length); var others = Enumerable.Range(0, u.Length).Where(d => !windowed.Contains(d)).ToArray(); if (!others.Select(d => u[d]).SequenceEqual(batch)) throw Wrong("with updates for other places");
        int next = 0; var window = Enumerable.Range(0, rank).Select(d => added.Contains(d) ? 1L : u[windowed[next++]]).ToArray(); int sides = rank; while (sides > 1 && window[sides - 1] == x[sides - 1] && !listed.Contains(sides - 1)) sides--;
        long each = Product(window.Take(sides)); var rest = L(x.Skip(sides)); string places = Places(starts, count, listed, window, sides, type);
        // a place outside the tensor is left out: it goes into a row behind the last one, which is cut off again
        string inside = Do("And", new[] { Do("GreaterOrEqual", new[] { places, Number(0, type) }), Do("Less", new[] { places, Constant(new[] { sides }, x.Take(sides).Select(d => (float)d).ToArray(), type) }) });
        string whole = Do("ReduceMin", new[] { Do("Cast", new[] { inside }, null, ("to", OnnxDataType.INT32)), Ints(2) }, null, ("keepdims", 1L)); places = Do("Where", new[] { Do("Cast", new[] { whole }, null, ("to", OnnxDataType.BOOL)), places, Constant(new[] { sides }, Enumerable.Range(0, sides).Select(d => d == 0 ? (float)x[0] : 0).ToArray(), type) });
        var order = others.Select(d => (long)d).Concat(windowed).ToArray(); string values = order.SequenceEqual(Upto(u.Length)) ? In(2) : Turn(In(2), order); values = Reshape(values, L(count, each).Concat(rest).ToArray());
        string table = Do("Pad", new[] { In(0), Ints(Enumerable.Range(0, 2 * rank).Select(i => i == rank ? 1L : 0).ToArray()) }); Slice(Do("ScatterND", new[] { table, places, values }, null, how == null ? Array.Empty<(string, object)>() : new (string, object)[] { ("reduction", how) }), L(0), L(x[0]), L(0), null, Out());
    }
}
