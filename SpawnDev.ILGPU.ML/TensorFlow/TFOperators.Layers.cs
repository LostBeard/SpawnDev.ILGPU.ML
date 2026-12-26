using SpawnDev.ILGPU.ML.Onnx;

namespace SpawnDev.ILGPU.ML.TensorFlow;

// Convolutions, pools, normalisation, pictures and boxes.
internal sealed partial class TFOperators
{
    // ── Windows that go over a picture ──

    /// <summary>What a list with a number for each dimension says about the picture's own: images and channels have a 1.</summary>
    private long[] Spatial(string name, int n) => Spatial(_node.GetAttrInts(name), name, n);
    private long[] Spatial(long[]? all, string name, int n)
    {
        if (all is not { Length: > 0 }) return Enumerable.Repeat(1L, n).ToArray(); if (all.Length == n) return all; if (all.Length != n + 2) throw Wrong($"has {all.Length} {name}"); int from = Last ? 1 : 2;
        if (all[0] != 1 || all[Last ? n + 1 : 1] != 1) throw No($"{name} over images or channels"); var y = all[from..(from + n)]; return y.All(v => v is >= 1 and <= int.MaxValue) ? y : throw Wrong($"has the {name} {string.Join(",", all)}");
    }

    private string Padding => _node.GetAttrString("padding", "VALID");

    /// <summary>[before, after] of each dimension of the picture where the file has them as numbers.</summary>
    private (long Before, long After)[]? Explicit(int n)
    {
        if (Padding != "EXPLICIT") return Padding is "SAME" or "VALID" ? null : throw No($"the padding {Padding}"); var all = _node.GetAttrInts("explicit_paddings"); if (all?.Length != 2 * (n + 2) || all.Any(v => v < 0)) throw Wrong("has no paddings"); int from = Last ? 1 : 2;
        if (all[0] + all[1] + all[Last ? 2 * n + 2 : 2] + all[Last ? 2 * n + 3 : 3] != 0) throw No("a padding of images or channels"); return Enumerable.Range(from, n).Select(d => (all[2 * d], all[2 * d + 1])).ToArray();
    }

    private void PadsInto(List<(string, object)> attributes, (long Before, long After)[]? pads) => attributes.Add(pads == null ? ("auto_pad", Padding == "SAME" ? "SAME_UPPER" : "VALID") : ("pads", pads.Select(p => p.Before).Concat(pads.Select(p => p.After)).ToArray()));

    /// <summary>The shape behind a window of the size <paramref name="window"/>.</summary>
    private int[] Behind(int[]? x, int n, long[] window, long[] steps, long[] apart, (long Before, long After)[]? pads, int channels)
    {
        var y = x == null ? Unknown(n + 2)! : (int[])x.Clone(); int from = Last ? 1 : 2; if (y.Length != n + 2) throw Wrong($"gets {y.Length} dimensions"); y[Last ? n + 1 : 1] = channels;
        for (int d = 0; d < n; d++)
        {
            if (y[from + d] < 0) continue; long side = y[from + d], wide = (window[d] - 1) * apart[d] + 1; if (pads != null) side += pads[d].Before + pads[d].After;
            y[from + d] = (int)(Padding == "SAME" ? (side + steps[d] - 1) / steps[d] : side < wide ? throw Wrong($"has a window of {wide} over {side}") : (side - wide) / steps[d] + 1);
        }
        return y;
    }

    private static long[] ChannelsFirst(int n) => Enumerable.Range(1, n).Select(d => (long)d).Prepend(n + 1).Prepend(0).ToArray();
    private static long[] ChannelsLast(int n) => Enumerable.Range(2, n).Select(d => (long)d).Prepend(0).Append(1).ToArray();
    private string First(string x, int n) => Last ? Turn(x, ChannelsFirst(n)) : x;

    /// <summary>Weights stand as [height, width, channels in, channels out], those of one filter a channel as [height, width, channels, filters each].</summary>
    private void Convolution(bool each, int n)
    {
        int[]? x = Sides(0); int[] w = Sides(1) is { } s && s.Length == n + 2 && s.All(d => d > 0) ? s : throw No("weights of which the file does not say the shape"); int from = Last ? n + 1 : 1; if (x != null && x.Length != n + 2) throw Wrong($"gets {x.Length} dimensions");
        long[] steps = Spatial("strides", n), apart = Spatial("dilations", n), window = L(w.Take(n)); var pads = Explicit(n); int channels = x?[from] ?? -1; if (channels < 0) channels = each ? w[n] : throw No("a picture of which the file does not say how many channels it has");
        if (each ? channels != w[n] : channels % w[n] != 0) throw Wrong($"has weights [{string.Join(",", w)}] for {channels} channels"); long groups = each ? channels : channels / w[n]; int made = each ? checked(w[n] * w[n + 1]) : w[n + 1]; var y = Behind(x, n, window, steps, apart, pads, made); int type = Kind(0);
        var then = _node.Op[0] == '_' ? _node.Attributes.GetValueOrDefault("fused_ops")?.Strings ?? Array.Empty<string>() : Array.Empty<string>(); string? output = then.Length == 0 ? Out(y) : null;
        var a = new List<(string, object)> { ("strides", steps) }; PadsInto(a, pads); if (apart.Any(d => d != 1)) a.Add(("dilations", apart)); string result;
        if (Last && n == 2 && (each ? w[3] == 1 : groups == 1))       // these kernels read a picture with its channels last as it is
        {
            a.Add(("_data_format", "NHWC")); if (each && channels > 1) a.Add(("group", -1L)); result = Do("Conv", new[] { In(0), Turned(1, new[] { 3, 0, 1, 2 }) }, output, a.ToArray());
        }
        else
        {
            if (groups != 1) a.Add(("group", groups)); var size = Enumerable.Range(0, n); string weights = each ? Turned(1, size.Prepend(n + 1).Prepend(n).ToArray(), w.Take(n).Prepend(1).Prepend(made).ToArray()) : Turned(1, size.Prepend(n).Prepend(n + 1).ToArray());
            result = Do("Conv", new[] { First(In(0), n), weights }, Last ? null : output, a.ToArray()); if (Last) result = Turn(result, ChannelsLast(n), output);
        }
        if (then.Length > 0) Then(result, then, 2, y, type);
    }

    /// <summary>The gradient of a convolution, which networks use to make a picture larger. The first input is the size of the result: several sizes give the same number of windows.</summary>
    private void TransposedConvolution(bool each, int n)
    {
        int[]? x = Sides(2), told = Partly(0) is { } t ? Resolved(t, null) : null; int[] w = Sides(1) is { } s && s.Length == n + 2 && s.All(d => d > 0) ? s : throw No("weights of which the file does not say the shape"); int from = Last ? 1 : 2, channel = Last ? n + 1 : 1;
        if (x != null && x.Length != n + 2 || told != null && told.Length != n + 2) throw Wrong("gets another number of dimensions"); long[] steps = Spatial("strides", n), apart = Spatial("dilations", n); var pads = Explicit(n);
        var y = told ?? Unknown(n + 2)!; y[channel] = w[n]; if (y[0] < 0 && x != null) y[0] = x[0]; int type = Kind(2); string output = Out(y, type), picture = First(In(2), n); long[] full = new long[n], before = new long[n], after = new long[n], more = new long[n]; bool known = true; var size = Enumerable.Range(0, n);
        string weights = each ? Turned(1, size.Prepend(n + 1).Prepend(n).ToArray(), w.Take(n).Prepend(1).Prepend(checked(w[n] * w[n + 1])).ToArray()) : Turned(1, size.Prepend(n).Prepend(n + 1).ToArray());
        for (int d = 0; d < n; d++)
        {
            long reach = (w[d] - 1) * apart[d] + 1; if (x == null || x[from + d] < 0 || y[from + d] < 0) { known = false; continue; }
            full[d] = (x[from + d] - 1) * steps[d] + reach; if (pads != null) (before[d], after[d]) = pads[d]; long over = full[d] - y[from + d] - before[d] - after[d];       // what the size of the result leaves of the whole one
            if (over >= 0) { before[d] += pads != null ? 0 : over / 2; after[d] += pads != null ? over : over - over / 2; } else more[d] = -over; if (more[d] >= Math.Max(steps[d], apart[d])) throw Wrong("makes a size that these windows do not give");
        }
        var a = new List<(string, object)> { ("strides", steps), ("dilations", apart) }; if (each && w[n] > 1) a.Add(("group", (long)w[n]));
        if (known)
        {
            a.Add(("pads", before.Concat(after).ToArray())); a.Add(("output_padding", more)); string result = Do("ConvTranspose", new[] { picture, weights }, Last ? null : output, a.ToArray()); if (Last) Turn(result, ChannelsLast(n), output); return;
        }
        // sizes that only the run knows: all of it is computed, with room at the end, and cut to the size
        a.Add(("output_padding", Array.ConvertAll(steps, v => v - 1))); string whole = Do("ConvTranspose", new[] { picture, weights }, null, a.ToArray()); var starts = new object[n]; var ends = new object[n];
        for (int d = 0; d < n; d++)
        {
            object wide = y[from + d] >= 0 ? (long)y[from + d] : Cast(Slice(In(0), L(from + d), L(from + d + 1), L(0)), OnnxDataType.INT64), reach = Plus(Times(Side(2, from + d), steps[d]), (w[d] - 1) * apart[d] + 1 - steps[d]);
            starts[d] = pads != null ? pads[d].Before : Do("Div", new[] { Do("Max", new[] { Text(Less(reach, wide)), Ints(0) }), Ints(2) }); ends[d] = Do("Add", new[] { Text(starts[d]), Text(wide) });
        }
        string cut = Do("Slice", new[] { whole, Sizes(starts), Sizes(ends), Ints(size.Select(d => 2L + d).ToArray()) }, Last ? null : output); if (Last) Turn(cut, ChannelsLast(n), output);
    }

    private void Pool(string kind, int n)
    {
        bool given = _node.Op == "MaxPoolV2"; long[] window = Spatial(given ? Few(1, "a window") : _node.GetAttrInts("ksize"), "ksize", n), steps = Spatial(given ? Few(2, "steps") : _node.GetAttrInts("strides"), "strides", n); var pads = Explicit(n); var x = Sides(0);
        string output = Out(Behind(x, n, window, steps, Enumerable.Repeat(1L, n).ToArray(), pads, x?[Last ? n + 1 : 1] ?? -1)); var a = new List<(string, object)> { ("kernel_shape", window), ("strides", steps) }; PadsInto(a, pads);
        if (Last && n == 2) { a.Add(("_data_format", "NHWC")); Do(kind, new[] { In(0) }, output, a.ToArray()); return; }
        string y = Do(kind, new[] { First(In(0), n) }, Last ? null : output, a.ToArray()); if (Last) Turn(y, ChannelsLast(n), output);
    }

    /// <summary>The places count through a picture with its channels last, ONNX's through one with its channels first and through all images.</summary>
    private void PoolWithPlaces()
    {
        long[] window = Spatial("ksize", 2), steps = Spatial("strides", 2); var pads = Explicit(2); var x = Sides(0); if (!Last) throw No("this layout"); if (x is not { Length: 4 } || x[1] < 0 || x[2] < 0 || x[3] < 0) throw No("a picture of which the file does not say the size"); long high = x[1], wide = x[2], deep = x[3];
        var y = Behind(x, 2, window, steps, L(1, 1), pads, x[3]); var a = new List<(string, object)> { ("kernel_shape", window), ("strides", steps) }; PadsInto(a, pads); int type = OnnxDataType.INT64, index = _node.GetAttrType("Targmax", Int64); string value = Temporary(), place = Temporary();
        Add("MaxPool", new[] { Turn(In(0), ChannelsFirst(2)) }, new[] { value, place }, a.ToArray()); Turn(value, ChannelsLast(2), Out(y)); if (!Wanted(1)) return;
        string at = Do("Add", new[] { Do("Mul", new[] { Do("Mod", new[] { place, Number(high * wide, type) }), Number(deep, type) }), Count(deep, L(1, -1, 1, 1)) }); if (Flag("include_batch_in_index")) at = Do("Add", new[] { at, Do("Mul", new[] { Count(Side(0, 0), L(-1, 1, 1, 1)), Number(high * wide * deep, type) }) });
        string turned = Turn(at, ChannelsLast(2), index == Int64 ? Out(y, index, 1) : null); if (index != Int64) Cast(turned, OnnxOf(index), Out(y, index, 1));
    }

    // ── Normalisation ──

    /// <summary>(x - mean) / sqrt(variance + epsilon) * scale + offset, where they are constants as one factor and one summand a channel. Without a scale (an input below 0) it is 1.</summary>
    private string Normalised(string x, bool last, int rank, int scale, int offset, int mean, int variance, double epsilon, string? output)
    {
        long[] shape = last ? L(-1) : Enumerable.Repeat(1L, rank - 2).Prepend(-1).ToArray();
        if (Fixed(offset) is { } b && Fixed(mean) is { } m && Fixed(variance) is { } v && (scale < 0 || Fixed(scale) != null))
        {
            var s = scale < 0 ? Enumerable.Repeat(1f, m.Length).ToArray() : Fixed(scale)!; int n = m.Length; if (b.Length != n || v.Length != n || s.Length != n) throw Wrong("has not as many scales as means"); var by = new double[n]; for (int i = 0; i < n; i++) by[i] = s[i] / Math.Sqrt(v[i] + epsilon); var dims = Array.ConvertAll(shape, d => d < 0 ? n : 1);
            return Do("Add", new[] { Do("Mul", new[] { x, Constant(dims, Array.ConvertAll(by, d => (float)d)) }), Constant(dims, Enumerable.Range(0, n).Select(i => (float)(b[i] - m[i] * by[i])).ToArray()) }, output);
        }
        string Of(int k) => last ? In(k) : Reshape(In(k), shape); string y = Do("Div", new[] { Do("Sub", new[] { x, Of(mean) }), Do("Sqrt", new[] { Do("Add", new[] { Of(variance), Number(epsilon) }) }) }); if (scale >= 0) y = Do("Mul", new[] { y, Of(scale) }); return Do("Add", new[] { y, Of(offset) }, output);
    }

    private void BatchNorm()
    {
        var x = Sides(0); int rank = x?.Length ?? 4; double epsilon = Real("epsilon", 1e-4f), share = Real("exponential_avg_factor", 1); if (!Flag("is_training", true)) { Normalised(In(0), Last, rank, 1, 2, 3, 4, epsilon, Out(x)); Same(3, 1); Same(4, 2); return; }
        // left in training mode: the mean and the variance are those of the images that come in
        var axes = Enumerable.Range(0, rank).Where(d => d != (Last ? rank - 1 : 1)).ToArray(); string over = Ints(L(axes)), mean = Do("ReduceMean", new[] { In(0), over }, null, ("keepdims", 1L)), apart = Do("Sub", new[] { In(0), mean }), variance = Do("ReduceMean", new[] { Do("Mul", new[] { apart, apart }), over }, null, ("keepdims", 1L));
        long[] shape = Enumerable.Range(0, rank).Select(d => d == (Last ? rank - 1 : 1) ? -1L : 1L).ToArray(); string by = Do("Div", new[] { Reshape(In(1), shape), Do("Sqrt", new[] { Do("Add", new[] { variance, Number(epsilon) }) }) }); Do("Add", new[] { Do("Mul", new[] { apart, by }), Reshape(In(2), shape) }, Out(x)); int[] list = { Sides(1)?[0] ?? -1 };
        string Mixed(string now, int before) => share == 1 ? now : Do("Add", new[] { Do("Mul", new[] { now, Number(share) }), Do("Mul", new[] { In(before), Number(1 - share) }) });
        if (Wanted(1)) Do("Identity", new[] { Mixed(Reshape(mean, L(-1)), 3) }, Out(list, 0, 1)); if (!Wanted(2)) return;
        object count = 1L; foreach (int d in axes) count = Product(count, Side(0, d)); string n = Cast(Text(count), OnnxDataType.FLOAT), sample = Do("Div", new[] { n, Do("Max", new[] { Do("Sub", new[] { n, Number(1) }), Number(1) }) }); Do("Identity", new[] { Mixed(Do("Mul", new[] { Reshape(variance, L(-1)), sample }), 4) }, Out(list, 0, 2));
    }

    private void OldBatchNorm() => Normalised(In(0), true, 4, Flag("scale_after_normalization") ? 4 : -1, 3, 1, 2, Real("variance_epsilon"), Out(Sides(0)));

    // ── Pieces of a picture ──

    /// <summary>All windows of a picture: [image, down, right, height, width, channel].</summary>
    private (string Value, int Down, int Right) Windows(long[] window, long[] steps, long[] apart, double outside)
    {
        var x = Sides(0); if (x is not { Length: 4 } || x[1] < 1 || x[2] < 1) throw No("a picture of which the file does not say the size"); if (Padding is not ("SAME" or "VALID")) throw No($"the padding {Padding}"); string y = In(0); int[] made = new int[2]; long[] before = new long[2], after = new long[2];
        for (int d = 0; d < 2; d++)
        {
            long side = x[1 + d], wide = (window[d] - 1) * apart[d] + 1; if (Padding == "VALID") { made[d] = side < wide ? throw Wrong($"has a window of {wide} over {side}") : (int)((side - wide) / steps[d] + 1); continue; }
            made[d] = (int)((side + steps[d] - 1) / steps[d]); long more = Math.Max(0, (made[d] - 1) * steps[d] + wide - side); before[d] = more / 2; after[d] = more - more / 2;
        }
        if (before.Concat(after).Any(p => p != 0)) y = Do("Pad", new[] { y, Ints(0, before[0], before[1], 0, 0, after[0], after[1], 0), Number(outside, OnnxOf(Kind(0))) }, null, ("mode", "constant"));
        for (int d = 0; d < 2; d++)
        {
            Spend(4L * made[d] * window[d]); var at = new float[checked((int)(made[d] * window[d]))]; for (int i = 0; i < at.Length; i++) at[i] = i / window[d] * steps[d] + i % window[d] * apart[d]; y = Do("Gather", new[] { y, Constant(new[] { made[d], (int)window[d] }, at, OnnxDataType.INT64) }, null, ("axis", 1L + 2 * d));
        }
        return (Turn(y, L(0, 1, 3, 2, 4, 5)), made[0], made[1]);
    }

    private void Patches()
    {
        long[] window = Spatial("ksizes", 2); var (y, down, right) = Windows(window, Spatial("strides", 2), Spatial("rates", 2), 0); var x = Sides(0)!; object values = Times(Side(0, 3), window[0] * window[1]); Shaped(y, new[] { Side(0, 0), (long)down, (long)right, values }, Out(new[] { x[0], down, right, Known(values) }));
    }

    /// <summary>The largest sum of the picture and a filter in each window: what a dilation of a grey picture is.</summary>
    private void Dilation()
    {
        var w = Sides(1); if (w is not { Length: 3 } || w[0] < 1 || w[1] < 1) throw No("a filter of which the file does not say the shape"); var (y, down, right) = Windows(L(w[0], w[1]), Spatial("strides", 2), Spatial("rates", 2), float.MinValue);
        Do("ReduceMax", new[] { Do("Add", new[] { y, In(1) }), Ints(3, 4) }, Out(new[] { Sides(0)![0], down, right, Sides(0)![3] }), ("keepdims", 0L));
    }

    // ── Diagonals ──

    private void Band()
    {
        int rank = Rank(0), type = OnnxDataType.INT64; string x = In(0); if (rank < 2) throw Wrong("gets no matrix"); string below = Do("Sub", new[] { Count(Side(0, -2), L(-1, 1)), Count(Side(0, -1), L(1, -1)) }); string? keep = null; var number = new[] { Few(1), Few(2) };       // how far below the main diagonal each value is
        for (int d = 0; d < 2; d++)
        {
            if (number[d] is { Length: 1 } n && n[0] < 0) continue; string most = Reshape(Cast(In(1 + d), type), L()), far = d == 0 ? below : Do("Neg", new[] { below }), inside = Do("LessOrEqual", new[] { far, most });
            if (number[d] == null) inside = Do("Or", new[] { inside, Do("Less", new[] { most, Number(0, type) }) }); keep = keep == null ? inside : Do("And", new[] { keep, inside });       // a negative number keeps all of that side
        }
        if (keep == null) Same(); else Do("Where", new[] { keep, x, Number(0, OnnxOf(Kind(0))) }, Out(Sides(0)));
    }

    /// <summary>One diagonal, or a band of them, whose shorter ones the file pads to the longest.</summary>
    private void Diagonal()
    {
        string op = _node.Op; bool part = op.Contains("Part"), set = op.Contains("Set"), first = op[^1] is not ('2' or '3'); int type = OnnxOf(Kind(0)); var given = first ? L(0) : Few(set ? 2 : 1, "a diagonal"); if (given.Length is not (1 or 2)) throw Wrong("names no diagonal"); long low = given[0], high = given[^1]; if (low > high) throw Wrong("has its diagonals in the wrong order");
        string align = op[^1] == '3' ? _node.GetAttrString("align", "RIGHT_LEFT") : "LEFT_LEFT"; var x = Sides(0) ?? throw No("matrices of which the file does not say how many dimensions they have"); bool band = low != high; int rank = x.Length; object rows, columns;
        if (part || set) { if (rank < 2) throw Wrong("gets no matrix"); rows = Side(0, -2); columns = Side(0, -1); }
        else
        {
            // with no size given the matrix is square, else as small as the diagonals allow
            object n = Side(0, -1); long? Told(int k) => !first && Has(k) && Few(k, "a number of rows") is { Length: 1 } v && v[0] >= 0 ? v[0] : null; long? r = Told(2), c = Told(3); long down = Math.Max(-high, 0), right = Math.Max(low, 0); if (r == null && c == null) down = right = Math.Max(down, right);
            rows = r is { } a ? a : Plus(n, down); columns = c is { } b ? b : Plus(n, right);
        }
        var of = x[..^(part || set ? 2 : band ? 2 : 1)]; int[] matrix = of.Append(Known(rows)).Append(Known(columns)).ToArray(); string outside = !first && !set && Has(part ? 2 : 4) ? Reshape(In(part ? 2 : 4), L()) : Number(0, type);
        if (!band)
        {
            if (part) DiagonalOf(In(0), rows, columns, low, type, Out(of.Append(Known(Smaller(low < 0 ? Plus(rows, low) : rows, low < 0 ? columns : Plus(columns, -low)))).ToArray())); else if (set) WithDiagonal(In(0), rows, columns, In(1), rank - 1, low, Out(x)); else WithDiagonal(outside, rows, columns, In(0), rank, low, Out(matrix)); return;
        }
        if (rows is not long high_ || columns is not long wide || high - low >= high_ + wide || of.Any(d => d < 0)) throw No("several diagonals of matrices of which the file does not say the size");
        long Long(long k) => Math.Min(high_ + Math.Min(k, 0), wide - Math.Max(k, 0)); long most = 0; for (long k = low; k <= high; k++) { if (Long(k) < 1) throw Wrong($"has no diagonal {k}"); most = Math.Max(most, Long(k)); } if (align is not ("RIGHT_LEFT" or "LEFT_RIGHT" or "LEFT_LEFT" or "RIGHT_RIGHT")) throw No($"the alignment {align}");
        bool Left(long k) => k >= 0 && align.StartsWith("LEFT") || k <= 0 && align.EndsWith("LEFT"); int count = (int)(high - low + 1);
        if (part)
        {
            var lines = new string[count];
            for (int i = 0; i < count; i++)
            {
                long k = high - i, more = most - Long(k); string line = DiagonalOf(In(0), rows, columns, k, type); if (more > 0) line = Do("Pad", new[] { line, Ints(new long[rank - 2].Append(Left(k) ? 0 : more).Concat(new long[rank - 2]).Append(Left(k) ? more : 0).ToArray()), outside }, null, ("mode", "constant")); lines[i] = Do("Unsqueeze", new[] { line, Ints(-2) });
            }
            Do("Concat", lines, Out(of.Append(count).Append((int)most).ToArray()), ("axis", -2L)); return;
        }
        string y = set ? In(0) : outside, all = In(set ? 1 : 0);
        for (int i = 0; i < count; i++)
        {
            long k = high - i, n = Long(k), start = Left(k) ? 0 : most - n; string line = Do("Squeeze", new[] { Slice(all, L(i, start), L(i + 1, start + n), L(-2, -1)), Ints(-2) }); y = WithDiagonal(y, rows, columns, line, rank - 1, k, i == count - 1 ? Out(matrix) : null);
        }
    }

    // ── Boxes ──

    private string Column(string rows, int k) => Slice(rows, L(k), L(k + 1), L(1));

    private void Boxes()
    {
        int version = char.IsDigit(_node.Op[^1]) ? _node.Op[^1] - '0' : 1; double sigma = version == 5 ? One(5, "a soft_nms_sigma") : 0; string List(int k) => Reshape(In(k), L(1)); string most = Reshape(Cast(In(2), OnnxDataType.INT64), L(1)); var boxes = Do("Unsqueeze", new[] { In(0), Ints(0) }); var scores = Reshape(In(1), L(1, 1, -1));
        // with a sigma the scores of boxes that overlap a chosen one go down instead, however large the overlap: no limit then
        string overlap = sigma > 0 ? Constant(new[] { 1 }, new[] { 2f }) : version == 1 ? Constant(new[] { 1 }, new[] { (float)Real("iou_threshold", .5) }) : List(3); var inputs = new List<string> { boxes, scores, most, overlap }; if (version >= 3) inputs.Add(List(4)); string chosen = Temporary(), left = Temporary();
        if (sigma > 0) Add("NonMaxSuppression", inputs.ToArray(), new[] { chosen, left }, ("soft_nms_sigma", sigma)); else Add("NonMaxSuppression", inputs.ToArray(), new[] { chosen });
        string which = Column(chosen, 2), at = Reshape(which, L(-1)); bool full = version >= 4 && Flag("pad_to_max_output_size"); int[] shape = { full && Few(2) is { Length: 1 } m ? (int)m[0] : -1 };
        string Filled(string values, int type) => !full ? values : Do("Slice", new[] { Do("Concat", new[] { values, Do("Expand", new[] { Number(0, type), most }) }, null, ("axis", 0L)), Ints(0), most, Ints(0) });       // zeros behind the last box
        Cast(Filled(at, OnnxDataType.INT64), OnnxDataType.INT32, Out(shape, Int32)); if (version == 5 && Wanted(1)) Do("Identity", new[] { Filled(sigma > 0 ? left : Do("GatherND", new[] { In(1), which }), OnnxDataType.FLOAT) }, Out(shape, Kind(1), 1)); if (version >= 4) Cast(Do("Size", new[] { at }), OnnxDataType.INT32, Out(Array.Empty<int>(), Int32, version - 3));
    }

    /// <summary>For every image the best boxes of all classes together. The scores of the chosen ones go into a table of all, from which the best are taken.</summary>
    private void BoxesOfClasses()
    {
        int[] b = Sides(0) ?? new[] { -1, -1, -1, 4 }, s = Sides(1) ?? new[] { -1, -1, -1 }; if (b.Length != 4 || s.Length != 3 || b[2] < 1 || s[2] < 1 || b[2] != 1 && b[2] != s[2]) throw No("boxes of which the file does not say for how many classes they are"); long classes = s[2], total = Few(3, "a number of boxes")[0]; bool own = b[2] != 1; int whole = OnnxDataType.INT64;
        if (Flag("pad_per_class")) total = Math.Min(total, checked(Few(2, "a number of boxes for a class")[0] * classes)); if (total is < 1 or > 1 << 24) throw Wrong($"asks for {total} boxes"); object images = Side(1, 0), n = Side(1, 1), lines = Times(images, classes); string table = Turn(In(1), L(0, 2, 1)), boxes = own ? Turn(In(0), L(0, 2, 1, 3)) : In(0);
        string List(int k) => Reshape(In(k), L(1)); string flat = Shaped(table, new[] { lines, n }), chosen = Do("NonMaxSuppression", new[] { Shaped(boxes, new[] { own ? lines : images, n, 4L }), own ? Shaped(table, new[] { lines, 1L, n }) : table, Reshape(Cast(In(2), whole), L(1)), List(4), List(5) });
        string line = own ? Column(chosen, 0) : Do("Add", new[] { Do("Mul", new[] { Column(chosen, 0), Number(classes, whole) }), Column(chosen, 1) }), at = Do("Concat", new[] { line, Column(chosen, 2) }, null, ("axis", 1L));
        string best = Do("ScatterND", new[] { Do("Expand", new[] { Number(double.NegativeInfinity), Sizes(lines, n) }), at, Do("GatherND", new[] { flat, at }) }), value = Temporary(), place = Temporary(); best = Do("Pad", new[] { Shaped(best, new[] { images, Times(n, classes) }), Ints(0, 0, 0, total), Number(double.NegativeInfinity) }, null, ("mode", "constant"));
        Add("TopK", new[] { best, Ints(total) }, new[] { value, place }, ("axis", -1L)); string sure = Do("Greater", new[] { value, Number(float.MinValue) }); place = Do("Where", new[] { sure, place, Number(0, whole) }); string each = Reshape(Text(n), L());
        string kind = Do("Div", new[] { place, each }), where = Do("Unsqueeze", new[] { own ? place : Do("Mod", new[] { place, each }), Ints(-1) }), picked = Do("GatherND", new[] { Shaped(boxes, new[] { images, own ? Times(n, classes) : n, 4L }), where }, null, ("batch_dims", 1L)); int count = (int)total, many = Known(images);
        if (Flag("clip_boxes", true)) picked = Do("Clip", new[] { picked }, null, ("min", 0.0), ("max", 1.0)); Do("Where", new[] { Do("Unsqueeze", new[] { sure, Ints(-1) }), picked, Number(0) }, Out(new[] { many, count, 4 })); Do("Where", new[] { sure, value, Number(0) }, Out(new[] { many, count }, 0, 1));
        Do("Where", new[] { sure, Cast(kind, OnnxDataType.FLOAT), Number(0) }, Out(new[] { many, count }, 0, 2)); Do("ReduceSum", new[] { Cast(sure, OnnxDataType.INT32), Ints(1) }, Out(new[] { many }, Int32, 3), ("keepdims", 0L));
    }

    // ── Pictures ──

    private int[] Resized(int[]? x, float[]? size) { if (x is { Length: not 4 }) throw Wrong("gets no picture"); var y = x == null ? Unknown(4)! : (int[])x.Clone(); for (int d = 0; d < 2; d++) y[1 + d] = size is { Length: 2 } && !float.IsNaN(size[d]) ? (int)size[d] : -1; return y; }
    private string Real(int k) => Whole(k) ? Cast(In(k), OnnxDataType.FLOAT) : In(k);

    private void Resize()
    {
        bool near = _node.Op == "ResizeNearestNeighbor", cubic = _node.Op == "ResizeBicubic", corners = Flag("align_corners"), centers = Flag("half_pixel_centers"); if (corners && centers) throw Wrong("has align_corners and half_pixel_centers"); var y = Resized(Sides(0), Partly(1));
        var a = new List<(string, object)> { ("mode", near ? "nearest" : cubic ? "cubic" : "linear"), ("coordinate_transformation_mode", corners ? "align_corners" : centers ? "half_pixel" : "asymmetric"), ("axes", L(1, 2)) };
        if (near) a.Add(("nearest_mode", corners || centers ? "round_prefer_ceil" : "floor")); if (cubic) { a.Add(("cubic_coeff_a", centers ? -.5 : -.75)); if (centers) a.Add(("exclude_outside", 1L)); }
        Do("Resize", new[] { near ? In(0) : Real(0), "", "", Few(1) is { } size ? Ints(size) : Cast(In(1), OnnxDataType.INT64) }, Out(y, near ? 0 : Float), a.ToArray());
    }

    /// <summary>Every value is the mean of the area it covers: a product with one matrix for the rows and one for the columns.</summary>
    private void ResizeArea()
    {
        var x = Sides(0); var size = Few(1, "a size"); if (x is not { Length: 4 } || x[1] < 1 || x[2] < 1 || x[3] < 1) throw No("a picture of which the file does not say the size"); if (size.Length != 2 || size.Any(v => v is < 1 or > 65536)) throw Wrong("asks for no picture"); bool corners = Flag("align_corners");
        string Shares(int from, int to)
        {
            Spend(4L * from * to); var w = new float[checked(from * to)]; float step = corners && to > 1 ? (from - 1) / (float)(to - 1) : from / (float)to;
            for (int i = 0; i < to; i++)
            {
                float low = i * step, high = (i + 1) * step;       // the first and the last pixel count for the part of them that is covered; beyond the edge the last one goes on
                for (int j = (int)MathF.Floor(low), end = (int)MathF.Ceiling(high); j < end; j++) w[i * from + Math.Clamp(j, 0, from - 1)] += (j < low ? j + 1 > high ? step : j + 1 - low : j + 1 > high ? high - j : 1) / step;
            }
            return Constant(new[] { to, from }, w);
        }
        long rows = x[1], columns = x[2], channels = x[3], high = size[0], wide = size[1]; string y = Do("MatMul", new[] { Shares(x[1], (int)high), Shaped(Real(0), new[] { Side(0, 0), rows, columns * channels }) });
        y = Do("MatMul", new[] { Shares(x[2], (int)wide), Shaped(y, new[] { Times(Side(0, 0), high), columns, channels }) }); Shaped(y, new[] { Side(0, 0), high, wide, channels }, Out(new[] { x[0], (int)high, (int)wide, x[3] }, Float));
    }

    private void Crops()
    {
        var x = Sides(0); var y = Resized(x, Partly(3)); y[0] = Sides(1)?[0] ?? -1;
        Turn(Do("CropAndResize", new[] { Turn(Real(0), ChannelsFirst(2)), In(1), In(2), In(3) }, null, ("mode", _node.GetAttrString("method", "bilinear")), ("extrapolation_value", Real("extrapolation_value"))), ChannelsLast(2), Out(y, Float));
    }

    private string[] Channels(string x) { var c = new[] { Temporary(), Temporary(), Temporary() }; Add("Split", new[] { x }, c, ("axis", -1L), ("num_outputs", 3L)); return c; }

    /// <summary>The hue of a picture, from 0 to 1, its darkest channel, how far the lightest is above it, and the lightest.</summary>
    private (string Hue, string Low, string Range, string High) Hue(string x)
    {
        var c = Channels(x); string high = Do("ReduceMax", new[] { x, Ints(-1) }, null, ("keepdims", 1L)), low = Do("ReduceMin", new[] { x, Ints(-1) }, null, ("keepdims", 1L)), range = Do("Sub", new[] { high, low }), by = Do("Div", new[] { Number(1.0 / 6), range });
        string Of(int a, int b, double from) { string y = Do("Mul", new[] { by, Do("Sub", new[] { c[a], c[b] }) }); return from == 0 ? y : Do("Add", new[] { y, Number(from) }); }
        string hue = Do("Where", new[] { Do("Equal", new[] { c[0], high }), Of(1, 2, 0), Do("Where", new[] { Do("Equal", new[] { c[1], high }), Of(2, 0, 2.0 / 6), Of(0, 1, 4.0 / 6) }) }); hue = Do("Where", new[] { Do("Greater", new[] { range, Number(0) }), hue, Number(0) });
        return (Do("Where", new[] { Do("Less", new[] { hue, Number(0) }), Do("Add", new[] { hue, Number(1) }), hue }), low, range, high);
    }

    private string Saturation(string range, string high) => Do("Where", new[] { Do("Greater", new[] { high, Number(0) }), Do("Div", new[] { range, high }), Number(0) });

    private void Coloured(string hue, string low, string range, string output)
    {
        string turn = Do("Mul", new[] { hue, Number(6) }); string Part(double middle, bool outward)
        {
            string away = Do("Abs", new[] { Do("Sub", new[] { turn, Number(middle) }) }), share = outward ? Do("Sub", new[] { away, Number(1) }) : Do("Sub", new[] { Number(2), away }); return Do("Add", new[] { low, Do("Mul", new[] { range, Do("Clip", new[] { share }, null, ("min", 0.0), ("max", 1.0)) }) });
        }
        Do("Concat", new[] { Part(3, true), Part(2, false), Part(4, false) }, output, ("axis", -1L));
    }

    // ── Rounding as a quantized model does ──

    private void RoundedByChannel()
    {
        float[] low = Fixed(1) ?? throw No("a range that only the run knows"), high = Fixed(2) ?? throw No("a range that only the run knows"); int n = low.Length; if (high.Length != n) throw Wrong("has not as many ends as starts"); var r = low.Zip(high, (a, b) => Moved(a, b, (int)Int("num_bits", 8), Flag("narrow_range"))).ToArray();
        string List(Func<(double Low, double High, double Step), double> value) => Constant(new[] { n }, Array.ConvertAll(r, v => (float)value(v))); string from = List(v => v.Low), step = List(v => v.Step), steps = Do("Mul", new[] { Do("Sub", new[] { Do("Min", new[] { Do("Max", new[] { In(0), from }), List(v => v.High) }), from }), List(v => v.Step == 0 ? 0 : 1 / v.Step) });
        Do("Add", new[] { Do("Mul", new[] { Do("Floor", new[] { Do("Add", new[] { steps, Number(.5) }) }), step }), from }, Out(Sides(0)));
    }

    /// <summary>Rounds to steps with zero in the middle, wide enough for the larger side of the range: the one given, or that of the values themselves, for all together or for each place of an axis.</summary>
    private void RoundedBySide()
    {
        bool given = Flag("range_given", _node.Op[^1] == '3'), signed = Flag("signed_input", true), narrow = Flag("narrow_range"), even = _node.GetAttrString("round_mode", "HALF_TO_EVEN") == "HALF_TO_EVEN"; long axis = Int("axis", -1); int bits = _node.Op[^1] == '3' ? (int)One(3, "a number of bits") : (int)Int("num_bits", 8); if (bits is < 1 or > 62) throw Wrong($"rounds to {bits} bits");
        double most = signed ? (1L << (bits - 1)) - 1 : (1L << bits) - 1, least = !signed ? 0 : -(double)(1L << (bits - 1)) + (narrow ? 1 : 0); string low, high, x = In(0); int rank = axis < 0 ? 0 : Rank(0); long[] shape = axis < 0 ? L() : Enumerable.Range(0, rank).Select(d => d == axis ? -1L : 1L).ToArray();
        if (given) { low = Reshape(In(1), shape); high = Reshape(In(2), shape); } else { var a = axis < 0 ? new[] { x } : new[] { x, Ints(Enumerable.Range(0, rank).Where(d => d != axis).Select(d => (long)d).ToArray()) }; low = Do("ReduceMin", a, null, ("keepdims", axis < 0 ? 0L : 1L)); high = Do("ReduceMax", a, null, ("keepdims", axis < 0 ? 0L : 1L)); }
        string step = Do("Div", new[] { high, Number(most) }); if (least != 0) step = Do("Max", new[] { step, Do("Div", new[] { low, Number(least) }) }); string by = Do("Where", new[] { Do("Greater", new[] { step, Number(0) }), Do("Reciprocal", new[] { step }), Number(0) });
        if (given) x = Do("Min", new[] { Do("Max", new[] { x, Do("Mul", new[] { step, Number(least) }) }), Do("Mul", new[] { step, Number(most) }) }); x = Do("Mul", new[] { x, by }); x = even ? Do("Round", new[] { x }) : Do("Floor", new[] { Do("Add", new[] { x, Number(.5) }) }); Do("Mul", new[] { x, step }, Out(Sides(0)));
    }
}
