using System.Globalization;
using System.Text;

namespace SpawnDev.ILGPU.ML.Preprocessing;

/// <summary>A template that cannot be read or run. <paramref name="raised"/>: it was the template's own <c>raise_exception</c> (a conversation it does not take), not a fault.</summary>
internal sealed class JinjaException(string message, bool raised = false) : Exception(message) { public bool Raised => raised; }

/// <summary>
/// Text that knows where each of its characters is from: <see cref="Given"/> has a '1' for what came with the conversation and a '0' for what the template wrote; null = all from the template. All operations carry it along, so that only
/// the template can write control tokens (a message with <c>&lt;|im_end|&gt;</c> in it stays a text).
/// </summary>
internal sealed class JinjaText(string value, string? given = null)
{
    public static readonly JinjaText Empty = new("");
    public string Value => value;
    public string? Given => given;
    /// <summary>This text with one of the template's own behind it.</summary>
    public JinjaText With(string own) => new(Value + own, Given == null ? null : Given + new string('0', own.Length));
    public static JinjaText Of(string s, bool given) => new(s, given && s.Length > 0 ? new string('1', s.Length) : null);
    public override string ToString() => value;

    public JinjaText Part(int at, int length) => at == 0 && length == value.Length ? this : new(value.Substring(at, length), given?.Substring(at, length));
    /// <summary>Another text of the same length, character by character.</summary>
    public JinjaText Same(string other) => other.Length == value.Length ? new(other, given) : new(other, given != null && given.Contains('1') && other.Length > 0 ? new string('1', other.Length) : null);

    // Python counts characters outside the first 65,536 as one
    private int[]? _starts; private bool Plain => _starts == null && !value.Any(char.IsSurrogate);
    private int[] Starts() { if (_starts != null) return _starts; var at = new List<int>(); for (int i = 0; i < value.Length; i += char.IsSurrogatePair(value, i) ? 2 : 1) { at.Add(i); if (i + 1 >= value.Length) break; } at.Add(value.Length); return _starts = at.ToArray(); }
    public int Count => Plain ? value.Length : Starts().Length - 1;
    public JinjaText At(int i) => Plain ? Part(i, 1) : Part(Starts()[i], Starts()[i + 1] - Starts()[i]);

    /// <summary>What Python takes for white space.</summary>
    public static bool Blank(char c) => char.IsWhiteSpace(c) || c is >= '\u001c' and <= '\u001f';
    public JinjaText Strip(string? chars, bool left = true, bool right = true)
    {
        bool Off(char c) => chars == null ? Blank(c) : chars.Contains(c);
        int a = 0, b = value.Length; if (left) while (a < b && Off(value[a])) a++; if (right) while (b > a && Off(value[b - 1])) b--;
        return Part(a, b - a);
    }
    public JinjaText Replace(string old, JinjaText with, long count = -1)
    {
        if (old.Length == 0) throw new JinjaException("replace: nothing to look for");
        int at = value.IndexOf(old, StringComparison.Ordinal); if (at < 0 || count == 0) return this;
        var o = new JinjaOut(); int from = 0;
        for (; at >= 0 && count != 0; at = value.IndexOf(old, from, StringComparison.Ordinal), count--) { o.Add(Part(from, at - from)); o.Add(with); from = at + old.Length; if (o.Length > 1 << 25) throw new JinjaException("a value too large"); }
        o.Add(Part(from, value.Length - from)); return o.Text();
    }
    public List<object?> Split(string? by, long most, bool fromRight)
    {
        var parts = new List<object?>(); if (by == "") throw new JinjaException("split: empty separator");
        if (by == null)
        {
            if (!fromRight)
            {
                int i = 0;
                while (true)
                {
                    while (i < value.Length && Blank(value[i])) i++; if (i >= value.Length) return parts;
                    if (most >= 0 && parts.Count >= most) { parts.Add(Part(i, value.Length - i)); return parts; }
                    int from = i; while (i < value.Length && !Blank(value[i])) i++; parts.Add(Part(from, i - from));
                }
            }
            int e = value.Length;
            while (true)
            {
                while (e > 0 && Blank(value[e - 1])) e--; if (e == 0) break;
                if (most >= 0 && parts.Count >= most) { parts.Add(Part(0, e)); break; }
                int to = e; while (e > 0 && !Blank(value[e - 1])) e--; parts.Add(Part(e, to - e));
            }
            parts.Reverse(); return parts;
        }
        if (!fromRight)
        {
            int from = 0, at;
            while ((most < 0 || parts.Count < most) && (at = value.IndexOf(by, from, StringComparison.Ordinal)) >= 0) { parts.Add(Part(from, at - from)); from = at + by.Length; }
            parts.Add(Part(from, value.Length - from)); return parts;
        }
        int end = value.Length;
        while (most < 0 || parts.Count < most) { int at = end < by.Length ? -1 : value.LastIndexOf(by, end - 1, end, StringComparison.Ordinal); if (at < 0) break; parts.Add(Part(at + by.Length, end - at - by.Length)); end = at; }
        parts.Add(Part(0, end)); parts.Reverse(); return parts;
    }
    public List<object?> Lines()
    {
        var lines = new List<object?>(); int from = 0;
        for (int i = 0; i < value.Length; i++)
        {
            if (value[i] is not ('\n' or '\r' or '\v' or '\f' or '\u001c' or '\u001d' or '\u001e' or '\u0085' or '\u2028' or '\u2029')) continue;
            lines.Add(Part(from, i - from)); if (value[i] == '\r' && i + 1 < value.Length && value[i + 1] == '\n') i++; from = i + 1;
        }
        if (from < value.Length) lines.Add(Part(from, value.Length - from));
        return lines;
    }
    public JinjaText Capitalized() => value.Length == 0 ? this : Same(char.ToUpperInvariant(value[0]) + value[1..].ToLowerInvariant());
}

/// <summary>Where text is collected, with where it is from.</summary>
internal sealed class JinjaOut
{
    private readonly StringBuilder _text = new(); private StringBuilder? _given;
    public int Length => _text.Length;
    public void Add(string s, bool given = false) { if (given && _given == null) _given = new StringBuilder().Append('0', _text.Length); _text.Append(s); _given?.Append(given ? '1' : '0', s.Length); }
    public void Add(JinjaText t)
    {
        if (t.Given == null) { Add(t.Value); return; }
        _given ??= new StringBuilder().Append('0', _text.Length); _text.Append(t.Value); _given.Append(t.Given);
    }
    public JinjaText Text() => new(_text.ToString(), _given?.ToString());
}

/// <summary>A name or a key that is not there: false, empty and no text, but nothing can be asked of it.</summary>
internal sealed class JinjaUndefined(string what) { public JinjaException Fault() => new(what); }

/// <summary>Python's tuple.</summary>
internal class JinjaTuple : List<object?> { public JinjaTuple() { } public JinjaTuple(IEnumerable<object?> items) : base(items) { } }

/// <summary>One group of the filter groupby.</summary>
internal sealed class JinjaGroup(object? key, List<object?> items) : JinjaTuple(new[] { key, items }) { }

/// <summary>Python's dict: keys in the order they came.</summary>
internal sealed class JinjaMap
{
    public readonly List<KeyValuePair<object, object?>> Items = new(); private readonly Dictionary<object, int> _at = new();
    private static object Key(object? k) => k switch
    {
        JinjaText t => t.Value, string or long => k, bool b => b ? 1L : 0L, double d when d == Math.Floor(d) && Math.Abs(d) < 1e15 => (long)d, double => k, null => typeof(void),
        JinjaTuple t => string.Join('\u0001', t.Select(x => Key(x).ToString())), _ => throw new JinjaException("unhashable type as a key"),
    };
    public int Count => Items.Count;
    public bool TryGet(object? key, out object? value) { if (_at.TryGetValue(Key(key), out int i)) { value = Items[i].Value; return true; } value = null; return false; }
    public object? this[string key] { set => Set(new JinjaText(key), value); }
    public void Set(object? key, object? value)
    {
        if (_at.TryGetValue(Key(key), out int i)) { Items[i] = new(Items[i].Key, value); return; }
        _at[Key(key)] = Items.Count; Items.Add(new(key ?? typeof(void), value));
    }
}

/// <summary>What <c>namespace()</c> makes: the one thing whose attributes a template can set.</summary>
internal sealed class JinjaNamespace { public readonly Dictionary<string, object?> Values = new(StringComparer.Ordinal); }

/// <summary>Arguments of a call.</summary>
internal sealed class JinjaArgs(JinjaFrame frame, List<object?> given, Dictionary<string, object?>? named)
{
    public JinjaFrame Frame => frame; public List<object?> Given => given; public Dictionary<string, object?> Named => named ??= new(StringComparer.Ordinal);
    public bool Has(int i, string name) => i < given.Count || named?.ContainsKey(name) == true;
    public object? Get(int i, string name, object? without = null) => i < given.Count ? given[i] : named != null && named.TryGetValue(name, out var v) ? v : without;
    public string? Text(int i, string name) => Get(i, name) switch { null => null, JinjaText t => t.Value, _ => throw new JinjaException($"{name}: a text is expected") };
    public long Whole(int i, string name, long without) => Get(i, name) switch { null => without, long n => n, bool b => b ? 1 : 0, _ => throw new JinjaException($"{name}: a whole number is expected") };
    public bool Truth(int i, string name, bool without = false) => Has(i, name) ? JinjaValue.Truth(Get(i, name)) : without;
    public JinjaArgs From(int i) => new(frame, given.Skip(i).ToList(), named);
}

internal delegate object? JinjaFunction(JinjaArgs a);

/// <summary>Python's rules for values: null = None, bool, long, double, <see cref="JinjaText"/>, List = list, <see cref="JinjaTuple"/>, <see cref="JinjaMap"/> = dict.</summary>
internal static class JinjaValue
{
    public static bool Truth(object? v) => v switch { null or JinjaUndefined => false, bool b => b, long n => n != 0, double d => d != 0, JinjaText t => t.Value.Length > 0, List<object?> l => l.Count > 0, JinjaMap m => m.Count > 0, _ => true };
    public static bool Number(object? v, out double d) { d = v switch { bool b => b ? 1 : 0, long n => n, double x => x, _ => 0 }; return v is bool or long or double; }
    public static bool Same(object? a, object? b)
    {
        if (a is long x && b is long y) return x == y;
        if (Number(a, out double p) && Number(b, out double q)) return p == q;
        return (a, b) switch
        {
            (null, null) => true, (JinjaText s, JinjaText t) => s.Value == t.Value, (JinjaUndefined, JinjaUndefined) => true,
            (List<object?> l, List<object?> m) => l is JinjaTuple == m is JinjaTuple && l.Count == m.Count && l.Zip(m).All(z => Same(z.First, z.Second)),
            (JinjaMap l, JinjaMap m) => l.Count == m.Count && l.Items.All(i => m.TryGet(i.Key, out var v) && Same(i.Value, v)), _ => a != null && ReferenceEquals(a, b),
        };
    }
    public static int Compare(object? a, object? b)
    {
        if (a is long x && b is long y) return x.CompareTo(y);
        if (Number(a, out double p) && Number(b, out double q)) return p.CompareTo(q);
        if (a is JinjaText s && b is JinjaText t) return string.CompareOrdinal(s.Value, t.Value);
        if (a is List<object?> l && b is List<object?> m) { for (int i = 0; i < Math.Min(l.Count, m.Count); i++) if (!Same(l[i], m[i])) return Compare(l[i], m[i]); return l.Count.CompareTo(m.Count); }
        throw new JinjaException($"'{Name(a)}' and '{Name(b)}' have no order");
    }
    public static string Name(object? v) => v switch { null => "NoneType", bool => "bool", long => "int", double => "float", JinjaText => "str", JinjaTuple => "tuple", List<object?> => "list", JinjaMap => "dict", JinjaUndefined => "Undefined", _ => "object" };

    public static List<object?> Items(object? v) => v switch
    {
        List<object?> l => l, JinjaMap m => m.Items.Select(i => (object?)i.Key).ToList(), JinjaText t => Enumerable.Range(0, t.Count).Select(i => (object?)t.At(i)).ToList(), JinjaUndefined => new(),
        _ => throw new JinjaException($"'{Name(v)}' object is not iterable"),
    };
    public static bool Contains(object? all, object? one) => all switch
    {
        JinjaText t => one is JinjaText o ? t.Value.Contains(o.Value, StringComparison.Ordinal) : throw new JinjaException($"'in <string>' requires string as left operand, not {Name(one)}"),
        JinjaMap m => m.TryGet(one, out _), List<object?> l => l.Any(x => Same(x, one)), JinjaUndefined => false, _ => throw new JinjaException($"argument of type '{Name(all)}' is not iterable"),
    };

    /// <summary>Python's <c>str</c>.</summary>
    public static JinjaText Text(object? v)
    {
        switch (v)
        {
            case JinjaText t: return t;
            case JinjaUndefined: return JinjaText.Empty;
            case null: return new("None"); case bool b: return new(b ? "True" : "False"); case long n: return new(n.ToString(CultureInfo.InvariantCulture)); case double d: return new(Float(d));
        }
        var o = new JinjaOut(); Repr(v, o, 0); return o.Text();
    }
    private static void Repr(object? v, JinjaOut o, int depth)
    {
        if (depth > 100) throw new JinjaException("a value nested too deeply");
        switch (v)
        {
            case JinjaText t:
                char quote = t.Value.Contains('\'') && !t.Value.Contains('"') ? '"' : '\''; o.Add(quote.ToString());
                for (int i = 0; i < t.Value.Length; i++)
                {
                    char c = t.Value[i];
                    o.Add(c == quote || c == '\\' ? "\\" + c : c switch { '\n' => "\\n", '\r' => "\\r", '\t' => "\\t", < ' ' or '\u007f' => $"\\x{(int)c:x2}", _ => c.ToString() }, t.Given?[i] == '1');
                }
                o.Add(quote.ToString()); break;
            case JinjaMap m:
                o.Add("{"); for (int i = 0; i < m.Count; i++) { if (i > 0) o.Add(", "); Repr(m.Items[i].Key is Type ? null : m.Items[i].Key, o, depth + 1); o.Add(": "); Repr(m.Items[i].Value, o, depth + 1); }
                o.Add("}"); break;
            case List<object?> l:
                o.Add(l is JinjaTuple ? "(" : "["); for (int i = 0; i < l.Count; i++) { if (i > 0) o.Add(", "); Repr(l[i], o, depth + 1); }
                o.Add(l is JinjaTuple ? l.Count == 1 ? ",)" : ")" : "]"); break;
            case JinjaUndefined: o.Add("Undefined"); break;
            case null or bool or long or double: o.Add(Text(v)); break;
            default: o.Add($"<{v.GetType().Name}>"); break;
        }
    }
    /// <summary>Python's <c>repr</c> of a float: the shortest digits that give it back, with an exponent from 1e16 and below 1e-4.</summary>
    public static string Float(double d)
    {
        if (double.IsNaN(d)) return "nan"; if (double.IsInfinity(d)) return d > 0 ? "inf" : "-inf"; if (d == 0) return double.IsNegative(d) ? "-0.0" : "0.0";
        string shortest = Math.Abs(d).ToString("R", CultureInfo.InvariantCulture); string digits; int exponent;
        int e = shortest.IndexOf('E'); string mantissa = e < 0 ? shortest : shortest[..e]; int point = mantissa.IndexOf('.'); digits = mantissa.Replace(".", ""); exponent = (point < 0 ? mantissa.Length : point) - 1 + (e < 0 ? 0 : int.Parse(shortest[(e + 1)..], NumberStyles.AllowLeadingSign, CultureInfo.InvariantCulture));
        int zeros = digits.Length - digits.TrimStart('0').Length; digits = digits[zeros..].TrimEnd('0'); exponent -= zeros; if (digits.Length == 0) digits = "0"; string sign = d < 0 ? "-" : "";
        if (exponent is < -4 or >= 16) return $"{sign}{digits[0]}{(digits.Length > 1 ? "." + digits[1..] : "")}e{(exponent < 0 ? '-' : '+')}{Math.Abs(exponent):00}";
        if (exponent < 0) return sign + "0." + new string('0', -exponent - 1) + digits;
        return digits.Length <= exponent + 1 ? sign + digits.PadRight(exponent + 1, '0') + ".0" : sign + digits[..(exponent + 1)] + "." + digits[(exponent + 1)..];
    }

    /// <summary>Python's <c>json.dumps(ensure_ascii=False)</c>.</summary>
    public static void Json(object? v, JinjaOut o, string? indent, string between, string colon, bool sorted, bool ascii, int depth = 0)
    {
        if (depth > 100) throw new JinjaException("a value nested too deeply");
        void Line(int d) { if (indent != null) { o.Add("\n"); for (int i = 0; i < d; i++) o.Add(indent); } }
        switch (v)
        {
            case null: o.Add("null"); break; case bool b: o.Add(b ? "true" : "false"); break;
            case double d: o.Add(double.IsNaN(d) ? "NaN" : double.IsInfinity(d) ? d > 0 ? "Infinity" : "-Infinity" : Float(d)); break;
            case long: o.Add(Text(v)); break;
            case JinjaText t:
                o.Add("\"");
                for (int i = 0; i < t.Value.Length; i++)
                    o.Add(t.Value[i] switch { '"' => "\\\"", '\\' => "\\\\", '\n' => "\\n", '\r' => "\\r", '\t' => "\\t", '\b' => "\\b", '\f' => "\\f", < ' ' => $"\\u{(int)t.Value[i]:x4}", > '~' when ascii => $"\\u{(int)t.Value[i]:x4}", var c => c.ToString() }, t.Given?[i] == '1');
                o.Add("\""); break;
            case JinjaMap m:
                if (m.Count == 0) { o.Add("{}"); break; }
                o.Add("{"); var items = sorted ? m.Items.OrderBy(i => Text(i.Key).Value, StringComparer.Ordinal).ToList() : m.Items;
                for (int i = 0; i < items.Count; i++)
                {
                    if (i > 0) o.Add(between); Line(depth + 1);
                    object? key = items[i].Key; Json(key is JinjaText ? key : new JinjaText(key switch { null => "null", bool b => b ? "true" : "false", _ => Text(key).Value }), o, null, between, colon, false, ascii, depth + 1); o.Add(colon);
                    Json(items[i].Value, o, indent, between, colon, sorted, ascii, depth + 1);
                }
                Line(depth); o.Add("}"); break;
            case List<object?> l:
                if (l.Count == 0) { o.Add("[]"); break; }
                o.Add("["); for (int i = 0; i < l.Count; i++) { if (i > 0) o.Add(between); Line(depth + 1); Json(l[i], o, indent, between, colon, sorted, ascii, depth + 1); }
                Line(depth); o.Add("]"); break;
            default: throw new JinjaException($"Object of type {Name(v)} is not JSON serializable");
        }
    }

    /// <summary>A JSON value that came with a conversation (its texts are given).</summary>
    public static object? OfJson(System.Text.Json.JsonElement e) => e.ValueKind switch
    {
        System.Text.Json.JsonValueKind.True => true, System.Text.Json.JsonValueKind.False => false, System.Text.Json.JsonValueKind.String => JinjaText.Of(e.GetString()!, true),
        System.Text.Json.JsonValueKind.Number => e.TryGetInt64(out long n) && !e.GetRawText().AsSpan().ContainsAny('.', 'e', 'E') ? (object)n : e.GetDouble(),
        System.Text.Json.JsonValueKind.Array => e.EnumerateArray().Select(OfJson).ToList(), System.Text.Json.JsonValueKind.Object => MapOf(e), _ => null,
    };
    private static JinjaMap MapOf(System.Text.Json.JsonElement e) { var m = new JinjaMap(); foreach (var p in e.EnumerateObject()) m.Set(JinjaText.Of(p.Name, true), OfJson(p.Value)); return m; }
}
