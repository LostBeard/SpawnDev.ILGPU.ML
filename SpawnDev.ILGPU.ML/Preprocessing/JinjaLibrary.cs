using System.Globalization;
using System.Text;

namespace SpawnDev.ILGPU.ML.Preprocessing;

/// <summary>Jinja's functions, filters and tests, and the methods of Python's str, dict and list that templates use. What would change a value (append, pop, update, ...) is refused, as in the sandbox of transformers.</summary>
internal static class JinjaLibrary
{
    private static JinjaText Txt(object? v, string what) => v switch { JinjaText t => t, JinjaUndefined u => throw u.Fault(), _ => throw new JinjaException($"{what}: a text is expected, not '{JinjaValue.Name(v)}'") };
    private static JinjaFunction F(JinjaFunction f) => f;

    public static readonly Dictionary<string, JinjaFunction> Globals = new(StringComparer.Ordinal)
    {
        ["range"] = a =>
        {
            long from = a.Given.Count > 1 ? a.Whole(0, "start", 0) : 0, to = a.Given.Count > 1 ? a.Whole(1, "stop", 0) : a.Whole(0, "stop", 0), step = a.Whole(2, "step", 1); if (step == 0) throw new JinjaException("range() arg 3 must not be zero");
            if (Math.Abs((double)to - from) / Math.Abs((double)step) > 100_000) throw new JinjaException("range too big"); var l = new List<object?>(); for (long i = from; step > 0 ? i < to : i > to; i += step) l.Add(i); a.Frame.Run.Pay(l.Count); return l;
        },
        ["namespace"] = a => { var n = new JinjaNamespace(); if (a.Get(0, "") is JinjaMap m) foreach (var (k, v) in m.Items) n.Values[JinjaValue.Text(k).Value] = v; foreach (var (k, v) in a.Named) n.Values[k] = v; return n; },
        ["dict"] = a => { var m = new JinjaMap(); if (a.Get(0, "") is JinjaMap o) foreach (var (k, v) in o.Items) m.Set(k, v); foreach (var (k, v) in a.Named) m[k] = v; return m; },
        ["raise_exception"] = a => throw new JinjaException(JinjaValue.Text(a.Get(0, "message")).Value, raised: true),
        ["strftime_now"] = a => new JinjaText(Time(a.Frame.Run.Now, a.Text(0, "format") ?? "")),
        ["joiner"] = a => { bool any = false; object? by = a.Get(0, "sep") ?? new JinjaText(", "); return F(_ => { if (any) return by; any = true; return JinjaText.Empty; }); },
        ["cycler"] = a => { int at = 0; var items = a.Given; if (items.Count == 0) throw new JinjaException("at least one item has to be provided"); var n = new JinjaNamespace(); n.Values["next"] = F(_ => { var v = items[at]; at = (at + 1) % items.Count; n.Values["current"] = items[at]; return v; }); n.Values["reset"] = F(_ => { at = 0; n.Values["current"] = items[0]; return null; }); n.Values["current"] = items[0]; return n; },
    };

    private static readonly string[] Days = { "Sunday", "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday" }, Months = { "January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December" };
    private static string Time(DateTime t, string form)
    {
        var b = new StringBuilder();
        for (int i = 0; i < form.Length; i++)
        {
            if (form[i] != '%' || i + 1 >= form.Length) { b.Append(form[i]); continue; }
            bool plain = form[++i] is '-' or '#' && i + 1 < form.Length; if (plain) i++; string N(int v, int digits) => v.ToString(plain ? "0" : new string('0', digits), CultureInfo.InvariantCulture);
            b.Append(form[i] switch
            {
                'Y' => N(t.Year, 4), 'y' => N(t.Year % 100, 2), 'm' => N(t.Month, 2), 'd' => N(t.Day, 2), 'e' => t.Day.ToString(CultureInfo.InvariantCulture).PadLeft(2), 'H' => N(t.Hour, 2), 'I' => N((t.Hour + 11) % 12 + 1, 2), 'M' => N(t.Minute, 2), 'S' => N(t.Second, 2),
                'f' => N(t.Millisecond * 1000, 6), 'j' => N(t.DayOfYear, 3), 'p' => t.Hour < 12 ? "AM" : "PM", 'A' => Days[(int)t.DayOfWeek], 'a' => Days[(int)t.DayOfWeek][..3], 'B' => Months[t.Month - 1], 'b' or 'h' => Months[t.Month - 1][..3], 'w' => ((int)t.DayOfWeek).ToString(CultureInfo.InvariantCulture),
                'F' => Time(t, "%Y-%m-%d"), 'T' or 'X' => Time(t, "%H:%M:%S"), 'R' => Time(t, "%H:%M"), 'D' or 'x' => Time(t, "%m/%d/%y"), 'c' => Time(t, "%a %b %e %H:%M:%S %Y"), 'n' => "\n", 't' => "\t", 'z' or 'Z' => "", '%' => "%", var c => "%" + c,
            });
        }
        return b.ToString();
    }

    // ---- methods ----

    /// <summary>The method of a value, or null when it has none of that name.</summary>
    public static JinjaFunction? Method(object? v, string name) => v switch
    {
        JinjaText t => OfText(t, name), JinjaMap m => OfMap(m, name),
        List<object?> l => name switch
        {
            "index" => a => l.FindIndex(x => JinjaValue.Same(x, a.Get(0, ""))) is >= 0 and var i ? (long)i : throw new JinjaException("the value is not in the list"), "count" => a => (long)l.Count(x => JinjaValue.Same(x, a.Get(0, ""))), "copy" => _ => l.ToList(),
            "append" or "extend" or "insert" or "pop" or "remove" or "reverse" or "sort" or "clear" => _ => throw new JinjaException($"access to '{name}' of a list is unsafe: it changes the list"), _ => null,
        },
        _ => null,
    };

    private static JinjaFunction? OfMap(JinjaMap m, string name) => name switch
    {
        "items" => _ => Pairs(m), "keys" => _ => m.Items.Select(i => (object?)i.Key).ToList(), "values" => _ => m.Items.Select(i => i.Value).ToList(), "get" => a => m.TryGet(a.Get(0, "key"), out var v) ? v : a.Get(1, "default"),
        "copy" => _ => { var c = new JinjaMap(); foreach (var (k, v) in m.Items) c.Set(k, v); return c; },
        "pop" or "popitem" or "update" or "setdefault" or "clear" => _ => throw new JinjaException($"access to '{name}' of a dict is unsafe: it changes the dict"), _ => null,
    };
    private static List<object?> Pairs(JinjaMap m) => m.Items.Select(i => (object?)new JinjaTuple(new[] { i.Key, i.Value })).ToList();

    private static bool Any(object? what, Func<string, bool> holds) => what is JinjaTuple all ? all.Any(x => holds(Txt(x, "startswith").Value)) : holds(Txt(what, "startswith").Value);
    private static bool All(string s, Func<char, bool> holds) => s.Length > 0 && s.All(holds);
    private static JinjaFunction? OfText(JinjaText t, string name)
    {
        string s = t.Value;
        switch (name)
        {
            case "strip": return a => t.Strip(a.Text(0, "chars")); case "lstrip": return a => t.Strip(a.Text(0, "chars"), right: false); case "rstrip": return a => t.Strip(a.Text(0, "chars"), left: false);
            case "split": return a => t.Split(a.Text(0, "sep"), a.Whole(1, "maxsplit", -1), false); case "rsplit": return a => t.Split(a.Text(0, "sep"), a.Whole(1, "maxsplit", -1), true); case "splitlines": return _ => t.Lines();
            case "partition": return a => { string by = a.Text(0, "sep")!; int i = s.IndexOf(by, StringComparison.Ordinal); return i < 0 ? new JinjaTuple(new object?[] { t, JinjaText.Empty, JinjaText.Empty }) : new JinjaTuple(new object?[] { t.Part(0, i), t.Part(i, by.Length), t.Part(i + by.Length, s.Length - i - by.Length) }); };
            case "rpartition": return a => { string by = a.Text(0, "sep")!; int i = s.LastIndexOf(by, StringComparison.Ordinal); return i < 0 ? new JinjaTuple(new object?[] { JinjaText.Empty, JinjaText.Empty, t }) : new JinjaTuple(new object?[] { t.Part(0, i), t.Part(i, by.Length), t.Part(i + by.Length, s.Length - i - by.Length) }); };
            case "replace": return a => t.Replace(a.Text(0, "old")!, Txt(a.Get(1, "new"), "replace"), a.Whole(2, "count", -1));
            case "startswith": return a => Any(a.Get(0, "prefix"), p => s.StartsWith(p, StringComparison.Ordinal)); case "endswith": return a => Any(a.Get(0, "suffix"), p => s.EndsWith(p, StringComparison.Ordinal));
            case "removeprefix": return a => a.Text(0, "prefix") is { } p && s.StartsWith(p, StringComparison.Ordinal) ? t.Part(p.Length, s.Length - p.Length) : t; case "removesuffix": return a => a.Text(0, "suffix") is { Length: > 0 } p && s.EndsWith(p, StringComparison.Ordinal) ? t.Part(0, s.Length - p.Length) : t;
            case "upper": return _ => t.Same(s.ToUpperInvariant()); case "lower" or "casefold": return _ => t.Same(s.ToLowerInvariant()); case "capitalize": return _ => t.Capitalized(); case "title": return _ => t.Same(Title(s, char.IsLetter));
            case "find": return a => Place(s, s.IndexOf(a.Text(0, "sub")!, StringComparison.Ordinal)); case "rfind": return a => Place(s, s.LastIndexOf(a.Text(0, "sub")!, StringComparison.Ordinal));
            case "index": return a => s.IndexOf(a.Text(0, "sub")!, StringComparison.Ordinal) is >= 0 and var i ? Place(s, i) : throw new JinjaException("substring not found");
            case "count": return a => { string of = a.Text(0, "sub")!; long n = 0; if (of.Length == 0) return t.Count + 1L; for (int i = s.IndexOf(of, StringComparison.Ordinal); i >= 0; i = s.IndexOf(of, i + of.Length, StringComparison.Ordinal)) n++; return n; };
            case "join": return a => Join(t, JinjaValue.Items(a.Get(0, "iterable")), text: true);
            case "format": return a => Braces(t, a);
            case "isdigit" or "isnumeric" or "isdecimal": return _ => All(s, char.IsDigit); case "isalpha": return _ => All(s, char.IsLetter); case "isalnum": return _ => All(s, char.IsLetterOrDigit); case "isspace": return _ => All(s, JinjaText.Blank);
            case "isupper": return _ => s.Any(char.IsLetter) && s == s.ToUpperInvariant(); case "islower": return _ => s.Any(char.IsLetter) && s == s.ToLowerInvariant();
            case "zfill": return a => t.Same(s.StartsWith('-') || s.StartsWith('+') ? s[..1] + s[1..].PadLeft((int)Math.Min(1000, a.Whole(0, "width", 0)) - 1, '0') : s.PadLeft((int)Math.Min(1000, a.Whole(0, "width", 0)), '0'));
            case "ljust": return a => t.Same(s.PadRight((int)Math.Min(1000, a.Whole(0, "width", 0)), a.Text(1, "fillchar") is { Length: 1 } c ? c[0] : ' ')); case "rjust": return a => t.Same(s.PadLeft((int)Math.Min(1000, a.Whole(0, "width", 0)), a.Text(1, "fillchar") is { Length: 1 } c ? c[0] : ' '));
            default: return null;
        }
    }
    private static object? Place(string s, int at) { if (at <= 0) return (long)at; int n = at; for (int i = 0; i + 1 < at; i++) if (char.IsSurrogatePair(s, i)) { n--; i++; } return (long)n; }
    private static string Title(string s, Func<char, bool> inside) { var b = new StringBuilder(s.Length); bool word = false; foreach (char c in s) { b.Append(word ? char.ToLowerInvariant(c) : char.ToUpperInvariant(c)); word = inside(c); } return b.ToString(); }
    private static JinjaText Join(JinjaText by, List<object?> items, bool text)
    {
        var o = new JinjaOut(); for (int i = 0; i < items.Count; i++) { if (i > 0) o.Add(by); o.Add(text ? Txt(items[i], "join") : JinjaValue.Text(items[i])); if (o.Length > 1 << 26) throw new JinjaException("a value too large"); }
        return o.Text();
    }

    /// <summary>Python's <c>text % values</c>: %s %r %d %i %f %x %%, with widths and digits.</summary>
    public static JinjaText Percent(JinjaText form, object? values)
    {
        var o = new JinjaOut(); string s = form.Value; int next = 0; int plain = 0; object? One() => values is JinjaTuple t ? next < t.Count ? t[next++] : throw new JinjaException("not enough arguments for format string") : next++ == 0 ? values : throw new JinjaException("not enough arguments for format string");
        for (int i = 0; i < s.Length; i++)
        {
            if (s[i] != '%') continue;
            o.Add(form.Part(plain, i - plain)); if (++i >= s.Length) throw new JinjaException("incomplete format"); if (s[i] == '%') { o.Add("%"); plain = i + 1; continue; }
            object? v = null; bool named = false; if (s[i] == '(') { int e = s.IndexOf(')', i); if (e < 0) throw new JinjaException("incomplete format key"); v = JinjaTemplate.Item(values, new JinjaText(s[(i + 1)..e])); named = true; i = e + 1; }
            int f = i; while (i < s.Length && (s[i] is '-' or '+' or ' ' or '0' or '#' or '.' || char.IsAsciiDigit(s[i]))) i++; if (i >= s.Length) throw new JinjaException("incomplete format");
            if (!named) v = One(); o.Add(Formed(v, s[f..i], s[i])); plain = i + 1;
        }
        if (values is JinjaTuple all && next < all.Count && next > 0) throw new JinjaException("not all arguments converted during string formatting");
        o.Add(form.Part(plain, s.Length - plain)); return o.Text();
    }
    private static JinjaText Formed(object? v, string how, char kind)
    {
        bool left = how.Contains('-'), plus = how.Contains('+'); string rest = how.TrimStart('-', '+', ' ', '#'); bool zeros = rest.StartsWith('0'); int point = rest.IndexOf('.'), width = int.TryParse(point < 0 ? rest : rest[..point], out int w) ? w : 0, digits = point < 0 ? -1 : int.TryParse(rest[(point + 1)..], out int d) ? d : 0;
        if (width > 1000 || digits > 100) throw new JinjaException("a format too wide");
        JinjaText t;
        if (kind is 's' or 'r') { t = kind == 's' ? JinjaValue.Text(v) : JinjaValue.Text(new List<object?> { v }) is var l ? l.Part(1, l.Value.Length - 2) : JinjaText.Empty; if (digits >= 0 && digits < t.Value.Length) t = t.Part(0, digits); }
        else
        {
            if (!JinjaValue.Number(v, out double x)) throw new JinjaException($"%{kind} format: a number is required, not '{JinjaValue.Name(v)}'");
            string n = kind switch { 'd' or 'i' or 'u' => v is long i ? i.ToString(CultureInfo.InvariantCulture) : Math.Truncate(x).ToString("F0", CultureInfo.InvariantCulture), 'x' => ((long)x).ToString("x", CultureInfo.InvariantCulture), 'X' => ((long)x).ToString("X", CultureInfo.InvariantCulture),
                'f' or 'F' => x.ToString("F" + (digits < 0 ? 6 : digits), CultureInfo.InvariantCulture), 'e' => Exponent(x, digits < 0 ? 6 : digits), 'g' => JinjaValue.Float(x) is var g && g.EndsWith(".0", StringComparison.Ordinal) ? g[..^2] : g, _ => throw new JinjaException($"unsupported format character '{kind}'") };
            if (plus && x >= 0) n = "+" + n; if (zeros && !left && n.Length < width) n = n[0] is '-' or '+' ? n[0] + n[1..].PadLeft(width - 1, '0') : n.PadLeft(width, '0'); t = new(n);
        }
        if (t.Value.Length >= width) return t; var o = new JinjaOut(); if (!left) o.Add(new string(' ', width - t.Value.Length)); o.Add(t); if (left) o.Add(new string(' ', width - t.Value.Length)); return o.Text();
    }
    private static string Exponent(double x, int digits) { string s = x.ToString("e" + digits, CultureInfo.InvariantCulture); int e = s.IndexOf('e'); return s[..(e + 2)] + int.Parse(s[(e + 2)..], CultureInfo.InvariantCulture).ToString("00", CultureInfo.InvariantCulture); }
    // Python's str.format, as far as templates use it: {} {0} {name} {:05d} {:.2f}
    private static JinjaText Braces(JinjaText form, JinjaArgs a)
    {
        var o = new JinjaOut(); string s = form.Value; int plain = 0, next = 0;
        for (int i = 0; i < s.Length; i++)
        {
            if (s[i] is not ('{' or '}')) continue;
            o.Add(form.Part(plain, i - plain)); if (i + 1 < s.Length && s[i + 1] == s[i]) { o.Add(s[i].ToString()); plain = ++i + 1; continue; }
            int e = s[i] == '{' ? s.IndexOf('}', i) : -1; if (e < 0) throw new JinjaException("format: a brace without its other half"); string what = s[(i + 1)..e], how = ""; int colon = what.IndexOf(':'); if (colon >= 0) { how = what[(colon + 1)..]; what = what[..colon]; }
            object? v = what.Length == 0 ? a.Get(next++, "\0", new JinjaUndefined("format: too few values")) : int.TryParse(what, out int n) ? a.Get(n, "\0", new JinjaUndefined("format: too few values")) : a.Named.TryGetValue(what, out var x) ? x : new JinjaUndefined($"format: no value for {what}");
            if (v is JinjaUndefined u) throw u.Fault(); char kind = how.Length > 0 && char.IsLetter(how[^1]) ? how[^1] : '\0'; string wide = kind == '\0' ? how : how[..^1]; bool left = wide.StartsWith('<') || v is JinjaText && !wide.StartsWith('>'); wide = wide.TrimStart('<', '>'); if (wide.Contains('^') || wide.Contains(',')) throw new JinjaException($"format: '{how}' is not built");
            o.Add(Formed(v, (left ? "-" : "") + wide, kind == '\0' ? v is long && wide.Length > 0 ? 'd' : 's' : kind)); i = e; plain = e + 1;
        }
        o.Add(form.Part(plain, s.Length - plain)); return o.Text();
    }

    // ---- tests ----

    public static bool Test(string name, object? v, JinjaArgs a)
    {
        object? b = a.Get(0, "other");
        switch (name)
        {
            case "defined": return v is not JinjaUndefined; case "undefined": return v is JinjaUndefined; case "none": return v is null; case "boolean": return v is bool; case "true": return v is true; case "false": return v is false;
            case "string": return v is JinjaText; case "number": return v is long or double or bool; case "integer": return v is long; case "float": return v is double; case "mapping": return v is JinjaMap; case "callable": return v is JinjaFunction;
            case "sequence" or "iterable": return v is JinjaText or List<object?> or JinjaMap or JinjaUndefined;
            case "equalto" or "eq" or "==": return JinjaValue.Same(v, b); case "ne" or "!=": return !JinjaValue.Same(v, b); case "sameas": return v is null ? b is null : v is bool x ? b is bool y && x == y : ReferenceEquals(v, b) || v is long && JinjaValue.Same(v, b);
            case "in": return JinjaValue.Contains(b, v); case "upper": return JinjaValue.Text(v).Value is var u && u.Any(char.IsLetter) && u == u.ToUpperInvariant(); case "lower": return JinjaValue.Text(v).Value is var l && l.Any(char.IsLetter) && l == l.ToLowerInvariant();
        }
        if (v is JinjaUndefined missing) throw missing.Fault();
        switch (name)
        {
            case "gt" or "greaterthan" or ">": return JinjaValue.Compare(v, b) > 0; case "ge" or ">=": return JinjaValue.Compare(v, b) >= 0; case "lt" or "lessthan" or "<": return JinjaValue.Compare(v, b) < 0; case "le" or "<=": return JinjaValue.Compare(v, b) <= 0;
            case "odd": return Whole(v) % 2 != 0; case "even": return Whole(v) % 2 == 0; case "divisibleby": return Whole(b) is not 0 and var by ? Whole(v) % by == 0 : throw new JinjaException("division by zero");
        }
        throw new JinjaException($"no test named '{name}'");
    }
    // Python's round: of the exact value, and to the even neighbour only where that lies in the middle (2.45 is a little more than it looks). Math.Round multiplies first, which makes a middle of it.
    private static double Round(double d, int digits, double by) => digits > 0 && Math.ScaleB(d, digits + 1) is var s && s != Math.Floor(s) ? double.Parse(d.ToString("F" + digits, CultureInfo.InvariantCulture), CultureInfo.InvariantCulture) : Math.Round(d * by, MidpointRounding.ToEven) / by;

    private static long Whole(object? v) => v switch { long n => n, bool b => b ? 1 : 0, double d when d == Math.Floor(d) && Math.Abs(d) < 1e15 => (long)d, _ => throw new JinjaException($"a whole number is expected, not '{JinjaValue.Name(v)}'") };

    // ---- filters ----

    private static object? Of(object? v, JinjaArgs a, int at = 0) => a.Get(at, "attribute") switch { null => v, long i => JinjaTemplate.Item(v, i), var p => JinjaTemplate.AtPath(v, JinjaValue.Text(p).Value) };
    private static object? Folded(object? v) => v is JinjaText t ? t.Same(t.Value.ToLowerInvariant()) : v;
    private static List<object?> Sorted(IEnumerable<object?> items, Func<object?, object?> key, bool backwards)
    {
        var all = items.Select((v, i) => (v, i, k: key(v))).ToList(); all.Sort((x, y) => JinjaValue.Compare(x.k, y.k) is var c && c != 0 ? backwards ? -c : c : x.i.CompareTo(y.i)); return all.Select(x => x.v).ToList();
    }
    private static bool Chosen(object? v, JinjaArgs a, bool attribute)
    {
        if (attribute) v = JinjaTemplate.AtPath(v, a.Text(0, "attribute") ?? throw new JinjaException("selectattr: a name is missing")); int t = attribute ? 1 : 0;
        return a.Given.Count > t ? Test(a.Text(t, "test")!, v, a.From(t + 1)) : JinjaValue.Truth(v);
    }

    public static object? Filter(string name, object? v, JinjaArgs a)
    {
        var run = a.Frame.Run; if (v is JinjaText paid) run.Pay(paid.Value.Length / 16); else if (v is List<object?> l0) run.Pay(l0.Count);
        switch (name)
        {
            case "default" or "d": return v is JinjaUndefined || a.Truth(1, "boolean") && !JinjaValue.Truth(v) ? a.Get(0, "default_value", JinjaText.Empty) : v;
            case "tojson":
            {
                if (v is JinjaUndefined) throw new JinjaException("Object of type Undefined is not JSON serializable");
                string? indent = a.Get(1, "indent") switch { null => null, long n => new string(' ', (int)Math.Clamp(n, 0, 64)), JinjaText t => t.Value, _ => throw new JinjaException("tojson: indent") };
                var marks = a.Get(2, "separators") as List<object?>; string between = marks is { Count: 2 } ? JinjaValue.Text(marks[0]).Value : indent != null ? "," : ", ", colon = marks is { Count: 2 } ? JinjaValue.Text(marks[1]).Value : ": ";
                var o = new JinjaOut(); JinjaValue.Json(v, o, indent, between, colon, a.Truth(3, "sort_keys"), a.Truth(0, "ensure_ascii")); run.Pay(o.Length / 16); return o.Text();
            }
            case "string" or "safe": return JinjaValue.Text(v);
            case "length" or "count": return v switch { JinjaText t => (long)t.Count, List<object?> l => (long)l.Count, JinjaMap m => (long)m.Count, JinjaUndefined => 0L, _ => throw new JinjaException($"object of type '{JinjaValue.Name(v)}' has no len()") };
            case "trim": return JinjaValue.Text(v).Strip(a.Text(0, "chars")); case "upper": return JinjaValue.Text(v) is var up ? up.Same(up.Value.ToUpperInvariant()) : null; case "lower": return JinjaValue.Text(v) is var low ? low.Same(low.Value.ToLowerInvariant()) : null;
            case "capitalize": return JinjaValue.Text(v).Capitalized(); case "title": return JinjaValue.Text(v) is var ti ? ti.Same(Title(ti.Value, c => !(JinjaText.Blank(c) || c is '-' or '(' or '{' or '[' or '<'))) : null;
            case "replace": return JinjaValue.Text(v).Replace(JinjaValue.Text(a.Get(0, "old")).Value, JinjaValue.Text(a.Get(1, "new")), a.Whole(2, "count", -1));
            case "join": { var items = JinjaValue.Items(v); if (a.Has(1, "attribute")) items = items.Select(x => Of(x, a, 1)).ToList(); return Join(a.Get(0, "d") is { } by ? JinjaValue.Text(by) : JinjaText.Empty, items, text: false); }
            case "list": return v is List<object?> same ? same.ToList() : JinjaValue.Items(v);
            case "items": return v switch { JinjaMap m => Pairs(m), JinjaUndefined => new List<object?>(), _ => throw new JinjaException("Can only get item pairs from a mapping.") };
            case "first": return JinjaValue.Items(v) is { Count: > 0 } f ? f[0] : new JinjaUndefined("No first item, sequence was empty."); case "last": return JinjaValue.Items(v) is { Count: > 0 } z ? z[^1] : new JinjaUndefined("No last item, sequence was empty.");
            case "reverse": { var items = JinjaValue.Items(v).ToList(); items.Reverse(); if (v is not JinjaText) return items; return Join(JinjaText.Empty, items, true); }
            case "map":
            {
                var items = JinjaValue.Items(v); run.Pay(items.Count);
                if (a.Given.Count == 0) return items.Select(x => Of(x, a, 9) is var y && y is JinjaUndefined && a.Named.TryGetValue("default", out var other) ? other : y).ToList();
                string by = a.Text(0, "name")!; var rest = a.From(1); return items.Select(x => Filter(by, x, rest)).ToList();
            }
            case "select": return JinjaValue.Items(v).Where(x => Chosen(x, a, false)).ToList(); case "reject": return JinjaValue.Items(v).Where(x => !Chosen(x, a, false)).ToList();
            case "selectattr": return JinjaValue.Items(v).Where(x => Chosen(x, a, true)).ToList(); case "rejectattr": return JinjaValue.Items(v).Where(x => !Chosen(x, a, true)).ToList();
            case "sort": { bool exact = a.Truth(1, "case_sensitive"); return Sorted(JinjaValue.Items(v), x => Of(x, a, 2) is var k && exact ? k : Folded(k), a.Truth(0, "reverse")); }
            case "dictsort":
            {
                if (v is not JinjaMap m) throw new JinjaException("dictsort: a mapping is expected"); bool exact = a.Truth(0, "case_sensitive"); int by = a.Text(1, "by") == "value" ? 1 : 0;
                return Sorted(Pairs(m), x => ((JinjaTuple)x!)[by] is var k && exact ? k : Folded(k), a.Truth(2, "reverse"));
            }
            case "unique": { bool exact = a.Truth(0, "case_sensitive"); var seen = new JinjaMap(); var some = new List<object?>(); foreach (var x in JinjaValue.Items(v)) { var k = Of(x, a, 1); if (!exact) k = Folded(k); if (seen.TryGet(k, out _)) continue; seen.Set(k, null); some.Add(x); } return some; }
            case "groupby":
            {
                bool exact = a.Truth(2, "case_sensitive"); object? Key(object? x) => Of(x, a) is var k && k is JinjaUndefined && a.Has(1, "default") ? a.Get(1, "default") : exact ? k : Folded(k); var groups = new List<object?>(); object? last = null; List<object?>? now = null;
                foreach (var x in Sorted(JinjaValue.Items(v), Key, false)) { var k = Key(x); if (now == null || !JinjaValue.Same(k, last)) { groups.Add(new JinjaGroup(Of(x, a) is var g && g is JinjaUndefined ? k : g, now = new())); last = k; } now.Add(x); }
                return groups;
            }
            case "min" or "max": { var items = Sorted(JinjaValue.Items(v), x => Of(x, a, 1) is var k && a.Truth(0, "case_sensitive") ? k : Folded(k), false); return items.Count == 0 ? new JinjaUndefined("No aggregated item, sequence was empty.") : name == "min" ? items[0] : items[^1]; }
            case "sum":
            {
                object? total = a.Get(1, "start", 0L); foreach (var x in JinjaValue.Items(v)) { var one = Of(x, a); total = total is long p && one is long q ? (object)checked(p + q) : JinjaValue.Number(total, out double d) && JinjaValue.Number(one, out double e) ? d + e : throw new JinjaException("sum: numbers are expected"); }
                return total;
            }
            case "abs": return v switch { long n => (object)Math.Abs(n), double d => Math.Abs(d), bool b => b ? 1L : 0L, _ => throw new JinjaException("abs: a number is expected") };
            case "round":
            {
                int digits = (int)Math.Clamp(a.Whole(0, "precision", 0), -15, 15); string how = a.Text(1, "method") ?? "common"; if (!JinjaValue.Number(v, out double d)) throw new JinjaException("round: a number is expected"); if (how == "common" && v is long && digits >= 0) return v;
                double by = Math.Pow(10, digits), r = how switch { "common" => Round(d, digits, by), "ceil" => Math.Ceiling(d * by) / by, "floor" => Math.Floor(d * by) / by, _ => throw new JinjaException("method must be common, ceil or floor") }; return v is long && how == "common" ? (object)(long)r : r;
            }
            case "int":
                switch (v)
                {
                    case long or null when v is long: return v; case bool b: return b ? 1L : 0L; case double d when Math.Abs(d) < 9e18: return (long)d;
                    case JinjaText t when long.TryParse(t.Value.Trim().Replace("_", ""), NumberStyles.AllowLeadingSign, CultureInfo.InvariantCulture, out long n): return n;
                    case JinjaText t when double.TryParse(t.Value.Trim(), NumberStyles.Float, CultureInfo.InvariantCulture, out double d) && Math.Abs(d) < 9e18: return (long)d; default: return a.Get(0, "default", 0L);
                }
            case "float": return v is JinjaText s2 ? double.TryParse(s2.Value.Trim(), NumberStyles.Float, CultureInfo.InvariantCulture, out double fl) ? fl : a.Get(0, "default", 0.0) : JinjaValue.Number(v, out double fd) ? fd : a.Get(0, "default", 0.0);
            case "indent":
            {
                object? w = a.Get(0, "width", 4L); string by = w is JinjaText wt ? wt.Value : new string(' ', (int)Math.Clamp(w is long wn ? wn : 4, 0, 1000)); bool first = a.Truth(1, "first"), blank = a.Truth(2, "blank"); var lines = JinjaValue.Text(v).Lines(); if (lines.Count == 0) lines.Add(JinjaText.Empty); var o = new JinjaOut();
                if (JinjaValue.Text(v).Value is { Length: > 0 } all && all[^1] == '\n') lines.Add(JinjaText.Empty);        // jinja adds a line end before it splits
                for (int i = 0; i < lines.Count; i++) { var line = (JinjaText)lines[i]!; if (i > 0) o.Add("\n"); if (i == 0 ? first : blank || line.Value.Length > 0) o.Add(by); o.Add(line); }
                return o.Text();
            }
            case "escape" or "e" or "forceescape": { var t = JinjaValue.Text(v); return t.Replace("&", new("&amp;")).Replace("<", new("&lt;")).Replace(">", new("&gt;")).Replace("\"", new("&#34;")).Replace("'", new("&#39;")); }
            case "center": { var t = JinjaValue.Text(v); int room = (int)Math.Clamp(a.Whole(0, "width", 80), 0, 1000) - t.Count; if (room <= 0) return t; int left = room / 2 + (room & (t.Count + room) & 1); var o = new JinjaOut(); o.Add(new string(' ', left)); o.Add(t); o.Add(new string(' ', room - left)); return o.Text(); }
            case "truncate":
            {
                var t = JinjaValue.Text(v); int most = (int)Math.Clamp(a.Whole(0, "length", 255), 0, int.MaxValue / 2); string end = a.Text(2, "end") ?? "..."; if (most < end.Length) throw new JinjaException($"expected length >= {end.Length}, got {most}"); if (t.Count <= most + a.Whole(3, "leeway", 5)) return t;
                var o = new JinjaOut(); var start = t.Part(0, most - end.Length); if (!a.Truth(1, "killwords")) start = (JinjaText)start.Split(" ", 1, true)[0]!; o.Add(start); o.Add(end); return o.Text();
            }
            case "wordcount": return (long)JinjaValue.Text(v).Split(null, -1, false).Count;
            case "format": return Percent(JinjaValue.Text(v), a.Named.Count > 0 ? NamedMap(a.Named) : new JinjaTuple(a.Given));
            case "attr": return JinjaTemplate.Item(v, a.Get(0, "name"));
            case "batch":
            {
                int size = (int)Math.Clamp(a.Whole(0, "linecount", 1), 1, int.MaxValue); var groups = new List<object?>(); foreach (var x in JinjaValue.Items(v)) { if (groups.Count == 0 || ((List<object?>)groups[^1]!).Count == size) groups.Add(new List<object?>()); ((List<object?>)groups[^1]!).Add(x); }
                if (a.Get(1, "fill_with") is { } fill && groups.Count > 0) { var end = (List<object?>)groups[^1]!; run.Pay(size - end.Count); while (end.Count < size) end.Add(fill); } return groups;
            }
        }
        throw new JinjaException($"no filter named '{name}'");
    }
    private static JinjaMap NamedMap(Dictionary<string, object?> named) { var m = new JinjaMap(); foreach (var (k, v) in named) m[k] = v; return m; }
}
