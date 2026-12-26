using System.Globalization;
using System.Text;

namespace SpawnDev.ILGPU.ML.Preprocessing;

/// <summary>Names and their values: a loop's body, a macro and the like have one of their own, whose names end with it.</summary>
internal sealed class JinjaFrame(JinjaFrame? outer, JinjaRun run, JinjaOut into)
{
    public readonly Dictionary<string, object?> Names = new(StringComparer.Ordinal);
    public JinjaRun Run => run; public JinjaOut Into => into;
    public JinjaFrame Inner(JinjaOut? other = null) => new(this, run, other ?? into);
    public object? Find(string name)
    {
        for (var f = this; f != null; f = f.Outer) if (f.Names.TryGetValue(name, out var v)) return v;
        return new JinjaUndefined($"'{name}' is undefined");
    }
    private JinjaFrame? Outer => outer;
}

/// <summary>What a run may use: templates come with files of strangers, and none may hang a program or fill its memory.</summary>
internal sealed class JinjaRun(DateTime now, long most)
{
    private long _done; private int _level;
    public DateTime Now => now;
    public void Pay(long steps) { if ((_done += steps) > most) throw new JinjaException("the template takes too long"); }
    public void Enter(int levels) { if ((_level += levels) > 400) throw new JinjaException("the template is nested too deeply"); }
    public void Leave(int levels) => _level -= levels;
}

/// <summary>
/// The Jinja templates of chat models (a GGUF file's <c>tokenizer.chat_template</c>), as Hugging Face's transformers runs them: trim_blocks and lstrip_blocks, loop controls, <c>raise_exception</c>, <c>strftime_now</c>, a <c>tojson</c>
/// that leaves letters as they are. A template can read what it is given and write text, nothing else, and a run is limited in steps, in nesting and in what it writes. Not built: call blocks, inheritance, includes.
/// </summary>
internal sealed class JinjaTemplate
{
    private readonly Statement[] _body;
    private JinjaTemplate(Statement[] body) => _body = body;

    public static JinjaTemplate Parse(string source)
    {
        if (source.Length > 1 << 20) throw new JinjaException($"a template of {source.Length} characters");
        return new(new Parser(JinjaLexer.Read(source)).All());
    }

    public JinjaText Render(IEnumerable<KeyValuePair<string, object?>> names, DateTime? now = null, long mostSteps = 20_000_000)
    {
        try
        {
            var o = new JinjaOut(); var run = new JinjaRun(now ?? DateTime.Now, mostSteps); var all = new JinjaFrame(null, run, o); foreach (var (name, f) in JinjaLibrary.Globals) all.Names[name] = f; foreach (var (name, v) in names) all.Names[name] = v;
            Do(_body, all.Inner()); return o.Text();
        }
        catch (Exception e) when (e is OverflowException or FormatException or ArgumentException or InvalidCastException or KeyNotFoundException or DivideByZeroException) { throw new JinjaException(e.Message); }
    }

    private enum Next { Go, Break, Continue }
    private delegate object? Expression(JinjaFrame f);
    private delegate Next Statement(JinjaFrame f);
    private static Next Do(Statement[] body, JinjaFrame f) { foreach (var s in body) { f.Run.Pay(1); if (s(f) is var n && n != Next.Go) return n; } return Next.Go; }
    private static void Write(JinjaFrame f, JinjaText t) { f.Run.Pay(1 + t.Value.Length / 16); if (f.Into.Length + (long)t.Value.Length > 1 << 26) throw new JinjaException("the template writes too much"); f.Into.Add(t); }

    private sealed class Macro(string name, (string Name, Expression? Without)[] parameters, Statement[] body, int depth, JinjaFrame at)
    {
        public object? Call(JinjaArgs a)
        {
            var run = a.Frame.Run; run.Enter(depth + 1);
            var o = new JinjaOut(); var f = at.Inner(o);
            for (int i = 0; i < parameters.Length; i++) f.Names[parameters[i].Name] = a.Has(i, parameters[i].Name) ? a.Get(i, parameters[i].Name) : parameters[i].Without is { } e ? e(f) : new JinjaUndefined($"parameter '{parameters[i].Name}' was not provided");
            f.Names["varargs"] = new JinjaTuple(a.Given.Skip(parameters.Length)); var more = new JinjaMap(); foreach (var (n, v) in a.Named) if (!parameters.Any(p => p.Name == n)) more[n] = v; f.Names["kwargs"] = more;
            Do(body, f); run.Leave(depth + 1); return o.Text();
        }
        public object? Get(string what) => what == "name" ? new JinjaText(name) : new JinjaUndefined($"a macro has no {what}");
    }

    private sealed class Loop(List<object?> items, int depth, Func<List<object?>, object?>? again)
    {
        public int At; private object? _last; private bool _any;
        public object? Get(string what) => what switch
        {
            "index" => At + 1L, "index0" => (long)At, "revindex" => (long)(items.Count - At), "revindex0" => items.Count - At - 1L, "first" => At == 0, "last" => At == items.Count - 1, "length" => (long)items.Count,
            "depth" => (long)depth, "depth0" => depth - 1L, "previtem" => At > 0 ? items[At - 1] : new JinjaUndefined("there is no previous item"), "nextitem" => At + 1 < items.Count ? items[At + 1] : new JinjaUndefined("there is no next item"),
            "cycle" => (JinjaFunction)(a => a.Given.Count > 0 ? a.Given[At % a.Given.Count] : throw new JinjaException("no items for cycling given")),
            "changed" => (JinjaFunction)(a => { var now = new JinjaTuple(a.Given); bool same = _any && JinjaValue.Same(now, _last); _last = now; _any = true; return !same; }),
            _ => new JinjaUndefined($"loop has no {what}"),
        };
        public object? Again(object? of) => again != null ? again(JinjaValue.Items(of)) : throw new JinjaException("the loop is not recursive");
    }

    // ---- attributes, items, calls, operators ----

    private static object? Attribute(object? v, string name) => v switch
    {
        JinjaUndefined u => throw u.Fault(), JinjaNamespace n => n.Values.TryGetValue(name, out var x) ? x : new JinjaUndefined($"the namespace has no {name}"), Loop l => l.Get(name), Macro m => m.Get(name),
        JinjaGroup g when name is "grouper" or "list" => name == "list" ? g[1] : g[0],
        _ => (object?)JinjaLibrary.Method(v, name) ?? (v is JinjaMap m && m.TryGet(new JinjaText(name), out var x) ? x : new JinjaUndefined($"'{JinjaValue.Name(v)}' has no attribute '{name}'")),
    };
    internal static object? Item(object? v, object? key)
    {
        switch (v)
        {
            case JinjaUndefined u: throw u.Fault();
            case JinjaMap m when m.TryGet(key, out var x): return x;
            case List<object?> l when key is long i: return i < 0 ? i + l.Count is >= 0 and var n ? l[(int)n] : new JinjaUndefined("list index out of range") : i < l.Count ? l[(int)i] : new JinjaUndefined("list index out of range");
            case JinjaText t when key is long i: { int count = t.Count; if (i < 0) i += count; return i >= 0 && i < count ? t.At((int)i) : new JinjaUndefined("string index out of range"); }
        }
        return key is JinjaText name && v is not JinjaMap ? Attribute(v, name.Value) : key is JinjaText of && JinjaLibrary.Method(v, of.Value) is { } method ? method : new JinjaUndefined($"'{JinjaValue.Name(v)}' has no such item");
    }
    /// <summary>An item by a path of names and numbers with dots between them, as the filters take it.</summary>
    internal static object? AtPath(object? v, string path) { foreach (var part in path.Split('.')) v = Item(v, long.TryParse(part, NumberStyles.None, CultureInfo.InvariantCulture, out long i) ? i : new JinjaText(part)); return v; }

    private static object? Slice(object? v, object? from, object? to, object? step)
    {
        if (v is JinjaUndefined u) throw u.Fault();
        long by = step is long s ? s : 1; if (by == 0) throw new JinjaException("slice step cannot be zero");
        int count = v switch { JinjaText t => t.Count, List<object?> l => l.Count, _ => throw new JinjaException($"'{JinjaValue.Name(v)}' cannot be sliced") };
        long Place(object? at, long without) => at switch { null => without, long i => Math.Clamp(i < 0 ? i + count : i, by > 0 ? 0 : -1, by > 0 ? count : count - 1), _ => throw new JinjaException("slice indices must be integers") };
        long a = Place(from, by > 0 ? 0 : count - 1), b = Place(to, by > 0 ? count : -1);
        if (v is JinjaText text && by == 1) { if (a >= b) return JinjaText.Empty; if (text.Value.Length == count) return text.Part((int)a, (int)(b - a)); }
        if (v is JinjaText one) { var o = new JinjaOut(); for (long i = a; by > 0 ? i < b : i > b; i += by) o.Add(one.At((int)i)); return o.Text(); }
        var list = (List<object?>)v!; var part = list is JinjaTuple ? new JinjaTuple() : new List<object?>(); for (long i = a; by > 0 ? i < b : i > b; i += by) part.Add(list[(int)i]); return part;
    }

    internal static object? Invoke(object? what, JinjaArgs a)
    {
        a.Frame.Run.Pay(2);
        return what switch { JinjaFunction f => f(a), Macro m => m.Call(a), Loop l => l.Again(a.Get(0, "")), JinjaUndefined u => throw u.Fault(), _ => throw new JinjaException($"'{JinjaValue.Name(what)}' object is not callable") };
    }

    private static object? Calculate(string op, object? a, object? b, JinjaRun run)
    {
        if (op == "~") { var o = new JinjaOut(); JinjaText p = JinjaValue.Text(a), q = JinjaValue.Text(b); Paid(run, p.Value.Length + (long)q.Value.Length); o.Add(p); o.Add(q); return o.Text(); }
        if (a is JinjaUndefined u) throw u.Fault(); if (b is JinjaUndefined w) throw w.Fault();
        if (op == "%" && a is JinjaText form) return JinjaLibrary.Percent(form, b);
        if (op == "+" && a is JinjaText s && b is JinjaText t) { Paid(run, s.Value.Length + (long)t.Value.Length); var o = new JinjaOut(); o.Add(s); o.Add(t); return o.Text(); }
        if (op == "+" && a is List<object?> l && b is List<object?> m) { run.Pay(l.Count + m.Count); return l is JinjaTuple ? new JinjaTuple(l.Concat(m)) : l.Concat(m).ToList(); }
        if (op == "*" && (a is JinjaText or List<object?>) != (b is JinjaText or List<object?>))
        {
            var (many, times) = a is JinjaText or List<object?> ? (a, b) : (b, a); if (times is bool flag) times = flag ? 1L : 0L;
            if (times is long n)
            {
                n = Math.Max(0, n);
                if (many is JinjaText r) { Paid(run, (long)Math.Min((double)r.Value.Length * n, long.MaxValue / 2)); var o = new JinjaOut(); for (long i = 0; i < n && r.Value.Length > 0; i++) o.Add(r); return o.Text(); }
                var list = (List<object?>)many!; Paid(run, (long)Math.Min((double)list.Count * n, long.MaxValue / 2)); var all = new List<object?>(); for (long i = 0; i < n && list.Count > 0; i++) all.AddRange(list); return all;
            }
        }
        if (!JinjaValue.Number(a, out double x) || !JinjaValue.Number(b, out double y)) throw new JinjaException($"unsupported operand types for {op}: '{JinjaValue.Name(a)}' and '{JinjaValue.Name(b)}'");
        if (a is not double && b is not double && op != "/" && !(op == "**" && y < 0))
        {
            long i = a is long i1 ? i1 : (long)x, j = b is long j1 ? j1 : (long)y;
            checked
            {
                switch (op)
                {
                    case "+": return i + j; case "-": return i - j; case "*": return i * j;
                    case "//": if (j == 0) throw new JinjaException("integer division or modulo by zero"); return i / j - (i % j != 0 && i < 0 != j < 0 ? 1 : 0);
                    case "%": if (j == 0) throw new JinjaException("integer division or modulo by zero"); { long r = i % j; return r != 0 && r < 0 != j < 0 ? r + j : r; }
                    case "**": if (i is 0 or 1 or -1) return j == 0 ? 1L : i == -1 && j % 2 == 0 ? 1L : i; if (j > 63) throw new OverflowException("a number too large"); { long r = 1; for (; j > 0; j--) r *= i; return r; }
                }
            }
        }
        if (op is "/" or "//" or "%" && y == 0) throw new JinjaException("division by zero");
        return op switch { "+" => x + y, "-" => x - y, "*" => x * y, "/" => x / y, "//" => Math.Floor(x / y), "%" => x - Math.Floor(x / y) * y, "**" => Math.Pow(x, y), _ => throw new JinjaException(op) };
    }
    private static void Paid(JinjaRun run, long length) { if (length > 1 << 25) throw new JinjaException("a value too large"); run.Pay(1 + length / 16); }

    // ---- reading ----

    private sealed class Parser(List<JinjaToken> tokens)
    {
        private int _at, _depth, _deepest;
        private JinjaToken Now => tokens[_at];
        private bool Is(JinjaKind kind, string text) => Now.Kind == kind && Now.Text == text;
        private bool Op(string text) => Is(JinjaKind.Operator, text);
        private bool Name(string text) => Is(JinjaKind.Name, text);
        private bool Took(JinjaKind kind, string text) { if (!Is(kind, text)) return false; _at++; return true; }
        private bool TookOp(string text) => Took(JinjaKind.Operator, text);
        private bool TookName(string text) => Took(JinjaKind.Name, text);
        private JinjaException Fault(string wanted) => new($"line {Now.Line}: {wanted} expected, not '{(Now.Text.Length > 30 ? Now.Text[..30] : Now.Text)}'");
        private void NeedOp(string text) { if (!TookOp(text)) throw Fault($"'{text}'"); }
        private void NeedEnd() { if (Now.Kind != JinjaKind.BlockEnd) throw Fault("the end of the block"); _at++; }
        private string NeedName() { if (Now.Kind != JinjaKind.Name) throw Fault("a name"); return tokens[_at++].Text; }
        private void Down() { if (++_depth > 100) throw new JinjaException($"line {Now.Line}: nested too deeply"); _deepest = Math.Max(_deepest, _depth); }

        public Statement[] All() { var body = Body(out var end); return end == null ? body : throw new JinjaException($"line {Now.Line}: '{end}' without a beginning"); }

        // up to a block that begins with one of the words, which is left to the caller to read on behind it
        private Statement[] Body(out string? end, params string[] ends)
        {
            Down(); var body = new List<Statement>(); end = null;
            while (true)
            {
                var t = Now;
                switch (t.Kind)
                {
                    case JinjaKind.End: if (ends.Length > 0) throw new JinjaException($"'{ends[^1]}' is missing"); _depth--; return body.ToArray();
                    case JinjaKind.Data: _at++; if (t.Text.Length > 0) { var text = new JinjaText(t.Text); body.Add(f => { Write(f, text); return Next.Go; }); } break;
                    case JinjaKind.VariableBegin:
                        _at++; var e = Tuple(); if (Now.Kind != JinjaKind.VariableEnd) throw Fault("'}}'"); _at++; body.Add(f => { Write(f, JinjaValue.Text(e(f))); return Next.Go; }); break;
                    default:
                        _at++; if (Now.Kind != JinjaKind.Name) throw Fault("a name"); string word = Now.Text;
                        if (ends.Contains(word)) { _at++; end = word; _depth--; return body.ToArray(); }
                        if (word.StartsWith("end", StringComparison.Ordinal) || word is "else" or "elif") { end = word; if (ends.Length > 0) throw Fault($"'{ends[^1]}'"); _depth--; return body.ToArray(); }
                        _at++; body.Add(Block(word)); break;
                }
            }
        }

        private Statement Block(string word)
        {
            switch (word)
            {
                case "if":
                {
                    var ways = new List<(Expression? When, Statement[] Then)>(); Expression? when = Tuple(condition: false); NeedEnd();
                    while (true)
                    {
                        var then = Body(out var end, "elif", "else", "endif"); ways.Add((when, then));
                        if (end == "endif") { NeedEnd(); break; }
                        if (when == null) throw Fault("'endif'");
                        when = end == "elif" ? Tuple(condition: false) : null; NeedEnd();
                    }
                    return f => { foreach (var (w, then) in ways) if (w == null || JinjaValue.Truth(w(f))) return Do(then, f); return Next.Go; };
                }
                case "for": return For();
                case "set": return Set();
                case "macro":
                {
                    string name = NeedName(); NeedOp("("); var parameters = new List<(string, Expression?)>();
                    while (!TookOp(")")) { if (parameters.Count > 0) { NeedOp(","); if (TookOp(")")) break; } string p = NeedName(); parameters.Add((p, TookOp("=") ? Any() : null)); }
                    NeedEnd(); int before = _deepest; _deepest = _depth; var body = Body(out _, "endmacro"); int depth = _deepest - _depth; _deepest = Math.Max(before, _deepest); if (Now.Kind == JinjaKind.Name) _at++; NeedEnd(); var all = parameters.ToArray();
                    return f => { f.Names[name] = new Macro(name, all, body, depth, f); return Next.Go; };
                }
                case "filter":
                {
                    var filters = Filters(first: true); NeedEnd(); var body = Body(out _, "endfilter"); NeedEnd();
                    return f => { var o = new JinjaOut(); Do(body, f.Inner(o)); object? v = o.Text(); foreach (var g in filters) v = g(f, v); Write(f, JinjaValue.Text(v)); return Next.Go; };
                }
                case "with":
                {
                    var names = new List<(string, Expression)>(); while (Now.Kind != JinjaKind.BlockEnd) { if (names.Count > 0) NeedOp(","); string n = NeedName(); NeedOp("="); names.Add((n, Any())); }
                    NeedEnd(); var body = Body(out _, "endwith"); NeedEnd();
                    return f => { var g = f.Inner(); foreach (var (n, e) in names) g.Names[n] = e(f); return Do(body, g); };
                }
                case "generation": { NeedEnd(); var body = Body(out _, "endgeneration"); NeedEnd(); return f => Do(body, f.Inner()); }       // marks an answer for training
                case "break": NeedEnd(); return f => Next.Break;
                case "continue": NeedEnd(); return f => Next.Continue;
                default: throw new JinjaException($"line {Now.Line}: '{word}' is not known");
            }
        }

        private Action<JinjaFrame, object?> Target()
        {
            var names = new List<Action<JinjaFrame, object?>>(); bool many = false;
            do
            {
                if (names.Count > 0 && (Name("in") || Op("=") || Op(")"))) break;
                if (TookOp("(")) { names.Add(Target()); NeedOp(")"); }
                else
                {
                    string n = NeedName();
                    if (TookOp(".")) { string of = NeedName(); names.Add((f, v) => { if (f.Find(n) is not JinjaNamespace s) throw new JinjaException("cannot assign attribute on non-namespace object"); s.Values[of] = v; }); }
                    else names.Add((f, v) => f.Names[n] = v);
                }
            } while (TookOp(",") && (many = true));
            if (!many) return names[0];
            return (f, v) => { var items = JinjaValue.Items(v); if (items.Count != names.Count) throw new JinjaException($"{items.Count} values for {names.Count} names"); for (int i = 0; i < items.Count; i++) names[i](f, items[i]); };
        }

        private Statement For()
        {
            var target = Target(); if (!TookName("in")) throw Fault("'in'"); var over = Tuple(condition: false); Expression? only = TookName("if") ? Any() : null; bool recursive = TookName("recursive"); NeedEnd();
            var body = Body(out var end, "else", "endfor"); var none = Array.Empty<Statement>(); if (end == "else") { NeedEnd(); none = Body(out _, "endfor"); } NeedEnd();
            Next Run(JinjaFrame f, List<object?> items, int depth)
            {
                if (only != null) items = items.Where(v => { f.Run.Pay(1); var g = f.Inner(); target(g, v); return JinjaValue.Truth(only(g)); }).ToList();
                if (items.Count == 0) return Do(none, f.Inner());
                var loop = new Loop(items, depth, !recursive ? null : of => { f.Run.Enter(10); var o = new JinjaOut(); Run(f.Inner(o), of, depth + 1); f.Run.Leave(10); return o.Text(); });
                for (; loop.At < items.Count; loop.At++) { f.Run.Pay(1); var g = f.Inner(); g.Names["loop"] = loop; target(g, items[loop.At]); if (Do(body, g) == Next.Break) break; }
                return Next.Go;
            }
            return f => Run(f, JinjaValue.Items(over(f)), 1);
        }

        private Statement Set()
        {
            var target = Target();
            if (TookOp("=")) { var e = Tuple(); NeedEnd(); return f => { target(f, e(f)); return Next.Go; }; }
            var filters = Op("|") ? Filters(first: false) : new(); NeedEnd(); var body = Body(out _, "endset"); NeedEnd();
            return f => { var o = new JinjaOut(); Do(body, f.Inner(o)); object? v = o.Text(); foreach (var g in filters) v = g(f, v); target(f, v); return Next.Go; };
        }

        // one expression, or several with commas between them: a tuple
        private Expression Tuple(bool condition = true, bool inside = false)
        {
            var items = new List<Expression>(); bool many = false;
            while (true)
            {
                if (items.Count > 0 && (Now.Kind is JinjaKind.BlockEnd or JinjaKind.VariableEnd || Op(")"))) break;
                if (inside && items.Count == 0 && Op(")")) return _ => new JinjaTuple();
                items.Add(condition ? Any() : Or()); if (!TookOp(",")) break; many = true;
            }
            if (!many) return items[0];
            return f => new JinjaTuple(items.Select(e => e(f)));
        }

        private Expression Any()
        {
            Down(); var e = Or();
            while (TookName("if"))
            {
                var yes = e; var when = Or(); Expression? no = TookName("else") ? Any() : null;
                e = f => JinjaValue.Truth(when(f)) ? yes(f) : no != null ? no(f) : new JinjaUndefined("the inline if-expression evaluated to false and no else section was defined");
            }
            _depth--; return e;
        }
        private Expression Or() { var first = And(); if (!Name("or")) return first; var all = new List<Expression> { first }; while (TookName("or")) all.Add(And()); return f => { object? v = null; foreach (var e in all) if (JinjaValue.Truth(v = e(f))) return v; return v; }; }
        private Expression And() { var first = Not(); if (!Name("and")) return first; var all = new List<Expression> { first }; while (TookName("and")) all.Add(Not()); return f => { object? v = null; foreach (var e in all) if (!JinjaValue.Truth(v = e(f))) return v; return v; }; }
        private Expression Not() { if (!TookName("not")) return Comparison(); Down(); var e = Not(); _depth--; return f => !JinjaValue.Truth(e(f)); }

        private Expression Comparison()
        {
            var first = Sum(); List<(string, Expression)>? all = null;
            while (true)
            {
                string? op = Now.Kind == JinjaKind.Operator && Now.Text is "==" or "!=" or "<" or "<=" or ">" or ">=" ? Now.Text : null;
                if (op != null && Now.Kind == JinjaKind.Operator) _at++;
                else if (TookName("in")) op = "in";
                else if (Name("not") && tokens[_at + 1] is { Kind: JinjaKind.Name, Text: "in" }) { _at += 2; op = "not in"; }
                else break;
                (all ??= new()).Add((op, Sum()));
            }
            if (all == null) return first;
            return f =>
            {
                var a = first(f);
                foreach (var (op, e) in all)
                {
                    var b = e(f); f.Run.Pay(1);
                    bool holds = op switch
                    {
                        "==" => JinjaValue.Same(a, b), "!=" => !JinjaValue.Same(a, b), "in" => JinjaValue.Contains(b, a), "not in" => !JinjaValue.Contains(b, a),
                        _ when a is JinjaUndefined u => throw u.Fault(), _ when b is JinjaUndefined u => throw u.Fault(),
                        "<" => JinjaValue.Compare(a, b) < 0, "<=" => JinjaValue.Compare(a, b) <= 0, ">" => JinjaValue.Compare(a, b) > 0, _ => JinjaValue.Compare(a, b) >= 0,
                    };
                    if (!holds) return false; a = b;
                }
                return true;
            };
        }

        private Expression Chain(Func<Expression> part, params string[] operators)
        {
            var first = part(); List<(string, Expression)>? all = null;
            while (Now.Kind == JinjaKind.Operator && operators.Contains(Now.Text)) { string op = tokens[_at++].Text; (all ??= new()).Add((op, part())); }
            if (all == null) return first;
            return f => { var v = first(f); foreach (var (op, e) in all) v = Calculate(op, v, e(f), f.Run); return v; };
        }
        private Expression Sum() => Chain(Joined, "+", "-");
        private Expression Joined() => Chain(Product, "~");
        private Expression Product() => Chain(Power, "*", "/", "//", "%");
        private Expression Power() => Chain(() => Signed(true), "**");

        private Expression Signed(bool filters)
        {
            Expression e;
            if (Op("-") || Op("+"))
            {
                bool minus = tokens[_at++].Text == "-"; Down(); var of = Signed(false); _depth--;
                e = f => of(f) switch { long n => (object?)(minus ? checked(-n) : n), double d => minus ? -d : d, bool b => (b ? 1L : 0L) * (minus ? -1 : 1), JinjaUndefined u => throw u.Fault(), var v => throw new JinjaException($"bad operand type for unary {(minus ? '-' : '+')}: '{JinjaValue.Name(v)}'") };
            }
            else e = Behind(Primary());
            if (!filters) return e;
            while (true)
            {
                if (Op("|")) { var all = Filters(first: false); var of = e; e = f => { var v = of(f); foreach (var g in all) v = g(f, v); return v; }; }
                else if (TookName("is")) e = Test(e);
                else if (Op("(")) e = Behind(e);
                else return e;
            }
        }

        // .name [item] (arguments), any number of them
        private Expression Behind(Expression e)
        {
            var all = new List<Func<JinjaFrame, object?, object?>>();
            while (true)
            {
                if (TookOp(".")) { if (Now.Kind == JinjaKind.Number) { var i = tokens[_at++].Value; all.Add((_, v) => Item(v, i)); } else { string n = NeedName(); all.Add((_, v) => Attribute(v, n)); } }
                else if (TookOp("["))
                {
                    Expression? from = Op(":") ? null : Tuple();
                    if (TookOp(":")) { Expression? to = Op(":") || Op("]") ? null : Any(), step = TookOp(":") && !Op("]") ? Any() : null; all.Add((f, v) => { f.Run.Pay(4); return Slice(v, from?.Invoke(f), to?.Invoke(f), step?.Invoke(f)); }); }
                    else all.Add((f, v) => Item(v, from!(f)));
                    NeedOp("]");
                }
                else if (Op("(")) { var a = Arguments(); all.Add((f, v) => Invoke(v, a(f))); }
                else break;
            }
            if (all.Count == 0) return e;
            return f => { var v = e(f); foreach (var g in all) { f.Run.Pay(1); v = g(f, v); } return v; };
        }

        private Func<JinjaFrame, JinjaArgs> Arguments()
        {
            NeedOp("("); Down(); var given = new List<(Expression E, bool All)>(); var named = new List<(string? Name, Expression E)>(); bool any = false;
            while (!TookOp(")"))
            {
                if (any) { NeedOp(","); if (TookOp(")")) break; } any = true;
                if (TookOp("**")) named.Add((null, Any())); else if (TookOp("*")) given.Add((Any(), true));
                else if (Now.Kind == JinjaKind.Name && tokens[_at + 1] is { Kind: JinjaKind.Operator, Text: "=" }) { string n = NeedName(); _at++; named.Add((n, Any())); }
                else given.Add((Any(), false));
            }
            _depth--;
            return f =>
            {
                var g = new List<object?>(); foreach (var (e, all) in given) if (all) g.AddRange(JinjaValue.Items(e(f))); else g.Add(e(f));
                Dictionary<string, object?>? n = null;
                foreach (var (name, e) in named)
                {
                    n ??= new(StringComparer.Ordinal); if (name != null) { n[name] = e(f); continue; }
                    foreach (var (k, v) in (e(f) as JinjaMap ?? throw new JinjaException("argument after ** must be a mapping")).Items) n[JinjaValue.Text(k).Value] = v;
                }
                return new(f, g, n);
            };
        }

        private List<Func<JinjaFrame, object?, object?>> Filters(bool first)
        {
            var all = new List<Func<JinjaFrame, object?, object?>>();
            while (first && all.Count == 0 || TookOp("|"))
            {
                string name = NeedName(); while (TookOp(".")) name += "." + NeedName(); var a = Op("(") ? Arguments() : null;
                all.Add((f, v) => { f.Run.Pay(2); return JinjaLibrary.Filter(name, v, a?.Invoke(f) ?? new(f, new(), null)); });
            }
            return all;
        }

        private Expression Test(Expression e)
        {
            bool not = TookName("not"); string name = NeedName(); while (TookOp(".")) name += "." + NeedName(); Func<JinjaFrame, JinjaArgs>? a = null;
            if (Op("(")) a = Arguments();
            else if (Now.Kind is JinjaKind.Text or JinjaKind.Number || Op("[") || Op("{") || Now.Kind == JinjaKind.Name && Now.Text is not ("else" or "or" or "and" or "if" or "is" or "not" or "in" or "recursive")) { var one = Behind(Primary()); a = f => new(f, new() { one(f) }, null); }
            return f => { f.Run.Pay(1); return JinjaLibrary.Test(name, e(f), a?.Invoke(f) ?? new(f, new(), null)) != not; };
        }

        private Expression Primary()
        {
            var t = Now;
            switch (t.Kind)
            {
                case JinjaKind.Name:
                    _at++;
                    switch (t.Text) { case "true" or "True": return _ => true; case "false" or "False": return _ => false; case "none" or "None": return _ => null; }
                    string name = t.Text; return f => f.Find(name);
                case JinjaKind.Number: _at++; var value = t.Value; return _ => value;
                case JinjaKind.Text:
                    { string s = ""; while (Now.Kind == JinjaKind.Text) s += tokens[_at++].Text; var text = new JinjaText(s); return _ => text; }
                case JinjaKind.Operator when t.Text == "(": { _at++; Down(); var e = Tuple(inside: true); NeedOp(")"); _depth--; return e; }
                case JinjaKind.Operator when t.Text == "[":
                {
                    _at++; Down(); var items = new List<Expression>(); while (!TookOp("]")) { if (items.Count > 0) { NeedOp(","); if (TookOp("]")) break; } items.Add(Any()); } _depth--;
                    return f => { f.Run.Pay(items.Count); return items.Select(i => i(f)).ToList(); };
                }
                case JinjaKind.Operator when t.Text == "{":
                {
                    _at++; Down(); var items = new List<(Expression, Expression)>(); while (!TookOp("}")) { if (items.Count > 0) { NeedOp(","); if (TookOp("}")) break; } var k = Any(); NeedOp(":"); items.Add((k, Any())); } _depth--;
                    return f => { f.Run.Pay(items.Count); var m = new JinjaMap(); foreach (var (k, v) in items) m.Set(k(f), v(f)); return m; };
                }
                default: throw Fault("a value");
            }
        }
    }
}

internal enum JinjaKind { Data, VariableBegin, VariableEnd, BlockBegin, BlockEnd, Name, Number, Text, Operator, End }

internal readonly record struct JinjaToken(JinjaKind Kind, string Text, int Line, object? Value = null);

/// <summary>Cuts a template into its parts, by the rules of trim_blocks (a line end behind a block goes) and lstrip_blocks (blanks before a block at the beginning of a line go).</summary>
internal static class JinjaLexer
{
    public static List<JinjaToken> Read(string source)
    {
        string s = source.Replace("\r\n", "\n").Replace('\r', '\n'); if (s.EndsWith('\n')) s = s[..^1];
        var tokens = new List<JinjaToken>(); int at = 0, line = 1; bool lineBegins = true;
        void Count(int from, int to) { for (int i = from; i < to; i++) if (s[i] == '\n') line++; }
        void Data(int from, int to, char sign, bool block)
        {
            int end = to; string text = s[from..to];
            if (sign == '-') { while (end > from && JinjaText.Blank(s[end - 1])) end--; }
            else if (sign != '+' && block) { int l = text.LastIndexOf('\n') + 1; if ((l > 0 || lineBegins) && text.AsSpan(l).ToString().All(JinjaText.Blank)) end = from + l; }
            if (end > from) tokens.Add(new(JinjaKind.Data, s[from..end], line)); Count(from, to);
        }
        // behind an end: all blanks with a minus, else one line end behind blocks and comments
        void Behind(char sign, bool block) { int from = at; if (sign == '-') while (at < s.Length && JinjaText.Blank(s[at])) at++; else if (block && sign != '+' && at < s.Length && s[at] == '\n') at++; Count(from, at); lineBegins = at > 0 && s[at - 1] == '\n'; }
        while (true)
        {
            int open = at; while (open < s.Length && !(s[open] == '{' && open + 1 < s.Length && s[open + 1] is '{' or '%' or '#')) open = s.IndexOf('{', open + 1) is >= 0 and int next ? next : s.Length;
            if (open >= s.Length) { if (at < s.Length) tokens.Add(new(JinjaKind.Data, s[at..], line)); tokens.Add(new(JinjaKind.End, "", line)); return tokens; }
            char what = s[open + 1], sign = open + 2 < s.Length && s[open + 2] is '-' or '+' ? s[open + 2] : ' '; if (open + 2 >= s.Length) throw new JinjaException($"line {line}: a tag without an end");
            Data(at, open, sign, what != '{'); at = open + 2 + (sign == ' ' ? 0 : 1);
            if (what == '#')
            {
                int close = s.IndexOf("#}", at, StringComparison.Ordinal); if (close < 0) throw new JinjaException($"line {line}: a comment without an end");
                Count(at, close); char mark = close > at && s[close - 1] is '-' or '+' ? s[close - 1] : ' '; at = close + 2; Behind(mark, true); continue;
            }
            if (what == '%' && Raw(s, at) is > 0 and int inside)
            {
                bool minus = s[inside - 3] == '-'; at = inside; if (minus) while (at < s.Length && JinjaText.Blank(s[at])) at++;
                for (int e = at; ; e++)
                {
                    e = s.IndexOf("{%", e, StringComparison.Ordinal); if (e < 0) throw new JinjaException($"line {line}: 'endraw' is missing");
                    int w = e + 2; char before = ' '; if (w < s.Length && s[w] is '-' or '+') before = s[w++]; while (w < s.Length && char.IsWhiteSpace(s[w])) w++;
                    if (string.CompareOrdinal(s, w, "endraw", 0, 6) != 0) continue;
                    w += 6; while (w < s.Length && char.IsWhiteSpace(s[w])) w++; char mark = w < s.Length && s[w] is '-' or '+' ? s[w++] : ' '; if (string.CompareOrdinal(s, w, "%}", 0, 2) != 0) continue;
                    lineBegins = false; Data(at, e, before, true); at = w + 2; Behind(mark, true); break;
                }
                continue;
            }
            tokens.Add(new(what == '{' ? JinjaKind.VariableBegin : JinjaKind.BlockBegin, s.Substring(open, 2), line)); int braces = 0;
            while (true)
            {
                while (at < s.Length && char.IsWhiteSpace(s[at])) { if (s[at] == '\n') line++; at++; }
                if (at >= s.Length) throw new JinjaException($"line {line}: a tag without an end");
                if (braces == 0)
                {
                    char mark = s[at] is '-' or '+' ? s[at] : ' '; int e = mark == ' ' ? at : at + 1;
                    if (e + 1 < s.Length && s[e] == (what == '{' ? '}' : '%') && s[e + 1] == '}' && !(what == '{' && mark == '+')) { tokens.Add(new(what == '{' ? JinjaKind.VariableEnd : JinjaKind.BlockEnd, s[e..(e + 2)], line)); at = e + 2; Behind(mark, what == '%'); break; }
                }
                var t = One(s, ref at, line); if (t.Kind == JinjaKind.Text) Count(at - t.Text.Length, at);
                if (t.Kind == JinjaKind.Operator) { if (t.Text is "(" or "[" or "{") braces++; else if (t.Text is ")" or "]" or "}" && --braces < 0) throw new JinjaException($"line {line}: '{t.Text}' was not opened"); }
                tokens.Add(t);
            }
        }
    }

    // behind "{%" and its sign: the place behind a raw block's opening tag, or 0
    private static int Raw(string s, int at)
    {
        while (at < s.Length && char.IsWhiteSpace(s[at])) at++; if (string.CompareOrdinal(s, at, "raw", 0, 3) != 0) return 0;
        at += 3; while (at < s.Length && char.IsWhiteSpace(s[at])) at++; if (at < s.Length && s[at] == '-') at++; return string.CompareOrdinal(s, at, "%}", 0, 2) == 0 ? at + 2 : 0;
    }

    private static readonly string[] Two = { "//", "**", "==", "!=", "<=", ">=" };
    private static JinjaToken One(string s, ref int at, int line)
    {
        char c = s[at]; int from = at;
        if (c == '_' || char.IsLetter(c)) { while (at < s.Length && (s[at] == '_' || char.IsLetterOrDigit(s[at]))) at++; return new(JinjaKind.Name, s[from..at], line); }
        if (char.IsAsciiDigit(c))
        {
            void Digits(ref int i) { while (i < s.Length && (char.IsAsciiDigit(s[i]) || s[i] == '_' && i + 1 < s.Length && char.IsAsciiDigit(s[i + 1]))) i++; }
            if (c == '0' && at + 2 < s.Length && s[at + 1] is 'x' or 'X' && char.IsAsciiHexDigit(s[at + 2])) { at += 2; while (at < s.Length && char.IsAsciiHexDigit(s[at])) at++; return new(JinjaKind.Number, s[from..at], line, long.Parse(s.AsSpan(from + 2, at - from - 2), NumberStyles.HexNumber, CultureInfo.InvariantCulture)); }
            Digits(ref at); bool whole = true;
            if (at + 1 < s.Length && s[at] == '.' && char.IsAsciiDigit(s[at + 1]) && !(from > 0 && s[from - 1] == '.')) { at++; Digits(ref at); whole = false; }
            int e = at; if (e < s.Length && s[e] is 'e' or 'E') { e++; if (e < s.Length && s[e] is '+' or '-') e++; if (e < s.Length && char.IsAsciiDigit(s[e])) { Digits(ref e); at = e; whole = false; } }
            string number = s[from..at].Replace("_", "");
            return new(JinjaKind.Number, s[from..at], line, whole ? long.TryParse(number, NumberStyles.None, CultureInfo.InvariantCulture, out long n) ? (object)n : throw new JinjaException($"line {line}: a number too large") : double.Parse(number, NumberStyles.Float, CultureInfo.InvariantCulture));
        }
        if (c is '\'' or '"')
        {
            var b = new StringBuilder(); at++;
            while (true)
            {
                if (at >= s.Length) throw new JinjaException($"line {line}: a text without an end");
                char d = s[at++]; if (d == c) return new(JinjaKind.Text, b.ToString(), line); if (d != '\\') { b.Append(d); continue; }
                if (at >= s.Length) throw new JinjaException($"line {line}: a text without an end");
                char x = s[at++]; int digits = x switch { 'x' => 2, 'u' => 4, 'U' => 8, _ => 0 };
                if (digits > 0) { if (at + digits > s.Length || !int.TryParse(s.AsSpan(at, digits), NumberStyles.AllowHexSpecifier, CultureInfo.InvariantCulture, out int code) || code is < 0 or > 0x10FFFF) throw new JinjaException($"line {line}: \\{x} without its {digits} digits"); at += digits; if (code < 0x10000) b.Append((char)code); else b.Append(char.ConvertFromUtf32(code)); continue; }
                if (x is >= '0' and <= '7') { int code = x - '0'; for (int i = 0; i < 2 && at < s.Length && s[at] is >= '0' and <= '7'; i++) code = code * 8 + s[at++] - '0'; b.Append((char)code); continue; }
                b.Append(x switch { 'n' => "\n", 't' => "\t", 'r' => "\r", '\\' => "\\", '\'' => "'", '"' => "\"", 'a' => "\a", 'b' => "\b", 'f' => "\f", 'v' => "\v", '\n' => "", _ => "\\" + x });
            }
        }
        foreach (var two in Two) if (string.CompareOrdinal(s, at, two, 0, 2) == 0) { at += 2; return new(JinjaKind.Operator, two, line); }
        if ("+-*/%~[](){}<>=.:|,;".Contains(c)) { at++; return new(JinjaKind.Operator, c.ToString(), line); }
        throw new JinjaException($"line {line}: unexpected character '{c}'");
    }
}
