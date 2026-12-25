using System.Buffers.Binary;
using System.Globalization;
using System.Runtime.InteropServices;
using System.Text;

namespace SpawnDev.ILGPU.ML.PyTorch;

/// <summary>
/// Reads the pickle of a PyTorch checkpoint: which tensors it has, of which type and shape, and where their values lie. All commands of the protocols 0 to 5 are known. Nothing in the file is run: its classes and functions stay
/// names, and only those that put a tensor or a dictionary together are understood; everything else is kept as an object with a state, so a whole module saved by <c>torch.save(model)</c> gives its weights as well.
/// </summary>
public static class PickleReader
{
    /// <summary>A tensor of a checkpoint: its values are in the storage <paramref name="StorageKey"/>, from value <paramref name="Offset"/> on.</summary>
    /// <param name="Name">The name in the state dictionary; names of dictionaries inside one another are joined by dots.</param>
    /// <param name="StorageKey">The storage's name: the file <c>data/{StorageKey}</c> of the archive.</param>
    /// <param name="DType">PyTorch's name of the type: float32, float16, bfloat16, float64, int64, uint8, bool, ...</param>
    /// <param name="Shape">Its sides; none for a single value.</param>
    /// <param name="Offset">Counted in values, not bytes.</param>
    public record TensorMeta(string Name, string StorageKey, string DType, long[] Shape, long Offset)
    {
        /// <summary>How many values lie between two neighbours along each side. Empty: one after the other, the last side fastest.</summary>
        public long[] Stride { get; init; } = [];
    }

    private const int MostSides = 64, MostDepth = 64, MostObjects = 1 << 22, MostSteps = 1 << 24;

    /// <summary>The tensors of a pickle. When it is the file of a training run, those under <c>state_dict</c>, <c>model_state_dict</c> or <c>model</c>, without the state of the optimizer.</summary>
    public static List<TensorMeta> ReadTensors(byte[] pkl) => TensorsOf(new Unpickler(pkl).Read(), pkl.Length);

    /// <summary>The tensors in what a pickle of <paramref name="length"/> bytes describes.</summary>
    internal static List<TensorMeta> TensorsOf(object? root, long length)
    {
        if (root is Dict all && !all.Items.Values.Any(v => v is TensorValue))
            foreach (string weights in new[] { "state_dict", "model_state_dict", "model" })
                if (all.Items.TryGetValue(weights, out var part) && part is Dict or Thing && new Walk(length).From(part) is { Count: > 0 } found) return found;
        return new Walk(length).From(root);
    }

    /// <summary>Goes through dictionaries, lists and modules for tensors. The same object may stand in many places (weights that are shared), and so could any number of them: visits, the entries looked at and letters are counted.</summary>
    private sealed class Walk(long length)
    {
        private readonly List<TensorMeta> _tensors = []; private readonly HashSet<string> _names = [];
        private long _visits, _looked, _letters;

        public List<TensorMeta> From(object? root) { Go(root, "", 0); return _tensors; }

        private void Go(object? value, string name, int depth)
        {
            if (value is not (TensorValue or Dict or Thing or object?[] or List<object?>) || depth > MostDepth) return;       // an object that holds itself ends here as well
            if (++_visits > MostObjects || (_looked += Entries(value)) > 8 * length + MostObjects) throw new InvalidDataException("pickle: the same objects over and over");
            switch (value)
            {
                case TensorValue t:
                    if (name.Length == 0) name = "tensor";
                    if (_names.Add(name)) _tensors.Add(new TensorMeta(name, t.Storage.Key, t.DType, t.Shape, t.Offset) { Stride = t.Stride });
                    break;
                case Dict d: Inside(d, name, depth, false); break;
                case Thing { State: Dict state } thing: Inside(state, name, depth, true); if (thing.Entries is { } own) Inside(own, name, depth, false); break;
                case Thing { Entries: { } entries }: Inside(entries, name, depth, false); break;
                case object?[] items: for (int i = 0; i < items.Length; i++) if (items[i] is not (null or long)) Go(items[i], Join(name, i), depth + 1); break;
                case List<object?> items: for (int i = 0; i < items.Count; i++) if (items[i] is not (null or long)) Go(items[i], Join(name, i), depth + 1); break;
            }
        }

        private static int Entries(object? value) => value switch { Dict d => d.Items.Count, Thing t => ((t.State as Dict)?.Items.Count ?? 0) + (t.Entries?.Items.Count ?? 0), object?[] a => a.Length, List<object?> l => l.Count, _ => 0 };

        private void Inside(Dict dict, string name, int depth, bool module)
        {
            foreach (var (key, value) in dict.Items)
                if (value is TensorValue or Dict or Thing or object?[] or List<object?>)
                    Go(value, module && key is "_parameters" or "_buffers" or "_modules" ? name : Join(name, key), depth + 1);       // torch.nn.Module keeps its own under these three, and they are no part of a name
        }

        private string Join(string name, object key)
        {
            string joined = name.Length == 0 ? Convert.ToString(key, CultureInfo.InvariantCulture) ?? "" : $"{name}.{key}";
            if ((_letters += joined.Length) > 8 * length + (1 << 20)) throw new InvalidDataException("pickle: names put together from others over and over");
            return joined;
        }
    }

    /// <summary>A class or function of Python: just its name.</summary>
    internal sealed record Global(string Module, string Name);

    /// <summary>Values that tensors point into: <paramref name="Key"/> names the file they are in, <paramref name="Type"/> is PyTorch's class (FloatStorage).</summary>
    internal sealed record Storage(string Key, string Type, long First);

    internal sealed record TensorValue(Storage Storage, string DType, long Offset, long[] Shape, long[] Stride);

    /// <summary>A dictionary. Most are empty (the hooks of each tensor): the table is made with the first entry.</summary>
    internal sealed class Dict
    {
        private static readonly Dictionary<object, object?> None = [];
        private Dictionary<object, object?>? _items;
        public Dictionary<object, object?> Items => _items ?? None;
        public void Set(object? key, object? value) { if (key != null) (_items ??= new(Keys.Same))[key] = value; }
    }

    /// <summary>An object of any other class, with what the file sets on it.</summary>
    internal sealed class Thing(object? made) { public object? Made => made; public object? State; public Dict? Entries; }

    /// <summary>Numbers as keys by a hash nobody can foresee: a file could otherwise choose thousands that all fall into one place of the table.</summary>
    private sealed class Keys : IEqualityComparer<object>
    {
        public static readonly Keys Same = new();
        bool IEqualityComparer<object>.Equals(object? a, object? b) => Equals(a, b);
        public int GetHashCode(object key) => key switch { long n => HashCode.Combine((int)n, (int)(n >> 32)), double d => HashCode.Combine((int)BitConverter.DoubleToInt64Bits(d), (int)(BitConverter.DoubleToInt64Bits(d) >> 32)), _ => key.GetHashCode() };
    }

    /// <summary>Python's pickle machine without the part that calls anything.</summary>
    internal sealed class Unpickler(byte[] data, int start = 0)
    {
        private static readonly object[] Small = Enumerable.Range(0, 256).Select(i => (object)(long)i).ToArray();
        private static readonly object True = true, False = false;
        private readonly List<object?> _stack = [], _memo = []; private readonly List<int> _marks = [];
        private readonly int _start = start; private int _pos = start, _objects, _steps; private long _again;

        /// <summary>The first byte behind the pickles read so far.</summary>
        public int Position => _pos;

        /// <summary>The storages the pickles named, by their keys.</summary>
        public Dictionary<string, Storage> Storages { get; } = [];

        /// <summary>Reads one pickle, up to its STOP, and gives what it describes.</summary>
        public object? Read()
        {
            _stack.Clear(); _marks.Clear(); _memo.Clear();
            while (true)
            {
                if (++_steps > MostSteps) throw Broken($"more than {MostSteps:N0} commands");
                byte op = data[Take(1)];
                switch (op)
                {
                    case (byte)'.': return Pop();
                    case 0x80: Take(1); break;                                                                      // PROTO
                    case 0x95: Take(8); break;                                                                      // FRAME: a hint for readers of streams

                    case (byte)'(': _marks.Add(_stack.Count); break;
                    case (byte)'0': if (_marks.Count > 0 && _marks[^1] == _stack.Count) _marks.RemoveAt(_marks.Count - 1); else Pop(); break;
                    case (byte)'1': Cut(); break;                                                                   // POP_MARK
                    case (byte)'2': Push(Top()); break;                                                             // DUP

                    case (byte)'N': Push(null); break;
                    case 0x88: Push(True); break;
                    case 0x89: Push(False); break;
                    case (byte)'I': { string s = Line(); Push(s == "01" ? True : s == "00" ? False : Number(s)); break; }
                    case (byte)'L': Push(Number(Line().TrimEnd('L'))); break;
                    case (byte)'J': Push(Number(BinaryPrimitives.ReadInt32LittleEndian(data.AsSpan(Take(4), 4)))); break;
                    case (byte)'K': Push(Small[data[Take(1)]]); break;
                    case (byte)'M': Push(Number(BinaryPrimitives.ReadUInt16LittleEndian(data.AsSpan(Take(2), 2)))); break;
                    case 0x8A: Push(Long(data[Take(1)])); break;
                    case 0x8B: Push(Long(Int32())); break;
                    case (byte)'F': Push(Made(double.TryParse(Line(), NumberStyles.Float, CultureInfo.InvariantCulture, out double f) ? f : throw Broken("a number that is none"))); break;
                    case (byte)'G': Push(Made(BinaryPrimitives.ReadDoubleBigEndian(data.AsSpan(Take(8), 8)))); break;

                    case (byte)'S': Push(Made(Line().Trim('\'', '"'))); break;
                    case (byte)'V': Push(Made(Line())); break;
                    case (byte)'T': Push(Text(Int32(), Encoding.Latin1)); break;
                    case (byte)'U': Push(Text(data[Take(1)], Encoding.Latin1)); break;
                    case (byte)'X': Push(Text(BinaryPrimitives.ReadUInt32LittleEndian(data.AsSpan(Take(4), 4)), Encoding.UTF8)); break;
                    case 0x8C: Push(Text(data[Take(1)], Encoding.UTF8)); break;
                    case 0x8D: Push(Text(Int64(), Encoding.UTF8)); break;

                    case (byte)'B': Push(Bytes(BinaryPrimitives.ReadUInt32LittleEndian(data.AsSpan(Take(4), 4)))); break;
                    case (byte)'C': Push(Bytes(data[Take(1)])); break;
                    case 0x8E or 0x96: Push(Bytes(Int64())); break;                                                 // BINBYTES8, BYTEARRAY8
                    case 0x97: Push(Made(new Thing(null))); break;                                                  // NEXT_BUFFER: bytes that are not in the file
                    case 0x98: break;                                                                               // READONLY_BUFFER

                    case (byte)')': Push(Array.Empty<object?>()); break;
                    case 0x85: Push(Made(new[] { Pop() })); break;
                    case 0x86: { var b = Pop(); var a = Pop(); Push(Made(new[] { a, b })); break; }
                    case 0x87: { var c = Pop(); var b = Pop(); var a = Pop(); Push(Made(new[] { a, b, c })); break; }
                    case (byte)'t': Push(Made(Cut())); break;
                    case (byte)']': Push(Made(new List<object?>())); break;
                    case (byte)'l': Push(Made(new List<object?>(Cut()))); break;
                    case (byte)'}': Push(Made(new Dict())); break;
                    case (byte)'d': { var items = Cut(); Push(Made(new Dict())); SetItems(items); break; }
                    case 0x8F: Push(Made(new List<object?>())); break;                                              // EMPTY_SET
                    case 0x91: Push(Made(new List<object?>(Cut()))); break;                                         // FROZENSET

                    case (byte)'a': { var item = Pop(); Append([item]); break; }
                    case (byte)'e' or 0x90: Append(Cut()); break;                                                   // APPENDS, ADDITEMS
                    case (byte)'s': { var value = Pop(); var key = Pop(); SetItems([key, value]); break; }
                    case (byte)'u': SetItems(Cut()); break;

                    case (byte)'p': Keep(Number(Line())); break;
                    case (byte)'q': Keep(data[Take(1)]); break;
                    case (byte)'r': Keep(BinaryPrimitives.ReadUInt32LittleEndian(data.AsSpan(Take(4), 4))); break;
                    case 0x94: Keep(_memo.Count); break;
                    case (byte)'g': Push(Kept(Number(Line()))); break;
                    case (byte)'h': Push(Kept(data[Take(1)])); break;
                    case (byte)'j': Push(Kept(BinaryPrimitives.ReadUInt32LittleEndian(data.AsSpan(Take(4), 4)))); break;

                    case (byte)'c': { string module = Line(); Push(Made(new Global(module, Line()))); break; }
                    case 0x93: { var name = Pop(); var module = Pop(); Push(Made(module is string m && name is string n ? new Global(m, n) : throw Broken("a class without a name"))); break; }
                    case 0x82: Take(1); Push(Made(new Thing(null))); break;                                         // EXT1, EXT2, EXT4: classes by a number both sides agreed on
                    case 0x83: Take(2); Push(Made(new Thing(null))); break;
                    case 0x84: Take(4); Push(Made(new Thing(null))); break;

                    case (byte)'R' or 0x81: { var arguments = Pop(); var maker = Pop(); Push(Made(Make(maker, arguments as object?[] ?? [], 0))); break; }      // REDUCE, NEWOBJ
                    case 0x92: { Pop(); var arguments = Pop(); var maker = Pop(); Push(Made(Make(maker, arguments as object?[] ?? [], 0))); break; }            // NEWOBJ_EX
                    case (byte)'o': { var items = Cut(); Push(Made(items.Length > 0 ? Make(items[0], items[1..], 0) : throw Broken("an object without a class"))); break; }
                    case (byte)'i': { string module = Line(), name = Line(); Push(Made(Make(new Global(module, name), Cut(), 0))); break; }
                    case (byte)'b':
                    {
                        var state = Pop();
                        if (Top() is Thing thing) thing.State = state is object?[] { Length: 2 } two && two[0] is Dict ? two[0] : state;                  // a pair: the second is for __slots__
                        break;
                    }
                    case (byte)'Q': Push(Stored(Pop())); break;
                    case (byte)'P': throw Broken("tensors kept in a way PyTorch does not use");
                    default: throw Broken($"an unknown command {op:X2} at {_pos - 1:N0}");
                }
            }
        }

        // -- what the commands work on

        private static InvalidDataException Broken(string what) => new($"pickle: {what}");
        private int Take(long count) { int at = _pos; if (count < 0 || count > data.Length - at) throw Broken($"it ends early, {count:N0} more bytes are missing at {at:N0}"); _pos += (int)count; return at; }
        private int Int32() => BinaryPrimitives.ReadInt32LittleEndian(data.AsSpan(Take(4), 4));
        private long Int64() => BinaryPrimitives.ReadInt64LittleEndian(data.AsSpan(Take(8), 8));
        private string Line()
        {
            int length = data.AsSpan(_pos).IndexOf((byte)'\n'); if (length < 0) throw Broken("a line without an end");
            int at = Take(length + 1); return Encoding.UTF8.GetString(data, at, length).TrimEnd('\r');
        }
        private object Text(long length, Encoding encoding) => Made(encoding.GetString(data, Take(length), (int)length));
        private object Bytes(long length) => Made(new ArraySegment<byte>(data, Take(length), (int)length));

        /// <summary>Counts what an entry of a dictionary or a storage costs beyond its own bytes: the letters of its key. A file names a value once and takes it again with two bytes, however large it is; without this count a file of a few MB would keep the reader busy for hours.</summary>
        private void Again(object? key) { if ((_again += key is string s ? s.Length : 1) > 32L * (_pos - _start) + (1 << 24)) throw Broken("the same values over and over"); }

        private T Made<T>(T thing) => ++_objects <= MostObjects ? thing : throw Broken($"more than {MostObjects:N0} objects");
        private object Number(long n) => n is >= 0 and < 256 ? Small[n] : Made((object)n);
        private object Number(string s) => long.TryParse(s, NumberStyles.AllowLeadingSign, CultureInfo.InvariantCulture, out long n) ? Number(n) : Made((object)s);        // numbers of any length: such a one is no size of a tensor

        /// <summary>A whole number of <paramref name="length"/> bytes, the lowest first, the highest bit its sign.</summary>
        private object Long(int length)
        {
            int at = Take(length); if (length == 0) return Small[0]; if (length > 8) return Made((object)Convert.ToHexString(data, at, Math.Min(length, 64)));
            long n = 0; for (int i = 0; i < length; i++) n |= (long)data[at + i] << (8 * i);
            int unused = 64 - 8 * length; return Number(n << unused >> unused);
        }

        private int Floor => _marks.Count > 0 ? _marks[^1] : 0;
        private void Push(object? value) => _stack.Add(value);
        private object? Top() => _stack.Count > Floor ? _stack[^1] : throw Broken("a command without the values it needs");
        private object? Pop() { var top = Top(); _stack.RemoveAt(_stack.Count - 1); return top; }
        private object?[] Cut()
        {
            if (_marks.Count == 0) throw Broken("a mark is missing");
            int mark = _marks[^1]; _marks.RemoveAt(_marks.Count - 1); var items = CollectionsMarshal.AsSpan(_stack)[mark..].ToArray(); CollectionsMarshal.SetCount(_stack, mark); return items;
        }

        // the memo is a list: the files number their entries from 0 on, so no number is larger than the bytes read so far, and one could otherwise ask for any amount of memory
        private void Keep(object at) => Keep(at is long n ? n : -1);
        private void Keep(long at) { if (at < 0 || at > _pos - _start) throw Broken($"entry {at} of the memo"); while (_memo.Count <= at) _memo.Add(null); _memo[(int)at] = Top(); }
        private object? Kept(object at) => Kept(at is long n ? n : -1);
        private object? Kept(long at) => at >= 0 && at < _memo.Count ? _memo[(int)at] : throw Broken($"entry {at} of the memo is missing");

        private void SetItems(ReadOnlySpan<object?> items)
        {
            var dict = Top() switch { Dict d => d, Thing thing => thing.Entries ??= new Dict(), _ => throw Broken("entries for something that is no dictionary") };
            if (items.Length % 2 != 0) throw Broken("a key without a value");
            for (int i = 0; i < items.Length; i += 2) { Again(items[i]); dict.Set(items[i], items[i + 1]); }
        }

        private void Append(ReadOnlySpan<object?> items)
        {
            if (Top() is List<object?> list) list.AddRange(items);
            else if (Top() is not Thing) throw Broken("items for something that is no list");
        }

        // -- the few things of Python and PyTorch that are understood

        private object? Make(object? maker, object?[] a, int depth)
        {
            if (maker is not Global g || depth > 4) return new Thing(maker);
            switch (g.Module, g.Name)
            {
                case ("collections", "OrderedDict") or ("collections", "defaultdict") or ("builtins", "dict") or ("__builtin__", "dict"):
                    var dict = new Dict();
                    if (a is [List<object?> pairs])
                        foreach (var pair in pairs)
                        {
                            var (key, value) = pair switch { object?[] { Length: 2 } p => (p[0], p[1]), List<object?> { Count: 2 } l => (l[0], l[1]), _ => (null, null) };
                            Again(key); dict.Set(key, value);
                        }
                    return dict;
                case ("torch", "Size"): return a.Length > 0 ? a[0] : Array.Empty<object?>();
                case ("torch._utils", "_rebuild_parameter") or ("torch._utils", "_rebuild_parameter_with_state"): return a.Length > 0 ? a[0] : null;
                case ("torch._tensor", "_rebuild_from_type_v2"): return a.Length > 2 ? Make(a[0], a[2] as object?[] ?? [], depth + 1) : null;
                case ("torch._utils", "_rebuild_tensor") or ("torch._utils", "_rebuild_tensor_v2") or ("torch._utils", "_rebuild_tensor_v3"):
                    if (a.Length < 4 || a[0] is not Storage storage || a[1] is not long offset) throw Broken("a tensor without its storage");
                    string type = g.Name == "_rebuild_tensor_v3" && a.Length > 6 && a[6] is Global dtype ? dtype.Name : TypeOf(storage.Type);
                    return new TensorValue(storage, type, checked(storage.First + offset), Sides(a[2]), Sides(a[3]));
                default: return new Thing(maker);
            }
        }

        private static long[] Sides(object? value)
        {
            if (value is not object?[] sides || sides.Length > MostSides) throw Broken($"a tensor of {(value as object?[])?.Length} dimensions");
            var all = new long[sides.Length]; for (int i = 0; i < all.Length; i++) all[i] = sides[i] is long n ? n : throw Broken("a tensor's side that is no number");
            return all;
        }

        /// <summary>What a tensor points at: ("storage", the class, its key, the device it was on, how many values). Files before PyTorch 0.4 add a part of another storage: (its key, the first value, how many).</summary>
        private Storage Stored(object? id)
        {
            if (id is not object?[] { Length: >= 5 } a || a[0] is not "storage" || a[1] is not Global type) throw Broken("tensors kept in a way PyTorch does not use");
            string key = Convert.ToString(a[2], CultureInfo.InvariantCulture) ?? ""; Again(key);
            long first = a.Length > 5 && a[5] is object?[] { Length: 3 } part && part[1] is long from ? from : 0;
            var storage = Made(new Storage(key, type.Name, first)); Storages.TryAdd(key, storage); return storage;
        }
    }

    /// <summary>PyTorch's name of the type of the values in a storage of class <paramref name="storage"/>.</summary>
    internal static string TypeOf(string storage) => storage switch
    {
        "FloatStorage" => "float32", "DoubleStorage" => "float64", "HalfStorage" => "float16", "BFloat16Storage" => "bfloat16", "LongStorage" => "int64", "IntStorage" => "int32", "ShortStorage" => "int16", "CharStorage" => "int8",
        "ByteStorage" or "UntypedStorage" => "uint8", "BoolStorage" => "bool", "ComplexFloatStorage" => "complex64", "ComplexDoubleStorage" => "complex128", "QInt8Storage" => "qint8", "QUInt8Storage" => "quint8", "QInt32Storage" => "qint32", _ => storage,
    };
}
