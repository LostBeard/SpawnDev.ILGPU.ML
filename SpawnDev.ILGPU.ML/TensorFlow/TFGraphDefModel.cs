using System.Buffers.Binary;

namespace SpawnDev.ILGPU.ML.TensorFlow;

/// <summary>
/// Parsed TensorFlow GraphDef.
/// </summary>
public class TFGraphDef
{
    public List<TFNodeDef> Nodes { get; set; } = new();

    /// <summary>The functions of the file by name: branches, loop bodies and what a node calls.</summary>
    public Dictionary<string, TFFunctionDef> Functions { get; set; } = new(StringComparer.Ordinal);

    /// <summary>Variables that the model writes to while it runs.</summary>
    internal HashSet<string>? Changed { get; set; }
}

/// <summary>A function of the file. In it a value is named <c>node:output:number</c>, and an argument by its name alone.</summary>
public class TFFunctionDef
{
    public string Name { get; set; } = "";

    /// <summary>The arguments with their TensorFlow types.</summary>
    public List<(string Name, int Type)> Inputs { get; set; } = new();

    /// <summary>The results with their TensorFlow types.</summary>
    public List<(string Name, int Type)> Outputs { get; set; } = new();

    public List<TFNodeDef> Nodes { get; set; } = new();

    /// <summary>Which value each result is.</summary>
    public Dictionary<string, string> Returns { get; set; } = new(StringComparer.Ordinal);
}

/// <summary>
/// A single node in a TensorFlow graph.
/// </summary>
public class TFNodeDef
{
    public string Name { get; set; } = "";
    public string Op { get; set; } = "";
    public List<string> Inputs { get; set; } = new();
    public Dictionary<string, TFAttrValue> Attributes { get; set; } = new();

    /// <summary>Get an attribute as int, or default.</summary>
    public long GetAttrInt(string name, long defaultValue = 0) =>
        Attributes.TryGetValue(name, out var v) ? v.IntValue : defaultValue;

    /// <summary>Get an attribute as float, or default.</summary>
    public float GetAttrFloat(string name, float defaultValue = 0) =>
        Attributes.TryGetValue(name, out var v) ? v.FloatValue : defaultValue;

    /// <summary>Get an attribute as string, or default.</summary>
    public string GetAttrString(string name, string defaultValue = "") =>
        Attributes.TryGetValue(name, out var v) && v.StringValue != null ? v.StringValue : defaultValue;

    /// <summary>Get an attribute as bool, or default.</summary>
    public bool GetAttrBool(string name, bool defaultValue = false) =>
        Attributes.TryGetValue(name, out var v) ? v.BoolValue : defaultValue;

    /// <summary>Get a list of whole numbers (strides, a window), or null.</summary>
    public long[]? GetAttrInts(string name) =>
        Attributes.TryGetValue(name, out var v) ? v.Ints : null;

    /// <summary>Get a type attribute (a TensorFlow <c>DataType</c>), or default.</summary>
    public int GetAttrType(string name, int defaultValue = 0) =>
        Attributes.TryGetValue(name, out var v) && v.DataType != 0 ? v.DataType : defaultValue;

    /// <summary>Get shape attribute.</summary>
    public int[]? GetAttrShape(string name) =>
        Attributes.TryGetValue(name, out var v) ? v.Shape : null;
}

/// <summary>
/// Attribute value in a TF NodeDef.
/// </summary>
public class TFAttrValue
{
    public string? StringValue { get; set; }
    public long IntValue { get; set; }
    public float FloatValue { get; set; }
    public bool BoolValue { get; set; }

    /// <summary>A TensorFlow <c>DataType</c>: 1 = float32, 3 = int32, 9 = int64, 10 = bool, ...</summary>
    public int DataType { get; set; }

    /// <summary>A shape, with -1 for a dimension that is not known; null when not even their number is.</summary>
    public int[]? Shape { get; set; }

    public TFTensor? Tensor { get; set; }

    /// <summary>The name of a function of the file.</summary>
    public string? Function { get; set; }

    // lists
    public long[]? Ints { get; set; }
    public float[]? Floats { get; set; }
    public bool[]? Bools { get; set; }
    public string[]? Strings { get; set; }
    public int[]? Types { get; set; }
    public int[]?[]? Shapes { get; set; }
    public string[]? Functions { get; set; }
}

/// <summary>The value of a constant as the file has it.</summary>
public class TFTensor
{
    /// <summary>A TensorFlow <c>DataType</c>.</summary>
    public int DataType { get; set; }

    public int[] Shape { get; set; } = Array.Empty<int>();

    /// <summary>All values in little-endian form; empty when they stand in <see cref="Values"/>.</summary>
    public ReadOnlyMemory<byte> Content { get; set; }

    /// <summary>Values written one by one. TensorFlow leaves out the end of a constant whose last values are all the same: the last one goes on.</summary>
    public float[] Values { get; set; } = Array.Empty<float>();

    /// <summary>The values of a constant that is text.</summary>
    public string[] Texts { get; set; } = Array.Empty<string>();

    /// <summary>For a variable, where its checkpoint has it; whether <see cref="Content"/> has been read from there; and whether the conversion wanted to see the values before it was.</summary>
    internal TFCheckpointEntry? Stored { get; set; }
    internal bool Loaded { get; set; }
    internal bool Asked { get; set; }

    /// <summary>The number of values the shape has.</summary>
    public int Count
    {
        get
        {
            long n = 1; foreach (int d in Shape) if (d < 0 || (n *= d) > int.MaxValue) throw new InvalidDataException($"a TensorFlow constant of ({string.Join(",", Shape)})");
            return (int)n;
        }
    }

    /// <summary>Bytes of one value in <see cref="Content"/>, 0 for a type the library does not hold (text, complex numbers).</summary>
    internal static int BytesOf(int type) => type switch { 1 or 3 or 13 or 22 => 4, 2 or 9 or 23 => 8, 4 or 6 or 10 or 11 or 12 => 1, 5 or 14 or 15 or 16 or 17 or 19 => 2, _ => 0 };

    /// <summary>The values are complex numbers.</summary>
    internal bool Paired => DataType is 8 or 18;

    /// <summary>The values as real numbers, of a complex number the real and then the imaginary part. <paramref name="spread"/> counts, over all constants of a file, the values that a file did not write out.</summary>
    internal float[] Decode(ref long spread)
    {
        int each = Paired ? 2 : 1, n = checked(Count * each), type = DataType switch { 8 => 1, 18 => 2, var t => t }, size = BytesOf(type); if (Stored != null && !Loaded) { Asked = true; return new float[n]; }
        if (size == 0) throw new NotSupportedException($"a TensorFlow constant of the type {TypeName(DataType)}");
        if (Content.Length == 0)
        {
            if (Values.Length >= n) return Values.Length == n ? Values : Values[..n];
            // one value may stand for all, so a file of a few bytes can ask for any amount of memory
            if ((spread += n) > MostSpread) throw new InvalidDataException($"TensorFlow constants written with fewer values than they have come to {spread:N0} values, and {MostSpread:N0} are allowed");
            var all = new float[n]; Values.CopyTo(all, 0); if (Values.Length > 0) for (int i = Values.Length; i < n; i++) all[i] = i < each ? 0 : all[i - each]; return all;
        }
        if (Content.Length != (long)n * size) throw new InvalidDataException($"a TensorFlow constant of ({string.Join(",", Shape)}) with {Content.Length} bytes");
        var y = new float[n]; var x = Content.Span;
        for (int i = 0; i < n; i++)
        {
            var v = x.Slice(i * size, size);
            y[i] = type switch
            {
                1 => BinaryPrimitives.ReadSingleLittleEndian(v), 2 => (float)BinaryPrimitives.ReadDoubleLittleEndian(v), 3 or 13 => BinaryPrimitives.ReadInt32LittleEndian(v), 4 or 12 => v[0], 6 or 11 => (sbyte)v[0], 10 => v[0] != 0 ? 1 : 0,
                5 or 15 => BinaryPrimitives.ReadInt16LittleEndian(v), 16 or 17 => BinaryPrimitives.ReadUInt16LittleEndian(v), 9 => BinaryPrimitives.ReadInt64LittleEndian(v), 22 => BinaryPrimitives.ReadUInt32LittleEndian(v),
                23 => BinaryPrimitives.ReadUInt64LittleEndian(v), 14 => BitConverter.UInt32BitsToSingle((uint)BinaryPrimitives.ReadUInt16LittleEndian(v) << 16), _ => (float)BinaryPrimitives.ReadHalfLittleEndian(v),
            };
        }
        return y;
    }

    private const long MostSpread = 1L << 26;

    internal static string TypeName(int type) => type switch
    {
        1 => "float32", 2 => "float64", 3 => "int32", 4 => "uint8", 5 => "int16", 6 => "int8", 7 => "string", 8 => "complex64", 9 => "int64", 10 => "bool", 11 => "qint8", 12 => "quint8", 13 => "qint32", 14 => "bfloat16", 15 => "qint16", 16 => "quint16",
        17 => "uint16", 18 => "complex128", 19 => "float16", 20 => "resource", 21 => "variant", 22 => "uint32", 23 => "uint64", _ => $"number {type}",
    };
}
