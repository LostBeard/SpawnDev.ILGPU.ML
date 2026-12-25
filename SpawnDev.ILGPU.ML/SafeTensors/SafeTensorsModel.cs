namespace SpawnDev.ILGPU.ML.SafeTensors;

/// <summary>
/// Parsed SafeTensors file.
/// Contains tensor metadata and raw data for weight extraction.
/// SafeTensors is weights-only — graph construction requires a config.json (architecture).
/// </summary>
public class SafeTensorsFile
{
    public SafeTensorInfo[] Tensors { get; set; } = Array.Empty<SafeTensorInfo>();

    /// <summary>Check if a tensor with the given name exists.</summary>
    public bool HasTensor(string name)
    {
        var names = _names;
        if (names == null || !ReferenceEquals(names.Item1, Tensors)) _names = names = Tuple.Create(Tensors, Tensors.Select(t => t.Name).ToHashSet());
        return names.Item2.Contains(name);
    }
    private Tuple<SafeTensorInfo[], HashSet<string>>? _names;
    public Dictionary<string, object> Metadata { get; set; } = new();
    public byte[] RawData { get; set; } = Array.Empty<byte>();
    /// <summary>Offset of tensor data section within RawData (after header).</summary>
    public long DataOffset { get; set; }

    /// <summary>Get tensor data as float32 (converts from stored dtype).</summary>
    public float[]? GetTensorFloat32(SafeTensorInfo tensor)
    {
        long elements = tensor.Shape.Aggregate(1L, (a, b) => a * b);
        if (elements <= 0) return null;

        return tensor.DType switch
        {
            "F32" => ReadF32(tensor),
            "F16" => ReadF16(tensor),
            "BF16" => ReadBF16(tensor),
            "F64" => ReadF64(tensor),
            "I32" => ReadI32AsFloat(tensor),
            "I16" => ReadI16AsFloat(tensor),
            "I8" => ReadI8AsFloat(tensor),
            "U8" => ReadU8AsFloat(tensor),
            "I64" => ReadI64AsFloat(tensor),
            "BOOL" => ReadBoolAsFloat(tensor),
            "U16" => ReadU16AsFloat(tensor),
            "U32" => ReadU32AsFloat(tensor),
            "F8_E4M3" => ReadF8(tensor, E4M3),
            "F8_E5M2" => ReadF8(tensor, b => (float)BitConverter.UInt16BitsToHalf((ushort)(b << 8))),       // the upper half of an F16
            _ => null
        };
    }

    /// <summary>Extract all tensors as a name → float[] dictionary.</summary>
    public Dictionary<string, float[]> ExtractAllWeights()
    {
        var weights = new Dictionary<string, float[]>();
        foreach (var tensor in Tensors)
        {
            var data = GetTensorFloat32(tensor);
            if (data != null)
                weights[tensor.Name] = data;
        }
        return weights;
    }

    /// <summary>Get tensor shapes as a name → int[] dictionary (for ModelGraph.Initializers).</summary>
    public Dictionary<string, int[]> GetShapes()
    {
        var shapes = new Dictionary<string, int[]>();
        foreach (var tensor in Tensors)
            shapes[tensor.Name] = tensor.Shape;
        return shapes;
    }

    /// <summary>Get the raw data bytes for a tensor (handles multi-shard models).</summary>
    private byte[] GetData(SafeTensorInfo t) => t.ShardData ?? RawData;
    private static long GetDataStart(SafeTensorInfo t) => t.DataOffset;      // counted from the start of those bytes, header included, in a shard as well

    private float[] ReadF32(SafeTensorInfo t)
    {
        int count = (int)(t.DataLength / 4);
        var result = new float[count];
        Buffer.BlockCopy(GetData(t), (int)GetDataStart(t), result, 0, count * 4);
        return result;
    }

    private float[] ReadF16(SafeTensorInfo t)
    {
        int count = (int)(t.DataLength / 2);
        var result = new float[count];
        for (int i = 0; i < count; i++)
            result[i] = (float)BitConverter.ToHalf(GetData(t), (int)GetDataStart(t) + i * 2);
        return result;
    }

    private float[] ReadBF16(SafeTensorInfo t)
    {
        int count = (int)(t.DataLength / 2);
        var result = new float[count];
        for (int i = 0; i < count; i++)     // the upper half of an F32
            result[i] = BitConverter.UInt32BitsToSingle((uint)BitConverter.ToUInt16(GetData(t), (int)GetDataStart(t) + i * 2) << 16);
        return result;
    }

    private float[] ReadF8(SafeTensorInfo t, Func<byte, float> decode)
    {
        var bytes = GetData(t).AsSpan((int)GetDataStart(t), (int)t.DataLength);
        var result = new float[bytes.Length];
        for (int i = 0; i < result.Length; i++) result[i] = decode(bytes[i]);
        return result;
    }

    /// <summary>F8_E4M3 as PyTorch and ONNX define it (float8_e4m3fn): exponent bias 7, no infinities, NaN only with every bit set.</summary>
    private static float E4M3(byte b)
    {
        int exponent = (b >> 3) & 15, mantissa = b & 7;
        float value = (b & 0x7F) == 0x7F ? float.NaN : exponent == 0 ? mantissa / 512f : MathF.ScaleB(1f + mantissa / 8f, exponent - 7);
        return (b & 0x80) != 0 ? -value : value;
    }

    private float[] ReadF64(SafeTensorInfo t)
    {
        int count = (int)(t.DataLength / 8);
        var result = new float[count];
        for (int i = 0; i < count; i++)
            result[i] = (float)BitConverter.ToDouble(GetData(t), (int)GetDataStart(t) + i * 8);
        return result;
    }

    private float[] ReadI32AsFloat(SafeTensorInfo t)
    {
        int count = (int)(t.DataLength / 4);
        var result = new float[count];
        for (int i = 0; i < count; i++)
            result[i] = BitConverter.ToInt32(GetData(t), (int)GetDataStart(t) + i * 4);
        return result;
    }

    private float[] ReadI16AsFloat(SafeTensorInfo t)
    {
        int count = (int)(t.DataLength / 2);
        var result = new float[count];
        for (int i = 0; i < count; i++)
            result[i] = BitConverter.ToInt16(GetData(t), (int)GetDataStart(t) + i * 2);
        return result;
    }

    private float[] ReadI8AsFloat(SafeTensorInfo t)
    {
        int count = (int)t.DataLength;
        var result = new float[count];
        for (int i = 0; i < count; i++)
            result[i] = (sbyte)GetData(t)[(int)GetDataStart(t) + i];
        return result;
    }

    private float[] ReadU8AsFloat(SafeTensorInfo t)
    {
        int count = (int)t.DataLength;
        var result = new float[count];
        for (int i = 0; i < count; i++)
            result[i] = GetData(t)[(int)GetDataStart(t) + i];
        return result;
    }

    private float[] ReadI64AsFloat(SafeTensorInfo t)
    {
        int count = (int)(t.DataLength / 8);
        var result = new float[count];
        for (int i = 0; i < count; i++)
            result[i] = BitConverter.ToInt64(GetData(t), (int)GetDataStart(t) + i * 8);
        return result;
    }

    private float[] ReadBoolAsFloat(SafeTensorInfo t)
    {
        int count = (int)t.DataLength;
        var result = new float[count];
        for (int i = 0; i < count; i++)
            result[i] = GetData(t)[(int)GetDataStart(t) + i] != 0 ? 1f : 0f;
        return result;
    }

    private float[] ReadU16AsFloat(SafeTensorInfo t)
    {
        int count = (int)(t.DataLength / 2);
        var result = new float[count];
        for (int i = 0; i < count; i++)
            result[i] = BitConverter.ToUInt16(GetData(t), (int)GetDataStart(t) + i * 2);
        return result;
    }

    private float[] ReadU32AsFloat(SafeTensorInfo t)
    {
        int count = (int)(t.DataLength / 4);
        var result = new float[count];
        for (int i = 0; i < count; i++)
            result[i] = BitConverter.ToUInt32(GetData(t), (int)GetDataStart(t) + i * 4);
        return result;
    }
}

/// <summary>Describes a single tensor in a SafeTensors file.</summary>
public class SafeTensorInfo
{
    public string Name { get; set; } = "";
    public string DType { get; set; } = "F32";
    public int[] Shape { get; set; } = Array.Empty<int>();
    public long DataOffset { get; set; }
    public long DataLength { get; set; }
    /// <summary>For multi-shard models: the shard's raw data bytes. Null for single-file models.</summary>
    public byte[]? ShardData { get; set; }
    /// <summary>For multi-shard models: offset of tensor data section in ShardData.</summary>
    public long ShardDataOffset { get; set; }
}
