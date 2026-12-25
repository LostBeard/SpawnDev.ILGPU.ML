namespace SpawnDev.ILGPU.ML.TFLite;

/// <summary>
/// Parsed TFLite model structure.
/// </summary>
public class TFLiteModel
{
    public int Version { get; set; }
    public string Description { get; set; } = "";
    public TFLiteOperatorCode[] OperatorCodes { get; set; } = Array.Empty<TFLiteOperatorCode>();
    public TFLiteSubGraph[] Subgraphs { get; set; } = Array.Empty<TFLiteSubGraph>();
    public TFLiteBuffer[] Buffers { get; set; } = Array.Empty<TFLiteBuffer>();

    /// <summary>Raw model bytes — buffers reference offsets into this.</summary>
    public byte[] RawData { get; set; } = Array.Empty<byte>();

    /// <summary>The file, when it is read in parts (then <see cref="RawData"/> is empty).</summary>
    internal SparseFile? Sparse { get; set; }

    /// <summary>A reader over the file, however it is held.</summary>
    internal FlatBufferReader Reader => _reader ??= Sparse != null ? new FlatBufferReader(Sparse) : new FlatBufferReader(RawData);      // one for the model: it counts what is read over and over
    private FlatBufferReader? _reader;

    /// <summary>Elements of a constant, 0 when it has no data or no shape. A shape of more values than its data has is refused.</summary>
    internal int ConstantElements(TFLiteTensor tensor)
    {
        if (tensor.BufferIndex < 0 || tensor.BufferIndex >= Buffers.Length || Buffers[tensor.BufferIndex].DataLength == 0) return 0;
        long elements = 1; int size = BytesPerElement(tensor.Type), length = Buffers[tensor.BufferIndex].DataLength;
        foreach (int d in tensor.Shape) { if (d <= 0) return 0; elements = Math.Min(elements * d, int.MaxValue); }
        if (elements * size > length) throw new InvalidDataException($"TFLite: tensor '{tensor.Name}' of ({string.Join(",", tensor.Shape)}) has {length} bytes");
        return (int)elements;
    }

    /// <summary>Bytes an element takes in the file; 0 for the types <see cref="GetTensorData"/> does not read.</summary>
    internal static int BytesPerElement(TFLiteTensorType type) => type switch
    {
        TFLiteTensorType.Float32 or TFLiteTensorType.Int32 => 4,
        TFLiteTensorType.Float16 => 2,
        TFLiteTensorType.Int8 or TFLiteTensorType.UInt8 => 1,
        _ => 0,
    };

    /// <summary>Get the operator name for an opcode index.</summary>
    public string GetOperatorName(int opcodeIndex)
    {
        if (opcodeIndex < 0 || opcodeIndex >= OperatorCodes.Length) return $"unknown_{opcodeIndex}";
        var oc = OperatorCodes[opcodeIndex];
        if (!string.IsNullOrEmpty(oc.CustomCode)) return $"CUSTOM:{oc.CustomCode}";
        return TFLiteBuiltinOps.GetName(oc.BuiltinCode);
    }

    /// <summary>Get tensor buffer data as a float array (handles quantization).</summary>
    public float[]? GetTensorData(TFLiteTensor tensor)
    {
        int elements = ConstantElements(tensor), size = BytesPerElement(tensor.Type);
        if (elements == 0 || size == 0) return null;
        int offset = Buffers[tensor.BufferIndex].DataOffset;
        return Sparse != null ? Decode(tensor, Sparse.Read(offset, elements * size), 0, elements) : Decode(tensor, RawData, offset, elements);
    }

    /// <summary>A constant's stored bytes (at <paramref name="offset"/> of <paramref name="raw"/>) as floats.</summary>
    internal static float[]? Decode(TFLiteTensor tensor, byte[] raw, int offset, int elements) => tensor.Type switch
    {
        TFLiteTensorType.Float32 => ReadFloat32Buffer(raw, offset, elements),
        TFLiteTensorType.Float16 => ReadFloat16Buffer(raw, offset, elements),
        TFLiteTensorType.Int8 => DequantizeInt8(raw, offset, tensor, elements),
        TFLiteTensorType.UInt8 => DequantizeUInt8(raw, offset, tensor, elements),
        TFLiteTensorType.Int32 => ReadInt32AsFloat(raw, offset, elements),
        _ => null
    };

    private static float[] ReadFloat32Buffer(byte[] raw, int offset, int count)
    {
        var result = new float[count];
        Buffer.BlockCopy(raw, offset, result, 0, count * 4);
        return result;
    }

    private static float[] ReadFloat16Buffer(byte[] raw, int offset, int count)
    {
        var result = new float[count];
        for (int i = 0; i < count; i++)
        {
            ushort fp16 = (ushort)(raw[offset + i * 2] | (raw[offset + i * 2 + 1] << 8));
            result[i] = HalfToFloat(fp16);
        }
        return result;
    }

    private static float[] DequantizeInt8(byte[] raw, int offset, TFLiteTensor tensor, int count)
    {
        var result = new float[count];
        float scale = tensor.Quantization?.Scale?.Length > 0 ? tensor.Quantization.Scale[0] : 1f;
        long zp = tensor.Quantization?.ZeroPoint?.Length > 0 ? tensor.Quantization.ZeroPoint[0] : 0;
        for (int i = 0; i < count; i++)
            result[i] = ((sbyte)raw[offset + i] - zp) * scale;
        return result;
    }

    private static float[] DequantizeUInt8(byte[] raw, int offset, TFLiteTensor tensor, int count)
    {
        var result = new float[count];
        float scale = tensor.Quantization?.Scale?.Length > 0 ? tensor.Quantization.Scale[0] : 1f / 255f;
        long zp = tensor.Quantization?.ZeroPoint?.Length > 0 ? tensor.Quantization.ZeroPoint[0] : 0;
        for (int i = 0; i < count; i++)
            result[i] = (raw[offset + i] - zp) * scale;
        return result;
    }

    private static float[] ReadInt32AsFloat(byte[] raw, int offset, int count)
    {
        var result = new float[count];
        for (int i = 0; i < count; i++)
            result[i] = BitConverter.ToInt32(raw, offset + i * 4);
        return result;
    }

    private static float HalfToFloat(ushort h) => (float)BitConverter.UInt16BitsToHalf(h);   // every value, subnormals included (until 12-17 those became 0)
}

public class TFLiteSubGraph
{
    public string Name { get; set; } = "";
    public TFLiteTensor[] Tensors { get; set; } = Array.Empty<TFLiteTensor>();
    public int[] Inputs { get; set; } = Array.Empty<int>();
    public int[] Outputs { get; set; } = Array.Empty<int>();
    public TFLiteOperator[] Operators { get; set; } = Array.Empty<TFLiteOperator>();
}

public class TFLiteTensor
{
    public string Name { get; set; } = "";
    public int[] Shape { get; set; } = Array.Empty<int>();
    public TFLiteTensorType Type { get; set; }
    public int BufferIndex { get; set; }
    public TFLiteQuantization? Quantization { get; set; }
}

public class TFLiteOperator
{
    public int OpcodeIndex { get; set; }
    public int[] Inputs { get; set; } = Array.Empty<int>();
    public int[] Outputs { get; set; } = Array.Empty<int>();
    public byte BuiltinOptionsType { get; set; }
    public int BuiltinOptionsOffset { get; set; }
}

public class TFLiteOperatorCode
{
    public int BuiltinCode { get; set; }
    public string CustomCode { get; set; } = "";
    public int Version { get; set; } = 1;
}

public class TFLiteBuffer
{
    public int DataOffset { get; set; }
    public int DataLength { get; set; }
}

public class TFLiteQuantization
{
    public float[]? Scale { get; set; }
    public long[]? ZeroPoint { get; set; }
}

/// <summary>
/// TFLite tensor data types.
/// </summary>
public enum TFLiteTensorType : byte
{
    Float32 = 0,
    Float16 = 1,
    Int32 = 2,
    UInt8 = 3,
    Int64 = 4,
    String = 5,
    Bool = 6,
    Int16 = 7,
    Complex64 = 8,
    Int8 = 9,
    Float64 = 10,
    Complex128 = 11,
    UInt64 = 12,
    UInt32 = 14,
    UInt16 = 15,
    Int4 = 16,
}
