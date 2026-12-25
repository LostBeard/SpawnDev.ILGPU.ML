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
        long elements = 1; int length = Buffers[tensor.BufferIndex].DataLength;
        foreach (int d in tensor.Shape) { if (d <= 0) return 0; elements = Math.Min(elements * d, int.MaxValue); }
        if (tensor.SparsityOffset == 0 && BytesOf(tensor.Type, elements) > length) throw new InvalidDataException($"TFLite: tensor '{tensor.Name}' of ({string.Join(",", tensor.Shape)}) has {length} bytes");
        return (int)elements;
    }

    /// <summary>Bytes that <paramref name="elements"/> values take in the file; 0 for the types <see cref="GetTensorData"/> does not read.</summary>
    internal static long BytesOf(TFLiteTensorType type, long elements) => type switch
    {
        TFLiteTensorType.Int64 or TFLiteTensorType.UInt64 or TFLiteTensorType.Float64 => 8 * elements,
        TFLiteTensorType.Float32 or TFLiteTensorType.Int32 or TFLiteTensorType.UInt32 => 4 * elements,
        TFLiteTensorType.Float16 or TFLiteTensorType.BFloat16 or TFLiteTensorType.Int16 or TFLiteTensorType.UInt16 => 2 * elements,
        TFLiteTensorType.Int8 or TFLiteTensorType.UInt8 or TFLiteTensorType.Bool => elements,
        TFLiteTensorType.Int4 or TFLiteTensorType.UInt4 => (elements + 1) / 2,
        TFLiteTensorType.Int2 => (elements + 3) / 4,
        _ => 0,
    };

    /// <summary>Whether the tensor's integers stand for real numbers, <c>(q - zero point) * scale</c>. The graph computes with the real numbers.</summary>
    internal static bool IsQuantized(TFLiteTensor tensor) => tensor.Quantization?.Scale is { Length: > 0 } && tensor.Type is TFLiteTensorType.Int8 or TFLiteTensorType.UInt8 or TFLiteTensorType.Int16 or TFLiteTensorType.Int32
        or TFLiteTensorType.Int64 or TFLiteTensorType.UInt16 or TFLiteTensorType.Int4 or TFLiteTensorType.UInt4 or TFLiteTensorType.Int2;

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
        int elements = ConstantElements(tensor), size = (int)BytesOf(tensor.Type, elements);
        if (elements == 0 || size == 0) return null;
        int offset = Buffers[tensor.BufferIndex].DataOffset;
        if (tensor.SparsityOffset != 0)
        {
            int stored = Buffers[tensor.BufferIndex].DataLength; var bytes = Sparse != null ? Sparse.Read(offset, stored) : RawData;
            return Decode(tensor, TFLiteSparseWeights.Dense(Reader, tensor, bytes, Sparse != null ? 0 : offset, stored), 0, elements);
        }
        return Sparse != null ? Decode(tensor, Sparse.Read(offset, size), 0, elements) : Decode(tensor, RawData, offset, elements);
    }

    /// <summary>A constant's stored bytes (at <paramref name="offset"/> of <paramref name="raw"/>) as floats: real numbers where the tensor is quantized, each channel with its own scale.</summary>
    internal static float[]? Decode(TFLiteTensor tensor, byte[] raw, int offset, int elements)
    {
        if (BytesOf(tensor.Type, elements) == 0) return null;
        var result = new float[elements]; var bytes = raw.AsSpan(offset, (int)BytesOf(tensor.Type, elements));
        switch (tensor.Type)
        {
            case TFLiteTensorType.Float32: Buffer.BlockCopy(raw, offset, result, 0, elements * 4); return result;
            case TFLiteTensorType.Float16: for (int i = 0; i < elements; i++) result[i] = HalfToFloat(BitConverter.ToUInt16(bytes[(2 * i)..])); return result;
            case TFLiteTensorType.BFloat16: for (int i = 0; i < elements; i++) result[i] = BitConverter.Int32BitsToSingle(BitConverter.ToUInt16(bytes[(2 * i)..]) << 16); return result;
            case TFLiteTensorType.Float64: for (int i = 0; i < elements; i++) result[i] = (float)BitConverter.ToDouble(bytes[(8 * i)..]); return result;
        }
        var type = tensor.Type;
        static long Whole(TFLiteTensorType type, ReadOnlySpan<byte> bytes, int i) => type switch
        {
            TFLiteTensorType.Int8 => (sbyte)bytes[i], TFLiteTensorType.UInt8 => bytes[i], TFLiteTensorType.Bool => bytes[i] != 0 ? 1 : 0,
            TFLiteTensorType.Int16 => BitConverter.ToInt16(bytes[(2 * i)..]), TFLiteTensorType.UInt16 => BitConverter.ToUInt16(bytes[(2 * i)..]),
            TFLiteTensorType.Int32 => BitConverter.ToInt32(bytes[(4 * i)..]), TFLiteTensorType.UInt32 => BitConverter.ToUInt32(bytes[(4 * i)..]),
            TFLiteTensorType.Int64 => BitConverter.ToInt64(bytes[(8 * i)..]), TFLiteTensorType.UInt64 => (long)Math.Min(BitConverter.ToUInt64(bytes[(8 * i)..]), long.MaxValue),
            // several to a byte, the low bits first
            TFLiteTensorType.Int4 => (sbyte)(bytes[i / 2] << (4 - 4 * (i & 1))) >> 4, TFLiteTensorType.UInt4 => bytes[i / 2] >> (4 * (i & 1)) & 15,
            _ => (sbyte)(bytes[i / 4] << (6 - 2 * (i & 3))) >> 6,       // Int2
        };
        if (!IsQuantized(tensor)) { for (int i = 0; i < elements; i++) result[i] = Whole(type, bytes, i); return result; }
        float[] scale = tensor.Quantization!.Scale!; var zero = tensor.Quantization.ZeroPoint; int axis = tensor.Quantization.Dimension, channels = 1, inner = elements;
        if (scale.Length > 1)
        {
            if (axis < 0 || axis >= tensor.Shape.Length || tensor.Shape[axis] != scale.Length) throw new InvalidDataException($"TFLite: '{tensor.Name}' of ({string.Join(",", tensor.Shape)}) has {scale.Length} scales for dimension {axis}");
            channels = scale.Length; inner = 1; for (int d = axis + 1; d < tensor.Shape.Length; d++) inner *= tensor.Shape[d];
        }
        for (int i = 0; i < elements; i++) { int c = i / inner % channels; result[i] = (Whole(type, bytes, i) - (zero != null && zero.Length > 0 ? zero[zero.Length > c ? c : 0] : 0)) * scale[c]; }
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

    /// <summary>Where the file says which of the values it has, when it leaves out zeros; else 0.</summary>
    internal int SparsityOffset { get; set; }

    /// <summary>A value an operator keeps from one run of the interpreter to the next, such as the state of a recurrent layer.</summary>
    public bool IsVariable { get; set; }
}

public class TFLiteOperator
{
    public int OpcodeIndex { get; set; }
    public int[] Inputs { get; set; } = Array.Empty<int>();
    public int[] Outputs { get; set; } = Array.Empty<int>();
    public byte BuiltinOptionsType { get; set; }
    public int BuiltinOptionsOffset { get; set; }

    /// <summary>Where the options of a custom operator stand in the file (a vector of bytes), or 0.</summary>
    public int CustomOptionsOffset { get; set; }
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

    /// <summary>The dimension the scales belong to, when there are several.</summary>
    public int Dimension { get; set; }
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
    Resource = 13,
    Variant = 14,
    UInt32 = 15,
    UInt16 = 16,
    Int4 = 17,
    BFloat16 = 18,
    Int2 = 19,
    UInt4 = 20,
}
