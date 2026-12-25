namespace SpawnDev.ILGPU.ML.Onnx;

/// <summary>
/// Minimal ONNX data model classes for inference.
/// Only includes fields needed to load and execute models.
/// </summary>

/// <summary>Top-level ONNX model container.</summary>
public class OnnxModelProto
{
    public long IrVersion { get; set; }
    public OnnxGraphProto Graph { get; set; } = new();
    public List<OnnxOpsetImport> OpsetImports { get; set; } = new();
    public string ProducerName { get; set; } = "";
    public string ProducerVersion { get; set; } = "";
    public string Domain { get; set; } = "";
    public long ModelVersion { get; set; }
    public string DocString { get; set; } = "";
}

/// <summary>The computation graph containing nodes, weights, and I/O specs.</summary>
public class OnnxGraphProto
{
    public string Name { get; set; } = "";
    public List<OnnxNodeProto> Nodes { get; set; } = new();
    public List<OnnxTensorProto> Initializers { get; set; } = new();
    public List<OnnxValueInfoProto> Inputs { get; set; } = new();
    public List<OnnxValueInfoProto> Outputs { get; set; } = new();
    public List<OnnxValueInfoProto> ValueInfo { get; set; } = new();

    /// <summary>
    /// Rewrite every Constant that carries its value as <c>value_int</c>, <c>value_ints</c>, <c>value_float</c> or
    /// <c>value_floats</c> into the equivalent <c>value</c> tensor (INT64 / FLOAT; scalar for the singular forms, 1-D for
    /// the plural). The loader, the optimizer and the compiler only read <c>value</c>: these Constants silently produced
    /// NOTHING (GraphOptimizer's note), and RaCo-ALIKED's patch Reshape target Concat([n], value_ints [3], [42], [42])
    /// lost its spatial dims ([532480,12,-3,-3], "Slice crashed" at load, 2026-09-30). Called by both parsers.
    /// </summary>
    public void NormalizeAttributeConstants()
    {
        foreach (var node in Nodes)
        {
            if (node.OpType != "Constant" || node.Attributes.Any(a => a.Name == "value" && a.T != null)) continue;
            OnnxTensorProto? t = null;
            foreach (var a in node.Attributes)
            {
                switch (a.Name)
                {
                    case "value_int": t = new OnnxTensorProto { DataType = 7, Dims = Array.Empty<long>(), Int64Data = new[] { a.I } }; break;
                    case "value_ints": t = new OnnxTensorProto { DataType = 7, Dims = new long[] { a.Ints?.Length ?? 0 }, Int64Data = a.Ints ?? Array.Empty<long>() }; break;
                    case "value_float": t = new OnnxTensorProto { DataType = 1, Dims = Array.Empty<long>(), FloatData = new[] { a.F } }; break;
                    case "value_floats": t = new OnnxTensorProto { DataType = 1, Dims = new long[] { a.Floats?.Length ?? 0 }, FloatData = a.Floats ?? Array.Empty<float>() }; break;
                }
                if (t != null) break;
            }
            if (t == null) continue;
            t.Name = node.Outputs.Count > 0 ? node.Outputs[0] : "";
            node.Attributes.RemoveAll(a => a.Name is "value_int" or "value_ints" or "value_float" or "value_floats");
            node.Attributes.Add(new OnnxAttributeProto { Name = "value", Type = OnnxAttributeType.TENSOR, T = t });
        }
    }
}

/// <summary>A single operation (node) in the graph.</summary>
public class OnnxNodeProto
{
    public List<string> Inputs { get; set; } = new();
    public List<string> Outputs { get; set; } = new();
    public string Name { get; set; } = "";
    public string OpType { get; set; } = "";
    public string Domain { get; set; } = "";
    public List<OnnxAttributeProto> Attributes { get; set; } = new();
}

/// <summary>A tensor (weight/initializer) in the graph.</summary>
public class OnnxTensorProto
{
    public string Name { get; set; } = "";
    public long[] Dims { get; set; } = Array.Empty<long>();
    public int DataType { get; set; }

    /// <summary>A shallow copy under another name (the data arrays and stream offsets are shared, not copied).</summary>
    internal OnnxTensorProto CloneWithName(string name)
    {
        var c = (OnnxTensorProto)MemberwiseClone();
        c.Name = name;
        return c;
    }

    /// <summary>Raw tensor data (most common storage format). Little-endian, fixed-width.</summary>
    public byte[]? RawData { get; set; }

    /// <summary>Zero-copy reference into source bytes — avoids 147MB+ allocation for large tensors.
    /// When set, RawData is null and data should be read from RawDataSource[RawDataOffset..+RawDataLength].</summary>
    public byte[]? RawDataSource { get; set; }
    public int RawDataOffset { get; set; }
    public int RawDataLength { get; set; }

    /// <summary>Streaming-load reference: when &gt;= 0, this tensor's raw_data lives at this absolute byte
    /// offset in the LOAD STREAM (length = <see cref="RawDataLength"/>), and is NOT held in memory. The
    /// streaming loader seeks here and uploads the bytes to the GPU in chunks. Set by the streaming ONNX
    /// parser (<see cref="OnnxParser.ParseFromStreamAsync"/>); -1 means data is inline (RawData / *Data).</summary>
    public long RawDataStreamOffset { get; set; } = -1;

    /// <summary>Float data (packed repeated float, proto field 4). Used when raw_data is absent.</summary>
    public float[]? FloatData { get; set; }

    /// <summary>Int32 data (packed repeated int32, proto field 5). Also stores int8/uint8/fp16.</summary>
    public int[]? Int32Data { get; set; }

    /// <summary>Int64 data (packed repeated int64, proto field 7).</summary>
    public long[]? Int64Data { get; set; }

    /// <summary>Double data (packed repeated double, proto field 10).</summary>
    public double[]? DoubleData { get; set; }

    /// <summary>External data key-value pairs (for models with separate weight files).</summary>
    public Dictionary<string, string>? ExternalData { get; set; }

    /// <summary>0=DEFAULT (data in this message), 1=EXTERNAL (data in separate file).</summary>
    public int DataLocation { get; set; }

    /// <summary>Total number of elements (product of dims). Scalar (Dims=[]) = 1 element per ONNX spec. Dims that no tensor has (negative, or more than a long can count) are refused.</summary>
    public long ElementCount
    {
        get
        {
            long n = 1; foreach (long d in Dims) n = d >= 0 && (d == 0 || n <= long.MaxValue / d) ? n * d : throw new InvalidDataException($"ONNX: tensor '{Name}' of ({string.Join(",", Dims)})");
            return n;
        }
    }

    /// <summary>The dims as the loader uses them. More values than an array can hold are refused, or their product would wrap around to a small one.</summary>
    internal int[] Shape() => ElementCount <= int.MaxValue && Dims.All(d => d <= int.MaxValue) ? Dims.Select(d => (int)d).ToArray() : throw new InvalidDataException($"ONNX: tensor '{Name}' of ({string.Join(",", Dims)})");

    /// <summary>How many texts the tensor holds (string_data; only counted).</summary>
    internal int TextCount { get; set; }

    /// <summary>
    /// Resolve external data by reading from the external data file bytes.
    /// After calling this, the tensor behaves like a normal embedded tensor.
    /// </summary>
    public void ResolveExternalData(byte[] externalDataBytes)
    {
        if (DataLocation != 1 || ExternalData == null) return;
        long offset = ExternalData.TryGetValue("offset", out var o) && long.TryParse(o, out var ov) ? ov : 0;
        long length = ExternalData.TryGetValue("length", out var l) && long.TryParse(l, out var lv) ? lv : 0;
        if (length == 0)
            length = GetByteCount(DataType, ElementCount);
        if (length <= 0 || offset < 0 || length > externalDataBytes.Length - offset) return;
        RawData = new byte[length];
        Buffer.BlockCopy(externalDataBytes, (int)offset, RawData, 0, (int)length);
        DataLocation = 0;
    }

    /// <summary>Bytes per element for a given ONNX data type.</summary>
    internal static int GetBytesPerElement(int dataType) => dataType switch
    {
        1 => 4,   // FLOAT
        2 => 1,   // UINT8
        3 => 1,   // INT8
        5 => 2,   // INT16
        6 => 4,   // INT32
        7 => 8,   // INT64
        9 => 1,   // BOOL
        10 => 2,  // FLOAT16
        11 => 8,  // DOUBLE
        12 => 4,  // UINT32
        16 => 2,  // BFLOAT16
        4 => 2,   // UINT16
        13 => 8,  // UINT64
        17 => 1,  // FLOAT8E4M3FN
        18 => 1,  // FLOAT8E4M3FNUZ
        19 => 1,  // FLOAT8E5M2
        20 => 1,  // FLOAT8E5M2FNUZ
        // ⚠️ Defaulting an UNKNOWN dtype to 4 is load-bearing and dangerous: ToFloatArray computes
        // expectedBytes from this, and a wrong size makes raw_data look SHORT, which used to skip the
        // decode and return an ALL-ZERO tensor silently. The throw in ToFloatArray now catches that, but
        // any new dtype belongs in this map first.
        _ => 4,   // Default to float32 size
    };

    /// <summary>Bits of a value of the types stored several to a byte, the first in the lowest bits: 4 for UINT4 (21) and INT4 (22), 2 for UINT2 (25) and INT2 (26). 0: whole bytes.</summary>
    private static int PackedBits(int dataType) => dataType switch { 21 or 22 => 4, 25 or 26 => 2, _ => 0 };
    /// <summary>The bytes of the tensor's data as a file stores it.</summary>
    internal long ByteCount => GetByteCount(DataType, ElementCount);

    /// <summary>The data as a file stores it, of the types whose values take a byte at most (small ones stand in a list of numbers) and the float types.</summary>
    internal byte[] Bytes()
    {
        int count = checked((int)ByteCount);
        if (RawData is { } raw && raw.Length >= count) return raw.Length == count ? raw : raw[..count];
        if (RawDataSource != null && RawDataLength >= count) return RawDataSource.AsSpan(RawDataOffset, count).ToArray();
        var bytes = new byte[count];
        if (FloatData != null && DataType == OnnxDataType.FLOAT && FloatData.Length * 4L == count) Buffer.BlockCopy(FloatData, 0, bytes, 0, count);
        else if (Int32Data != null && DataType == OnnxDataType.FLOAT16 && Int32Data.Length * 2L == count) for (int i = 0; i < Int32Data.Length; i++) BitConverter.TryWriteBytes(bytes.AsSpan(2 * i), (ushort)Int32Data[i]);
        else if (Int32Data != null && Int32Data.Length == count) for (int i = 0; i < count; i++) bytes[i] = (byte)Int32Data[i];
        else if (count > 0) throw new InvalidDataException($"ONNX: tensor '{Name}' of ({string.Join(",", Dims)}) does not hold its {count} bytes");
        return bytes;
    }

    private static long GetByteCount(int dataType, long elements) => PackedBits(dataType) is > 0 and int bits ? (elements * bits + 7) / 8 : elements * GetBytesPerElement(dataType);

    /// <summary>
    /// Get the tensor data as a float array, converting from the stored format.
    /// Handles: raw_data (FLOAT, FLOAT16), float_data, int32_data (FLOAT16 packed).
    /// </summary>
    public float[] ToFloatArray()
    {
        if (ElementCount > int.MaxValue) throw new InvalidDataException($"ONNX: tensor '{Name}' of ({string.Join(",", Dims)})");
        int count = (int)ElementCount;
        if (count == 0) return Array.Empty<float>();

        // Resolve raw data — either direct or zero-copy reference
        var rawData = RawData;
        if (rawData == null && RawDataSource != null && RawDataLength > 0)
        {
            rawData = new byte[RawDataLength];
            Buffer.BlockCopy(RawDataSource, RawDataOffset, rawData, 0, RawDataLength);
        }

        // raw_data is the most common format — but validate byte count matches
        // DataType × ElementCount. Some ONNX models (PyTorch exported) have garbage
        // in the raw_data field of embedded Constant tensors (leftover protobuf bytes).
        long expectedBytes = GetByteCount(DataType, count); int packed = PackedBits(DataType);
        if (rawData != null && rawData.Length >= expectedBytes && expectedBytes > 0)
        {
            if (packed > 0) return ReadPacked(rawData, count, packed, signed: DataType is 22 or 26);
            return DataType switch
            {
                1 => ReadRawFloats(rawData, count),           // FLOAT
                10 => ReadRawFloat16s(rawData, count),        // FLOAT16
                11 => ReadRawDoublesAsFloats(rawData, count), // DOUBLE
                6 => ReadRawInt32sAsFloats(rawData, count),   // INT32
                7 => ReadRawInt64sAsFloats(rawData, count),   // INT64
                2 => ReadRawUint8sAsFloats(rawData, count),   // UINT8
                3 => ReadRawInt8sAsFloats(rawData, count),    // INT8
                4 => ReadRawAsFloats<ushort>(rawData, count, v => v), // UINT16
                5 => ReadRawAsFloats<short>(rawData, count, v => v),  // INT16
                12 => ReadRawAsFloats<uint>(rawData, count, v => v),  // UINT32
                13 => ReadRawAsFloats<ulong>(rawData, count, v => v), // UINT64
                16 => ReadRawBFloat16sAsFloats(rawData, count), // BFLOAT16
                9 => ReadRawBoolsAsFloats(rawData, count),     // BOOL
                17 => ReadRawFp8AsFloats(rawData, count, e5m2: false), // FLOAT8E4M3FN (OCP)
                19 => ReadRawFp8AsFloats(rawData, count, e5m2: true),  // FLOAT8E5M2 (OCP)
                18 => ReadRawFp8FnuzAsFloats(rawData, count, e5m2: false), // FLOAT8E4M3FNUZ
                20 => ReadRawFp8FnuzAsFloats(rawData, count, e5m2: true),  // FLOAT8E5M2FNUZ
                _ => throw new NotSupportedException($"Unsupported tensor data type: {DataType}")
            };
        }

        if (FloatData != null) return FloatData;
        if (Int32Data != null && DataType == 10) return ConvertInt32PackedFloat16(Int32Data, count);
        if (Int32Data != null && packed > 0) return ReadPacked(Int32Data.Select(x => (byte)x).ToArray(), count, packed, signed: DataType is 22 or 26);   // a byte of packed values in each int32
        if (Int32Data != null) return Int32Data.Select(x => (float)x).ToArray();
        if (Int64Data != null && DataType == 13) return Int64Data.Select(x => (float)(ulong)x).ToArray();   // UINT64: the same 64 bits
        if (Int64Data != null) return Int64Data.Select(x => (float)x).ToArray();
        if (DoubleData != null) return DoubleData.Select(x => (float)x).ToArray();

        // 🔴 Raw bytes were present but no branch above consumed them - previously this fell through and
        // returned an ALL-ZERO tensor, so a weight silently became zeros and the model just produced
        // garbage with nothing logged. Fail loud instead, naming the dtype and both sizes.
        if (rawData != null && rawData.Length > 0)
            throw new NotSupportedException(
                $"Tensor '{Name}': {rawData.Length} raw bytes of dtype {DataType} could not be decoded " +
                $"(expected {expectedBytes} bytes for {count} elements). Returning zeros would hide this.");

        // texts, or a constant whose value was left out: zeros in its place. A shape alone may not ask for any amount of memory
        if (count > Math.Max(TextCount, 64)) throw new InvalidDataException($"ONNX: tensor '{Name}' of ({string.Join(",", Dims)}) holds no values");
        return new float[count];
    }

    // ── Raw data converters ──

    /// <summary>OCP FP8 (E4M3FN / E5M2) raw bytes to floats, via the ILGPU types that define those layouts.</summary>
    private static float[] ReadRawFp8AsFloats(byte[] raw, int count, bool e5m2)
    {
        var result = new float[count];
        for (int i = 0; i < count; i++)
            result[i] = e5m2
                ? (float)global::ILGPU.Float8E5M2.FromRawBits(raw[i])
                : (float)global::ILGPU.Float8E4M3.FromRawBits(raw[i]);
        return result;
    }

    /// <summary>FNUZ FP8 raw bytes to floats. NOT the OCP layouts - see <see cref="Fp8Fnuz"/>.</summary>
    private static float[] ReadRawFp8FnuzAsFloats(byte[] raw, int count, bool e5m2)
    {
        var result = new float[count];
        for (int i = 0; i < count; i++)
            result[i] = e5m2 ? Fp8Fnuz.E5M2FnuzToFloat(raw[i]) : Fp8Fnuz.E4M3FnuzToFloat(raw[i]);
        return result;
    }

    private static float[] ReadRawFloats(byte[] raw, int count)
    {
        var result = new float[count];
        Buffer.BlockCopy(raw, 0, result, 0, count * 4);
        return result;
    }

    private static float[] ReadRawFloat16s(byte[] raw, int count)
    {
        var result = new float[count];
        for (int i = 0; i < count; i++)
        {
            ushort h = (ushort)(raw[i * 2] | (raw[i * 2 + 1] << 8));
            result[i] = HalfToFloat(h);
        }
        return result;
    }

    private static float[] ReadRawBFloat16sAsFloats(byte[] raw, int count)
    {
        var result = new float[count];
        for (int i = 0; i < count; i++)
        {
            // BFloat16: upper 16 bits of float32
            ushort bf = (ushort)(raw[i * 2] | (raw[i * 2 + 1] << 8));
            uint f32bits = (uint)bf << 16;
            result[i] = BitConverter.Int32BitsToSingle((int)f32bits);
        }
        return result;
    }

    private static float[] ReadRawDoublesAsFloats(byte[] raw, int count)
    {
        var result = new float[count];
        for (int i = 0; i < count; i++)
            result[i] = (float)BitConverter.ToDouble(raw, i * 8);
        return result;
    }

    private static float[] ReadRawInt32sAsFloats(byte[] raw, int count)
    {
        var result = new float[count];
        for (int i = 0; i < count; i++)
            result[i] = BitConverter.ToInt32(raw, i * 4);
        return result;
    }

    private static float[] ReadRawInt64sAsFloats(byte[] raw, int count)
    {
        var result = new float[count];
        for (int i = 0; i < count; i++)
            result[i] = BitConverter.ToInt64(raw, i * 8);
        return result;
    }

    private static float[] ReadPacked(byte[] raw, int count, int bits, bool signed)
    {
        var result = new float[count]; int each = 8 / bits, mask = (1 << bits) - 1, half = 1 << (bits - 1);
        for (int i = 0; i < count; i++) { int v = raw[i / each] >> (i % each * bits) & mask; result[i] = signed && v >= half ? v - 2 * half : v; }
        return result;
    }

    private static float[] ReadRawAsFloats<T>(byte[] raw, int count, Func<T, float> value) where T : unmanaged
    {
        var from = System.Runtime.InteropServices.MemoryMarshal.Cast<byte, T>(raw); var result = new float[count];
        for (int i = 0; i < count; i++) result[i] = value(from[i]);
        return result;
    }

    private static float[] ReadRawUint8sAsFloats(byte[] raw, int count)
    {
        var result = new float[count];
        for (int i = 0; i < count; i++)
            result[i] = raw[i];
        return result;
    }

    private static float[] ReadRawInt8sAsFloats(byte[] raw, int count)
    {
        var result = new float[count];
        for (int i = 0; i < count; i++)
            result[i] = (sbyte)raw[i];
        return result;
    }

    private static float[] ReadRawBoolsAsFloats(byte[] raw, int count)
    {
        var result = new float[count];
        for (int i = 0; i < count; i++)
            result[i] = raw[i] != 0 ? 1f : 0f;
        return result;
    }

    private static float[] ConvertInt32PackedFloat16(int[] data, int count)
    {
        var result = new float[count];
        for (int i = 0; i < count; i++)
            result[i] = HalfToFloat((ushort)(data[i] & 0xFFFF));
        return result;
    }

    /// <summary>
    /// Convert tensor data to float and write directly to a pre-allocated float array in chunks.
    /// Avoids allocating the full float[] — reuses a fixed-size chunk buffer.
    /// For large tensors (GPT-2 embedding: 38M elements = 154MB), this prevents OOM.
    /// </summary>
    public void ToFloatArrayChunked(float[] target, int targetOffset = 0)
    {
        int count = (int)ElementCount;
        if (count == 0) return;

        if (RawData != null && RawData.Length > 0)
        {
            switch (DataType)
            {
                case 1: // FLOAT — direct block copy
                    int bytesToCopy = Math.Min(count * 4, RawData.Length);
                    Buffer.BlockCopy(RawData, 0, target, targetOffset * 4, bytesToCopy);
                    return;
                case 10: // FLOAT16
                    for (int i = 0; i < count; i++)
                    {
                        ushort h = (ushort)(RawData[i * 2] | (RawData[i * 2 + 1] << 8));
                        target[targetOffset + i] = HalfToFloat(h);
                    }
                    return;
                case 11: // DOUBLE
                    for (int i = 0; i < count; i++)
                        target[targetOffset + i] = (float)BitConverter.ToDouble(RawData, i * 8);
                    return;
                case 6: // INT32
                    for (int i = 0; i < count; i++)
                        target[targetOffset + i] = BitConverter.ToInt32(RawData, i * 4);
                    return;
                case 7: // INT64
                    for (int i = 0; i < count; i++)
                        target[targetOffset + i] = BitConverter.ToInt64(RawData, i * 8);
                    return;
                case 2: // UINT8
                    for (int i = 0; i < count; i++)
                        target[targetOffset + i] = RawData[i];
                    return;
                case 3: // INT8
                    for (int i = 0; i < count; i++)
                        target[targetOffset + i] = (sbyte)RawData[i];
                    return;
                case 16: // BFLOAT16
                    for (int i = 0; i < count; i++)
                    {
                        ushort bf = (ushort)(RawData[i * 2] | (RawData[i * 2 + 1] << 8));
                        target[targetOffset + i] = BitConverter.Int32BitsToSingle((int)((uint)bf << 16));
                    }
                    return;
                case 9: // BOOL
                    for (int i = 0; i < count; i++)
                        target[targetOffset + i] = RawData[i] != 0 ? 1f : 0f;
                    return;
                case 18: // FLOAT8E4M3FNUZ — bias 8, no inf, 0x80 is the only NaN (NOT OCP E4M3)
                    for (int i = 0; i < count; i++)
                        target[targetOffset + i] = Fp8Fnuz.E4M3FnuzToFloat(RawData[i]);
                    return;
                case 20: // FLOAT8E5M2FNUZ — bias 16, no inf, 0x80 is the only NaN (NOT OCP E5M2)
                    for (int i = 0; i < count; i++)
                        target[targetOffset + i] = Fp8Fnuz.E5M2FnuzToFloat(RawData[i]);
                    return;
            }
        }

        // Fallback for non-raw data formats
        var data = ToFloatArray();
        Array.Copy(data, 0, target, targetOffset, data.Length);
    }

    /// <summary>IEEE 754 half-precision (16-bit) to single-precision (32-bit) conversion.</summary>
    private static float HalfToFloat(ushort h)
    {
        int sign = (h >> 15) & 1;
        int exp = (h >> 10) & 0x1F;
        int mant = h & 0x3FF;

        if (exp == 0)
        {
            if (mant == 0) return sign == 0 ? 0f : -0f;
            // Denormalized
            float val = mant / 1024f * (1f / 16384f);
            return sign == 0 ? val : -val;
        }
        if (exp == 31)
        {
            if (mant == 0) return sign == 0 ? float.PositiveInfinity : float.NegativeInfinity;
            return float.NaN;
        }

        float result = (1f + mant / 1024f) * MathF.Pow(2, exp - 15);
        return sign == 0 ? result : -result;
    }
}

/// <summary>An attribute on a node (e.g., kernel_shape, strides, pads).</summary>
public class OnnxAttributeProto
{
    public string Name { get; set; } = "";
    public OnnxAttributeType Type { get; set; }
    public float F { get; set; }
    public long I { get; set; }
    public byte[]? S { get; set; }
    public OnnxTensorProto? T { get; set; }
    public OnnxGraphProto? G { get; set; }
    public float[]? Floats { get; set; }
    public long[]? Ints { get; set; }
    public List<byte[]>? Strings { get; set; }

    /// <summary>Get string value (S decoded as UTF-8).</summary>
    public string StringValue => S != null ? System.Text.Encoding.UTF8.GetString(S) : "";
}

public enum OnnxAttributeType
{
    UNDEFINED = 0, FLOAT = 1, INT = 2, STRING = 3, TENSOR = 4,
    GRAPH = 5, SPARSE_TENSOR = 11, TYPE_PROTO = 13,
    FLOATS = 6, INTS = 7, STRINGS = 8, TENSORS = 9,
    GRAPHS = 10, SPARSE_TENSORS = 12, TYPE_PROTOS = 14,
}

/// <summary>Input/output value description.</summary>
public class OnnxValueInfoProto
{
    public string Name { get; set; } = "";
    public int ElemType { get; set; }
    public List<OnnxDimension> Shape { get; set; } = new();
    /// <summary>The file gives a shape. With no dimensions in <see cref="Shape"/> the value is a scalar then; without a shape its rank is not known.</summary>
    public bool HasShape { get; set; }
    /// <summary>The value is a list (a sequence or an optional), of values like this one. Its own type and shape are not set then.</summary>
    public OnnxValueInfoProto? ListOf { get; set; }
    /// <summary><see cref="ElemType"/>, of a list the one of the tensors in it.</summary>
    public int ElementType => ListOf?.ElementType ?? ElemType;
}

/// <summary>A dimension in a tensor shape (fixed value or symbolic name).</summary>
public class OnnxDimension
{
    public long? DimValue { get; set; }
    public string? DimParam { get; set; }

    public override string ToString() => DimValue.HasValue ? DimValue.Value.ToString() : DimParam ?? "?";
}

/// <summary>Opset version import.</summary>
public class OnnxOpsetImport
{
    public string Domain { get; set; } = "";
    public long Version { get; set; }
}

/// <summary>ONNX tensor data types.</summary>
public static class OnnxDataType
{
    public const int UNDEFINED = 0;
    public const int FLOAT = 1;
    public const int UINT8 = 2;
    public const int INT8 = 3;
    public const int UINT16 = 4;
    public const int INT16 = 5;
    public const int INT32 = 6;
    public const int INT64 = 7;
    public const int STRING = 8;
    public const int BOOL = 9;
    public const int FLOAT16 = 10;
    public const int DOUBLE = 11;
    public const int UINT32 = 12;
    public const int UINT64 = 13;
    public const int BFLOAT16 = 16;
    public const int UINT4 = 21;
    public const int INT4 = 22;
}
