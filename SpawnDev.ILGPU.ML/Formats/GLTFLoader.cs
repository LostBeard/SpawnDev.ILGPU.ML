using System.Runtime.InteropServices;
using System.Text.Json;
using SpawnDev.ILGPU.ML.Kernels;

namespace SpawnDev.ILGPU.ML.Formats;

/// <summary>
/// Minimal glTF 2.0 binary (.glb) loader: positions and triangles of the file's first mesh. A file that points outside itself is refused with an <see cref="InvalidDataException"/>.
/// </summary>
public static class GLTFLoader
{
    private const uint GLTF_MAGIC = 0x46546C67;

    /// <summary>
    /// Load a .glb file into MeshData.
    /// </summary>
    public static MeshData LoadGLB(byte[] glbBytes)
    {
        var (json, bin) = Chunks(glbBytes);
        if (bin == null) throw new InvalidDataException("GLB missing JSON or BIN chunk");
        try { return Load(json, bin.Value); }
        catch (Exception e) when (e is JsonException or KeyNotFoundException or InvalidOperationException or FormatException or IndexOutOfRangeException)
        {
            throw new InvalidDataException($"GLB: {e.Message}", e);
        }
    }

    /// <summary>The JSON text of a GLB and the bytes of its values (null when it has none).</summary>
    internal static (ReadOnlyMemory<byte> Json, ReadOnlyMemory<byte>? Bin) Chunks(byte[] glbBytes)
    {
        if (glbBytes.Length < 12)
            throw new InvalidDataException("GLB file too small");

        uint magic = BitConverter.ToUInt32(glbBytes, 0);
        if (magic != GLTF_MAGIC)
            throw new InvalidDataException($"Invalid GLB magic: 0x{magic:X8}");

        ReadOnlyMemory<byte>? json = null, bin = null;
        uint total = BitConverter.ToUInt32(glbBytes, 8);        // some programs leave bytes behind the file's own end, and others write no length: what is there counts if it is a chunk
        for (int pos = 12; pos <= glbBytes.Length - 8 && (json == null || bin == null);)
        {
            uint length = BitConverter.ToUInt32(glbBytes, pos), type = BitConverter.ToUInt32(glbBytes, pos + 4); pos += 8;
            if (length > glbBytes.Length - pos && json != null && pos - 8 >= total) break;
            if (length > glbBytes.Length - pos) throw new InvalidDataException($"GLB: a chunk of {length} bytes, and {glbBytes.Length - pos} are left");
            if (type == 0x4E4F534A) json ??= glbBytes.AsMemory(pos, (int)length);        // JSON
            else if (type == 0x004E4942) bin ??= glbBytes.AsMemory(pos, (int)length);    // BIN
            pos += (int)length;
        }
        return (json ?? throw new InvalidDataException("GLB missing JSON or BIN chunk"), bin);
    }

    private static MeshData Load(ReadOnlyMemory<byte> json, ReadOnlyMemory<byte> bin)
    {
        using var doc = JsonDocument.Parse(json);
        var root = doc.RootElement;
        static int Int(JsonElement e, string name) => e.TryGetProperty(name, out var v) ? v.GetInt32() : 0;      // glTF leaves these out when they are 0

        // the values of an accessor: the first one's bytes, how many there are, the distance between two and the kind of number
        (int Start, int Count, int Stride, int Kind) Accessor(int index, int parts)
        {
            var a = root.GetProperty("accessors")[index]; int count = a.GetProperty("count").GetInt32(), kind = a.GetProperty("componentType").GetInt32();
            var view = root.GetProperty("bufferViews")[a.GetProperty("bufferView").GetInt32()];
            if (Int(view, "buffer") != 0) throw new InvalidDataException("GLB: its values are in another file");
            int size = parts * kind switch { 5120 or 5121 => 1, 5122 or 5123 => 2, 5125 or 5126 => 4, _ => throw new InvalidDataException($"GLB: componentType {kind}") }, stride = Int(view, "byteStride");
            if (stride == 0) stride = size;
            long start = (long)Int(view, "byteOffset") + Int(a, "byteOffset");
            if (count < 0 || start < 0 || stride < size || count > 0 && start + (count - 1L) * stride + size > bin.Length)
                throw new InvalidDataException($"GLB: {count} values of {size} bytes from {start} on, and there are {bin.Length} bytes");
            return ((int)start, count, stride, kind);
        }

        var primitive = root.GetProperty("meshes")[0].GetProperty("primitives")[0]; var data = bin.Span;
        var p = Accessor(primitive.GetProperty("attributes").GetProperty("POSITION").GetInt32(), 3);
        if (p.Kind != 5126) throw new InvalidDataException("GLB: positions that are no floats (KHR_mesh_quantization) are not supported");
        int posCount = p.Count; var vertices = new float[posCount * 3];
        if (p.Stride == 12 && posCount > 0) MemoryMarshal.Cast<byte, float>(data.Slice(p.Start, posCount * 12)).CopyTo(vertices);
        else for (int i = 0; i < posCount; i++) MemoryMarshal.Cast<byte, float>(data.Slice(p.Start + i * p.Stride, 12)).CopyTo(vertices.AsSpan(i * 3));

        int[] indices;
        if (primitive.TryGetProperty("indices", out var which))
        {
            var t = Accessor(which.GetInt32(), 1); indices = new int[t.Count];
            for (int i = 0; i < indices.Length; i++)
            {
                var at = data[(t.Start + i * t.Stride)..];
                uint v = t.Kind switch { 5121 => at[0], 5123 => BitConverter.ToUInt16(at), 5125 => BitConverter.ToUInt32(at), _ => throw new InvalidDataException($"GLB: indices of componentType {t.Kind}") };
                if (v >= (uint)posCount) throw new InvalidDataException($"GLB: index {v}, and there are {posCount} vertices");
                indices[i] = (int)v;
            }
        }
        else { indices = new int[posCount]; for (int i = 0; i < posCount; i++) indices[i] = i; }       // three vertices each make a triangle
        int idxCount = indices.Length;

        return new MeshData
        {
            Vertices = vertices,
            Indices = indices,
            VertexCount = posCount,
            TriangleCount = idxCount / 3,
        };
    }
}
