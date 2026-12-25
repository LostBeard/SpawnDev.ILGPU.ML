using System.Text;
using System.Text.Json;

namespace SpawnDev.ILGPU.ML.SafeTensors;

/// <summary>
/// Zero-dependency SafeTensors parser.
/// SafeTensors is HuggingFace's safe, zero-copy tensor storage format.
/// Layout: [header_size:uint64_le] [header_json:utf8] [tensor_data:bytes]
///
/// The header JSON maps tensor names to { dtype, shape, data_offsets: [start, end] }.
/// Data offsets are relative to the start of the tensor data section (after header).
///
/// https://huggingface.co/docs/safetensors
/// </summary>
public static class SafeTensorsParser
{
    /// <summary>
    /// Parse a SafeTensors file from raw bytes.
    /// </summary>
    public static SafeTensorsFile Parse(byte[] data) => Parse(data, data.Length);

    /// <summary>The same from the first bytes of a file, the header at least: the list of its tensors is whole, their values are only there as far as <paramref name="data"/> goes.</summary>
    /// <param name="data">The file's first bytes.</param>
    /// <param name="fileLength">How long the file is; -1 when nobody knows.</param>
    internal static SafeTensorsFile Parse(byte[] data, long fileLength)
    {
        if (data.Length < 8)
            throw new InvalidOperationException("File too small for SafeTensors format");

        // Read header size (uint64 little-endian)
        long headerSize = BitConverter.ToInt64(data, 0);
        if (headerSize <= 0 || headerSize > data.Length - 8)
            throw new InvalidOperationException($"Invalid SafeTensors header size: {headerSize}");

        // Parse header JSON
        var headerJson = Encoding.UTF8.GetString(data, 8, (int)headerSize);
        var header = MLJson.Deserialize<Dictionary<string, JsonElement>>(headerJson)
            ?? throw new InvalidOperationException("Failed to parse SafeTensors header");

        long dataStartOffset = 8 + headerSize;
        var tensors = new List<SafeTensorInfo>();
        Dictionary<string, object>? metadata = null;

        foreach (var (key, value) in header)
        {
            if (key == "__metadata__")
            {
                // Metadata section (optional)
                metadata = new Dictionary<string, object>();
                if (value.ValueKind == JsonValueKind.Object)
                {
                    foreach (var prop in value.EnumerateObject())
                        metadata[prop.Name] = prop.Value.GetString() ?? "";
                }
                continue;
            }

            // Tensor entry
            var dtype = value.GetProperty("dtype").GetString() ?? "F32";
            var shape = value.GetProperty("shape").EnumerateArray().Select(e => e.GetInt32()).ToArray();
            var offsets = value.GetProperty("data_offsets").EnumerateArray().Select(e => e.GetInt64()).ToArray();
            SafeTensorsFileReader.Check("SafeTensors", key, dtype, shape, offsets, fileLength < 0 ? -1 : fileLength - dataStartOffset);

            tensors.Add(new SafeTensorInfo
            {
                Name = key,
                DType = dtype,
                Shape = shape,
                DataOffset = dataStartOffset + offsets[0],
                DataLength = offsets[1] - offsets[0],
            });
        }

        SafeTensorsFileReader.RequireApart("SafeTensors", tensors.OrderBy(t => t.DataOffset));
        return new SafeTensorsFile
        {
            Tensors = tensors.ToArray(),
            Metadata = metadata ?? new Dictionary<string, object>(),
            RawData = data,
            DataOffset = dataStartOffset,
        };
    }

    /// <summary>Check if a byte array is a SafeTensors file.</summary>
    public static bool IsSafeTensors(byte[] data)
    {
        if (data.Length < 16) return false;
        long headerSize = BitConverter.ToInt64(data, 0);
        // Header size should be reasonable (< 100MB) and data should start with '{'
        return headerSize > 0 && headerSize < 100_000_000 && headerSize < data.Length - 8
            && data[8] == '{';
    }

    /// <summary>
    /// Parse and merge multiple SafeTensors shard files into one.
    /// HuggingFace shards: model-00001-of-00005.safetensors, etc.
    /// </summary>
    public static SafeTensorsFile ParseShards(byte[][] shardBytes)
    {
        var merged = new SafeTensorsFile();
        var allTensors = new List<SafeTensorInfo>();

        foreach (var shard in shardBytes)
        {
            var file = Parse(shard);
            // Each tensor's data offset counts from the start of its own shard's bytes: it needs a reference to them.
            foreach (var tensor in file.Tensors)
            {
                // Store the shard reference so GetTensorFloat32 works
                tensor.ShardData = file.RawData;
                tensor.ShardDataOffset = file.DataOffset;
                allTensors.Add(tensor);
            }
        }

        merged.Tensors = allTensors.ToArray();
        return merged;
    }

    /// <summary>Get a quick summary string.</summary>
    public static string GetSummary(SafeTensorsFile file)
    {
        long totalParams = file.Tensors.Sum(t => t.Shape.Aggregate(1L, (a, b) => a * b));
        var dtypes = file.Tensors.Select(t => t.DType).Distinct();
        return $"SafeTensors: {file.Tensors.Length} tensors, {totalParams:N0} params, dtypes: {string.Join(", ", dtypes)}";
    }
}
