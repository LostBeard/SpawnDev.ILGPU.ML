using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.Kernels;
using SpawnDev.ILGPU.ML.Onnx;
using SpawnDev.ILGPU.ML.Operators;

namespace SpawnDev.ILGPU.ML.Graph;

/// <summary>
/// The weights of a model's MatMulNBits, GatherBlockQuantized, QMoE, MatMulPacked and GatherPacked nodes (ONNX Runtime's formats of a few bits) as they are in the file: codes, scales and zero points go to the device byte for byte, into one
/// buffer a table, instead of a float a value (eight times the size of 4 bit weights). Only for tables nothing else reads; any other stays an ordinary tensor, which those operators take as well.
/// </summary>
public sealed class PackedWeights : IDisposable
{
    private sealed class Table { public required string Name; public required (string Name, int Type, long At, long Bytes)[] Parts; public MemoryBuffer1D<byte, Stride1D.Dense>? Buffer; public FusedDequantMatMul.BlockLayout Layout; public PackedExpertKernels.Bank Bank; public GGUF.GGMLType? Format; public int Experts, Rows, Wide; public long Size; }

    private readonly Accelerator _accelerator;
    private readonly Dictionary<string, (Table Table, int Part)> _parts = new(StringComparer.Ordinal);
    private readonly Dictionary<string, FusedDequantMatMul.BlockTable> _tables = new(StringComparer.Ordinal);
    private readonly Dictionary<string, PackedExpertKernels.Table> _experts = new(StringComparer.Ordinal);

    private readonly Dictionary<string, PackedRows> _rows = new(StringComparer.Ordinal);

    /// <summary>A matrix in one of GGUF's formats.</summary>
    public sealed record PackedRows(ArrayView1D<byte, Stride1D.Dense> Bytes, GGUF.GGMLType Format, int Rows, int Wide);

    private PackedWeights(Accelerator accelerator) => _accelerator = accelerator;

    /// <summary>The table whose codes are the initializer <paramref name="codes"/>, null if it is not kept packed.</summary>
    public FusedDequantMatMul.BlockTable? Of(string codes) => _tables.GetValueOrDefault(codes);

    /// <summary>The experts' weights whose codes are the initializer <paramref name="codes"/>, null if they are not kept packed.</summary>
    public PackedExpertKernels.Table? Experts(string codes) => _experts.GetValueOrDefault(codes);

    /// <summary>The initializer <paramref name="name"/> if it is a matrix in one of GGUF's formats that is kept so.</summary>
    public PackedRows? Rows(string name) => _rows.GetValueOrDefault(name);

    /// <summary>Bytes on the device.</summary>
    public long DeviceBytes => _parts.Values.Select(p => p.Table).Distinct().Sum(t => t.Buffer?.LengthInBytes ?? 0);

    /// <summary>The slots of codes, scales, zero points (and a scale an expert) among an operator's inputs, for each table it has.</summary>
    private static int[][] Slots(string op) => op switch { "MatMulNBits" => new[] { new[] { 1, 2, 3 } }, "GatherBlockQuantized" => new[] { new[] { 0, 2, 3 } }, "QMoE" => ExpertForms.Slots, "MatMulPacked" => new[] { new[] { 1 } }, "GatherPacked" => new[] { new[] { 0 } }, _ => System.Array.Empty<int[]>() };

    /// <summary>The packed tables of a compiled graph, null if it has none.</summary>
    internal static PackedWeights? For(Accelerator accelerator, IReadOnlyList<CompiledNode> nodes, IEnumerable<string> outputs, IEnumerable<OnnxTensorProto> initializers)
    {
        if (!nodes.Any(n => Slots(n.OpType).Length > 0)) return null;
        var data = new Dictionary<string, OnnxTensorProto>(StringComparer.Ordinal); foreach (var t in initializers) data[t.Name] = t;
        var found = new Dictionary<string, Table>(StringComparer.Ordinal); var owner = new Dictionary<string, string>(StringComparer.Ordinal); var refused = new HashSet<string>(outputs, StringComparer.Ordinal);
        foreach (var node in nodes)
        {
            string In(int i) => i >= 0 && i < node.InputNames.Length ? node.InputNames[i] : "";
            var tables = new List<(int[] Slots, Table Table)>();
            foreach (var slots in Slots(node.OpType))
                if (data.ContainsKey(In(slots[0])) && (node.OpType == "QMoE" ? ExpertsOf(node, data, slots, In) : slots.Length == 1 ? RowsOf(node, data[In(slots[0])]) : TableOf(node, data, In(slots[0]), In(slots[1]), In(slots[2]))) is { } table) tables.Add((slots, table));
            // every other reader of an initializer needs it as a tensor
            for (int i = 0; i < node.RefInputNames.Length; i++)
                if (!tables.Any(t => System.Array.IndexOf(t.Slots, i) >= 0 && t.Table.Parts.Any(p => p.Name == node.RefInputNames[i]))) refused.Add(node.RefInputNames[i]);
            foreach (var (slots, table) in tables)
            {
                string codes = In(slots[0]);
                if (!found.TryGetValue(codes, out var before)) found[codes] = table;
                else if (!before.Parts.Select(p => p.Name).SequenceEqual(table.Parts.Select(p => p.Name)) || !before.Layout.Equals(table.Layout) || !before.Bank.Equals(table.Bank) || before.Format != table.Format || before.Wide != table.Wide) refused.Add(codes);
                foreach (var part in table.Parts) if (!owner.TryAdd(part.Name, codes) && owner[part.Name] != codes) { refused.Add(codes); refused.Add(owner[part.Name]); }
            }
        }
        var packed = new PackedWeights(accelerator);
        foreach (var table in found.Values)
            if (!table.Parts.Any(p => refused.Contains(p.Name)))
                for (int i = 0; i < table.Parts.Length; i++) packed._parts[table.Parts[i].Name] = (table, i);
        return packed._parts.Count > 0 ? packed : null;
    }

    /// <summary>The weights of one of the products of a QMoE node; null if a part of them is computed.</summary>
    private static Table? ExpertsOf(CompiledNode node, Dictionary<string, OnnxTensorProto> data, int[] slots, Func<int, string> input)
    {
        var given = new OnnxTensorProto?[4];
        for (int i = 0; i < 4; i++) if (input(slots[i]) is { Length: > 0 } name) { if (!data.TryGetValue(name, out given[i])) return null; }
        OnnxTensorProto codes = given[0]!; OnnxTensorProto? scales = given[1], zeros = given[2], each = given[3];
        if (codes.DataType is not (OnnxDataType.UINT8 or 17) || zeros != null && zeros.DataType != OnnxDataType.UINT8 || each != null && each.DataType != OnnxDataType.FLOAT) return null;
        var form = ExpertForms.Of(name => node.Attributes.GetValueOrDefault(name), System.Array.IndexOf(ExpertForms.Slots, slots), codes.Dims, scales?.Dims, scales?.DataType ?? 0, zeros?.Dims, each != null);
        if (each != null && each.ElementCount != form.Experts) return null;
        var at = new long[4]; long size = 0; var parts = new List<(string, int, long, long)>();
        for (int i = 0; i < 4; i++) if (given[i] is { } part) { at[i] = size; parts.Add((part.Name, part.DataType, size, part.ByteCount)); size += (part.ByteCount + 19) & ~15L; }      // room for a read of a word past the end
        if (size > int.MaxValue) return null;
        var bank = form.Bank; bank.ScaleAt = (int)at[1]; bank.ZeroAt = (int)at[2]; if (each != null) bank.GlobalAt = (int)at[3];
        return new Table { Name = codes.Name, Parts = parts.ToArray(), Bank = bank, Experts = form.Experts, Rows = form.Rows, Wide = form.Wide, Size = size };
    }

    /// <summary>A matrix in one of GGUF's formats, null if no kernel reads that one as it is.</summary>
    private static Table? RowsOf(CompiledNode node, OnnxTensorProto data)
    {
        int Attribute(string name) => node.Attributes.TryGetValue(name, out var v) ? Convert.ToInt32(v) : 0;
        int wide = Attribute("K"), format = Attribute("packed_type"); if (PackedFormats.Kernel(format) is not { } type || data.DataType != OnnxDataType.UINT8 || data.Dims.Length != 2 || wide <= 0) return null;
        long rows = data.Dims[0]; if (rows <= 0 || data.Dims[1] != PackedFormats.RowBytes(node.OpType, format, wide) || node.OpType == "MatMulPacked" && rows != Attribute("N") || rows * data.Dims[1] > int.MaxValue - 32 || rows * wide > int.MaxValue) return null;
        return new Table { Name = data.Name, Parts = new[] { (data.Name, data.DataType, 0L, data.ByteCount) }, Format = type, Rows = (int)rows, Wide = wide, Size = (data.ByteCount + 19) & ~15L };
    }

    /// <summary>What the node says about its weights, null if that is not a form the packed kernels read.</summary>
    private static Table? TableOf(CompiledNode node, Dictionary<string, OnnxTensorProto> data, string codes, string scales, string zeros)
    {
        int Attribute(string name, int otherwise) => node.Attributes.TryGetValue(name, out var v) ? Convert.ToInt32(v) : otherwise;
        if (!data.TryGetValue(scales, out var scale) || zeros != "" && !data.ContainsKey(zeros)) return null;
        var code = data[codes]; bool product = node.OpType == "MatMulNBits"; int bits = Attribute("bits", 4), block = Attribute("block_size", product ? 0 : 128); long rows = code.Dims.Length > 0 ? code.Dims[0] : 0;
        bool signed = code.DataType == OnnxDataType.INT4, whole = code.DataType is OnnxDataType.UINT4 or OnnxDataType.INT4;     // one code an element, which the file packs
        if (bits is not (2 or 4 or 8) || block < 16 || (block & (block - 1)) != 0 || rows <= 0 || !(code.DataType == OnnxDataType.UINT8 || whole && bits == 4) || scale.DataType is not (OnnxDataType.FLOAT or OnnxDataType.FLOAT16)) return null;
        if (Attribute("weight_prepacked", 0) != 0) return null;
        if (!product && code.Dims.Length != 2 && Attribute(ContribLowering.RowsFirst, 0) == 0) return null;
        if (!product && (Attribute("gather_axis", 0) is not (0 or -2) || Attribute("quantize_axis", 1) is not (1 or -1))) return null;
        long inRow = code.ElementCount / rows * (whole ? 1 : 8 / bits), wide = product ? Attribute("K", 0) : inRow, count = (wide + block - 1) / block, words = inRow * bits / 32;
        // a row of codes has to end with a word: the last block of a product is filled up in the file, a table of rows may end anywhere
        if (wide <= 0 || wide > int.MaxValue || inRow * bits % 32 != 0 || code.ElementCount % rows != 0 || product && (inRow != count * block || rows != Attribute("N", 0)) || scale.ElementCount != rows * count) return null;
        int from = 0, stride = 0; OnnxTensorProto? zero = zeros == "" ? null : data[zeros];
        if (zero != null)
        {
            stride = (int)((count * bits + 7) / 8); long packedElements = zero.DataType is OnnxDataType.UINT4 or OnnxDataType.INT4 ? rows * count : rows * stride;
            if (zero.DataType == OnnxDataType.FLOAT && zero.ElementCount == rows * count) from = 2;
            else if (zero.DataType == OnnxDataType.FLOAT16 && zero.ElementCount == rows * count) from = 3;
            else if (zero.DataType == code.DataType && zero.ElementCount == packedElements && (packedElements == rows * stride || count % 2 == 0)) from = 1;
            else return null;
        }
        var parts = new List<(string, int, long, long)>(); long size = 0;
        foreach (var part in new[] { code, scale, zero })
        {
            if (part == null) continue;
            long bytes = part.ByteCount; parts.Add((part.Name, part.DataType, size, bytes)); size += (bytes + 15) & ~15L;      // each part on a boundary every backend can copy to
        }
        if (size > int.MaxValue || rows * count > int.MaxValue) return null;
        return new Table
        {
            Name = codes, Parts = parts.ToArray(), Rows = (int)rows, Wide = (int)wide, Size = size,
            Layout = new FusedDequantMatMul.BlockLayout
            {
                Bits = bits, Mask = (1 << bits) - 1, Shift = System.Numerics.BitOperations.Log2((uint)block), RowWords = (int)words, Count = (int)count, Flip = signed ? 1 << (bits - 1) : 0,
                ScaleAt = (int)(parts[1].Item3 / 4), HalfScales = scale.DataType == OnnxDataType.FLOAT16 ? 1 : 0, Zeros = from, ZeroAt = zero == null ? 0 : (int)(parts[2].Item3 / 4), ZeroStride = stride,
                Middle = code.DataType == OnnxDataType.UINT4 ? 0 : 1 << (bits - 1),      // of a signed code: 0, its sign bit flipped
            },
        };
    }

    /// <summary>Whether the initializer is part of a packed table.</summary>
    internal bool Takes(string name) => _parts.ContainsKey(name);

    /// <summary>Where the bytes of the initializer go. The table is there for the operators from the first part on; it is right once all of them are in.</summary>
    private ArrayView1D<byte, Stride1D.Dense> Place(string name, long bytes)
    {
        var (table, i) = _parts[name]; var part = table.Parts[i];
        if (bytes != part.Bytes) throw new InvalidDataException($"ONNX: tensor '{name}' has {bytes} bytes, {part.Bytes} are needed");
        if (table.Buffer == null)
        {
            table.Buffer = _accelerator.Allocate1D<byte>(table.Size);
            if (table.Format is { } format) _rows[table.Name] = new PackedRows(table.Buffer.View, format, table.Rows, table.Wide);
            else if (table.Experts > 0) _experts[table.Name] = new PackedExpertKernels.Table { Bytes = table.Buffer.View, Layout = table.Bank, Experts = table.Experts, Rows = table.Rows, Wide = table.Wide };
            else _tables[table.Name] = new FusedDequantMatMul.BlockTable { Bytes = table.Buffer.View, Layout = table.Layout, Rows = table.Rows, Wide = table.Wide };
        }
        return table.Buffer.View.SubView(part.At, bytes);
    }

    /// <summary>The initializer's bytes from memory.</summary>
    internal void Add(OnnxTensorProto tensor, string name)
    {
        var bytes = tensor.Bytes(); Place(name, bytes.Length); if (bytes.Length == 0) return;
        if (bytes.Length % 4 != 0) System.Array.Resize(ref bytes, (bytes.Length + 3) & ~3);      // a browser copies whole words; the parts have room for them
        var (table, i) = _parts[name]; table.Buffer!.View.SubView(table.Parts[i].At, bytes.Length).CopyFromCPU(bytes);
    }

    /// <summary>The initializer's bytes from <paramref name="offset"/> of a stream, in a browser without entering .NET.</summary>
    internal async Task AddAsync(string name, Stream stream, long offset, long bytes, CancellationToken ct)
    {
        var place = Place(name, bytes); if (bytes == 0) return;
        if (offset < 0 || offset + bytes > stream.Length) throw new InvalidDataException($"ONNX: tensor '{name}' lies outside the file");
        stream.Seek(offset, SeekOrigin.Begin); await Hub.UploadRoom.CopyAsync(_accelerator, place, stream, bytes, ct).ConfigureAwait(false);
    }

    /// <summary>Frees the tables.</summary>
    public void Dispose() { foreach (var (table, _) in _parts.Values) { table.Buffer?.Dispose(); table.Buffer = null; } _tables.Clear(); _experts.Clear(); _rows.Clear(); _parts.Clear(); }
}
