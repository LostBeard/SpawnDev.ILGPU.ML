using SpawnDev.ILGPU.ML.TFLite;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.ML.Demo.Shared.UnitTests;

public abstract partial class MLTestBase
{
    /// <summary>A .tflite of 8.4 MB whose 128 tensors lie more than 64 KB apart: the loader reads it with a few dozen reads (it parses from the start after each), and every tensor's name is right. Until 2026-12-24 it was one for each tensor.</summary>
    [TestMethod(Timeout = 60000)]
    public async Task TFLite_StreamLoad_TablesFarApart_FewReads() => await RunTest(async accelerator =>
    {
        const int Count = 128, Apart = (64 << 10) + 512; var file = new byte[4096 + Count * Apart];
        void Int(int at, int value) => BitConverter.TryWriteBytes(file.AsSpan(at), value);
        void Shorts(int at, params short[] values) { for (int i = 0; i < values.Length; i++) BitConverter.TryWriteBytes(file.AsSpan(at + 2 * i), values[i]); }
        // which field of a table lies where: the model (2 subgraphs, 4 buffers), a subgraph (0 tensors), a tensor (3 its name), a buffer (nothing)
        const int ModelFields = 16, GraphFields = 32, TensorFields = 40, BufferFields = 56, Model = 64, Graphs = 80, Graph = 96, Buffers = 112, Buffer = 128, Tensors = 256;
        Shorts(ModelFields, 14, 12, 0, 0, 4, 0, 8); Shorts(GraphFields, 6, 8, 4); Shorts(TensorFields, 12, 8, 0, 0, 0, 4); Shorts(BufferFields, 4, 4);
        Int(0, Model); "TFL3"u8.CopyTo(file.AsSpan(4));
        Int(Model, Model - ModelFields); Int(Model + 4, Graphs - (Model + 4)); Int(Model + 8, Buffers - (Model + 8));
        Int(Graphs, 1); Int(Graphs + 4, Graph - (Graphs + 4)); Int(Graph, Graph - GraphFields); Int(Graph + 4, Tensors - (Graph + 4));
        Int(Buffers, 1); Int(Buffers + 4, Buffer - (Buffers + 4)); Int(Buffer, Buffer - BufferFields); Int(Tensors, Count);
        for (int i = 0; i < Count; i++)
        {
            int at = 4096 + i * Apart, entry = Tensors + 4 + 4 * i; Int(entry, at - entry); Int(at, at - TensorFields); Int(at + 4, 4);
            Int(at + 8, 4); System.Text.Encoding.ASCII.GetBytes($"t{i:D3}").CopyTo(file, at + 12);
        }
        var stream = new CountsReads(file); var loaded = await TFLiteLoader.LoadFromStreamAsync(stream, default); var names = loaded.Model.Subgraphs[0].Tensors.Select(t => t.Name).ToArray();
        if (names.Length != Count || names.Where((n, i) => n != $"t{i:D3}").Any()) throw new Exception($"{names.Length} tensors, the first '{names.FirstOrDefault()}'");
        if (stream.Reads > 40) throw new Exception($"{stream.Reads} reads for {Count} tensors far apart");
        return $"{stream.Reads} reads";
    });

    private sealed class CountsReads(byte[] data) : MemoryStream(data, writable: false)
    {
        public int Reads;
        public override ValueTask<int> ReadAsync(Memory<byte> buffer, CancellationToken cancellationToken = default) { Reads++; return base.ReadAsync(buffer, cancellationToken); }
        public override Task<int> ReadAsync(byte[] buffer, int offset, int count, CancellationToken cancellationToken) { Reads++; return base.ReadAsync(buffer, offset, count, cancellationToken); }
    }
}
