using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.Kernels;
using SpawnDev.UnitTesting;
using Half = System.Half;

namespace SpawnDev.ILGPU.ML.Demo.Shared.UnitTests;

// Weights of 2, 4 and 8 bits in ONNX Runtime's blocks (MatMulNBits, GatherBlockQuantized), which a session keeps as they are in the file: every form of codes, scales and zero points against the product with
// the decoded weights, in every kernel the number of rows and columns leads to, and the session itself against ONNX Runtime with nothing decoded on the device.
public abstract partial class MLTestBase
{
    /// <summary>A table with random codes: its bytes as a file has them, and the values they stand for.</summary>
    private static (byte[] Bytes, FusedDequantMatMul.BlockLayout Layout, double[] Values) RandomBlocks(Random random, int rows, int wide, int bits, int block, bool half, int zeros, bool signed)
    {
        int count = (wide + block - 1) / block, rowBytes = count * block * bits / 8, stride = (count * bits + 7) / 8, top = (1 << bits) - 1, flip = signed ? 1 << (bits - 1) : 0;
        int scaleAt = (rows * rowBytes + 15) & ~15, scaleBytes = rows * count * (half ? 2 : 4), zeroAt = (scaleAt + scaleBytes + 15) & ~15, zeroBytes = zeros switch { 1 => rows * stride, 2 => rows * count * 4, 3 => rows * count * 2, _ => 0 };
        var bytes = new byte[(zeroAt + zeroBytes + 15) & ~15]; var values = new double[rows * wide];
        void Pack(int start, int index, int code) => bytes[start + index * bits / 8] |= (byte)(code << (index * bits % 8));
        for (int r = 0; r < rows; r++)
            for (int b = 0; b < count; b++)
            {
                float scale = (float)(random.NextDouble() * 0.02 + 0.001) * (random.Next(4) == 0 ? -1 : 1), zero = signed ? 0 : 1 << (bits - 1); int at = r * count + b;
                if (half) { var h = (Half)scale; scale = (float)h; BitConverter.TryWriteBytes(bytes.AsSpan(scaleAt + 2 * at), h); } else BitConverter.TryWriteBytes(bytes.AsSpan(scaleAt + 4 * at), scale);
                if (zeros == 1) { int z = random.Next(top + 1); Pack(zeroAt + r * stride, b, z); zero = signed ? (z ^ flip) - flip : z; }
                else if (zeros == 2) { zero = (float)(random.NextDouble() * top); BitConverter.TryWriteBytes(bytes.AsSpan(zeroAt + 4 * at), zero); }
                else if (zeros == 3) { var h = (Half)(random.NextDouble() * top); zero = (float)h; BitConverter.TryWriteBytes(bytes.AsSpan(zeroAt + 2 * at), h); }
                for (int l = 0; l < block; l++)
                {
                    int code = random.Next(top + 1), k = b * block + l; Pack(r * rowBytes, k, code);
                    if (k < wide) values[r * wide + k] = ((signed ? (code ^ flip) - flip : code) - (double)zero) * scale;
                }
            }
        return (bytes, new FusedDequantMatMul.BlockLayout
        {
            Bits = bits, Mask = top, Shift = System.Numerics.BitOperations.Log2((uint)block), RowWords = rowBytes / 4, Count = count, Flip = flip, ScaleAt = scaleAt / 4, HalfScales = half ? 1 : 0,
            Zeros = zeros, ZeroAt = zeroAt / 4, ZeroStride = stride, Middle = 1 << (bits - 1),
        }, values);
    }

    [TestMethod(Timeout = 300000)]
    public async Task<string> PackedWeights_EveryForm_MatchesTheDecodedWeights() => await RunTestWithResult(async accelerator =>
    {
        // bits, values a block, fp16 scales, zero points (0 none, 1 packed, 2 float, 3 fp16), signed; the widths: whole blocks, a short last block, one no kernel splits evenly, one too long for a thread of WebGL
        var forms = new (int Bits, int Block, bool Half, int Zeros, bool Signed)[] { (4, 32, false, 0, false), (4, 32, true, 1, false), (4, 128, true, 0, false), (4, 16, false, 1, false), (4, 32, false, 2, false), (4, 64, false, 1, true),
            (4, 32, true, 0, true), (8, 32, false, 0, false), (8, 64, true, 1, false), (8, 128, false, 3, false), (2, 32, false, 0, false), (2, 16, true, 1, false), (2, 64, false, 1, false) };
        var random = new Random(5); using var kernels = new FusedDequantMatMul(accelerator); int products = 0; double worst = 0; var used = new HashSet<string>();
        foreach (var f in forms)
            foreach (int wide in new[] { 128, 200, 77, 1312 })
            {
                int rows = wide == 1312 ? 5 : 70; var (bytes, layout, values) = RandomBlocks(random, rows, wide, f.Bits, f.Block, f.Half, f.Zeros, f.Signed);
                using var buffer = accelerator.Allocate1D(bytes); var table = new FusedDequantMatMul.BlockTable { Bytes = buffer.View, Layout = layout, Rows = rows, Wide = wide };
                foreach (int m in wide == 128 ? new[] { 1, 2, 8, 9, 67 } : new[] { 1, 9 })
                {
                    var input = new float[m * wide]; for (int i = 0; i < input.Length; i++) input[i] = (float)(random.NextDouble() * 2 - 1);
                    var stale = new float[m * rows + 4]; System.Array.Fill(stale, 777f);
                    using var a = accelerator.Allocate1D(input); using var c = accelerator.Allocate1D(stale);
                    kernels.Forward(a.View, table, c.View.SubView(0, m * rows), m); await accelerator.SynchronizeAsync(); var got = await c.CopyToHostAsync<float>(0, stale.Length); products++; used.Add(m <= 8 ? $"rows {kernels.LastRowsKernel}" : $"many {kernels.LastGemmKernel}");
                    for (int r = 0; r < m; r++)
                        for (int n = 0; n < rows; n++)
                        {
                            double sum = 0, size = 0; for (int k = 0; k < wide; k++) { double term = input[r * wide + k] * values[n * wide + k]; sum += term; size += Math.Abs(term); }
                            double off = Math.Abs(got[r * rows + n] - sum) / Math.Max(size, 1e-9); worst = Math.Max(worst, off);
                            if (!(off < 3e-6)) throw new Exception($"{f.Bits} bits in blocks of {f.Block}, fp16 scales {f.Half}, zero points {f.Zeros}, signed {f.Signed}, {m} x {wide} x {rows}: [{r},{n}] is {got[r * rows + n]}, want {sum}");
                        }
                    for (int i = m * rows; i < stale.Length; i++) if (got[i] != 777f) throw new Exception($"{m} x {wide} x {rows}: written behind the result");
                }
                // the rows themselves: exact but for the rounding of one product; negative numbers count from the end, a row that is not there is zeros
                var choice = new float[] { 3, -1, 0, rows, -rows - 1, rows - 1 }; using var which = accelerator.Allocate1D(choice); using var found = accelerator.Allocate1D<float>(choice.Length * wide);
                kernels.Rows(which.View, table, found.View, choice.Length); await accelerator.SynchronizeAsync(); var row = await found.CopyToHostAsync<float>(0, choice.Length * wide);
                for (int i = 0; i < row.Length; i++)
                {
                    int r = (int)choice[i / wide]; if (r < 0) r += rows; double want = r >= 0 && r < rows ? values[r * wide + i % wide] : 0;
                    if (!(Math.Abs(row[i] - want) <= 3e-7 * Math.Abs(want) + 1e-12)) throw new Exception($"{f.Bits} bits in blocks of {f.Block}, zero points {f.Zeros}, signed {f.Signed}: value {i % wide} of row {choice[i / wide]} is {row[i]}, want {want}");
                }
            }
        return $"{products} products, largest error {worst:E1} of the sum of the terms; kernels: {string.Join(", ", used)}";
    });

    [TestMethod(Timeout = 300000)]
    public async Task<string> PackedWeights_Session_KeepsTheBytesOfTheFile() => await RunTestWithResult(async accelerator =>
    {
        var http = GetHttpClient() ?? throw new UnsupportedTestException("HttpClient not available");
        var (cases, values) = await LoadNodeCases(http, "ort_tests"); int kept = 0; long bytes = 0;
        foreach (var c in cases.Where(c => c.Ops.Any(op => op.EndsWith(".MatMulNBits") || op.EndsWith(".GatherBlockQuantized") || op.EndsWith(".QMoE"))))
        {
            // the weights in the file: codes, scales and zero points
            var graph = Onnx.OnnxParser.Parse(c.Model).Graph; var node = graph.Nodes.First(n => n.OpType is "MatMulNBits" or "GatherBlockQuantized" or "QMoE"); bool experts = node.OpType == "QMoE"; int first = node.OpType == "MatMulNBits" ? 1 : 0;
            var parts = (experts ? Operators.ExpertForms.Slots.SelectMany(s => s).Where(i => i >= 0) : new[] { first, 2, 3 }).Where(i => i < node.Inputs.Count && node.Inputs[i] != "").Select(i => graph.Initializers.FirstOrDefault(t => t.Name == node.Inputs[i])).ToArray(); if (parts.Any(p => p == null)) continue;
            long file = parts.Sum(p => (p!.ByteCount + (experts ? 19 : 15)) & ~15L);
            foreach (bool streamed in new[] { false, true })
            {
                var error = await RunNodeCase(accelerator, c, false, values, streamed, session => { if (session.PackedWeightBytes != file) throw new Exception($"{session.PackedWeightBytes} bytes on the device for {file} in the file"); kept++; bytes += file; });
                if (error != null) throw new Exception($"{c.Name}{(streamed ? " from a stream" : "")}: {error}");
            }
        }
        if (kept < 100) throw new Exception($"only {kept} sessions kept their weights packed");
        return $"{kept} sessions, {bytes} bytes on the device as in the files, results as ONNX Runtime's";
    });
}
