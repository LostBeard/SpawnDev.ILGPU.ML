using System.Runtime.InteropServices;
using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.GGUF;
using SpawnDev.ILGPU.ML.Kernels;
using SpawnDev.ILGPU.ML.Tensors;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.ML.Demo.Shared.UnitTests;

public abstract partial class MLTestBase
{
    /// <summary>
    /// Matrices in rows of eight (<see cref="InterleavedRows"/>, processor only) give the sums of the file's blocks computed in double precision: scales of both signs, zero and the smallest fp16 numbers, every value a byte can
    /// have, one row and several, and a scratch that holds one group of rows only, so the reordering goes in parts.
    /// </summary>
    [TestMethod(Timeout = 120000)]
    public async Task InterleavedRows_MatchTheFilesBlocks() => await RunTest(async accelerator =>
    {
        if (accelerator.AcceleratorType != AcceleratorType.Velocity) throw new UnsupportedTestException("the layout is for the processor (Velocity)");
        using var rows = new InterleavedRows(accelerator);
        foreach (var type in new[] { GGMLType.Q8_0, GGMLType.Q4_0, GGMLType.Q5_0, GGMLType.Q4_K, GGMLType.Q5_K, GGMLType.Q6_K, GGMLType.F16, GGMLType.BF16 })
            foreach (var (M, K, N) in new[] { (1, 64, 8), (1, 192, 40), (1, 768, 24), (5, 256, 24), (8, 128, 16), (3, 2048, 512), (11, 896, 128), (9, 1280, 64) })
            {
                bool ofK = type is GGMLType.Q4_K or GGMLType.Q5_K or GGMLType.Q6_K; if (ofK && K % 256 != 0) continue;
                int blockBytes = FileBlockBytes(type), blocks = K / (ofK ? 256 : 32); var rng = new Random(K + N); var file = new byte[N * blocks * blockBytes]; rng.NextBytes(file);
                if (type is GGMLType.F16 or GGMLType.BF16) for (int i = 0; i < N * K; i++) { double v = i % 29 == 4 ? 0 : i % 31 == 9 ? 3e-6 : rng.NextDouble() * 2 - 1; if (type == GGMLType.F16) MemoryMarshal.Write(file.AsSpan(2 * i), (System.Half)v); else MemoryMarshal.Write(file.AsSpan(2 * i), (BFloat16)(float)v); }
                else for (int b = 0; b < N * blocks; b++)
                    for (int part = 0; part < (type is GGMLType.Q4_K or GGMLType.Q5_K ? 2 : 1); part++)        // a K type's second scale is that of its minimums
                    {
                        int c = b + 7 * part; var scale = c % 17 == 3 ? (System.Half)0 : c % 17 == 5 ? BitConverter.UInt16BitsToHalf((ushort)(1 + b % 900)) : (System.Half)((0.001 + 0.05 * rng.NextDouble()) * (rng.Next(2) * 2 - 1));
                        MemoryMarshal.Write(file.AsSpan(b * blockBytes + (type == GGMLType.Q6_K ? 208 : 2 * part)), scale);
                    }
                var x = new float[M * K]; for (int i = 0; i < x.Length; i++) x[i] = (float)(rng.NextDouble() * 4 - 2);
                var values = new (double Up, double Down)[N * K]; for (int i = 0; i < values.Length; i++) values[i] = FileValue(type, file, i);      // rows follow each other without a gap
                var want = new double[M * N]; var size = new double[M * N];      // size: the sum of the terms' sizes, what rounding is measured by
                for (int m = 0; m < M; m++)
                    for (int n = 0; n < N; n++)
                        for (int k = 0; k < K; k++) { var (up, down) = values[n * K + k]; double by = x[m * K + k]; want[m * N + n] += (up - down) * by; size[m * N + n] += (Math.Abs(up) + Math.Abs(down)) * Math.Abs(by); }
                using var w = accelerator.Allocate1D(file); using var xB = accelerator.Allocate1D(x); using var y = accelerator.Allocate1D<float>(M * N);
                rows.Interleave(w.View, N, K, type, scratchBytes: 1);
                rows.Forward(xB.View, w.View, y.View, M, K, N, type); var got = await y.CopyToHostAsync<float>();
                for (int i = 0; i < got.Length; i++)
                    if (!(Math.Abs(got[i] - want[i]) <= 2e-6 * size[i])) throw new Exception($"{type} {M} x {K} x {N}: output {i} is {got[i]}, wanted {want[i]:G9}");
                // whole rows of it: from the front, the end, from behind, and one that is not there. Bit for bit, except where a minimum is taken off
                var ask = new[] { 0, N - 1, 5, -1, -N, N, 7 }; using var askB = accelerator.Allocate1D(Array.ConvertAll(ask, a => (float)a)); using var found = accelerator.Allocate1D<float>(ask.Length * K);
                rows.Gather(w.View, askB.View, found.View, ask.Length, K, N, type); var read = await found.CopyToHostAsync<float>();
                for (int i = 0; i < read.Length; i++)
                {
                    int n = ask[i / K]; if (n < 0) n += N; var (up, down) = n < N ? values[n * K + i % K] : default;
                    if (!(Math.Abs(read[i] - (up - down)) <= (down == 0 ? 0 : 2e-7 * (Math.Abs(up) + Math.Abs(down))))) throw new Exception($"{type} {N} x {K}, row {ask[i / K]}, value {i % K}: {read[i]}, wanted {up - down:G9}");
                }
            }
        foreach (var (type, N, K) in new[] { (GGMLType.Q8_0, 12, 64), (GGMLType.Q8_0, 8, 96), (GGMLType.Q4_K, 8, 64), (GGMLType.Q6_K, 12, 256), (GGMLType.Q4_1, 8, 256), (GGMLType.F16, 8, 96) })
            if (InterleavedRows.Fits(accelerator, type, N, K)) throw new Exception($"{type} {N} x {K} does not fit this layout");
    });

    private static int FileBlockBytes(GGMLType type) => type switch { GGMLType.Q8_0 => 34, GGMLType.Q4_0 => 18, GGMLType.Q5_0 => 22, GGMLType.Q4_K => 144, GGMLType.Q5_K => 176, GGMLType.F16 or GGMLType.BF16 => 64, _ => 210 };

    // Value i of a matrix as the file has it, from the description of the format (ggml-quants.c): what is added and, for Q4_K and Q5_K, the minimum taken off.
    private static (double Up, double Down) FileValue(GGMLType type, byte[] file, int i)
    {
        int per = type is GGMLType.Q4_K or GGMLType.Q5_K or GGMLType.Q6_K ? 256 : 32, v = i % per; var b = file.AsSpan(i / per * FileBlockBytes(type), FileBlockBytes(type)); static double Half(ReadOnlySpan<byte> at) => (double)MemoryMarshal.Read<System.Half>(at);
        switch (type)
        {
            case GGMLType.F16: return (Half(b[(2 * v)..]), 0);
            case GGMLType.BF16: return (BitConverter.Int32BitsToSingle(MemoryMarshal.Read<ushort>(b[(2 * v)..]) << 16), 0);
            case GGMLType.Q8_0: return (Half(b) * (sbyte)b[2 + v], 0);
            case GGMLType.Q4_0: return (Half(b) * ((v < 16 ? b[2 + v] & 15 : b[v - 14] >> 4) - 8), 0);
            case GGMLType.Q5_0: return (Half(b) * (((v < 16 ? b[6 + v] & 15 : b[v - 10] >> 4) | (b[2 + v / 8] >> (v % 8) & 1) << 4) - 16), 0);
            case GGMLType.Q6_K:
            {
                int h = v / 128, r = v % 128, l = r % 32, part = r / 32, low = b[64 * h + 32 * (part % 2) + l], two = b[128 + 32 * h + l] >> (2 * part) & 3;
                return ((float)(Half(b[208..]) * (sbyte)b[192 + v / 16]) * (double)(((part < 2 ? low & 15 : low >> 4) | two << 4) - 32), 0);
            }
            default:
            {
                int sub = v / 32, l = v % 32, q = b[(type == GGMLType.Q5_K ? 48 : 16) + v / 64 * 32 + l]; q = sub % 2 == 0 ? q & 15 : q >> 4; if (type == GGMLType.Q5_K) q |= (b[16 + l] >> sub & 1) << 4;
                var s = b[4..16]; int scale = sub < 4 ? s[sub] & 63 : s[sub + 4] & 15 | s[sub - 4] >> 6 << 4, least = sub < 4 ? s[sub + 4] & 63 : s[sub + 4] >> 4 | s[sub] >> 6 << 4;
                return (Half(b) * scale * q, Half(b[2..]) * least);
            }
        }
    }

    /// <summary>
    /// A model on the processor keeps its matrices in rows of eight (each type that can be) and gives the logits it has without that: read from bytes and from a stream, for a prompt and for one token. The table of words, which is the output
    /// matrix too, is read in that order by the lookup as well. In a graph that somebody changes (training) everything stays as the file has it.
    /// </summary>
    [TestMethod(Timeout = 120000)]
    public async Task InterleavedRows_AModelGivesTheSameLogits() => await RunTest(async accelerator =>
    {
        if (accelerator.AcceleratorType != AcceleratorType.Velocity) throw new UnsupportedTestException("the layout is for the processor (Velocity)");
        const int Embd = 256, Vocab = 64; bool was = InterleavedRows.Enabled; double most = 0; var tokens = new[] { 3, 50, 0, 17, 63, 17, 9 };
        try
        {
            foreach (var type in new[] { GGMLType.Q8_0, GGMLType.Q4_0, GGMLType.Q5_0, GGMLType.Q4_K, GGMLType.Q5_K, GGMLType.Q6_K })
            {
                var file = BuildTinyQuantizedLlamaGGUF(Embd, Vocab, 512, 64, new Random(77 + (int)type), linears: type);
                async Task<float[]> Logits(InferenceSession session, int count)
                {
                    using var ids = accelerator.Allocate1D(tokens[..count].Select(i => (float)i).ToArray()); var o = await session.RunAsync(new Dictionary<string, Tensor> { ["input_ids"] = new Tensor(ids.View, new[] { 1, count }, "input_ids") });
                    var all = await o["logits"].Data.SubView(0, count * Vocab).CopyToHostAsync(); session.ReturnOutputs(o); return all;
                }
                static string[] InRows(InferenceSession session) => session.RegisteredOperators.QuantizedWeightTypes!.Where(t => InterleavedRows.InFile(t.Value) != null).Select(t => t.Key).ToArray();
                InterleavedRows.Enabled = false; float[] wantAll, wantOne;
                using (var plain = InferenceSession.CreateFromGGUF(accelerator, file)) { if (InRows(plain).Length != 0) throw new Exception("turned off, and matrices are in rows of eight"); wantAll = await Logits(plain, tokens.Length); wantOne = await Logits(plain, 1); }
                InterleavedRows.Enabled = true;
                using (var changed = InferenceSession.CreateFromGGUF(accelerator, file, null, false, (_, _) => { })) if (InRows(changed).Length != 0) throw new Exception("a changed graph has matrices in rows of eight");
                foreach (bool streamed in new[] { false, true })
                {
                    using var session = streamed ? await InferenceSession.CreateFromGGUFStreamAsync(accelerator, new MemoryStream(file)) : InferenceSession.CreateFromGGUF(accelerator, file);
                    var rows = InRows(session); if (rows.Length != 9) throw new Exception($"{type}, streamed {streamed}: {rows.Length} of the 9 names (7 matrices, the table and the output matrix that is the same bytes) are in rows of eight: {string.Join(", ", rows)}");
                    foreach (var (want, count) in new[] { (wantAll, tokens.Length), (wantOne, 1) })
                    {
                        var got = await Logits(session, count); double top = want.Max(Math.Abs), off = want.Zip(got, (a, b) => Math.Abs((double)a - b)).Max() / top; most = Math.Max(most, off);
                        if (!(top > 1e-3) || !double.IsFinite(top) || !(off <= 1e-4)) throw new Exception($"{type}, streamed {streamed}, {count} tokens: off by {off:E1} of the largest logit, {top}");
                    }
                }
            }
        }
        finally { InterleavedRows.Enabled = was; }
        return $"off by {most:E1} of the largest logit";
    });
}
