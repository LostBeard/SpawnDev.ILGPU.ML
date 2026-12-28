using System.Diagnostics;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.ML;
using SpawnDev.ILGPU.ML.GGUF;
using SpawnDev.ILGPU.ML.Kernels;

/// <summary>
/// A prototype, not a test: one row times a Q8_0 and a Q4_0 matrix (a decode step) on the Velocity backend. VELGEMV [outputs = 16384] [inputs = 4096] [runs = 15]
/// Compared are the library's kernel of today (32 lanes a row, six barriers), a kernel of a lane a row over eight interleaved rows without barriers, and the same layout by hand in AVX2
/// (the idea of pull request 6 by Joshua and Kira, with fp32 inputs in place of its int8 ones): the last says what the processor can do, so the gap to it is the backend's.
/// </summary>
internal static class VelocityGemvBench
{
    private const int Rows = 8, Block = 32, Quads = Block / 4;

    // Output i belongs to lane i & 7 of a group of eight rows. The words of the eight rows lie beside each other, so a warp's load is one 256-bit load, and the input is the same for all lanes.
    // A sum for each byte of a word: one sum would wait for its own last addition.
    private static void InterleavedImpl(Index1D i, ArrayView1D<float, Stride1D.Dense> x, ArrayView1D<int, Stride1D.Dense> w, ArrayView1D<float, Stride1D.Dense> scales, ArrayView1D<float, Stride1D.Dense> output, int K)
    {
        int blocks = K / Block, group = i / Rows, row = i % Rows;
        float s0 = 0f, s1 = 0f, s2 = 0f, s3 = 0f;
        for (int b = 0; b < blocks; b++)
        {
            int at = (group * blocks + b) * Rows;
            float d = scales[at + row], a0 = 0f, a1 = 0f, a2 = 0f, a3 = 0f;
            for (int j = 0; j < Quads; j++)
            {
                int q = w[(at * Quads) + j * Rows + row], k = b * Block + j * 4;
                a0 = float.MultiplyAddEstimate(x[k], (q << 24) >> 24, a0);
                a1 = float.MultiplyAddEstimate(x[k + 1], (q << 16) >> 24, a1);
                a2 = float.MultiplyAddEstimate(x[k + 2], (q << 8) >> 24, a2);
                a3 = float.MultiplyAddEstimate(x[k + 3], q >> 24, a3);
            }
            s0 = float.MultiplyAddEstimate(d, a0, s0); s1 = float.MultiplyAddEstimate(d, a1, s1);
            s2 = float.MultiplyAddEstimate(d, a2, s2); s3 = float.MultiplyAddEstimate(d, a3, s3);
        }
        output[i] = (s0 + s1) + (s2 + s3);
    }

    // The same with a work group for eight rows: the number of the group is the same in all lanes as it stands, no i / 8 to see through.
    private static void InterleavedGroupsImpl(ArrayView1D<float, Stride1D.Dense> x, ArrayView1D<int, Stride1D.Dense> w, ArrayView1D<float, Stride1D.Dense> scales, ArrayView1D<float, Stride1D.Dense> output, int K)
    {
        int blocks = K / Block, group = Grid.IdxX, row = Group.IdxX;
        float s0 = 0f, s1 = 0f, s2 = 0f, s3 = 0f;
        for (int b = 0; b < blocks; b++)
        {
            int at = (group * blocks + b) * Rows;
            float d = scales[at + row], a0 = 0f, a1 = 0f, a2 = 0f, a3 = 0f;
            for (int j = 0; j < Quads; j++)
            {
                int q = w[(at * Quads) + j * Rows + row], k = b * Block + j * 4;
                a0 = float.MultiplyAddEstimate(x[k], (q << 24) >> 24, a0);
                a1 = float.MultiplyAddEstimate(x[k + 1], (q << 16) >> 24, a1);
                a2 = float.MultiplyAddEstimate(x[k + 2], (q << 8) >> 24, a2);
                a3 = float.MultiplyAddEstimate(x[k + 3], q >> 24, a3);
            }
            s0 = float.MultiplyAddEstimate(d, a0, s0); s1 = float.MultiplyAddEstimate(d, a1, s1);
            s2 = float.MultiplyAddEstimate(d, a2, s2); s3 = float.MultiplyAddEstimate(d, a3, s3);
        }
        output[group * Rows + row] = (s0 + s1) + (s2 + s3);
    }

    // The layout that can take the place of the file's in its own buffer: two blocks of eight rows are 8 words of fp16 scales (a row's word has the scale of the first block in its low half, that of the second in the high one)
    // and then the words of the first and of the second block, as many bytes as the 16 blocks have in the file. Every load of a warp is one vector.
    private static float Scale(int half)
    {
        float size = Interop.IntAsFloat((uint)(half & 0x7fff) << 13) * 5.192296858534828E+33f;      // 2^112: the exponent's other bias, right for the smallest numbers too
        return (half & 0x8000) != 0 ? -size : size;
    }

    private static void InPlaceImpl(Index1D i, ArrayView1D<float, Stride1D.Dense> x, ArrayView1D<int, Stride1D.Dense> w, ArrayView1D<float, Stride1D.Dense> output, int K)
    {
        const int Pair = Rows + 2 * Quads * Rows;
        int pairs = K / (2 * Block), group = i / Rows, row = i % Rows;
        float s0 = 0f, s1 = 0f, s2 = 0f, s3 = 0f;
        for (int p = 0; p < pairs; p++)
        {
            int at = (group * pairs + p) * Pair, both = w[at + row];
            for (int h = 0; h < 2; h++)
            {
                int first = at + Rows + h * Quads * Rows, from = (2 * p + h) * Block;
                float a0 = 0f, a1 = 0f, a2 = 0f, a3 = 0f;
                for (int j = 0; j < Quads; j++)
                {
                    int q = w[first + j * Rows + row], k = from + j * 4;
                    a0 = float.MultiplyAddEstimate(x[k], (q << 24) >> 24, a0);
                    a1 = float.MultiplyAddEstimate(x[k + 1], (q << 16) >> 24, a1);
                    a2 = float.MultiplyAddEstimate(x[k + 2], (q << 8) >> 24, a2);
                    a3 = float.MultiplyAddEstimate(x[k + 3], q >> 24, a3);
                }
                float d = Scale(both >> (16 * h));
                s0 = float.MultiplyAddEstimate(d, a0, s0); s1 = float.MultiplyAddEstimate(d, a1, s1);
                s2 = float.MultiplyAddEstimate(d, a2, s2); s3 = float.MultiplyAddEstimate(d, a3, s3);
            }
        }
        output[i] = (s0 + s1) + (s2 + s3);
    }

    private static void InPlaceQ4Impl(Index1D i, ArrayView1D<float, Stride1D.Dense> x, ArrayView1D<int, Stride1D.Dense> w, ArrayView1D<float, Stride1D.Dense> output, int K)
    {
        const int Pair = Rows + Quads * Rows;
        int pairs = K / (2 * Block), group = i / Rows, row = i % Rows;
        float s = 0f;
        for (int p = 0; p < pairs; p++)
        {
            int at = (group * pairs + p) * Pair, both = w[at + row];
            for (int h = 0; h < 2; h++)
            {
                int first = at + Rows + h * (Quads / 2) * Rows, from = (2 * p + h) * Block;
                float a0 = 0f, a1 = 0f, a2 = 0f, a3 = 0f, h0 = 0f, h1 = 0f, h2 = 0f, h3 = 0f;
                for (int j = 0; j < Quads / 2; j++)
                {
                    int q = w[first + j * Rows + row] ^ unchecked((int)0x88888888), k = from + j * 4;
                    a0 = float.MultiplyAddEstimate(x[k], (q << 28) >> 28, a0); h0 = float.MultiplyAddEstimate(x[k + 16], (q << 24) >> 28, h0);
                    a1 = float.MultiplyAddEstimate(x[k + 1], (q << 20) >> 28, a1); h1 = float.MultiplyAddEstimate(x[k + 17], (q << 16) >> 28, h1);
                    a2 = float.MultiplyAddEstimate(x[k + 2], (q << 12) >> 28, a2); h2 = float.MultiplyAddEstimate(x[k + 18], (q << 8) >> 28, h2);
                    a3 = float.MultiplyAddEstimate(x[k + 3], (q << 4) >> 28, a3); h3 = float.MultiplyAddEstimate(x[k + 19], q >> 28, h3);
                }
                s = float.MultiplyAddEstimate(Scale(both >> (16 * h)), ((a0 + a1) + (a2 + a3)) + ((h0 + h1) + (h2 + h3)), s);
            }
        }
        output[i] = s;
    }

    // The kernel above for one group of rows, by hand.
    private static unsafe void ByHand(int group, float* x, int* w, float* scales, float* output, int K)
    {
        int blocks = K / Block;
        Vector256<float> s0 = default, s1 = default, s2 = default, s3 = default;
        for (int b = 0; b < blocks; b++)
        {
            long at = ((long)group * blocks + b) * Rows;
            var d = Avx.LoadVector256(scales + at);
            Vector256<float> a0 = default, a1 = default, a2 = default, a3 = default;
            for (int j = 0; j < Quads; j++)
            {
                var q = Avx.LoadVector256(w + at * Quads + j * Rows); float* k = x + b * Block + j * 4;
                a0 = Fma.MultiplyAdd(Avx.BroadcastScalarToVector256(k), Avx.ConvertToVector256Single(Avx2.ShiftRightArithmetic(Avx2.ShiftLeftLogical(q, 24), 24)), a0);
                a1 = Fma.MultiplyAdd(Avx.BroadcastScalarToVector256(k + 1), Avx.ConvertToVector256Single(Avx2.ShiftRightArithmetic(Avx2.ShiftLeftLogical(q, 16), 24)), a1);
                a2 = Fma.MultiplyAdd(Avx.BroadcastScalarToVector256(k + 2), Avx.ConvertToVector256Single(Avx2.ShiftRightArithmetic(Avx2.ShiftLeftLogical(q, 8), 24)), a2);
                a3 = Fma.MultiplyAdd(Avx.BroadcastScalarToVector256(k + 3), Avx.ConvertToVector256Single(Avx2.ShiftRightArithmetic(q, 24)), a3);
            }
            s0 = Fma.MultiplyAdd(d, a0, s0); s1 = Fma.MultiplyAdd(d, a1, s1); s2 = Fma.MultiplyAdd(d, a2, s2); s3 = Fma.MultiplyAdd(d, a3, s3);
        }
        Avx.Store(output + (long)group * Rows, Avx.Add(Avx.Add(s0, s1), Avx.Add(s2, s3)));
    }

    // Q4_0: a word holds values j * 4 .. + 3 of its block in the low halves of its bytes and those 16 further in the high ones, each 8 too large. With the top bit of every half turned over they are
    // signed numbers of four bits, so two shifts give the value. Eight sums, one for each value of a word.
    private static void InterleavedQ4Impl(Index1D i, ArrayView1D<float, Stride1D.Dense> x, ArrayView1D<int, Stride1D.Dense> w, ArrayView1D<float, Stride1D.Dense> scales, ArrayView1D<float, Stride1D.Dense> output, int K)
    {
        int blocks = K / Block, group = i / Rows, row = i % Rows;
        float s = 0f;
        for (int b = 0; b < blocks; b++)
        {
            int at = (group * blocks + b) * Rows;
            float a0 = 0f, a1 = 0f, a2 = 0f, a3 = 0f, h0 = 0f, h1 = 0f, h2 = 0f, h3 = 0f;
            for (int j = 0; j < Quads / 2; j++)
            {
                int q = w[(at * (Quads / 2)) + j * Rows + row] ^ unchecked((int)0x88888888), k = b * Block + j * 4;
                a0 = float.MultiplyAddEstimate(x[k], (q << 28) >> 28, a0); h0 = float.MultiplyAddEstimate(x[k + 16], (q << 24) >> 28, h0);
                a1 = float.MultiplyAddEstimate(x[k + 1], (q << 20) >> 28, a1); h1 = float.MultiplyAddEstimate(x[k + 17], (q << 16) >> 28, h1);
                a2 = float.MultiplyAddEstimate(x[k + 2], (q << 12) >> 28, a2); h2 = float.MultiplyAddEstimate(x[k + 18], (q << 8) >> 28, h2);
                a3 = float.MultiplyAddEstimate(x[k + 3], (q << 4) >> 28, a3); h3 = float.MultiplyAddEstimate(x[k + 19], q >> 28, h3);
            }
            s = float.MultiplyAddEstimate(scales[at + row], ((a0 + a1) + (a2 + a3)) + ((h0 + h1) + (h2 + h3)), s);
        }
        output[i] = s;
    }

    private static unsafe void ByHandQ4(int group, float* x, int* w, float* scales, float* output, int K)
    {
        int blocks = K / Block; var s = Vector256<float>.Zero; var turn = Vector256.Create(unchecked((int)0x88888888));
        for (int b = 0; b < blocks; b++)
        {
            long at = ((long)group * blocks + b) * Rows;
            Vector256<float> a0 = default, a1 = default, a2 = default, a3 = default, h0 = default, h1 = default, h2 = default, h3 = default;
            for (int j = 0; j < Quads / 2; j++)
            {
                var q = Avx2.Xor(Avx.LoadVector256(w + at * (Quads / 2) + j * Rows), turn); float* k = x + b * Block + j * 4;
                a0 = Fma.MultiplyAdd(Avx.BroadcastScalarToVector256(k), Avx.ConvertToVector256Single(Avx2.ShiftRightArithmetic(Avx2.ShiftLeftLogical(q, 28), 28)), a0);
                h0 = Fma.MultiplyAdd(Avx.BroadcastScalarToVector256(k + 16), Avx.ConvertToVector256Single(Avx2.ShiftRightArithmetic(Avx2.ShiftLeftLogical(q, 24), 28)), h0);
                a1 = Fma.MultiplyAdd(Avx.BroadcastScalarToVector256(k + 1), Avx.ConvertToVector256Single(Avx2.ShiftRightArithmetic(Avx2.ShiftLeftLogical(q, 20), 28)), a1);
                h1 = Fma.MultiplyAdd(Avx.BroadcastScalarToVector256(k + 17), Avx.ConvertToVector256Single(Avx2.ShiftRightArithmetic(Avx2.ShiftLeftLogical(q, 16), 28)), h1);
                a2 = Fma.MultiplyAdd(Avx.BroadcastScalarToVector256(k + 2), Avx.ConvertToVector256Single(Avx2.ShiftRightArithmetic(Avx2.ShiftLeftLogical(q, 12), 28)), a2);
                h2 = Fma.MultiplyAdd(Avx.BroadcastScalarToVector256(k + 18), Avx.ConvertToVector256Single(Avx2.ShiftRightArithmetic(Avx2.ShiftLeftLogical(q, 8), 28)), h2);
                a3 = Fma.MultiplyAdd(Avx.BroadcastScalarToVector256(k + 3), Avx.ConvertToVector256Single(Avx2.ShiftRightArithmetic(Avx2.ShiftLeftLogical(q, 4), 28)), a3);
                h3 = Fma.MultiplyAdd(Avx.BroadcastScalarToVector256(k + 19), Avx.ConvertToVector256Single(Avx2.ShiftRightArithmetic(q, 28)), h3);
            }
            s = Fma.MultiplyAdd(Avx.LoadVector256(scales + at), Avx.Add(Avx.Add(Avx.Add(a0, a1), Avx.Add(a2, a3)), Avx.Add(Avx.Add(h0, h1), Avx.Add(h2, h3))), s);
        }
        Avx.Store(output + (long)group * Rows, s);
    }

    public static async Task<int> RunAsync(string[] args)
    {
        int N = args.Length > 1 ? int.Parse(args[1]) : 16384, K = args.Length > 2 ? int.Parse(args[2]) : 4096, runs = args.Length > 3 ? int.Parse(args[3]) : 15;
        if (N % Rows != 0 || K % 64 != 0) throw new ArgumentException($"outputs in eights, inputs in 64s: {N} x {K}");
        using var ctx = MLContext.Create().ToContext();
        using var acc = MLContext.CreateCpuAccelerator(ctx);
        Console.WriteLine($"# {acc.AcceleratorType} ({acc.Name}), warps of {acc.WarpSize}, {Environment.ProcessorCount} logical processors; {N} x {K}");
        if (acc.AcceleratorType != AcceleratorType.Velocity) { Console.WriteLine("not Velocity: nothing to compare"); return 1; }
        foreach (var type in new[] { GGMLType.Q8_0, GGMLType.Q4_0 }) await CompareAsync(acc, type, N, K, runs);
        return 0;
    }

    private static async Task CompareAsync(Accelerator acc, GGMLType type, int N, int K, int runs)
    {
        bool q4 = type == GGMLType.Q4_0; int perBlock = q4 ? Quads / 2 : Quads;        // words
        Console.WriteLine($" {type}:");

        // the matrix as the file has it (fp16 scale, 32 values; a row after the other), and in eights
        int BlockBytes = 2 + 4 * perBlock, blocks = K / Block; var rng = new Random(7);
        var file = new byte[(long)N * blocks * BlockBytes]; rng.NextBytes(file);
        var scales = new float[(long)N * blocks]; var words = new int[(long)N * blocks * perBlock];
        int pair = Rows + 2 * perBlock * Rows; var inPlace = new int[file.LongLength / 4];      // the bytes of the file in another order
        var x = new float[K]; for (int k = 0; k < K; k++) x[k] = (float)(rng.NextDouble() * 2 - 1);
        var truth = new double[N];
        Parallel.For(0, N, n =>
        {
            var r = new Random(1000 + n); double sum = 0;
            for (int b = 0; b < blocks; b++)
            {
                var block = file.AsSpan((int)(((long)n * blocks + b) * BlockBytes), BlockBytes);
                var scale = (System.Half)((0.001 + 0.01 * r.NextDouble()) * (r.Next(2) * 2 - 1));      // Q4_0 has scales of both signs
                MemoryMarshal.Write(block, scale);
                long at = ((long)(n / Rows) * blocks + b) * Rows; scales[at + n % Rows] = (float)scale;
                for (int j = 0; j < perBlock; j++) words[at * perBlock + j * Rows + n % Rows] = MemoryMarshal.Read<int>(block[(2 + 4 * j)..]);
                long pairAt = ((long)(n / Rows) * (blocks / 2) + b / 2) * pair; int row = n % Rows;
                inPlace[pairAt + row] |= BitConverter.HalfToUInt16Bits(scale) << (b % 2 * 16);
                for (int j = 0; j < perBlock; j++) inPlace[pairAt + Rows + (b % 2 * perBlock + j) * Rows + row] = MemoryMarshal.Read<int>(block[(2 + 4 * j)..]);
                for (int v = 0; v < Block; v++) sum += (double)(float)scale * (q4 ? (v < 16 ? block[2 + v] & 15 : block[2 + v - 16] >> 4) - 8 : (sbyte)block[2 + v]) * x[b * Block + v];
            }
            truth[n] = sum;
        });

        using var xB = acc.Allocate1D(x); using var fileB = acc.Allocate1D(file); using var scalesB = acc.Allocate1D(scales); using var wordsB = acc.Allocate1D(words); using var inPlaceB = acc.Allocate1D(inPlace); using var outB = acc.Allocate1D<float>(N);
        using var today = new FusedDequantMatMul(acc);
        var interleaved = acc.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<int, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int>(q4 ? InterleavedQ4Impl : InterleavedImpl);
        double largest = truth.Max(Math.Abs), gb = file.LongLength / 1e9;

        async Task Measure(string name, Action run, Func<float[]>? result = null)
        {
            run(); await acc.SynchronizeAsync();                     // the first run compiles
            var times = new List<double>();
            for (int i = 0; i < runs && (i < 3 || times.Sum() < 5000); i++) { var clock = Stopwatch.StartNew(); run(); await acc.SynchronizeAsync(); times.Add(clock.Elapsed.TotalMilliseconds); }
            var got = result?.Invoke() ?? outB.GetAsArray1D(); double off = 0; for (int n = 0; n < N; n++) off = Math.Max(off, Math.Abs(got[n] - truth[n]) / largest);
            times.Sort(); double ms = times[times.Count / 2];
            Console.WriteLine($"  {name,-44} median {ms,8:F2} ms of {times.Count} (best {times[0]:F2}, worst {times[^1]:F2}), {gb / ms * 1000,6:F1} GB/s, off by at most {off:E1} of the largest output");
        }

        await Measure("today's kernel (the way a decode step takes)", () => today.Forward(xB.View, fileB.View, outB.View, 1, K, N, type));
        Console.WriteLine($"    (the rows' kernel: {today.LastRowsKernel ?? "none, a GEMV of Forward's own"})");
        await Measure("a lane a row, eight rows, no barrier", () => interleaved(N, xB.View, wordsB.View, scalesB.View, outB.View, K));
        var placed = acc.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<int, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int>(q4 ? InPlaceQ4Impl : InPlaceImpl);
        await Measure("the same in the file's own bytes, fp16 scales", () => placed(N, xB.View, inPlaceB.View, outB.View, K));
        if (!q4)
        {
            var groups = acc.LoadStreamKernel<ArrayView1D<float, Stride1D.Dense>, ArrayView1D<int, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int>(InterleavedGroupsImpl);
            await Measure("the same, a work group for eight rows", () => groups(new KernelConfig(N / Rows, Rows), xB.View, wordsB.View, scalesB.View, outB.View, K));
        }
        if (Avx2.IsSupported && Fma.IsSupported)
        {
            var hand = new float[N];
            unsafe void Hand()
            {
                fixed (float* px = x, ps = scales, po = hand) fixed (int* pw = words)
                {
                    float* cx = px, cs = ps, co = po; int* cw = pw;
                    Parallel.For(0, N / Rows, g => { if (q4) ByHandQ4(g, cx, cw, cs, co, K); else ByHand(g, cx, cw, cs, co, K); });
                }
            }
            await Measure("the same layout by hand (AVX2)", Hand, () => hand);
        }
        // what a launch costs when there is next to nothing to do
        var tiny = Stopwatch.StartNew(); const int Launches = 2000; for (int i = 0; i < Launches; i++) interleaved(Rows, xB.View, wordsB.View, scalesB.View, outB.View, Block); await acc.SynchronizeAsync();
        Console.WriteLine($"  a launch of 8 outputs with 32 inputs: {tiny.Elapsed.TotalMilliseconds * 1000 / Launches:F1} us");
    }
}
