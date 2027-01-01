using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.GGUF;
using F4 = SpawnDev.ILGPU.ML.Kernels.Vec4LoadMatMul.F4;

namespace SpawnDev.ILGPU.ML.Kernels;

// One row (a token) times a Q4_K matrix with 16-bit inputs on packed dot products of bytes, above all for WebGPU (dot4I8Packed / dot4U8Packed). The same numbers as Row16 (CUDA's dp2a, a pair times two bytes): 32 inputs rounded to
// 16 bits by their largest. A 16-bit number is 256 times its high byte (signed) plus its low byte (unsigned), so two dot products give the exact sum of four weights times four inputs, where fp32 takes four
// conversions and four multiply-adds. A thread has one unit of 64 weights and goes once, whatever the width (EvenRows' layout).
public partial class FusedDequantMatMul
{
    /// <summary>Whether one row of Q4_K runs with 16-bit inputs on packed dot products. null = on WebGPU where the chip gained by it (<see cref="PackedByItself"/>), for matrices of <see cref="PackedMinWeights"/> weights or more. Env GGUF_PACKED_ROWS=0 / 1. Never in a model that drafts (<see cref="RowsAlike"/>).
    /// MEASURED by turns (Chrome, RTX 4070, 2026-12-29, medians): 2560 -> 10240 120 -> 86 us, 10240 -> 2560 99 -> 84, 1536 -> 12288 79 -> 64, 12288 -> 1536 96 -> 67, 4096 -> 14336 183 -> 126, 14336 -> 4096 198 -> 133, 2560 -> 2560 54 -> 50; 1536 -> 2048 and 2560 -> 1024 2 us slower by turns,
    /// but faster in a recorded step (2026-12-30, mean of many): 2560 -> 2048 23.1 -> 17.1, 2048 -> 2560 20.1 -> 16.5, 2560 -> 1024 15.8 -> 10.4, 2560 -> 512 12.1 -> 10.1; Gemma 3 4B writes 89.8 -> 94.4 tokens a second with them.
    /// CUDA (one after another): no faster than <see cref="EvenRows"/> and <see cref="Row16"/>, up to 22 % slower. OpenCL not measured.</summary>
    public static bool? PackedRows = Environment.GetEnvironmentVariable("GGUF_PACKED_ROWS") switch { "1" => true, "0" => false, _ => null };
    private const long PackedMinWeights = 1_000_000;
    /// <summary>
    /// Every browser has the packed dot products, also for chips that have to work them out from shifts and multiplications, and WebGPU does not say which chip has them: an Intel HD 620 writes 2.4 tokens a second with them and 5.2 without
    /// (Worf, 2026-12-29, Qwen2.5 1.5B). So only architectures that are known to gain, by the name the browser gives them: NVIDIA's from the GTX 16 and RTX 20 series on, which all have the instruction. Measured on an RTX 4070 (<see cref="PackedRows"/>) and an RTX 2060;
    /// the RTX 30 series lies between them, the RTX 50 series behind.
    /// MEASURED (Chrome, RTX 2060, 2026-12-31), without -> with: Gemma 4 E4B Q4_K_M writes 22.0 -> 54.5 tokens a second and reads 1,024 at 501 -> 666, E2B Q4_0 43.6 -> 85.8 and 2,157 -> 2,798. By turns: Q4_K 2560 -> 10240 282 -> 150 us, 14336 -> 4096 583 -> 196; Q4_0 1536 -> 12288 302 -> 120.
    /// </summary>
    private bool PackedByItself => PacksByItself(_accelerator);
    private static bool PacksByItself(Accelerator accelerator) => PacksByItself(ArchitectureOf(accelerator));
    /// <summary>The name a browser gives the chip; null outside of WebGPU.</summary>
    internal static string? ArchitectureOf(Accelerator accelerator) => accelerator.Device is global::SpawnDev.ILGPU.WebGPU.WebGPUILGPUDevice device ? device.NativeDevice.Architecture : null;
    internal static bool PacksByItself(string? architecture) => architecture is "turing" or "ampere" or "lovelace" or "blackwell";

    /// <summary>How many sets of <see cref="EvenOutputs"/> outputs a group holds: whole warps where the width allows, 64 threads or more; 0 for rows of fewer than 16 units (<see cref="EvenStore"/> needs 16 threads a set) and where a thread a unit does not fit a group of <paramref name="most"/>.</summary>
    internal static int PackedSets(int K, int most)
    {
        int units = K / 64, limit = Math.Min(most, 256); if (K % 256 != 0 || units < 16 || units > limit) return 0;
        for (int sets = 1; sets * units <= limit; sets++) if (sets * units >= 64 && sets * units % 32 == 0) return sets;
        return limit / units;
    }

    private Action<KernelConfig, ArrayView<W16>, ArrayView<W16>, ArrayView1D<float, Stride1D.Dense>, int, int, int>? _packedRow;

    /// <summary>output[N] = weight [N][K] x input[K]; false, and nothing launched, where it does not apply.</summary>
    private bool TryPackedRow(ArrayView1D<float, Stride1D.Dense> input, ArrayView1D<byte, Stride1D.Dense> weight, ArrayView1D<float, Stride1D.Dense> output, int K, int N, string? row)
    {
        if (!(PackedRows ?? (long)N * K >= PackedMinWeights && PackedByItself) || _accelerator.AcceleratorType is not (AcceleratorType.Cuda or AcceleratorType.OpenCL or AcceleratorType.WebGPU)) return false;
        int sets = PackedSets(K, _accelerator.MaxGroupSize.X); if (sets == 0) return false;
        _packedRow ??= _accelerator.LoadStreamKernel<ArrayView<W16>, ArrayView<W16>, ArrayView1D<float, Stride1D.Dense>, int, int, int>(PackedRowImpl);
        _packedRow(new KernelConfig((N + sets * EvenOutputs - 1) / (sets * EvenOutputs), sets * (K / 64)), PackedInput(input, K, row), weight.BaseView.Cast<W16>(), output, K, N, sets);
        LastRowsKernel = $"q4k-packed16-{sets}x{K / 64}"; return true;
    }

    // The inputs as the packed kernels read them, one for each width: a recorded step goes on writing to them, so none is ever replaced
    private readonly Dictionary<int, (MemoryBuffer1D<int, Stride1D.Dense> Bytes, long Run, string? Row, (MemoryBuffer, long) Of)> _packedInputs = new();
    private Action<KernelConfig, ArrayView<F4>, ArrayView<W16>, int>? _packInput;

    /// <summary>
    /// Rounds a row to 16 bits in a launch of its own, unless the last one of this width did it for the same row. Every group of a product needs all of its inputs, and to round them there took longer than to read the weights: a matrix 2560 -> 10240
    /// 47.7 us, 34.4 with the inputs ready, 429 GB/s of the card's 504 (Chrome, RTX 4070, 2026-12-30); the launch itself takes about 4.
    /// </summary>
    /// <param name="row">Names the row within this run of the graph (a tensor there has one value); null: rounded each time.</param>
    private ArrayView<W16> PackedInput(ArrayView1D<float, Stride1D.Dense> input, int K, string? row)
    {
        var x = input.SubView(0, (long)K).BaseView; var of = PlaceOf(input, K); long run = Graph.GraphExecutor.ForwardGeneration; if (row != null) _rowsRounded[(row, K)] = false;
        bool there = _packedInputs.TryGetValue(K, out var last); if (!there) last.Bytes = RoundedBytes(K, false);
        if (!there || row == null || last.Row != row || last.Run != run || last.Of != of)
        {
            _packInput ??= _accelerator.LoadStreamKernel<ArrayView<F4>, ArrayView<W16>, int>(PackInputImpl);
            _packInput(new KernelConfig((K / 32 + 63) / 64, 64), x.Cast<F4>(), last.Bytes.View.BaseView.Cast<W16>(), K / 32); _packedInputs[K] = (last.Bytes, run, row, of); PackedInputLaunches++;
        }
        return last.Bytes.View.BaseView.Cast<W16>();
    }
    /// <summary>How often a row was rounded (tests).</summary>
    internal long PackedInputLaunches { get; private set; }

    private static void PackInputImpl(ArrayView<F4> x4, ArrayView<W16> to, int blocks)
    {
        int block = Grid.IdxX * Group.DimX + Group.IdxX; if (block >= blocks) return;
        var b = Bytes32(x4, block * 8); int at = block * 5; var into = to.AsAligned16();
        into[at] = new W16 { a = (int)b.A, b = (int)b.B, c = (int)b.C, d = (int)b.D }; into[at + 1] = new W16 { a = (int)b.E, b = (int)b.F, c = (int)b.G, d = (int)b.H };
        into[at + 2] = new W16 { a = (int)b.I, b = (int)b.J, c = (int)b.K, d = (int)b.L }; into[at + 3] = new W16 { a = (int)b.M, b = (int)b.N, c = (int)b.O, d = (int)b.P };
        into[at + 4] = new W16 { a = (int)Interop.FloatAsInt(b.Step), b = (int)Interop.FloatAsInt(b.Sum), c = b.First, d = b.Second };
    }

    private static Bytes16 Ready32(ArrayView<W16> x16, int at)
    {
        var from = x16.AsAligned16(); W16 a = from[at], b = from[at + 1], c = from[at + 2], d = from[at + 3], e = from[at + 4];
        return new Bytes16 { A = (uint)a.a, B = (uint)a.b, C = (uint)a.c, D = (uint)a.d, E = (uint)b.a, F = (uint)b.b, G = (uint)b.c, H = (uint)b.d, I = (uint)c.a, J = (uint)c.b, K = (uint)c.c, L = (uint)c.d, M = (uint)d.a, N = (uint)d.b, O = (uint)d.c, P = (uint)d.d,
            Step = Interop.IntAsFloat((uint)e.a), Sum = Interop.IntAsFloat((uint)e.b) };
    }

    // 32 rounded inputs: the low bytes of four a word (A to H), their high bytes (I to P), the step, the step times the sum of the whole numbers, and the sums of the first and the last 16 whole numbers
    internal struct Bytes16 { internal uint A, B, C, D, E, F, G, H, I, J, K, L, M, N, O, P; internal float Step, Sum; internal int First, Second; }

    private static uint LowBytes(int p, int q, int r, int s) => ((uint)p & 0xFFu) | ((uint)q & 0xFFu) << 8 | ((uint)r & 0xFFu) << 16 | ((uint)s & 0xFFu) << 24;
    private static uint HighBytes(int p, int q, int r, int s) => ((uint)p >> 8 & 0xFFu) | ((uint)q & 0xFF00u) | ((uint)r & 0xFF00u) << 8 | ((uint)s & 0xFF00u) << 16;

    private static Bytes16 Bytes32(ArrayView<F4> x4, int at)
    {
        var a = x4.AsAligned16()[at]; var b = x4.AsAligned16()[at + 1]; var c = x4.AsAligned16()[at + 2]; var d = x4.AsAligned16()[at + 3]; var e = x4.AsAligned16()[at + 4]; var f = x4.AsAligned16()[at + 5]; var g = x4.AsAligned16()[at + 6]; var h = x4.AsAligned16()[at + 7];
        float most = MathF.Max(MathF.Max(MathF.Max(Largest(a), Largest(b)), MathF.Max(Largest(c), Largest(d))), MathF.Max(MathF.Max(Largest(e), Largest(f)), MathF.Max(Largest(g), Largest(h))));
        float by = most > 1e-30f ? 32512f / most : 0f; var o = new Bytes16 { Step = most / 32512f }; int sum = 0, p, q, r, s;
        p = Rounded(a.A * by); q = Rounded(a.B * by); r = Rounded(a.C * by); s = Rounded(a.D * by); o.A = LowBytes(p, q, r, s); o.I = HighBytes(p, q, r, s); sum += p + q + r + s;
        p = Rounded(b.A * by); q = Rounded(b.B * by); r = Rounded(b.C * by); s = Rounded(b.D * by); o.B = LowBytes(p, q, r, s); o.J = HighBytes(p, q, r, s); sum += p + q + r + s;
        p = Rounded(c.A * by); q = Rounded(c.B * by); r = Rounded(c.C * by); s = Rounded(c.D * by); o.C = LowBytes(p, q, r, s); o.K = HighBytes(p, q, r, s); sum += p + q + r + s;
        p = Rounded(d.A * by); q = Rounded(d.B * by); r = Rounded(d.C * by); s = Rounded(d.D * by); o.D = LowBytes(p, q, r, s); o.L = HighBytes(p, q, r, s); sum += p + q + r + s; o.First = sum - unchecked(16 * RoundBits); int half = sum;
        p = Rounded(e.A * by); q = Rounded(e.B * by); r = Rounded(e.C * by); s = Rounded(e.D * by); o.E = LowBytes(p, q, r, s); o.M = HighBytes(p, q, r, s); sum += p + q + r + s;
        p = Rounded(f.A * by); q = Rounded(f.B * by); r = Rounded(f.C * by); s = Rounded(f.D * by); o.F = LowBytes(p, q, r, s); o.N = HighBytes(p, q, r, s); sum += p + q + r + s;
        p = Rounded(g.A * by); q = Rounded(g.B * by); r = Rounded(g.C * by); s = Rounded(g.D * by); o.G = LowBytes(p, q, r, s); o.O = HighBytes(p, q, r, s); sum += p + q + r + s;
        p = Rounded(h.A * by); q = Rounded(h.B * by); r = Rounded(h.C * by); s = Rounded(h.D * by); o.H = LowBytes(p, q, r, s); o.P = HighBytes(p, q, r, s); sum += p + q + r + s;
        o.Second = sum - half - unchecked(16 * RoundBits); o.Sum = o.Step * (sum - unchecked(32 * RoundBits)); return o;           // the numbers' sum is far below 2^31, so the wrapped additions give it exactly
    }

    // 32 weights, one half byte (from bit `from`) of each byte of eight words, times 32 inputs: at most 32 * 15 * 32,512, far below 2^31
    private static int Sum32(W16 u, W16 v, int from, Bytes16 x)
    {
        const uint m = 0x0F0F0F0Fu; uint a = (uint)u.a >> from & m, b = (uint)u.b >> from & m, c = (uint)u.c >> from & m, d = (uint)u.d >> from & m, e = (uint)v.a >> from & m, f = (uint)v.b >> from & m, g = (uint)v.c >> from & m, h = (uint)v.d >> from & m;
        uint low = IntrinsicMath.Dot4U8Packed(x.A, a, 0u); low = IntrinsicMath.Dot4U8Packed(x.B, b, low); low = IntrinsicMath.Dot4U8Packed(x.C, c, low); low = IntrinsicMath.Dot4U8Packed(x.D, d, low);
        low = IntrinsicMath.Dot4U8Packed(x.E, e, low); low = IntrinsicMath.Dot4U8Packed(x.F, f, low); low = IntrinsicMath.Dot4U8Packed(x.G, g, low); low = IntrinsicMath.Dot4U8Packed(x.H, h, low);
        int high = IntrinsicMath.Dot4I8Packed(x.I, a, 0); high = IntrinsicMath.Dot4I8Packed(x.J, b, high); high = IntrinsicMath.Dot4I8Packed(x.K, c, high); high = IntrinsicMath.Dot4I8Packed(x.L, d, high);
        high = IntrinsicMath.Dot4I8Packed(x.M, e, high); high = IntrinsicMath.Dot4I8Packed(x.N, f, high); high = IntrinsicMath.Dot4I8Packed(x.O, g, high); high = IntrinsicMath.Dot4I8Packed(x.P, h, high);
        return high * 256 + (int)low;
    }

    // one output's share, as Unit16
    private static float UnitPacked(ArrayView<W16> w16, int so, int t, Bytes16 l, Bytes16 h)
    {
        W16 head = w16.AsAligned16()[so], u = w16.AsAligned16()[so + 1 + 2 * t], v = w16.AsAligned16()[so + 2 + 2 * t];
        float d = HalfBits(head.a & 0xFFFF), dmin = HalfBits((head.a >> 16) & 0xFFFF); int s0 = ScaleMinRegs(head.b, head.c, head.d, 2 * t), s1 = ScaleMinRegs(head.b, head.c, head.d, 2 * t + 1);
        return d * ((s0 & 0xFF) * (l.Step * Sum32(u, v, 0, l)) + (s1 & 0xFF) * (h.Step * Sum32(u, v, 4, h))) - dmin * ((s0 >> 8) * l.Sum + (s1 >> 8) * h.Sum);
    }

    private static void PackedRowImpl(ArrayView<W16> x16, ArrayView<W16> w16, ArrayView1D<float, Stride1D.Dense> output, int K, int N, int sets)
    {
        int units = K >> 6, tid = Group.IdxX, set = tid / units, unit = tid - set * units, first = Grid.IdxX * sets * EvenOutputs, n = first + set * EvenOutputs;
        var cells = SharedMemory.Allocate<F4>(EvenCells); F4 low = default, high = default;
        if (n < N)
        {
            int super = unit >> 2, t = unit & 3, row = (K >> 8) * 9, so = n * row + super * 9; var l = Ready32(x16, unit * 10); var h = Ready32(x16, unit * 10 + 5);
            low.A = UnitPacked(w16, so, t, l, h); if (n + 1 < N) low.B = UnitPacked(w16, so + row, t, l, h); if (n + 2 < N) low.C = UnitPacked(w16, so + 2 * row, t, l, h); if (n + 3 < N) low.D = UnitPacked(w16, so + 3 * row, t, l, h);
            if (n + 4 < N) high.A = UnitPacked(w16, so + 4 * row, t, l, h); if (n + 5 < N) high.B = UnitPacked(w16, so + 5 * row, t, l, h); if (n + 6 < N) high.C = UnitPacked(w16, so + 6 * row, t, l, h); if (n + 7 < N) high.D = UnitPacked(w16, so + 7 * row, t, l, h);
        }
        cells[2 * set * units + unit] = low; cells[(2 * set + 1) * units + unit] = high;
        Group.Barrier();
        EvenStore(cells, output, tid, units, 2 * sets, first, N);
    }
}
