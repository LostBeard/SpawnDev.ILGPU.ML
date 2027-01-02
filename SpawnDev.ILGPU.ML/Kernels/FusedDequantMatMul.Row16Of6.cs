using ILGPU;
using ILGPU.Runtime;
using ILGPU.Runtime.Cuda;
using SpawnDev.ILGPU.ML.GGUF;

namespace SpawnDev.ILGPU.ML.Kernels;

// One row (a token) times a Q6_K matrix with the row in 16 bits, as FusedDequantMatMul.Row16.cs has it for Q4_K. A block of 256 weights is 210 bytes: 128 with the low four bits, 64 with the high two, 16 scales (whole numbers with a sign), one fp16 factor.
// A lane takes 64 weights, 16 of each of four groups, whose 48 bytes it needs whole: 16 + 16 low, 16 high. 32 inputs share a step, as in rows rounded before (RowPairs.cs): until 2027-01-02 it was 16 here, and the bits of an answer depended on whether the launch before had rounded the row. Every second block begins two bytes past a multiple of four, so the words are put together from two neighbours.
public partial class FusedDequantMatMul
{
    /// <summary>One row times Q6_K with 16-bit inputs (CUDA): true for all it can take, false for none, null: where it is faster (<see cref="Row16Of6Faster"/>). Env GGUF_ROW16_OF_Q6K=1 / 0. Goes with <see cref="Row16"/>, and like it never runs in a model that drafts.</summary>
    internal static bool? Row16Of6 = Environment.GetEnvironmentVariable("GGUF_ROW16_OF_Q6K") switch { "1" => true, "0" => false, _ => null };
    /// <summary>
    /// Where that is the faster way. MEASURED 2027-01-02 (RTX 4070, Benchmark_Row16Of6, 200 MB of matrices, us a product before / with it): 8192 -> 2048 42.0 / 32.7, 2048 -> 2048 13.1 / 11.0, 1024 -> 1024 8.6 / 8.2, 3584 -> 1024 11.8 / 10.8, 2048 -> 6144 28.6 / 26.8, 9216 -> 2304 52.4 / 42.4,
    /// 9728 -> 2560 56.0 / 47.0, 10240 -> 2560 58.3 / 49.1, 14336 -> 4096 123.5 / 107.7, 2560 -> 2560 19.1 / 16.7, 2048 -> 49152 184.5 / 180.2, 1024 -> 65536 126.0 / 122.8. Cards without the tensor cores of the 30 and 40 series: not measured, they keep the kernels before.
    /// </summary>
    internal static bool Row16Of6Faster(int K, int N, bool cores) => cores && (long)K * N >= 1_000_000;
    private readonly Action<KernelConfig, ArrayView<F4>, ArrayView1D<int, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int, int>?[] _row16Of6 = new Action<KernelConfig, ArrayView<F4>, ArrayView1D<int, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int, int>?[2];

    private bool TryRow16Of6(ArrayView1D<float, Stride1D.Dense> input, ArrayView1D<byte, Stride1D.Dense> weight, ArrayView1D<float, Stride1D.Dense> output, int K, int N, GGMLType type, string? row = null)
    {
        if (type != GGMLType.Q6_K || K % 256 != 0 || Row16Of6 == false || Row16Way != 8 || RowsAlike || ForceGenericRows || ShapedRows != null || Int8ActGemv || PackedRows == true || !Q6Vec || !(Row16Of6 ?? Row16Of6Faster(K, N, CudaCaps.TensorCores(_accelerator)))) return false;
        if ((((IContiguousArrayView)input.BaseView).IndexInBytes & 15) != 0 || (((IContiguousArrayView)weight.BaseView).IndexInBytes & 3) != 0 || (long)N * (K >> 8) * 210 > int.MaxValue) return false;
        int form = RowFor(input, K, row, out var x4, q6: true) ? 1 : 0;
        _row16Of6[form] ??= _accelerator.LoadStreamKernel<ArrayView<F4>, ArrayView1D<int, Stride1D.Dense>, ArrayView1D<float, Stride1D.Dense>, int, int>(form == 1 ? Row16Of6Impl : Row16Of6ItselfImpl);
        _row16Of6[form]!(new KernelConfig((N + 15) / 16, 64), x4, weight.Cast<byte, int>(), output, K, N); LastRowsKernel = "q6k-row16-8"; return true;
    }

    // 16 rounded inputs in eight pairs, their step, and 32 times their sum: the weights are stored 32 too high
    private struct Inputs6 { public int A, B, C, D, E, F, G, H, Sum; public float Step; }
    private struct Sixteen6 { public F4 A, B, C, D; }
    private static Sixteen6 Values6(ArrayView<F4> x4, int at) => new Sixteen6 { A = x4.AsAligned16()[at], B = x4.AsAligned16()[at + 1], C = x4.AsAligned16()[at + 2], D = x4.AsAligned16()[at + 3] };
    private static float Most6(Sixteen6 v) => MathF.Max(MathF.Max(Largest(v.A), Largest(v.B)), MathF.Max(Largest(v.C), Largest(v.D)));
    private static Inputs6 Round16(Sixteen6 v, float most)
    {
        var v0 = v.A; var v1 = v.B; var v2 = v.C; var v3 = v.D; float by = most > 1e-30f ? 32512f / most : 0f; var r = new Inputs6 { Step = most / 32512f }; int sum = 0;
        { int p = Rounded(v0.A * by), q = Rounded(v0.B * by); r.A = Pair(p, q); sum += p + q; p = Rounded(v0.C * by); q = Rounded(v0.D * by); r.B = Pair(p, q); sum += p + q; }
        { int p = Rounded(v1.A * by), q = Rounded(v1.B * by); r.C = Pair(p, q); sum += p + q; p = Rounded(v1.C * by); q = Rounded(v1.D * by); r.D = Pair(p, q); sum += p + q; }
        { int p = Rounded(v2.A * by), q = Rounded(v2.B * by); r.E = Pair(p, q); sum += p + q; p = Rounded(v2.C * by); q = Rounded(v2.D * by); r.F = Pair(p, q); sum += p + q; }
        { int p = Rounded(v3.A * by), q = Rounded(v3.B * by); r.G = Pair(p, q); sum += p + q; p = Rounded(v3.C * by); q = Rounded(v3.D * by); r.H = Pair(p, q); sum += p + q; }
        r.Sum = 32 * (sum - unchecked(16 * RoundBits)); return r;
    }

    // the same from a row that was rounded before: 16 values of block `block`, the first (l = 0) or the last (16)
    private static Inputs6 Ready6(ArrayView<F4> x4, int block, int l)
    {
        var from = x4.Cast<W16>().AsAligned16(); int at = block * 5; W16 a = from[at + (l >> 3)], b = from[at + (l >> 3) + 1], e = from[at + 4];
        return new Inputs6 { A = a.a, B = a.b, C = a.c, D = a.d, E = b.a, F = b.b, G = b.c, H = b.d, Step = Interop.IntAsFloat((uint)e.a), Sum = 32 * (l == 0 ? e.c : e.d) };
    }

    private struct Weights6 { public int A0, A1, A2, A3, A4, B0, B1, B2, B3, B4, C0, C1, C2, C3, C4, S0, S1, S2, By; public float D; }
    private static int Joined(int low, int high, int by) { CudaAsm.Emit("shf.r.wrap.b32 %0, %1, %2, %3;", out int r, low, high, by); return r; }

    // the 48 bytes of half h from value l (0 or 16) on, and the half's scales; so: the block's first byte. Blocks begin at even bytes, so the last word of each run is asked for by its last byte: it never lies behind the block
    private static Weights6 Load6(ArrayView1D<int, Stride1D.Dense> w, int so, int h, int l)
    {
        int a = so + 64 * h + l, c = so + 128 + 32 * h + l, s = so + 192 + 8 * h, iA = a >> 2, iB = iA + 8, iC = c >> 2, iS = s >> 2; Weights6 r = default; r.By = (so & 3) * 8;
        r.A0 = w[iA + 0]; r.A1 = w[iA + 1]; r.A2 = w[iA + 2]; r.A3 = w[iA + 3]; r.A4 = w[(a + 15) >> 2];
        r.B0 = w[iB + 0]; r.B1 = w[iB + 1]; r.B2 = w[iB + 2]; r.B3 = w[iB + 3]; r.B4 = w[(a + 47) >> 2];
        r.C0 = w[iC + 0]; r.C1 = w[iC + 1]; r.C2 = w[iC + 2]; r.C3 = w[iC + 3]; r.C4 = w[(c + 15) >> 2];
        r.S0 = w[iS]; r.S1 = w[iS + 1]; r.S2 = w[(s + 7) >> 2]; r.D = HalfBits(ReadU16(w, so + 208)); return r;
    }

    // one output's share of 64 weights
    private static float Share6(Weights6 w, int l, Inputs6 x0, Inputs6 x1, Inputs6 x2, Inputs6 x3)
    {
            const int m = 0x0F0F0F0F, t = 0x30303030;
            int a0 = Joined(w.A0, w.A1, w.By), b0 = Joined(w.B0, w.B1, w.By), c0 = Joined(w.C0, w.C1, w.By);
            int a1 = Joined(w.A1, w.A2, w.By), b1 = Joined(w.B1, w.B2, w.By), c1 = Joined(w.C1, w.C2, w.By);
            int a2 = Joined(w.A2, w.A3, w.By), b2 = Joined(w.B2, w.B3, w.By), c2 = Joined(w.C2, w.C3, w.By);
            int a3 = Joined(w.A3, w.A4, w.By), b3 = Joined(w.B3, w.B4, w.By), c3 = Joined(w.C3, w.C4, w.By);
            int d0 = Four((a3 & m) | ((c3 << 4) & t), x0.G, x0.H, Four((a2 & m) | ((c2 << 4) & t), x0.E, x0.F, Four((a1 & m) | ((c1 << 4) & t), x0.C, x0.D, Four((a0 & m) | ((c0 << 4) & t), x0.A, x0.B, 0)))) - x0.Sum;
            int d1 = Four((b3 & m) | ((c3 << 2) & t), x1.G, x1.H, Four((b2 & m) | ((c2 << 2) & t), x1.E, x1.F, Four((b1 & m) | ((c1 << 2) & t), x1.C, x1.D, Four((b0 & m) | ((c0 << 2) & t), x1.A, x1.B, 0)))) - x1.Sum;
            int d2 = Four(((a3 >> 4) & m) | (c3 & t), x2.G, x2.H, Four(((a2 >> 4) & m) | (c2 & t), x2.E, x2.F, Four(((a1 >> 4) & m) | (c1 & t), x2.C, x2.D, Four(((a0 >> 4) & m) | (c0 & t), x2.A, x2.B, 0)))) - x2.Sum;
            int d3 = Four(((b3 >> 4) & m) | ((c3 >> 2) & t), x3.G, x3.H, Four(((b2 >> 4) & m) | ((c2 >> 2) & t), x3.E, x3.F, Four(((b1 >> 4) & m) | ((c1 >> 2) & t), x3.C, x3.D, Four(((b0 >> 4) & m) | ((c0 >> 2) & t), x3.A, x3.B, 0)))) - x3.Sum;
            int first = Joined(w.S0, w.S1, w.By) >> (l >> 1), second = Joined(w.S1, w.S2, w.By) >> (l >> 1);      // the scales of these 16: bytes 0 and 2, or 1 and 3
            return w.D * ((sbyte)first * (x0.Step * d0) + (sbyte)(first >> 16) * (x1.Step * d1) + ((sbyte)second * (x2.Step * d2) + (sbyte)(second >> 16) * (x3.Step * d3)));
    }

    private static F4 Four6(ArrayView1D<int, Stride1D.Dense> w, int n, int N, int row, int at, int h, int l, Inputs6 x0, Inputs6 x1, Inputs6 x2, Inputs6 x3)
    {
        F4 r = default; int so = n * row + at;
        if (n + 1 < N) { var a = Load6(w, so, h, l); var b = Load6(w, so + row, h, l); r.A = Share6(a, l, x0, x1, x2, x3); r.B = Share6(b, l, x0, x1, x2, x3); } else if (n < N) r.A = Share6(Load6(w, so, h, l), l, x0, x1, x2, x3);
        if (n + 3 < N) { var a = Load6(w, so + 2 * row, h, l); var b = Load6(w, so + 3 * row, h, l); r.C = Share6(a, l, x0, x1, x2, x3); r.D = Share6(b, l, x0, x1, x2, x3); } else if (n + 2 < N) r.C = Share6(Load6(w, so + 2 * row, h, l), l, x0, x1, x2, x3);
        return r;
    }

    // Row16Body's layout: a warp computes eight outputs, a lane walks the units of 64 weights of its place in the row
    private static void Row16Of6Impl(ArrayView<F4> x4, ArrayView1D<int, Stride1D.Dense> w, ArrayView1D<float, Stride1D.Dense> output, int K, int N)
    {
        int lane = Group.IdxX & 31, n0 = (Grid.IdxX * 2 + (Group.IdxX >> 5)) * 8, supers = K >> 8, row = supers * 210, units = supers * 4; if (n0 >= N) return;
        F4 p = default, q = default;
        for (int unit = lane; unit < units; unit += 32)
        {
            int super = unit >> 2, h = (unit >> 1) & 1, l = (unit & 1) << 4, at = super * 210, x = super * 8 + h * 4;
            var x0 = Ready6(x4, x, l); var x1 = Ready6(x4, x + 1, l); var x2 = Ready6(x4, x + 2, l); var x3 = Ready6(x4, x + 3, l);
            var r = Four6(w, n0, N, row, at, h, l, x0, x1, x2, x3); p.A += r.A; p.B += r.B; p.C += r.C; p.D += r.D;
            r = Four6(w, n0 + 4, N, row, at, h, l, x0, x1, x2, x3); q.A += r.A; q.B += r.B; q.C += r.C; q.D += r.D;
        }
        Finish6(output, n0, N, lane, p, q);
    }

    // The same, and the row is rounded here. Lanes next to each other have the two halves of the 32 inputs that share a step: each finds its half's largest value and they swap them. All lanes of a warp take part in that, also those behind the row's end.
    private static void Row16Of6ItselfImpl(ArrayView<F4> x4, ArrayView1D<int, Stride1D.Dense> w, ArrayView1D<float, Stride1D.Dense> output, int K, int N)
    {
        int lane = Group.IdxX & 31, n0 = (Grid.IdxX * 2 + (Group.IdxX >> 5)) * 8, supers = K >> 8, row = supers * 210, units = supers * 4; if (n0 >= N) return;
        F4 p = default, q = default;
        for (int first = 0; first < units; first += 32)
        {
            int unit = first + lane; bool has = unit < units; int super = unit >> 2, h = (unit >> 1) & 1, l = (unit & 1) << 4, at = super * 210, x = has ? (super * 8 + h * 4) * 8 + (l >> 2) : 0;
            var v0 = Values6(x4, x); var v1 = Values6(x4, x + 8); var v2 = Values6(x4, x + 16); var v3 = Values6(x4, x + 24); var most = new F4 { A = Most6(v0), B = Most6(v1), C = Most6(v2), D = Most6(v3) }; var other = Warp.ShuffleXor(most, 1);
            if (!has) continue;
            var x0 = Round16(v0, MathF.Max(most.A, other.A)); var x1 = Round16(v1, MathF.Max(most.B, other.B)); var x2 = Round16(v2, MathF.Max(most.C, other.C)); var x3 = Round16(v3, MathF.Max(most.D, other.D));
            var r = Four6(w, n0, N, row, at, h, l, x0, x1, x2, x3); p.A += r.A; p.B += r.B; p.C += r.C; p.D += r.D;
            r = Four6(w, n0 + 4, N, row, at, h, l, x0, x1, x2, x3); q.A += r.A; q.B += r.B; q.C += r.C; q.D += r.D;
        }
        Finish6(output, n0, N, lane, p, q);
    }

    private static void Finish6(ArrayView1D<float, Stride1D.Dense> output, int n0, int N, int lane, F4 p, F4 q)
    {
        for (int off = 16; off > 0; off >>= 1)
        {
            p.A += Warp.ShuffleXor(p.A, off); p.B += Warp.ShuffleXor(p.B, off); p.C += Warp.ShuffleXor(p.C, off); p.D += Warp.ShuffleXor(p.D, off);
            q.A += Warp.ShuffleXor(q.A, off); q.B += Warp.ShuffleXor(q.B, off); q.C += Warp.ShuffleXor(q.C, off); q.D += Warp.ShuffleXor(q.D, off);
        }
        if (lane != 0) return;
        Store4(output, n0, N, p); Store4(output, n0 + 4, N, q);
    }
}
