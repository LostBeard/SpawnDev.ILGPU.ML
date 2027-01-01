using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU;
using F4 = SpawnDev.ILGPU.ML.Kernels.Vec4LoadMatMul.F4;

namespace SpawnDev.ILGPU.ML.Kernels;

internal static partial class PromptDots
{
    // the bits of 1.5 x 2^23: a whole number of up to 22 bits added to them is, read as a float, that number above 1.5 x 2^23
    private const int Start = 0x4B400000;
    private const float StartValue = 12582912f;
    /// <summary>Four whole sums, one for each of four rows.</summary>
    private struct Sums { public int A, B, C, D; }

    private static float HalfOf(int h) => FusedDequantMatMul.HalfBits(h);
    private static uint Bits(float f) => Interop.FloatAsInt(f);
    private static float Of(int i) => Interop.IntAsFloat((uint)i);
    private static Sums Zero() => new() { A = Start, B = Start, C = Start, D = Start };
    // four inputs a word: the low bytes -128 to 127, the high ones -127 to 127; weights 0 to 31, -32 to 31 or -128 to 127
    private static Sums Dot(Sums s, F4 h, int w) => new() { A = IntrinsicMath.Dot4I8Packed(Bits(h.A), (uint)w, s.A), B = IntrinsicMath.Dot4I8Packed(Bits(h.B), (uint)w, s.B), C = IntrinsicMath.Dot4I8Packed(Bits(h.C), (uint)w, s.C), D = IntrinsicMath.Dot4I8Packed(Bits(h.D), (uint)w, s.D) };
    // the word whose lower half is a's upper one
    private static int Mid(int a, int b) => (int)((uint)a >> 16) | b << 16;
    // four values of 5 bits: four bits each here, the fifth there
    private static int Five(int low, int high) => (low & 0x0F0F0F0F) | (high & 0x01010101) << 4;
    // four bytes 0 to 63 less 32 each, signed
    private static int Less32(int w) => ((w | unchecked((int)0x80808080)) - 0x20202020) ^ unchecked((int)0x80808080);
    private static F4 Add(F4 t, F4 step, Sums i, float scale) => new() { A = float.MultiplyAddEstimate(step.A * scale, Of(i.A) - StartValue, t.A), B = float.MultiplyAddEstimate(step.B * scale, Of(i.B) - StartValue, t.B), C = float.MultiplyAddEstimate(step.C * scale, Of(i.C) - StartValue, t.C), D = float.MultiplyAddEstimate(step.D * scale, Of(i.D) - StartValue, t.D) };
    private static F4 Least(F4 t, F4 sum, float least) => new() { A = float.MultiplyAddEstimate(least, sum.A, t.A), B = float.MultiplyAddEstimate(least, sum.B, t.B), C = float.MultiplyAddEstimate(least, sum.C, t.C), D = float.MultiplyAddEstimate(least, sum.D, t.D) };

    // what four rows put into word j of 32 rounded inputs
    private static void Split(F4 v, float inv, ref int l, ref int h, ref int sum)
    {
        int a = Near(v.A * inv), b = Near(v.B * inv), c = Near(v.C * inv), d = Near(v.D * inv); sum += a + b + c + d;
        l = (a & 0xFF) | (b & 0xFF) << 8 | (c & 0xFF) << 16 | (d & 0xFF) << 24; a += 128; b += 128; c += 128; d += 128; h = ((a >> 8) & 0xFF) | (b & 0xFF00) | (c & 0xFF00) << 8 | (d & 0xFF00) << 16;
    }
    private static int Near(float t) => (int)(t + (t >= 0f ? .5f : -.5f));
    private static float Most(F4 v, float top) => MathF.Max(MathF.Max(MathF.Max(MathF.Abs(v.A), MathF.Abs(v.B)), MathF.Max(MathF.Abs(v.C), MathF.Abs(v.D))), top);

    /// <summary>
    /// Rounds M rows to 16 bits by the largest of 32 inputs, as FusedDequantMatMul's Bytes32 does for one row. A tile of <paramref name="S"/> groups of four rows holds for each 32 inputs eight words of low bytes, eight of high bytes, the steps and
    /// the steps times the sums; every one for four rows, and the first groups of the four threads that share a warp side by side, then their second ones and so on. A thread does four rows x 32 inputs. Rows behind the last are zeros.
    /// </summary>
    public static void Round(ArrayView<F4> x, ArrayView<F4> to, int M, int K, int S)
    {
        int i = Grid.IdxX * Group.DimX + Group.IdxX, units = K >> 5, tiles = (M + 4 * S - 1) / (4 * S); if (i >= tiles * S * units) return;
        int place = i % S, u = i / S, tile = u / units, unit = u - tile * units, lane = place & 3, g = place >> 2, row = 4 * (tile * S + lane * (S >> 2) + g), at = u * 18 * S + place;
        F4 step = default, sums = default; Eight la = default, ha = default, lb = default, hb = default, lc = default, hc = default, ld = default, hd = default;
        if (row < M) One(x, row * (K >> 2) + unit * 8, out la, out ha, out step.A, out sums.A);
        if (row + 1 < M) One(x, (row + 1) * (K >> 2) + unit * 8, out lb, out hb, out step.B, out sums.B);
        if (row + 2 < M) One(x, (row + 2) * (K >> 2) + unit * 8, out lc, out hc, out step.C, out sums.C);
        if (row + 3 < M) One(x, (row + 3) * (K >> 2) + unit * 8, out ld, out hd, out step.D, out sums.D);
        var o = to.AsAligned16();
        o[at] = Word(la.A, lb.A, lc.A, ld.A); o[at + S] = Word(la.B, lb.B, lc.B, ld.B); o[at + 2 * S] = Word(la.C, lb.C, lc.C, ld.C); o[at + 3 * S] = Word(la.D, lb.D, lc.D, ld.D);
        o[at + 4 * S] = Word(la.E, lb.E, lc.E, ld.E); o[at + 5 * S] = Word(la.F, lb.F, lc.F, ld.F); o[at + 6 * S] = Word(la.G, lb.G, lc.G, ld.G); o[at + 7 * S] = Word(la.H, lb.H, lc.H, ld.H);
        o[at + 8 * S] = Word(ha.A, hb.A, hc.A, hd.A); o[at + 9 * S] = Word(ha.B, hb.B, hc.B, hd.B); o[at + 10 * S] = Word(ha.C, hb.C, hc.C, hd.C); o[at + 11 * S] = Word(ha.D, hb.D, hc.D, hd.D);
        o[at + 12 * S] = Word(ha.E, hb.E, hc.E, hd.E); o[at + 13 * S] = Word(ha.F, hb.F, hc.F, hd.F); o[at + 14 * S] = Word(ha.G, hb.G, hc.G, hd.G); o[at + 15 * S] = Word(ha.H, hb.H, hc.H, hd.H);
        o[at + 16 * S] = step; o[at + 17 * S] = sums;
    }
    /// <summary>Rounds M rows as llama.cpp does (ggml's q8_0 and q8_1: whole numbers from -127 to 127, the step a 127th of the largest of 32 inputs), laid out like <see cref="Round"/>'s with eight words where that has sixteen.</summary>
    public static void RoundBytes(ArrayView<F4> x, ArrayView<F4> to, int M, int K, int S)
    {
        int i = Grid.IdxX * Group.DimX + Group.IdxX, units = K >> 5, tiles = (M + 4 * S - 1) / (4 * S); if (i >= tiles * S * units) return;
        int place = i % S, u = i / S, tile = u / units, unit = u - tile * units, lane = place & 3, g = place >> 2, row = 4 * (tile * S + lane * (S >> 2) + g), at = u * 10 * S + place;
        F4 step = default, sums = default; Eight a = default, b = default, c = default, d = default;
        if (row < M) OneOfBytes(x, row * (K >> 2) + unit * 8, out a, out step.A, out sums.A);
        if (row + 1 < M) OneOfBytes(x, (row + 1) * (K >> 2) + unit * 8, out b, out step.B, out sums.B);
        if (row + 2 < M) OneOfBytes(x, (row + 2) * (K >> 2) + unit * 8, out c, out step.C, out sums.C);
        if (row + 3 < M) OneOfBytes(x, (row + 3) * (K >> 2) + unit * 8, out d, out step.D, out sums.D);
        var o = to.AsAligned16();
        o[at] = Word(a.A, b.A, c.A, d.A); o[at + S] = Word(a.B, b.B, c.B, d.B); o[at + 2 * S] = Word(a.C, b.C, c.C, d.C); o[at + 3 * S] = Word(a.D, b.D, c.D, d.D);
        o[at + 4 * S] = Word(a.E, b.E, c.E, d.E); o[at + 5 * S] = Word(a.F, b.F, c.F, d.F); o[at + 6 * S] = Word(a.G, b.G, c.G, d.G); o[at + 7 * S] = Word(a.H, b.H, c.H, d.H);
        o[at + 8 * S] = step; o[at + 9 * S] = sums;
    }
    private static void OneOfBytes(ArrayView<F4> x, int at, out Eight l, out float step, out float sums)
    {
        var from = x.AsAligned16(); F4 a = from[at], b = from[at + 1], c = from[at + 2], d = from[at + 3], e = from[at + 4], f = from[at + 5], g = from[at + 6], k = from[at + 7];
        float top = Most(k, Most(g, Most(f, Most(e, Most(d, Most(c, Most(b, Most(a, 0f)))))))), inv; step = top / 127f; inv = step > 0f ? 1f / step : 0f; int sum = 0; l = default;
        l.A = Four(a, inv, ref sum); l.B = Four(b, inv, ref sum); l.C = Four(c, inv, ref sum); l.D = Four(d, inv, ref sum); l.E = Four(e, inv, ref sum); l.F = Four(f, inv, ref sum); l.G = Four(g, inv, ref sum); l.H = Four(k, inv, ref sum);
        sums = step * sum;
    }
    private static int Four(F4 v, float inv, ref int sum)
    {
        int a = Near(v.A * inv), b = Near(v.B * inv), c = Near(v.C * inv), d = Near(v.D * inv); sum += a + b + c + d; return (a & 0xFF) | (b & 0xFF) << 8 | (c & 0xFF) << 16 | (d & 0xFF) << 24;
    }
    private struct Eight { public int A, B, C, D, E, F, G, H; }
    private static F4 Word(int a, int b, int c, int d) => new() { A = Of(a), B = Of(b), C = Of(c), D = Of(d) };
    private static void One(ArrayView<F4> x, int at, out Eight l, out Eight h, out float step, out float sums)
    {
        var from = x.AsAligned16(); F4 a = from[at], b = from[at + 1], c = from[at + 2], d = from[at + 3], e = from[at + 4], f = from[at + 5], g = from[at + 6], k = from[at + 7];
        float top = Most(k, Most(g, Most(f, Most(e, Most(d, Most(c, Most(b, Most(a, 0f)))))))), inv; step = top / 32512f; inv = step > 0f ? 1f / step : 0f; int sum = 0; l = default; h = default;
        Split(a, inv, ref l.A, ref h.A, ref sum); Split(b, inv, ref l.B, ref h.B, ref sum); Split(c, inv, ref l.C, ref h.C, ref sum); Split(d, inv, ref l.D, ref h.D, ref sum);
        Split(e, inv, ref l.E, ref h.E, ref sum); Split(f, inv, ref l.F, ref h.F, ref sum); Split(g, inv, ref l.G, ref h.G, ref sum); Split(k, inv, ref l.H, ref h.H, ref sum);
        sums = step * sum;
    }
}
