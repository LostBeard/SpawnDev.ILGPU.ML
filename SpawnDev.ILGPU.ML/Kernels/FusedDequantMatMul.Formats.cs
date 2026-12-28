using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.GGUF;
using F4 = SpawnDev.ILGPU.ML.Kernels.Vec4LoadMatMul.F4;

namespace SpawnDev.ILGPU.ML.Kernels;

using FV = ArrayView1D<float, Stride1D.Dense>;
using IV = ArrayView1D<int, Stride1D.Dense>;

// The other GGUF weight types with kernels of FusedDequantMatMul.IQ.cs (layouts: GGUF.IQBlocks and GGUFModel's host decoders): Q2_K and Q3_K, which published Q4_K_M files use for some of their matrices, IQ2 and IQ1,
// the ternary types, NVFP4, Q5_1 and F8_E4M3. All but the last are read four weights at a time: a word of small whole numbers, a byte each, and a scale (and for two of them an offset) that many weights share.
public partial class FusedDequantMatMul
{
    private const int Ones = 0x01010101, Threes = 0x03030303, Fifteens = 0x0F0F0F0F, Tops = unchecked((int)0x80808080);

    private static float Sum(F4 x) => x.A + x.B + x.C + x.D;
    private static F4 ScaledLess(int q, float scale, float less) =>
        new() { A = scale * ((q << 24) >> 24) - less, B = scale * ((q << 16) >> 24) - less, C = scale * ((q << 8) >> 24) - less, D = scale * (q >> 24) - less };
    // four 2-bit numbers side by side -> a byte each; the bits above them are ignored
    private static int Twos(int bits) { int s = (bits & 15) | ((bits & 0xF0) << 12); return (s | (s << 6)) & Threes; }
    // four bits -> a byte each, 0 or 1
    private static int Bits(int four) => ((four & 15) * 0x00204081) & Ones;
    // a - b for four bytes whose differences lie in -128..127
    private static int Less(int a, int b) => ((a | Tops) - b) ^ Tops;
    // 32 bits at an even byte offset; the word behind is read only when the 32 bits reach into it
    private static int At(IV w, int at) { int i = at >> 2, next = (at >> 1) & 1; return Joined(w[i], w[i + next], next != 0); }

    // ---- 2 and 3 bits a weight, 16 parts of 16 weights ----

    // [16 bytes: scale | offset << 4 of 16 weights][64 bytes: 2 bits a weight, byte l of a half's 32 holds the weights l, l + 32, l + 64, l + 96][d fp16][dmin fp16]: 84 bytes, whole words
    internal struct Q2K : IIQ
    {
        public static int RowBytes(int K) => (K >> 8) * 84;
        public static int Entries() => 0;
        public static float Part(IV w, IV t, int row, int u, F4 x0, F4 x1, F4 x2, F4 x3, F4 x4, F4 x5, F4 x6, F4 x7)
        {
            int part = u & 7, b = row + (u >> 3) * 84, i = b >> 2, at = i + 4 + 8 * (part >> 2), shift = 2 * (part & 3), both = ReadU16(w, b + 2 * part), scales = w[i + 20];
            float first = Dot((w[at] >> shift) & Threes, x0) + Dot((w[at + 1] >> shift) & Threes, x1) + Dot((w[at + 2] >> shift) & Threes, x2) + Dot((w[at + 3] >> shift) & Threes, x3);
            float second = Dot((w[at + 4] >> shift) & Threes, x4) + Dot((w[at + 5] >> shift) & Threes, x5) + Dot((w[at + 6] >> shift) & Threes, x6) + Dot((w[at + 7] >> shift) & Threes, x7);
            return HalfBits(scales & 0xFFFF) * ((both & 15) * first + ((both >> 8) & 15) * second)
                - HalfBits((scales >> 16) & 0xFFFF) * (((both >> 4) & 15) * (Sum(x0) + Sum(x1) + Sum(x2) + Sum(x3)) + ((both >> 12) & 15) * (Sum(x4) + Sum(x5) + Sum(x6) + Sum(x7)));
        }
        public static F4 Quad(IV w, IV t, int row, int q)
        {
            int b = row + (q >> 6) * 84, i = b >> 2, k = q & 63, part = k >> 3, two = U8(w, b + (k >> 2)), scales = w[i + 20];
            return ScaledLess((w[i + 4 + 8 * (part >> 2) + (k & 7)] >> (2 * (part & 3))) & Threes, HalfBits(scales & 0xFFFF) * (two & 15), HalfBits((scales >> 16) & 0xFFFF) * (two >> 4));
        }
    }

    // [32 bytes: the third bits, bit part of byte l for weight 32 part + l][64 bytes: the low two as in Q2_K][12 bytes: 16 scales of 6 bits][d fp16]: 110 bytes. A number is 0..7 less 4, a scale 0..63 less 32
    internal struct Q3K : IIQ
    {
        public static int RowBytes(int K) => (K >> 8) * 110;
        public static int Entries() => 0;
        private static int Four(int low, int high, int part) => Less(((low >> (2 * (part & 3))) & Threes) | (((high >> part) & Ones) << 2), 4 * Ones);
        // the scales of the two halves of a part lie in neighbouring bytes, as their low four and as their high two bits
        private static int Lows(IV w, int b, int part) => ReadU16(w, b + 96 + 2 * (part & 3)) >> (4 * (part >> 2));
        private static int Highs(IV w, int b, int part) => ReadU16(w, b + 104 + 2 * (part & 1)) >> (2 * (part >> 1));
        private static int Scale(int low, int high) => ((low & 15) | ((high & 3) << 4)) - 32;
        public static float Part(IV w, IV t, int row, int u, F4 x0, F4 x1, F4 x2, F4 x3, F4 x4, F4 x5, F4 x6, F4 x7)
        {
            int part = u & 7, b = row + (u >> 3) * 110, h = b >> 2, i = h + 8 + 8 * (part >> 2), next = (b >> 1) & 1, lows = Lows(w, b, part), highs = Highs(w, b, part); bool half = next != 0;
            int l1 = w[i + 1], l2 = w[i + 2], l3 = w[i + 3], l4 = w[i + 4], l5 = w[i + 5], l6 = w[i + 6], l7 = w[i + 7], h1 = w[h + 1], h2 = w[h + 2], h3 = w[h + 3], h4 = w[h + 4], h5 = w[h + 5], h6 = w[h + 6], h7 = w[h + 7];
            float first = Dot(Four(Joined(w[i], l1, half), Joined(w[h], h1, half), part), x0) + Dot(Four(Joined(l1, l2, half), Joined(h1, h2, half), part), x1)
                        + Dot(Four(Joined(l2, l3, half), Joined(h2, h3, half), part), x2) + Dot(Four(Joined(l3, l4, half), Joined(h3, h4, half), part), x3);
            float second = Dot(Four(Joined(l4, l5, half), Joined(h4, h5, half), part), x4) + Dot(Four(Joined(l5, l6, half), Joined(h5, h6, half), part), x5)
                         + Dot(Four(Joined(l6, l7, half), Joined(h6, h7, half), part), x6) + Dot(Four(Joined(l7, w[i + 7 + next], half), Joined(h7, w[h + 7 + next], half), part), x7);
            return HalfBits(ReadU16(w, b + 108)) * (Scale(lows, highs) * first + Scale(lows >> 8, highs >> 8) * second);
        }
        public static F4 Quad(IV w, IV t, int row, int q)
        {
            int k = q & 63, part = k >> 3, b = row + (q >> 6) * 110, at = b + 4 * (k & 7), upper = 8 * ((k >> 2) & 1);
            return Scaled(Four(At(w, at + 32 + 32 * (part >> 2)), At(w, at), part), HalfBits(ReadU16(w, b + 108)) * Scale(Lows(w, b, part) >> upper, Highs(w, b, part) >> upper));
        }
    }

    // ---- a code book of eight weights an entry, two bits a weight ----

    // the sizes 0, 1, 2 of IQ2's books mean 8, 25, 43
    private static int Sizes(int entry) { int s = Twos(entry); return 8 * Ones + 17 * s + ((s >> 1) & Ones); }
    private static float Dot8(int entry, int signs, F4 x, F4 y) => Dot(Signed(Sizes(entry), signs & 15), x) + Dot(Signed(Sizes(entry >> 8), signs >> 4), y);
    // seven stored signs and the eighth, which makes the number of minus signs even
    private static int AllSigns(int seven) => (seven & 15) | (UpperSigns(seven) << 4);

    // [d fp16][8 parts of two words: four entries of 8 bits; 4 x 7 signs, a scale of 4 bits at the top]: 66 bytes
    internal struct Iq2Xxs : IIQ
    {
        public static int RowBytes(int K) => (K >> 8) * 66;
        public static int Entries() => 256;
        private static float Scale(IV w, int b, int word) => HalfBits(ReadU16(w, b)) * (0.125f + 0.25f * (int)((uint)word >> 28));
        public static float Part(IV w, IV t, int row, int u, F4 x0, F4 x1, F4 x2, F4 x3, F4 x4, F4 x5, F4 x6, F4 x7)
        {
            int b = row + (u >> 3) * 66, at = b + 2 + 8 * (u & 7), i = at >> 2, next = (at >> 1) & 1; bool half = next != 0;
            int middle = w[i + 1], e = Joined(w[i], middle, half), s = Joined(middle, w[i + 1 + next], half);
            return Scale(w, b, s) * (Dot8(t[e & 255], AllSigns(s & 127), x0, x1) + Dot8(t[(e >> 8) & 255], AllSigns((s >> 7) & 127), x2, x3) + Dot8(t[(e >> 16) & 255], AllSigns((s >> 14) & 127), x4, x5)
                + Dot8(t[(e >> 24) & 255], AllSigns((s >> 21) & 127), x6, x7));
        }
        public static F4 Quad(IV w, IV t, int row, int q)
        {
            int k = q & 63, b = row + (q >> 6) * 66, at = b + 2 + 8 * (k >> 3), eight = (k >> 1) & 3, upper = 4 * (k & 1), s = At(w, at + 4);
            return Scaled(Signed(Sizes(t[U8(w, at + eight)] >> (2 * upper)), (AllSigns((s >> (7 * eight)) & 127) >> upper) & 15), Scale(w, b, s));
        }
    }

    // [d fp16][32 x (entry of 9 bits | 7 signs << 9)][8 bytes: two scales of 4 bits a part]: 74 bytes
    internal struct Iq2Xs : IIQ
    {
        public static int RowBytes(int K) => (K >> 8) * 74;
        public static int Entries() => 512;
        public static float Part(IV w, IV t, int row, int u, F4 x0, F4 x1, F4 x2, F4 x3, F4 x4, F4 x5, F4 x6, F4 x7)
        {
            int part = u & 7, b = row + (u >> 3) * 74, at = b + 2 + 8 * part, i = at >> 2, next = (at >> 1) & 1, two = U8(w, b + 66 + part); bool half = next != 0;
            int middle = w[i + 1], a = Joined(w[i], middle, half), c = Joined(middle, w[i + 1 + next], half);
            return HalfBits(ReadU16(w, b)) * ((0.125f + 0.25f * (two & 15)) * (Dot8(t[a & 511], AllSigns((a >> 9) & 127), x0, x1) + Dot8(t[(a >> 16) & 511], AllSigns((a >> 25) & 127), x2, x3))
                + (0.125f + 0.25f * (two >> 4)) * (Dot8(t[c & 511], AllSigns((c >> 9) & 127), x4, x5) + Dot8(t[(c >> 16) & 511], AllSigns((c >> 25) & 127), x6, x7)));
        }
        public static F4 Quad(IV w, IV t, int row, int q)
        {
            int k = q & 63, b = row + (q >> 6) * 74, upper = 4 * (k & 1), e = ReadU16(w, b + 2 + 2 * (k >> 1)), scale = (U8(w, b + 66 + (k >> 3)) >> (k & 4)) & 15;
            return Scaled(Signed(Sizes(t[e & 511] >> (2 * upper)), (AllSigns(e >> 9) >> upper) & 15), HalfBits(ReadU16(w, b)) * (0.125f + 0.25f * scale));
        }
    }

    // [d fp16][32 bytes: the low 8 bits of the entries][32 bytes of signs][8 bytes: their high two bits][8 bytes: two scales of 4 bits a part]: 82 bytes
    internal struct Iq2S : IIQ
    {
        public static int RowBytes(int K) => (K >> 8) * 82;
        public static int Entries() => 1024;
        public static float Part(IV w, IV t, int row, int u, F4 x0, F4 x1, F4 x2, F4 x3, F4 x4, F4 x5, F4 x6, F4 x7)
        {
            int part = u & 7, b = row + (u >> 3) * 82, e = At(w, b + 2 + 4 * part), s = At(w, b + 34 + 4 * part), high = U8(w, b + 66 + part) << 8, two = U8(w, b + 74 + part);
            return HalfBits(ReadU16(w, b)) * ((0.125f + 0.25f * (two & 15)) * (Dot8(t[(e & 255) | (high & 768)], s & 255, x0, x1) + Dot8(t[((e >> 8) & 255) | ((high >> 2) & 768)], (s >> 8) & 255, x2, x3))
                + (0.125f + 0.25f * (two >> 4)) * (Dot8(t[((e >> 16) & 255) | ((high >> 4) & 768)], (s >> 16) & 255, x4, x5) + Dot8(t[((e >> 24) & 255) | ((high >> 6) & 768)], (s >> 24) & 255, x6, x7)));
        }
        public static F4 Quad(IV w, IV t, int row, int q)
        {
            int k = q & 63, b = row + (q >> 6) * 82, upper = 4 * (k & 1), eight = k >> 1, part = k >> 3, entry = U8(w, b + 2 + eight) | (((U8(w, b + 66 + part) >> (2 * (eight & 3))) & 3) << 8);
            return Scaled(Signed(Sizes(t[entry] >> (2 * upper)), (U8(w, b + 34 + eight) >> upper) & 15), HalfBits(ReadU16(w, b)) * (0.125f + 0.25f * ((U8(w, b + 74 + part) >> (k & 4)) & 15)));
        }
    }

    // IQ1: a weight is -1, 0 or 1, all eight of an entry moved by an eighth up or down, times the scale
    private static float DotOne(int entry, bool down, F4 x, F4 y) => Dot(Twos(entry), x) + Dot(Twos(entry >> 8), y) - (down ? 1.125f : 0.875f) * (Sum(x) + Sum(y));
    private static F4 One(int entry, bool down, float scale) { int q = Twos(entry); float less = down ? 1.125f : 0.875f; return new() { A = scale * ((q & 3) - less), B = scale * (((q >> 8) & 3) - less), C = scale * (((q >> 16) & 3) - less), D = scale * (((q >> 24) & 3) - less) }; }

    // [d fp16][32 bytes: the low 8 bits of the entries][8 x 16 bits, one a part: 4 x 3 high bits, a scale of 3 bits, the direction of the eighth]: 50 bytes
    internal struct Iq1S : IIQ
    {
        public static int RowBytes(int K) => (K >> 8) * 50;
        public static int Entries() => 2048;
        public static float Part(IV w, IV t, int row, int u, F4 x0, F4 x1, F4 x2, F4 x3, F4 x4, F4 x5, F4 x6, F4 x7)
        {
            int part = u & 7, b = row + (u >> 3) * 50, e = At(w, b + 2 + 4 * part), high = ReadU16(w, b + 34 + 2 * part); bool down = (high & 0x8000) != 0;
            return HalfBits(ReadU16(w, b)) * (2 * ((high >> 12) & 7) + 1) * (DotOne(t[(e & 255) | ((high & 7) << 8)], down, x0, x1) + DotOne(t[((e >> 8) & 255) | ((high & 56) << 5)], down, x2, x3)
                + DotOne(t[((e >> 16) & 255) | ((high & 448) << 2)], down, x4, x5) + DotOne(t[((e >> 24) & 255) | ((high & 3584) >> 1)], down, x6, x7));
        }
        public static F4 Quad(IV w, IV t, int row, int q)
        {
            int k = q & 63, b = row + (q >> 6) * 50, eight = k >> 1, high = ReadU16(w, b + 34 + 2 * (k >> 3));
            return One(t[U8(w, b + 2 + eight) | (((high >> (3 * (eight & 3))) & 7) << 8)] >> (8 * (k & 1)), (high & 0x8000) != 0, HalfBits(ReadU16(w, b)) * (2 * ((high >> 12) & 7) + 1));
        }
    }

    // [32 bytes: the low 8 bits of the entries][32 x 4 bits: 3 high bits, the direction of the eighth][4 x 16 bits: 4 scales of 3 bits, and at the top 4 bits of d fp16]: 56 bytes, whole words
    internal struct Iq1M : IIQ
    {
        public static int RowBytes(int K) => (K >> 8) * 56;
        public static int Entries() => 2048;
        private static float D(int a, int c) => HalfBits(((a >> 12) & 15) | (((a >> 28) & 15) << 4) | (((c >> 12) & 15) << 8) | (((c >> 28) & 15) << 12));
        public static float Part(IV w, IV t, int row, int u, F4 x0, F4 x1, F4 x2, F4 x3, F4 x4, F4 x5, F4 x6, F4 x7)
        {
            int part = u & 7, b = row + (u >> 3) * 56, i = b >> 2, e = w[i + part], high = ReadU16(w, b + 32 + 2 * part), scales = ReadU16(w, b + 48 + 2 * (part >> 1)) >> (6 * (part & 1));
            return D(w[i + 12], w[i + 13]) * ((2 * (scales & 7) + 1) * (DotOne(t[(e & 255) | ((high & 7) << 8)], (high & 8) != 0, x0, x1) + DotOne(t[((e >> 8) & 255) | ((high & 0x70) << 4)], (high & 0x80) != 0, x2, x3))
                + (2 * ((scales >> 3) & 7) + 1) * (DotOne(t[((e >> 16) & 255) | (high & 0x700)], (high & 0x800) != 0, x4, x5) + DotOne(t[((e >> 24) & 255) | ((high & 0x7000) >> 4)], (high & 0x8000) != 0, x6, x7)));
        }
        public static F4 Quad(IV w, IV t, int row, int q)
        {
            int k = q & 63, b = row + (q >> 6) * 56, i = b >> 2, eight = k >> 1, part = k >> 3, high = (U8(w, b + 32 + (eight >> 1)) >> (4 * (eight & 1))) & 15;
            int scale = (ReadU16(w, b + 48 + 2 * (part >> 1)) >> (6 * (part & 1) + 3 * ((k >> 2) & 1))) & 7;
            return One(t[U8(w, b + eight) | ((high & 7) << 8)] >> (8 * (k & 1)), high >= 8, D(w[i + 12], w[i + 13]) * (2 * scale + 1));
        }
    }

    // ---- three or four levels without a book ----

    // digit n of the fractions of 243 in four bytes, a byte each: 0, 1, 2 mean -1, 0, 1. A byte times 3^n keeps its low 8 bits, and what three times them carries out is the digit
    private static int Digits(int four, int n)
    {
        int power = ((0x1B090301 >> (8 * (n & 3))) & 255) * (1 + 80 * (n >> 2)), even = ((four & 0x00FF00FF) * power) & 0x00FF00FF, odd = (((four >> 8) & 0x00FF00FF) * power) & 0x00FF00FF;
        return (((3 * even) >> 8) & 0x00030003) | ((3 * odd) & 0x03000300);
    }
    private static float DotLess1(int numbers, F4 x) => Dot(numbers, x) - Sum(x);

    // [48 bytes of 5 weights][4 bytes of 4][d fp16]: 54 bytes. The first 32 bytes hold weights l, l + 32, .. (5 times), the next 16 bytes l, l + 16, .. behind them, the last 4 bytes l, l + 4, ..
    internal struct Tq1 : IIQ
    {
        public static int RowBytes(int K) => (K >> 8) * 54;
        public static int Entries() => 0;
        private static int Four(IV w, int b, int k)
        {
            int late = (39 - k) >> 31, last = (59 - k) >> 31, r = k - 40;              // all bits set from quad 40 and from quad 60 on
            int digit = ((k >> 3) & ~late) | ((r >> 2) & late & ~last) | ((k - 60) & last), word = ((k & 7) & ~late) | ((8 + (r & 3)) & late & ~last) | (12 & last);
            return Digits(At(w, b + 4 * word), digit);
        }
        public static float Part(IV w, IV t, int row, int u, F4 x0, F4 x1, F4 x2, F4 x3, F4 x4, F4 x5, F4 x6, F4 x7)
        {
            int b = row + (u >> 3) * 54, k = 8 * (u & 7);
            return HalfBits(ReadU16(w, b + 52)) * (DotLess1(Four(w, b, k), x0) + DotLess1(Four(w, b, k + 1), x1) + DotLess1(Four(w, b, k + 2), x2) + DotLess1(Four(w, b, k + 3), x3)
                + DotLess1(Four(w, b, k + 4), x4) + DotLess1(Four(w, b, k + 5), x5) + DotLess1(Four(w, b, k + 6), x6) + DotLess1(Four(w, b, k + 7), x7));
        }
        public static F4 Quad(IV w, IV t, int row, int q) { int b = row + (q >> 6) * 54; return Scaled(Less(Four(w, b, q & 63), Ones), HalfBits(ReadU16(w, b + 52))); }
    }

    // TQ1_0 with 128 weights a block: [24 bytes of 5 weights][2 bytes of 4][d fp16]: 28 bytes, whole words. 16 bytes hold weights l, l + 16, .., the next 8 bytes l, l + 8, .. behind them, the last 2 bytes l, l + 2, ..
    internal struct Ptq1 : IIQ
    {
        public static int RowBytes(int K) => (K >> 7) * 28;
        public static int Entries() => 0;
        // quads 0 to 29
        private static int Four(IV w, int i, int k)
        {
            int late = (19 - k) >> 31, r = k - 20, digit = ((k >> 2) & ~late) | ((r >> 1) & late), word = ((k & 3) & ~late) | ((4 + (r & 1)) & late);
            return Digits(w[i + word], digit);
        }
        // every quad: 30 and 31 are two digits each of the last two bytes. Without a branch: 32 of them in the row kernel were more than a software renderer could build
        private static int Any(IV w, int i, int k)
        {
            int last = (29 - k) >> 31, late = ((19 - k) >> 31) & ~last, first = ~(late | last), r = k - 20;
            int digit = ((k >> 2) & first) | ((r >> 1) & late) | ((2 * (k - 30)) & last), word = ((k & 3) & first) | ((4 + (r & 1)) & late) | (6 & last), four = w[i + word];
            return (Digits(four, digit) & (0xFFFF | ~last)) | ((Digits(four, digit + 1) << 16) & last);
        }
        public static float Part(IV w, IV t, int row, int u, F4 x0, F4 x1, F4 x2, F4 x3, F4 x4, F4 x5, F4 x6, F4 x7)
        {
            int i = (row + (u >> 2) * 28) >> 2, k = 8 * (u & 3);
            return HalfBits((w[i + 6] >> 16) & 0xFFFF) * (DotLess1(Four(w, i, k), x0) + DotLess1(Four(w, i, k + 1), x1) + DotLess1(Four(w, i, k + 2), x2) + DotLess1(Four(w, i, k + 3), x3)
                + DotLess1(Four(w, i, k + 4), x4) + DotLess1(Four(w, i, k + 5), x5) + DotLess1(Any(w, i, k + 6), x6) + DotLess1(Any(w, i, k + 7), x7));
        }
        public static F4 Quad(IV w, IV t, int row, int q) { int i = (row + (q >> 5) * 28) >> 2; return Scaled(Less(Any(w, i, q & 31), Ones), HalfBits((w[i + 6] >> 16) & 0xFFFF)); }
    }

    // [64 bytes: 2 bits a weight, as in Q2_K; 0..3 mean -1..2][d fp16]: 66 bytes
    internal struct Tq2 : IIQ
    {
        public static int RowBytes(int K) => (K >> 8) * 66;
        public static int Entries() => 0;
        public static float Part(IV w, IV t, int row, int u, F4 x0, F4 x1, F4 x2, F4 x3, F4 x4, F4 x5, F4 x6, F4 x7)
        {
            int part = u & 7, b = row + (u >> 3) * 66, i = (b >> 2) + 8 * (part >> 2), next = (b >> 1) & 1, s = 2 * (part & 3); bool half = next != 0;
            int w1 = w[i + 1], w2 = w[i + 2], w3 = w[i + 3], w4 = w[i + 4], w5 = w[i + 5], w6 = w[i + 6], w7 = w[i + 7];
            return HalfBits(ReadU16(w, b + 64)) * (DotLess1((Joined(w[i], w1, half) >> s) & Threes, x0) + DotLess1((Joined(w1, w2, half) >> s) & Threes, x1) + DotLess1((Joined(w2, w3, half) >> s) & Threes, x2)
                + DotLess1((Joined(w3, w4, half) >> s) & Threes, x3) + DotLess1((Joined(w4, w5, half) >> s) & Threes, x4) + DotLess1((Joined(w5, w6, half) >> s) & Threes, x5)
                + DotLess1((Joined(w6, w7, half) >> s) & Threes, x6) + DotLess1((Joined(w7, w[i + 7 + next], half) >> s) & Threes, x7));
        }
        public static F4 Quad(IV w, IV t, int row, int q)
        {
            int k = q & 63, part = k >> 3, b = row + (q >> 6) * 66;
            return Scaled(Less((At(w, b + 32 * (part >> 2) + 4 * (k & 7)) >> (2 * (part & 3))) & Threes, Ones), HalfBits(ReadU16(w, b + 64)));
        }
    }

    // [d fp16][16 bytes: 2 bits a weight, one after another; 0..3 mean -1..2]: 18 bytes for 64 weights
    internal struct Q20 : IIQ
    {
        public static int RowBytes(int K) => (K >> 6) * 18;
        public static int Entries() => 0;
        public static float Part(IV w, IV t, int row, int u, F4 x0, F4 x1, F4 x2, F4 x3, F4 x4, F4 x5, F4 x6, F4 x7)
        {
            int b = row + (u >> 1) * 18, at = b + 2 + 8 * (u & 1), a = At(w, at), c = At(w, at + 4);
            return HalfBits(ReadU16(w, b)) * (DotLess1(Twos(a), x0) + DotLess1(Twos(a >> 8), x1) + DotLess1(Twos(a >> 16), x2) + DotLess1(Twos(a >> 24), x3)
                + DotLess1(Twos(c), x4) + DotLess1(Twos(c >> 8), x5) + DotLess1(Twos(c >> 16), x6) + DotLess1(Twos(c >> 24), x7));
        }
        public static F4 Quad(IV w, IV t, int row, int q) { int b = row + (q >> 4) * 18; return Scaled(Less(Twos(U8(w, b + 2 + (q & 15))), Ones), HalfBits(ReadU16(w, b))); }
    }

    // [d fp16][16 bytes: a bit a weight, set = d, else -d]: 18 bytes for 128 weights
    internal struct Q10 : IIQ
    {
        public static int RowBytes(int K) => (K >> 7) * 18;
        public static int Entries() => 0;
        public static float Part(IV w, IV t, int row, int u, F4 x0, F4 x1, F4 x2, F4 x3, F4 x4, F4 x5, F4 x6, F4 x7)
        {
            int b = row + (u >> 2) * 18, a = At(w, b + 2 + 4 * (u & 3));
            return HalfBits(ReadU16(w, b)) * (DotLess1(2 * Bits(a), x0) + DotLess1(2 * Bits(a >> 4), x1) + DotLess1(2 * Bits(a >> 8), x2) + DotLess1(2 * Bits(a >> 12), x3)
                + DotLess1(2 * Bits(a >> 16), x4) + DotLess1(2 * Bits(a >> 20), x5) + DotLess1(2 * Bits(a >> 24), x6) + DotLess1(2 * Bits(a >> 28), x7));
        }
        public static F4 Quad(IV w, IV t, int row, int q) { int b = row + (q >> 5) * 18; return Scaled(Less(2 * Bits(U8(w, b + 2 + ((q & 31) >> 1)) >> (4 * (q & 1))), Ones), HalfBits(ReadU16(w, b))); }
    }

    // ---- 4 and 5 bits ----

    // twice the 4-bit float in the lowest bits: a sign and 0, 1, 2, 3, 4, 6, 8, 12; and four of them, one in the low half of each byte, times x
    private static int SmallFloat(int four) { int size = (int)((0xC8643210u >> (4 * (four & 7))) & 15); return (four & 8) != 0 ? -size : size; }
    private static float DotSmall(int c, F4 x) => x.A * SmallFloat(c) + x.B * SmallFloat(c >> 8) + x.C * SmallFloat(c >> 16) + x.D * SmallFloat(c >> 24);

    // [4 bytes: a scale for each 16 weights, 4 bits of exponent and 3 behind the point][32 bytes: 4 bits a weight, a sign and 0, 1, 2, 3, 4, 6, 8, 12]: 36 bytes for 64 weights, whole words. The low halves of 8 bytes are weights 0..7
    internal struct Nvfp4 : IIQ
    {
        public static int RowBytes(int K) => (K >> 6) * 36;
        public static int Entries() => 0;
        // half the scale's number: ggml counts the eight values above in halves
        private static float Scale(int s)
        {
            int e = (s >> 3) & 15, m = s & 7; float r = e == 0 ? m * (1f / 1024f) : Interop.IntAsFloat((uint)(((e + 119) << 23) | (m << 20)));
            return s == 0x7F ? 0f : r;
        }
        public static float Part(IV w, IV t, int row, int u, F4 x0, F4 x1, F4 x2, F4 x3, F4 x4, F4 x5, F4 x6, F4 x7)
        {
            int i = (row + (u >> 1) * 36) >> 2, s = w[i] >> (16 * (u & 1)), at = i + 1 + 4 * (u & 1), a = w[at], b = w[at + 1], c = w[at + 2], d = w[at + 3];
            return Scale(s & 255) * (DotSmall(a, x0) + DotSmall(b, x1) + DotSmall(a >> 4, x2) + DotSmall(b >> 4, x3)) + Scale((s >> 8) & 255) * (DotSmall(c, x4) + DotSmall(d, x5) + DotSmall(c >> 4, x6) + DotSmall(d >> 4, x7));
        }
        public static F4 Quad(IV w, IV t, int row, int q)
        {
            int i = (row + (q >> 4) * 36) >> 2, sixteen = (q >> 2) & 3, c = w[i + 1 + 2 * sixteen + (q & 1)] >> (4 * ((q >> 1) & 1)); float scale = Scale((w[i] >> (8 * sixteen)) & 255);
            return new() { A = scale * SmallFloat(c), B = scale * SmallFloat(c >> 8), C = scale * SmallFloat(c >> 16), D = scale * SmallFloat(c >> 24) };
        }
    }

    // [d fp16][m fp16][4 bytes: the fifth bits][16 bytes: 4 bits a weight, the low halves are weights 0..15]: 24 bytes for 32 weights, whole words. A weight is d * (0..31) + m
    internal struct Q51 : IIQ
    {
        public static int RowBytes(int K) => (K >> 5) * 24;
        public static int Entries() => 0;
        private static int Four(int fours, int fifths, int q) => ((fours >> (q & 4)) & Fifteens) | (Bits(fifths >> (4 * q)) << 4);
        public static float Part(IV w, IV t, int row, int u, F4 x0, F4 x1, F4 x2, F4 x3, F4 x4, F4 x5, F4 x6, F4 x7)
        {
            int i = (row + u * 24) >> 2, both = w[i], h = w[i + 1], a = w[i + 2], b = w[i + 3], c = w[i + 4], d = w[i + 5];
            return HalfBits(both & 0xFFFF) * (Dot(Four(a, h, 0), x0) + Dot(Four(b, h, 1), x1) + Dot(Four(c, h, 2), x2) + Dot(Four(d, h, 3), x3) + Dot(Four(a, h, 4), x4) + Dot(Four(b, h, 5), x5) + Dot(Four(c, h, 6), x6) + Dot(Four(d, h, 7), x7))
                + HalfBits((both >> 16) & 0xFFFF) * (Sum(x0) + Sum(x1) + Sum(x2) + Sum(x3) + Sum(x4) + Sum(x5) + Sum(x6) + Sum(x7));
        }
        public static F4 Quad(IV w, IV t, int row, int q)
        {
            int i = (row + (q >> 3) * 24) >> 2, k = q & 7, both = w[i];
            return ScaledLess(Four(w[i + 2 + (k & 3)], w[i + 1], k), HalfBits(both & 0xFFFF), -HalfBits((both >> 16) & 0xFFFF));
        }
    }

    // 8-bit floats: [sign][4 bits of exponent][3 behind the point], a byte a weight. (0x7F and 0xFF are no numbers and stand in no file of weights; here they are 480.)
    internal struct F8 : IIQ
    {
        public static int RowBytes(int K) => K;
        public static int Entries() => 0;
        // Without a branch: a kernel decodes hundreds of weights in one piece of code, and two branches for each made shaders that a software renderer did not finish in four minutes. A number without a leading one (exponent 0) is read with the
        // exponent of the next larger ones, which adds 1/64 to it; taking that off again is exact.
        private static float One(int s)
        {
            int sign = (s & 128) << 24, size = s & 127, small = (size - 8) >> 31;
            return Interop.IntAsFloat((uint)(((size << 20) + 0x3C000000 - (small << 23)) | sign)) - Interop.IntAsFloat((uint)((small & 0x3C800000) | sign));
        }
        private static float DotOf(int c, F4 x) => x.A * One(c) + x.B * One(c >> 8) + x.C * One(c >> 16) + x.D * One(c >> 24);
        public static float Part(IV w, IV t, int row, int u, F4 x0, F4 x1, F4 x2, F4 x3, F4 x4, F4 x5, F4 x6, F4 x7)
        {
            int i = (row >> 2) + 8 * u;
            return DotOf(w[i], x0) + DotOf(w[i + 1], x1) + DotOf(w[i + 2], x2) + DotOf(w[i + 3], x3) + DotOf(w[i + 4], x4) + DotOf(w[i + 5], x5) + DotOf(w[i + 6], x6) + DotOf(w[i + 7], x7);
        }
        public static F4 Quad(IV w, IV t, int row, int q) { int c = w[(row >> 2) + q]; return new() { A = One(c), B = One(c >> 8), C = One(c >> 16), D = One(c >> 24) }; }
    }
}
