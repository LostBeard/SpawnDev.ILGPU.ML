// Written by tools/llm-bench/gen_prompt_attention.py; change that, not this.
using ILGPU;
using ILGPU.Runtime;
using FV = ILGPU.Runtime.ArrayView1D<float, ILGPU.Stride1D.Dense>;

namespace SpawnDev.ILGPU.ML.Kernels;

internal static partial class PromptAttention
{
    /// <summary>Heads of 64 values.</summary>
    public static void D64<T>(FV q, ArrayView<uint> keys, ArrayView<uint> values, FV att, int R, int H, int kvH, int p, int window, float scale) where T : struct, IPair
    {
        int t = Group.IdxX, G = H / kvH, rowsPer = Queries / G, hk = Grid.IdxX % kvH, r0 = Grid.IdxX / kvH * rowsPer, rows = IntrinsicMath.Min(rowsPer, R - r0), last = p + r0 + rows - 1, first = IntrinsicMath.Max(0, p + r0 - window + 1);
        int vb = t / 8 * 4, kb = t % 8 * 8, ob = t / 16 * 8, at = t % 16 * 2, row = kvH * 32; float up = T.Up();
        var sh = SharedMemory.Allocate<float>(2720); if (t < 32) { sh[2560 + t] = Nothing; sh[2592 + t] = 0f; }
        int qr0 = (vb + 0) / G, q0 = (IntrinsicMath.Min(r0 + qr0, R - 1) * H + hk * G + (vb + 0) % G) * 64, to0 = qr0 < rows ? p + r0 + qr0 : -1, from0 = to0 - window; var qv0 = q.SubView(q0, 64);
        int qr1 = (vb + 1) / G, q1 = (IntrinsicMath.Min(r0 + qr1, R - 1) * H + hk * G + (vb + 1) % G) * 64, to1 = qr1 < rows ? p + r0 + qr1 : -1, from1 = to1 - window; var qv1 = q.SubView(q1, 64);
        int qr2 = (vb + 2) / G, q2 = (IntrinsicMath.Min(r0 + qr2, R - 1) * H + hk * G + (vb + 2) % G) * 64, to2 = qr2 < rows ? p + r0 + qr2 : -1, from2 = to2 - window; var qv2 = q.SubView(q2, 64);
        int qr3 = (vb + 3) / G, q3 = (IntrinsicMath.Min(r0 + qr3, R - 1) * H + hk * G + (vb + 3) % G) * 64, to3 = qr3 < rows ? p + r0 + qr3 : -1, from3 = to3 - window; var qv3 = q.SubView(q3, 64);
        int n0 = ob + 0, or0 = n0 / G, o0 = (IntrinsicMath.Min(r0 + or0, R - 1) * H + hk * G + n0 % G) * 64 + at * 2; var a0 = att.SubView(o0, 4);
        int n1 = ob + 1, or1 = n1 / G, o1 = (IntrinsicMath.Min(r0 + or1, R - 1) * H + hk * G + n1 % G) * 64 + at * 2; var a1 = att.SubView(o1, 4);
        int n2 = ob + 2, or2 = n2 / G, o2 = (IntrinsicMath.Min(r0 + or2, R - 1) * H + hk * G + n2 % G) * 64 + at * 2; var a2 = att.SubView(o2, 4);
        int n3 = ob + 3, or3 = n3 / G, o3 = (IntrinsicMath.Min(r0 + or3, R - 1) * H + hk * G + n3 % G) * 64 + at * 2; var a3 = att.SubView(o3, 4);
        int n4 = ob + 4, or4 = n4 / G, o4 = (IntrinsicMath.Min(r0 + or4, R - 1) * H + hk * G + n4 % G) * 64 + at * 2; var a4 = att.SubView(o4, 4);
        int n5 = ob + 5, or5 = n5 / G, o5 = (IntrinsicMath.Min(r0 + or5, R - 1) * H + hk * G + n5 % G) * 64 + at * 2; var a5 = att.SubView(o5, 4);
        int n6 = ob + 6, or6 = n6 / G, o6 = (IntrinsicMath.Min(r0 + or6, R - 1) * H + hk * G + n6 % G) * 64 + at * 2; var a6 = att.SubView(o6, 4);
        int n7 = ob + 7, or7 = n7 / G, o7 = (IntrinsicMath.Min(r0 + or7, R - 1) * H + hk * G + n7 % G) * 64 + at * 2; var a7 = att.SubView(o7, 4);
        for (int j0 = first; j0 <= last; j0 += Keys)
        {
            float s00 = 0f, s01 = 0f, s02 = 0f, s03 = 0f, s04 = 0f, s05 = 0f, s06 = 0f, s07 = 0f;
            float s10 = 0f, s11 = 0f, s12 = 0f, s13 = 0f, s14 = 0f, s15 = 0f, s16 = 0f, s17 = 0f;
            float s20 = 0f, s21 = 0f, s22 = 0f, s23 = 0f, s24 = 0f, s25 = 0f, s26 = 0f, s27 = 0f;
            float s30 = 0f, s31 = 0f, s32 = 0f, s33 = 0f, s34 = 0f, s35 = 0f, s36 = 0f, s37 = 0f;
            int k0 = (IntrinsicMath.Min(j0 + kb + 0, last) * kvH + hk) * 32, k1 = (IntrinsicMath.Min(j0 + kb + 1, last) * kvH + hk) * 32, k2 = (IntrinsicMath.Min(j0 + kb + 2, last) * kvH + hk) * 32, k3 = (IntrinsicMath.Min(j0 + kb + 3, last) * kvH + hk) * 32, k4 = (IntrinsicMath.Min(j0 + kb + 4, last) * kvH + hk) * 32, k5 = (IntrinsicMath.Min(j0 + kb + 5, last) * kvH + hk) * 32, k6 = (IntrinsicMath.Min(j0 + kb + 6, last) * kvH + hk) * 32, k7 = (IntrinsicMath.Min(j0 + kb + 7, last) * kvH + hk) * 32;
            var kv0 = keys.SubView(k0, 32); var kv1 = keys.SubView(k1, 32); var kv2 = keys.SubView(k2, 32); var kv3 = keys.SubView(k3, 32); var kv4 = keys.SubView(k4, 32); var kv5 = keys.SubView(k5, 32); var kv6 = keys.SubView(k6, 32); var kv7 = keys.SubView(k7, 32);
            for (int d = 0; d < 32; d += 2)
            {
                {
                    float x0 = qv0[2 * d + 0] * up, y0 = qv0[2 * d + 1] * up, x1 = qv1[2 * d + 0] * up, y1 = qv1[2 * d + 1] * up, x2 = qv2[2 * d + 0] * up, y2 = qv2[2 * d + 1] * up, x3 = qv3[2 * d + 0] * up, y3 = qv3[2 * d + 1] * up;
                    uint w0 = kv0[d + 0]; float g0 = T.Low(w0), b0 = T.High(w0);
                    s00 = float.MultiplyAddEstimate(y0, b0, float.MultiplyAddEstimate(x0, g0, s00)); s10 = float.MultiplyAddEstimate(y1, b0, float.MultiplyAddEstimate(x1, g0, s10)); s20 = float.MultiplyAddEstimate(y2, b0, float.MultiplyAddEstimate(x2, g0, s20)); s30 = float.MultiplyAddEstimate(y3, b0, float.MultiplyAddEstimate(x3, g0, s30));
                    uint w1 = kv1[d + 0]; float g1 = T.Low(w1), b1 = T.High(w1);
                    s01 = float.MultiplyAddEstimate(y0, b1, float.MultiplyAddEstimate(x0, g1, s01)); s11 = float.MultiplyAddEstimate(y1, b1, float.MultiplyAddEstimate(x1, g1, s11)); s21 = float.MultiplyAddEstimate(y2, b1, float.MultiplyAddEstimate(x2, g1, s21)); s31 = float.MultiplyAddEstimate(y3, b1, float.MultiplyAddEstimate(x3, g1, s31));
                    uint w2 = kv2[d + 0]; float g2 = T.Low(w2), b2 = T.High(w2);
                    s02 = float.MultiplyAddEstimate(y0, b2, float.MultiplyAddEstimate(x0, g2, s02)); s12 = float.MultiplyAddEstimate(y1, b2, float.MultiplyAddEstimate(x1, g2, s12)); s22 = float.MultiplyAddEstimate(y2, b2, float.MultiplyAddEstimate(x2, g2, s22)); s32 = float.MultiplyAddEstimate(y3, b2, float.MultiplyAddEstimate(x3, g2, s32));
                    uint w3 = kv3[d + 0]; float g3 = T.Low(w3), b3 = T.High(w3);
                    s03 = float.MultiplyAddEstimate(y0, b3, float.MultiplyAddEstimate(x0, g3, s03)); s13 = float.MultiplyAddEstimate(y1, b3, float.MultiplyAddEstimate(x1, g3, s13)); s23 = float.MultiplyAddEstimate(y2, b3, float.MultiplyAddEstimate(x2, g3, s23)); s33 = float.MultiplyAddEstimate(y3, b3, float.MultiplyAddEstimate(x3, g3, s33));
                    uint w4 = kv4[d + 0]; float g4 = T.Low(w4), b4 = T.High(w4);
                    s04 = float.MultiplyAddEstimate(y0, b4, float.MultiplyAddEstimate(x0, g4, s04)); s14 = float.MultiplyAddEstimate(y1, b4, float.MultiplyAddEstimate(x1, g4, s14)); s24 = float.MultiplyAddEstimate(y2, b4, float.MultiplyAddEstimate(x2, g4, s24)); s34 = float.MultiplyAddEstimate(y3, b4, float.MultiplyAddEstimate(x3, g4, s34));
                    uint w5 = kv5[d + 0]; float g5 = T.Low(w5), b5 = T.High(w5);
                    s05 = float.MultiplyAddEstimate(y0, b5, float.MultiplyAddEstimate(x0, g5, s05)); s15 = float.MultiplyAddEstimate(y1, b5, float.MultiplyAddEstimate(x1, g5, s15)); s25 = float.MultiplyAddEstimate(y2, b5, float.MultiplyAddEstimate(x2, g5, s25)); s35 = float.MultiplyAddEstimate(y3, b5, float.MultiplyAddEstimate(x3, g5, s35));
                    uint w6 = kv6[d + 0]; float g6 = T.Low(w6), b6 = T.High(w6);
                    s06 = float.MultiplyAddEstimate(y0, b6, float.MultiplyAddEstimate(x0, g6, s06)); s16 = float.MultiplyAddEstimate(y1, b6, float.MultiplyAddEstimate(x1, g6, s16)); s26 = float.MultiplyAddEstimate(y2, b6, float.MultiplyAddEstimate(x2, g6, s26)); s36 = float.MultiplyAddEstimate(y3, b6, float.MultiplyAddEstimate(x3, g6, s36));
                    uint w7 = kv7[d + 0]; float g7 = T.Low(w7), b7 = T.High(w7);
                    s07 = float.MultiplyAddEstimate(y0, b7, float.MultiplyAddEstimate(x0, g7, s07)); s17 = float.MultiplyAddEstimate(y1, b7, float.MultiplyAddEstimate(x1, g7, s17)); s27 = float.MultiplyAddEstimate(y2, b7, float.MultiplyAddEstimate(x2, g7, s27)); s37 = float.MultiplyAddEstimate(y3, b7, float.MultiplyAddEstimate(x3, g7, s37));
                }
                {
                    float x0 = qv0[2 * d + 2] * up, y0 = qv0[2 * d + 3] * up, x1 = qv1[2 * d + 2] * up, y1 = qv1[2 * d + 3] * up, x2 = qv2[2 * d + 2] * up, y2 = qv2[2 * d + 3] * up, x3 = qv3[2 * d + 2] * up, y3 = qv3[2 * d + 3] * up;
                    uint w0 = kv0[d + 1]; float g0 = T.Low(w0), b0 = T.High(w0);
                    s00 = float.MultiplyAddEstimate(y0, b0, float.MultiplyAddEstimate(x0, g0, s00)); s10 = float.MultiplyAddEstimate(y1, b0, float.MultiplyAddEstimate(x1, g0, s10)); s20 = float.MultiplyAddEstimate(y2, b0, float.MultiplyAddEstimate(x2, g0, s20)); s30 = float.MultiplyAddEstimate(y3, b0, float.MultiplyAddEstimate(x3, g0, s30));
                    uint w1 = kv1[d + 1]; float g1 = T.Low(w1), b1 = T.High(w1);
                    s01 = float.MultiplyAddEstimate(y0, b1, float.MultiplyAddEstimate(x0, g1, s01)); s11 = float.MultiplyAddEstimate(y1, b1, float.MultiplyAddEstimate(x1, g1, s11)); s21 = float.MultiplyAddEstimate(y2, b1, float.MultiplyAddEstimate(x2, g1, s21)); s31 = float.MultiplyAddEstimate(y3, b1, float.MultiplyAddEstimate(x3, g1, s31));
                    uint w2 = kv2[d + 1]; float g2 = T.Low(w2), b2 = T.High(w2);
                    s02 = float.MultiplyAddEstimate(y0, b2, float.MultiplyAddEstimate(x0, g2, s02)); s12 = float.MultiplyAddEstimate(y1, b2, float.MultiplyAddEstimate(x1, g2, s12)); s22 = float.MultiplyAddEstimate(y2, b2, float.MultiplyAddEstimate(x2, g2, s22)); s32 = float.MultiplyAddEstimate(y3, b2, float.MultiplyAddEstimate(x3, g2, s32));
                    uint w3 = kv3[d + 1]; float g3 = T.Low(w3), b3 = T.High(w3);
                    s03 = float.MultiplyAddEstimate(y0, b3, float.MultiplyAddEstimate(x0, g3, s03)); s13 = float.MultiplyAddEstimate(y1, b3, float.MultiplyAddEstimate(x1, g3, s13)); s23 = float.MultiplyAddEstimate(y2, b3, float.MultiplyAddEstimate(x2, g3, s23)); s33 = float.MultiplyAddEstimate(y3, b3, float.MultiplyAddEstimate(x3, g3, s33));
                    uint w4 = kv4[d + 1]; float g4 = T.Low(w4), b4 = T.High(w4);
                    s04 = float.MultiplyAddEstimate(y0, b4, float.MultiplyAddEstimate(x0, g4, s04)); s14 = float.MultiplyAddEstimate(y1, b4, float.MultiplyAddEstimate(x1, g4, s14)); s24 = float.MultiplyAddEstimate(y2, b4, float.MultiplyAddEstimate(x2, g4, s24)); s34 = float.MultiplyAddEstimate(y3, b4, float.MultiplyAddEstimate(x3, g4, s34));
                    uint w5 = kv5[d + 1]; float g5 = T.Low(w5), b5 = T.High(w5);
                    s05 = float.MultiplyAddEstimate(y0, b5, float.MultiplyAddEstimate(x0, g5, s05)); s15 = float.MultiplyAddEstimate(y1, b5, float.MultiplyAddEstimate(x1, g5, s15)); s25 = float.MultiplyAddEstimate(y2, b5, float.MultiplyAddEstimate(x2, g5, s25)); s35 = float.MultiplyAddEstimate(y3, b5, float.MultiplyAddEstimate(x3, g5, s35));
                    uint w6 = kv6[d + 1]; float g6 = T.Low(w6), b6 = T.High(w6);
                    s06 = float.MultiplyAddEstimate(y0, b6, float.MultiplyAddEstimate(x0, g6, s06)); s16 = float.MultiplyAddEstimate(y1, b6, float.MultiplyAddEstimate(x1, g6, s16)); s26 = float.MultiplyAddEstimate(y2, b6, float.MultiplyAddEstimate(x2, g6, s26)); s36 = float.MultiplyAddEstimate(y3, b6, float.MultiplyAddEstimate(x3, g6, s36));
                    uint w7 = kv7[d + 1]; float g7 = T.Low(w7), b7 = T.High(w7);
                    s07 = float.MultiplyAddEstimate(y0, b7, float.MultiplyAddEstimate(x0, g7, s07)); s17 = float.MultiplyAddEstimate(y1, b7, float.MultiplyAddEstimate(x1, g7, s17)); s27 = float.MultiplyAddEstimate(y2, b7, float.MultiplyAddEstimate(x2, g7, s27)); s37 = float.MultiplyAddEstimate(y3, b7, float.MultiplyAddEstimate(x3, g7, s37));
                }
            }
            s00 = Seen(j0 + kb + 0, from0, to0) ? s00 * scale : Nothing; s01 = Seen(j0 + kb + 1, from0, to0) ? s01 * scale : Nothing; s02 = Seen(j0 + kb + 2, from0, to0) ? s02 * scale : Nothing; s03 = Seen(j0 + kb + 3, from0, to0) ? s03 * scale : Nothing; s04 = Seen(j0 + kb + 4, from0, to0) ? s04 * scale : Nothing; s05 = Seen(j0 + kb + 5, from0, to0) ? s05 * scale : Nothing; s06 = Seen(j0 + kb + 6, from0, to0) ? s06 * scale : Nothing; s07 = Seen(j0 + kb + 7, from0, to0) ? s07 * scale : Nothing;
            sh[2048 + (vb + 0) * 8 + t % 8] = Most(Most(s00, s01, s02, s03), Most(s04, s05, s06, s07));
            s10 = Seen(j0 + kb + 0, from1, to1) ? s10 * scale : Nothing; s11 = Seen(j0 + kb + 1, from1, to1) ? s11 * scale : Nothing; s12 = Seen(j0 + kb + 2, from1, to1) ? s12 * scale : Nothing; s13 = Seen(j0 + kb + 3, from1, to1) ? s13 * scale : Nothing; s14 = Seen(j0 + kb + 4, from1, to1) ? s14 * scale : Nothing; s15 = Seen(j0 + kb + 5, from1, to1) ? s15 * scale : Nothing; s16 = Seen(j0 + kb + 6, from1, to1) ? s16 * scale : Nothing; s17 = Seen(j0 + kb + 7, from1, to1) ? s17 * scale : Nothing;
            sh[2048 + (vb + 1) * 8 + t % 8] = Most(Most(s10, s11, s12, s13), Most(s14, s15, s16, s17));
            s20 = Seen(j0 + kb + 0, from2, to2) ? s20 * scale : Nothing; s21 = Seen(j0 + kb + 1, from2, to2) ? s21 * scale : Nothing; s22 = Seen(j0 + kb + 2, from2, to2) ? s22 * scale : Nothing; s23 = Seen(j0 + kb + 3, from2, to2) ? s23 * scale : Nothing; s24 = Seen(j0 + kb + 4, from2, to2) ? s24 * scale : Nothing; s25 = Seen(j0 + kb + 5, from2, to2) ? s25 * scale : Nothing; s26 = Seen(j0 + kb + 6, from2, to2) ? s26 * scale : Nothing; s27 = Seen(j0 + kb + 7, from2, to2) ? s27 * scale : Nothing;
            sh[2048 + (vb + 2) * 8 + t % 8] = Most(Most(s20, s21, s22, s23), Most(s24, s25, s26, s27));
            s30 = Seen(j0 + kb + 0, from3, to3) ? s30 * scale : Nothing; s31 = Seen(j0 + kb + 1, from3, to3) ? s31 * scale : Nothing; s32 = Seen(j0 + kb + 2, from3, to3) ? s32 * scale : Nothing; s33 = Seen(j0 + kb + 3, from3, to3) ? s33 * scale : Nothing; s34 = Seen(j0 + kb + 4, from3, to3) ? s34 * scale : Nothing; s35 = Seen(j0 + kb + 5, from3, to3) ? s35 * scale : Nothing; s36 = Seen(j0 + kb + 6, from3, to3) ? s36 * scale : Nothing; s37 = Seen(j0 + kb + 7, from3, to3) ? s37 * scale : Nothing;
            sh[2048 + (vb + 3) * 8 + t % 8] = Most(Most(s30, s31, s32, s33), Most(s34, s35, s36, s37));
            Group.Barrier();
            {
                float most = Nothing; for (int i = 0; i < 8; i++) most = MathF.Max(most, sh[2048 + (vb + 0) * 8 + i]);
                float old = sh[2560 + vb + 0], now = MathF.Max(old, most); int w = (vb + 0) * Keys + kb;
                float e0 = Weight(s00, now), e1 = Weight(s01, now), e2 = Weight(s02, now), e3 = Weight(s03, now), e4 = Weight(s04, now), e5 = Weight(s05, now), e6 = Weight(s06, now), e7 = Weight(s07, now);
                sh[w + 0] = e0; sh[w + 1] = e1; sh[w + 2] = e2; sh[w + 3] = e3; sh[w + 4] = e4; sh[w + 5] = e5; sh[w + 6] = e6; sh[w + 7] = e7;
                sh[2304 + (vb + 0) * 8 + t % 8] = e0 + e1 + e2 + e3 + e4 + e5 + e6 + e7; if (kb == 0) { sh[2624 + vb + 0] = Weight(old, now); sh[2656 + vb + 0] = now; }
            }
            {
                float most = Nothing; for (int i = 0; i < 8; i++) most = MathF.Max(most, sh[2048 + (vb + 1) * 8 + i]);
                float old = sh[2560 + vb + 1], now = MathF.Max(old, most); int w = (vb + 1) * Keys + kb;
                float e0 = Weight(s10, now), e1 = Weight(s11, now), e2 = Weight(s12, now), e3 = Weight(s13, now), e4 = Weight(s14, now), e5 = Weight(s15, now), e6 = Weight(s16, now), e7 = Weight(s17, now);
                sh[w + 0] = e0; sh[w + 1] = e1; sh[w + 2] = e2; sh[w + 3] = e3; sh[w + 4] = e4; sh[w + 5] = e5; sh[w + 6] = e6; sh[w + 7] = e7;
                sh[2304 + (vb + 1) * 8 + t % 8] = e0 + e1 + e2 + e3 + e4 + e5 + e6 + e7; if (kb == 0) { sh[2624 + vb + 1] = Weight(old, now); sh[2656 + vb + 1] = now; }
            }
            {
                float most = Nothing; for (int i = 0; i < 8; i++) most = MathF.Max(most, sh[2048 + (vb + 2) * 8 + i]);
                float old = sh[2560 + vb + 2], now = MathF.Max(old, most); int w = (vb + 2) * Keys + kb;
                float e0 = Weight(s20, now), e1 = Weight(s21, now), e2 = Weight(s22, now), e3 = Weight(s23, now), e4 = Weight(s24, now), e5 = Weight(s25, now), e6 = Weight(s26, now), e7 = Weight(s27, now);
                sh[w + 0] = e0; sh[w + 1] = e1; sh[w + 2] = e2; sh[w + 3] = e3; sh[w + 4] = e4; sh[w + 5] = e5; sh[w + 6] = e6; sh[w + 7] = e7;
                sh[2304 + (vb + 2) * 8 + t % 8] = e0 + e1 + e2 + e3 + e4 + e5 + e6 + e7; if (kb == 0) { sh[2624 + vb + 2] = Weight(old, now); sh[2656 + vb + 2] = now; }
            }
            {
                float most = Nothing; for (int i = 0; i < 8; i++) most = MathF.Max(most, sh[2048 + (vb + 3) * 8 + i]);
                float old = sh[2560 + vb + 3], now = MathF.Max(old, most); int w = (vb + 3) * Keys + kb;
                float e0 = Weight(s30, now), e1 = Weight(s31, now), e2 = Weight(s32, now), e3 = Weight(s33, now), e4 = Weight(s34, now), e5 = Weight(s35, now), e6 = Weight(s36, now), e7 = Weight(s37, now);
                sh[w + 0] = e0; sh[w + 1] = e1; sh[w + 2] = e2; sh[w + 3] = e3; sh[w + 4] = e4; sh[w + 5] = e5; sh[w + 6] = e6; sh[w + 7] = e7;
                sh[2304 + (vb + 3) * 8 + t % 8] = e0 + e1 + e2 + e3 + e4 + e5 + e6 + e7; if (kb == 0) { sh[2624 + vb + 3] = Weight(old, now); sh[2656 + vb + 3] = now; }
            }
            Group.Barrier();
            if (t < 32) { float sum = 0f; for (int i = 0; i < 8; i++) sum += sh[2304 + t * 8 + i]; sum += sh[2592 + t] * sh[2624 + t]; sh[2592 + t] = sum; sh[2688 + t] = j0 + Keys > last ? 1f / sum : 1f; sh[2560 + t] = sh[2656 + t]; }
            float v0_0 = 0f, v0_1 = 0f, v0_2 = 0f, v0_3 = 0f; if (j0 != first) { float f = sh[2624 + n0]; v0_0 = a0[0] * f; v0_1 = a0[1] * f; v0_2 = a0[2] * f; v0_3 = a0[3] * f; }
            float v1_0 = 0f, v1_1 = 0f, v1_2 = 0f, v1_3 = 0f; if (j0 != first) { float f = sh[2624 + n1]; v1_0 = a1[0] * f; v1_1 = a1[1] * f; v1_2 = a1[2] * f; v1_3 = a1[3] * f; }
            float v2_0 = 0f, v2_1 = 0f, v2_2 = 0f, v2_3 = 0f; if (j0 != first) { float f = sh[2624 + n2]; v2_0 = a2[0] * f; v2_1 = a2[1] * f; v2_2 = a2[2] * f; v2_3 = a2[3] * f; }
            float v3_0 = 0f, v3_1 = 0f, v3_2 = 0f, v3_3 = 0f; if (j0 != first) { float f = sh[2624 + n3]; v3_0 = a3[0] * f; v3_1 = a3[1] * f; v3_2 = a3[2] * f; v3_3 = a3[3] * f; }
            float v4_0 = 0f, v4_1 = 0f, v4_2 = 0f, v4_3 = 0f; if (j0 != first) { float f = sh[2624 + n4]; v4_0 = a4[0] * f; v4_1 = a4[1] * f; v4_2 = a4[2] * f; v4_3 = a4[3] * f; }
            float v5_0 = 0f, v5_1 = 0f, v5_2 = 0f, v5_3 = 0f; if (j0 != first) { float f = sh[2624 + n5]; v5_0 = a5[0] * f; v5_1 = a5[1] * f; v5_2 = a5[2] * f; v5_3 = a5[3] * f; }
            float v6_0 = 0f, v6_1 = 0f, v6_2 = 0f, v6_3 = 0f; if (j0 != first) { float f = sh[2624 + n6]; v6_0 = a6[0] * f; v6_1 = a6[1] * f; v6_2 = a6[2] * f; v6_3 = a6[3] * f; }
            float v7_0 = 0f, v7_1 = 0f, v7_2 = 0f, v7_3 = 0f; if (j0 != first) { float f = sh[2624 + n7]; v7_0 = a7[0] * f; v7_1 = a7[1] * f; v7_2 = a7[2] * f; v7_3 = a7[3] * f; }
            int end = IntrinsicMath.Min(Keys, last + 1 - j0), va = (j0 * kvH + hk) * 32 + at;
            for (int j = 0; j < end; j++, va += row)
            {
                var vv = values.SubView(va, 2);
                uint w0 = vv[0]; float c0 = T.Low(w0), c1 = T.High(w0); uint w1 = vv[1]; float c2 = T.Low(w1), c3 = T.High(w1);
                { float w = sh[n0 * Keys + j] * up; v0_0 = float.MultiplyAddEstimate(w, c0, v0_0); v0_1 = float.MultiplyAddEstimate(w, c1, v0_1); v0_2 = float.MultiplyAddEstimate(w, c2, v0_2); v0_3 = float.MultiplyAddEstimate(w, c3, v0_3); }
                { float w = sh[n1 * Keys + j] * up; v1_0 = float.MultiplyAddEstimate(w, c0, v1_0); v1_1 = float.MultiplyAddEstimate(w, c1, v1_1); v1_2 = float.MultiplyAddEstimate(w, c2, v1_2); v1_3 = float.MultiplyAddEstimate(w, c3, v1_3); }
                { float w = sh[n2 * Keys + j] * up; v2_0 = float.MultiplyAddEstimate(w, c0, v2_0); v2_1 = float.MultiplyAddEstimate(w, c1, v2_1); v2_2 = float.MultiplyAddEstimate(w, c2, v2_2); v2_3 = float.MultiplyAddEstimate(w, c3, v2_3); }
                { float w = sh[n3 * Keys + j] * up; v3_0 = float.MultiplyAddEstimate(w, c0, v3_0); v3_1 = float.MultiplyAddEstimate(w, c1, v3_1); v3_2 = float.MultiplyAddEstimate(w, c2, v3_2); v3_3 = float.MultiplyAddEstimate(w, c3, v3_3); }
                { float w = sh[n4 * Keys + j] * up; v4_0 = float.MultiplyAddEstimate(w, c0, v4_0); v4_1 = float.MultiplyAddEstimate(w, c1, v4_1); v4_2 = float.MultiplyAddEstimate(w, c2, v4_2); v4_3 = float.MultiplyAddEstimate(w, c3, v4_3); }
                { float w = sh[n5 * Keys + j] * up; v5_0 = float.MultiplyAddEstimate(w, c0, v5_0); v5_1 = float.MultiplyAddEstimate(w, c1, v5_1); v5_2 = float.MultiplyAddEstimate(w, c2, v5_2); v5_3 = float.MultiplyAddEstimate(w, c3, v5_3); }
                { float w = sh[n6 * Keys + j] * up; v6_0 = float.MultiplyAddEstimate(w, c0, v6_0); v6_1 = float.MultiplyAddEstimate(w, c1, v6_1); v6_2 = float.MultiplyAddEstimate(w, c2, v6_2); v6_3 = float.MultiplyAddEstimate(w, c3, v6_3); }
                { float w = sh[n7 * Keys + j] * up; v7_0 = float.MultiplyAddEstimate(w, c0, v7_0); v7_1 = float.MultiplyAddEstimate(w, c1, v7_1); v7_2 = float.MultiplyAddEstimate(w, c2, v7_2); v7_3 = float.MultiplyAddEstimate(w, c3, v7_3); }
            }
            Group.Barrier();     // the sums of weights are written, the weights read
            if (or0 < rows) { float f = sh[2688 + n0]; a0[0] = v0_0 * f; a0[1] = v0_1 * f; a0[2] = v0_2 * f; a0[3] = v0_3 * f; }
            if (or1 < rows) { float f = sh[2688 + n1]; a1[0] = v1_0 * f; a1[1] = v1_1 * f; a1[2] = v1_2 * f; a1[3] = v1_3 * f; }
            if (or2 < rows) { float f = sh[2688 + n2]; a2[0] = v2_0 * f; a2[1] = v2_1 * f; a2[2] = v2_2 * f; a2[3] = v2_3 * f; }
            if (or3 < rows) { float f = sh[2688 + n3]; a3[0] = v3_0 * f; a3[1] = v3_1 * f; a3[2] = v3_2 * f; a3[3] = v3_3 * f; }
            if (or4 < rows) { float f = sh[2688 + n4]; a4[0] = v4_0 * f; a4[1] = v4_1 * f; a4[2] = v4_2 * f; a4[3] = v4_3 * f; }
            if (or5 < rows) { float f = sh[2688 + n5]; a5[0] = v5_0 * f; a5[1] = v5_1 * f; a5[2] = v5_2 * f; a5[3] = v5_3 * f; }
            if (or6 < rows) { float f = sh[2688 + n6]; a6[0] = v6_0 * f; a6[1] = v6_1 * f; a6[2] = v6_2 * f; a6[3] = v6_3 * f; }
            if (or7 < rows) { float f = sh[2688 + n7]; a7[0] = v7_0 * f; a7[1] = v7_1 * f; a7[2] = v7_2 * f; a7[3] = v7_3 * f; }
        }
    }

    /// <summary>Heads of 128 values.</summary>
    public static void D128<T>(FV q, ArrayView<uint> keys, ArrayView<uint> values, FV att, int R, int H, int kvH, int p, int window, float scale) where T : struct, IPair
    {
        int t = Group.IdxX, G = H / kvH, rowsPer = Queries / G, hk = Grid.IdxX % kvH, r0 = Grid.IdxX / kvH * rowsPer, rows = IntrinsicMath.Min(rowsPer, R - r0), last = p + r0 + rows - 1, first = IntrinsicMath.Max(0, p + r0 - window + 1);
        int vb = t / 8 * 4, kb = t % 8 * 8, ob = t / 16 * 8, at = t % 16 * 4, row = kvH * 64; float up = T.Up();
        var sh = SharedMemory.Allocate<float>(2720); if (t < 32) { sh[2560 + t] = Nothing; sh[2592 + t] = 0f; }
        int qr0 = (vb + 0) / G, q0 = (IntrinsicMath.Min(r0 + qr0, R - 1) * H + hk * G + (vb + 0) % G) * 128, to0 = qr0 < rows ? p + r0 + qr0 : -1, from0 = to0 - window; var qv0 = q.SubView(q0, 128);
        int qr1 = (vb + 1) / G, q1 = (IntrinsicMath.Min(r0 + qr1, R - 1) * H + hk * G + (vb + 1) % G) * 128, to1 = qr1 < rows ? p + r0 + qr1 : -1, from1 = to1 - window; var qv1 = q.SubView(q1, 128);
        int qr2 = (vb + 2) / G, q2 = (IntrinsicMath.Min(r0 + qr2, R - 1) * H + hk * G + (vb + 2) % G) * 128, to2 = qr2 < rows ? p + r0 + qr2 : -1, from2 = to2 - window; var qv2 = q.SubView(q2, 128);
        int qr3 = (vb + 3) / G, q3 = (IntrinsicMath.Min(r0 + qr3, R - 1) * H + hk * G + (vb + 3) % G) * 128, to3 = qr3 < rows ? p + r0 + qr3 : -1, from3 = to3 - window; var qv3 = q.SubView(q3, 128);
        int n0 = ob + 0, or0 = n0 / G, o0 = (IntrinsicMath.Min(r0 + or0, R - 1) * H + hk * G + n0 % G) * 128 + at * 2; var a0 = att.SubView(o0, 8);
        int n1 = ob + 1, or1 = n1 / G, o1 = (IntrinsicMath.Min(r0 + or1, R - 1) * H + hk * G + n1 % G) * 128 + at * 2; var a1 = att.SubView(o1, 8);
        int n2 = ob + 2, or2 = n2 / G, o2 = (IntrinsicMath.Min(r0 + or2, R - 1) * H + hk * G + n2 % G) * 128 + at * 2; var a2 = att.SubView(o2, 8);
        int n3 = ob + 3, or3 = n3 / G, o3 = (IntrinsicMath.Min(r0 + or3, R - 1) * H + hk * G + n3 % G) * 128 + at * 2; var a3 = att.SubView(o3, 8);
        int n4 = ob + 4, or4 = n4 / G, o4 = (IntrinsicMath.Min(r0 + or4, R - 1) * H + hk * G + n4 % G) * 128 + at * 2; var a4 = att.SubView(o4, 8);
        int n5 = ob + 5, or5 = n5 / G, o5 = (IntrinsicMath.Min(r0 + or5, R - 1) * H + hk * G + n5 % G) * 128 + at * 2; var a5 = att.SubView(o5, 8);
        int n6 = ob + 6, or6 = n6 / G, o6 = (IntrinsicMath.Min(r0 + or6, R - 1) * H + hk * G + n6 % G) * 128 + at * 2; var a6 = att.SubView(o6, 8);
        int n7 = ob + 7, or7 = n7 / G, o7 = (IntrinsicMath.Min(r0 + or7, R - 1) * H + hk * G + n7 % G) * 128 + at * 2; var a7 = att.SubView(o7, 8);
        for (int j0 = first; j0 <= last; j0 += Keys)
        {
            float s00 = 0f, s01 = 0f, s02 = 0f, s03 = 0f, s04 = 0f, s05 = 0f, s06 = 0f, s07 = 0f;
            float s10 = 0f, s11 = 0f, s12 = 0f, s13 = 0f, s14 = 0f, s15 = 0f, s16 = 0f, s17 = 0f;
            float s20 = 0f, s21 = 0f, s22 = 0f, s23 = 0f, s24 = 0f, s25 = 0f, s26 = 0f, s27 = 0f;
            float s30 = 0f, s31 = 0f, s32 = 0f, s33 = 0f, s34 = 0f, s35 = 0f, s36 = 0f, s37 = 0f;
            int k0 = (IntrinsicMath.Min(j0 + kb + 0, last) * kvH + hk) * 64, k1 = (IntrinsicMath.Min(j0 + kb + 1, last) * kvH + hk) * 64, k2 = (IntrinsicMath.Min(j0 + kb + 2, last) * kvH + hk) * 64, k3 = (IntrinsicMath.Min(j0 + kb + 3, last) * kvH + hk) * 64, k4 = (IntrinsicMath.Min(j0 + kb + 4, last) * kvH + hk) * 64, k5 = (IntrinsicMath.Min(j0 + kb + 5, last) * kvH + hk) * 64, k6 = (IntrinsicMath.Min(j0 + kb + 6, last) * kvH + hk) * 64, k7 = (IntrinsicMath.Min(j0 + kb + 7, last) * kvH + hk) * 64;
            var kv0 = keys.SubView(k0, 64); var kv1 = keys.SubView(k1, 64); var kv2 = keys.SubView(k2, 64); var kv3 = keys.SubView(k3, 64); var kv4 = keys.SubView(k4, 64); var kv5 = keys.SubView(k5, 64); var kv6 = keys.SubView(k6, 64); var kv7 = keys.SubView(k7, 64);
            for (int d = 0; d < 64; d += 2)
            {
                {
                    float x0 = qv0[2 * d + 0] * up, y0 = qv0[2 * d + 1] * up, x1 = qv1[2 * d + 0] * up, y1 = qv1[2 * d + 1] * up, x2 = qv2[2 * d + 0] * up, y2 = qv2[2 * d + 1] * up, x3 = qv3[2 * d + 0] * up, y3 = qv3[2 * d + 1] * up;
                    uint w0 = kv0[d + 0]; float g0 = T.Low(w0), b0 = T.High(w0);
                    s00 = float.MultiplyAddEstimate(y0, b0, float.MultiplyAddEstimate(x0, g0, s00)); s10 = float.MultiplyAddEstimate(y1, b0, float.MultiplyAddEstimate(x1, g0, s10)); s20 = float.MultiplyAddEstimate(y2, b0, float.MultiplyAddEstimate(x2, g0, s20)); s30 = float.MultiplyAddEstimate(y3, b0, float.MultiplyAddEstimate(x3, g0, s30));
                    uint w1 = kv1[d + 0]; float g1 = T.Low(w1), b1 = T.High(w1);
                    s01 = float.MultiplyAddEstimate(y0, b1, float.MultiplyAddEstimate(x0, g1, s01)); s11 = float.MultiplyAddEstimate(y1, b1, float.MultiplyAddEstimate(x1, g1, s11)); s21 = float.MultiplyAddEstimate(y2, b1, float.MultiplyAddEstimate(x2, g1, s21)); s31 = float.MultiplyAddEstimate(y3, b1, float.MultiplyAddEstimate(x3, g1, s31));
                    uint w2 = kv2[d + 0]; float g2 = T.Low(w2), b2 = T.High(w2);
                    s02 = float.MultiplyAddEstimate(y0, b2, float.MultiplyAddEstimate(x0, g2, s02)); s12 = float.MultiplyAddEstimate(y1, b2, float.MultiplyAddEstimate(x1, g2, s12)); s22 = float.MultiplyAddEstimate(y2, b2, float.MultiplyAddEstimate(x2, g2, s22)); s32 = float.MultiplyAddEstimate(y3, b2, float.MultiplyAddEstimate(x3, g2, s32));
                    uint w3 = kv3[d + 0]; float g3 = T.Low(w3), b3 = T.High(w3);
                    s03 = float.MultiplyAddEstimate(y0, b3, float.MultiplyAddEstimate(x0, g3, s03)); s13 = float.MultiplyAddEstimate(y1, b3, float.MultiplyAddEstimate(x1, g3, s13)); s23 = float.MultiplyAddEstimate(y2, b3, float.MultiplyAddEstimate(x2, g3, s23)); s33 = float.MultiplyAddEstimate(y3, b3, float.MultiplyAddEstimate(x3, g3, s33));
                    uint w4 = kv4[d + 0]; float g4 = T.Low(w4), b4 = T.High(w4);
                    s04 = float.MultiplyAddEstimate(y0, b4, float.MultiplyAddEstimate(x0, g4, s04)); s14 = float.MultiplyAddEstimate(y1, b4, float.MultiplyAddEstimate(x1, g4, s14)); s24 = float.MultiplyAddEstimate(y2, b4, float.MultiplyAddEstimate(x2, g4, s24)); s34 = float.MultiplyAddEstimate(y3, b4, float.MultiplyAddEstimate(x3, g4, s34));
                    uint w5 = kv5[d + 0]; float g5 = T.Low(w5), b5 = T.High(w5);
                    s05 = float.MultiplyAddEstimate(y0, b5, float.MultiplyAddEstimate(x0, g5, s05)); s15 = float.MultiplyAddEstimate(y1, b5, float.MultiplyAddEstimate(x1, g5, s15)); s25 = float.MultiplyAddEstimate(y2, b5, float.MultiplyAddEstimate(x2, g5, s25)); s35 = float.MultiplyAddEstimate(y3, b5, float.MultiplyAddEstimate(x3, g5, s35));
                    uint w6 = kv6[d + 0]; float g6 = T.Low(w6), b6 = T.High(w6);
                    s06 = float.MultiplyAddEstimate(y0, b6, float.MultiplyAddEstimate(x0, g6, s06)); s16 = float.MultiplyAddEstimate(y1, b6, float.MultiplyAddEstimate(x1, g6, s16)); s26 = float.MultiplyAddEstimate(y2, b6, float.MultiplyAddEstimate(x2, g6, s26)); s36 = float.MultiplyAddEstimate(y3, b6, float.MultiplyAddEstimate(x3, g6, s36));
                    uint w7 = kv7[d + 0]; float g7 = T.Low(w7), b7 = T.High(w7);
                    s07 = float.MultiplyAddEstimate(y0, b7, float.MultiplyAddEstimate(x0, g7, s07)); s17 = float.MultiplyAddEstimate(y1, b7, float.MultiplyAddEstimate(x1, g7, s17)); s27 = float.MultiplyAddEstimate(y2, b7, float.MultiplyAddEstimate(x2, g7, s27)); s37 = float.MultiplyAddEstimate(y3, b7, float.MultiplyAddEstimate(x3, g7, s37));
                }
                {
                    float x0 = qv0[2 * d + 2] * up, y0 = qv0[2 * d + 3] * up, x1 = qv1[2 * d + 2] * up, y1 = qv1[2 * d + 3] * up, x2 = qv2[2 * d + 2] * up, y2 = qv2[2 * d + 3] * up, x3 = qv3[2 * d + 2] * up, y3 = qv3[2 * d + 3] * up;
                    uint w0 = kv0[d + 1]; float g0 = T.Low(w0), b0 = T.High(w0);
                    s00 = float.MultiplyAddEstimate(y0, b0, float.MultiplyAddEstimate(x0, g0, s00)); s10 = float.MultiplyAddEstimate(y1, b0, float.MultiplyAddEstimate(x1, g0, s10)); s20 = float.MultiplyAddEstimate(y2, b0, float.MultiplyAddEstimate(x2, g0, s20)); s30 = float.MultiplyAddEstimate(y3, b0, float.MultiplyAddEstimate(x3, g0, s30));
                    uint w1 = kv1[d + 1]; float g1 = T.Low(w1), b1 = T.High(w1);
                    s01 = float.MultiplyAddEstimate(y0, b1, float.MultiplyAddEstimate(x0, g1, s01)); s11 = float.MultiplyAddEstimate(y1, b1, float.MultiplyAddEstimate(x1, g1, s11)); s21 = float.MultiplyAddEstimate(y2, b1, float.MultiplyAddEstimate(x2, g1, s21)); s31 = float.MultiplyAddEstimate(y3, b1, float.MultiplyAddEstimate(x3, g1, s31));
                    uint w2 = kv2[d + 1]; float g2 = T.Low(w2), b2 = T.High(w2);
                    s02 = float.MultiplyAddEstimate(y0, b2, float.MultiplyAddEstimate(x0, g2, s02)); s12 = float.MultiplyAddEstimate(y1, b2, float.MultiplyAddEstimate(x1, g2, s12)); s22 = float.MultiplyAddEstimate(y2, b2, float.MultiplyAddEstimate(x2, g2, s22)); s32 = float.MultiplyAddEstimate(y3, b2, float.MultiplyAddEstimate(x3, g2, s32));
                    uint w3 = kv3[d + 1]; float g3 = T.Low(w3), b3 = T.High(w3);
                    s03 = float.MultiplyAddEstimate(y0, b3, float.MultiplyAddEstimate(x0, g3, s03)); s13 = float.MultiplyAddEstimate(y1, b3, float.MultiplyAddEstimate(x1, g3, s13)); s23 = float.MultiplyAddEstimate(y2, b3, float.MultiplyAddEstimate(x2, g3, s23)); s33 = float.MultiplyAddEstimate(y3, b3, float.MultiplyAddEstimate(x3, g3, s33));
                    uint w4 = kv4[d + 1]; float g4 = T.Low(w4), b4 = T.High(w4);
                    s04 = float.MultiplyAddEstimate(y0, b4, float.MultiplyAddEstimate(x0, g4, s04)); s14 = float.MultiplyAddEstimate(y1, b4, float.MultiplyAddEstimate(x1, g4, s14)); s24 = float.MultiplyAddEstimate(y2, b4, float.MultiplyAddEstimate(x2, g4, s24)); s34 = float.MultiplyAddEstimate(y3, b4, float.MultiplyAddEstimate(x3, g4, s34));
                    uint w5 = kv5[d + 1]; float g5 = T.Low(w5), b5 = T.High(w5);
                    s05 = float.MultiplyAddEstimate(y0, b5, float.MultiplyAddEstimate(x0, g5, s05)); s15 = float.MultiplyAddEstimate(y1, b5, float.MultiplyAddEstimate(x1, g5, s15)); s25 = float.MultiplyAddEstimate(y2, b5, float.MultiplyAddEstimate(x2, g5, s25)); s35 = float.MultiplyAddEstimate(y3, b5, float.MultiplyAddEstimate(x3, g5, s35));
                    uint w6 = kv6[d + 1]; float g6 = T.Low(w6), b6 = T.High(w6);
                    s06 = float.MultiplyAddEstimate(y0, b6, float.MultiplyAddEstimate(x0, g6, s06)); s16 = float.MultiplyAddEstimate(y1, b6, float.MultiplyAddEstimate(x1, g6, s16)); s26 = float.MultiplyAddEstimate(y2, b6, float.MultiplyAddEstimate(x2, g6, s26)); s36 = float.MultiplyAddEstimate(y3, b6, float.MultiplyAddEstimate(x3, g6, s36));
                    uint w7 = kv7[d + 1]; float g7 = T.Low(w7), b7 = T.High(w7);
                    s07 = float.MultiplyAddEstimate(y0, b7, float.MultiplyAddEstimate(x0, g7, s07)); s17 = float.MultiplyAddEstimate(y1, b7, float.MultiplyAddEstimate(x1, g7, s17)); s27 = float.MultiplyAddEstimate(y2, b7, float.MultiplyAddEstimate(x2, g7, s27)); s37 = float.MultiplyAddEstimate(y3, b7, float.MultiplyAddEstimate(x3, g7, s37));
                }
            }
            s00 = Seen(j0 + kb + 0, from0, to0) ? s00 * scale : Nothing; s01 = Seen(j0 + kb + 1, from0, to0) ? s01 * scale : Nothing; s02 = Seen(j0 + kb + 2, from0, to0) ? s02 * scale : Nothing; s03 = Seen(j0 + kb + 3, from0, to0) ? s03 * scale : Nothing; s04 = Seen(j0 + kb + 4, from0, to0) ? s04 * scale : Nothing; s05 = Seen(j0 + kb + 5, from0, to0) ? s05 * scale : Nothing; s06 = Seen(j0 + kb + 6, from0, to0) ? s06 * scale : Nothing; s07 = Seen(j0 + kb + 7, from0, to0) ? s07 * scale : Nothing;
            sh[2048 + (vb + 0) * 8 + t % 8] = Most(Most(s00, s01, s02, s03), Most(s04, s05, s06, s07));
            s10 = Seen(j0 + kb + 0, from1, to1) ? s10 * scale : Nothing; s11 = Seen(j0 + kb + 1, from1, to1) ? s11 * scale : Nothing; s12 = Seen(j0 + kb + 2, from1, to1) ? s12 * scale : Nothing; s13 = Seen(j0 + kb + 3, from1, to1) ? s13 * scale : Nothing; s14 = Seen(j0 + kb + 4, from1, to1) ? s14 * scale : Nothing; s15 = Seen(j0 + kb + 5, from1, to1) ? s15 * scale : Nothing; s16 = Seen(j0 + kb + 6, from1, to1) ? s16 * scale : Nothing; s17 = Seen(j0 + kb + 7, from1, to1) ? s17 * scale : Nothing;
            sh[2048 + (vb + 1) * 8 + t % 8] = Most(Most(s10, s11, s12, s13), Most(s14, s15, s16, s17));
            s20 = Seen(j0 + kb + 0, from2, to2) ? s20 * scale : Nothing; s21 = Seen(j0 + kb + 1, from2, to2) ? s21 * scale : Nothing; s22 = Seen(j0 + kb + 2, from2, to2) ? s22 * scale : Nothing; s23 = Seen(j0 + kb + 3, from2, to2) ? s23 * scale : Nothing; s24 = Seen(j0 + kb + 4, from2, to2) ? s24 * scale : Nothing; s25 = Seen(j0 + kb + 5, from2, to2) ? s25 * scale : Nothing; s26 = Seen(j0 + kb + 6, from2, to2) ? s26 * scale : Nothing; s27 = Seen(j0 + kb + 7, from2, to2) ? s27 * scale : Nothing;
            sh[2048 + (vb + 2) * 8 + t % 8] = Most(Most(s20, s21, s22, s23), Most(s24, s25, s26, s27));
            s30 = Seen(j0 + kb + 0, from3, to3) ? s30 * scale : Nothing; s31 = Seen(j0 + kb + 1, from3, to3) ? s31 * scale : Nothing; s32 = Seen(j0 + kb + 2, from3, to3) ? s32 * scale : Nothing; s33 = Seen(j0 + kb + 3, from3, to3) ? s33 * scale : Nothing; s34 = Seen(j0 + kb + 4, from3, to3) ? s34 * scale : Nothing; s35 = Seen(j0 + kb + 5, from3, to3) ? s35 * scale : Nothing; s36 = Seen(j0 + kb + 6, from3, to3) ? s36 * scale : Nothing; s37 = Seen(j0 + kb + 7, from3, to3) ? s37 * scale : Nothing;
            sh[2048 + (vb + 3) * 8 + t % 8] = Most(Most(s30, s31, s32, s33), Most(s34, s35, s36, s37));
            Group.Barrier();
            {
                float most = Nothing; for (int i = 0; i < 8; i++) most = MathF.Max(most, sh[2048 + (vb + 0) * 8 + i]);
                float old = sh[2560 + vb + 0], now = MathF.Max(old, most); int w = (vb + 0) * Keys + kb;
                float e0 = Weight(s00, now), e1 = Weight(s01, now), e2 = Weight(s02, now), e3 = Weight(s03, now), e4 = Weight(s04, now), e5 = Weight(s05, now), e6 = Weight(s06, now), e7 = Weight(s07, now);
                sh[w + 0] = e0; sh[w + 1] = e1; sh[w + 2] = e2; sh[w + 3] = e3; sh[w + 4] = e4; sh[w + 5] = e5; sh[w + 6] = e6; sh[w + 7] = e7;
                sh[2304 + (vb + 0) * 8 + t % 8] = e0 + e1 + e2 + e3 + e4 + e5 + e6 + e7; if (kb == 0) { sh[2624 + vb + 0] = Weight(old, now); sh[2656 + vb + 0] = now; }
            }
            {
                float most = Nothing; for (int i = 0; i < 8; i++) most = MathF.Max(most, sh[2048 + (vb + 1) * 8 + i]);
                float old = sh[2560 + vb + 1], now = MathF.Max(old, most); int w = (vb + 1) * Keys + kb;
                float e0 = Weight(s10, now), e1 = Weight(s11, now), e2 = Weight(s12, now), e3 = Weight(s13, now), e4 = Weight(s14, now), e5 = Weight(s15, now), e6 = Weight(s16, now), e7 = Weight(s17, now);
                sh[w + 0] = e0; sh[w + 1] = e1; sh[w + 2] = e2; sh[w + 3] = e3; sh[w + 4] = e4; sh[w + 5] = e5; sh[w + 6] = e6; sh[w + 7] = e7;
                sh[2304 + (vb + 1) * 8 + t % 8] = e0 + e1 + e2 + e3 + e4 + e5 + e6 + e7; if (kb == 0) { sh[2624 + vb + 1] = Weight(old, now); sh[2656 + vb + 1] = now; }
            }
            {
                float most = Nothing; for (int i = 0; i < 8; i++) most = MathF.Max(most, sh[2048 + (vb + 2) * 8 + i]);
                float old = sh[2560 + vb + 2], now = MathF.Max(old, most); int w = (vb + 2) * Keys + kb;
                float e0 = Weight(s20, now), e1 = Weight(s21, now), e2 = Weight(s22, now), e3 = Weight(s23, now), e4 = Weight(s24, now), e5 = Weight(s25, now), e6 = Weight(s26, now), e7 = Weight(s27, now);
                sh[w + 0] = e0; sh[w + 1] = e1; sh[w + 2] = e2; sh[w + 3] = e3; sh[w + 4] = e4; sh[w + 5] = e5; sh[w + 6] = e6; sh[w + 7] = e7;
                sh[2304 + (vb + 2) * 8 + t % 8] = e0 + e1 + e2 + e3 + e4 + e5 + e6 + e7; if (kb == 0) { sh[2624 + vb + 2] = Weight(old, now); sh[2656 + vb + 2] = now; }
            }
            {
                float most = Nothing; for (int i = 0; i < 8; i++) most = MathF.Max(most, sh[2048 + (vb + 3) * 8 + i]);
                float old = sh[2560 + vb + 3], now = MathF.Max(old, most); int w = (vb + 3) * Keys + kb;
                float e0 = Weight(s30, now), e1 = Weight(s31, now), e2 = Weight(s32, now), e3 = Weight(s33, now), e4 = Weight(s34, now), e5 = Weight(s35, now), e6 = Weight(s36, now), e7 = Weight(s37, now);
                sh[w + 0] = e0; sh[w + 1] = e1; sh[w + 2] = e2; sh[w + 3] = e3; sh[w + 4] = e4; sh[w + 5] = e5; sh[w + 6] = e6; sh[w + 7] = e7;
                sh[2304 + (vb + 3) * 8 + t % 8] = e0 + e1 + e2 + e3 + e4 + e5 + e6 + e7; if (kb == 0) { sh[2624 + vb + 3] = Weight(old, now); sh[2656 + vb + 3] = now; }
            }
            Group.Barrier();
            if (t < 32) { float sum = 0f; for (int i = 0; i < 8; i++) sum += sh[2304 + t * 8 + i]; sum += sh[2592 + t] * sh[2624 + t]; sh[2592 + t] = sum; sh[2688 + t] = j0 + Keys > last ? 1f / sum : 1f; sh[2560 + t] = sh[2656 + t]; }
            float v0_0 = 0f, v0_1 = 0f, v0_2 = 0f, v0_3 = 0f, v0_4 = 0f, v0_5 = 0f, v0_6 = 0f, v0_7 = 0f; if (j0 != first) { float f = sh[2624 + n0]; v0_0 = a0[0] * f; v0_1 = a0[1] * f; v0_2 = a0[2] * f; v0_3 = a0[3] * f; v0_4 = a0[4] * f; v0_5 = a0[5] * f; v0_6 = a0[6] * f; v0_7 = a0[7] * f; }
            float v1_0 = 0f, v1_1 = 0f, v1_2 = 0f, v1_3 = 0f, v1_4 = 0f, v1_5 = 0f, v1_6 = 0f, v1_7 = 0f; if (j0 != first) { float f = sh[2624 + n1]; v1_0 = a1[0] * f; v1_1 = a1[1] * f; v1_2 = a1[2] * f; v1_3 = a1[3] * f; v1_4 = a1[4] * f; v1_5 = a1[5] * f; v1_6 = a1[6] * f; v1_7 = a1[7] * f; }
            float v2_0 = 0f, v2_1 = 0f, v2_2 = 0f, v2_3 = 0f, v2_4 = 0f, v2_5 = 0f, v2_6 = 0f, v2_7 = 0f; if (j0 != first) { float f = sh[2624 + n2]; v2_0 = a2[0] * f; v2_1 = a2[1] * f; v2_2 = a2[2] * f; v2_3 = a2[3] * f; v2_4 = a2[4] * f; v2_5 = a2[5] * f; v2_6 = a2[6] * f; v2_7 = a2[7] * f; }
            float v3_0 = 0f, v3_1 = 0f, v3_2 = 0f, v3_3 = 0f, v3_4 = 0f, v3_5 = 0f, v3_6 = 0f, v3_7 = 0f; if (j0 != first) { float f = sh[2624 + n3]; v3_0 = a3[0] * f; v3_1 = a3[1] * f; v3_2 = a3[2] * f; v3_3 = a3[3] * f; v3_4 = a3[4] * f; v3_5 = a3[5] * f; v3_6 = a3[6] * f; v3_7 = a3[7] * f; }
            float v4_0 = 0f, v4_1 = 0f, v4_2 = 0f, v4_3 = 0f, v4_4 = 0f, v4_5 = 0f, v4_6 = 0f, v4_7 = 0f; if (j0 != first) { float f = sh[2624 + n4]; v4_0 = a4[0] * f; v4_1 = a4[1] * f; v4_2 = a4[2] * f; v4_3 = a4[3] * f; v4_4 = a4[4] * f; v4_5 = a4[5] * f; v4_6 = a4[6] * f; v4_7 = a4[7] * f; }
            float v5_0 = 0f, v5_1 = 0f, v5_2 = 0f, v5_3 = 0f, v5_4 = 0f, v5_5 = 0f, v5_6 = 0f, v5_7 = 0f; if (j0 != first) { float f = sh[2624 + n5]; v5_0 = a5[0] * f; v5_1 = a5[1] * f; v5_2 = a5[2] * f; v5_3 = a5[3] * f; v5_4 = a5[4] * f; v5_5 = a5[5] * f; v5_6 = a5[6] * f; v5_7 = a5[7] * f; }
            float v6_0 = 0f, v6_1 = 0f, v6_2 = 0f, v6_3 = 0f, v6_4 = 0f, v6_5 = 0f, v6_6 = 0f, v6_7 = 0f; if (j0 != first) { float f = sh[2624 + n6]; v6_0 = a6[0] * f; v6_1 = a6[1] * f; v6_2 = a6[2] * f; v6_3 = a6[3] * f; v6_4 = a6[4] * f; v6_5 = a6[5] * f; v6_6 = a6[6] * f; v6_7 = a6[7] * f; }
            float v7_0 = 0f, v7_1 = 0f, v7_2 = 0f, v7_3 = 0f, v7_4 = 0f, v7_5 = 0f, v7_6 = 0f, v7_7 = 0f; if (j0 != first) { float f = sh[2624 + n7]; v7_0 = a7[0] * f; v7_1 = a7[1] * f; v7_2 = a7[2] * f; v7_3 = a7[3] * f; v7_4 = a7[4] * f; v7_5 = a7[5] * f; v7_6 = a7[6] * f; v7_7 = a7[7] * f; }
            int end = IntrinsicMath.Min(Keys, last + 1 - j0), va = (j0 * kvH + hk) * 64 + at;
            for (int j = 0; j < end; j++, va += row)
            {
                var vv = values.SubView(va, 4);
                uint w0 = vv[0]; float c0 = T.Low(w0), c1 = T.High(w0); uint w1 = vv[1]; float c2 = T.Low(w1), c3 = T.High(w1); uint w2 = vv[2]; float c4 = T.Low(w2), c5 = T.High(w2); uint w3 = vv[3]; float c6 = T.Low(w3), c7 = T.High(w3);
                { float w = sh[n0 * Keys + j] * up; v0_0 = float.MultiplyAddEstimate(w, c0, v0_0); v0_1 = float.MultiplyAddEstimate(w, c1, v0_1); v0_2 = float.MultiplyAddEstimate(w, c2, v0_2); v0_3 = float.MultiplyAddEstimate(w, c3, v0_3); v0_4 = float.MultiplyAddEstimate(w, c4, v0_4); v0_5 = float.MultiplyAddEstimate(w, c5, v0_5); v0_6 = float.MultiplyAddEstimate(w, c6, v0_6); v0_7 = float.MultiplyAddEstimate(w, c7, v0_7); }
                { float w = sh[n1 * Keys + j] * up; v1_0 = float.MultiplyAddEstimate(w, c0, v1_0); v1_1 = float.MultiplyAddEstimate(w, c1, v1_1); v1_2 = float.MultiplyAddEstimate(w, c2, v1_2); v1_3 = float.MultiplyAddEstimate(w, c3, v1_3); v1_4 = float.MultiplyAddEstimate(w, c4, v1_4); v1_5 = float.MultiplyAddEstimate(w, c5, v1_5); v1_6 = float.MultiplyAddEstimate(w, c6, v1_6); v1_7 = float.MultiplyAddEstimate(w, c7, v1_7); }
                { float w = sh[n2 * Keys + j] * up; v2_0 = float.MultiplyAddEstimate(w, c0, v2_0); v2_1 = float.MultiplyAddEstimate(w, c1, v2_1); v2_2 = float.MultiplyAddEstimate(w, c2, v2_2); v2_3 = float.MultiplyAddEstimate(w, c3, v2_3); v2_4 = float.MultiplyAddEstimate(w, c4, v2_4); v2_5 = float.MultiplyAddEstimate(w, c5, v2_5); v2_6 = float.MultiplyAddEstimate(w, c6, v2_6); v2_7 = float.MultiplyAddEstimate(w, c7, v2_7); }
                { float w = sh[n3 * Keys + j] * up; v3_0 = float.MultiplyAddEstimate(w, c0, v3_0); v3_1 = float.MultiplyAddEstimate(w, c1, v3_1); v3_2 = float.MultiplyAddEstimate(w, c2, v3_2); v3_3 = float.MultiplyAddEstimate(w, c3, v3_3); v3_4 = float.MultiplyAddEstimate(w, c4, v3_4); v3_5 = float.MultiplyAddEstimate(w, c5, v3_5); v3_6 = float.MultiplyAddEstimate(w, c6, v3_6); v3_7 = float.MultiplyAddEstimate(w, c7, v3_7); }
                { float w = sh[n4 * Keys + j] * up; v4_0 = float.MultiplyAddEstimate(w, c0, v4_0); v4_1 = float.MultiplyAddEstimate(w, c1, v4_1); v4_2 = float.MultiplyAddEstimate(w, c2, v4_2); v4_3 = float.MultiplyAddEstimate(w, c3, v4_3); v4_4 = float.MultiplyAddEstimate(w, c4, v4_4); v4_5 = float.MultiplyAddEstimate(w, c5, v4_5); v4_6 = float.MultiplyAddEstimate(w, c6, v4_6); v4_7 = float.MultiplyAddEstimate(w, c7, v4_7); }
                { float w = sh[n5 * Keys + j] * up; v5_0 = float.MultiplyAddEstimate(w, c0, v5_0); v5_1 = float.MultiplyAddEstimate(w, c1, v5_1); v5_2 = float.MultiplyAddEstimate(w, c2, v5_2); v5_3 = float.MultiplyAddEstimate(w, c3, v5_3); v5_4 = float.MultiplyAddEstimate(w, c4, v5_4); v5_5 = float.MultiplyAddEstimate(w, c5, v5_5); v5_6 = float.MultiplyAddEstimate(w, c6, v5_6); v5_7 = float.MultiplyAddEstimate(w, c7, v5_7); }
                { float w = sh[n6 * Keys + j] * up; v6_0 = float.MultiplyAddEstimate(w, c0, v6_0); v6_1 = float.MultiplyAddEstimate(w, c1, v6_1); v6_2 = float.MultiplyAddEstimate(w, c2, v6_2); v6_3 = float.MultiplyAddEstimate(w, c3, v6_3); v6_4 = float.MultiplyAddEstimate(w, c4, v6_4); v6_5 = float.MultiplyAddEstimate(w, c5, v6_5); v6_6 = float.MultiplyAddEstimate(w, c6, v6_6); v6_7 = float.MultiplyAddEstimate(w, c7, v6_7); }
                { float w = sh[n7 * Keys + j] * up; v7_0 = float.MultiplyAddEstimate(w, c0, v7_0); v7_1 = float.MultiplyAddEstimate(w, c1, v7_1); v7_2 = float.MultiplyAddEstimate(w, c2, v7_2); v7_3 = float.MultiplyAddEstimate(w, c3, v7_3); v7_4 = float.MultiplyAddEstimate(w, c4, v7_4); v7_5 = float.MultiplyAddEstimate(w, c5, v7_5); v7_6 = float.MultiplyAddEstimate(w, c6, v7_6); v7_7 = float.MultiplyAddEstimate(w, c7, v7_7); }
            }
            Group.Barrier();     // the sums of weights are written, the weights read
            if (or0 < rows) { float f = sh[2688 + n0]; a0[0] = v0_0 * f; a0[1] = v0_1 * f; a0[2] = v0_2 * f; a0[3] = v0_3 * f; a0[4] = v0_4 * f; a0[5] = v0_5 * f; a0[6] = v0_6 * f; a0[7] = v0_7 * f; }
            if (or1 < rows) { float f = sh[2688 + n1]; a1[0] = v1_0 * f; a1[1] = v1_1 * f; a1[2] = v1_2 * f; a1[3] = v1_3 * f; a1[4] = v1_4 * f; a1[5] = v1_5 * f; a1[6] = v1_6 * f; a1[7] = v1_7 * f; }
            if (or2 < rows) { float f = sh[2688 + n2]; a2[0] = v2_0 * f; a2[1] = v2_1 * f; a2[2] = v2_2 * f; a2[3] = v2_3 * f; a2[4] = v2_4 * f; a2[5] = v2_5 * f; a2[6] = v2_6 * f; a2[7] = v2_7 * f; }
            if (or3 < rows) { float f = sh[2688 + n3]; a3[0] = v3_0 * f; a3[1] = v3_1 * f; a3[2] = v3_2 * f; a3[3] = v3_3 * f; a3[4] = v3_4 * f; a3[5] = v3_5 * f; a3[6] = v3_6 * f; a3[7] = v3_7 * f; }
            if (or4 < rows) { float f = sh[2688 + n4]; a4[0] = v4_0 * f; a4[1] = v4_1 * f; a4[2] = v4_2 * f; a4[3] = v4_3 * f; a4[4] = v4_4 * f; a4[5] = v4_5 * f; a4[6] = v4_6 * f; a4[7] = v4_7 * f; }
            if (or5 < rows) { float f = sh[2688 + n5]; a5[0] = v5_0 * f; a5[1] = v5_1 * f; a5[2] = v5_2 * f; a5[3] = v5_3 * f; a5[4] = v5_4 * f; a5[5] = v5_5 * f; a5[6] = v5_6 * f; a5[7] = v5_7 * f; }
            if (or6 < rows) { float f = sh[2688 + n6]; a6[0] = v6_0 * f; a6[1] = v6_1 * f; a6[2] = v6_2 * f; a6[3] = v6_3 * f; a6[4] = v6_4 * f; a6[5] = v6_5 * f; a6[6] = v6_6 * f; a6[7] = v6_7 * f; }
            if (or7 < rows) { float f = sh[2688 + n7]; a7[0] = v7_0 * f; a7[1] = v7_1 * f; a7[2] = v7_2 * f; a7[3] = v7_3 * f; a7[4] = v7_4 * f; a7[5] = v7_5 * f; a7[6] = v7_6 * f; a7[7] = v7_7 * f; }
        }
    }

    /// <summary>Heads of 256 values.</summary>
    public static void D256<T>(FV q, ArrayView<uint> keys, ArrayView<uint> values, FV att, int R, int H, int kvH, int p, int window, float scale) where T : struct, IPair
    {
        int t = Group.IdxX, G = H / kvH, rowsPer = Queries / G, hk = Grid.IdxX % kvH, r0 = Grid.IdxX / kvH * rowsPer, rows = IntrinsicMath.Min(rowsPer, R - r0), last = p + r0 + rows - 1, first = IntrinsicMath.Max(0, p + r0 - window + 1);
        int vb = t / 8 * 4, kb = t % 8 * 8, ob = t / 32 * 16, at = t % 32 * 4, row = kvH * 128; float up = T.Up();
        var sh = SharedMemory.Allocate<float>(2720); if (t < 32) { sh[2560 + t] = Nothing; sh[2592 + t] = 0f; }
        int qr0 = (vb + 0) / G, q0 = (IntrinsicMath.Min(r0 + qr0, R - 1) * H + hk * G + (vb + 0) % G) * 256, to0 = qr0 < rows ? p + r0 + qr0 : -1, from0 = to0 - window; var qv0 = q.SubView(q0, 256);
        int qr1 = (vb + 1) / G, q1 = (IntrinsicMath.Min(r0 + qr1, R - 1) * H + hk * G + (vb + 1) % G) * 256, to1 = qr1 < rows ? p + r0 + qr1 : -1, from1 = to1 - window; var qv1 = q.SubView(q1, 256);
        int qr2 = (vb + 2) / G, q2 = (IntrinsicMath.Min(r0 + qr2, R - 1) * H + hk * G + (vb + 2) % G) * 256, to2 = qr2 < rows ? p + r0 + qr2 : -1, from2 = to2 - window; var qv2 = q.SubView(q2, 256);
        int qr3 = (vb + 3) / G, q3 = (IntrinsicMath.Min(r0 + qr3, R - 1) * H + hk * G + (vb + 3) % G) * 256, to3 = qr3 < rows ? p + r0 + qr3 : -1, from3 = to3 - window; var qv3 = q.SubView(q3, 256);
        int n0 = ob + 0, or0 = n0 / G, o0 = (IntrinsicMath.Min(r0 + or0, R - 1) * H + hk * G + n0 % G) * 256 + at * 2; var a0 = att.SubView(o0, 8);
        int n1 = ob + 1, or1 = n1 / G, o1 = (IntrinsicMath.Min(r0 + or1, R - 1) * H + hk * G + n1 % G) * 256 + at * 2; var a1 = att.SubView(o1, 8);
        int n2 = ob + 2, or2 = n2 / G, o2 = (IntrinsicMath.Min(r0 + or2, R - 1) * H + hk * G + n2 % G) * 256 + at * 2; var a2 = att.SubView(o2, 8);
        int n3 = ob + 3, or3 = n3 / G, o3 = (IntrinsicMath.Min(r0 + or3, R - 1) * H + hk * G + n3 % G) * 256 + at * 2; var a3 = att.SubView(o3, 8);
        int n4 = ob + 4, or4 = n4 / G, o4 = (IntrinsicMath.Min(r0 + or4, R - 1) * H + hk * G + n4 % G) * 256 + at * 2; var a4 = att.SubView(o4, 8);
        int n5 = ob + 5, or5 = n5 / G, o5 = (IntrinsicMath.Min(r0 + or5, R - 1) * H + hk * G + n5 % G) * 256 + at * 2; var a5 = att.SubView(o5, 8);
        int n6 = ob + 6, or6 = n6 / G, o6 = (IntrinsicMath.Min(r0 + or6, R - 1) * H + hk * G + n6 % G) * 256 + at * 2; var a6 = att.SubView(o6, 8);
        int n7 = ob + 7, or7 = n7 / G, o7 = (IntrinsicMath.Min(r0 + or7, R - 1) * H + hk * G + n7 % G) * 256 + at * 2; var a7 = att.SubView(o7, 8);
        int n8 = ob + 8, or8 = n8 / G, o8 = (IntrinsicMath.Min(r0 + or8, R - 1) * H + hk * G + n8 % G) * 256 + at * 2; var a8 = att.SubView(o8, 8);
        int n9 = ob + 9, or9 = n9 / G, o9 = (IntrinsicMath.Min(r0 + or9, R - 1) * H + hk * G + n9 % G) * 256 + at * 2; var a9 = att.SubView(o9, 8);
        int n10 = ob + 10, or10 = n10 / G, o10 = (IntrinsicMath.Min(r0 + or10, R - 1) * H + hk * G + n10 % G) * 256 + at * 2; var a10 = att.SubView(o10, 8);
        int n11 = ob + 11, or11 = n11 / G, o11 = (IntrinsicMath.Min(r0 + or11, R - 1) * H + hk * G + n11 % G) * 256 + at * 2; var a11 = att.SubView(o11, 8);
        int n12 = ob + 12, or12 = n12 / G, o12 = (IntrinsicMath.Min(r0 + or12, R - 1) * H + hk * G + n12 % G) * 256 + at * 2; var a12 = att.SubView(o12, 8);
        int n13 = ob + 13, or13 = n13 / G, o13 = (IntrinsicMath.Min(r0 + or13, R - 1) * H + hk * G + n13 % G) * 256 + at * 2; var a13 = att.SubView(o13, 8);
        int n14 = ob + 14, or14 = n14 / G, o14 = (IntrinsicMath.Min(r0 + or14, R - 1) * H + hk * G + n14 % G) * 256 + at * 2; var a14 = att.SubView(o14, 8);
        int n15 = ob + 15, or15 = n15 / G, o15 = (IntrinsicMath.Min(r0 + or15, R - 1) * H + hk * G + n15 % G) * 256 + at * 2; var a15 = att.SubView(o15, 8);
        for (int j0 = first; j0 <= last; j0 += Keys)
        {
            float s00 = 0f, s01 = 0f, s02 = 0f, s03 = 0f, s04 = 0f, s05 = 0f, s06 = 0f, s07 = 0f;
            float s10 = 0f, s11 = 0f, s12 = 0f, s13 = 0f, s14 = 0f, s15 = 0f, s16 = 0f, s17 = 0f;
            float s20 = 0f, s21 = 0f, s22 = 0f, s23 = 0f, s24 = 0f, s25 = 0f, s26 = 0f, s27 = 0f;
            float s30 = 0f, s31 = 0f, s32 = 0f, s33 = 0f, s34 = 0f, s35 = 0f, s36 = 0f, s37 = 0f;
            int k0 = (IntrinsicMath.Min(j0 + kb + 0, last) * kvH + hk) * 128, k1 = (IntrinsicMath.Min(j0 + kb + 1, last) * kvH + hk) * 128, k2 = (IntrinsicMath.Min(j0 + kb + 2, last) * kvH + hk) * 128, k3 = (IntrinsicMath.Min(j0 + kb + 3, last) * kvH + hk) * 128, k4 = (IntrinsicMath.Min(j0 + kb + 4, last) * kvH + hk) * 128, k5 = (IntrinsicMath.Min(j0 + kb + 5, last) * kvH + hk) * 128, k6 = (IntrinsicMath.Min(j0 + kb + 6, last) * kvH + hk) * 128, k7 = (IntrinsicMath.Min(j0 + kb + 7, last) * kvH + hk) * 128;
            var kv0 = keys.SubView(k0, 128); var kv1 = keys.SubView(k1, 128); var kv2 = keys.SubView(k2, 128); var kv3 = keys.SubView(k3, 128); var kv4 = keys.SubView(k4, 128); var kv5 = keys.SubView(k5, 128); var kv6 = keys.SubView(k6, 128); var kv7 = keys.SubView(k7, 128);
            for (int d = 0; d < 128; d += 2)
            {
                {
                    float x0 = qv0[2 * d + 0] * up, y0 = qv0[2 * d + 1] * up, x1 = qv1[2 * d + 0] * up, y1 = qv1[2 * d + 1] * up, x2 = qv2[2 * d + 0] * up, y2 = qv2[2 * d + 1] * up, x3 = qv3[2 * d + 0] * up, y3 = qv3[2 * d + 1] * up;
                    uint w0 = kv0[d + 0]; float g0 = T.Low(w0), b0 = T.High(w0);
                    s00 = float.MultiplyAddEstimate(y0, b0, float.MultiplyAddEstimate(x0, g0, s00)); s10 = float.MultiplyAddEstimate(y1, b0, float.MultiplyAddEstimate(x1, g0, s10)); s20 = float.MultiplyAddEstimate(y2, b0, float.MultiplyAddEstimate(x2, g0, s20)); s30 = float.MultiplyAddEstimate(y3, b0, float.MultiplyAddEstimate(x3, g0, s30));
                    uint w1 = kv1[d + 0]; float g1 = T.Low(w1), b1 = T.High(w1);
                    s01 = float.MultiplyAddEstimate(y0, b1, float.MultiplyAddEstimate(x0, g1, s01)); s11 = float.MultiplyAddEstimate(y1, b1, float.MultiplyAddEstimate(x1, g1, s11)); s21 = float.MultiplyAddEstimate(y2, b1, float.MultiplyAddEstimate(x2, g1, s21)); s31 = float.MultiplyAddEstimate(y3, b1, float.MultiplyAddEstimate(x3, g1, s31));
                    uint w2 = kv2[d + 0]; float g2 = T.Low(w2), b2 = T.High(w2);
                    s02 = float.MultiplyAddEstimate(y0, b2, float.MultiplyAddEstimate(x0, g2, s02)); s12 = float.MultiplyAddEstimate(y1, b2, float.MultiplyAddEstimate(x1, g2, s12)); s22 = float.MultiplyAddEstimate(y2, b2, float.MultiplyAddEstimate(x2, g2, s22)); s32 = float.MultiplyAddEstimate(y3, b2, float.MultiplyAddEstimate(x3, g2, s32));
                    uint w3 = kv3[d + 0]; float g3 = T.Low(w3), b3 = T.High(w3);
                    s03 = float.MultiplyAddEstimate(y0, b3, float.MultiplyAddEstimate(x0, g3, s03)); s13 = float.MultiplyAddEstimate(y1, b3, float.MultiplyAddEstimate(x1, g3, s13)); s23 = float.MultiplyAddEstimate(y2, b3, float.MultiplyAddEstimate(x2, g3, s23)); s33 = float.MultiplyAddEstimate(y3, b3, float.MultiplyAddEstimate(x3, g3, s33));
                    uint w4 = kv4[d + 0]; float g4 = T.Low(w4), b4 = T.High(w4);
                    s04 = float.MultiplyAddEstimate(y0, b4, float.MultiplyAddEstimate(x0, g4, s04)); s14 = float.MultiplyAddEstimate(y1, b4, float.MultiplyAddEstimate(x1, g4, s14)); s24 = float.MultiplyAddEstimate(y2, b4, float.MultiplyAddEstimate(x2, g4, s24)); s34 = float.MultiplyAddEstimate(y3, b4, float.MultiplyAddEstimate(x3, g4, s34));
                    uint w5 = kv5[d + 0]; float g5 = T.Low(w5), b5 = T.High(w5);
                    s05 = float.MultiplyAddEstimate(y0, b5, float.MultiplyAddEstimate(x0, g5, s05)); s15 = float.MultiplyAddEstimate(y1, b5, float.MultiplyAddEstimate(x1, g5, s15)); s25 = float.MultiplyAddEstimate(y2, b5, float.MultiplyAddEstimate(x2, g5, s25)); s35 = float.MultiplyAddEstimate(y3, b5, float.MultiplyAddEstimate(x3, g5, s35));
                    uint w6 = kv6[d + 0]; float g6 = T.Low(w6), b6 = T.High(w6);
                    s06 = float.MultiplyAddEstimate(y0, b6, float.MultiplyAddEstimate(x0, g6, s06)); s16 = float.MultiplyAddEstimate(y1, b6, float.MultiplyAddEstimate(x1, g6, s16)); s26 = float.MultiplyAddEstimate(y2, b6, float.MultiplyAddEstimate(x2, g6, s26)); s36 = float.MultiplyAddEstimate(y3, b6, float.MultiplyAddEstimate(x3, g6, s36));
                    uint w7 = kv7[d + 0]; float g7 = T.Low(w7), b7 = T.High(w7);
                    s07 = float.MultiplyAddEstimate(y0, b7, float.MultiplyAddEstimate(x0, g7, s07)); s17 = float.MultiplyAddEstimate(y1, b7, float.MultiplyAddEstimate(x1, g7, s17)); s27 = float.MultiplyAddEstimate(y2, b7, float.MultiplyAddEstimate(x2, g7, s27)); s37 = float.MultiplyAddEstimate(y3, b7, float.MultiplyAddEstimate(x3, g7, s37));
                }
                {
                    float x0 = qv0[2 * d + 2] * up, y0 = qv0[2 * d + 3] * up, x1 = qv1[2 * d + 2] * up, y1 = qv1[2 * d + 3] * up, x2 = qv2[2 * d + 2] * up, y2 = qv2[2 * d + 3] * up, x3 = qv3[2 * d + 2] * up, y3 = qv3[2 * d + 3] * up;
                    uint w0 = kv0[d + 1]; float g0 = T.Low(w0), b0 = T.High(w0);
                    s00 = float.MultiplyAddEstimate(y0, b0, float.MultiplyAddEstimate(x0, g0, s00)); s10 = float.MultiplyAddEstimate(y1, b0, float.MultiplyAddEstimate(x1, g0, s10)); s20 = float.MultiplyAddEstimate(y2, b0, float.MultiplyAddEstimate(x2, g0, s20)); s30 = float.MultiplyAddEstimate(y3, b0, float.MultiplyAddEstimate(x3, g0, s30));
                    uint w1 = kv1[d + 1]; float g1 = T.Low(w1), b1 = T.High(w1);
                    s01 = float.MultiplyAddEstimate(y0, b1, float.MultiplyAddEstimate(x0, g1, s01)); s11 = float.MultiplyAddEstimate(y1, b1, float.MultiplyAddEstimate(x1, g1, s11)); s21 = float.MultiplyAddEstimate(y2, b1, float.MultiplyAddEstimate(x2, g1, s21)); s31 = float.MultiplyAddEstimate(y3, b1, float.MultiplyAddEstimate(x3, g1, s31));
                    uint w2 = kv2[d + 1]; float g2 = T.Low(w2), b2 = T.High(w2);
                    s02 = float.MultiplyAddEstimate(y0, b2, float.MultiplyAddEstimate(x0, g2, s02)); s12 = float.MultiplyAddEstimate(y1, b2, float.MultiplyAddEstimate(x1, g2, s12)); s22 = float.MultiplyAddEstimate(y2, b2, float.MultiplyAddEstimate(x2, g2, s22)); s32 = float.MultiplyAddEstimate(y3, b2, float.MultiplyAddEstimate(x3, g2, s32));
                    uint w3 = kv3[d + 1]; float g3 = T.Low(w3), b3 = T.High(w3);
                    s03 = float.MultiplyAddEstimate(y0, b3, float.MultiplyAddEstimate(x0, g3, s03)); s13 = float.MultiplyAddEstimate(y1, b3, float.MultiplyAddEstimate(x1, g3, s13)); s23 = float.MultiplyAddEstimate(y2, b3, float.MultiplyAddEstimate(x2, g3, s23)); s33 = float.MultiplyAddEstimate(y3, b3, float.MultiplyAddEstimate(x3, g3, s33));
                    uint w4 = kv4[d + 1]; float g4 = T.Low(w4), b4 = T.High(w4);
                    s04 = float.MultiplyAddEstimate(y0, b4, float.MultiplyAddEstimate(x0, g4, s04)); s14 = float.MultiplyAddEstimate(y1, b4, float.MultiplyAddEstimate(x1, g4, s14)); s24 = float.MultiplyAddEstimate(y2, b4, float.MultiplyAddEstimate(x2, g4, s24)); s34 = float.MultiplyAddEstimate(y3, b4, float.MultiplyAddEstimate(x3, g4, s34));
                    uint w5 = kv5[d + 1]; float g5 = T.Low(w5), b5 = T.High(w5);
                    s05 = float.MultiplyAddEstimate(y0, b5, float.MultiplyAddEstimate(x0, g5, s05)); s15 = float.MultiplyAddEstimate(y1, b5, float.MultiplyAddEstimate(x1, g5, s15)); s25 = float.MultiplyAddEstimate(y2, b5, float.MultiplyAddEstimate(x2, g5, s25)); s35 = float.MultiplyAddEstimate(y3, b5, float.MultiplyAddEstimate(x3, g5, s35));
                    uint w6 = kv6[d + 1]; float g6 = T.Low(w6), b6 = T.High(w6);
                    s06 = float.MultiplyAddEstimate(y0, b6, float.MultiplyAddEstimate(x0, g6, s06)); s16 = float.MultiplyAddEstimate(y1, b6, float.MultiplyAddEstimate(x1, g6, s16)); s26 = float.MultiplyAddEstimate(y2, b6, float.MultiplyAddEstimate(x2, g6, s26)); s36 = float.MultiplyAddEstimate(y3, b6, float.MultiplyAddEstimate(x3, g6, s36));
                    uint w7 = kv7[d + 1]; float g7 = T.Low(w7), b7 = T.High(w7);
                    s07 = float.MultiplyAddEstimate(y0, b7, float.MultiplyAddEstimate(x0, g7, s07)); s17 = float.MultiplyAddEstimate(y1, b7, float.MultiplyAddEstimate(x1, g7, s17)); s27 = float.MultiplyAddEstimate(y2, b7, float.MultiplyAddEstimate(x2, g7, s27)); s37 = float.MultiplyAddEstimate(y3, b7, float.MultiplyAddEstimate(x3, g7, s37));
                }
            }
            s00 = Seen(j0 + kb + 0, from0, to0) ? s00 * scale : Nothing; s01 = Seen(j0 + kb + 1, from0, to0) ? s01 * scale : Nothing; s02 = Seen(j0 + kb + 2, from0, to0) ? s02 * scale : Nothing; s03 = Seen(j0 + kb + 3, from0, to0) ? s03 * scale : Nothing; s04 = Seen(j0 + kb + 4, from0, to0) ? s04 * scale : Nothing; s05 = Seen(j0 + kb + 5, from0, to0) ? s05 * scale : Nothing; s06 = Seen(j0 + kb + 6, from0, to0) ? s06 * scale : Nothing; s07 = Seen(j0 + kb + 7, from0, to0) ? s07 * scale : Nothing;
            sh[2048 + (vb + 0) * 8 + t % 8] = Most(Most(s00, s01, s02, s03), Most(s04, s05, s06, s07));
            s10 = Seen(j0 + kb + 0, from1, to1) ? s10 * scale : Nothing; s11 = Seen(j0 + kb + 1, from1, to1) ? s11 * scale : Nothing; s12 = Seen(j0 + kb + 2, from1, to1) ? s12 * scale : Nothing; s13 = Seen(j0 + kb + 3, from1, to1) ? s13 * scale : Nothing; s14 = Seen(j0 + kb + 4, from1, to1) ? s14 * scale : Nothing; s15 = Seen(j0 + kb + 5, from1, to1) ? s15 * scale : Nothing; s16 = Seen(j0 + kb + 6, from1, to1) ? s16 * scale : Nothing; s17 = Seen(j0 + kb + 7, from1, to1) ? s17 * scale : Nothing;
            sh[2048 + (vb + 1) * 8 + t % 8] = Most(Most(s10, s11, s12, s13), Most(s14, s15, s16, s17));
            s20 = Seen(j0 + kb + 0, from2, to2) ? s20 * scale : Nothing; s21 = Seen(j0 + kb + 1, from2, to2) ? s21 * scale : Nothing; s22 = Seen(j0 + kb + 2, from2, to2) ? s22 * scale : Nothing; s23 = Seen(j0 + kb + 3, from2, to2) ? s23 * scale : Nothing; s24 = Seen(j0 + kb + 4, from2, to2) ? s24 * scale : Nothing; s25 = Seen(j0 + kb + 5, from2, to2) ? s25 * scale : Nothing; s26 = Seen(j0 + kb + 6, from2, to2) ? s26 * scale : Nothing; s27 = Seen(j0 + kb + 7, from2, to2) ? s27 * scale : Nothing;
            sh[2048 + (vb + 2) * 8 + t % 8] = Most(Most(s20, s21, s22, s23), Most(s24, s25, s26, s27));
            s30 = Seen(j0 + kb + 0, from3, to3) ? s30 * scale : Nothing; s31 = Seen(j0 + kb + 1, from3, to3) ? s31 * scale : Nothing; s32 = Seen(j0 + kb + 2, from3, to3) ? s32 * scale : Nothing; s33 = Seen(j0 + kb + 3, from3, to3) ? s33 * scale : Nothing; s34 = Seen(j0 + kb + 4, from3, to3) ? s34 * scale : Nothing; s35 = Seen(j0 + kb + 5, from3, to3) ? s35 * scale : Nothing; s36 = Seen(j0 + kb + 6, from3, to3) ? s36 * scale : Nothing; s37 = Seen(j0 + kb + 7, from3, to3) ? s37 * scale : Nothing;
            sh[2048 + (vb + 3) * 8 + t % 8] = Most(Most(s30, s31, s32, s33), Most(s34, s35, s36, s37));
            Group.Barrier();
            {
                float most = Nothing; for (int i = 0; i < 8; i++) most = MathF.Max(most, sh[2048 + (vb + 0) * 8 + i]);
                float old = sh[2560 + vb + 0], now = MathF.Max(old, most); int w = (vb + 0) * Keys + kb;
                float e0 = Weight(s00, now), e1 = Weight(s01, now), e2 = Weight(s02, now), e3 = Weight(s03, now), e4 = Weight(s04, now), e5 = Weight(s05, now), e6 = Weight(s06, now), e7 = Weight(s07, now);
                sh[w + 0] = e0; sh[w + 1] = e1; sh[w + 2] = e2; sh[w + 3] = e3; sh[w + 4] = e4; sh[w + 5] = e5; sh[w + 6] = e6; sh[w + 7] = e7;
                sh[2304 + (vb + 0) * 8 + t % 8] = e0 + e1 + e2 + e3 + e4 + e5 + e6 + e7; if (kb == 0) { sh[2624 + vb + 0] = Weight(old, now); sh[2656 + vb + 0] = now; }
            }
            {
                float most = Nothing; for (int i = 0; i < 8; i++) most = MathF.Max(most, sh[2048 + (vb + 1) * 8 + i]);
                float old = sh[2560 + vb + 1], now = MathF.Max(old, most); int w = (vb + 1) * Keys + kb;
                float e0 = Weight(s10, now), e1 = Weight(s11, now), e2 = Weight(s12, now), e3 = Weight(s13, now), e4 = Weight(s14, now), e5 = Weight(s15, now), e6 = Weight(s16, now), e7 = Weight(s17, now);
                sh[w + 0] = e0; sh[w + 1] = e1; sh[w + 2] = e2; sh[w + 3] = e3; sh[w + 4] = e4; sh[w + 5] = e5; sh[w + 6] = e6; sh[w + 7] = e7;
                sh[2304 + (vb + 1) * 8 + t % 8] = e0 + e1 + e2 + e3 + e4 + e5 + e6 + e7; if (kb == 0) { sh[2624 + vb + 1] = Weight(old, now); sh[2656 + vb + 1] = now; }
            }
            {
                float most = Nothing; for (int i = 0; i < 8; i++) most = MathF.Max(most, sh[2048 + (vb + 2) * 8 + i]);
                float old = sh[2560 + vb + 2], now = MathF.Max(old, most); int w = (vb + 2) * Keys + kb;
                float e0 = Weight(s20, now), e1 = Weight(s21, now), e2 = Weight(s22, now), e3 = Weight(s23, now), e4 = Weight(s24, now), e5 = Weight(s25, now), e6 = Weight(s26, now), e7 = Weight(s27, now);
                sh[w + 0] = e0; sh[w + 1] = e1; sh[w + 2] = e2; sh[w + 3] = e3; sh[w + 4] = e4; sh[w + 5] = e5; sh[w + 6] = e6; sh[w + 7] = e7;
                sh[2304 + (vb + 2) * 8 + t % 8] = e0 + e1 + e2 + e3 + e4 + e5 + e6 + e7; if (kb == 0) { sh[2624 + vb + 2] = Weight(old, now); sh[2656 + vb + 2] = now; }
            }
            {
                float most = Nothing; for (int i = 0; i < 8; i++) most = MathF.Max(most, sh[2048 + (vb + 3) * 8 + i]);
                float old = sh[2560 + vb + 3], now = MathF.Max(old, most); int w = (vb + 3) * Keys + kb;
                float e0 = Weight(s30, now), e1 = Weight(s31, now), e2 = Weight(s32, now), e3 = Weight(s33, now), e4 = Weight(s34, now), e5 = Weight(s35, now), e6 = Weight(s36, now), e7 = Weight(s37, now);
                sh[w + 0] = e0; sh[w + 1] = e1; sh[w + 2] = e2; sh[w + 3] = e3; sh[w + 4] = e4; sh[w + 5] = e5; sh[w + 6] = e6; sh[w + 7] = e7;
                sh[2304 + (vb + 3) * 8 + t % 8] = e0 + e1 + e2 + e3 + e4 + e5 + e6 + e7; if (kb == 0) { sh[2624 + vb + 3] = Weight(old, now); sh[2656 + vb + 3] = now; }
            }
            Group.Barrier();
            if (t < 32) { float sum = 0f; for (int i = 0; i < 8; i++) sum += sh[2304 + t * 8 + i]; sum += sh[2592 + t] * sh[2624 + t]; sh[2592 + t] = sum; sh[2688 + t] = j0 + Keys > last ? 1f / sum : 1f; sh[2560 + t] = sh[2656 + t]; }
            float v0_0 = 0f, v0_1 = 0f, v0_2 = 0f, v0_3 = 0f, v0_4 = 0f, v0_5 = 0f, v0_6 = 0f, v0_7 = 0f; if (j0 != first) { float f = sh[2624 + n0]; v0_0 = a0[0] * f; v0_1 = a0[1] * f; v0_2 = a0[2] * f; v0_3 = a0[3] * f; v0_4 = a0[4] * f; v0_5 = a0[5] * f; v0_6 = a0[6] * f; v0_7 = a0[7] * f; }
            float v1_0 = 0f, v1_1 = 0f, v1_2 = 0f, v1_3 = 0f, v1_4 = 0f, v1_5 = 0f, v1_6 = 0f, v1_7 = 0f; if (j0 != first) { float f = sh[2624 + n1]; v1_0 = a1[0] * f; v1_1 = a1[1] * f; v1_2 = a1[2] * f; v1_3 = a1[3] * f; v1_4 = a1[4] * f; v1_5 = a1[5] * f; v1_6 = a1[6] * f; v1_7 = a1[7] * f; }
            float v2_0 = 0f, v2_1 = 0f, v2_2 = 0f, v2_3 = 0f, v2_4 = 0f, v2_5 = 0f, v2_6 = 0f, v2_7 = 0f; if (j0 != first) { float f = sh[2624 + n2]; v2_0 = a2[0] * f; v2_1 = a2[1] * f; v2_2 = a2[2] * f; v2_3 = a2[3] * f; v2_4 = a2[4] * f; v2_5 = a2[5] * f; v2_6 = a2[6] * f; v2_7 = a2[7] * f; }
            float v3_0 = 0f, v3_1 = 0f, v3_2 = 0f, v3_3 = 0f, v3_4 = 0f, v3_5 = 0f, v3_6 = 0f, v3_7 = 0f; if (j0 != first) { float f = sh[2624 + n3]; v3_0 = a3[0] * f; v3_1 = a3[1] * f; v3_2 = a3[2] * f; v3_3 = a3[3] * f; v3_4 = a3[4] * f; v3_5 = a3[5] * f; v3_6 = a3[6] * f; v3_7 = a3[7] * f; }
            float v4_0 = 0f, v4_1 = 0f, v4_2 = 0f, v4_3 = 0f, v4_4 = 0f, v4_5 = 0f, v4_6 = 0f, v4_7 = 0f; if (j0 != first) { float f = sh[2624 + n4]; v4_0 = a4[0] * f; v4_1 = a4[1] * f; v4_2 = a4[2] * f; v4_3 = a4[3] * f; v4_4 = a4[4] * f; v4_5 = a4[5] * f; v4_6 = a4[6] * f; v4_7 = a4[7] * f; }
            float v5_0 = 0f, v5_1 = 0f, v5_2 = 0f, v5_3 = 0f, v5_4 = 0f, v5_5 = 0f, v5_6 = 0f, v5_7 = 0f; if (j0 != first) { float f = sh[2624 + n5]; v5_0 = a5[0] * f; v5_1 = a5[1] * f; v5_2 = a5[2] * f; v5_3 = a5[3] * f; v5_4 = a5[4] * f; v5_5 = a5[5] * f; v5_6 = a5[6] * f; v5_7 = a5[7] * f; }
            float v6_0 = 0f, v6_1 = 0f, v6_2 = 0f, v6_3 = 0f, v6_4 = 0f, v6_5 = 0f, v6_6 = 0f, v6_7 = 0f; if (j0 != first) { float f = sh[2624 + n6]; v6_0 = a6[0] * f; v6_1 = a6[1] * f; v6_2 = a6[2] * f; v6_3 = a6[3] * f; v6_4 = a6[4] * f; v6_5 = a6[5] * f; v6_6 = a6[6] * f; v6_7 = a6[7] * f; }
            float v7_0 = 0f, v7_1 = 0f, v7_2 = 0f, v7_3 = 0f, v7_4 = 0f, v7_5 = 0f, v7_6 = 0f, v7_7 = 0f; if (j0 != first) { float f = sh[2624 + n7]; v7_0 = a7[0] * f; v7_1 = a7[1] * f; v7_2 = a7[2] * f; v7_3 = a7[3] * f; v7_4 = a7[4] * f; v7_5 = a7[5] * f; v7_6 = a7[6] * f; v7_7 = a7[7] * f; }
            float v8_0 = 0f, v8_1 = 0f, v8_2 = 0f, v8_3 = 0f, v8_4 = 0f, v8_5 = 0f, v8_6 = 0f, v8_7 = 0f; if (j0 != first) { float f = sh[2624 + n8]; v8_0 = a8[0] * f; v8_1 = a8[1] * f; v8_2 = a8[2] * f; v8_3 = a8[3] * f; v8_4 = a8[4] * f; v8_5 = a8[5] * f; v8_6 = a8[6] * f; v8_7 = a8[7] * f; }
            float v9_0 = 0f, v9_1 = 0f, v9_2 = 0f, v9_3 = 0f, v9_4 = 0f, v9_5 = 0f, v9_6 = 0f, v9_7 = 0f; if (j0 != first) { float f = sh[2624 + n9]; v9_0 = a9[0] * f; v9_1 = a9[1] * f; v9_2 = a9[2] * f; v9_3 = a9[3] * f; v9_4 = a9[4] * f; v9_5 = a9[5] * f; v9_6 = a9[6] * f; v9_7 = a9[7] * f; }
            float v10_0 = 0f, v10_1 = 0f, v10_2 = 0f, v10_3 = 0f, v10_4 = 0f, v10_5 = 0f, v10_6 = 0f, v10_7 = 0f; if (j0 != first) { float f = sh[2624 + n10]; v10_0 = a10[0] * f; v10_1 = a10[1] * f; v10_2 = a10[2] * f; v10_3 = a10[3] * f; v10_4 = a10[4] * f; v10_5 = a10[5] * f; v10_6 = a10[6] * f; v10_7 = a10[7] * f; }
            float v11_0 = 0f, v11_1 = 0f, v11_2 = 0f, v11_3 = 0f, v11_4 = 0f, v11_5 = 0f, v11_6 = 0f, v11_7 = 0f; if (j0 != first) { float f = sh[2624 + n11]; v11_0 = a11[0] * f; v11_1 = a11[1] * f; v11_2 = a11[2] * f; v11_3 = a11[3] * f; v11_4 = a11[4] * f; v11_5 = a11[5] * f; v11_6 = a11[6] * f; v11_7 = a11[7] * f; }
            float v12_0 = 0f, v12_1 = 0f, v12_2 = 0f, v12_3 = 0f, v12_4 = 0f, v12_5 = 0f, v12_6 = 0f, v12_7 = 0f; if (j0 != first) { float f = sh[2624 + n12]; v12_0 = a12[0] * f; v12_1 = a12[1] * f; v12_2 = a12[2] * f; v12_3 = a12[3] * f; v12_4 = a12[4] * f; v12_5 = a12[5] * f; v12_6 = a12[6] * f; v12_7 = a12[7] * f; }
            float v13_0 = 0f, v13_1 = 0f, v13_2 = 0f, v13_3 = 0f, v13_4 = 0f, v13_5 = 0f, v13_6 = 0f, v13_7 = 0f; if (j0 != first) { float f = sh[2624 + n13]; v13_0 = a13[0] * f; v13_1 = a13[1] * f; v13_2 = a13[2] * f; v13_3 = a13[3] * f; v13_4 = a13[4] * f; v13_5 = a13[5] * f; v13_6 = a13[6] * f; v13_7 = a13[7] * f; }
            float v14_0 = 0f, v14_1 = 0f, v14_2 = 0f, v14_3 = 0f, v14_4 = 0f, v14_5 = 0f, v14_6 = 0f, v14_7 = 0f; if (j0 != first) { float f = sh[2624 + n14]; v14_0 = a14[0] * f; v14_1 = a14[1] * f; v14_2 = a14[2] * f; v14_3 = a14[3] * f; v14_4 = a14[4] * f; v14_5 = a14[5] * f; v14_6 = a14[6] * f; v14_7 = a14[7] * f; }
            float v15_0 = 0f, v15_1 = 0f, v15_2 = 0f, v15_3 = 0f, v15_4 = 0f, v15_5 = 0f, v15_6 = 0f, v15_7 = 0f; if (j0 != first) { float f = sh[2624 + n15]; v15_0 = a15[0] * f; v15_1 = a15[1] * f; v15_2 = a15[2] * f; v15_3 = a15[3] * f; v15_4 = a15[4] * f; v15_5 = a15[5] * f; v15_6 = a15[6] * f; v15_7 = a15[7] * f; }
            int end = IntrinsicMath.Min(Keys, last + 1 - j0), va = (j0 * kvH + hk) * 128 + at;
            for (int j = 0; j < end; j++, va += row)
            {
                var vv = values.SubView(va, 4);
                uint w0 = vv[0]; float c0 = T.Low(w0), c1 = T.High(w0); uint w1 = vv[1]; float c2 = T.Low(w1), c3 = T.High(w1); uint w2 = vv[2]; float c4 = T.Low(w2), c5 = T.High(w2); uint w3 = vv[3]; float c6 = T.Low(w3), c7 = T.High(w3);
                { float w = sh[n0 * Keys + j] * up; v0_0 = float.MultiplyAddEstimate(w, c0, v0_0); v0_1 = float.MultiplyAddEstimate(w, c1, v0_1); v0_2 = float.MultiplyAddEstimate(w, c2, v0_2); v0_3 = float.MultiplyAddEstimate(w, c3, v0_3); v0_4 = float.MultiplyAddEstimate(w, c4, v0_4); v0_5 = float.MultiplyAddEstimate(w, c5, v0_5); v0_6 = float.MultiplyAddEstimate(w, c6, v0_6); v0_7 = float.MultiplyAddEstimate(w, c7, v0_7); }
                { float w = sh[n1 * Keys + j] * up; v1_0 = float.MultiplyAddEstimate(w, c0, v1_0); v1_1 = float.MultiplyAddEstimate(w, c1, v1_1); v1_2 = float.MultiplyAddEstimate(w, c2, v1_2); v1_3 = float.MultiplyAddEstimate(w, c3, v1_3); v1_4 = float.MultiplyAddEstimate(w, c4, v1_4); v1_5 = float.MultiplyAddEstimate(w, c5, v1_5); v1_6 = float.MultiplyAddEstimate(w, c6, v1_6); v1_7 = float.MultiplyAddEstimate(w, c7, v1_7); }
                { float w = sh[n2 * Keys + j] * up; v2_0 = float.MultiplyAddEstimate(w, c0, v2_0); v2_1 = float.MultiplyAddEstimate(w, c1, v2_1); v2_2 = float.MultiplyAddEstimate(w, c2, v2_2); v2_3 = float.MultiplyAddEstimate(w, c3, v2_3); v2_4 = float.MultiplyAddEstimate(w, c4, v2_4); v2_5 = float.MultiplyAddEstimate(w, c5, v2_5); v2_6 = float.MultiplyAddEstimate(w, c6, v2_6); v2_7 = float.MultiplyAddEstimate(w, c7, v2_7); }
                { float w = sh[n3 * Keys + j] * up; v3_0 = float.MultiplyAddEstimate(w, c0, v3_0); v3_1 = float.MultiplyAddEstimate(w, c1, v3_1); v3_2 = float.MultiplyAddEstimate(w, c2, v3_2); v3_3 = float.MultiplyAddEstimate(w, c3, v3_3); v3_4 = float.MultiplyAddEstimate(w, c4, v3_4); v3_5 = float.MultiplyAddEstimate(w, c5, v3_5); v3_6 = float.MultiplyAddEstimate(w, c6, v3_6); v3_7 = float.MultiplyAddEstimate(w, c7, v3_7); }
                { float w = sh[n4 * Keys + j] * up; v4_0 = float.MultiplyAddEstimate(w, c0, v4_0); v4_1 = float.MultiplyAddEstimate(w, c1, v4_1); v4_2 = float.MultiplyAddEstimate(w, c2, v4_2); v4_3 = float.MultiplyAddEstimate(w, c3, v4_3); v4_4 = float.MultiplyAddEstimate(w, c4, v4_4); v4_5 = float.MultiplyAddEstimate(w, c5, v4_5); v4_6 = float.MultiplyAddEstimate(w, c6, v4_6); v4_7 = float.MultiplyAddEstimate(w, c7, v4_7); }
                { float w = sh[n5 * Keys + j] * up; v5_0 = float.MultiplyAddEstimate(w, c0, v5_0); v5_1 = float.MultiplyAddEstimate(w, c1, v5_1); v5_2 = float.MultiplyAddEstimate(w, c2, v5_2); v5_3 = float.MultiplyAddEstimate(w, c3, v5_3); v5_4 = float.MultiplyAddEstimate(w, c4, v5_4); v5_5 = float.MultiplyAddEstimate(w, c5, v5_5); v5_6 = float.MultiplyAddEstimate(w, c6, v5_6); v5_7 = float.MultiplyAddEstimate(w, c7, v5_7); }
                { float w = sh[n6 * Keys + j] * up; v6_0 = float.MultiplyAddEstimate(w, c0, v6_0); v6_1 = float.MultiplyAddEstimate(w, c1, v6_1); v6_2 = float.MultiplyAddEstimate(w, c2, v6_2); v6_3 = float.MultiplyAddEstimate(w, c3, v6_3); v6_4 = float.MultiplyAddEstimate(w, c4, v6_4); v6_5 = float.MultiplyAddEstimate(w, c5, v6_5); v6_6 = float.MultiplyAddEstimate(w, c6, v6_6); v6_7 = float.MultiplyAddEstimate(w, c7, v6_7); }
                { float w = sh[n7 * Keys + j] * up; v7_0 = float.MultiplyAddEstimate(w, c0, v7_0); v7_1 = float.MultiplyAddEstimate(w, c1, v7_1); v7_2 = float.MultiplyAddEstimate(w, c2, v7_2); v7_3 = float.MultiplyAddEstimate(w, c3, v7_3); v7_4 = float.MultiplyAddEstimate(w, c4, v7_4); v7_5 = float.MultiplyAddEstimate(w, c5, v7_5); v7_6 = float.MultiplyAddEstimate(w, c6, v7_6); v7_7 = float.MultiplyAddEstimate(w, c7, v7_7); }
                { float w = sh[n8 * Keys + j] * up; v8_0 = float.MultiplyAddEstimate(w, c0, v8_0); v8_1 = float.MultiplyAddEstimate(w, c1, v8_1); v8_2 = float.MultiplyAddEstimate(w, c2, v8_2); v8_3 = float.MultiplyAddEstimate(w, c3, v8_3); v8_4 = float.MultiplyAddEstimate(w, c4, v8_4); v8_5 = float.MultiplyAddEstimate(w, c5, v8_5); v8_6 = float.MultiplyAddEstimate(w, c6, v8_6); v8_7 = float.MultiplyAddEstimate(w, c7, v8_7); }
                { float w = sh[n9 * Keys + j] * up; v9_0 = float.MultiplyAddEstimate(w, c0, v9_0); v9_1 = float.MultiplyAddEstimate(w, c1, v9_1); v9_2 = float.MultiplyAddEstimate(w, c2, v9_2); v9_3 = float.MultiplyAddEstimate(w, c3, v9_3); v9_4 = float.MultiplyAddEstimate(w, c4, v9_4); v9_5 = float.MultiplyAddEstimate(w, c5, v9_5); v9_6 = float.MultiplyAddEstimate(w, c6, v9_6); v9_7 = float.MultiplyAddEstimate(w, c7, v9_7); }
                { float w = sh[n10 * Keys + j] * up; v10_0 = float.MultiplyAddEstimate(w, c0, v10_0); v10_1 = float.MultiplyAddEstimate(w, c1, v10_1); v10_2 = float.MultiplyAddEstimate(w, c2, v10_2); v10_3 = float.MultiplyAddEstimate(w, c3, v10_3); v10_4 = float.MultiplyAddEstimate(w, c4, v10_4); v10_5 = float.MultiplyAddEstimate(w, c5, v10_5); v10_6 = float.MultiplyAddEstimate(w, c6, v10_6); v10_7 = float.MultiplyAddEstimate(w, c7, v10_7); }
                { float w = sh[n11 * Keys + j] * up; v11_0 = float.MultiplyAddEstimate(w, c0, v11_0); v11_1 = float.MultiplyAddEstimate(w, c1, v11_1); v11_2 = float.MultiplyAddEstimate(w, c2, v11_2); v11_3 = float.MultiplyAddEstimate(w, c3, v11_3); v11_4 = float.MultiplyAddEstimate(w, c4, v11_4); v11_5 = float.MultiplyAddEstimate(w, c5, v11_5); v11_6 = float.MultiplyAddEstimate(w, c6, v11_6); v11_7 = float.MultiplyAddEstimate(w, c7, v11_7); }
                { float w = sh[n12 * Keys + j] * up; v12_0 = float.MultiplyAddEstimate(w, c0, v12_0); v12_1 = float.MultiplyAddEstimate(w, c1, v12_1); v12_2 = float.MultiplyAddEstimate(w, c2, v12_2); v12_3 = float.MultiplyAddEstimate(w, c3, v12_3); v12_4 = float.MultiplyAddEstimate(w, c4, v12_4); v12_5 = float.MultiplyAddEstimate(w, c5, v12_5); v12_6 = float.MultiplyAddEstimate(w, c6, v12_6); v12_7 = float.MultiplyAddEstimate(w, c7, v12_7); }
                { float w = sh[n13 * Keys + j] * up; v13_0 = float.MultiplyAddEstimate(w, c0, v13_0); v13_1 = float.MultiplyAddEstimate(w, c1, v13_1); v13_2 = float.MultiplyAddEstimate(w, c2, v13_2); v13_3 = float.MultiplyAddEstimate(w, c3, v13_3); v13_4 = float.MultiplyAddEstimate(w, c4, v13_4); v13_5 = float.MultiplyAddEstimate(w, c5, v13_5); v13_6 = float.MultiplyAddEstimate(w, c6, v13_6); v13_7 = float.MultiplyAddEstimate(w, c7, v13_7); }
                { float w = sh[n14 * Keys + j] * up; v14_0 = float.MultiplyAddEstimate(w, c0, v14_0); v14_1 = float.MultiplyAddEstimate(w, c1, v14_1); v14_2 = float.MultiplyAddEstimate(w, c2, v14_2); v14_3 = float.MultiplyAddEstimate(w, c3, v14_3); v14_4 = float.MultiplyAddEstimate(w, c4, v14_4); v14_5 = float.MultiplyAddEstimate(w, c5, v14_5); v14_6 = float.MultiplyAddEstimate(w, c6, v14_6); v14_7 = float.MultiplyAddEstimate(w, c7, v14_7); }
                { float w = sh[n15 * Keys + j] * up; v15_0 = float.MultiplyAddEstimate(w, c0, v15_0); v15_1 = float.MultiplyAddEstimate(w, c1, v15_1); v15_2 = float.MultiplyAddEstimate(w, c2, v15_2); v15_3 = float.MultiplyAddEstimate(w, c3, v15_3); v15_4 = float.MultiplyAddEstimate(w, c4, v15_4); v15_5 = float.MultiplyAddEstimate(w, c5, v15_5); v15_6 = float.MultiplyAddEstimate(w, c6, v15_6); v15_7 = float.MultiplyAddEstimate(w, c7, v15_7); }
            }
            Group.Barrier();     // the sums of weights are written, the weights read
            if (or0 < rows) { float f = sh[2688 + n0]; a0[0] = v0_0 * f; a0[1] = v0_1 * f; a0[2] = v0_2 * f; a0[3] = v0_3 * f; a0[4] = v0_4 * f; a0[5] = v0_5 * f; a0[6] = v0_6 * f; a0[7] = v0_7 * f; }
            if (or1 < rows) { float f = sh[2688 + n1]; a1[0] = v1_0 * f; a1[1] = v1_1 * f; a1[2] = v1_2 * f; a1[3] = v1_3 * f; a1[4] = v1_4 * f; a1[5] = v1_5 * f; a1[6] = v1_6 * f; a1[7] = v1_7 * f; }
            if (or2 < rows) { float f = sh[2688 + n2]; a2[0] = v2_0 * f; a2[1] = v2_1 * f; a2[2] = v2_2 * f; a2[3] = v2_3 * f; a2[4] = v2_4 * f; a2[5] = v2_5 * f; a2[6] = v2_6 * f; a2[7] = v2_7 * f; }
            if (or3 < rows) { float f = sh[2688 + n3]; a3[0] = v3_0 * f; a3[1] = v3_1 * f; a3[2] = v3_2 * f; a3[3] = v3_3 * f; a3[4] = v3_4 * f; a3[5] = v3_5 * f; a3[6] = v3_6 * f; a3[7] = v3_7 * f; }
            if (or4 < rows) { float f = sh[2688 + n4]; a4[0] = v4_0 * f; a4[1] = v4_1 * f; a4[2] = v4_2 * f; a4[3] = v4_3 * f; a4[4] = v4_4 * f; a4[5] = v4_5 * f; a4[6] = v4_6 * f; a4[7] = v4_7 * f; }
            if (or5 < rows) { float f = sh[2688 + n5]; a5[0] = v5_0 * f; a5[1] = v5_1 * f; a5[2] = v5_2 * f; a5[3] = v5_3 * f; a5[4] = v5_4 * f; a5[5] = v5_5 * f; a5[6] = v5_6 * f; a5[7] = v5_7 * f; }
            if (or6 < rows) { float f = sh[2688 + n6]; a6[0] = v6_0 * f; a6[1] = v6_1 * f; a6[2] = v6_2 * f; a6[3] = v6_3 * f; a6[4] = v6_4 * f; a6[5] = v6_5 * f; a6[6] = v6_6 * f; a6[7] = v6_7 * f; }
            if (or7 < rows) { float f = sh[2688 + n7]; a7[0] = v7_0 * f; a7[1] = v7_1 * f; a7[2] = v7_2 * f; a7[3] = v7_3 * f; a7[4] = v7_4 * f; a7[5] = v7_5 * f; a7[6] = v7_6 * f; a7[7] = v7_7 * f; }
            if (or8 < rows) { float f = sh[2688 + n8]; a8[0] = v8_0 * f; a8[1] = v8_1 * f; a8[2] = v8_2 * f; a8[3] = v8_3 * f; a8[4] = v8_4 * f; a8[5] = v8_5 * f; a8[6] = v8_6 * f; a8[7] = v8_7 * f; }
            if (or9 < rows) { float f = sh[2688 + n9]; a9[0] = v9_0 * f; a9[1] = v9_1 * f; a9[2] = v9_2 * f; a9[3] = v9_3 * f; a9[4] = v9_4 * f; a9[5] = v9_5 * f; a9[6] = v9_6 * f; a9[7] = v9_7 * f; }
            if (or10 < rows) { float f = sh[2688 + n10]; a10[0] = v10_0 * f; a10[1] = v10_1 * f; a10[2] = v10_2 * f; a10[3] = v10_3 * f; a10[4] = v10_4 * f; a10[5] = v10_5 * f; a10[6] = v10_6 * f; a10[7] = v10_7 * f; }
            if (or11 < rows) { float f = sh[2688 + n11]; a11[0] = v11_0 * f; a11[1] = v11_1 * f; a11[2] = v11_2 * f; a11[3] = v11_3 * f; a11[4] = v11_4 * f; a11[5] = v11_5 * f; a11[6] = v11_6 * f; a11[7] = v11_7 * f; }
            if (or12 < rows) { float f = sh[2688 + n12]; a12[0] = v12_0 * f; a12[1] = v12_1 * f; a12[2] = v12_2 * f; a12[3] = v12_3 * f; a12[4] = v12_4 * f; a12[5] = v12_5 * f; a12[6] = v12_6 * f; a12[7] = v12_7 * f; }
            if (or13 < rows) { float f = sh[2688 + n13]; a13[0] = v13_0 * f; a13[1] = v13_1 * f; a13[2] = v13_2 * f; a13[3] = v13_3 * f; a13[4] = v13_4 * f; a13[5] = v13_5 * f; a13[6] = v13_6 * f; a13[7] = v13_7 * f; }
            if (or14 < rows) { float f = sh[2688 + n14]; a14[0] = v14_0 * f; a14[1] = v14_1 * f; a14[2] = v14_2 * f; a14[3] = v14_3 * f; a14[4] = v14_4 * f; a14[5] = v14_5 * f; a14[6] = v14_6 * f; a14[7] = v14_7 * f; }
            if (or15 < rows) { float f = sh[2688 + n15]; a15[0] = v15_0 * f; a15[1] = v15_1 * f; a15[2] = v15_2 * f; a15[3] = v15_3 * f; a15[4] = v15_4 * f; a15[5] = v15_5 * f; a15[6] = v15_6 * f; a15[7] = v15_7 * f; }
        }
    }
}
