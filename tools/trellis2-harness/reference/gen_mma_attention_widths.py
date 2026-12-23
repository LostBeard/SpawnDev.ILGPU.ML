"""Generates SpawnDev.ILGPU.ML.Kernels/Trellis2/MmaAttentionWidths.Generated.cs.

EDIT THIS FILE, NOT THE OUTPUT.

MmaAttention.KernelExact (gen_mma_attention.py) at the SD 1.x UNet's head widths 40 / 80 / 160, and since 12-22 at 72 (the vision tower of Qwen3-VL and
Qwen4, SigLIP) and 64 (most ViTs), for sm_80+ AND for Turing (sm_75).
Same algorithm and accuracy: q, k, v and the probabilities each two fp16 values (hi + lo) at power-of-two scales, every product three MMAs
(hi hi + lo hi + hi lo, run from zero, added to fp32 accumulators), the keys centred and k / v pre-split into (hi, lo) pair words by a split pass.
12-08: the SD 1.5 ONNX UNet's 16 self-attentions (widths 40 / 80 / 160) were 46% of a 768 call on the portable fp32 flash kernels, and PyTorch
fp16 runs the whole call 10.6x faster on the same RTX 4070. Every tensor-core path before this needed sm_80, so an RTX 20 card (Lore's 2060) got none.

  sm_80 kernels (KernelD{w}): mma m16n8k16 f16 where the width allows, an m16n8k8 step for the last 8 columns (40 = 16 + 16 + 8, 72 = 4 x 16 + 8).
  sm_75 kernels (KernelD{w}Sm75): mma m16n8k8 f16 only (Turing has no m16n8k16 and no cvt.rn.f16x2.f32): a k16 step is two k8 steps, the A
    fragment's two k-halves (a0 a1 / a2 a3) against the B fragment's two words.
Fragments by k8 chunk: chunk c holds columns 8c .. 8c + 7; a lane's A words are (row g, cols 8c + 2t, +1) and (row g + 8, same), its B word is
(k rows 8c + 2t, +1; n col g). An m16n8k16 step over chunks 2s, 2s + 1 takes A = (a[2s] row0, a[2s] row1, a[2s+1] row0, a[2s+1] row1), B = (b[2s], b[2s+1]).
Layouts are MmaAttention's (q at Q[i*qStride + qOff + h*D], k / v pair words as MmaAttention.SplitPairs writes them, O [Nq, H*D] fp32), with D the width.
Shared (32 keys a tile, both halves): Ks 32 x KS words twice, Vt D x 20 words twice: 47.1 KB at D = 160. KS = D/2 rounded up to 4 * odd (g * KS mod 32
then runs over the multiples of 4: conflict free for the lane pattern, like the 128 kernel's 68).
"""
import sys

WIDTHS = (40, 80, 160, 64, 72)
MAXT = 65536                             # threads of a MaxAbsHeads launch, all heads together
XKT = 32                                 # keys per tile
NW = 8                                   # warps per group: 16 * NW queries a group
TH = 32 * NW
QT = 16 * NW
XVT = 20                                 # 16 key pairs + 4
XPB = (XKT // 2).bit_length() - 1        # log2(key pairs per tile)
XNT = XKT // 8                           # n-tiles of the score MMAs

MMA16 = "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};"
MMA8 = "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5}, {%6}, {%7, %8, %9, %10};"

out = []
w = out.append

def ks_stride(words):
    s = words + 4 - words % 4 if words % 4 else words + 4
    while (s // 4) % 2 == 0: s += 4
    return s

def mma3_k16(acc, ah, al, bh, bl, ind):
    # ah / al: four A words (hi / lo halves), bh / bl: two B words each. hi hi from zero, + lo hi, + hi lo, then one fp32 add
    w(f"{ind}{{")
    w(f'{ind}CudaAsm.Emit("{MMA16}",')
    w(f"{ind}    out float e0, out float e1, out float e2, out float e3, {', '.join(ah)}, {bh[0]}, {bh[1]}, 0f, 0f, 0f, 0f);")
    w(f'{ind}CudaAsm.Emit("{MMA16}",')
    w(f"{ind}    out float f0, out float f1, out float f2, out float f3, {', '.join(al)}, {bh[0]}, {bh[1]}, e0, e1, e2, e3);")
    w(f'{ind}CudaAsm.Emit("{MMA16}",')
    w(f"{ind}    out float d0, out float d1, out float d2, out float d3, {', '.join(ah)}, {bl[0]}, {bl[1]}, f0, f1, f2, f3);")
    w(f"{ind}{acc}0 += d0; {acc}1 += d1; {acc}2 += d2; {acc}3 += d3;")
    w(f"{ind}}}")

def mma3_k8(acc, ah, al, bh, bl, ind):
    # ah / al: two A words, bh / bl: one B word each
    w(f"{ind}{{")
    w(f'{ind}CudaAsm.Emit("{MMA8}",')
    w(f"{ind}    out float e0, out float e1, out float e2, out float e3, {ah[0]}, {ah[1]}, {bh}, 0f, 0f, 0f, 0f);")
    w(f'{ind}CudaAsm.Emit("{MMA8}",')
    w(f"{ind}    out float f0, out float f1, out float f2, out float f3, {al[0]}, {al[1]}, {bh}, e0, e1, e2, e3);")
    w(f'{ind}CudaAsm.Emit("{MMA8}",')
    w(f"{ind}    out float d0, out float d1, out float d2, out float d3, {ah[0]}, {ah[1]}, {bl}, f0, f1, f2, f3);")
    w(f"{ind}{acc}0 += d0; {acc}1 += d1; {acc}2 += d2; {acc}3 += d3;")
    w(f"{ind}}}")

def maxtree(names):
    while len(names) > 1:
        names = [f"MathF.Max({names[i]}, {names[i + 1]})" if i + 1 < len(names) else names[i] for i in range(0, len(names), 2)]
    return names[0]

def steps(nchunks, sm75):
    # the k-steps over nchunks k8 chunks: ("k16", c) covers chunks c, c + 1; ("k8", c) covers chunk c
    if sm75: return [("k8", c) for c in range(nchunks)]
    r = [("k16", c) for c in range(0, nchunks - 1, 2)]
    if nchunks % 2: r.append(("k8", nchunks - 1))
    return r

def kernel(D, sm75):
    W = D // 2                           # pair words a row
    KS = ks_stride(W)
    NCH = D // 8                         # k8 chunks of a q / k row; also the output's n-tiles
    NKW = XKT * W                        # K pair positions a tile
    NVW = (XKT // 2) * W                 # V (key pair, dim pair) positions a tile
    NKI = -(-NKW // TH)
    NVI = -(-NVW // TH)
    SC = 1.4426950408889634 / (D ** 0.5)
    P = "Sm75" if sm75 else ""
    name = f"KernelD{D}{P}"
    pack = "Pack16Sm75" if sm75 else "Pack16"
    w(f"    /// <summary>MmaAttention.KernelExact at head width {D}{' for Turing (sm_75: m16n8k8 only)' if sm75 else ' (sm_80+)'}. grid = ceil(Nq / {QT}) * H, group = {TH}.</summary>")
    w(f"    public static void {name}(FV Q, UV KV, FV O, UV Scl, int Nq, int Nk, int H, int qStride, int qOff, int kvStride, int kOff, int vOff)")
    w("    {")
    w("        int qTile = Grid.IdxX / H, h = Grid.IdxX % H;")
    w("        // every head its own power-of-two scales (Scl[3h + 0 / 1 / 2] = max |q|, |centred k|, |v| of head h): a head quieter than the others keeps its bits")
    w("        float sQ = MmaAttention.Pow2Scale(Scl[3 * h]), sK = MmaAttention.Pow2Scale(Scl[3 * h + 1]), sV = MmaAttention.Pow2Scale(Scl[3 * h + 2]);")
    w(f"        float sc = {SC!r}f * (1f / sQ) * (1f / sK);")
    w("        float outScale = 1f / (16384f * sV);")
    w("        int tid = Group.IdxX, warp = tid >> 5, lane = tid & 31;")
    w("        int g = lane >> 2, t = lane & 3;")
    w(f"        var ksh = SharedMemory.Allocate<uint>({XKT} * {KS});")
    w(f"        var ksl = SharedMemory.Allocate<uint>({XKT} * {KS});")
    w(f"        var vth = SharedMemory.Allocate<uint>({D} * {XVT});")
    w(f"        var vtl = SharedMemory.Allocate<uint>({D} * {XVT});")
    w(f"        int row0 = qTile * {QT} + warp * 16 + g, row1 = row0 + 8;")
    w(f"        long qb0 = (long)row0 * qStride + qOff + h * {D}, qb1 = (long)row1 * qStride + qOff + h * {D};")
    w("        bool r0ok = row0 < Nq, r1ok = row1 < Nq;")
    w("")
    w("        // Q fragments by k8 chunk, as two fp16 halves of q sQ: hi = fp16(x), lo = fp16(x - hi)")
    for c in range(NCH):
        for (r, rb, ok) in ((0, "qb0", "r0ok"), (1, "qb1", "r1ok")):
            w(f"        uint qh{c}{r} = 0u, ql{c}{r} = 0u;")
            w(f"        if ({ok}) {{ float a = Q[{rb} + {8 * c} + 2 * t] * sQ, b = Q[{rb} + {8 * c} + 2 * t + 1] * sQ; float ha = R16(a), hb = R16(b); qh{c}{r} = {pack}(ha, hb); ql{c}{r} = {pack}(a - ha, b - hb); }}")
    w("")
    for j in range(NCH):
        w(f"        float o{j}0 = 0f, o{j}1 = 0f, o{j}2 = 0f, o{j}3 = 0f;")
    w("        float m0 = -1e30f, m1 = -1e30f, l0 = 0f, l1 = 0f;")
    w("")
    w("        // the next tile's K / V words are fetched into registers while this tile computes")
    for i in range(NKI): w(f"        uint krh{i} = 0u, krl{i} = 0u;")
    for i in range(NVI): w(f"        uint nah{i} = 0u, nal{i} = 0u, nbh{i} = 0u, nbl{i} = 0u;")
    def loads(kbexpr, ind):
        for i in range(NKI):
            guard = f"idx < {NKW} && " if (i + 1) * TH > NKW else ""
            w(f"{ind}{{ int idx = {i * TH} + tid; int gk = {kbexpr} + idx / {W}; long wp = (((long)gk * kvStride + kOff + h * {D}) >> 1) + idx % {W};")
            w(f"{ind}  bool ok = {guard}gk < Nk; krh{i} = ok ? KV[2 * wp] : 0u; krl{i} = ok ? KV[2 * wp + 1] : 0u; }}")
        for i in range(NVI):
            guard = f"idx < {NVW} && " if (i + 1) * TH > NVW else ""
            w(f"{ind}{{ int idx = {i * TH} + tid; int gv0 = {kbexpr} + 2 * (idx & {XKT // 2 - 1}), dp = idx >> {XPB};")
            w(f"{ind}  long wa = (((long)gv0 * kvStride + vOff + h * {D}) >> 1) + dp, wb = (((long)(gv0 + 1) * kvStride + vOff + h * {D}) >> 1) + dp;")
            w(f"{ind}  bool oa = {guard}gv0 < Nk, ob = {guard}gv0 + 1 < Nk;")
            w(f"{ind}  nah{i} = oa ? KV[2 * wa] : 0u; nal{i} = oa ? KV[2 * wa + 1] : 0u; nbh{i} = ob ? KV[2 * wb] : 0u; nbl{i} = ob ? KV[2 * wb + 1] : 0u; }}")
    loads("0", "        ")
    w("")
    w(f"        for (int kb = 0; kb < Nk; kb += {XKT})")
    w("        {")
    w("            // registers -> shared: K row-major dim pairs, V transposed key pairs; the hi and the lo words in their own arrays")
    for i in range(NKI):
        guard = f"if (idx < {NKW}) " if (i + 1) * TH > NKW else ""
        w(f"            {{ int idx = {i * TH} + tid; {guard}{{ int ka = (idx / {W}) * {KS} + idx % {W}; ksh[ka] = krh{i}; ksl[ka] = krl{i}; }} }}")
    for i in range(NVI):
        guard = f"if (idx < {NVW}) " if (i + 1) * TH > NVW else ""
        w(f"            {{ int idx = {i * TH} + tid; {guard}{{ int pair = idx & {XKT // 2 - 1}, dp = idx >> {XPB}; int va0 = (2 * dp) * {XVT} + pair, va1 = va0 + {XVT};")
        w(f"              vth[va0] = (nah{i} & 0xFFFFu) | (nbh{i} << 16); vth[va1] = (nah{i} >> 16) | (nbh{i} & 0xFFFF0000u);")
        w(f"              vtl[va0] = (nal{i} & 0xFFFFu) | (nbl{i} << 16); vtl[va1] = (nal{i} >> 16) | (nbl{i} & 0xFFFF0000u); }} }}")
    w("            Group.Barrier();")
    loads(f"kb + {XKT}", "            ")
    w("")
    for j in range(XNT):
        w(f"            float s{j}0 = 0f, s{j}1 = 0f, s{j}2 = 0f, s{j}3 = 0f;")
    w("            // S = Q K^T: per k-step and n-tile, qh kh from zero, + ql kh, + qh kl, then an fp32 add")
    for (kind, c) in steps(NCH, sm75):
        w("            {")
        cs = (c, c + 1) if kind == "k16" else (c,)
        for j in range(XNT):
            w(f"                int kr{j} = ({8 * j} + g) * {KS} + {4 * c} + t;")
            w(f"                uint kh{j}0 = ksh[kr{j}], kl{j}0 = ksl[kr{j}];" + (f" uint kh{j}1 = ksh[kr{j} + 4], kl{j}1 = ksl[kr{j} + 4];" if kind == "k16" else ""))
        for j in range(XNT):
            if kind == "k16":
                mma3_k16(f"s{j}", [f"qh{c}0", f"qh{c}1", f"qh{c + 1}0", f"qh{c + 1}1"], [f"ql{c}0", f"ql{c}1", f"ql{c + 1}0", f"ql{c + 1}1"],
                         [f"kh{j}0", f"kh{j}1"], [f"kl{j}0", f"kl{j}1"], "                ")
            else:
                mma3_k8(f"s{j}", [f"qh{c}0", f"qh{c}1"], [f"ql{c}0", f"ql{c}1"], f"kh{j}0", f"kl{j}0", "                ")
        w("            }")
    w("")
    w("            // online softmax in the log2 domain; keys >= Nk are masked")
    for j in range(XNT):
        w(f"            int kk{j} = kb + {8 * j} + 2 * t;")
    for j in range(XNT):
        w(f"            float x{j}0 = kk{j} < Nk ? s{j}0 * sc : -1e30f, x{j}1 = kk{j} + 1 < Nk ? s{j}1 * sc : -1e30f;")
        w(f"            float x{j}2 = kk{j} < Nk ? s{j}2 * sc : -1e30f, x{j}3 = kk{j} + 1 < Nk ? s{j}3 * sc : -1e30f;")
    w("            float mx0 = " + maxtree([f"x{j}{n}" for j in range(XNT) for n in (0, 1)]) + ";")
    w("            float mx1 = " + maxtree([f"x{j}{n}" for j in range(XNT) for n in (2, 3)]) + ";")
    w("            mx0 = MathF.Max(mx0, Warp.ShuffleXor(mx0, 1)); mx0 = MathF.Max(mx0, Warp.ShuffleXor(mx0, 2));")
    w("            mx1 = MathF.Max(mx1, Warp.ShuffleXor(mx1, 1)); mx1 = MathF.Max(mx1, Warp.ShuffleXor(mx1, 2));")
    w("            float mn0 = MathF.Max(m0, mx0), mn1 = MathF.Max(m1, mx1);")
    w("            float al0 = XMath.Exp2(m0 - mn0), al1 = XMath.Exp2(m1 - mn1);")
    w("            m0 = mn0; m1 = mn1;")
    for j in range(XNT):
        w(f"            float p{j}0 = XMath.Exp2(x{j}0 - mn0), p{j}1 = XMath.Exp2(x{j}1 - mn0);")
        w(f"            float p{j}2 = XMath.Exp2(x{j}2 - mn1), p{j}3 = XMath.Exp2(x{j}3 - mn1);")
    w("            l0 = l0 * al0 + (" + " + ".join([f"p{j}0 + p{j}1" for j in range(XNT)]) + ");")
    w("            l1 = l1 * al1 + (" + " + ".join([f"p{j}2 + p{j}3" for j in range(XNT)]) + ");")
    for j in range(NCH):
        w(f"            o{j}0 *= al0; o{j}1 *= al0; o{j}2 *= al1; o{j}3 *= al1;")
    w("")
    w("            // P's fragments by key chunk (n-tile j of the scores = keys 8j .. 8j + 7), two fp16 halves of p 2^14")
    for j in range(XNT):
        for (r, a, b) in ((0, f"p{j}0", f"p{j}1"), (1, f"p{j}2", f"p{j}3")):
            w(f"            float pa{j}{r} = {a} * 16384f, pb{j}{r} = {b} * 16384f, pha{j}{r} = R16(pa{j}{r}), phb{j}{r} = R16(pb{j}{r});")
            w(f"            uint ph{j}{r} = {pack}(pha{j}{r}, phb{j}{r}); uint pl{j}{r} = {pack}(pa{j}{r} - pha{j}{r}, pb{j}{r} - phb{j}{r});")
    w("            // O += P V: ph vh from zero, + pl vh, + ph vl, then an fp32 add")
    for (kind, c) in steps(XNT, sm75):
        w("            {")
        for j in range(NCH):
            w("                {")
            w(f"                int vr = ({8 * j} + g) * {XVT} + {4 * c} + t;")
            if kind == "k16":
                w("                uint vh0 = vth[vr], vh1 = vth[vr + 4], vl0 = vtl[vr], vl1 = vtl[vr + 4];")
                mma3_k16(f"o{j}", [f"ph{c}0", f"ph{c}1", f"ph{c + 1}0", f"ph{c + 1}1"], [f"pl{c}0", f"pl{c}1", f"pl{c + 1}0", f"pl{c + 1}1"],
                         ["vh0", "vh1"], ["vl0", "vl1"], "                ")
            else:
                w("                uint vh0 = vth[vr], vl0 = vtl[vr];")
                mma3_k8(f"o{j}", [f"ph{c}0", f"ph{c}1"], [f"pl{c}0", f"pl{c}1"], "vh0", "vl0", "                ")
            w("                }")
        w("            }")
    w("            Group.Barrier();")
    w("        }")
    w("")
    w("        l0 += Warp.ShuffleXor(l0, 1); l0 += Warp.ShuffleXor(l0, 2);")
    w("        l1 += Warp.ShuffleXor(l1, 1); l1 += Warp.ShuffleXor(l1, 2);")
    w("        float inv0 = (1f / l0) * outScale, inv1 = (1f / l1) * outScale;")
    w(f"        long ob0 = (long)row0 * H * {D} + h * {D}, ob1 = (long)row1 * H * {D} + h * {D};")
    for j in range(NCH):
        w(f"        if (r0ok) {{ O[ob0 + {8 * j} + 2 * t] = o{j}0 * inv0; O[ob0 + {8 * j} + 2 * t + 1] = o{j}1 * inv0; }}")
        w(f"        if (r1ok) {{ O[ob1 + {8 * j} + 2 * t] = o{j}2 * inv1; O[ob1 + {8 * j} + 2 * t + 1] = o{j}3 * inv1; }}")
    w("    }")
    w("")

w("// <auto-generated> by tools/trellis2-harness/reference/gen_mma_attention_widths.py - edit the generator, not this file. </auto-generated>")
w("using ILGPU;")
w("using ILGPU.Algorithms;   // XMath.Exp2")
w("using ILGPU.Runtime;")
w("using ILGPU.Runtime.Cuda;")
w("")
w("namespace SpawnDev.ILGPU.ML.Trellis2;")
w("")
w("using FV = ArrayView1D<float, Stride1D.Dense>;")
w("using UV = ArrayView1D<uint, Stride1D.Dense>;")
w("")
w("/// <summary>")
w(f"/// <see cref=\"MmaAttention.KernelExact\"/> (fp32 accuracy from fp16 hi / lo halves on the tensor cores) at the head widths {' / '.join(str(d) for d in sorted(WIDTHS))}:")
w("/// KernelD{width} for sm_80+, KernelD{width}Sm75 for Turing (m16n8k8 only). Inputs as for KernelExact (KeyMean) but with PER-HEAD scales: Scl[3h + 0 / 1 / 2]")
w("/// (<see cref=\"MaxAbsHeads\"/> of head h's q, centred k and v) and KV split by <see cref=\"SplitPairsHeads\"/> / <see cref=\"SplitPairsHeadsSm75\"/>.")
w("/// </summary>")
w("internal static class MmaAttentionWidths")
w("{")
w(f"    public const int QTile = {QT}, KTile = {XKT}, Threads = {TH};")
w(f"    /// <summary>The head widths with a kernel here.</summary>")
w(f"    public static readonly int[] Widths = {{ {', '.join(str(d) for d in WIDTHS)} }};")
w("")
w("    private static float R16(float x)")
w("    {")
w('        CudaAsm.Emit("{ .reg .f16 r16t; cvt.rn.f16.f32 r16t, %1; cvt.f32.f16 %0, r16t; }", out float r, x);')
w("        return r;")
w("    }")
w("    private static uint Pack16(float lo, float hi)")
w("    {")
w('        CudaAsm.Emit("cvt.rn.f16x2.f32 %0, %1, %2;", out uint d, hi, lo);')
w("        return d;")
w("    }")
w("    // sm_75: no cvt.rn.f16x2.f32 (sm_80+); two round-to-nearest-even conversions packed low / high")
w("    private static uint Pack16Sm75(float lo, float hi)")
w("    {")
w('        CudaAsm.Emit("{ .reg .b16 plo, phi; cvt.rn.f16.f32 plo, %1; cvt.rn.f16.f32 phi, %2; mov.b32 %0, {plo, phi}; }", out uint d, lo, hi);')
w("        return d;")
w("    }")
w("")
w("    /// <summary>The threads <see cref=\"MaxAbsHeads\"/> gives each of H heads of <paramref name=\"n\"/> values: whole warps, no more than there are values.</summary>")
w(f"    public static int MaxAbsThreadsPerHead(int H, long n) => (int)Math.Max(32, Math.Min((n + 31) / 32 * 32, {MAXT} / H / 32 * 32));")
w("    /// <summary>")
w("    /// <see cref=\"MmaAttention.MaxAbs\"/> of every head in one launch: dst[3 h + part] = max |src[r * stride + off + h D + c]| over head h's rows r and columns c (less mean[h D + c] when")
w("    /// <paramref name=\"centre\"/>), as fp32 bits. A warp works for one head. grid = ceil(H * perHead / 256), group = 256, perHead = MaxAbsThreadsPerHead(H, rows * D). Zero dst first.")
w("    /// 12-22: it was three launches a head, 48 for the 16 heads of a vision tower's block.")
w("    /// </summary>")
w("    public static void MaxAbsHeads(FV src, FV mean, UV dst, int part, int rows, int stride, int off, int H, int D, int perHead, int centre)")
w("    {")
w("        int warp = Grid.IdxX * 8 + (Group.IdxX >> 5), lane = Group.IdxX & 31;")
w("        int h = warp % H, first = warp / H * 32 + lane;")
w("        uint m = 0u;")
w("        long n = first < perHead ? (long)rows * D : 0L;   // the last group's threads past the last head's")
w("        for (long x = first; x < n; x += perHead)")
w("        {")
w("            long r = x / D; int c = h * D + (int)(x - r * D);")
w("            float v = src[r * stride + off + c];")
w("            if (centre != 0) v -= mean[c];")
w("            uint b = (uint)Interop.FloatAsInt(v) & 0x7FFFFFFFu;")
w("            m = b > m ? b : m;")
w("        }")
w("        for (int d = 1; d < 32; d <<= 1) { uint o = Warp.ShuffleXor(m, d); m = o > m ? o : m; }")
w("        if (lane == 0) Atomic.Max(ref dst[3 * h + part], m);")
w("    }")
w("")
for (nm, pk) in (("SplitPairsHeads", "Pack16"), ("SplitPairsHeadsSm75", "Pack16Sm75")):
    w(f"    /// <summary><see cref=\"MmaAttention.SplitPairs\"/> with per-head scales: a k (v) column c of head c / D is scaled by Pow2Scale(scl[3 (c / D) + 1 (2)]).")
    w(f"    /// {'Turing: its pack is two cvt.rn.f16.f32 (cvt.rn.f16x2.f32 is sm_80).' if pk.endswith('Sm75') else 'sm_80+.'}</summary>")
    w(f"    public static void {nm}(Index1D p, FV src, UV dst, FV mean, UV scl, int kvStride, int kOff, int vOff, int cols, int Nk, int D)")
    w("    {")
    w("        long e = 2L * p.X;")
    w("        float a = src[e], b = src[e + 1];")
    w("        long rk = e - kOff, rv = e - vOff;")
    w("        int col = rk >= 0 && rk / kvStride < Nk ? (int)(rk % kvStride) : -1;")
    w("        int vcol = rv >= 0 && rv / kvStride < Nk ? (int)(rv % kvStride) : -1;")
    w("        if (col >= 0 && col < cols) { float s = MmaAttention.Pow2Scale(scl[3 * (col / D) + 1]); a = (a - mean[col]) * s; b = (b - mean[col + 1]) * s; }")
    w("        else if (vcol >= 0 && vcol < cols) { float s = MmaAttention.Pow2Scale(scl[3 * (vcol / D) + 2]); a *= s; b *= s; }")
    w("        float ha = R16(a), hb = R16(b);")
    w(f"        dst[e] = {pk}(ha, hb);")
    w(f"        dst[e + 1] = {pk}(a - ha, b - hb);")
    w("    }")
    w("")
w("")
for D in WIDTHS:
    for sm75 in (False, True):
        kernel(D, sm75)
w("}")

open(sys.argv[1], "w", encoding="utf-8", newline="\n").write("\n".join(out) + "\n")
print("wrote", sys.argv[1], len(out), "lines")
