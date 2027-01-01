"""Generates SpawnDev.ILGPU.ML.Kernels/Kernels/MmaFlashHeads.Generated.cs.

EDIT THIS FILE, NOT THE OUTPUT:
    py -3.13 tools/llm-bench/gen_mma_flash_heads.py SpawnDev.ILGPU.ML.Kernels/Kernels/MmaFlashHeads.Generated.cs

gen_mma_flash_prefill.py's attention of a prompt on the f16 tensor cores (its docstring has the mathematics and the fragment layouts) for heads of 64, 128, 256 and 512, with a sliding window and any scale:
Gemma 3 and 4 (256 and 512, window, scale 1), Qwen3.5 (256), Ministral and Mistral (128), Llama 3.2 and SmolLM2 (64).
  - A warp has registers for 128 values of 16 rows. A wider head is cut into parts of 128: DP warps take the same 16 rows, a part each. After the scores, each warp puts those of its part into shared memory (where the
    keys lay, which nobody needs any more) and adds up all parts in the same order, so all DP warps go on with the same bits; each then sums its own part of the values.
  - 48 KB of shared memory hold the keys and the values of a tile, so a tile has 64 keys up to 128 values a head, 32 at 256, 16 at 512, and a group has 128, 64 or 32 rows.
  - Shared: [part][key][PD / 2 + 4 words]: the 4 words more keep the eight rows an ldmatrix reads in eight different banks.
  - Window: a query at position s sees the keys s - window + 1 .. s. A group starts at the tile of the first key its first row sees.
Only the ldmatrix variants: they were the faster ones at 128.
"""
import sys

MMA = "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};"
MMA8 = "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5}, {%6}, {%7, %8, %9, %10};"
LDM4 = "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
LDM4T = "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];"
TH = 256
WIDTHS = {64: 64, 128: 64, 256: 32, 512: 16}   # head width -> keys a tile

out = []
w = out.append


def mma(turing, c, a, b0, b1, ind="                "):
    for ops, regs, text in ([((0, 1, 2, 3), (b0, b1), MMA)] if not turing else [((0, 1), (b0,), MMA8), ((2, 3), (b1,), MMA8)]):
        w(f'{ind}{{ CudaAsm.Emit("{text}",')
        w(f"{ind}    out float d0, out float d1, out float d2, out float d3, {', '.join(f'{a}{i}' for i in ops)}, {', '.join(regs)}, {c}0, {c}1, {c}2, {c}3); {c}0 = d0; {c}1 = d1; {c}2 = d2; {c}3 = d3; }}")


def tree(names):
    while len(names) > 1:
        names = [f"MathF.Max({names[i]}, {names[i + 1]})" if i + 1 < len(names) else names[i] for i in range(0, len(names), 2)]
    return names[0]


def emit(D, turing):
    KT, PD = WIDTHS[D], min(D, 128)
    DP, HALF, PW, STR = D // PD, D // 2, PD // 2, PD // 2 + 4
    QT, NT, SFX = 16 * (TH // 32) // DP, KT // 8, "Sm75" if turing else ""
    NR = KT * HALF // TH                          # words of K, and of V, a thread brings each tile
    assert KT * HALF % TH == 0
    PS = PW.bit_length() - 1                      # log2 of a part's words
    w(f"    /// <summary>Heads of {D}: grid = ceil(R / {QT}) * H, group = {TH}. q and att [R, H, {D}] fp32; kc / vc: key j of K/V head hk at word (j * kvH + hk) * {HALF}; the rows stand at positions p .. p + R - 1 and see")
    w(f"    /// the last <paramref name=\"window\"/> keys up to themselves; sc = the scale of the scores times log2(e).{' For sm_75.' if turing else ''}</summary>")
    w(f"    public static unsafe void KernelD{D}{SFX}(FV Q, UV KC, UV VC, FV O, int R, int H, int kvH, int p, int window, float sc)")
    w("    {")
    w("        int qTile = Grid.IdxX / H, h = Grid.IdxX % H, hk = h / (H / kvH);")
    w("        int tid = Group.IdxX, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;")
    if DP > 1:
        w(f"        int block = warp / {DP}, part = warp % {DP};")
    else:
        w("        int block = warp, part = 0;")
    w(f"        var ks = SharedMemory.Allocate<uint>({DP * KT * STR}); var vs = SharedMemory.Allocate<uint>({DP * KT * STR});")
    w(f"        int lB = part * {KT * STR} + ((lane & 7) + ((lane >> 4) << 3)) * {STR} + ((lane >> 3) & 1) * 4;   // ldmatrix B pair (K: n = key, k = dim)")
    w(f"        int lT = part * {KT * STR} + ((lane & 7) + ((lane >> 3) & 1) * 8) * {STR} + (lane >> 4) * 4;        // ldmatrix.trans B pair (V: k = key, n = dim)")
    w(f"        int row0 = qTile * {QT} + block * 16 + g, row1 = row0 + 8, pos0 = p + row0, pos1 = p + row1, before0 = pos0 - window, before1 = pos1 - window;")
    w(f"        int firstKey = Math.Max(0, p + qTile * {QT} - window + 1) / {KT} * {KT}, Nk = p + Math.Min(R, qTile * {QT} + {QT});       // the keys this group's rows see")
    w(f"        long qb0 = ((long)row0 * H + h) * {D} + part * {PD}, qb1 = ((long)row1 * H + h) * {D} + part * {PD};")
    w(f"        bool r0ok = row0 < R, r1ok = row1 < R; int kvW = kvH * {HALF};")
    for s in range(PD // 16):
        for i, (row, add) in enumerate((("0", 0), ("1", 0), ("0", 8), ("1", 8))):
            c = 16 * s + add
            w(f"        uint qa{s}{i} = r{row}ok ? Pack{SFX}(Q[qb{row} + {c} + 2 * t], Q[qb{row} + {c + 1} + 2 * t]) : 0u;")
    for j in range(PD // 8):
        w(f"        float o{j}0 = 0f, o{j}1 = 0f, o{j}2 = 0f, o{j}3 = 0f;")
    w("        float m0 = -1e30f, m1 = -1e30f, l0 = 0f, l1 = 0f;")
    w("        // the next tile's K / V words are fetched into registers while this tile computes")
    for i in range(NR):
        w(f"        uint kr{i}, vr{i};")

    def loads(first, ind):
        for i in range(NR):
            w(f"{ind}{{ int idx = {i * TH} + tid, key = {first} + idx / {HALF}; bool there = key < Nk; long at = (long)key * kvW + hk * {HALF} + idx % {HALF}; kr{i} = there ? KC[at] : 0u; vr{i} = there ? VC[at] : 0u; }}")

    loads("firstKey", "        ")
    w(f"        for (int kb = firstKey; kb < Nk; kb += {KT})")
    w("        {")
    for i in range(NR):
        w(f"            {{ int idx = {i * TH} + tid, word = idx % {HALF}, to = ((word >> {PS}) * {KT} + idx / {HALF}) * {STR} + (word & {PW - 1}); ks[to] = kr{i}; vs[to] = vr{i}; }}")
    w("            Group.Barrier();")
    loads(f"kb + {KT}", "            ")
    for j in range(NT):
        w(f"            float s{j}0 = 0f, s{j}1 = 0f, s{j}2 = 0f, s{j}3 = 0f;")
    for s16 in range(PD // 16):
        w("            {")
        for n in range(KT // 16):
            w(f'                CudaAsm.Emit("{LDM4}", out uint kb{2 * n}0, out uint kb{2 * n}1, out uint kb{2 * n + 1}0, out uint kb{2 * n + 1}1, (ulong)Unsafe.AsPointer(ref ks[lB + {n * 16 * STR + s16 * 8}]));')
        for j in range(NT):
            mma(turing, f"s{j}", f"qa{s16}", f"kb{j}0", f"kb{j}1")
        w("            }")
    if DP > 1:
        w("            // the scores of the head's parts, added up in the same order by all warps that share these rows")
        w("            Group.Barrier();")
        for j in range(NT):
            w("            " + " ".join(f"ks[{(4 * j + i) * TH} + tid] = Interop.FloatAsInt(s{j}{i});" for i in range(4)))
        w("            Group.Barrier();")
        w(f"            int mine = block * {DP * 32} + lane;")
        for j in range(NT):
            for i in range(4):
                w(f"            s{j}{i} = " + " + ".join(f"Interop.IntAsFloat(ks[{(4 * j + i) * TH + c * 32} + mine])" for c in range(DP)) + ";")
    w("            // online softmax in the log2 domain; a key past its row's position, or before its window, is masked")
    for j in range(NT):
        w(f"            int kk{j} = kb + {8 * j} + 2 * t;")
        for i, r in ((0, 0), (1, 0), (2, 1), (3, 1)):
            k = f"kk{j}" + (" + 1" if i & 1 else "")
            w(f"            float x{j}{i} = {k} <= pos{r} && {k} > before{r} ? s{j}{i} * sc : -1e30f;")
    for r in (0, 1):
        w(f"            float mx{r} = {tree([f'x{j}{i}' for j in range(NT) for i in (2 * r, 2 * r + 1)])};")
        w(f"            mx{r} = MathF.Max(mx{r}, Warp.ShuffleXor(mx{r}, 1)); mx{r} = MathF.Max(mx{r}, Warp.ShuffleXor(mx{r}, 2));")
        w(f"            float mn{r} = MathF.Max(m{r}, mx{r}), al{r} = XMath.Exp2(m{r} - mn{r}); m{r} = mn{r};")
    for j in range(NT):
        w("            float " + ", ".join(f"p{j}{i} = x{j}{i} <= -1e29f ? 0f : XMath.Exp2(x{j}{i} - mn{i >> 1})" for i in range(4)) + ";")
    for r in (0, 1):
        w(f"            l{r} = l{r} * al{r} + ({' + '.join(f'p{j}{i}' for j in range(NT) for i in (2 * r, 2 * r + 1))});")
    for j in range(PD // 8):
        w(f"            o{j}0 *= al0; o{j}1 *= al0; o{j}2 *= al1; o{j}3 *= al1;")
    w("            // O += P V : the score C fragments are the P A-fragments (n-tiles 2s and 2s+1 form one k16 step)")
    for s in range(KT // 16):
        w("            {")
        w("                uint " + ", ".join(f"pa{i} = Pack{SFX}(p{2 * s + (i >> 1)}{2 * (i & 1)}, p{2 * s + (i >> 1)}{2 * (i & 1) + 1})" for i in range(4)) + ";")
        for n in range(PD // 16):
            w(f'                CudaAsm.Emit("{LDM4T}", out uint vb{2 * n}0, out uint vb{2 * n}1, out uint vb{2 * n + 1}0, out uint vb{2 * n + 1}1, (ulong)Unsafe.AsPointer(ref vs[lT + {s * 16 * STR + n * 8}]));')
            mma(turing, f"o{2 * n}", "pa", f"vb{2 * n}0", f"vb{2 * n}1")
            mma(turing, f"o{2 * n + 1}", "pa", f"vb{2 * n + 1}0", f"vb{2 * n + 1}1")
        w("            }")
    w("            Group.Barrier();")
    w("        }")
    for r in (0, 1):
        w(f"        l{r} += Warp.ShuffleXor(l{r}, 1); l{r} += Warp.ShuffleXor(l{r}, 2); float inv{r} = l{r} > 0f ? 1f / l{r} : 0f;")
    for j in range(PD // 8):
        for r in (0, 1):
            w(f"        if (r{r}ok) {{ O[qb{r} + {8 * j} + 2 * t] = o{j}{2 * r} * inv{r}; O[qb{r} + {8 * j + 1} + 2 * t] = o{j}{2 * r + 1} * inv{r}; }}")
    w("    }")
    w("")


w("// <auto-generated> by tools/llm-bench/gen_mma_flash_heads.py - edit the generator, not this file. </auto-generated>")
for u in ("ILGPU", "ILGPU.Algorithms", "ILGPU.Runtime", "ILGPU.Runtime.Cuda", "System.Runtime.CompilerServices"):
    w(f"using {u};")
w("""
namespace SpawnDev.ILGPU.ML.Kernels;

using FV = ArrayView1D<float, Stride1D.Dense>;
using UV = ArrayView<uint>;

/// <summary>
/// Causal grouped-query attention of a prompt on CUDA's f16 tensor cores for heads of 64, 128, 256 and 512, with a sliding window and any scale; K / V are read from fp16 stores. Generated by
/// tools/llm-bench/gen_mma_flash_heads.py (its docstring has the layout).
/// </summary>
internal static class MmaFlashHeads
{
    public const int Threads = 256;
    /// <summary>The rows of one head a group takes; 0: no kernel for this head width.</summary>
    public static int RowsOf(int headDim) => headDim switch { """ + ", ".join(f"{d} => {128 // max(1, d // 128)}" for d in WIDTHS) + """, _ => 0 };

    private static uint Pack(float lo, float hi)
    {
        CudaAsm.Emit("cvt.rn.f16x2.f32 %0, %2, %1;", out uint packed, lo, hi);   // %1 -> low half, %2 -> high half
        return packed;
    }

    // sm_75: no cvt.rn.f16x2.f32 (sm_80+); two round-to-nearest-even conversions packed low / high
    private static uint PackSm75(float lo, float hi)
    {
        CudaAsm.Emit("{ .reg .b16 plo, phi; cvt.rn.f16.f32 plo, %1; cvt.rn.f16.f32 phi, %2; mov.b32 %0, {plo, phi}; }", out uint packed, lo, hi);
        return packed;
    }
""")
for width in WIDTHS:
    for old in (False, True):
        emit(width, old)
out[-1] = "}"
open(sys.argv[1], "w", encoding="utf-8", newline="\n").write("\n".join(out) + "\n")
print("wrote", sys.argv[1], len(out), "lines")
