"""Generates SpawnDev.ILGPU.ML.Kernels/Kernels/MmaDirectHeads.Generated.cs.

EDIT THIS FILE, NOT THE OUTPUT:
    py -3.13 tools/llm-bench/gen_mma_direct_heads.py SpawnDev.ILGPU.ML.Kernels/Kernels/MmaDirectHeads.Generated.cs

The attention of a prompt on the f16 tensor cores (gen_mma_flash_prefill.py's docstring has the mathematics) without shared memory and without barriers, for heads of 64, 128, 256 and 512 values:
  - A warp takes 16 rows of one head and walks the keys 16 at a time. It loads the words of the store straight into the fragments: m16n8k16 wants of its A side, for lane (g = lane >> 2, t = lane & 3), row g and g + 8 at
    k = 2 t, 2 t + 1, 2 t + 8, 2 t + 9, and of its B side column g at the same k. Scores: A = queries (row = query, k = value), B = keys (column = key). Values: A = weights (row = query, k = key), B = values
    (column = value 8 c + g, k = key), so a word of the store holds two COLUMNS of one key: two keys' words are repacked with prmt into two columns of two keys.
  - A sum over k may take its terms in any order: a lane reads words 4 t .. 4 t + 3 of each 16 of a key in one load, so step s of the scores has the values 32 (s >> 1) + 4 (s & 1) + 8 t + (0, 1; 2, 3), in keys and queries alike.
  - The next keys are loaded before the values' products run, so their latency is hidden behind these.
  - The sums are rescaled only when a row's largest score rises, which it does a few times at the start of a prompt.
  - Two forms: "Exact" adds up in fp32; the other adds the values up in fp16, as llama.cpp does (ggml-cuda/fattn-mma-f16.cuh, T_C_VKQ: half2, and T_C_KQ: float for the scores, as here), at twice the rate on GeForce cards
    (tools/llm-bench/mma_rate_bench.cs). As there the weights are at most 2^-8, so that sums over many keys stay in range.
  - A warp has registers for 128 values of 16 rows. A wider head is cut into parts of 128: a warp a part takes the same 16 rows. They put their part of the scores into shared memory (nothing else goes through it) and add up
    all parts in the same order, so they go on with the same bits; each then sums its own part of the values. Two places by turns: one barrier for 16 keys.
  - "Eight": the store has 8 bits (GGUFDecodeKVCache.EightBits.cs: 256 codes, then the steps of each 32 as halves, 272 bytes). The 8 values of a load are 8 codes, and a warp's 128 values of a key lie in one such block, so their steps are one load more. A byte c + 128 under
    0x64 is the half 1152 + c: subtracting 1152 and multiplying by the step makes two fp16 values of two codes. From there on the kernels are the same.
The warps of a group that have different rows read the same keys, mostly from the L1 cache.
"""
import sys

MMA = "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};"
MMA8 = "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5}, {%6}, {%7, %8, %9, %10};"
MMAH = "mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0, %1}, {%2, %3, %4, %5}, {%6, %7}, {%8, %9};"
MMAH8 = "mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16 {%0, %1}, {%2, %3}, {%4}, {%5, %6};"
WIDTHS = {64: 4, 128: 4, 256: 4, 512: 8}    # head width -> warps a group
# More warps a group, so that more rows share a read of the keys from the card's L2 cache, do not help (RTX 4070, 1,024 rows behind 3,072 keys, fp16 sums, 2027-01-01): 32 heads of 128 with 4 / 8 / 12 warps 1,036 / 1,335 / 1,136 us,
# 8 heads of 256 with 4 / 8 warps 674 / 918 us.
SHIFT = 256.0    # the weights of the fp16 sums are divided by this

out = []
w = out.append


def mma(turing, half, c, a, b0, b1, ind):
    kind, n, whole, part = ("uint", 2, MMAH, MMAH8) if half else ("float", 4, MMA, MMA8)
    for ops, regs, text in ([((0, 1, 2, 3), (b0, b1), whole)] if not turing else [((0, 1), (b0,), part), ((2, 3), (b1,), part)]):
        w(f'{ind}{{ CudaAsm.Emit("{text}", ' + ", ".join(f"out {kind} d{i}" for i in range(n)) + f", {', '.join(f'{a}{i}' for i in ops)}, {', '.join(regs)}, "
          + ", ".join(f"{c}{i}" for i in range(n)) + "); " + " ".join(f"{c}{i} = d{i};" for i in range(n)) + " }")


def ld4(names, at, off, ind):
    w(f'{ind}{{ CudaAsm.Emit("ld.global.v4.b32 {{%0, %1, %2, %3}}, [%4+{off}];", out uint v0, out uint v1, out uint v2, out uint v3, {at}); ' + " ".join(f"{n} = v{i};" for i, n in enumerate(names)) + " }")


def ld8(names, at, steps, off, step, ind):      # 8 codes at `at` + off and the half number `step` (text) of the four in `steps`0, `steps`1 -> four pairs of halves
    w(f'{ind}{{ CudaAsm.Emit("ld.global.v2.b32 {{%0, %1}}, [%2+{off}];", out uint v0, out uint v1, {at}); uint by = Both({steps}0, {steps}1, {step}); '
      + f"{names[0]} = Codes01(v0, by); {names[1]} = Codes23(v0, by); {names[2]} = Codes01(v1, by); {names[3]} = Codes23(v1, by); }}")


def emit(D, half, turing, eight=False):
    PD, WARPS = min(D, 128), WIDTHS[D]
    DP, SFX, STEPS, K32, V64, COLS = D // PD, "Sm75" if turing else "", PD // 16, PD // 32, PD // 64, PD // 8
    part = f" + part * {PD}" if DP > 1 else ""
    I = "            "
    w(f"    /// <summary>Heads of {D}, the values added up in {'fp16' if half else 'fp32'}{', for sm_75' if turing else ''}. {'K / V in 8 bits. ' if eight else ''}R queries (H heads each) at positions p .. p + R - 1 see the last <paramref name=\"window\"/> keys up to themselves; sc = the scale of the scores times log2(e).</summary>")
    w(f"    public static unsafe void {'Eight' if eight else 'Kernel'}D{D}{'' if half else 'Exact'}{SFX}(FV Q, UV KC, UV VC, FV O, int R, int H, int kvH, int p, int window, float sc)")
    w("    {")
    w(f"        int h = Grid.IdxX % H, hk = h / (H / kvH), lane = Group.IdxX & 31, g = lane >> 2, t = lane & 3, warp = Group.IdxX >> 5, {f"part = warp % {DP}, " if DP > 1 else ""}first = (Grid.IdxX / H * {WARPS // DP} + warp{f" / {DP}" if DP > 1 else ""}) * 16;{"" if DP > 1 else " if (first >= R) return;"}")
    if DP > 1:
        w(f"        var parts = SharedMemory.Allocate<float>({2 * 8 * 32 * WARPS}); int turn = 0, mine = warp / {DP} * {32 * DP} + lane;")
    w(f"        int row0 = first + g, row1 = row0 + 8, pos0 = p + row0, pos1 = p + row1, before0 = pos0 - window, before1 = pos1 - window; bool r0ok = row0 < R, r1ok = row1 < R; long qb0 = ((long)row0 * H + h) * {D}{part}, qb1 = ((long)row1 * H + h) * {D}{part}, step = {f"(long)kvH * {D} / 256 * 272" if eight else f"(long)kvH * {2 * D}"};")
    if DP > 1:      # they meet at barriers, so all walk the keys of all
        w(f"        int top = Grid.IdxX / H * {16 * WARPS // DP}, firstKey = Math.Max(0, p + top - window + 1) / 16 * 16, Nk = p + Math.Min(R, top + {16 * WARPS // DP});")
    else:
        w("        int firstKey = Math.Max(0, p + first - window + 1) / 16 * 16, Nk = p + Math.Min(R, first + 16);")
    for s in range(STEPS):
        for i, (row, add) in enumerate(((0, 0), (1, 0), (0, 2), (1, 2))):
            c = 32 * (s >> 1) + 4 * (s & 1) + add
            w(f"        uint qa{s}{i} = r{row}ok ? Pack{SFX}(Q[qb{row} + {c} + 8 * t], Q[qb{row} + {c + 1} + 8 * t]) : 0u;")
    for n in range(COLS):
        w("        " + (f"uint o{n}0 = 0, o{n}1 = 0;" if half else f"float o{n}0 = 0f, o{n}1 = 0f, o{n}2 = 0f, o{n}3 = 0f;"))
    w("        float m0 = -1e30f, m1 = -1e30f, l0 = 0f, l1 = 0f;")
    w("        uint " + ", ".join(f"k{n}{i} = 0" for n in range(2) for i in range(2 * STEPS)) + ";")
    if eight:
        w(f"        int inRow = hk * {D}{part}, inBlock = inRow & 255; ulong blockAt = (ulong)(inRow >> 8) * 272, stepsAt = blockAt + 256 + (ulong)(inBlock >> 4), keys = (ulong)Unsafe.AsPointer(ref KC[0]) + blockAt + (ulong)(inBlock + 8 * t), values = (ulong)Unsafe.AsPointer(ref VC[0]) + blockAt + (ulong)(inBlock + 8 * g), keySteps = (ulong)Unsafe.AsPointer(ref KC[0]) + stepsAt, valueSteps = (ulong)Unsafe.AsPointer(ref VC[0]) + stepsAt;")
    else: w(f"        ulong keys = (ulong)Unsafe.AsPointer(ref KC[(long)hk * {D // 2}{part.replace("128", "64")} + 4 * t]), values = (ulong)Unsafe.AsPointer(ref VC[(long)hk * {D // 2}{part.replace("128", "64")} + 4 * g]);")

    def steps(name, at, ind):      # of the 128 (64) values of a key that a warp has
        w(f'{ind}uint {name}0, {name}1; ' + (f'{{ CudaAsm.Emit("ld.global.v2.b32 {{%0, %1}}, [%2];", out uint v0, out uint v1, {at}); {name}0 = v0; {name}1 = v1; }}' if PD == 128 else f'{{ CudaAsm.Emit("ld.global.b32 %0, [%1];", out uint v0, {at}); {name}0 = v0; {name}1 = 0; }}'))

    # the keys first .. first + 15 (those that are not there: any that is). 32 values of a key are 16 words, of which a lane needs 4 t .. 4 t + 3
    def load_keys(at, ind):
        for n in range(2):
            w(f"{ind}{{ int key = {at} + {8 * n} + g; if (key >= Nk) key = {at}; ulong at = keys + (ulong)(key * step);")
            if eight: steps("by", "keySteps + (ulong)(key * step)", ind + "  ")
            for c in range(K32):
                names = [f"k{n}{4 * c + i}" for i in range(4)]
                if eight: ld8(names, "at", "by", 32 * c, str(c), ind + "  ")
                else: ld4(names, "at", 64 * c, ind + "  ")
            w(ind + "}")

    load_keys("firstKey", "        ")
    w("        for (int kb = firstKey; kb < Nk; kb += 16)")
    w("        {")
    w(I + "uint " + ", ".join(f"a{y}{c}{i} = 0, b{y}{c}{i} = 0" for y in range(2) for c in range(V64) for i in range(4)) + ";")
    for y in range(2):
        w(f"{I}{{ int even = kb + {8 * y} + 2 * t, odd = even + 1; if (even >= Nk) even = kb; if (odd >= Nk) odd = kb; ulong at = values + (ulong)(even * step), bt = values + (ulong)(odd * step);")
        if eight:
            steps("sa", "valueSteps + (ulong)(even * step)", I + "  "); steps("sb", "valueSteps + (ulong)(odd * step)", I + "  ")
        for c in range(V64):
            for m, at, by in (("a", "at", "sa"), ("b", "bt", "sb")):
                names = [f"{m}{y}{c}{i}" for i in range(4)]
                if eight: ld8(names, at, by, 64 * c, f"{2 * c} + (g >> 2)", I + "  ")
                else: ld4(names, at, 128 * c, I + "  ")
        w(I + "}")
    w(I + "float " + ", ".join(f"s{n}{i} = 0f" for n in range(2) for i in range(4)) + ";")
    for s in range(STEPS):
        for n in range(2):
            mma(turing, False, f"s{n}", f"qa{s}", f"k{n}{2 * s}", f"k{n}{2 * s + 1}", I)
    if DP > 1:
        size = 32 * WARPS
        w(I + " ".join(f"parts[turn + {(4 * n + i) * size} + Group.IdxX] = s{n}{i};" for n in range(2) for i in range(4)))
        w(I + "Group.Barrier();")
        for n in range(2):
            w(I + " ".join(f"s{n}{i} = " + " + ".join(f"parts[turn + {(4 * n + i) * size + 32 * c} + mine]" for c in range(DP)) + ";" for i in range(4)))
        w(f"{I}turn ^= {8 * size};")
    for n in range(2):
        w(f"{I}int kk{n} = kb + {8 * n} + 2 * t; " + " ".join(f"float x{n}{i} = kk{n}{' + 1' if i & 1 else ''} <= pos{i >> 1} && kk{n}{' + 1' if i & 1 else ''} > before{i >> 1} ? s{n}{i} * sc : -1e30f;" for i in range(4)))
    for r in range(2):
        a = 2 * r
        w(f"{I}float mx{r} = MathF.Max(MathF.Max(x0{a}, x0{a + 1}), MathF.Max(x1{a}, x1{a + 1})); mx{r} = MathF.Max(mx{r}, Warp.ShuffleXor(mx{r}, 1)); mx{r} = MathF.Max(mx{r}, Warp.ShuffleXor(mx{r}, 2)); float old{r} = m{r}; m{r} = MathF.Max(m{r}, mx{r});")
    w(I + "if (m0 > old0 || m1 > old1)")
    w(I + "{")
    w(f"{I}    float al0 = XMath.Exp2(old0 - m0), al1 = XMath.Exp2(old1 - m1); l0 *= al0; l1 *= al1;")
    if half:
        w(f"{I}    uint ah0 = Pack{SFX}(al0, al0), ah1 = Pack{SFX}(al1, al1);")
    for n in range(COLS):
        w(f"{I}    " + (f"o{n}0 = Times(o{n}0, ah0); o{n}1 = Times(o{n}1, ah1);" if half else f"o{n}0 *= al0; o{n}1 *= al0; o{n}2 *= al1; o{n}3 *= al1;"))
    w(I + "}")
    for n in range(2):
        w(I + "float " + ", ".join(f"p{n}{i} = x{n}{i} <= -1e29f ? 0f : XMath.Exp2(x{n}{i} - m{i >> 1})" for i in range(4)) + ";")
    for r in range(2):
        w(f"{I}l{r} += " + " + ".join(f"p{n}{i}" for n in range(2) for i in (2 * r, 2 * r + 1)) + ";")
    load_keys("Math.Min(kb + 16, Nk - 1)", I)
    by = f" * {1 / SHIFT!r}f" if half else ""
    w(I + "uint " + ", ".join(f"pa{i} = Pack{SFX}(p{i >> 1}{2 * (i & 1)}{by}, p{i >> 1}{2 * (i & 1) + 1}{by})" for i in range(4)) + ";")
    for c in range(V64):
        for i in range(4):
            for high, sel in ((0, "0x5410"), (1, "0x7632")):
                w(f'{I}{{ CudaAsm.Emit("prmt.b32 %0, %1, %2, {sel};", out uint y0, a0{c}{i}, b0{c}{i}); CudaAsm.Emit("prmt.b32 %0, %1, %2, {sel};", out uint y1, a1{c}{i}, b1{c}{i});')
                mma(turing, half, f"o{8 * c + 2 * i + high}", "pa", "y0", "y1", I + "  ")
                w(I + "}")
    w("        }")
    for r in range(2):
        w(f"        l{r} += Warp.ShuffleXor(l{r}, 1); l{r} += Warp.ShuffleXor(l{r}, 2); float inv{r} = l{r} > 0f ? {f'{SHIFT:.0f}f' if half else '1f'} / l{r} : 0f;")
    # column 2 t (+ 1) of a product is the store's word 4 (2 t) (+ 4) + i: the values 16 t (+ 8) + 2 i (+ 1)
    for c in range(V64):
        for i in range(4):
            for high in range(2):
                n, d = 8 * c + 2 * i + high, 64 * c + 2 * i + high
                for r in range(2):
                    x, y = (f"Low(o{n}{r})", f"High(o{n}{r})") if half else (f"o{n}{2 * r}", f"o{n}{2 * r + 1}")
                    w(f"        if (r{r}ok) {{ O[qb{r} + {d} + 16 * t] = {x} * inv{r}; O[qb{r} + {d + 8} + 16 * t] = {y} * inv{r}; }}")
    w("    }")
    w("")


w("// <auto-generated> by tools/llm-bench/gen_mma_direct_heads.py - edit the generator, not this file. </auto-generated>")
for u in ("ILGPU", "ILGPU.Algorithms", "ILGPU.Runtime", "ILGPU.Runtime.Cuda", "System.Runtime.CompilerServices"):
    w(f"using {u};")
w("""
namespace SpawnDev.ILGPU.ML.Kernels;

using FV = ArrayView1D<float, Stride1D.Dense>;
using UV = ArrayView<uint>;

/// <summary>
/// Causal grouped-query attention of a prompt on CUDA's f16 tensor cores for heads of 64, 128, 256 and 512, with a sliding window and any scale; K / V go from fp16 stores straight into registers.
/// Generated by tools/llm-bench/gen_mma_direct_heads.py (its docstring has the layout).
/// </summary>
internal static class MmaDirectHeads
{
    public static int ThreadsOf(int headDim) => headDim switch { """ + ", ".join(f"{d} => {32 * n}" for d, n in WIDTHS.items()) + """, _ => 0 };
    /// <summary>The rows of one head a group takes; 0: no kernel for this head width.</summary>
    public static int RowsOf(int headDim) => headDim switch { """ + ", ".join(f"{d} => {16 * n // max(1, d // 128)}" for d, n in WIDTHS.items()) + """, _ => 0 };

    private static uint Pack(float lo, float hi) { CudaAsm.Emit("cvt.rn.f16x2.f32 %0, %2, %1;", out uint packed, lo, hi); return packed; }   // %1 -> low half, %2 -> high half
    // sm_75: no cvt.rn.f16x2.f32 (sm_80+)
    private static uint PackSm75(float lo, float hi) { CudaAsm.Emit("{ .reg .b16 plo, phi; cvt.rn.f16.f32 plo, %1; cvt.rn.f16.f32 phi, %2; mov.b32 %0, {plo, phi}; }", out uint packed, lo, hi); return packed; }
    private static uint Times(uint a, uint b) { CudaAsm.Emit("mul.rn.f16x2 %0, %1, %2;", out uint c, a, b); return c; }
    private static float Low(uint a) { CudaAsm.Emit("{ .reg .b16 x, y; mov.b32 {x, y}, %1; cvt.f32.f16 %0, x; }", out float f, a); return f; }
    // four bytes of codes -> their first two, their last two, times `by` (the step, in both halves)
    private static uint Codes01(uint w, uint by) { CudaAsm.Emit("prmt.b32 %0, %1, %2, 0x4140;", out uint x, w ^ 0x80808080u, 0x64646464u); return Times(Minus1152(x), by); }
    private static uint Codes23(uint w, uint by) { CudaAsm.Emit("prmt.b32 %0, %1, %2, 0x4342;", out uint x, w ^ 0x80808080u, 0x64646464u); return Times(Minus1152(x), by); }
    private static uint Minus1152(uint a) { CudaAsm.Emit("{ .reg .b32 less; mov.b32 less, 0xE480E480; add.rn.f16x2 %0, %1, less; }", out uint c, a); return c; }
    // half number i of the four, twice
    private static uint Both(uint low, uint high, int i) { uint pair = (i & 2) == 0 ? low : high, one = (i & 1) == 0 ? pair & 0xFFFFu : pair >> 16; return one | one << 16; }
    private static float High(uint a) { CudaAsm.Emit("{ .reg .b16 x, y; mov.b32 {x, y}, %1; cvt.f32.f16 %0, y; }", out float f, a); return f; }
""")
for width in WIDTHS:
    for old in (False, True):
        for fp16 in (True, False):
            emit(width, fp16, old); emit(width, fp16, old, True)
out[-1] = "}"
open(sys.argv[1], "w", encoding="utf-8", newline="\n").write("\n".join(out) + "\n")
print("wrote", sys.argv[1], len(out), "lines")
