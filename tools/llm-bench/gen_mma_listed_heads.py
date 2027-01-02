"""Generates SpawnDev.ILGPU.ML.Kernels/Kernels/MmaListedHeads.Generated.cs.

EDIT THIS FILE, NOT THE OUTPUT:
    py -3.13 tools/llm-bench/gen_mma_listed_heads.py SpawnDev.ILGPU.ML.Kernels/Kernels/MmaListedHeads.Generated.cs

A prompt's attention over a list of key blocks (Qwen4's sparse attention) on the f16 tensor cores. gen_mma_direct_heads.py has the mathematics and the fragment layouts; here every query has keys of its own:
  - The heads of ONE position that share a K/V head (8 in Qwen4) read the same keys. They are the rows of a product, where a dense prompt has the positions of one head: a key is read once for all of them. Before, each head of each
    position read its 2,051 keys alone.
  - m16n8k16 has 16 rows, and only 8 are used: the products are not what this waits for, the memory is. The others are zeros that no register holds.
  - Key i of a position: the listed blocks in their order, then the unfinished block it stands in (FusedAttentionKernel.ListedKeys). Its step count is known, so no score is computed twice and none looks ahead.
  - A warp has registers for 128 values of a head, so two warps take the 256 of one; they add up their parts of the scores in shared memory (two places by turns: one barrier for 16 keys).
  - The values are added up in fp32.
"""
import sys

MMA = "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};"
MMA8 = "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5}, {%6}, {%7, %8, %9, %10};"
D, PD, DP, WARPS = 256, 128, 2, 4      # head width, a warp's part of it, parts, warps a group
STEPS, K32, V64, COLS, UNITS = PD // 16, PD // 32, PD // 64, PD // 8, WARPS // DP

out = []
w = out.append


def mma(turing, c, a0, a1, b0, b1, ind):       # rows 8 .. 15: zeros go in, and what comes out is dropped
    for a, b, text in ([((a0, "none", a1, "none"), (b0, b1), MMA)] if not turing else [((a0, "none"), (b0,), MMA8), ((a1, "none"), (b1,), MMA8)]):
        w(f'{ind}{{ CudaAsm.Emit("{text}", out float d0, out float d1, out float d2, out float d3, {", ".join(a)}, {", ".join(b)}, {c}0, {c}1, zero, zero); {c}0 = d0; {c}1 = d1; }}')


def ld4(names, at, off, ind):
    w(f'{ind}{{ CudaAsm.Emit("ld.global.v4.b32 {{%0, %1, %2, %3}}, [%4+{off}];", out uint v0, out uint v1, out uint v2, out uint v3, {at}); ' + " ".join(f"{n} = v{i};" for i, n in enumerate(names)) + " }")


def emit(turing):
    SFX, I = "Sm75" if turing else "", "            "
    w(f"    /// <summary>Heads of {D}{', for sm_75' if turing else ''}. R positions p .. p + R - 1 with H heads each, of which H / kvH (at most 8) share keys and values; list [R, budget]: the blocks of 2^shift keys each position sees, ascending; sc = the scale of the scores times log2(e).</summary>")
    w(f"    public static unsafe void KernelD{D}{SFX}(FV Q, UV KC, UV VC, FV O, FV list, int R, int H, int kvH, int p, int budget, int shift, float sc)")
    w("    {")
    w(f"        int lane = Group.IdxX & 31, g = lane >> 2, t = lane & 3, warp = Group.IdxX >> 5, part = warp % {DP}, unit = Grid.IdxX * {UNITS} + warp / {DP}, share = H / kvH;")
    w(f"        var parts = SharedMemory.Allocate<float>({2 * 4 * 32 * WARPS}); int turn = 0, mine = warp / {DP} * {32 * DP} + lane;")
    w("        int row = Math.Min(unit / kvH, R - 1), hk = unit % kvH, pos = p + row, mask = (1 << shift) - 1; bool ok = unit < R * kvH && g < share;")
    w(f"        long qb = ((long)row * H + hk * share + g) * {D} + part * {PD}, step = (long)kvH * {2 * D}, listed = (long)row * budget;")
    w("        int own = (pos + 1) >> shift, blocks = Math.Min(budget, own), N = Count(pos, budget, shift);")
    w(f"        int top = Math.Max(Count(p + Math.Min(Grid.IdxX * {UNITS} / kvH, R - 1), budget, shift), Count(p + Math.Min((Grid.IdxX * {UNITS} + {UNITS - 1}) / kvH, R - 1), budget, shift));     // the warps of a group meet at barriers")
    w("        uint none = (uint)(Grid.IdxX >> 31); float zero = Interop.IntAsFloat(none);      // 0 in a register: the tensor cores take no constants")
    for s in range(STEPS):
        for i, add in enumerate((0, 2)):
            c = 32 * (s >> 1) + 4 * (s & 1) + add
            w(f"        uint qa{s}{i} = ok ? Pack{SFX}(Q[qb + {c} + 8 * t], Q[qb + {c + 1} + 8 * t]) : 0u;")
    for n in range(COLS):
        w(f"        float o{n}0 = 0f, o{n}1 = 0f;")
    w("        float m = -1e30f, l = 0f;")
    w("        uint " + ", ".join(f"k{n}{i} = 0" for n in range(2) for i in range(2 * STEPS)) + ";")
    w(f"        ulong keys = (ulong)Unsafe.AsPointer(ref KC[(long)hk * {D // 2} + part * {PD // 2} + 4 * t]), values = (ulong)Unsafe.AsPointer(ref VC[(long)hk * {D // 2} + part * {PD // 2} + 4 * g]);")

    def key(name, i):       # the slot of the position's key number i; those behind its last: its first one, whose score is dropped. Whatever the list holds (NaN), no key is past the position
        return f"int {name}i = {i} < N ? {i} : 0, {name}b = {name}i >> shift, {name} = ((({name}b < blocks ? Math.Min(Math.Max((int)list[listed + {name}b], 0), own - 1) : own)) << shift) + ({name}i & mask);"

    def load_keys(at, ind):
        for n in range(2):
            w(f"{ind}{{ {key('key', f'({at} + {8 * n} + g)')} ulong at = keys + (ulong)(key * step);")
            for c in range(K32):
                ld4([f"k{n}{4 * c + i}" for i in range(4)], "at", 64 * c, ind + "  ")
            w(ind + "}")

    load_keys("0", "        ")
    w("        for (int kb = 0; kb < top; kb += 16)")
    w("        {")
    w(I + "uint " + ", ".join(f"a{y}{c}{i} = 0, b{y}{c}{i} = 0" for y in range(2) for c in range(V64) for i in range(4)) + ";")
    for y in range(2):
        w(f"{I}{{ {key('even', f'(kb + {8 * y} + 2 * t)')} {key('odd', f'(kb + {8 * y + 1} + 2 * t)')} ulong at = values + (ulong)(even * step), bt = values + (ulong)(odd * step);")
        for c in range(V64):
            for m, at in (("a", "at"), ("b", "bt")):
                ld4([f"{m}{y}{c}{i}" for i in range(4)], at, 128 * c, I + "  ")
        w(I + "}")
    w(I + "float s00 = 0f, s01 = 0f, s10 = 0f, s11 = 0f;")
    for s in range(STEPS):
        for n in range(2):
            mma(turing, f"s{n}", f"qa{s}0", f"qa{s}1", f"k{n}{2 * s}", f"k{n}{2 * s + 1}", I)
    size = 32 * WARPS
    w(I + " ".join(f"parts[turn + {(2 * n + i) * size} + Group.IdxX] = s{n}{i};" for n in range(2) for i in range(2)))
    w(I + "Group.Barrier();")
    w(I + " ".join(f"s{n}{i} = " + " + ".join(f"parts[turn + {(2 * n + i) * size + 32 * c} + mine]" for c in range(DP)) + ";" for n in range(2) for i in range(2)))
    w(f"{I}turn ^= {4 * size};")
    w(f"{I}int kk = kb + 2 * t; " + " ".join(f"float x{n}{i} = kk + {8 * n + i} < N ? s{n}{i} * sc : -1e30f;" for n in range(2) for i in range(2)))
    w(I + "float mx = MathF.Max(MathF.Max(x00, x01), MathF.Max(x10, x11)); mx = MathF.Max(mx, Warp.ShuffleXor(mx, 1)); mx = MathF.Max(mx, Warp.ShuffleXor(mx, 2)); float old = m; m = MathF.Max(m, mx);")
    w(I + "if (m > old)")
    w(I + "{")
    w(I + "    float al = XMath.Exp2(old - m); l *= al;")
    for n in range(COLS):
        w(f"{I}    o{n}0 *= al; o{n}1 *= al;")
    w(I + "}")
    w(I + "float " + ", ".join(f"p{n}{i} = x{n}{i} <= -1e29f ? 0f : XMath.Exp2(x{n}{i} - m)" for n in range(2) for i in range(2)) + ";")
    w(I + "l += p00 + p01 + p10 + p11;")
    load_keys("kb + 16", I)
    w(I + f"uint pa0 = Pack{SFX}(p00, p01), pa1 = Pack{SFX}(p10, p11);")
    for c in range(V64):
        for i in range(4):
            for high, sel in ((0, "0x5410"), (1, "0x7632")):
                w(f'{I}{{ CudaAsm.Emit("prmt.b32 %0, %1, %2, {sel};", out uint y0, a0{c}{i}, b0{c}{i}); CudaAsm.Emit("prmt.b32 %0, %1, %2, {sel};", out uint y1, a1{c}{i}, b1{c}{i});')
                mma(turing, f"o{8 * c + 2 * i + high}", "pa0", "pa1", "y0", "y1", I + "  ")
                w(I + "}")
    w("        }")
    w("        l += Warp.ShuffleXor(l, 1); l += Warp.ShuffleXor(l, 2); float inv = l > 0f ? 1f / l : 0f;")
    for c in range(V64):
        for i in range(4):
            for high in range(2):
                n, d = 8 * c + 2 * i + high, 64 * c + 2 * i + high
                w(f"        if (ok) {{ O[qb + {d} + 16 * t] = o{n}0 * inv; O[qb + {d + 8} + 16 * t] = o{n}1 * inv; }}")
    w("    }")
    w("")


w("// <auto-generated> by tools/llm-bench/gen_mma_listed_heads.py - edit the generator, not this file. </auto-generated>")
for u in ("ILGPU", "ILGPU.Algorithms", "ILGPU.Runtime", "ILGPU.Runtime.Cuda", "System.Runtime.CompilerServices"):
    w(f"using {u};")
w(f"""
namespace SpawnDev.ILGPU.ML.Kernels;

using FV = ArrayView1D<float, Stride1D.Dense>;
using UV = ArrayView<uint>;

/// <summary>
/// A prompt's attention over a list of key blocks (Qwen4) on CUDA's f16 tensor cores, for heads of {D}; K / V go from fp16 stores straight into registers, once for all heads that share them.
/// Generated by tools/llm-bench/gen_mma_listed_heads.py (its docstring has the layout).
/// </summary>
internal static class MmaListedHeads
{{
    /// <summary>A group: so many threads, and so many pairs of a position and a K/V head.</summary>
    public const int HeadDim = {D}, Threads = {32 * WARPS}, Units = {UNITS}, MostSharing = 8;

    /// <summary>How many keys a position sees: its listed blocks, and the unfinished one it stands in.</summary>
    private static int Count(int pos, int budget, int shift) => (Math.Min(budget, (pos + 1) >> shift) << shift) + ((pos + 1) & ((1 << shift) - 1));
    private static uint Pack(float lo, float hi) {{ CudaAsm.Emit("cvt.rn.f16x2.f32 %0, %2, %1;", out uint packed, lo, hi); return packed; }}   // %1 -> low half, %2 -> high half
    // sm_75: no cvt.rn.f16x2.f32 (sm_80+)
    private static uint PackSm75(float lo, float hi) {{ CudaAsm.Emit("{{ .reg .b16 plo, phi; cvt.rn.f16.f32 plo, %1; cvt.rn.f16.f32 phi, %2; mov.b32 %0, {{plo, phi}}; }}", out uint packed, lo, hi); return packed; }}
""")
for old in (False, True):
    emit(old)
out[-1] = "}"
open(sys.argv[1], "w", encoding="utf-8", newline="\n").write("\n".join(out) + "\n")
print("wrote", sys.argv[1], len(out), "lines")
