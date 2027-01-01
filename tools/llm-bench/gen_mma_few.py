"""Generates SpawnDev.ILGPU.ML.Kernels/Kernels/MmaFew.Generated.cs.

EDIT THIS FILE, NOT THE OUTPUT:
    py -3.13 tools/llm-bench/gen_mma_few.py SpawnDev.ILGPU.ML.Kernels/Kernels/MmaFew.Generated.cs

A short prompt's rows (9 to 32, over Q4_K to 64) times Q4_K or Q6_K on the integer tensor cores (CUDA sm_80+). So few rows wait for the weights, not for the cores, so what counts is that each weight is read once and that enough of them are under way. The idea is that of
llama.cpp's mul_mat_q_few (ggml-cuda/mmq-few.cu, MIT licence), on our own layouts:
  - a group has 16 columns of the product (rows of the matrix) and all rows of the prompt. Its warps share K: a warp takes every W-th stage of U x 256 weights;
  - the weights go as they lie in the file from card memory into a ring of S stages in shared memory (cp.async), 16 bytes a thread, lines side by side, and take no registers on their way;
  - in m16n8k32 the weights are the A side (16 columns of the product), eight rows of the prompt the B side. The rounded rows are those of MmaS8Gemm.S8Q4KRows (FusedDequantMatMul.QuantizeRows8Impl, paired): what a thread takes there of 16 rows are here its B fragments of
    the rows 0 .. 7 and 8 .. 15. A thread's own two columns have their header in the ring: no table of scales, no exchange inside the warp;
  - the minima are a product of their own, m16n8k8 in fp16 with fp32 sums for 256 weights; the integer sums start at the bits of 1.5 x 2^23 and need no conversion (both as in S8Q4KRows);
  - a block of 32 values of the rows is loaded 64 values ahead: 256 ahead filled all registers, and the kernels spilled (24 rows: 99 registers for the rows alone);
  - at the end the first warp adds up what the others have;
  - the fewer warps a group has, the more of them fit in a core: one warp that goes through all of K alone is the fastest for most matrices (gate and up of 3072 -> 2 x 8192, 32 rows, 1 / 2 / 4 warps: 77 / 86 / 106 us), two or four for long rows
    (FusedDequantMatMul.FewParts);
  - 33 to 64 rows: the warps of a group fill and read one ring together and share the rows, not K: three warps of 16 rows or two of 32 (SPLIT). Each weight is still read once, but unpacked by every warp: Q6_K, where that is most of the work, was 11 to 25 % slower than
    MmaS8Gemm's tiles in every form. A second group for the rows 32 .. 63, which finds the weights in the L2 cache, was slower for both;
  - Q4_0: eight blocks of 18 bytes lie where Q4_K has one of 144, so the ring is the same; a thread's word of a block holds its weights 4t .. 4t + 3 and, in the high nibbles, 16 + 4t on, which is the order of the rows for Q6_K (not paired). No minima;
  - gate and up are two matrices in one launch, a kernel of its own multiplies their results. With both in a group of eight warps a core has room for one group, with four for three: 24 rows of 3072 -> 2 x 8192 took 101 us (RTX 4070).
"""
import sys

out = []
w = out.append
mma8 = "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5}, {%6}, {%7, %8, %9, %10};"
mma32f = "{ .reg .s32 z; mov.s32 z, 1262485504; mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {z, z, z, z}; }"
mma16f = "{ .reg .s32 z; mov.s32 z, 1262485504; mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 {%0, %1, %2, %3}, {%4, %5}, {%6}, {z, z, z, z}; }"
MOVED = "-12582912f"


def rows(ncg, ks, off, ind, base=""):       # the rounded rows of 32 values and their steps, `off` blocks of 32 behind the addresses a and s
    tiles = (ncg + 1) // 2
    for m in range(tiles):
        if m * 2 + 1 < ncg:
            w(f'{ind}{{ CudaAsm.Emit("ld.global.v4.b32 {{%0, %1, %2, %3}}, [%4+{off * 2048 + m * 512}];", out uint v0, out uint v1, out uint v2, out uint v3, a{base}); b{ks}{2 * m}0 = v0; b{ks}{2 * m + 1}0 = v1; b{ks}{2 * m}1 = v2; b{ks}{2 * m + 1}1 = v3; }}')
        else:
            w(f'{ind}{{ CudaAsm.Emit("ld.global.v4.b32 {{%0, %1, %2, %3}}, [%4+{off * 2048 + m * 512}];", out uint v0, out uint v1, out uint v2, out uint v3, a{base}); b{ks}{2 * m}0 = v0; b{ks}{2 * m}1 = v2; }}')
    for c in range(ncg):
        w(f'{ind}{{ CudaAsm.Emit("ld.global.v2.f32 {{%0, %1}}, [%2+{off * 256 + c * 32}];", out float v0, out float v1, s{base}); d{ks}{c}0 = v0; d{ks}{c}1 = v1; }}')


def results(two, ncg, W=1):
    at = "second * M * (long)N + " if two else ""
    if W > 1:
        w('        CudaAsm.Emit("cp.async.wait_group 0;");')
    else:
        w('        CudaAsm.Emit("cp.async.wait_group 0;"); Group.Barrier();')
        n = 4 * ncg; names = [f"c{c}{i}" for c in range(ncg) for i in range(4)]
        w(f"        if (warp > 0) {{ int to = (warp - 1) * {32 * n} + lane; " + " ".join(f"shared[to + {32 * i}] = {x};" for i, x in enumerate(names)) + " }")
        w("        Group.Barrier(); if (warp > 0) return;")
        w(f"        for (int o = 1; o < parts; o++) {{ int at = (o - 1) * {32 * n} + lane; " + " ".join(f"{x} += shared[at + {32 * i}];" for i, x in enumerate(names)) + " }")
    w("        int f0 = first + g, f1 = f0 + 8;")
    for c in range(ncg):
        for e in range(2):
            w(f"        {{ int m = {f'warp * {8 * ncg} + ' if W > 1 else ''}{8 * c + e} + 2 * t; if (m < M) {{ float by = up[m]; if (f0 < N) C[{at}(long)m * N + f0] = c{c}{e} * by; if (f1 < N) C[{at}(long)m * N + f1] = c{c}{2 + e} * by; }} }}")
    w("    }")
    w("")


def few(two, ncg, U, S, W=1, zero=False):          # zero: Q4_0, eight blocks of 18 bytes in the place of one of 144
    who, together = ("chunk", "Group") if W > 1 else ("lane", "Warp"); mine = lambda a: f"warp * {ncg // 2 * a} + " if W > 1 else ""
    tiles, lines = (ncg + 1) // 2, 9 * U            # 16-row tiles of the rounded rows; lines of 16 bytes of a column in a stage
    copies = (16 * lines + 32 * W - 1) // (32 * W)  # of a thread for a stage
    name = f"{'Q40' if zero else 'Q4K'}Rows{8 * ncg * W}" + ("OfTwo" if two else "")
    w(f"    /// <summary>{'Q4_0: ' if zero else ''}Up to {8 * ncg * W} rows, stages of {256 * U} weights, {S} of them{'; two matrices of the same shape, the second one behind the first in the grid and its results behind those of the first' if two else ''}. grid = columns / 16, group = 32 x parts threads, <see cref=\"SharedOf{8 * ncg}\"/> of shared memory a warp.</summary>")
    w(f"    public static unsafe void {name}(ArrayView<W16> A, FV S, ArrayView<uint> Z, FV up, ArrayView<W16> Wg, " + ("ArrayView<W16> Wu, " if two else "") + "FV C, int M, int K, int N, int parts)")
    w("    {")
    w("        int warp = Group.IdxX >> 5, lane = Group.IdxX & 31, g = lane >> 2, t = lane & 3, units = K >> 8, " + ("columns = (N + 15) >> 4, second = Grid.IdxX / columns, first = (Grid.IdxX - second * columns) * 16" if two else "first = Grid.IdxX * 16") + "; var shared = SharedMemory.GetDynamic<float>();")
    w(f"        ulong ring = (ulong)Unsafe.AsPointer(ref shared[{'0' if W > 1 else f'warp * {S * 16 * lines * 4}'}]);" + (f" int chunk = warp * 32 + lane;" if W > 1 else ""))
    w("        ulong weights = (ulong)Unsafe.AsPointer(ref " + ("(second == 0 ? Wg : Wu)" if two else "Wg") + "[0]); long rowBytes = units * 144L;")
    w("        " + " ".join(f"ulong from{i} = weights + (ulong)(Math.Min(first + ({who} + {32 * W * i}) / {lines}, N - 1) * rowBytes + ({who} + {32 * W * i}) % {lines} * 16);" for i in range(copies)))
    w(f"        ulong pA = (ulong)Unsafe.AsPointer(ref A[{mine(32)}lane]), pS = (ulong)Unsafe.AsPointer(ref S[{mine(16)}2 * t]), pZ = (ulong)Unsafe.AsPointer(ref Z[{mine(128)}lane * 4]), own = ring + (ulong)(g * {lines * 16});")

    def copy(stage, unit, ind):
        w(f"{ind}{{ ulong to = ring + (ulong)({stage} * {16 * lines * 16} + {who} * 16), on = (ulong)({unit} * 144);")
        for i in range(copies):
            c = "" if 32 * W * (i + 1) <= 16 * lines else f"if ({who} < {16 * lines - 32 * W * i}) "
            w(f'{ind}  {c}CudaAsm.Emit("cp.async.cg.shared.global [%0], [%1], 16;", to + {512 * W * i}, from{i} + on);')
        w(f"{ind}}}")

    def sums(unit, ind):            # the sums of the eight blocks of 32
        if zero: return
        w(f"{ind}{{ int at = {unit}; ulong z = pZ + (ulong)((at >> 1) * 2048); bool odd = (at & 1) != 0;")
        for m in range(tiles):
            w(f'{ind}  {{ CudaAsm.Emit("ld.global.v4.b32 {{%0, %1, %2, %3}}, [%4+{m * 512}];", out uint v0, out uint v1, out uint v2, out uint v3, z); z{2 * m} = odd ? v2 : v0;' + (f" z{2 * m + 1} = odd ? v3 : v1;" if 2 * m + 1 < ncg else "") + " }")
        w(f"{ind}}}")

    w("        uint " + ", ".join(f"b{ks}{c}{e} = 0" for ks in range(2) for c in range(ncg) for e in range(2)) + ("" if zero else ", " + ", ".join(f"z{c} = 0" for c in range(ncg))) + ";")
    w("        float " + ", ".join(f"d{ks}{c}{e} = 0f" for ks in range(2) for c in range(ncg) for e in range(2)) + ";")
    for c in range(ncg): w("        float " + ", ".join(f"c{c}{i} = 0f" for i in range(4)) + ";")
    w(f"        int begin = {'0' if W > 1 else f'warp * {U}'}, stride = {U if W > 1 else f'parts * {U}'};")
    for s in range(S - 1):
        w(f"        if (begin + {s} * stride < units)"); copy(s, f"(begin + {s} * stride)", "        ")
        w('        CudaAsm.Emit("cp.async.commit_group;");')
    w("        ulong a = pA + (ulong)(begin * 16384), s = pS + (ulong)(begin * 2048);")
    w("        if (begin < units)"); w("        {")
    for ks in range(2): rows(ncg, ks, ks, "            ")
    sums("begin", "            "); w("        }")
    w(f"        int stage = 0;")
    w("        for (int unit = begin; unit < units; unit += stride)")
    w("        {")
    I = "            "
    w(f"{I}int later = unit + {S - 1} * stride, free = stage + {S - 1}; if (free >= {S}) free -= {S};")
    w(f"{I}if (later < units)"); copy("free", "later", I)
    w(f'{I}CudaAsm.Emit("cp.async.commit_group;"); CudaAsm.Emit("cp.async.wait_group {S - 1};"); {together}.Barrier();')
    w(f"{I}bool more = unit + stride < units; ulong at0 = own + (ulong)(stage * {16 * lines * 16}), low = at0 + (ulong)({'4 * t' if zero else '16 + 8 * t'}), an = a + (ulong)(stride * 16384), sn = s + (ulong)(stride * 2048);")
    for k in range(U):
        w(f"{I}{{")
        J = I + "    "
        if zero:
            for bl in range(8):
                ks = bl & 1; at = [r * 8 * lines * 16 + k * 144 + 18 * bl for r in range(2)]
                w(f"{J}{{")
                for r in range(2): w(f'{J}    CudaAsm.Emit("ld.shared.u16 %0, [%1+{at[r]}];", out int e{r}, at0); float x{r} = KernelBits.HalfBits(e{r} & 0xFFFF), o{r} = {MOVED} * x{r}; uint w{r} = Word(low + {at[r] + 2}), a{r}0 = Nibbles(w{r} & 0x0F0F0F0Fu), a{r}1 = Nibbles((w{r} >> 4) & 0x0F0F0F0Fu);')
                for c in range(ncg):
                    w(f'{J}    {{ CudaAsm.Emit("{mma32f}", out int h0, out int h1, out int h2, out int h3, a00, a10, a01, a11, b{ks}{c}0, b{ks}{c}1);')
                    for i in range(4): w(f"{J}      c{c}{i} = float.MultiplyAddEstimate(d{ks}{c}{i & 1}, float.MultiplyAddEstimate(x{i >> 1}, Interop.IntAsFloat((uint)h{i}), o{i >> 1}), c{c}{i});")
                    w(f"{J}    }}")
                if k + 1 < U or bl < 6: rows(ncg, ks, 8 * k + bl + 2, J + "    ")
                else:
                    w(f"{J}    if (more)"); w(f"{J}    {{"); rows(ncg, ks, ks, J + "        ", "n"); w(f"{J}    }}")
                w(f"{J}}}")
            w(f"{I}}}")
            continue
        for r in range(2):
            w(f'{J}CudaAsm.Emit("ld.shared.v4.b32 {{%0, %1, %2, %3}}, [%4+{r * 8 * lines * 16 + k * 144}];", out int ha{r}, out int hb{r}, out int hc{r}, out int hd{r}, at0);')
            w(f"{J}float dq{r} = KernelBits.HalfBits(ha{r} & 0xFFFF), dm{r} = KernelBits.HalfBits((ha{r} >> 16) & 0xFFFF); int s{r}0 = hb{r} & 0x3F3F3F3F, s{r}1 = (hd{r} & 0x0F0F0F0F) | ((hb{r} >> 2) & 0x30303030);")
            w(f"{J}int m{r} = (t < 2 ? hc{r} & 0x3F3F3F3F : ((hd{r} >> 4) & 0x0F0F0F0F) | ((hc{r} >> 2) & 0x30303030)) >> (t & 1) * 16; uint n{r} = KernelBits.Halves(dm{r} * (m{r} & 0xFF), dm{r} * ((m{r} >> 8) & 0xFF));")
        for c in range(ncg):
            cs = [f"c{c}{i}" for i in range(4)]
            w(f'{J}{{ CudaAsm.Emit("{mma8}", out float v0, out float v1, out float v2, out float v3, n0, n1, z{c}, {", ".join(cs)}); ' + " ".join(f"{x} = v{i};" for i, x in enumerate(cs)) + " }")
        if k + 1 < U: sums(f"unit + {k + 1}", J)
        elif not zero: w(f"{J}if (more)"); sums("unit + stride", J)
        for p in range(4):
            w(f"{J}{{")
            for r in range(2): w(f'{J}    CudaAsm.Emit("ld.shared.v2.b32 {{%0, %1}}, [%2+{r * 8 * lines * 16 + k * 144 + 32 * p}];", out uint w{r}0, out uint w{r}1, low);')
            for ks in range(2):
                b = 2 * p + ks; sh = (b & 3) * 8
                w(f"{J}    {{")
                w(f"{J}        float x0 = dq0 * ((s0{b >> 2} >> {sh}) & 0xFF), x1 = dq1 * ((s1{b >> 2} >> {sh}) & 0xFF), o0 = {MOVED} * x0, o1 = {MOVED} * x1; uint " + ", ".join(f"a{r}{e} = {f'(w{r}{e} >> 4)' if ks else f'w{r}{e}'} & 0x0F0F0F0Fu" for e in range(2) for r in range(2)) + ";")
                for c in range(ncg):
                    w(f'{J}        {{ CudaAsm.Emit("{mma32f}", out int h0, out int h1, out int h2, out int h3, a00, a10, a01, a11, b{ks}{c}0, b{ks}{c}1);')
                    for i in range(4):
                        w(f"{J}          c{c}{i} = float.MultiplyAddEstimate(d{ks}{c}{i & 1}, float.MultiplyAddEstimate(x{i >> 1}, Interop.IntAsFloat((uint)h{i}), o{i >> 1}), c{c}{i});")
                    w(f"{J}        }}")
                # the same place again, 64 values on: those of the next stage behind the last
                if k + 1 < U or p < 3: rows(ncg, ks, 8 * k + b + 2, J + "        ")
                else:
                    w(f"{J}        if (more)"); w(f"{J}        {{"); rows(ncg, ks, ks, J + "            ", "n"); w(f"{J}        }}")
                w(f"{J}    }}")
            w(f"{J}}}")
        w(f"{I}}}")
    w(f"{I}a = an; s = sn; stage = stage + 1 == {S} ? 0 : stage + 1; {together}.Barrier();      // the stage is written anew in the next round")
    w("        }")
    results(two, ncg, W)


def few6(ncg, S):
    tiles, lines, stride = (ncg + 1) // 2, 14, 15   # 210 bytes that begin anywhere in a line of 16 lie in 14 of them; 15 apart in shared memory, so that the rows of a load fall on different banks
    copies, size = 16 * lines // 32, 16 * stride * 16
    w(f"    /// <summary>Up to {8 * ncg} rows times Q6_K, stages of 256 weights, {S} of them. A block has 210 bytes: a stage is copied from the line of 16 bytes on in which it begins. A scale goes with 16 weights: two m16n8k16 for 32. grid = columns / 16, group = 32 x parts threads.</summary>")
    w(f"    public static unsafe void Q6KRows{8 * ncg}(ArrayView<W16> A, FV S, ArrayView<uint> Z, FV up, ArrayView<W16> Wg, FV C, int M, int K, int N, int parts)")
    w("    {")
    w("        int warp = Group.IdxX >> 5, lane = Group.IdxX & 31, g = lane >> 2, t = lane & 3, units = K >> 8, first = Grid.IdxX * 16; var shared = SharedMemory.GetDynamic<float>();")
    w(f"        ulong ring = (ulong)Unsafe.AsPointer(ref shared[warp * {S * size // 4}]), weights = (ulong)Unsafe.AsPointer(ref Wg[0]), own = ring + (ulong)(g * {stride * 16} + 4 * t); long rowBytes = units * 210L;")
    w("        " + " ".join(f"int r{i} = (lane + {32 * i}) / {lines}, l{i} = (lane + {32 * i} - r{i} * {lines}) * 16; ulong from{i} = weights + (ulong)(Math.Min(first + r{i}, N - 1) * rowBytes), to{i} = ring + (ulong)(r{i} * {stride * 16} + l{i});" for i in range(copies)))
    w("        int off0 = (int)((weights + (ulong)(Math.Min(first + g, N - 1) * rowBytes)) & 15), off1 = (int)((weights + (ulong)(Math.Min(first + g + 8, N - 1) * rowBytes)) & 15);")
    w("        ulong pA = (ulong)Unsafe.AsPointer(ref A[lane]), pS = (ulong)Unsafe.AsPointer(ref S[2 * t]);")

    def copy(stage, unit, ind):
        w(f"{ind}{{ ulong to = (ulong)({stage} * {size}), on = (ulong)({unit} * 210);")
        for i in range(copies): w(f'{ind}  CudaAsm.Emit("cp.async.cg.shared.global [%0], [%1], 16;", to{i} + to, ((from{i} + on) & ~15UL) + (ulong)l{i});')
        w(f"{ind}}}")

    w("        uint " + ", ".join(f"b{ks}{c}{e} = 0" for ks in range(2) for c in range(ncg) for e in range(2)) + ";")
    w("        float " + ", ".join(f"d{ks}{c}{e} = 0f" for ks in range(2) for c in range(ncg) for e in range(2)) + ";")
    for c in range(ncg): w("        float " + ", ".join(f"c{c}{i} = 0f" for i in range(4)) + ";")
    for s in range(S - 1):
        w(f"        if (warp + {s} * parts < units)"); copy(s, f"(warp + {s} * parts)", "        ")
        w('        CudaAsm.Emit("cp.async.commit_group;");')
    w("        ulong a = pA + (ulong)(warp * 16384), s = pS + (ulong)(warp * 2048);")
    w("        if (warp < units)"); w("        {")
    for ks in range(2): rows(ncg, ks, ks, "            ")
    w("        }")
    w("        int stage = 0;")
    w("        for (int unit = warp; unit < units; unit += parts)")
    w("        {")
    I = "            "
    w(f"{I}int later = unit + {S - 1} * parts, free = stage + {S - 1}; if (free >= {S}) free -= {S};")
    w(f"{I}if (later < units)"); copy("free", "later", I)
    w(f'{I}CudaAsm.Emit("cp.async.commit_group;"); CudaAsm.Emit("cp.async.wait_group {S - 1};"); Warp.Barrier();')
    w(f"{I}bool more = unit + parts < units; ulong an = a + (ulong)(parts * 16384), sn = s + (ulong)(parts * 2048); int o0 = (off0 + unit * 210) & 15, o1 = (off1 + unit * 210) & 15;")
    w(f"{I}ulong x0 = own + (ulong)(stage * {size} + o0), x1 = own + (ulong)(stage * {size} + {8 * stride * 16} + o1), y0 = x0 - (ulong)(4 * t), y1 = x1 - (ulong)(4 * t);")
    w(f'{I}CudaAsm.Emit("ld.shared.u16 %0, [%1+208];", out int e0, y0); CudaAsm.Emit("ld.shared.u16 %0, [%1+208];", out int e1, y1); float dq0 = KernelBits.HalfBits(e0 & 0xFFFF), dq1 = KernelBits.HalfBits(e1 & 0xFFFF);')
    for n in range(2):
        w(f"{I}{{")
        J = I + "    "
        def word(name, r_, off): w(f"{J}uint {name} = Word(x{r_} + {off});")
        for r_ in range(2):
            for k in range(2):
                for h in range(2): word(f"l{r_}{k}{h}", r_, 64 * n + 32 * k + 16 * h)
            for h in range(2): word(f"q{r_}{h}", r_, 128 + 32 * n + 16 * h)
        for j in range(4):
            b = 4 * n + j; ks = j & 1
            w(f"{J}{{")
            for r_ in range(2): w(f'{J}    CudaAsm.Emit("ld.shared.s16 %0, [%1+{192 + 2 * b}];", out int e{r_}{j}, y{r_}); float u{r_}0 = dq{r_} * ((e{r_}{j} << 24) >> 24), u{r_}1 = dq{r_} * (e{r_}{j} >> 8);')
            for h in range(2):
                for r_ in range(2):
                    lo = f"l{r_}{j & 1}{h}" + (" >> 4" if j >> 1 else ""); hi = f"(q{r_}{h} << 4)" if j == 0 else f"(q{r_}{h} << 2)" if j == 1 else f"q{r_}{h}" if j == 2 else f"(q{r_}{h} >> 2)"
                    w(f"{J}    uint a{r_}{h} = Signed(({lo}) & 0x0F0F0F0Fu | {hi} & 0x30303030u);")
            for h in range(2):
                w(f"{J}    {{ float o0{h} = {MOVED} * u0{h}, o1{h} = {MOVED} * u1{h};")
                for c in range(ncg):
                    w(f'{J}      {{ CudaAsm.Emit("{mma16f}", out int h0, out int h1, out int h2, out int h3, a0{h}, a1{h}, b{ks}{c}{h});')
                    w(f"{J}        " + " ".join(f"c{c}{i} = float.MultiplyAddEstimate(d{ks}{c}{i & 1}, float.MultiplyAddEstimate(u{i >> 1}{h}, Interop.IntAsFloat((uint)h{i}), o{i >> 1}{h}), c{c}{i});" for i in range(4)))
                    w(f"{J}      }}")
                w(f"{J}    }}")
            if b < 6: rows(ncg, ks, b + 2, J + "    ")
            else:
                w(f"{J}    if (more)"); w(f"{J}    {{"); rows(ncg, ks, ks, J + "        ", "n"); w(f"{J}    }}")
            w(f"{J}}}")
        w(f"{I}}}")
    w(f"{I}a = an; s = sn; stage = stage + 1 == {S} ? 0 : stage + 1; Warp.Barrier();      // the stage is written anew in the next round")
    w("        }")
    results(False, ncg)


STAGES = {2: (2, 2), 3: (1, 2), 4: (1, 2)}      # eights of rows -> blocks of 256 weights a stage, stages
STAGES6 = 2
SPLIT = {48: (2, 3, 2, 2), 64: (4, 2, 1, 2)}       # rows -> eights of rows a warp, warps that share the ring and split the rows, blocks of 256 weights a stage, stages
for a in sys.argv[2:]:          # for measurements: eights:blocks:stages, or the stages over Q6_K
    if a.count(":") == 4: m, *x = map(int, a.split(":")); SPLIT[m] = tuple(x)
    elif ":" in a: c, u, s = map(int, a.split(":")); STAGES[c] = (u, s)
    else: STAGES6 = int(a)

w("// <auto-generated> by tools/llm-bench/gen_mma_few.py - edit the generator, not this file. </auto-generated>")
w("using ILGPU;")
w("using ILGPU.Runtime;")
w("using ILGPU.Runtime.Cuda;")
w("using System.Runtime.CompilerServices;")
w("")
w("namespace SpawnDev.ILGPU.ML.Kernels;")
w("")
w("using FV = ArrayView1D<float, Stride1D.Dense>;")
w("")
w("/// <summary>A short prompt's rows, rounded to int8, times Q4_K: every weight read once, on its way in shared memory. Generated by tools/llm-bench/gen_mma_few.py (its docstring has the layouts).</summary>")
w("internal static class MmaFew")
w("{")
w("    /// <summary>Blocks of 256 weights in a stage, by the most rows the kernel takes: K has to be a multiple of so many.</summary>")
w("    public static int UnitsOf(int rows) => rows switch { " + ", ".join(f"{8 * c} => {u}" for c, (u, s) in STAGES.items()) + "".join(f", {m} => {x[2]}" for m, x in SPLIT.items()) + ", _ => 0 };")
w("    /// <summary>Warps that share a ring of weights and have 16 or 32 rows each; 1: a warp has all rows.</summary>")
w("    public static int SplitOf(int rows) => rows switch { " + ", ".join(f"{m} => {x[1]}" for m, x in SPLIT.items()) + ", _ => 1 };")
w("    /// <summary>Floats of shared memory a warp needs; <see cref=\"SharedOfQ6K\"/> over Q6_K.</summary>")
w(f"    public const int SharedOfQ6K = {STAGES6 * 16 * 15 * 4};")
w("    public static int SharedOf(int rows) => rows switch { " + ", ".join(f"{8 * c} => {max(s * 16 * 9 * u * 4, 32 * 4 * c)}" for c, (u, s) in STAGES.items()) + "".join(f", {m} => {x[3] * 16 * 9 * x[2] * 4}" for m, x in SPLIT.items()) + ", _ => 0 };")
w("")
for c, (u, s) in STAGES.items():
    few(False, c, u, s); few(True, c, u, s)
for c in STAGES: few6(c, STAGES6)
for c, (u, s) in STAGES.items():
    few(False, c, u, s, 1, True); few(True, c, u, s, 1, True)
for c, W, u, s in SPLIT.values():
    few(False, c, u, s, W); few(True, c, u, s, W); few(False, c, u, s, W, True); few(True, c, u, s, W, True)
w("    // a word of a Q6_K block in shared memory, where it may begin in the middle of one")
w("    [MethodImpl(MethodImplOptions.AggressiveInlining)]")
w("    private static uint Word(ulong at) { CudaAsm.Emit(\"{ .reg .u32 l, h; ld.shared.u16 l, [%1]; ld.shared.u16 h, [%1+2]; shl.b32 h, h, 16; or.b32 %0, l, h; }\", out uint value, at); return value; }")
w("    // four bytes 0 .. 15 less 8 each")
w("    [MethodImpl(MethodImplOptions.AggressiveInlining)]")
w("    private static uint Nibbles(uint v) => ((v | 0x80808080u) - 0x08080808u) ^ 0x80808080u;")
w("    // four bytes 0 .. 63 less 32 each")
w("    [MethodImpl(MethodImplOptions.AggressiveInlining)]")
w("    private static uint Signed(uint v) => ((v | 0x80808080u) - 0x20202020u) ^ 0x80808080u;")
w("}")
text = "\n".join(out) + "\n"
text = text.replace("<see cref=\"SharedOf8\"/>", "<see cref=\"SharedOf\"/>").replace("<see cref=\"SharedOf16\"/>", "<see cref=\"SharedOf\"/>").replace("<see cref=\"SharedOf24\"/>", "<see cref=\"SharedOf\"/>").replace("<see cref=\"SharedOf32\"/>", "<see cref=\"SharedOf\"/>")
open(sys.argv[1], "w", encoding="utf-8", newline="\n").write(text); print("wrote", sys.argv[1], len(out), "lines")
