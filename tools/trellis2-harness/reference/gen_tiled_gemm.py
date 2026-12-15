"""Generates SpawnDev.ILGPU.ML.Kernels/Trellis2/TiledGemm.Generated.cs.

EDIT THIS FILE, NOT THE OUTPUT.

Portable register-tiled GEMM (no tensor cores, no inline assembly): runs on every ILGPU backend (WebGPU, OpenCL, CUDA, CPU...).
  C[m, n] = act( bias[n] + sum_k A[m, k] * W[n, k] )        A fp32 [M, K] (or gathered rows), W bf16 or fp16 [N, K] (nn.Linear layout)
Group = 256 threads (16 x 16), tile 128 x 128, k step 8; each thread owns an 8 x 8 block of outputs at rows ty + 16 i, cols tx + 16 j
(strided, so the shared-memory reads are broadcasts / consecutive banks). Shared memory: As[8][132], Bs[8][132] floats = 8.4 KB (inside
WebGPU's guaranteed 16 KB). The next k step's global words are fetched into registers while the current one computes.
Weights are read as 32-bit words and decoded in registers (bf16: shift; fp16: bit rebuild), never through sub-word element loads
(on WebGPU those are atomic word loads).
Gather variant (implicit-GEMM sparse conv): A[m, k] = x[nbr[m * 27 + k / cin] * cin + k % cin] (0 where the neighbour is absent).
Requires K % 8 == 0 (and K even for the word reads); M and N are arbitrary.
Epilogue: v = act(acc + bias); hasRes 1 adds Res[m, n], hasRes 2 adds the value already in C (an in-place residual without binding the
same buffer twice, which WebGPU forbids).
"""
import os
import sys

BM = BN = 128
BK = 8
KU = int(os.environ.get("GEMM_KU", "1"))   # inner k steps emitted per loop iteration (1 = the plain 8-trip loop, 8 = fully unrolled)
# Two-level accumulation (Plans/gemm-accumulation-precision-2026-11-28.md): each k step's products into fresh partials, added into the running sums
# after it. The order alone costs 5x in fp32 accuracy at K = 1024 (sequential 4.9e-7, blocks of 8 1.8e-7); 64 more registers per thread. A/B switch.
TWO_LEVEL = os.environ.get("GEMM_TWO_LEVEL", "0") == "1"
FOLD = int(os.environ.get("GEMM_FOLD", "1"))   # k steps per partial (1 = blocks of 8 products, 4 = blocks of 32); the fold is a uniform branch
TH = 256
LD = 132          # shared row stride (floats): 132 % 32 = 4 -> the transposed stores are conflict free

out = []
w = out.append

def kernel(name, BK, variants=((True, True), (True, False), (False, False)), summary=None, split=False, vec=False, vecw=False):
    # vecw (12-15, the WebGPU form, picked by TiledGemm.For* on WebGPU only): A is an F4 tile STORED as whole F4s (a thread loads rows 4 (tid >> 3) .. + 3 at
    # k = tid & 7) and read 16 bytes at a time as in vec; B keeps the scalar tile and its balanced word loads, read as 8 scalars. In WGSL, lanes of one shared
    # vec4 written by different invocations race (8.5.1.3; Apple Metal lost writes), so SpawnDev.ILGPU 5.4.76 scalar-backs vec's tiles on WebGPU (the DiT
    # linear +12% on an RTX 4070). A whole-F4 B tile needs 4 weight words a thread on half the threads, which cost CUDA 10-40% (run 142), hence a WebGPU
    # form of its own: CUDA / OpenCL keep vec unchanged (no WGSL there). Same values in the same places: bit-identical to Gemm / vec.
    if vecw:
        vec = True
    # vec: the same tile, loads, stores and summation order, but a thread owns rows 4ty..4ty+3 and 64+4ty..64+4ty+3 (columns likewise with tx) and
    # reads them as 16-byte loads through a view of the shared arrays (4 shared loads per 64 FMAs instead of 16). MEASURED 2026-11-29 (RTX 4070, DiT
    # shapes, tools/llm-bench/gen_sgemm_vec_bench.py): CUDA 10.0-10.3 -> 14.4-15.3 TFLOPS, bit-identical sums; OpenCL 0.89-0.93x (no vector local
    # loads there yet); WebGPU cannot emit the view (a ViewCast) yet. TiledGemm.For picks the vec kernels on CUDA only.
    # ONE kernel for all three variants (bf16 / f16 weights, dense / gathered rows), chosen by the uniform `mode` argument: on WebGPU each
    # kernel costs ~7 s of IL -> WGSL compile in the browser's interpreted .NET runtime plus a shader compile, MEASURED per variant.
    NA = BM * BK // TH              # A floats per thread per k step
    NB = BN * (BK // 2) // TH       # B words per thread per k step
    sa = BK.bit_length() - 1
    sb = (BK // 2).bit_length() - 1
    tail = BK > 8                   # K is a multiple of 8, not necessarily of BK: the last step is masked
    w(summary or f"    /// <summary>k step {BK}. mode bit 0: f16 weights (else bf16); bit 1: gathered rows (sparse conv, A[m,k] = x[nbr[m*27 + k/cin]*cin + k%cin]) - gathered rows read F16 weights only (bf16 gathered: GemmGatherBf16). grid = ceil(M/128) * ceil(N/128), group = {TH}, shared {2 * BK * LD * 4} bytes.</summary>")
    if split:
        # own signature: two more weight views would pass ILGPU's 16 launcher type arguments, so the small flags share one int and Res goes
        # (a convolution adds to C in place, hasRes 2, or not at all)
        w(f"    public static void {name}(FV A, UV W, UV WLo, UV Bias, UV BiasLo, FV C, IV nbr, int M, int K, int N, int cin, int flags)")
        w("    {")
        w("        bool f16 = true;")
        w("        int hasBias = flags & 3, hasRes = (flags >> 2) & 3, act = flags >> 4;")
    else:
        w(f"    public static void {name}(FV A, UV W, UV Bias, FV C, FV Res, IV nbr, int M, int K, int N, int cin, int hasBias, int act, int hasRes, int mode)")
        w("    {")
        w("        bool f16 = (mode & 1) != 0, gather = (mode & 2) != 0;")
    w(f"        int tilesN = (N + {BN - 1}) / {BN};")
    w("        int tm = Grid.IdxX / tilesN, tn = Grid.IdxX - tm * tilesN;")
    w("        int tid = Group.IdxX, tx = tid & 15, ty = tid >> 4;")
    if vecw:
        assert LD % 4 == 0
        w(f"        var As4 = SharedMemory.Allocate<F4>({BK * LD // 4});   // float As[k * {LD} + row] = As4[k * {LD // 4} + row / 4]")
        w(f"        var Bs = SharedMemory.Allocate<float>({BK * LD});")
    else:
        w(f"        var As = SharedMemory.Allocate<float>({BK * LD});")
        w(f"        var Bs = SharedMemory.Allocate<float>({BK * LD});")
        if vec:
            assert LD % 4 == 0
            w("        var As4 = As.Cast<F4>(); var Bs4 = Bs.Cast<F4>();")
    w(f"        int mBase = tm * {BM}, nBase = tn * {BN};")
    # A loads: 128 rows x BK k; idx = tid + 256 r -> row = idx >> log2(BK), kk = idx & (BK-1)
    if vecw:
        assert BK == 8 and NA == 4
        w("        int rg = tid >> 3;   // A: rows 4 rg .. + 3 at k = tid & 7, one F4")
    for r in range(NA):
        if vecw:
            w(f"        int aRow{r} = 4 * rg + {r}, aK{r} = tid & {BK - 1}, aM{r} = mBase + aRow{r};")
        else:
            w(f"        int aRow{r} = ({r * TH} + tid) >> {sa}, aK{r} = ({r * TH} + tid) & {BK - 1}, aM{r} = mBase + aRow{r};")
    # B loads: 128 n x BK/2 words; idx = tid + 256 r -> nrow = idx >> log2(BK/2), kw = idx & (BK/2-1)
    for r in range(NB):
        w(f"        int bRow{r} = ({r * TH} + tid) >> {sb}, bW{r} = ({r * TH} + tid) & {BK // 2 - 1}, bN{r} = nBase + bRow{r};")
    # Row bases hoisted out of the k loop, in int: the host guarantees M*K, M*N, N*K < 2^31 (TiledGemm.Fits). (long) index math is
    # EMULATED on WebGPU (vec2<u32>): a 64-bit multiply + adds on every global load of every k step.
    for r in range(NA):
        w(f"        int aOff{r} = aM{r} * K + aK{r};")
    for r in range(NB):
        w(f"        int bOff{r} = ((bN{r} * K) >> 1) + bW{r};")
    for i in range(8):
        w("        float " + ", ".join(f"c{i}{j} = 0f" for j in range(8)) + ";")
    if TWO_LEVEL and FOLD > 1:
        for i in range(8):
            w("        float " + ", ".join(f"p{i}{j} = 0f" for j in range(8)) + ";")
    # The k loop is emitted once per variant actually used (bf16 dense, f16 dense, f16 gathered), each free of mode branches; the epilogue
    # is shared. MEASURED on WebGPU: mode branches inside one shared loop cost ~7% of GEMM throughput.
    def kloop(f16v, gatherv, indent):
        sp = " " * indent
        lo, hi = ("F16Lo", "F16Hi") if f16v else ("Bf16Lo", "Bf16Hi")
        # Gathered rows, hoisted (2026-11-20): cin is a multiple of the k step (the host requires it), so one k step never crosses a tap: the
        # tap and the channel offset are uniform across the group, kept as running counters (no division), and each thread's neighbour rows
        # are read once per tap instead of once per element. Was GatherA: a division and a table read for every A element.
        # MEASURED (Sd_VaeConv_Benchmark, the SD VAE decoder's six 3x3 shapes at 512 x 512, sum of medians): RTX 4070 CUDA 129 -> 109 ms,
        # Chrome WebGPU 150 -> 124 ms; with an fp32 weight's halves (GemmGatherF16Split, one pass instead of two) CUDA 248 -> 119 ms, WebGPU 278 -> 134 ms.
        assert not (gatherv and tail), "the hoisted gather needs k step 8"
        def loadA(r, k0):
            kOk = f" && {k0} + aK{r} < K" if tail else ""
            if gatherv:
                return f"aM{r} < M{kOk} ? GatherA(A, nbr, aM{r}, {k0} + aK{r}, cin) : 0f"
            return f"aM{r} < M{kOk} ? A[aOff{r} + {k0}] : 0f"
        def loadB(r, k0, arr="W"):
            kOk = f" && {k0} + 2 * bW{r} < K" if tail else ""
            return f"bN{r} < N{kOk} ? {arr}[bOff{r} + ({k0} >> 1)] : 0u"
        if gatherv:
            w(f"{sp}int gci = 0, gtap = 0;")
            for r in range(NA):
                w(f"{sp}int gs{r} = aM{r} < M ? nbr[aM{r} * 27] : -1;")
            for r in range(NA):
                w(f"{sp}float pa{r} = gs{r} >= 0 ? A[gs{r} * cin + aK{r}] : 0f;")
        else:
            for r in range(NA):
                w(f"{sp}float pa{r} = {loadA(r, '0')};")
        for r in range(NB):
            w(f"{sp}uint pb{r} = {loadB(r, '0')};")
            if split:
                w(f"{sp}uint pl{r} = {loadB(r, '0', 'WLo')};")
        w(f"{sp}for (int k0 = 0; k0 < K; k0 += {BK})")
        w(f"{sp}{{")
        if vecw:
            w(f"{sp}    As4.AsAligned16()[aK0 * {LD // 4} + rg] = new F4 {{ X = pa0, Y = pa1, Z = pa2, W = pa3 }};")
        else:
            for r in range(NA):
                w(f"{sp}    As[aK{r} * {LD} + aRow{r}] = pa{r};")
        for r in range(NB):
            if split:
                # hi + lo in fp32 is exact (11 + 11 bits): the weight at 22 bits, one product per term
                w(f"{sp}    Bs[(2 * bW{r}) * {LD} + bRow{r}] = {lo}(pb{r}) + {lo}(pl{r}); Bs[(2 * bW{r} + 1) * {LD} + bRow{r}] = {hi}(pb{r}) + {hi}(pl{r});")
            else:
                w(f"{sp}    Bs[(2 * bW{r}) * {LD} + bRow{r}] = {lo}(pb{r}); Bs[(2 * bW{r} + 1) * {LD} + bRow{r}] = {hi}(pb{r});")
        w(f"{sp}    Group.Barrier();")
        w(f"{sp}    int kn = k0 + {BK};")
        w(f"{sp}    if (kn < K)")
        w(f"{sp}    {{")
        if gatherv:
            w(f"{sp}        gci += {BK};")
            w(f"{sp}        if (gci == cin)")
            w(f"{sp}        {{")
            w(f"{sp}            gci = 0; gtap++;")
            for r in range(NA):
                w(f"{sp}            gs{r} = aM{r} < M ? nbr[aM{r} * 27 + gtap] : -1;")
            w(f"{sp}        }}")
            for r in range(NA):
                w(f"{sp}        pa{r} = gs{r} >= 0 ? A[gs{r} * cin + gci + aK{r}] : 0f;")
        else:
            for r in range(NA):
                w(f"{sp}        pa{r} = {loadA(r, 'kn')};")
        for r in range(NB):
            w(f"{sp}        pb{r} = {loadB(r, 'kn')};")
            if split:
                w(f"{sp}        pl{r} = {loadB(r, 'kn', 'WLo')};")
        w(f"{sp}    }}")
        # KU = k steps per iteration of the inner loop, emitted with constant offsets (GEMM_KU=8 removes the loop). MEASURED 2026-10-21 on WebGPU
        # (RTX 4070, Chrome 156, SpawnDev.ILGPU 5.4.1-local.2, 4096x1536 -> 6144): NO GAIN from source-level unrolling, so the default stays 1.
        #   KU   qkv / mlp-up / mlp-down TFLOPS   GEMM WGSL   cold first launch
        #    1   7.9 / 8.0 / 7.4                  331 KB      1.25 s
        #    2   8.0 / 7.8 / 7.5                  370 KB      2.2 s
        #    4   8.2 / 8.2 / 7.8 (inside the +-0.4 noise)  447 KB   2.1 s
        #    8   7.3 / 7.2 / 7.1 (about 9 % SLOWER)        559 KB   2.5 s
        # (Data measured +12 % with ILGPU's own LoopUnrolling raised to unroll this loop in a copy of this kernel; the two results are not
        # reconciled. This kernel holds three k-loops (gather / f16 / bf16) in one shader, so unrolling triples the unrolled code.)
        ku = min(KU, BK)
        body_indent = sp + "    "
        acc = "p" if TWO_LEVEL else "c"
        if TWO_LEVEL and FOLD == 1:
            for i in range(8):
                w(f"{sp}    float " + ", ".join(f"p{i}{j} = 0f" for j in range(8)) + ";")
        if ku < BK:
            w(f"{sp}    for (int kk = 0; kk < {BK}; kk{'++' if ku == 1 else f' += {ku}'})")
            w(f"{sp}    {{")
            if vec:
                w(f"{sp}        int r4 = kk * {LD // 4};")
            else:
                w(f"{sp}        int ab = kk * {LD} + ty, bb = kk * {LD} + tx;")
            body_indent = sp + "        "
        else:
            w(f"{sp}    int r4 = 0;" if vec else f"{sp}    int ab = ty, bb = tx;")
        for s in range(ku):
            if ku > 1:
                w(f"{body_indent}{{")
            ind = body_indent + ("    " if ku > 1 else "")
            if vecw:
                o = s * (LD // 4)
                w(f"{ind}F4 va0 = As4.AsAligned16()[r4 + {o} + ty], va1 = As4.AsAligned16()[r4 + {o + 16} + ty];")
                w(f"{ind}float a0 = va0.X, a1 = va0.Y, a2 = va0.Z, a3 = va0.W, a4 = va1.X, a5 = va1.Y, a6 = va1.Z, a7 = va1.W;")
                w(f"{ind}int bq = (r4 + {o}) * 4 + 4 * tx;")
                w(f"{ind}" + " ".join(f"float b{j} = Bs[bq + {64 * (j // 4) + j % 4}];" for j in range(8)))
            elif vec:
                o = s * (LD // 4)
                w(f"{ind}F4 va0 = As4.AsAligned16()[r4 + {o} + ty], va1 = As4.AsAligned16()[r4 + {o + 16} + ty], vb0 = Bs4.AsAligned16()[r4 + {o} + tx], vb1 = Bs4.AsAligned16()[r4 + {o + 16} + tx];")
                w(f"{ind}float a0 = va0.X, a1 = va0.Y, a2 = va0.Z, a3 = va0.W, a4 = va1.X, a5 = va1.Y, a6 = va1.Z, a7 = va1.W;")
                w(f"{ind}float b0 = vb0.X, b1 = vb0.Y, b2 = vb0.Z, b3 = vb0.W, b4 = vb1.X, b5 = vb1.Y, b6 = vb1.Z, b7 = vb1.W;")
            else:
                for i in range(8):
                    w(f"{ind}float a{i} = As[ab + {s * LD + 16 * i}];")
                for j in range(8):
                    w(f"{ind}float b{j} = Bs[bb + {s * LD + 16 * j}];")
            for i in range(8):
                # explicit multiply-add: as fast on a context built without EnableFloatingPointContraction (SpawnDev.ILGPU 5.4.18 strict default)
                w(f"{ind}" + " ".join(f"{acc}{i}{j} = float.MultiplyAddEstimate(a{i}, b{j}, {acc}{i}{j});" for j in range(8)))
            if ku > 1:
                w(f"{body_indent}}}")
        if ku < BK:
            w(f"{sp}    }}")
        if TWO_LEVEL and FOLD == 1:
            for i in range(8):
                w(f"{sp}    " + " ".join(f"c{i}{j} += p{i}{j};" for j in range(8)))
        elif TWO_LEVEL:
            # fold every FOLD k steps (and after the last): k0 is uniform across the group, so the branch does not diverge
            w(f"{sp}    if (((k0 / {BK}) % {FOLD}) == {FOLD - 1} || kn >= K)")
            w(f"{sp}    {{")
            for i in range(8):
                w(f"{sp}        " + " ".join(f"c{i}{j} += p{i}{j}; p{i}{j} = 0f;" for j in range(8)))
            w(f"{sp}    }}")
        w(f"{sp}    Group.Barrier();")
        w(f"{sp}}}")
    if len(variants) == 1:
        w("        {")
        kloop(variants[0][0], variants[0][1], 12)
        w("        }")
    else:
        assert tuple(variants) == ((True, True), (True, False), (False, False)), "the dispatch below is written for these three"
        w("        if (gather)")
        w("        {")
        kloop(True, True, 12)
        w("        }")
        w("        else if (f16)")
        w("        {")
        kloop(True, False, 12)
        w("        }")
        w("        else")
        w("        {")
        kloop(False, False, 12)
        w("        }")
    for j in range(8):
        if vec:
            w(f"        int n{j} = nBase + {(j % 4) + 64 * (j // 4)} + 4 * tx;")
        else:
            w(f"        int n{j} = nBase + tx + {16 * j};")
        if split:
            # hasBias: 1 = the high halves, 3 = high + low
            w(f"        float bias{j} = hasBias != 0 && n{j} < N ? ((n{j} & 1) == 0 ? F16Lo(Bias[n{j} >> 1]) + (hasBias == 3 ? F16Lo(BiasLo[n{j} >> 1]) : 0f) : F16Hi(Bias[n{j} >> 1]) + (hasBias == 3 ? F16Hi(BiasLo[n{j} >> 1]) : 0f)) : 0f;")
        else:
            w(f"        float bias{j} = hasBias != 0 && n{j} < N ? ((n{j} & 1) == 0 ? Lo(Bias[n{j} >> 1], f16) : Hi(Bias[n{j} >> 1], f16)) : 0f;")
    for i in range(8):
        if vec:
            w(f"        int m{i} = mBase + {(i % 4) + 64 * (i // 4)} + 4 * ty;")
        else:
            w(f"        int m{i} = mBase + ty + {16 * i};")
        w(f"        if (m{i} < M)")
        w("        {")
        w(f"            int rb = m{i} * N;")
        for j in range(8):
            if split:
                w(f"            if (n{j} < N) {{ float v = KernelMath.Activate(c{i}{j} + bias{j}, act); if (hasRes == 2) v += C[rb + n{j}]; C[rb + n{j}] = v; }}")
            else:
                w(f"            if (n{j} < N) {{ float v = KernelMath.Activate(c{i}{j} + bias{j}, act); if (hasRes == 1) v += Res[rb + n{j}]; else if (hasRes == 2) v += C[rb + n{j}]; C[rb + n{j}] = v; }}")
        w("        }")
    w("    }")
    w("")

w("// <auto-generated> by tools/trellis2-harness/reference/gen_tiled_gemm.py - edit the generator, not this file. </auto-generated>")
w("using ILGPU;")
w("using ILGPU.Runtime;")
w("")
w("namespace SpawnDev.ILGPU.ML.Trellis2;")
w("")
w("using FV = ArrayView1D<float, Stride1D.Dense>;")
w("using UV = ArrayView1D<uint, Stride1D.Dense>;")
w("using IV = ArrayView1D<int, Stride1D.Dense>;")
w("")
w("/// <summary>Portable register-tiled GEMM for every backend (see the generator for the layout).</summary>")
w("internal static class TiledGemm")
w("{")
w(f"    /// <summary>BK: the k step and the multiple K must be.</summary>")
w(f"    public const int BM = {BM}, BN = {BN}, BK = {BK}, Threads = {TH};")
w("")
w("    /// <summary>The GEMM kernel every caller loads (one place to choose a variant per accelerator). MEASURED: a k step of 16 (generator")
w("    /// kernel(name, 16), 17 KB shared, masked k tail) was SLOWER than 8 on WebGPU (7.0-7.4 vs 7.6-8.2 TFLOPS) and on OpenCL.</summary>")
w("    public static Action<FV, UV, UV, FV, FV, IV, int, int, int, int, int, int, int, int> For(Accelerator accelerator) => UseVecW(accelerator) ? GemmVecW : UseVec(accelerator) ? GemmVec : Gemm;")
w("")
w("    /// <summary>The 16-byte-shared-read kernels (the Vec forms) on CUDA, OpenCL and WebGPU, bit-identical to the scalar ones. MEASURED RTX 4070, the DiT")
w("    /// shapes: CUDA 10.0-10.3 -> 14.4-15.3 TFLOPS; OpenCL 10.6-11.8 -> 15.4-16.6 (SpawnDev.ILGPU 5.4.59: local float4 reads; 0.89-0.93x before it); WebGPU")
w("    /// 10.6-11.3 (5.4.59: one vec4 workgroup load; scalar 7.7-9.9). Wasm / WebGL / CPU keep the scalar reads (unmeasured; CPU is a debug backend).")
w("    /// Env TILED_GEMM_VEC=0 keeps the scalar-read kernels everywhere (the A/B).</summary>")
w("    public static bool EnableVec = System.Environment.GetEnvironmentVariable(\"TILED_GEMM_VEC\") != \"0\";")
w("    private static bool UseVec(Accelerator accelerator) => EnableVec && accelerator.AcceleratorType is AcceleratorType.Cuda or AcceleratorType.OpenCL or AcceleratorType.WebGPU;")
w("    /// <summary>WebGPU takes the VecW forms (A as whole-F4 stores + 16-byte reads, B scalar): vec's lane stores into a vec4-read tile race in WGSL, so")
w("    /// SpawnDev.ILGPU 5.4.76 scalar-backs them there. Env TILED_GEMM_VECW=0 keeps vec on WebGPU (the A/B).")
w("    /// WHY TWO FORMS (12-15, Data's rule: no backend-specific kernel variants unless one form is impossible): measured, run 147, RTX 4070, warmed clocks,")
w("    /// nothing else on the GPU (MathCost_MLHotPaths_Bench / Sd_VaeConv_Benchmark time both forms in one run). VecW is the faster form on WebGPU only:")
w("    ///   WebGPU (run 145b): DiT linear 4096x2048->8192 VecW 12.52 ms, Vec 14.68 (Vec scalar-backed there); VAE convs fp16 sum 104 vs ~112 ms.")
w("    ///   CUDA:   tiled-GEMM linear (no tensor cores) Vec 9.29 ms, VecW 11.18 (+20%); VAE conv 256x256x512 fp16 Vec 27.5, VecW 34.0 (+24%).")
w("    ///   OpenCL: Vec 8.76 ms, VecW 9.24 (+5%); VAE conv 256x256x512 fp16 Vec 26.2, VecW 27.7, with the low halves 31.9 vs 38.7 (+21%).")
w("    /// So CUDA / OpenCL keep Vec (no WGSL race there) and WebGPU takes VecW. VecWOnCudaOpenCL is the A/B switch for re-measuring.</summary>")
w("    public static bool EnableVecW = System.Environment.GetEnvironmentVariable(\"TILED_GEMM_VECW\") != \"0\";")
w("    /// <summary>A/B switch: true = CUDA and OpenCL take VecW too (measured slower there, run 147: see above). Default false.</summary>")
w("    public static bool VecWOnCudaOpenCL = false;")
w("    private static bool UseVecW(Accelerator accelerator) => EnableVec && EnableVecW && (accelerator.AcceleratorType == AcceleratorType.WebGPU")
w("        || VecWOnCudaOpenCL && accelerator.AcceleratorType is AcceleratorType.Cuda or AcceleratorType.OpenCL);")
w("")
w("    /// <summary>The gathered-rows GEMM with BF16 weights (<see cref=\"GemmGatherBf16\"/>): a kernel of its own, so <see cref=\"Gemm\"/> keeps three k-loops.</summary>")
w("    public static Action<FV, UV, UV, FV, FV, IV, int, int, int, int, int, int, int, int> ForGatherBf16(Accelerator accelerator) => UseVecW(accelerator) ? GemmGatherBf16VecW : UseVec(accelerator) ? GemmGatherBf16Vec : GemmGatherBf16;")
w("")
w("    /// <summary>The gathered-rows GEMM with an fp32 weight as fp16 high + low halves in one pass (<see cref=\"GemmGatherF16Split\"/>).</summary>")
w("    public static Action<FV, UV, UV, UV, UV, FV, IV, int, int, int, int, int> ForGatherF16Split(Accelerator accelerator) => UseVecW(accelerator) ? GemmGatherF16SplitVecW : UseVec(accelerator) ? GemmGatherF16SplitVec : GemmGatherF16Split;")
w("")
w("    /// <summary>The flags argument of <see cref=\"GemmGatherF16Split\"/>: hasBias (0, 1 = high halves, 3 = high + low) | hasRes (0, or 2 = add to C) &lt;&lt; 2 | act &lt;&lt; 4.</summary>")
w("    public static int SplitFlags(int hasBias, int hasRes, int act) => hasBias | (hasRes << 2) | (act << 4);")
w("")
w("    /// <summary>The kernels index in int (64-bit index math is emulated on WebGPU): every flat index of A, C, W and the neighbour table must fit.</summary>")
w("    /// <remarks>Dense A: A[m * K + k]. Gathered A (pass <paramref name=\"cin\"/>): A[nbr[m * 27 + tap] * cin + ci], so the activation bound is rowsA * cin, not M * K or rowsA * K (a 3x3x3 convolution on 225k voxels of 512 channels has M * K = 3.1e9 and is still exact).</remarks>")
w("    public static bool Fits(long M, long K, long N, long rowsA = -1, long cin = 0) => M * N < int.MaxValue && N * K < int.MaxValue && M * 27 < int.MaxValue && (cin > 0 ? (rowsA < 0 ? M : rowsA) * cin < int.MaxValue : M * K < int.MaxValue && (rowsA < 0 || rowsA * K < int.MaxValue));")
w("")
w("    private static float Bf16Lo(uint u) => Interop.IntAsFloat(u << 16);")
w("    private static float Bf16Hi(uint u) => Interop.IntAsFloat(u & 0xFFFF0000u);")
w("    private static float HalfBits(uint h)")
w("    {")
w("        uint sign = (h & 0x8000u) << 16, e = (h >> 10) & 31u, m = h & 1023u;")
w("        if (e == 0u) { float v = m * 5.9604644775390625e-8f; return sign != 0u ? -v : v; }   // zero / subnormal: m * 2^-24")
w("        if (e == 31u) return Interop.IntAsFloat(sign | 0x7F800000u | (m << 13));               // inf / nan")
w("        return Interop.IntAsFloat(sign | ((e + 112u) << 23) | (m << 13));")
w("    }")
w("    private static float F16Lo(uint u) => HalfBits(u & 0xFFFFu);")
w("    private static float F16Hi(uint u) => HalfBits(u >> 16);")
w("    private static float Lo(uint u, bool f16) => f16 ? F16Lo(u) : Bf16Lo(u);")
w("    private static float Hi(uint u, bool f16) => f16 ? F16Hi(u) : Bf16Hi(u);")
w("    /// <summary>The mode argument of <see cref=\"Gemm\"/>.</summary>")
w("    public const int ModeBf16 = 0, ModeF16 = 1, ModeGather = 2;")
w("    private static float GatherA(FV A, IV nbr, int m, int k, int cin)")
w("    {")
w("        int tap = k / cin, ci = k - tap * cin;")
w("        int src = nbr[m * 27 + tap];")
w("        return src >= 0 ? A[src * cin + ci] : 0f;")
w("    }")
w("")
for vec, vecw in ((False, False), (True, False), (True, True)):
    sfx = "VecW" if vecw else ("Vec" if vec else "")
    vnote = " The Vec form: 16-byte shared reads (CUDA; see the generator)." if vec else ""
    kernel("Gemm" + sfx, BK, vec=vec, vecw=vecw, summary=None if not vec else f"    /// <summary><see cref=\"Gemm\"/> with 16-byte shared-memory reads (a thread's rows / columns as two 4-wide chunks each): CUDA only (TiledGemm.For).</summary>")
    kernel("GemmGatherF16Split" + sfx, BK, variants=((True, True),), split=True, vec=vec, vecw=vecw,
           summary=f"    /// <summary>k step {BK}: gathered rows with an fp32 weight given as fp16 high and low halves [N, K] (W, WLo; SdWeights.KeepLowHalves), summed in fp32 while B is staged: the full-precision convolution in ONE pass (it was two GEMMs, the second adding the low halves' product). Bias likewise (BiasLo with hasBias 3). See SplitFlags. grid = ceil(M/128) * ceil(N/128), group = {TH}.{vnote}</summary>")
    kernel("GemmGatherBf16" + sfx, BK, variants=((False, True),), vec=vec, vecw=vecw,
           summary=f"    /// <summary>k step {BK}: gathered rows (A[m,k] = x[nbr[m*27 + k/cin]*cin + k%cin]) with BF16 weights [N, K] (the LTX-2 VAE's exact convolutions). Pass mode = ModeBf16 | ModeGather (the bias is read as bf16). grid = ceil(M/128) * ceil(N/128), group = {TH}.{vnote}</summary>")
w("}")

open(sys.argv[1], "w", encoding="utf-8", newline="\n").write("\n".join(out) + "\n")
print("wrote", sys.argv[1], len(out), "lines")
