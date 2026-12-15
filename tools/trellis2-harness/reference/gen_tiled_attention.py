"""Generates SpawnDev.ILGPU.ML.Kernels/Trellis2/TiledAttention.Generated.cs.

EDIT THIS FILE, NOT THE OUTPUT.

Portable flash attention (no tensor cores, no inline assembly; fp32 throughout) for every ILGPU backend. Non-causal, no mask.
  O[i, h*D + d] = sum_j softmax_j(q_i . k_j / sqrt(D)) v_j[d]
Group = 256 threads owns QPG queries of one head; P = 4 consecutive lanes share a query, lane p owning the dims d = p + 4 t (interleaved,
so the four lanes of a quad read four consecutive banks). D = 128, 64, 160, 80, 40. Keys go through shared memory in tiles of BKT; for each tile the quad computes
BKT scores (partial dots + two Warp.ShuffleXor steps), rescales its running output once per tile (online softmax), then accumulates
P V. Shared memory: Ks + Vs = 2 * BKT * D floats (16 KB at D = 128, BKT = 16: WebGPU's guaranteed workgroup storage).
Rows >= Nq load zeros and are not stored; keys >= Nk score -inf and stage zeros.
Two entry points: Cross (Q and KV in different buffers) and Self (one buffer holds both: WebGPU forbids binding a buffer twice).
*Smem variants: for backends without warp shuffles (NVIDIA's OpenCL, browsers without the subgroups feature) the quad's partial dots meet in
shared memory instead (red[key][lane][query]: 8 KB; key tiles of 8 so Ks + Vs + red stay within 16 KB).
"""
# [PrecompiledKernel] (12-11): ILGPU's build-time precompiler generates this kernel's WGSL for Chrome-class WebGPU, so a cold browser visit skips IL->WGSL for it
# (Lore, SD 1.5 cold visit on an RTX 2060: 0.5-2 s a kernel, each a page block). Inert until the project enables <SpawnDevPrecompileShaders>.
import sys

P = 4
TH = 256
QPG = TH // P      # 64 queries per group

out = []
w = out.append


def mac_chain(pairs, seed=None):
    """sum of products as float.MultiplyAddEstimate links, left to right: the chain FP contraction builds
    (fma(x2, y2, fma(x1, y1, x0 * y0))). Explicit, so the kernel is as fast on a context built without
    EnableFloatingPointContraction (SpawnDev.ILGPU 5.4.18 made CUDA / OpenCL strict by default)."""
    acc = seed
    for x, y in pairs:
        acc = f"{x} * {y}" if acc is None else f"float.MultiplyAddEstimate({x}, {y}, {acc})"
    return acc


import os
# Shuffle variant shape: SP lanes share a query, each thread owns SQT queries (every shared K/V load is reused SQT times; a query costs
# log2(SP) shuffles per key). ATT_CFG="P,QT,BKT128,BKT64" overrides for experiments.
_cfg = [int(v) for v in os.environ.get("ATT_CFG", "8,4,8,16").split(",")]
SP, SQT, SBKT128, SBKT64 = _cfg
# Per-width shapes (lanes a query, queries a thread). The queries a group, (256 / lanes) * queries, may differ per width: the host sizes the grid with
# QueriesPerGroupFor(D) (emitted below). 12-08 (Lore, Chrome on
# an RTX 2060): D40 attention was 310 ms of a 1278 ms SD 1.5 768 UNet call; at 8 lanes a lane owned 5 dims of a 40-wide head: 5 FMAs a key per query against 3
# shuffles. 4 lanes x 2 queries: 10 dims a lane, 2 shuffles a key per query (4 a key, against 12). ATT_D40="P,QT" overrides for experiments.
_d40 = [int(v) for v in os.environ.get("ATT_D40", "4,2").split(",")]
SHAPES = {40: (_d40[0], _d40[1])}
for _d, (_p, _qt) in SHAPES.items():
    assert _p in (1, 2, 4, 8) and _qt >= 1, f"D{_d}: shape {_p}x{_qt}"

# The *Bias variants (two-group additive score bias, self-attention over one token set): tokens from `split` on are group 1, the rest group 0; a score whose
# query and key are in DIFFERENT groups gets TB[query] + TB[key] (TB: a bias per token, 0 for group 0), before the softmax. LTX-2's keyframe guides: TB =
# ln(strength x mask) of a guide token (MEASURED on ComfyUI's masks: noisy -> guide key: the key's value; guide -> noisy key: the query's; guide <-> guide: 0).
# The kernel's query rows start at token qBase (the caller chunks the queries); keys are absolute. Everything else is the unbiased kernel, line for line.
BIAS_DOC = " Tokens from split on are group 1: a score across the groups gets TB[query] + TB[key] (query token = row + qBase)."
BIAS_ARGS = ", int split, int qBase"

def kernel_shuffle(D, self_attn, bias=False):
    P_, QT = SHAPES.get(D, (SP, SQT))
    BKT = SBKT128 if D == 128 else SBKT64 if D == 64 else (8 if D > 80 else 16)
    DT = D // P_
    LANES = TH // P_
    QG = LANES * QT                  # queries per group
    lg = P_.bit_length() - 1
    name = f"{'Self' if self_attn else 'Cross'}D{D}{'Bias' if bias else ''}"
    doc, args, tb = (BIAS_DOC, BIAS_ARGS, ", FV TB") if bias else ("", "", "")
    if self_attn:
        w(f"    /// <summary>D = {D}, Q and K/V in one buffer. grid = ceil(Nq / {QG}) * H, group = {TH}.{doc}</summary>")
        w(f"    public static void {name}(FV S, FV O{tb}, int Nq, int Nk, int H, int qStride, int qOff, int kvStride, int kOff, int vOff{args})")
        Q = KV = "S"
    else:
        w(f"    /// <summary>D = {D}, Q and K/V in separate buffers. grid = ceil(Nq / {QG}) * H, group = {TH}.{doc}</summary>")
        if D in (80, 160) and not bias:
            w('    [global::SpawnDev.ILGPU.PrecompiledKernel(global::ILGPU.Runtime.AcceleratorType.WebGPU, "WebGPU-Dekker-Subgroups-NativeF16", GroupSize = 256)]')
        w(f"    public static void {name}(FV Q, FV KV, FV O{tb}, int Nq, int Nk, int H, int qStride, int qOff, int kvStride, int kOff, int vOff{args})")
        Q, KV = "Q", "KV"
    w("    {")
    w("        int qTile = Grid.IdxX / H, h = Grid.IdxX - qTile * H;")
    w(f"        int tid = Group.IdxX, p = tid & {P_ - 1}, ql = tid >> {lg};")
    w(f"        var ks = SharedMemory.Allocate<float>({BKT * D});")
    w(f"        var vs = SharedMemory.Allocate<float>({BKT * D});")
    w(f"        const float scale = {1.0 / (D ** 0.5)!r}f;")
    for r in range(QT):
        w(f"        int row{r} = qTile * {QG} + ql + {r * LANES};")
        w(f"        bool ok{r} = row{r} < Nq;")
        w(f"        int qb{r} = row{r} * qStride + qOff + h * {D} + p;")
        for t in range(DT):
            w(f"        float q{r}_{t} = ok{r} ? {Q}[qb{r} + {P_ * t}] * scale : 0f;")
        w("        " + " ".join(f"float o{r}_{t} = 0f;" for t in range(DT)))
        w(f"        float m{r} = -1e30f, l{r} = 0f;")
        if bias:    # a group-1 query adds its own bias to group-0 keys (bl); a group-0 query takes a group-1 key's bias (bhm = 1)
            w(f"        bool g{r} = row{r} + qBase >= split;")
            w(f"        float bq{r} = TB[ok{r} ? row{r} + qBase : 0];")
            w(f"        float bl{r} = g{r} ? bq{r} : 0f, bhm{r} = g{r} ? 0f : 1f;")
    loads = -(-BKT * D // TH)
    w(f"        for (int kb = 0; kb < Nk; kb += {BKT})")
    w("        {")
    for r in range(loads):
        if (r + 1) * TH <= BKT * D:
            w(f"            {{ int idx = {r * TH} + tid; int key = idx / {D}, d = idx - key * {D}; int gk = kb + key;")
        else:   # the last pass of a tile whose size is not a multiple of the group: the threads past its end stay idle
            w(f"            if ({r * TH} + tid < {BKT * D}) {{ int idx = {r * TH} + tid; int key = idx / {D}, d = idx - key * {D}; int gk = kb + key;")
        w(f"              int kvb = gk * kvStride + h * {D} + d;")
        w(f"              ks[idx] = gk < Nk ? {KV}[kvb + kOff] : 0f; vs[idx] = gk < Nk ? {KV}[kvb + vOff] : 0f; }}")
    w("            Group.Barrier();")
    for r in range(QT):
        w("            float " + ", ".join(f"s{r}_{j}" for j in range(BKT)) + ";")
    for j in range(BKT):
        w("            { " + " ".join(f"float k{t} = ks[{j * D + P_ * t} + p];" for t in range(DT)))
        if bias:
            w(f"              float bk = TB[kb + {j} < Nk ? kb + {j} : 0];")
        for r in range(QT):
            w(f"              s{r}_{j} = " + mac_chain((f"q{r}_{t}", f"k{t}") for t in range(DT)) + ";")
            for st in range(lg):
                w(f"              s{r}_{j} += Warp.ShuffleXor(s{r}_{j}, {1 << st});")
            if bias:
                w(f"              s{r}_{j} += kb + {j} >= split ? bhm{r} * bk : bl{r};")
            w(f"              if (kb + {j} >= Nk) s{r}_{j} = -1e30f;")
        w("            }")
    for r in range(QT):
        mx = f"s{r}_0"
        for j in range(1, BKT):
            mx = f"MathF.Max({mx}, s{r}_{j})"
        w(f"            float mn{r} = MathF.Max(m{r}, {mx});")
        w(f"            float corr{r} = IntrinsicMath.Fast.Exp(m{r} - mn{r});")
        w(f"            m{r} = mn{r};")
        for j in range(BKT):
            w(f"            float p{r}_{j} = IntrinsicMath.Fast.Exp(s{r}_{j} - mn{r});")
        w(f"            l{r} = l{r} * corr{r} + (" + " + ".join(f"p{r}_{j}" for j in range(BKT)) + ");")
        w("            " + " ".join(f"o{r}_{t} *= corr{r};" for t in range(DT)))
    for j in range(BKT):
        w("            { " + " ".join(f"float v{t} = vs[{j * D + P_ * t} + p];" for t in range(DT)))
        for r in range(QT):
            w("              " + " ".join(f"o{r}_{t} = float.MultiplyAddEstimate(p{r}_{j}, v{t}, o{r}_{t});" for t in range(DT)))
        w("            }")
    w("            Group.Barrier();")
    w("        }")
    for r in range(QT):
        w(f"        if (ok{r})")
        w("        {")
        w(f"            float inv = 1f / l{r};")
        w(f"            int ob = row{r} * H * {D} + h * {D} + p;")
        w("            " + " ".join(f"O[ob + {P_ * t}] = o{r}_{t} * inv;" for t in range(DT)))
        w("        }")
    w("    }")
    w("")

def kernel(D, self_attn, shuffle, bias=False):
    if shuffle:
        return kernel_shuffle(D, self_attn, bias)
    BKT = 4 if D > 128 else 8   # D = 160: Ks + Vs + red = 2304 floats, inside 16 KB
    DT = D // P                 # dims per lane
    name = f"{'Self' if self_attn else 'Cross'}D{D}{'Bias' if bias else ''}{'' if shuffle else 'Smem'}"
    doc, args, tb = (BIAS_DOC, BIAS_ARGS, ", FV TB") if bias else ("", "", "")
    if self_attn:
        w(f"    /// <summary>D = {D}, Q and K/V in one buffer. grid = ceil(Nq / {QPG}) * H, group = {TH}.{doc}</summary>")
        w(f"    public static void {name}(FV S, FV O{tb}, int Nq, int Nk, int H, int qStride, int qOff, int kvStride, int kOff, int vOff{args})")
        Q = KV = "S"
    else:
        w(f"    /// <summary>D = {D}, Q and K/V in separate buffers. grid = ceil(Nq / {QPG}) * H, group = {TH}.{doc}</summary>")
        w(f"    public static void {name}(FV Q, FV KV, FV O{tb}, int Nq, int Nk, int H, int qStride, int qOff, int kvStride, int kOff, int vOff{args})")
        Q, KV = "Q", "KV"
    w("    {")
    w("        int qTile = Grid.IdxX / H, h = Grid.IdxX - qTile * H;")
    w(f"        int tid = Group.IdxX, p = tid & {P - 1}, ql = tid >> 2;")
    w(f"        int row = qTile * {QPG} + ql;")
    w("        bool ok = row < Nq;")
    w(f"        var ks = SharedMemory.Allocate<float>({BKT * D});")
    w(f"        var vs = SharedMemory.Allocate<float>({BKT * D});")
    if not shuffle:
        w(f"        var red = SharedMemory.Allocate<float>({BKT * P * QPG});   // partial dots [key][lane][query]")
    w(f"        long qb = (long)row * qStride + qOff + h * {D} + p;")
    w(f"        const float scale = {1.0 / (D ** 0.5)!r}f;")
    for t in range(DT):
        w(f"        float q{t} = ok ? {Q}[qb + {P * t}] * scale : 0f;")
    for t in range(DT):
        w(f"        float o{t} = 0f;")
    w("        float m = -1e30f, l = 0f;")
    if bias:    # a group-1 query adds its own bias to group-0 keys (bl); a group-0 query takes a group-1 key's bias (bhm = 1)
        w("        bool g = row + qBase >= split;")
        w("        float bq = TB[ok ? row + qBase : 0];")
        w("        float bl = g ? bq : 0f, bhm = g ? 0f : 1f;")
    loads = -(-BKT * D // TH)
    w(f"        for (int kb = 0; kb < Nk; kb += {BKT})")
    w("        {")
    for r in range(loads):
        if (r + 1) * TH <= BKT * D:
            w(f"            {{ int idx = {r * TH} + tid; int key = idx / {D}, d = idx - key * {D}; int gk = kb + key;")
        else:
            w(f"            if ({r * TH} + tid < {BKT * D}) {{ int idx = {r * TH} + tid; int key = idx / {D}, d = idx - key * {D}; int gk = kb + key;")
        w(f"              long kvb = (long)gk * kvStride + h * {D} + d;")
        w(f"              ks[idx] = gk < Nk ? {KV}[kvb + kOff] : 0f; vs[idx] = gk < Nk ? {KV}[kvb + vOff] : 0f; }}")
    w("            Group.Barrier();")
    # scores
    for j in range(BKT):
        terms = mac_chain((f"q{t}", f"ks[{j * D} + {P * t} + p]") for t in range(DT))
        w(f"            float s{j} = {terms};")
        if shuffle:
            w(f"            s{j} += Warp.ShuffleXor(s{j}, 1); s{j} += Warp.ShuffleXor(s{j}, 2);")
        else:
            w(f"            red[ql + {QPG} * (p + {P * j})] = s{j};")
    if not shuffle:
        w("            Group.Barrier();")
        for j in range(BKT):
            w(f"            s{j} = " + " + ".join(f"red[ql + {QPG * (P * j + k)}]" for k in range(P)) + ";")
    if bias:
        for j in range(BKT):
            w(f"            s{j} += kb + {j} >= split ? bhm * TB[kb + {j} < Nk ? kb + {j} : 0] : bl;")
    for j in range(BKT):
        w(f"            if (kb + {j} >= Nk) s{j} = -1e30f;")
    mx = "s0"
    for j in range(1, BKT):
        mx = f"MathF.Max({mx}, s{j})"
    w(f"            float mn = MathF.Max(m, {mx});")
    w("            float corr = IntrinsicMath.Fast.Exp(m - mn);")
    w("            m = mn;")
    for j in range(BKT):
        w(f"            float p{j} = IntrinsicMath.Fast.Exp(s{j} - mn);")
    w("            l = l * corr + (" + " + ".join(f"p{j}" for j in range(BKT)) + ");")
    for t in range(DT):
        terms = mac_chain(((f"p{j}", f"vs[{j * D} + {P * t} + p]") for j in range(BKT)), seed=f"o{t} * corr")
        w(f"            o{t} = {terms};")
    w("            Group.Barrier();")
    w("        }")
    w("        if (ok)")
    w("        {")
    w("            float inv = 1f / l;")
    w(f"            long ob = (long)row * H * {D} + h * {D} + p;")
    for t in range(DT):
        w(f"            O[ob + {P * t}] = o{t} * inv;")
    w("        }")
    w("    }")
    w("")

# Register-blocked D = 40 (12-09): the shuffle kernels at D = 40 issue ~40 FMAs a key against ~20 shared loads + 4 shuffles + 2 exps a thread (every lane of a query
# recomputes the exp): ~1.7 FMA a shared/shuffle op, under the 2 Turing needs to be FMA-bound (2060 Chrome: CrossD40 ~2.0 TFLOP/s). This form computes the scores as
# a small GEMM: a group owns RB_Q = 128 queries of a head, keys in tiles of RB_K = 32; a thread owns 4 queries x 4 keys of the score tile (16 FMAs a d from two 16-byte
# shared reads) and 4 queries x 5 output dims (dims ct + 8 t: conflict-free V reads). The 8 threads of a row group (consecutive lanes) share their queries' max
# with 3 xor-shuffles and pass the probabilities to each other with broadcast shuffles (4 a key) for P V. One exp a score. ~3.5 FMAs a shared/shuffle op.
# Shared memory: Q (scaled, transposed) 20 KB + K (transposed) 5 KB + V 5 KB = 30 KB: the host takes it where MaxSharedMemoryPerGroup allows (WebGPU adapters on
# desktop GPUs: 32 KB) and the backend shuffles; otherwise the D = 40 shuffle / Smem kernels above. Same grid as the D = 40 shuffle kernel (128 queries a group).
# exp (12-14): every score's exp and the running-max correction use IntrinsicMath.Fast.Exp (SpawnDev.ILGPU 5.4.75: the hardware exp2, within
# 4 + 1.25|x| ulp; arguments here are s - max <= 0). MathF.Exp became the accurate exp in 5.4.75 and made these kernels 2.6-2.8x slower on WebGPU
# (MathCost_MLHotPaths_Bench, RTX 4070: D40 self 17.05 -> 44.83 ms, D64 28.04 -> 79.14 ms); FlashAttention / PyTorch SDPA use the hardware exp too.
RB_D, RB_Q, RB_K = 40, 128, 32

VT_VLD = 9   # Vt: V row stride in F4 (36 floats), the same padding as the Pv kernels
def rb40_shared(vt):
    return (RB_Q * RB_D + RB_K * RB_D + (RB_D * VT_VLD * 4 if vt else RB_K * RB_D)) * 4

def kernel_rb40(self_attn, vt=False):
    D = RB_D
    name = f"{'Self' if self_attn else 'Cross'}D40{'Vt' if vt else 'Rb'}"
    if self_attn:
        w(f"    /// <summary>D = 40 register-blocked{', V transposed' if vt else ''}, Q and K/V in one buffer. grid = ceil(Nq / {RB_Q}) * H, group = {TH}; {rb40_shared(vt)} bytes of shared memory.</summary>")
        w(f"    public static void {name}(FV S, FV O, int Nq, int Nk, int H, int qStride, int qOff, int kvStride, int kOff, int vOff)")
        Q = KV = "S"
    else:
        w(f"    /// <summary>D = 40 register-blocked{', V transposed' if vt else ''}, Q and K/V in separate buffers. grid = ceil(Nq / {RB_Q}) * H, group = {TH}; {rb40_shared(vt)} bytes of shared memory.</summary>")
        if not vt:
            w('    [global::SpawnDev.ILGPU.PrecompiledKernel(global::ILGPU.Runtime.AcceleratorType.WebGPU, "WebGPU-Dekker-Subgroups-NativeF16", GroupSize = 256)]')
        w(f"    public static void {name}(FV Q, FV KV, FV O, int Nq, int Nk, int H, int qStride, int qOff, int kvStride, int kOff, int vOff)")
        Q, KV = "Q", "KV"
    w("    {")
    w("        int qTile = Grid.IdxX / H, h = Grid.IdxX - qTile * H;")
    w("        int tid = Group.IdxX, ct = tid & 7, rg = tid >> 3;   // ct: key / dim column of the row group; rg: queries 4 rg .. 4 rg + 3")
    w("        int lane0 = Warp.LaneIdx & ~7;                       // the row group's first lane (its 8 threads are consecutive lanes)")
    # 12-15: qs / ks are F4 arrays STORED as whole F4s (4 consecutive queries / keys at one d, one thread): before, threads wrote single floats that the
    # compute loop read as F4, a WGSL data race (8.5.1.3) that Apple Metal exposed (TJ's DAv3 Mac depth bug) and that SpawnDev.ILGPU 5.4.76 answers by
    # scalar-backing the array (this kernel +19% on an RTX 4070). Same values in the same places: bit-identical. Global reads stay coalesced along d.
    w(f"        var qs4 = SharedMemory.Allocate<F4>({D * RB_Q // 4});   // float qs[d * {RB_Q} + query] = qs4[d * {RB_Q // 4} + query / 4], scaled by 1 / sqrt(D)")
    w(f"        var ks4 = SharedMemory.Allocate<F4>({D * RB_K // 4});   // float ks[d * {RB_K} + key] = ks4[d * {RB_K // 4} + key / 4]")
    if vt:
        w(f"        var vt4 = SharedMemory.Allocate<F4>({D * VT_VLD});   // V transposed: float vt[d * {VT_VLD * 4} + key] = vt4[d * {VT_VLD} + key / 4] (rows padded: the 8 columns' F4 reads hit distinct banks)")
    else:
        w(f"        var vs = SharedMemory.Allocate<float>({RB_K * D});   // vs[key * {D} + d]")
    w(f"        const float scale = {1.0 / (D ** 0.5)!r}f;")
    w(f"        int qBase = qTile * {RB_Q};")
    w(f"        // the group's queries, once: item it = tid + 256 i -> d it % {D}, queries 4 (it / {D}) .. + 3 (consecutive threads: consecutive d, coalesced)")
    for i in range(RB_Q * D // 4 // TH):
        w(f"        {{ int it = {i * TH} + tid; int q4 = it / {D}, d = it - q4 * {D}; int gq = qBase + 4 * q4; int qa = qOff + h * {D} + d;")
        w(f"          qs4.AsAligned16()[d * {RB_Q // 4} + q4] = new F4 {{ " + ", ".join(f"{'XYZW'[c]} = gq + {c} < Nq ? {Q}[(gq + {c}) * qStride + qa] * scale : 0f" for c in range(4)) + " }; }")
    for r in range(4):
        w(f"        float m{r} = -1e30f, l{r} = 0f;")
        w("        " + " ".join(f"float o{r}_{t} = 0f;" for t in range(5)))
    w(f"        for (int kb = 0; kb < Nk; kb += {RB_K})")
    w("        {")
    w(f"            // K, transposed: item it -> d it % {D}, keys 4 (it / {D}) .. + 3; {RB_K * D // 4} items (consecutive threads: consecutive d, coalesced)")
    for i in range(-(-(RB_K * D // 4) // TH)):
        lo = i * TH
        cond = "" if lo + TH <= RB_K * D // 4 else f"if (tid < {RB_K * D // 4 - lo}) "
        w(f"            {cond}{{ int it = {lo} + tid; int k4 = it / {D}, d = it - k4 * {D}; int gk = kb + 4 * k4; int ka = kOff + h * {D} + d;")
        w(f"              ks4.AsAligned16()[d * {RB_K // 4} + k4] = new F4 {{ " + ", ".join(f"{'XYZW'[c]} = gk + {c} < Nk ? {KV}[(gk + {c}) * kvStride + ka] : 0f" for c in range(4)) + " }; }")
    if vt:
        w(f"            // V, transposed like K (item it -> d it % {D}, keys 4 (it / {D}) .. + 3; whole F4 stores)")
        for i in range(-(-(RB_K * D // 4) // TH)):
            lo = i * TH
            cond = "" if lo + TH <= RB_K * D // 4 else f"if (tid < {RB_K * D // 4 - lo}) "
            w(f"            {cond}{{ int it = {lo} + tid; int k4 = it / {D}, d = it - k4 * {D}; int gk = kb + 4 * k4; int va = vOff + h * {D} + d;")
            w(f"              vt4.AsAligned16()[d * {VT_VLD} + k4] = new F4 {{ " + ", ".join(f"{'XYZW'[c]} = gk + {c} < Nk ? {KV}[(gk + {c}) * kvStride + va] : 0f" for c in range(4)) + " }; }")
    else:
        w(f"            // V: element e -> key e / 40, d e % 40 (coalesced)")
        for i in range(RB_K * D // TH):
            w(f"            {{ int e = {i * TH} + tid; int key = e / {D}, d = e - key * {D}; int gk = kb + key; vs[e] = gk < Nk ? {KV}[gk * kvStride + vOff + h * {D} + d] : 0f; }}")
    w("            Group.Barrier();")
    for r in range(4):
        w("            " + " ".join(f"float s{r}_{j} = 0f;" for j in range(4)))
    w(f"            for (int d = 0; d < {D}; d++)")
    w("            {")
    w(f"                var qa = qs4.AsAligned16()[d * {RB_Q // 4} + rg]; var kk = ks4.AsAligned16()[d * {RB_K // 4} + ct];")
    comp = "XYZW"
    for r in range(4):
        w("                " + " ".join(f"s{r}_{j} = float.MultiplyAddEstimate(qa.{comp[r]}, kk.{comp[j]}, s{r}_{j});" for j in range(4)))
    w("            }")
    w(f"            int key0 = kb + ct * 4;")
    for j in range(4):
        w(f"            if (key0 + {j} >= Nk) {{ " + " ".join(f"s{r}_{j} = -1e30f;" for r in range(4)) + " }")
    for r in range(4):
        w(f"            {{ float mx = MathF.Max(MathF.Max(s{r}_0, s{r}_1), MathF.Max(s{r}_2, s{r}_3));")
        w("              mx = MathF.Max(mx, Warp.ShuffleXor(mx, 1)); mx = MathF.Max(mx, Warp.ShuffleXor(mx, 2)); mx = MathF.Max(mx, Warp.ShuffleXor(mx, 4));")
        w(f"              float mn = MathF.Max(m{r}, mx); float corr = IntrinsicMath.Fast.Exp(m{r} - mn); m{r} = mn;")
        w("              " + " ".join(f"s{r}_{j} = IntrinsicMath.Fast.Exp(s{r}_{j} - mn);" for j in range(4)))
        w(f"              l{r} = l{r} * corr + ((s{r}_0 + s{r}_1) + (s{r}_2 + s{r}_3));")
        w("              " + " ".join(f"o{r}_{t} *= corr;" for t in range(5)) + " }")
    w("            // P V: key c's probabilities live in lane c / 4 of the row group (s_r_(c % 4))")
    if vt:
        for k4 in range(RB_K // 4):
            w(f"            {{ " + " ".join(f"var v{t} = vt4.AsAligned16()[{(8 * t) * VT_VLD} + ct * {VT_VLD} + {k4}];" for t in range(5)))
            for j in range(4):
                w(f"              {{ " + " ".join(f"float p{r} = Warp.Shuffle(s{r}_{j}, lane0 + {k4});" for r in range(4)))
                for r in range(4):
                    w("                " + " ".join(f"o{r}_{t} = float.MultiplyAddEstimate(p{r}, v{t}.{'XYZW'[j]}, o{r}_{t});" for t in range(5)))
                w("              }")
            w("            }")
    else:
        for c in range(RB_K):
            src, j = c >> 2, c & 3
            w(f"            {{ " + " ".join(f"float p{r} = Warp.Shuffle(s{r}_{j}, lane0 + {src});" for r in range(4)))
            w("              " + " ".join(f"float v{t} = vs[{c * D + 8 * t} + ct];" for t in range(5)))
            for r in range(4):
                w("              " + " ".join(f"o{r}_{t} = float.MultiplyAddEstimate(p{r}, v{t}, o{r}_{t});" for t in range(5)))
            w("            }")
    w("            Group.Barrier();")
    w("        }")
    for r in range(4):
        w(f"        l{r} += Warp.ShuffleXor(l{r}, 1); l{r} += Warp.ShuffleXor(l{r}, 2); l{r} += Warp.ShuffleXor(l{r}, 4);")
        w(f"        {{ int row = qBase + rg * 4 + {r};")
        w("          if (row < Nq)")
        w("          {")
        w(f"            float inv = 1f / l{r};")
        w(f"            int ob = row * H * {D} + h * {D} + ct;")
        w("            " + " ".join(f"O[ob + {8 * t}] = o{r}_{t} * inv;" for t in range(5)))
        w("          }")
        w("        }")
    w("    }")
    w("")

# 12-15 (Plans/sd15-onnx-unet-speed-2026-12-07.md, "SelfD40Rb, where the time goes"): the P V step of kernel_rb40 issues ~2.2 FMAs a memory / shuffle op
# (per key 4 broadcast shuffles + 5 scalar V loads for 20 FMAs), what holds SelfD40Rb near ~2.6 TFLOP/s on Lore's RTX 2060. This variant (Pv) puts P through
# shared memory and stores V transposed: per 4 keys a thread reads 4 P float4s (the 4 queries of one key) + 5 V float4s (4 keys of one dim) for 80 FMAs,
# ~8.9 an op. Room: 64 queries a group, 128 threads (Q 10 KB + K 5 KB + V 5.6 KB (rows padded to 36 floats: the 8 columns' float4 reads hit distinct banks)
# + P 8 KB = 28.6 KB, inside the 32 KB the WebGPU adapters give). Every shared array is written as WHOLE F4s by one thread (WGSL 8.5.1.3). The same
# scores, softmax, and the keys added in the same ascending order: bit-identical to kernel_rb40. Picked by DiTKernels.UseRb40Pv (A/B until measured).
PV_Q, PV_K, PV_TH, PV_VLD = 64, 32, 128, 9   # PV_VLD: V row stride in F4 (36 floats)

def kernel_rb40pv(self_attn):
    D = RB_D
    name = f"{'Self' if self_attn else 'Cross'}D40Pv"
    shared = (PV_Q * D + PV_K * D + D * PV_VLD * 4 + PV_K * PV_Q) * 4
    if self_attn:
        w(f"    /// <summary>D = 40 register-blocked with P through shared memory, Q and K/V in one buffer. grid = ceil(Nq / {PV_Q}) * H, group = {PV_TH}; {shared} bytes of shared memory.</summary>")
        w(f"    public static void {name}(FV S, FV O, int Nq, int Nk, int H, int qStride, int qOff, int kvStride, int kOff, int vOff)")
        Q = KV = "S"
    else:
        w(f"    /// <summary>D = 40 register-blocked with P through shared memory, Q and K/V in separate buffers. grid = ceil(Nq / {PV_Q}) * H, group = {PV_TH}; {shared} bytes of shared memory.</summary>")
        w(f"    public static void {name}(FV Q, FV KV, FV O, int Nq, int Nk, int H, int qStride, int qOff, int kvStride, int kOff, int vOff)")
        Q, KV = "Q", "KV"
    w("    {")
    w("        int qTile = Grid.IdxX / H, h = Grid.IdxX - qTile * H;")
    w("        int tid = Group.IdxX, ct = tid & 7, rg = tid >> 3;   // ct: key / dim column of the row group; rg: queries 4 rg .. 4 rg + 3")
    w(f"        var qs4 = SharedMemory.Allocate<F4>({D * PV_Q // 4});   // float qs[d * {PV_Q} + query] = qs4[d * {PV_Q // 4} + query / 4], scaled by 1 / sqrt(D)")
    w(f"        var ks4 = SharedMemory.Allocate<F4>({D * PV_K // 4});   // float ks[d * {PV_K} + key] = ks4[d * {PV_K // 4} + key / 4]")
    w(f"        var vt4 = SharedMemory.Allocate<F4>({D * PV_VLD});   // V transposed: float vt[d * {PV_VLD * 4} + key] = vt4[d * {PV_VLD} + key / 4] (rows padded)")
    w(f"        var ps4 = SharedMemory.Allocate<F4>({PV_K * PV_Q // 4});   // P: float p[key * {PV_Q} + query] = ps4[key * {PV_Q // 4} + query / 4]")
    w(f"        const float scale = {1.0 / (D ** 0.5)!r}f;")
    w(f"        int qBase = qTile * {PV_Q};")
    for i in range(PV_Q * D // 4 // PV_TH):
        w(f"        {{ int it = {i * PV_TH} + tid; int q4 = it / {D}, d = it - q4 * {D}; int gq = qBase + 4 * q4; int qa = qOff + h * {D} + d;")
        w(f"          qs4.AsAligned16()[d * {PV_Q // 4} + q4] = new F4 {{ " + ", ".join(f"{'XYZW'[c]} = gq + {c} < Nq ? {Q}[(gq + {c}) * qStride + qa] * scale : 0f" for c in range(4)) + " }; }")
    for r in range(4):
        w(f"        float m{r} = -1e30f, l{r} = 0f;")
        w("        " + " ".join(f"float o{r}_{t} = 0f;" for t in range(5)))
    w(f"        for (int kb = 0; kb < Nk; kb += {PV_K})")
    w("        {")
    w(f"            // K and V, both transposed (item it -> d it % {D}, keys 4 (it / {D}) .. + 3; consecutive threads: consecutive d, coalesced)")
    n = PV_K * D // 4
    for i in range(-(-n // PV_TH)):
        lo = i * PV_TH
        cond = "" if lo + PV_TH <= n else f"if (tid < {n - lo}) "
        w(f"            {cond}{{ int it = {lo} + tid; int k4 = it / {D}, d = it - k4 * {D}; int gk = kb + 4 * k4; int ka = kOff + h * {D} + d, va = vOff + h * {D} + d;")
        w(f"              ks4.AsAligned16()[d * {PV_K // 4} + k4] = new F4 {{ " + ", ".join(f"{'XYZW'[c]} = gk + {c} < Nk ? {KV}[(gk + {c}) * kvStride + ka] : 0f" for c in range(4)) + " };")
        w(f"              vt4.AsAligned16()[d * {PV_VLD} + k4] = new F4 {{ " + ", ".join(f"{'XYZW'[c]} = gk + {c} < Nk ? {KV}[(gk + {c}) * kvStride + va] : 0f" for c in range(4)) + " }; }")
    w("            Group.Barrier();")
    for r in range(4):
        w("            " + " ".join(f"float s{r}_{j} = 0f;" for j in range(4)))
    w(f"            for (int d = 0; d < {D}; d++)")
    w("            {")
    w(f"                var qa = qs4.AsAligned16()[d * {PV_Q // 4} + rg]; var kk = ks4.AsAligned16()[d * {PV_K // 4} + ct];")
    comp = "XYZW"
    for r in range(4):
        w("                " + " ".join(f"s{r}_{j} = float.MultiplyAddEstimate(qa.{comp[r]}, kk.{comp[j]}, s{r}_{j});" for j in range(4)))
    w("            }")
    w(f"            int key0 = kb + ct * 4;")
    for j in range(4):
        w(f"            if (key0 + {j} >= Nk) {{ " + " ".join(f"s{r}_{j} = -1e30f;" for r in range(4)) + " }")
    for r in range(4):
        w(f"            {{ float mx = MathF.Max(MathF.Max(s{r}_0, s{r}_1), MathF.Max(s{r}_2, s{r}_3));")
        w("              mx = MathF.Max(mx, Warp.ShuffleXor(mx, 1)); mx = MathF.Max(mx, Warp.ShuffleXor(mx, 2)); mx = MathF.Max(mx, Warp.ShuffleXor(mx, 4));")
        w(f"              float mn = MathF.Max(m{r}, mx); float corr = IntrinsicMath.Fast.Exp(m{r} - mn); m{r} = mn;")
        w("              " + " ".join(f"s{r}_{j} = IntrinsicMath.Fast.Exp(s{r}_{j} - mn);" for j in range(4)))
        w(f"              l{r} = l{r} * corr + ((s{r}_0 + s{r}_1) + (s{r}_2 + s{r}_3));")
        w("              " + " ".join(f"o{r}_{t} *= corr;" for t in range(5)) + " }")
    w("            // P to shared memory: this thread's keys ct * 4 + j, its 4 queries as one F4 each")
    for j in range(4):
        w(f"            ps4.AsAligned16()[(ct * 4 + {j}) * {PV_Q // 4} + rg] = new F4 {{ X = s0_{j}, Y = s1_{j}, Z = s2_{j}, W = s3_{j} }};")
    w("            Group.Barrier();")
    w(f"            // P V, keys in ascending order (as kernel_rb40): per 4 keys 5 V F4s (dims ct + 8 t) + 4 P F4s (one a key) for 80 FMAs")
    w(f"            for (int k4 = 0; k4 < {PV_K // 4}; k4++)")
    w("            {")
    w("                " + " ".join(f"var v{t} = vt4.AsAligned16()[(ct + {8 * t}) * {PV_VLD} + k4];" for t in range(5)))
    for c in range(4):
        w(f"                {{ var p = ps4.AsAligned16()[(k4 * 4 + {c}) * {PV_Q // 4} + rg];")
        for r in range(4):
            w("                  " + " ".join(f"o{r}_{t} = float.MultiplyAddEstimate(p.{comp[r]}, v{t}.{comp[c]}, o{r}_{t});" for t in range(5)))
        w("                }")
    w("            }")
    w("            Group.Barrier();")
    w("        }")
    for r in range(4):
        w(f"        l{r} += Warp.ShuffleXor(l{r}, 1); l{r} += Warp.ShuffleXor(l{r}, 2); l{r} += Warp.ShuffleXor(l{r}, 4);")
        w(f"        {{ int row = qBase + rg * 4 + {r};")
        w("          if (row < Nq)")
        w("          {")
        w(f"            float inv = 1f / l{r};")
        w(f"            int ob = row * H * {D} + h * {D} + ct;")
        w("            " + " ".join(f"O[ob + {8 * t}] = o{r}_{t} * inv;" for t in range(5)))
        w("          }")
        w("        }")
    w("    }")
    w("")

w("// <auto-generated> by tools/trellis2-harness/reference/gen_tiled_attention.py - edit the generator, not this file. </auto-generated>")
w("using ILGPU;")
w("using ILGPU.Runtime;")
w("")
w("namespace SpawnDev.ILGPU.ML.Trellis2;")
w("")
w("using FV = ArrayView1D<float, Stride1D.Dense>;")
w("")
w("/// <summary>Portable flash attention for every backend (see the generator for the layout).</summary>")
w("internal static class TiledAttention")
w("{")
w(f"    /// <summary>Queries per group: shuffle kernels ({SP} lanes x {SQT} queries per thread), *Smem kernels.</summary>")
w(f"    public const int QueriesPerGroup = {(TH // SP) * SQT}, QueriesPerGroupSmem = {QPG}, Threads = {TH}, LanesPerQuery = {SP};")
w("    /// <summary>The queries a group of the shuffle kernel at head width <paramref name=\"D\"/> (per-width shapes; the grid is ceil(Nq / this) * H).</summary>")
w("    public static int QueriesPerGroupFor(int D) => D switch { " + "".join(f"{d} => {(TH // p) * qt}, " for d, (p, qt) in SHAPES.items()) + "_ => QueriesPerGroup };")
w(f"    /// <summary>The register-blocked D = 40 kernels (CrossD40Rb / SelfD40Rb): queries a group, and the shared memory they need (the host checks MaxSharedMemoryPerGroup).</summary>")
w(f"    public const int QueriesPerGroupRb40 = {RB_Q}, SharedBytesRb40 = {(RB_Q * RB_D + 2 * RB_K * RB_D) * 4};")
w(f"    /// <summary>The D = 40 kernels with P through shared memory (CrossD40Pv / SelfD40Pv): queries and threads a group, and their shared memory.</summary>")
w(f"    public const int QueriesPerGroupPv40 = {PV_Q}, ThreadsPv40 = {PV_TH}, SharedBytesPv40 = {(PV_Q * RB_D + PV_K * RB_D + RB_D * PV_VLD * 4 + PV_K * PV_Q) * 4};")
w(f"    /// <summary>The register-blocked D = 40 kernels with V transposed (CrossD40Vt / SelfD40Vt): the Rb grid and group, and their shared memory.</summary>")
w(f"    public const int SharedBytesVt40 = {rb40_shared(True)};")
w("")
w("")
for D in (128, 64, 160, 80, 40):   # 160 / 80 / 40: the SD 1.x UNet's head widths (8 heads over 1280 / 640 / 320 channels)
    for sh in (True, False):
        kernel(D, False, sh)
        kernel(D, True, sh)
for sh in (True, False):               # the two-group bias variants (D = 128: LTX-2's video self-attention with keyframe guides); appended, so the kernels above stay as they were
    kernel(128, False, sh, bias=True)
    kernel(128, True, sh, bias=True)
kernel_rb40(False)                      # appended: the register-blocked D = 40 pair
kernel_rb40(True)
kernel_rb40pv(False)                    # appended: the D = 40 pair with P through shared memory (12-15, A/B)
kernel_rb40pv(True)
kernel_rb40(False, vt=True)             # appended: the register-blocked pair with V transposed (12-15: Pv lost occupancy on Turing; this keeps Rb's)
kernel_rb40(True, vt=True)
w("}")

open(sys.argv[1], "w", encoding="utf-8", newline="\n").write("\n".join(out) + "\n")
print("wrote", sys.argv[1], len(out), "lines")
