"""Writes SpawnDev.ILGPU.ML/Kernels/PromptAttention.Generated.cs: a prompt's attention in blocks, for heads of 64, 128, 256 and 512 values.
     py -3.13 tools/llm-bench/gen_prompt_attention.py > SpawnDev.ILGPU.ML/Kernels/PromptAttention.Generated.cs
A group: 32 queries (the rows of a block times the heads that share a K/V head) against 64 keys at a time. A thread scores A queries x B keys, then sums C queries x W values. D..: 64 threads, queries and weights in fp32.
Pairs..: queries and weights lie in pairs of fp16, so that a fetched word serves twice as many products. Loads are the limit in Chrome (16 words a clock and unit beside 128 products), and only with pairs do larger blocks pay.
Their output is written in fours: a row's place is then a multiple of four for every compiler. With an offset nobody knows the multiple of, Chrome on Windows keeps 128 addresses in registers beside the 128 sums (2027-01-01, RTX 2060: 5,450 -> 4,858 us).
tools/browser-probes/attention_forms.js has the trials. See PromptAttention.cs."""
V = 32          # queries
out = []; L = lambda s, n=2: out.append('    ' * n + s)
def kernel(D, C, W, A=4, B=8, KEYS=64, pairs=False):
    NK = KEYS // B; T = V // A * NK; vals = D // W; assert V // C * vals == T
    PM = 0 if pairs else V * KEYS; PS = PM + V * NK; SM = PS + V * NK; SL, CR, MN, INV, ALL = SM + V, SM + 2 * V, SM + 3 * V, SM + 4 * V, SM + 5 * V
    L(f'/// <summary>Heads of {D} values, {T} threads, {KEYS} keys at a time.</summary>', 1)
    L(f'public static void {"Pairs" if pairs else "D"}{D}<T>({"ArrayView<uint>" if pairs else "FV"} q, ArrayView<uint> keys, ArrayView<uint> values, {"ArrayView<F4>" if pairs else "FV"} att, int R, int H, int kvH, int p, int window, float scale) where T : struct, IPair', 1); L('{', 1)
    L('int t = Group.IdxX, G = H / kvH, rowsPer = Queries / G, hk = Grid.IdxX % kvH, r0 = Grid.IdxX / kvH * rowsPer, rows = IntrinsicMath.Min(rowsPer, R - r0), last = p + r0 + rows - 1, first = IntrinsicMath.Max(0, p + r0 - window + 1);')
    L(f'int vb = t / {NK} * {A}, kb = t % {NK} * {B}, ob = t / {vals} * {C}, at = t % {vals} * {W // 2}, row = kvH * {D // 2}; {"" if pairs else "float up = T.Up();"}')
    L(f'var sh = SharedMemory.Allocate<float>({ALL}); {f"var wt = SharedMemory.Allocate<uint>({V * KEYS // 2}); " if pairs else ""}if (t < {V}) {{ sh[{SM} + t] = Nothing; sh[{SL} + t] = 0f; }}')
    for v in range(A): L(f'int qr{v} = (vb + {v}) / G, q{v} = (IntrinsicMath.Min(r0 + qr{v}, R - 1) * H + hk * G + (vb + {v}) % G) * {D // 2 if pairs else D}, to{v} = qr{v} < rows ? p + r0 + qr{v} : -1; var qv{v} = q.SubView(q{v}, {D // 2 if pairs else D});')
    for v in range(C): L(f'int n{v} = ob + {v}, or{v} = n{v} / G, o{v} = (IntrinsicMath.Min(r0 + or{v}, R - 1) * H + hk * G + n{v} % G) * {D // 4 if pairs else D} + {f't % {vals} * {W // 4}' if pairs else 'at * 2'}; var a{v} = att.SubView(o{v}, {W // 4 if pairs else W});')
    L(f'for (int j0 = first; j0 <= last; j0 += {KEYS})'); L('{')
    # 1. scores: 4 queries x 8 keys a thread
    for v in range(A): L('float ' + ', '.join(f's{v}{k} = 0f' for k in range(B)) + ';', 3)
    L('int ' + ', '.join(f'k{k} = (IntrinsicMath.Min(j0 + kb + {k}, last) * kvH + hk) * {D // 2}' for k in range(B)) + ';', 3); L(' '.join(f'var kv{k} = keys.SubView(k{k}, {D // 2});' for k in range(B)), 3)
    L(f'for (int d = 0; d < {D // 2}; d += 2)', 3); L('{', 3)
    for i in range(2):
        L('{', 4)
        if pairs: L(' '.join(f'uint u{v} = qv{v}[d + {i}]; float x{v} = First(u{v}), y{v} = Second(u{v});' for v in range(A)), 5)
        else: L('float ' + ', '.join(f'x{v} = qv{v}[2 * d + {2 * i}] * up, y{v} = qv{v}[2 * d + {2 * i + 1}] * up' for v in range(A)) + ';', 5)
        load = lambda k: f'uint w{k} = kv{k}[d + {i}];'; split = lambda k: f'float g{k} = T.Low(w{k}), b{k} = T.High(w{k});'; mad = lambda v, k: f's{v}{k} = float.MultiplyAddEstimate(y{v}, b{k}, float.MultiplyAddEstimate(x{v}, g{k}, s{v}{k}));'
        for k in range(B): L(load(k) + ' ' + split(k), 5); L(' '.join(mad(v, k) for v in range(A)), 5)
        L('}', 4)
    L('}', 3)
    for v in range(A):
        L(' '.join(f's{v}{k} = Seen(j0 + kb + {k}, to{v}, window) ? s{v}{k} * scale : Nothing;' for k in range(B)), 3)
        L(f'sh[{PM} + (vb + {v}) * {NK} + t % {NK}] = Most(Most(s{v}0, s{v}1, s{v}2, s{v}3), Most(s{v}4, s{v}5, s{v}6, s{v}7));', 3); assert B == 8
    L('Group.Barrier();', 3)
    # 2. weights over the largest score so far
    for v in range(A):
        L('{', 3); L(f'float most = Nothing; for (int i = 0; i < {NK}; i++) most = MathF.Max(most, sh[{PM} + (vb + {v}) * {NK} + i]);', 4)
        L(f'float old = sh[{SM} + vb + {v}], now = MathF.Max(old, most); int w = {f'(vb + {v}) * {KEYS // 2} + t % {NK} * {B // 2}' if pairs else f'(vb + {v}) * {KEYS} + kb'};', 4)
        L('float ' + ', '.join(f'e{k} = Weight(s{v}{k}, now)' for k in range(B)) + ';', 4)
        L(' '.join(f'wt[w + {k}] = Pair(e{2 * k} * WeightScale, e{2 * k + 1} * WeightScale);' for k in range(B // 2)) if pairs else ' '.join(f'sh[w + {k}] = e{k};' for k in range(B)), 4)
        L(f'sh[{PS} + (vb + {v}) * {NK} + t % {NK}] = ' + ' + '.join(f'e{k}' for k in range(B)) + f'; if (kb == 0) {{ sh[{CR} + vb + {v}] = Weight(old, now); sh[{MN} + vb + {v}] = now; }}', 4); L('}', 3)
    L('Group.Barrier();', 3)
    L(f'if (t < {V}) {{ float sum = 0f; for (int i = 0; i < {NK}; i++) sum += sh[{PS} + t * {NK} + i]; sum += sh[{SL} + t] * sh[{CR} + t]; sh[{SL} + t] = sum; sh[{INV} + t] = j0 + {KEYS} > last ? 1f / {'(sum * WeightScale)' if pairs else 'sum'} : 1f; sh[{SM} + t] = sh[{MN} + t]; }}', 3)
    # 3. values: C queries x W values a thread; between tiles the sums lie in the output
    for v in range(C):
        read = ' '.join(f'var b{i} = a{v}[{i}];' for i in range(W // 4)) + ' ' if pairs else ''; old = lambda x: f'b{x // 4}.{"ABCD"[x % 4]}' if pairs else f'a{v}[{x}]'
        L('float ' + ', '.join(f'v{v}_{x} = 0f' for x in range(W)) + f'; if (j0 != first) {{ float f = sh[{CR} + n{v}]; {read}' + ' '.join(f'v{v}_{x} = {old(x)} * f;' for x in range(W)) + ' }', 3)
    L(f'int end = IntrinsicMath.Min({KEYS}, last + 1 - j0), va = (j0 * kvH + hk) * {D // 2} + at;', 3)
    def key(at, weight):        # the values of a key times its weights
        L(f'var vv = values.SubView({at}, {W // 2});', 4)
        L(' '.join(f'uint w{x} = vv[{x}]; float c{2 * x} = T.Low(w{x}), c{2 * x + 1} = T.High(w{x});' for x in range(W // 2)), 4)
        for v in range(C): L(f'{{ float w = {weight(v)}; ' + ' '.join(f'v{v}_{x} = float.MultiplyAddEstimate(w, c{x}, v{v}_{x});' for x in range(W)) + ' }', 4)
    if pairs:
        L('for (int j = 0, half = 0; j < end; j += 2, half++, va += 2 * row)', 3); L('{', 3)
        L(' '.join(f'uint p{v} = wt[n{v} * {KEYS // 2} + half];' for v in range(C)), 4)
        L('{', 3); key('va', lambda v: f'First(p{v})'); L('}', 3)
        L('{       // behind the last key: that one again, its weight is zero (what lies there may be NaN)', 3); key('j + 1 < end ? va + row : va', lambda v: f'Second(p{v})'); L('}', 3)
    else:
        L('for (int j = 0; j < end; j++, va += row)', 3); L('{', 3); key('va', lambda v: f'sh[n{v} * {KEYS} + j] * up')
    L('}', 3)
    L('Group.Barrier();     // the sums of weights are written, the weights read', 3)
    for v in range(C): L(f'if (or{v} < rows) {{ float f = sh[{INV} + n{v}]; ' + (' '.join(f'a{v}[{i}] = new F4 {{ ' + ', '.join(f'{"ABCD"[x]} = v{v}_{4 * i + x} * f' for x in range(4)) + ' };' for i in range(W // 4)) if pairs else ' '.join(f'a{v}[{x}] = v{v}_{x} * f;' for x in range(W))) + ' }', 3)
    L('}'); L('}', 1); out.append('')
print('''// Written by tools/llm-bench/gen_prompt_attention.py; change that, not this.
using ILGPU;
using ILGPU.Runtime;
using FV = ILGPU.Runtime.ArrayView1D<float, ILGPU.Stride1D.Dense>;

namespace SpawnDev.ILGPU.ML.Kernels;

internal static partial class PromptAttention
{''')
kernel(64, 8, 4); kernel(128, 8, 8); kernel(256, 16, 8); kernel(512, 32, 8); kernel(64, 16, 4, 8, pairs=True); kernel(128, 16, 8, 8, pairs=True); kernel(256, 16, 8, 8, KEYS=128, pairs=True); kernel(512, 32, 8, 8, KEYS=128, pairs=True); print('\n'.join(out).rstrip() + '\n}')
