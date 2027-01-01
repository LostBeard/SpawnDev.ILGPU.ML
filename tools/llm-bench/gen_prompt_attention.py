"""Writes SpawnDev.ILGPU.ML/Kernels/PromptAttention.Generated.cs: a prompt's attention in blocks, for heads of 64, 128 and 256 values.
     py -3.13 tools/llm-bench/gen_prompt_attention.py > SpawnDev.ILGPU.ML/Kernels/PromptAttention.Generated.cs
A group: 32 queries (the rows of a block times the heads that share a K/V head) against 64 keys at a time, 64 threads. A thread scores 4 queries x 8 keys, then sums 8 queries x D / 16 or so values. See PromptAttention.cs."""
V, KEYS, A, B, NK = 32, 64, 4, 8, 8          # queries, keys, a thread's queries and keys, its parts of the keys
P, PM, PS = 0, V * KEYS, V * KEYS + V * NK; SM = PS + V * NK; SL, CR, MN, INV, ALL = SM + V, SM + 2 * V, SM + 3 * V, SM + 4 * V, SM + 5 * V
out = []; L = lambda s, n=2: out.append('    ' * n + s)
def kernel(D, C, W):
    vals = D // W; assert V // C * vals == 64
    L(f'/// <summary>Heads of {D} values.</summary>', 1)
    L(f'public static void D{D}<T>(FV q, ArrayView<uint> keys, ArrayView<uint> values, FV att, int R, int H, int kvH, int p, int window, float scale) where T : struct, IPair', 1); L('{', 1)
    L('int t = Group.IdxX, G = H / kvH, rowsPer = Queries / G, hk = Grid.IdxX % kvH, r0 = Grid.IdxX / kvH * rowsPer, rows = IntrinsicMath.Min(rowsPer, R - r0), last = p + r0 + rows - 1, first = IntrinsicMath.Max(0, p + r0 - window + 1);')
    L(f'int vb = t / {NK} * {A}, kb = t % {NK} * {B}, ob = t / {vals} * {C}, at = t % {vals} * {W // 2}, row = kvH * {D // 2}; float up = T.Up();')
    L(f'var sh = SharedMemory.Allocate<float>({ALL}); if (t < {V}) {{ sh[{SM} + t] = Nothing; sh[{SL} + t] = 0f; }}')
    for v in range(A): L(f'int qr{v} = (vb + {v}) / G, q{v} = (IntrinsicMath.Min(r0 + qr{v}, R - 1) * H + hk * G + (vb + {v}) % G) * {D}, to{v} = qr{v} < rows ? p + r0 + qr{v} : -1, from{v} = to{v} - window; var qv{v} = q.SubView(q{v}, {D});')
    for v in range(C): L(f'int n{v} = ob + {v}, or{v} = n{v} / G, o{v} = (IntrinsicMath.Min(r0 + or{v}, R - 1) * H + hk * G + n{v} % G) * {D} + at * 2; var a{v} = att.SubView(o{v}, {W});')
    L('for (int j0 = first; j0 <= last; j0 += Keys)'); L('{')
    # 1. scores: 4 queries x 8 keys a thread
    for v in range(A): L('float ' + ', '.join(f's{v}{k} = 0f' for k in range(B)) + ';', 3)
    L('int ' + ', '.join(f'k{k} = (IntrinsicMath.Min(j0 + kb + {k}, last) * kvH + hk) * {D // 2}' for k in range(B)) + ';', 3); L(' '.join(f'var kv{k} = keys.SubView(k{k}, {D // 2});' for k in range(B)), 3)
    L(f'for (int d = 0; d < {D // 2}; d += 2)', 3); L('{', 3)
    for i in range(2):
        L('{', 4); L('float ' + ', '.join(f'x{v} = qv{v}[2 * d + {2 * i}] * up, y{v} = qv{v}[2 * d + {2 * i + 1}] * up' for v in range(A)) + ';', 5)
        load = lambda k: f'uint w{k} = kv{k}[d + {i}];'; split = lambda k: f'float g{k} = T.Low(w{k}), b{k} = T.High(w{k});'; mad = lambda v, k: f's{v}{k} = float.MultiplyAddEstimate(y{v}, b{k}, float.MultiplyAddEstimate(x{v}, g{k}, s{v}{k}));'
        for k in range(B): L(load(k) + ' ' + split(k), 5); L(' '.join(mad(v, k) for v in range(A)), 5)
        L('}', 4)
    L('}', 3)
    for v in range(A):
        L(' '.join(f's{v}{k} = Seen(j0 + kb + {k}, from{v}, to{v}) ? s{v}{k} * scale : Nothing;' for k in range(B)), 3)
        L(f'sh[{PM} + (vb + {v}) * {NK} + t % {NK}] = Most(Most(s{v}0, s{v}1, s{v}2, s{v}3), Most(s{v}4, s{v}5, s{v}6, s{v}7));', 3)
    L('Group.Barrier();', 3)
    # 2. weights over the largest score so far
    for v in range(A):
        L('{', 3); L(f'float most = Nothing; for (int i = 0; i < {NK}; i++) most = MathF.Max(most, sh[{PM} + (vb + {v}) * {NK} + i]);', 4)
        L(f'float old = sh[{SM} + vb + {v}], now = MathF.Max(old, most); int w = (vb + {v}) * Keys + kb;', 4)
        L('float ' + ', '.join(f'e{k} = Weight(s{v}{k}, now)' for k in range(B)) + ';', 4)
        L(' '.join(f'sh[w + {k}] = e{k};' for k in range(B)), 4)
        L(f'sh[{PS} + (vb + {v}) * {NK} + t % {NK}] = ' + ' + '.join(f'e{k}' for k in range(B)) + f'; if (kb == 0) {{ sh[{CR} + vb + {v}] = Weight(old, now); sh[{MN} + vb + {v}] = now; }}', 4); L('}', 3)
    L('Group.Barrier();', 3)
    L(f'if (t < {V}) {{ float sum = 0f; for (int i = 0; i < {NK}; i++) sum += sh[{PS} + t * {NK} + i]; sum += sh[{SL} + t] * sh[{CR} + t]; sh[{SL} + t] = sum; sh[{INV} + t] = j0 + Keys > last ? 1f / sum : 1f; sh[{SM} + t] = sh[{MN} + t]; }}', 3)
    # 3. values: C queries x W values a thread; between tiles the sums lie in the output
    for v in range(C):
        L('float ' + ', '.join(f'v{v}_{x} = 0f' for x in range(W)) + f'; if (j0 != first) {{ float f = sh[{CR} + n{v}]; ' + ' '.join(f'v{v}_{x} = a{v}[{x}] * f;' for x in range(W)) + ' }', 3)
    L(f'int end = IntrinsicMath.Min(Keys, last + 1 - j0), va = (j0 * kvH + hk) * {D // 2} + at;', 3)
    L('for (int j = 0; j < end; j++, va += row)', 3); L('{', 3)
    L(f'var vv = values.SubView(va, {W // 2});', 4)
    L(' '.join(f'uint w{x} = vv[{x}]; float c{2 * x} = T.Low(w{x}), c{2 * x + 1} = T.High(w{x});' for x in range(W // 2)), 4)
    for v in range(C): L(f'{{ float w = sh[n{v} * Keys + j] * up; ' + ' '.join(f'v{v}_{x} = float.MultiplyAddEstimate(w, c{x}, v{v}_{x});' for x in range(W)) + ' }', 4)
    L('}', 3)
    L('Group.Barrier();     // the sums of weights are written, the weights read', 3)
    for v in range(C): L(f'if (or{v} < rows) {{ float f = sh[{INV} + n{v}]; ' + ' '.join(f'a{v}[{x}] = v{v}_{x} * f;' for x in range(W)) + ' }', 3)
    L('}'); L('}', 1); out.append('')
print('''// Written by tools/llm-bench/gen_prompt_attention.py; change that, not this.
using ILGPU;
using ILGPU.Runtime;
using FV = ILGPU.Runtime.ArrayView1D<float, ILGPU.Stride1D.Dense>;

namespace SpawnDev.ILGPU.ML.Kernels;

internal static partial class PromptAttention
{''')
kernel(64, 8, 4); kernel(128, 8, 8); kernel(256, 16, 8); print('\n'.join(out).rstrip() + '\n}')
