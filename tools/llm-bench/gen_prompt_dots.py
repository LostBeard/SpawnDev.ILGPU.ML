"""Kernels for a prompt's rows times Q4_K, Q5_K, Q6_K, Q8_0 and Q4_0 on packed dot products of bytes (WGSL dot4I8Packed / dot4U8Packed, CUDA dp4a), for cards without tensor cores in reach: the browser.

    py -3.13 tools/llm-bench/gen_prompt_dots.py > SpawnDev.ILGPU.ML/Kernels/PromptDots.Generated.cs

A thread sums 4 G rows x C outputs. A warp of 32 threads: ACROSS groups of rows, whose words lie side by side in memory (PromptDots.Round puts them there), times 32 / ACROSS groups of outputs.
Q4_K: 8 rows x 6 outputs, 4 across. Why: in Chrome on Windows a load of 16 bytes takes the time of four loads of 4 (D3D12 promises the driver an alignment of 4 only), so a loaded input has to serve many outputs; 16 rows x 3 outputs, the best form through CUDA,
took 1,261 us for 256 x 2560 -> 9728 on an RTX 4070, this one 922 (2026-12-31, ten more forms compared; Q6_K, whose weights take more steps to unpack: 16 rows x 4 outputs 1,267, 8 x 5 1,433, 8 x 6 1,700. Q8_0, Q5_K and Q4_0: 8 x 6 the best or near it in four products each; tools/browser-probes/dot_rates.js for the products alone).
Inputs are q = 256 h + l with l from -128 to 127, so that both products are signed ones. For each 16 or 32 inputs of one scale first the products of h, then those of l, so that only one set of whole sums is open. The sums begin at the bits of 1.5 x 2^23 and end as floats without a conversion.
The kernels named Bytes_ take inputs of 8 bits (PromptDots.RoundBytes: llama.cpp's rounding, a step for 32 values): one product where the others take two, and ten words for 32 inputs of four rows where they have eighteen.
Those for Q4_K and Q6_K load a word of weights once for the two halves it serves (ONCE), and finish one output at a time over the inputs they hold, so that one set of whole sums is open instead of four to sixteen: the registers go to the weights.
2027-01-01, by turns in Chrome, 256 x 2560 -> 9728 and 9728 -> 2560: Q4_K RTX 2060 2,299 -> 1,762 and 2,861 -> 2,301 us, RTX 4070 700 -> 684 and 693 -> 690; Q6_K RTX 4070 948 -> 856 and 988 -> 889, RTX 2060 2,948 -> 2,289 and 3,593 -> 2,846. That order alone, without the loads saved, was slower on the RTX 4070 (Q4_0 672 -> 848, Q6_K 982 -> 1,129),
so the types with nothing to save keep the other one; Q5_K, with its words of fifth bits, gained nothing either. Q4_0 and Q8_0 in pairs of blocks, where it is known which one starts within a word: up to 1.3 times as long (RTX 2060).
"""
import sys
X = 'ABCD'
FORMS = {'Q4_K': (8, 6, 4), 'Q6_K': (16, 4, 4), 'Q8_0G': (8, 6, 4), 'Q8_0': (8, 6, 4), 'Q4_0': (8, 6, 4), 'Q5_K': (8, 6, 4)}

FORMS8 = {kind: (16, 4, 4) for kind in FORMS}      # fewer inputs to load, so more rows pay: 2026-12-31, twenty forms in Chrome on an RTX 4070, 256 x 2560 -> 9728 of Q4_K: 16 x 4 673 us, 8 x 6 716, 12 x 6 766, 8 x 8 917; 9728 -> 2560 674, 905, 801, 788
# A short prompt makes few groups of that size, and a card that runs hundreds side by side waits for the slowest: 9728 -> 2560 is 80 groups for 64 rows and for 16. Smaller pieces, PieceOf says when. 2027-01-01, Chrome, matrices by turns from
# 120 MB (one matrix over and over lies in the card's cache and misleads), 9728 -> 2560, 16 rows, 16 x 4 / 4 x 2: RTX 4070 Q4_K 432 / 230 us, Q6_K 691 / 398, Q4_0 387 / 214, Q8_0 460 / 325; RTX 2060 Q4_K 948 / 333, Q6_K 1,142 / 640, Q4_0 890 / 340.
# 64 rows, 16 x 4 / 8 x 3: RTX 2060 Q4_K 992 / 681. 256 rows, where all of them have groups enough, 16 x 4 / 8 x 3 / 4 x 2: RTX 4070 694 / 836 / 987. (8 x 6, which served up to 32 rows before: RTX 4070 411 for 16 rows, Q6_K 839.)
PIECES8 = (('Few', (8, 3, 4)), ('Least', (4, 2, 4)))

ONCE = ('Q4_K', 'Q6_K')
INTS = ('Q6_K', 'Q8_0', 'Q4_0')      # read as words: their blocks do not start at 16 bytes

def kernel(kind, G, C, across, name=None, eight=False):
    W = 8 if eight else 16; o = []; p = o.append; gs = range(G); cs = range(C); B = 32 // across; S = G * across; bits = B.bit_length() - 1; six = kind == 'Q6_K'; least = kind in ('Q4_K', 'Q5_K', 'Q4_0'); words = range(4 if six else 8); once = eight and kind in ONCE
    p(f"    public static void {name or ('Bytes_' if eight else '') + kind}(ArrayView<F4> x, ArrayView<{'int' if kind in INTS else 'W16'}> w, FV output, int M, int K, int N)")
    p("    {")
    p(f"        int tid = Group.IdxX, tilesN = (N + {B*C-1}) / {B*C}, g = Grid.IdxX / tilesN, cols = (Grid.IdxX - g * tilesN) * {B*C} + (tid & {B-1}) * {C}, lane = tid >> {bits}, rows = (g * {across} + lane) * {4*G}, units = K >> 5, blocks = K >> 8; if (rows >= M || cols >= N) return;")
    p("        " + " ".join(f"int n{c} = Math.Min(cols + {c}, N - 1) * blocks;" for c in cs))
    for g in gs: p("        " + " ".join(f"F4 t{g}{c} = default;" for c in cs))
    p("        for (int b = 0; b < blocks; b++)"); p("        {")
    for c in cs:
        if six:
            p(f"            int odd{c} = (n{c} + b) & 1, e{c} = (n{c} + b) * 105 >> 1, z{c}a = w[e{c} + 48], z{c}b = w[e{c} + 49], z{c}c = w[e{c} + 50], z{c}d = w[e{c} + 51], z{c}e = w[e{c} + 52]; float d{c} = HalfOf(odd{c} != 0 ? (z{c}e >> 16) & 0xFFFF : z{c}e & 0xFFFF); if (odd{c} != 0) {{ z{c}a = Mid(z{c}a, z{c}b); z{c}b = Mid(z{c}b, z{c}c); z{c}c = Mid(z{c}c, z{c}d); z{c}d = Mid(z{c}d, z{c}e); }}")
        elif kind in ('Q4_K', 'Q5_K'):
            p(f"            var q{c} = w.AsAligned16()[(n{c} + b) * {9 if kind == 'Q4_K' else 11}]; float d{c} = HalfOf(q{c}.a & 0xFFFF), m{c} = -HalfOf((q{c}.a >> 16) & 0xFFFF); int s{c}0 = q{c}.b & 0x3F3F3F3F, s{c}1 = (q{c}.d & 0x0F0F0F0F) | ((q{c}.b >> 2) & 0x30303030), o{c}0 = q{c}.c & 0x3F3F3F3F, o{c}1 = ((q{c}.d >> 4) & 0x0F0F0F0F) | ((q{c}.c >> 2) & 0x30303030);")
        elif kind == 'Q8_0G': p(f"            var q{c} = w.AsAligned16()[(n{c} + b) * 17];")
    def q6words():      # 16 weights: the low bits in the words of 16 others, the high bits in those of 48 others
        for c in cs:
            for j in words: p(f"                int l{c}{j} = w[e{c} + la + {j}], u{c}{j} = w[e{c} + ua + {j}];")
            p(f"                if (odd{c} != 0) {{ " + " ".join(f"{v}{c}{j} = Mid({v}{c}{j}, {f'{v}{c}{j+1}' if j < 3 else f'w[e{c} + {v}a + 4]'});" for v in "lu" for j in words) + " }")
    if not once: p(f"            for (int sub = 0; sub < {16 if six else 8}; sub++)"); p("            {")
    elif six:
        p("            for (int load = 0; load < 8; load++)"); p("            {"); p("                int half = load >> 2, part = ((load >> 1) & 1) * 4, la = half * 16 + (load & 1) * 8 + part, ua = 32 + half * 8 + part;"); q6words()
        p("            for (int high = 0; high < 2; high++)"); p("            {"); p("                int s = (load & 1) + high * 2, sub = half * 8 + s * 2 + (part >> 2), low = high << 2, up = s << 1, by = (sub & 3) << 3, unit = b * 8 + (sub >> 1);")
    else:
        p("            for (int pair = 0; pair < 4; pair++)"); p("            {"); p("                int wat = b * 9 + 1 + pair * 2;")
        for c in cs: p(f"                var u{c} = w.AsAligned16()[n{c} * 9 + wat]; var v{c} = w.AsAligned16()[n{c} * 9 + wat + 1];")
        p("            for (int half = 0; half < 2; half++)"); p("            {"); p("                int sub = pair * 2 + half, shift = half << 2, by = (sub & 3) << 3, unit = b * 8 + sub;")
    if once: pass
    elif six: p("                int s = (sub >> 1) & 3, half = sub >> 3, low = (s >> 1) << 2, up = s << 1, by = (sub & 3) << 3, unit = b * 8 + (sub >> 1), part = (sub & 1) * 4, la = half * 16 + (s & 1) * 8 + part, ua = 32 + half * 8 + part;")
    elif kind == 'Q4_K': p("                int shift = (sub & 1) << 2, by = (sub & 3) << 3, unit = b * 8 + sub, wat = b * 9 + 1 + (sub >> 1) * 2;")
    elif kind == 'Q5_K': p("                int shift = (sub & 1) << 2, by = (sub & 3) << 3, unit = b * 8 + sub, hat = b * 11 + 1, wat = hat + 2 + (sub >> 1) * 2;")
    elif kind == 'Q8_0G': p("                int unit = b * 8 + sub, wat = b * 17 + 1 + sub * 2, by = (sub & 1) << 4;")
    else: p("                int unit = b * 8 + sub;")
    p(f"                int at = (g * units + unit) * {(W+2)*S} + lane;")
    for g in gs: p(f"                var a{g} = x.AsAligned16()[at + {(W*G+g)*across}];" + (f" var z{g} = x.AsAligned16()[at + {((W+1)*G+g)*across}];" if least else ""))
    if six and not once: q6words()
    for c in cs:
        if six:
            p(f"                float dl{c} = d{c} * (float)((((sub < 8 ? (sub < 4 ? z{c}a : z{c}b) : (sub < 12 ? z{c}c : z{c}d)) << (24 - by)) >> 24));")
            p("                " + " ".join(f"int w{c}{j} = Less32(((l{c}{j} >> low) & 0x0F0F0F0F) | (((u{c}{j} >> up) & 0x03030303) << 4));" for j in words))
        elif kind in ('Q4_K', 'Q5_K'):
            p(f"                float dl{c} = d{c} * (float)(((sub < 4 ? s{c}0 : s{c}1) >> by) & 0xFF), ml{c} = m{c} * (float)(((sub < 4 ? o{c}0 : o{c}1) >> by) & 0xFF);")
            if once: continue
            k = 9 if kind == 'Q4_K' else 11; p(f"                var u{c} = w.AsAligned16()[n{c} * {k} + wat]; var v{c} = w.AsAligned16()[n{c} * {k} + wat + 1];")
            if kind == 'Q5_K':
                p(f"                {{ var h = w.AsAligned16()[n{c} * {k} + hat]; var k = w.AsAligned16()[n{c} * {k} + hat + 1]; " + " ".join(f"{'uv'[j>>2]}{c}.{'abcd'[j&3]} = Five({'uv'[j>>2]}{c}.{'abcd'[j&3]} >> shift, {'hk'[j>>2]}.{'abcd'[j&3]} >> sub);" for j in words) + " }")
        elif kind == 'Q8_0G': p(f"                float dl{c} = HalfOf(((sub < 4 ? (sub < 2 ? q{c}.a : q{c}.b) : (sub < 6 ? q{c}.c : q{c}.d)) >> by) & 0xFFFF); var u{c} = w.AsAligned16()[n{c} * 17 + wat]; var v{c} = w.AsAligned16()[n{c} * 17 + wat + 1];")
        else:       # Q8_0, Q4_0: a half and the values, an odd number of halves
            k, n = (17, 8) if kind == 'Q8_0' else (9, 4)
            p(f"                int e{c} = (n{c} * 8 + unit) * {k}, i{c} = e{c} >> 1, f{c}0 = w[i{c}]; float dl{c} = HalfOf((e{c} & 1) != 0 ? (f{c}0 >> 16) & 0xFFFF : f{c}0 & 0xFFFF)" + (f", ml{c} = -8f * dl{c};" if least else ";"))
            p("                int " + ", ".join(f"f{c}{j} = w[i{c} + {j}]" for j in range(1, n + 1)) + ";")
            p(f"                if ((e{c} & 1) != 0) {{ " + " ".join(f"f{c}{j} = f{c}{j+1};" for j in range(n)) + " } else { " + " ".join(f"f{c}{j} = Mid(f{c}{j}, f{c}{j+1});" for j in range(n)) + " }")
    def weight(c, j):
        if kind == 'Q4_K': return f"int w{c}{j} = ({'uv'[j>>2]}{c}.{'abcd'[j&3]} >> shift) & 0x0F0F0F0F;"
        if kind in ('Q5_K', 'Q8_0G'): return f"int w{c}{j} = {'uv'[j>>2]}{c}.{'abcd'[j&3]};"
        if kind == 'Q8_0': return f"int w{c}{j} = f{c}{j};"
        if kind == 'Q4_0': return f"int w{c}{j} = {f'f{c}{j}' if j < 4 else f'(f{c}{j-4} >> 4)'} & 0x0F0F0F0F;"
        return ''
    for g in gs if once else ():
        p("                {"); p("                    " + " ".join(f"var y{j} = x.AsAligned16()[at + {j * S + g * across}{' + part * ' + str(S) if six else ''}];" for j in words))
        for c in cs: p("                    { var i = Zero(); " + " ".join(weight(c, j) + f" i = Dot(i, y{j}, w{c}{j});" for j in words) + f" t{g}{c} = Add(t{g}{c}, a{g}, i, dl{c});" + (f" t{g}{c} = Least(t{g}{c}, z{g}, ml{c});" if least else '') + " }")
        p("                }")
    for part in '' if once else 'l' if eight else 'hl':
        p("                {")
        for g in gs: p("                    " + " ".join(f"var i{g}{c} = Zero();" for c in cs) if kind not in ('Q8_0', 'Q4_0') else "                    " + " ".join(f"var i{g}{c}s = Zero();" for c in cs))
        I = (lambda g, c: f"i{g}{c}s") if kind in ('Q8_0', 'Q4_0') else (lambda g, c: f"i{g}{c}")
        for j in words:
            p("                    { " + " ".join(weight(c, j) for c in cs))
            for g in gs:
                line = ((8 if part == 'h' else 0) + j) * S + g * across
                p(f"                    var y{g} = x.AsAligned16()[at + {line}{' + part * ' + str(S) if six else ''}]; " + " ".join(f"{I(g,c)} = Dot({I(g,c)}, y{g}, w{c}{j});" for c in cs))
            p("                    }")
        for g in gs:
            for c in cs: p(f"                    t{g}{c} = Add(t{g}{c}, a{g}, {I(g,c)}, dl{c}{' * 256f' if part == 'h' else ''});" + (f" t{g}{c} = Least(t{g}{c}, z{g}, ml{c});" if part == 'l' and least else ''))
        p("                }")
    p("            }" + (" }" if once else "")); p("        }")
    for g in gs:
        for e in range(4): p(f"        {{ int m = rows + {4*g+e}; if (m < M) {{ int to = m * N + cols; " + " ".join(f"if (cols + {c} < N) output[to + {c}] = t{g}{c}.{X[e]};" for c in cs) + " } }")
    p("    }"); return "\n".join(o)

HEAD = """// Generated by tools/llm-bench/gen_prompt_dots.py; change that.
using ILGPU;
using ILGPU.Runtime;
using FV = ILGPU.Runtime.ArrayView1D<float, ILGPU.Stride1D.Dense>;

namespace SpawnDev.ILGPU.ML.Kernels;

/// <summary>A prompt's rows times quantized weights with 16-bit inputs on packed dot products (<see cref="FusedDequantMatMul.PromptDots"/>): 8 rows x 6 or 16 rows x 4 outputs a thread, a group is a warp of 32 threads, no shared memory and no barrier.</summary>
internal static partial class PromptDots
{"""
if __name__ == '__main__':
    sys.stdout.reconfigure(encoding='utf-8', newline='\n'); print(HEAD)
    print("    /// <summary>Rows and outputs of a group, by the type of the weights.</summary>\n    internal static (int Rows, int Outputs) GroupOf(global::SpawnDev.ILGPU.ML.GGUF.GGMLType type) => type switch\n    {")
    for kind, (r, c, a) in FORMS.items(): print(f"        global::SpawnDev.ILGPU.ML.GGUF.GGMLType.{kind} => ({r * a}, {32 // a * c}),")
    print("        _ => throw new System.NotSupportedException(type.ToString()),\n    };\n")
    for kind, (r, c, a) in FORMS.items(): print(kernel(kind, r // 4, c, a) + "\n")
    print("    /// <summary>Rows and outputs of a group of the kernels with inputs of 8 bits, by the size of its piece: 0 the largest, 1 the kernels named _Few, 2 those named _Least.</summary>\n    internal static (int Rows, int Outputs) BytesGroupOf(global::SpawnDev.ILGPU.ML.GGUF.GGMLType type, int piece) => piece switch\n    {")
    for i, (_, (r, c, a)) in enumerate(PIECES8, 1): print(f"        {i} => ({r * a}, {32 // a * c}),")
    print("        _ => type switch\n        {")
    for kind, (r, c, a) in FORMS8.items(): print(f"            global::SpawnDev.ILGPU.ML.GGUF.GGMLType.{kind} => ({r * a}, {32 // a * c}),")
    print("            _ => throw new System.NotSupportedException(type.ToString()),\n        },\n    };\n")
    for kind, (r, c, a) in FORMS8.items(): print(kernel(kind, r // 4, c, a, None, True) + "\n")
    for name, (r, c, a) in PIECES8:
        for kind in FORMS8: print(kernel(kind, r // 4, c, a, f"Bytes_{kind}_{name}", True) + "\n")
    for t in sys.argv[1:]:      # Q4_K:8x6x4 or, with inputs of 8 bits, Q4_K:8x6x4:8: another shape, to be measured
        kind, shape, *e = t.split(':'); r, c, a = map(int, shape.split('x')); print(kernel(kind, r // 4, c, a, f"{'Bytes_' if e else ''}{kind}_P{r}x{c}L{a}", bool(e)) + "\n")
    print("}")
