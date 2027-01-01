"""Kernels for 8 to 32 rows times Q4_K and Q6_K on Turing's tensor cores with whole numbers (mma.sync.aligned.m8n8k16, s8 x u8 / s8: from sm_75, NVIDIA's PTX ISA, "mma").

    py -3.13 tools/llm-bench/gen_mma_whole.py > SpawnDev.ILGPU.ML/Kernels/MmaWhole.Generated.cs

A warp has 8 R rows and 8 C outputs (gated: the first half of the outputs of gate, the second of up) and goes through every "parts"-th block of 256 inputs; the warps of a group add up. What each part is for: MmaWhole's summary.
"""
import sys
# Q4_K: blocks of 9 x 16 bytes, a head (two factors, 8 + 8 numbers of six bits) and 256 half bytes
def q4k(R, C=2, name=None, ahead=True):
    o=[]; p=o.append; cs=range(C); es=(0,1); rs=range(R); size=2*C*R
    p(f"    public static void {name or f'Rows{8*R}By{8*C}' + ('Ahead' if ahead else '')}<TG>(ArrayView<W16> a, ArrayView<F4> s, ArrayView<long> wg, ArrayView<long> wu, FV output, int M, int K, int N, int parts) where TG : unmanaged, IG")
    p("    {")
    p(f"        var sums = SharedMemory.Allocate<float>(32 * {size} * {min(10, 40000//(128*size))}); bool gated = default(TG).Gated; int cols = gated ? {4*C} : {8*C}, tid = Group.IdxX, warp = tid >> 5, lane = tid & 31, r = lane >> 2, j = lane & 3;")
    p("        int tilesN = (N + cols - 1) / cols, tm = Grid.IdxX / tilesN, tile = (Grid.IdxX - tm * tilesN) * cols, blocks = K >> 8, units = K >> 6;")
    for c in cs:
        off = f"gated ? tile + {8*(c-C//2)} : tile + {8*c}" if c>=C//2 else f"tile + {8*c}"
        p(f"        int f{c} = {off}, n{c} = Math.Min(f{c} + r, N - 1), c{c}0 = Math.Min(f{c} + 2 * j, N - 1), c{c}1 = Math.Min(f{c} + 2 * j + 1, N - 1); var w{c} = {'gated ? wu : wg' if c>=C//2 else 'wg'}; var h{c} = w{c}.Cast<W16>();")
    for g in rs: p("        float "+", ".join(f"t{g}{c}{e} = 0f" for c in cs for e in es)+";")
    p("        for (int b = warp; b < blocks; b += parts)")
    p("        {")
    for c in cs:
        for e in es:
            p(f"            var q{c}{e} = h{c}.AsAligned16()[(c{c}{e} * blocks + b) * 9]; float d{c}{e} = Half(q{c}{e}.a & 0xFFFF), m{c}{e} = -Half((q{c}{e}.a >> 16) & 0xFFFF);")
            p(f"            int s{c}{e} = q{c}{e}.b & 0x3F3F3F3F, S{c}{e} = (q{c}{e}.d & 0x0F0F0F0F) | ((q{c}{e}.b >> 2) & 0x30303030), o{c}{e} = q{c}{e}.c & 0x3F3F3F3F, O{c}{e} = ((q{c}{e}.d >> 4) & 0x0F0F0F0F) | ((q{c}{e}.c >> 2) & 0x30303030);")
    if ahead:
        p("            int row0 = tm * %d * units + b * 4; "%R+" ".join(f"int at{c} = (n{c} * blocks + b) * 18 + 2 + j; long p{c} = w{c}[at{c}];" for c in cs)+" var pl = a.AsAligned16()[row0 * 64 + lane]; var ph = a.AsAligned16()[row0 * 64 + 32 + lane]; var pf = s.AsAligned16()[row0 * 8 + r];")
    p("            for (int u = 0; u < 4; u++)")
    p("            {")
    if ahead: p("                "+" ".join(f"long v{c} = p{c};" for c in cs)+" int then = Math.Min(u + 1, 3);")
    else: p("                "+" ".join(f"long v{c} = w{c}[(n{c} * blocks + b) * 18 + 2 + 4 * u + j];" for c in cs))
    for c in cs:
        p(f"                int x{c} = (int)v{c}, y{c} = (int)(v{c} >> 32), lx{c} = x{c} & 0x0F0F0F0F, ly{c} = y{c} & 0x0F0F0F0F, hx{c} = (x{c} >> 4) & 0x0F0F0F0F, hy{c} = (y{c} >> 4) & 0x0F0F0F0F;")
        for e in es:
            p(f"                float dl{c}{e} = d{c}{e} * (s{c}{e} & 0xFF), ml{c}{e} = m{c}{e} * (o{c}{e} & 0xFF), dh{c}{e} = d{c}{e} * ((s{c}{e} >> 8) & 0xFF), mh{c}{e} = m{c}{e} * ((o{c}{e} >> 8) & 0xFF); s{c}{e} = (int)(((uint)s{c}{e} >> 16) | ((uint)S{c}{e} << 16)); S{c}{e} = (int)((uint)S{c}{e} >> 16); o{c}{e} = (int)(((uint)o{c}{e} >> 16) | ((uint)O{c}{e} << 16)); O{c}{e} = (int)((uint)O{c}{e} >> 16);")
    p("                int unit = b * 4 + u;")
    for g in rs:
        p("                {")
        if ahead:
            step = f"row0 + u + {g+1} * units" if g < R-1 else "row0 + then"
            p(f"                    var l = pl; var h = ph; var f = pf; int row = {step}; pl = a.AsAligned16()[row * 64 + lane]; ph = a.AsAligned16()[row * 64 + 32 + lane]; pf = s.AsAligned16()[row * 8 + r];" + ("" if g < R-1 else " " + " ".join(f"p{c} = w{c}[at{c} + 4 * then];" for c in cs)))
        else:
            p(f"                    int row = (tm * {R} + {g}) * units + unit; var l = a.AsAligned16()[row * 64 + lane]; var h = a.AsAligned16()[row * 64 + 32 + lane]; var f = s.AsAligned16()[row * 8 + r];")
        for c in cs:
            for n,q,x,y in (('l','l','lx','ly'),('h','h','hx','hy')):
                p(f"                    Two({q}.a, {q}.b, {x}{c}, {y}{c}, out int {n}{c}a, out int {n}{c}b); Two({q}.c, {q}.d, {x}{c}, {y}{c}, out int {n}{c}c, out int {n}{c}d);")
            for e,(lo,hi) in enumerate((('a','c'),('b','d'))):
                p(f"                    t{g}{c}{e} += dl{c}{e} * (f.A * (float)(l{c}{hi} * 256 + l{c}{lo})); t{g}{c}{e} += ml{c}{e} * f.B; t{g}{c}{e} += dh{c}{e} * (f.C * (float)(h{c}{hi} * 256 + h{c}{lo})); t{g}{c}{e} += mh{c}{e} * f.D;")
        p("                }")
    p("            }")
    p("        }")
    p("        if (parts > 1)")
    p("        {")
    names=[f"t{g}{c}{e}" for g in rs for c in cs for e in es]
    p(f"            int to = tid * {size}; "+" ".join(f"sums[to + {k}] = {n};" for k,n in enumerate(names)))
    p("            Group.Barrier(); if (warp > 0) return;")
    p(f"            for (int o = 1; o < parts; o++) {{ int from = (o * 32 + lane) * {size}; "+" ".join(f"{n} += sums[from + {k}];" for k,n in enumerate(names))+" }")
    p("        }")
    H=C//2
    for g in rs:
        gatedout=" ".join(f"if (f{c} < N) {{ output[at + c{c}0] = default(TG).Of(t{g}{c}0, t{g}{c+H}0); output[at + c{c}1] = default(TG).Of(t{g}{c}1, t{g}{c+H}1); }}" for c in range(H))
        plain=" ".join(f"if (f{c} < N) {{ output[at + c{c}0] = t{g}{c}0; output[at + c{c}1] = t{g}{c}1; }}" for c in cs)
        p(f"        {{ int m = (tm * {R} + {g}) * 8 + r; if (m < M) {{ long at = (long)m * N; if (gated) {{ {gatedout} }} else {{ {plain} }} }} }}")
    p("    }")
    return "\n".join(o)

def q6k(R, C=2, name=None):
    o=[]; p=o.append; cs=range(C); es=(0,1); rs=range(R); size=2*C*R
    p(f"    public static void {name or f'Six{8*R}'}<TG>(ArrayView<W16> a, ArrayView<F4> s, ArrayView<int> wg, ArrayView<int> wu, FV output, int M, int K, int N, int parts) where TG : unmanaged, IG")
    p("    {")
    p(f"        var sums = SharedMemory.Allocate<float>(32 * {size} * {min(10, 40000//(128*size))}); bool gated = default(TG).Gated; int cols = gated ? {4*C} : {8*C}, tid = Group.IdxX, warp = tid >> 5, lane = tid & 31, r = lane >> 2, j = lane & 3;")
    p("        int tilesN = (N + cols - 1) / cols, tm = Grid.IdxX / tilesN, tile = (Grid.IdxX - tm * tilesN) * cols, blocks = K >> 8, units = K >> 6;")
    for c in cs:
        off = f"gated ? tile + {8*(c-C//2)} : tile + {8*c}" if c>=C//2 else f"tile + {8*c}"
        p(f"        int f{c} = {off}, n{c} = Math.Min(f{c} + r, N - 1), c{c}0 = Math.Min(f{c} + 2 * j, N - 1), c{c}1 = Math.Min(f{c} + 2 * j + 1, N - 1); var w{c} = {'gated ? wu : wg' if c>=C//2 else 'wg'};")
    for g in rs: p("        float "+", ".join(f"t{g}{c}{e} = 0f" for c in cs for e in es)+";")
    p("        for (int b = warp; b < blocks; b += parts)")
    p("        {")
    p(f"            bool odd = (b & 1) != 0, two = odd && j == 0; int row0 = tm * {R} * units + b * 4;")
    for c in cs:
        for e in es:
            v=f"{c}{e}"
            p(f"            int e{v} = (int)(((long)c{v} * blocks + b) * 210 + 192 >> 2); int z{v}a = w{c}[e{v}], z{v}b = w{c}[e{v} + 1], z{v}c = w{c}[e{v} + 2], z{v}d = w{c}[e{v} + 3], z{v}e = w{c}[e{v} + 4];")
            p(f"            float d{v} = Half(odd ? (z{v}e >> 16) & 0xFFFF : z{v}e & 0xFFFF); if (odd) {{ z{v}a = Mid(z{v}a, z{v}b); z{v}b = Mid(z{v}b, z{v}c); z{v}c = Mid(z{v}c, z{v}d); z{v}d = Mid(z{v}d, z{v}e); }}")
        p(f"            int at{c} = (int)(((long)n{c} * blocks + b) * 210 >> 2) + j;")
    p("            var pl = a.AsAligned16()[row0 * 64 + lane]; var ph = a.AsAligned16()[row0 * 64 + 32 + lane]; var pf = s.AsAligned16()[row0 * 8 + r];")
    p("            for (int half = 0; half < 2; half++)")
    p("            {")
    for c in cs:
        p(f"                int L{c}a = w{c}[at{c} + half * 16], L{c}b = w{c}[at{c} + half * 16 + 4], P{c}a = w{c}[at{c} + half * 16 + 8], P{c}b = w{c}[at{c} + half * 16 + 12], U{c}a = w{c}[at{c} + half * 8 + 32], U{c}b = w{c}[at{c} + half * 8 + 36];")
        p(f"                if (two) {{ int x = w{c}[at{c} + half * 16 + 8], y = w{c}[at{c} + half * 16 + 16], z = w{c}[at{c} + half * 8 + 40]; L{c}a = Mid(L{c}a, L{c}b); L{c}b = Mid(L{c}b, x); P{c}a = Mid(P{c}a, P{c}b); P{c}b = Mid(P{c}b, y); U{c}a = Mid(U{c}a, U{c}b); U{c}b = Mid(U{c}b, z); }}")
        for h in 'ab':
            p(f"                int g{c}0{h} = Less(L{c}{h} & 0x0F0F0F0F | (U{c}{h} & 0x03030303) << 4), g{c}1{h} = Less(P{c}{h} & 0x0F0F0F0F | (U{c}{h} << 2) & 0x30303030), g{c}2{h} = Less((L{c}{h} >> 4) & 0x0F0F0F0F | U{c}{h} & 0x30303030), g{c}3{h} = Less((P{c}{h} >> 4) & 0x0F0F0F0F | (U{c}{h} >> 2) & 0x30303030);")
        for e in es:
            v=f"{c}{e}"
            p(f"                int S{v} = half == 0 ? z{v}a : z{v}c, T{v} = half == 0 ? z{v}b : z{v}d; float "+", ".join(f"k{v}{i} = d{v} * (float)(({'S' if i<4 else 'T'}{v} << {24-8*(i%4)}) >> 24)" for i in range(8))+";")
    p("                int then = half * 2 + 1, last = Math.Min(half * 2 + 2, 3);")
    for g in rs:
        for q in (0,1):
            nxt = f"row0 + then + {g} * units" if q==0 else (f"row0 + half * 2 + {g+1} * units" if g<R-1 else "row0 + last")
            p("                {")
            p(f"                    var l = pl; var h = ph; var f = pf; int row = {nxt}; pl = a.AsAligned16()[row * 64 + lane]; ph = a.AsAligned16()[row * 64 + 32 + lane]; pf = s.AsAligned16()[row * 8 + r];")
            for c in cs:
                for n,src in (('l','l'),('h','h')):
                    G=2*q+(0 if n=='l' else 1)
                    p(f"                    One({src}.a, g{c}{G}a, out int {n}{c}a, out int {n}{c}b); One({src}.b, g{c}{G}b, out int {n}{c}c, out int {n}{c}d); One({src}.c, g{c}{G}a, out int {n}{c}e, out int {n}{c}f); One({src}.d, g{c}{G}b, out int {n}{c}g, out int {n}{c}h);")
                for e,(la,lb,ha,hb) in enumerate((('a','c','e','g'),('b','d','f','h'))):
                    v=f"{c}{e}"; i=4*q
                    p(f"                    t{g}{v} += f.A * (k{v}{i} * (float)(l{c}{ha} * 256 + l{c}{la}) + k{v}{i+1} * (float)(l{c}{hb} * 256 + l{c}{lb})); t{g}{v} += f.C * (k{v}{i+2} * (float)(h{c}{ha} * 256 + h{c}{la}) + k{v}{i+3} * (float)(h{c}{hb} * 256 + h{c}{lb}));")
            p("                }")
    p("            }")
    p("        }")
    p("        if (parts > 1)"); p("        {")
    names=[f"t{g}{c}{e}" for g in rs for c in cs for e in es]
    p(f"            int to = tid * {size}; "+" ".join(f"sums[to + {k}] = {n};" for k,n in enumerate(names)))
    p("            Group.Barrier(); if (warp > 0) return;")
    p(f"            for (int o = 1; o < parts; o++) {{ int from = (o * 32 + lane) * {size}; "+" ".join(f"{n} += sums[from + {k}];" for k,n in enumerate(names))+" }")
    p("        }"); H=C//2
    for g in rs:
        gatedout=" ".join(f"if (f{c} < N) {{ output[at + c{c}0] = default(TG).Of(t{g}{c}0, t{g}{c+H}0); output[at + c{c}1] = default(TG).Of(t{g}{c}1, t{g}{c+H}1); }}" for c in range(H))
        plain=" ".join(f"if (f{c} < N) {{ output[at + c{c}0] = t{g}{c}0; output[at + c{c}1] = t{g}{c}1; }}" for c in cs)
        p(f"        {{ int m = (tm * {R} + {g}) * 8 + r; if (m < M) {{ long at = (long)m * N; if (gated) {{ {gatedout} }} else {{ {plain} }} }} }}")
    p("    }"); return "\n".join(o)

HEAD = """// Generated by tools/llm-bench/gen_mma_whole.py; change that.
using ILGPU;
using ILGPU.Runtime;
using ILGPU.Runtime.Cuda;
using F4 = SpawnDev.ILGPU.ML.Kernels.Vec4LoadMatMul.F4;
using FV = ILGPU.Runtime.ArrayView1D<float, ILGPU.Stride1D.Dense>;
using W16 = SpawnDev.ILGPU.ML.Kernels.FusedDequantMatMul.W16;

namespace SpawnDev.ILGPU.ML.Kernels;

/// <summary>
/// 8 to 32 rows times a Q4_K or Q6_K matrix on the tensor cores of RTX 20 cards, with WHOLE NUMBERS (<see cref="FusedDequantMatMul.WholeRows"/>). Before, every weight became an fp16 number in shared memory, which costs the same for 9 rows as for 32.
/// An instruction takes from each thread four weights that lie side by side in the file, so four are unpacked at a time and never leave the registers. The inputs have 16 bits, q = 256 h + l, and go through as two products of 8 bits;
/// a sum is put together, made a float once for each scale and multiplied. The sums stay within 32 bits: 16 x 32,512 x 63 and 32 x 32,512 x 15.
/// </summary>
internal static class MmaWhole
{
    private static float Half(int h) => FusedDequantMatMul.HalfBits(h);
    private static int Mid(int x, int y) => (int)(((uint)x >> 16) | ((uint)y << 16));
    // each byte less 32
    private static int Less(int q) => ((q | unchecked((int)0x80808080)) - 0x20202020) ^ unchecked((int)0x80808080);
    // [8, 8] = [8, 32] x [32, 8] in two steps of 16; and one step
    private static void Two(int a0, int a1, int b0, int b1, out int c0, out int c1) => CudaAsm.Emit("{ .reg .s32 p, q, z; mov.s32 z, 0; mma.sync.aligned.m8n8k16.row.col.s32.s8.u8.s32 {p, q}, {%2}, {%4}, {z, z}; mma.sync.aligned.m8n8k16.row.col.s32.s8.u8.s32 {%0, %1}, {%3}, {%5}, {p, q}; }", out c0, out c1, a0, a1, b0, b1);
    private static void One(int a, int b, out int c0, out int c1) => CudaAsm.Emit("{ .reg .s32 z; mov.s32 z, 0; mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0, %1}, {%2}, {%3}, {z, z}; }", out c0, out c1, a, b);
"""
if __name__ == '__main__':
    sys.stdout.reconfigure(encoding='utf-8', newline='\n')
    print(HEAD)
    for R in (1, 2, 3, 4):
        for make, name in ((q4k, 'Q4K'), (q6k, 'Q6K')): print(make(R, 2, f'{name}Rows{8*R}').replace('IG\n', 'IGate\n', 1) + '\n')
    print('}')
