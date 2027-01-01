"""py mma_mix_bench.py, then dotnet run _scratch/mix_bench.cs -c Release. Writes _scratch/mix_bench.cs: 16 tensor products a round on registers (4 row fragments x 4 weight fragments), one group of 8 warps a core, with n other instructions for each product: kind, place (spread | block), loop order."""
def body(kind, n, place, major, half):
    d=[".reg .b32 cnt, z, one; .reg .b32 A<16>, B<8>; .reg .f32 y; .reg .f32 X<32>; .reg .b32 I<32>; .reg .pred p;"]
    d.append(".reg .b32 C<64>;" if half else ".reg .f32 C<64>;")
    d.append("mov.b32 z, 0; mov.b32 cnt, %2; cvt.rn.f32.u32 y, %1;")
    d+= [f"add.u32 A{i}, %1, {i*3};" for i in range(16)]+[f"add.u32 B{i}, %1, {i*5+1};" for i in range(8)]+[f"mov.b32 C{i}, z;" for i in range(32 if half else 64)]+[f"add.u32 I{i}, %1, {i}; cvt.rn.f32.u32 X{i}, I{i};" for i in range(32)]
    d.append("LOOP:")
    j=[0]
    def fill(m):
        o=[]
        for _ in range(m):
            i=j[0]%32; j[0]+=1
            o.append({'fma':f"fma.rn.f32 X{i}, X{i}, y, y;",'int':f"shf.r.wrap.b32 I{i}, I{i}, I{i}, 7;" if i%2 else f"lop3.b32 I{i}, I{i}, %1, I{(i+1)%32}, 0x6c;",'cvt':f"{{ .reg .b16 a, b; cvt.rn.f16.f32 a, X{i}; cvt.rn.f16.f32 b, X{(i+1)%32}; mov.b32 I{i}, {{a, b}}; }} mov.b32 X{i}, I{i};",
              'fadd':f"add.f32 X{i}, X{i}, y;",'fmul':f"mul.f32 X{i}, X{i}, y;",'mov':f"add.u32 I{i}, I{i}, %1;"}[kind])
        return o
    if place=='block': d+=fill(16*n)
    for q in range(16):
        a,b=(q//4,q%4) if major=='A' else (q%4,q//4); c=a*4+b
        A=f"{{A{4*a}, A{4*a+1}, A{4*a+2}, A{4*a+3}}}, {{B{2*b}, B{2*b+1}}}"
        if half: d.append(f"mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {{C{2*c}, C{2*c+1}}}, {A}, {{C{2*c}, C{2*c+1}}};")
        else: cc=f"{{C{4*c}, C{4*c+1}, C{4*c+2}, C{4*c+3}}}"; d.append(f"mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {cc}, {A}, {cc};")
        if place=='spread': d+=fill(n)
    d.append("sub.u32 cnt, cnt, 1; setp.ne.u32 p, cnt, 0; @p bra LOOP; mov.b32 one, 0;")
    d+= [f"xor.b32 one, one, C{i};" for i in range(32 if half else 64)]+[f"xor.b32 one, one, X{i}; xor.b32 one, one, I{i};" for i in range(32)]
    d.append("mov.b32 %0, one;")
    return "{ "+" ".join(d)+" }"
V=[('none',0,'spread',m,h) for h in (0,1) for m in 'AB']+[(k,n,p,'A',0) for k in ('int','fma','fmul','fadd','cvt','mov') for n in (4,10) for p in ('spread','block')]+[(k,10,'spread','B',0) for k in ('int','fma')]+[(k,10,'spread','A',1) for k in ('int','fma','cvt')]
o=['#:project ../SpawnDev.ILGPU.ML/SpawnDev.ILGPU.ML.csproj','#:property PublishAot=false','#:property AssemblyName=mixbench','using ILGPU; using ILGPU.Runtime; using ILGPU.Runtime.Cuda; using SpawnDev.ILGPU.ML;',
'using var context = MLContext.Create().ToContext(); using var acc = context.GetCudaDevices()[0].CreateAccelerator(context); const int Rounds = 6000; int groups = acc.NumMultiprocessors; using var o = acc.Allocate1D<uint>((long)groups * 256);',
'void Rate(string what, Action<ArrayView1D<uint, Stride1D.Dense>, uint, int> kernel) { var k = acc.LoadStreamKernel(kernel); var c = new KernelConfig(groups, 256); k(c, o.View, 1, 10); acc.Synchronize(); double best = 1e9; for (int r = 0; r < 4; r++) { var sw = System.Diagnostics.Stopwatch.StartNew(); k(c, o.View, (uint)r + 1, Rounds); acc.Synchronize(); best = Math.Min(best, sw.Elapsed.TotalSeconds); } Console.WriteLine($"  {what,-44} {2048.0 / 32 * 16 * Rounds * 256 * groups / best / 1e12,6:F1} T"); }']
for i,(k,n,p,m,h) in enumerate(V): o.append(f'Rate("{"fp16" if h else "fp32"} sums, {m} fixed, {n} x {k} each, {p}", Kernels.V{i});')
o.append('static class Kernels\n{')
for i,v in enumerate(V): o.append(f'    public static void V{i}(ArrayView1D<uint, Stride1D.Dense> o, uint seed, int rounds) {{ CudaAsm.Emit("{body(*v)}", out uint r, seed + (uint)(Group.IdxX & 7), rounds); o[Grid.IdxX * 256 + Group.IdxX] = r; }}')
o.append('}'); open('_scratch/mix_bench.cs','w',encoding='utf-8',newline='\n').write('\n'.join(o)+'\n'); print(len(V),'variants')
