#:project ../../SpawnDev.ILGPU.ML/SpawnDev.ILGPU.ML.csproj
#:property PublishAot=false
// What the card's tensor cores and conversions can do at most, without any memory traffic (CUDA): eight independent chains a thread, 256 threads a group, four groups a core. Written because GeForce cards run
// 16-bit products with 32-bit sums at half the rate of 16-bit sums (NVIDIA Ada GPU Architecture whitepaper, appendix A: RTX 4090 165 against 330 TFLOPS, INT8 660 TOPS), and all our kernels use the former.
// Turing (sm_75) has the 8-deep forms only: those run with "sm75".
//
//   dotnet run tools/llm-bench/mma_rate_bench.cs -c Release [sm75] [groups=4: groups of eight warps a core]
using ILGPU; using ILGPU.Runtime; using ILGPU.Runtime.Cuda; using SpawnDev.ILGPU.ML;
bool sm75 = args.Contains("sm75"); using var context = MLContext.Create().ToContext(); using var acc = context.GetCudaDevices()[0].CreateAccelerator(context); const int Rounds = 4000; int groups = acc.NumMultiprocessors * int.Parse(args.FirstOrDefault(a => a.StartsWith("groups="))?[7..] ?? "4");
Console.WriteLine($"{acc.Name}, {acc.NumMultiprocessors} cores, sm_{((CudaAccelerator)acc).Architecture}"); using var o = acc.Allocate1D<float>((long)groups * 256);
void Rate(string what, Action<ArrayView1D<float, Stride1D.Dense>, int, int> kernel, double workAThread, string unit)
{
    var k = acc.LoadStreamKernel(kernel); var c = new KernelConfig(groups, 256); k(c, o.View, 1, 10); acc.Synchronize(); double best = 1e9;
    for (int r = 0; r < 5; r++) { var sw = System.Diagnostics.Stopwatch.StartNew(); k(c, o.View, r + 1, Rounds); acc.Synchronize(); best = Math.Min(best, sw.Elapsed.TotalSeconds); }
    Console.WriteLine($"  {what,-52} {workAThread * 8 * Rounds * 256.0 * groups / best / 1e12,7:F2} T{unit}/s   ({best * 1000:F1} ms)");
}
if (!sm75)
{
    Rate("fp16 products, fp32 sums (m16n8k16)", Kernels.F16F32, 16 * 8 * 16 / 32.0, "MAC");
    Rate("fp16 products, fp16 sums (m16n8k16)", Kernels.F16F16, 16 * 8 * 16 / 32.0, "MAC");
    Rate("fp16 products, fp16 sums over 32, then fp32", Kernels.F16F16Then32, 2 * 16 * 8 * 16 / 32.0, "MAC");
    Rate("int8 products (m16n8k32)", Kernels.S8, 16 * 8 * 32 / 32.0, "MAC");
}
Rate("fp16 products, fp32 sums (m16n8k8)", Kernels.F16F32K8, 16 * 8 * 8 / 32.0, "MAC");
Rate("fp16 products, fp16 sums (m16n8k8)", Kernels.F16F16K8, 16 * 8 * 8 / 32.0, "MAC");
Rate("int8 products (m16n8k16)", Kernels.S8K16, 16 * 8 * 16 / 32.0, "MAC");
Rate("int32 to fp32", Kernels.I32F32, 1, "op"); Rate("fp16 to fp32", Kernels.F16ToF32, 1, "op");

static class Kernels
{
    // one step of each of the eight chains; the operands change with the thread so nothing is folded away
    public static void F16F32(ArrayView1D<float, Stride1D.Dense> o, int seed, int rounds)
    {
        uint a = 0x2C002C00u + (uint)(Group.IdxX & 7) * (uint)seed, b = a ^ 0x00010001u; float s = 0;
        float c0 = 0, c1 = 0, c2 = 0, c3 = 0, d0 = 0, d1 = 0, d2 = 0, d3 = 0, e0 = 0, e1 = 0, e2 = 0, e3 = 0, f0 = 0, f1 = 0, f2 = 0, f3 = 0, g0 = 0, g1 = 0, g2 = 0, g3 = 0, h0 = 0, h1 = 0, h2 = 0, h3 = 0, i0 = 0, i1 = 0, i2 = 0, i3 = 0, j0 = 0, j1 = 0, j2 = 0, j3 = 0;
        for (int r = 0; r < rounds; r++)
        {
            Step(a, b, ref c0, ref c1, ref c2, ref c3); Step(a, b, ref d0, ref d1, ref d2, ref d3); Step(a, b, ref e0, ref e1, ref e2, ref e3); Step(a, b, ref f0, ref f1, ref f2, ref f3);
            Step(a, b, ref g0, ref g1, ref g2, ref g3); Step(a, b, ref h0, ref h1, ref h2, ref h3); Step(a, b, ref i0, ref i1, ref i2, ref i3); Step(a, b, ref j0, ref j1, ref j2, ref j3);
        }
        s = c0 + c1 + c2 + c3 + d0 + d1 + d2 + d3 + e0 + e1 + e2 + e3 + f0 + f1 + f2 + f3 + g0 + g1 + g2 + g3 + h0 + h1 + h2 + h3 + i0 + i1 + i2 + i3 + j0 + j1 + j2 + j3; o[Grid.IdxX * 256 + Group.IdxX] = s;
    }
    static void Step(uint a, uint b, ref float c0, ref float c1, ref float c2, ref float c3)
    {
        CudaAsm.Emit("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %4, %4, %4}, {%5, %5}, {%6, %7, %8, %9};", out float d0, out float d1, out float d2, out float d3, a, b, c0, c1, c2, c3); c0 = d0; c1 = d1; c2 = d2; c3 = d3;
    }
    public static void F16F32K8(ArrayView1D<float, Stride1D.Dense> o, int seed, int rounds)
    {
        uint a = 0x2C002C00u + (uint)(Group.IdxX & 7) * (uint)seed, b = a ^ 0x00010001u;
        float c0 = 0, c1 = 0, c2 = 0, c3 = 0, d0 = 0, d1 = 0, d2 = 0, d3 = 0, e0 = 0, e1 = 0, e2 = 0, e3 = 0, f0 = 0, f1 = 0, f2 = 0, f3 = 0, g0 = 0, g1 = 0, g2 = 0, g3 = 0, h0 = 0, h1 = 0, h2 = 0, h3 = 0, i0 = 0, i1 = 0, i2 = 0, i3 = 0, j0 = 0, j1 = 0, j2 = 0, j3 = 0;
        for (int r = 0; r < rounds; r++)
        {
            StepK8(a, b, ref c0, ref c1, ref c2, ref c3); StepK8(a, b, ref d0, ref d1, ref d2, ref d3); StepK8(a, b, ref e0, ref e1, ref e2, ref e3); StepK8(a, b, ref f0, ref f1, ref f2, ref f3);
            StepK8(a, b, ref g0, ref g1, ref g2, ref g3); StepK8(a, b, ref h0, ref h1, ref h2, ref h3); StepK8(a, b, ref i0, ref i1, ref i2, ref i3); StepK8(a, b, ref j0, ref j1, ref j2, ref j3);
        }
        o[Grid.IdxX * 256 + Group.IdxX] = c0 + c1 + c2 + c3 + d0 + d1 + d2 + d3 + e0 + e1 + e2 + e3 + f0 + f1 + f2 + f3 + g0 + g1 + g2 + g3 + h0 + h1 + h2 + h3 + i0 + i1 + i2 + i3 + j0 + j1 + j2 + j3;
    }
    static void StepK8(uint a, uint b, ref float c0, ref float c1, ref float c2, ref float c3)
    {
        CudaAsm.Emit("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %4}, {%5}, {%6, %7, %8, %9};", out float d0, out float d1, out float d2, out float d3, a, b, c0, c1, c2, c3); c0 = d0; c1 = d1; c2 = d2; c3 = d3;
    }
    public static void F16F16(ArrayView1D<float, Stride1D.Dense> o, int seed, int rounds)
    {
        uint a = 0x2C002C00u + (uint)(Group.IdxX & 7) * (uint)seed, b = a ^ 0x00010001u, c0 = 0, c1 = 0, d0 = 0, d1 = 0, e0 = 0, e1 = 0, f0 = 0, f1 = 0, g0 = 0, g1 = 0, h0 = 0, h1 = 0, i0 = 0, i1 = 0, j0 = 0, j1 = 0;
        for (int r = 0; r < rounds; r++) { Half(a, b, ref c0, ref c1); Half(a, b, ref d0, ref d1); Half(a, b, ref e0, ref e1); Half(a, b, ref f0, ref f1); Half(a, b, ref g0, ref g1); Half(a, b, ref h0, ref h1); Half(a, b, ref i0, ref i1); Half(a, b, ref j0, ref j1); }
        o[Grid.IdxX * 256 + Group.IdxX] = c0 ^ c1 ^ d0 ^ d1 ^ e0 ^ e1 ^ f0 ^ f1 ^ g0 ^ g1 ^ h0 ^ h1 ^ i0 ^ i1 ^ j0 ^ j1;
    }
    static void Half(uint a, uint b, ref uint c0, ref uint c1) { CudaAsm.Emit("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0, %1}, {%2, %2, %2, %2}, {%3, %3}, {%4, %5};", out uint d0, out uint d1, a, b, c0, c1); c0 = d0; c1 = d1; }
    public static void F16F16K8(ArrayView1D<float, Stride1D.Dense> o, int seed, int rounds)
    {
        uint a = 0x2C002C00u + (uint)(Group.IdxX & 7) * (uint)seed, b = a ^ 0x00010001u, c0 = 0, c1 = 0, d0 = 0, d1 = 0, e0 = 0, e1 = 0, f0 = 0, f1 = 0, g0 = 0, g1 = 0, h0 = 0, h1 = 0, i0 = 0, i1 = 0, j0 = 0, j1 = 0;
        for (int r = 0; r < rounds; r++) { HalfK8(a, b, ref c0, ref c1); HalfK8(a, b, ref d0, ref d1); HalfK8(a, b, ref e0, ref e1); HalfK8(a, b, ref f0, ref f1); HalfK8(a, b, ref g0, ref g1); HalfK8(a, b, ref h0, ref h1); HalfK8(a, b, ref i0, ref i1); HalfK8(a, b, ref j0, ref j1); }
        o[Grid.IdxX * 256 + Group.IdxX] = c0 ^ c1 ^ d0 ^ d1 ^ e0 ^ e1 ^ f0 ^ f1 ^ g0 ^ g1 ^ h0 ^ h1 ^ i0 ^ i1 ^ j0 ^ j1;
    }
    static void HalfK8(uint a, uint b, ref uint c0, ref uint c1) { CudaAsm.Emit("mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16 {%0, %1}, {%2, %2}, {%3}, {%4, %5};", out uint d0, out uint d1, a, b, c0, c1); c0 = d0; c1 = d1; }
    // what a kernel would do: 32 products in fp16, the sum converted, scaled and added in fp32
    public static void F16F16Then32(ArrayView1D<float, Stride1D.Dense> o, int seed, int rounds)
    {
        uint a = 0x2C002C00u + (uint)(Group.IdxX & 7) * (uint)seed, b = a ^ 0x00010001u; float x = 1f + seed * 1e-6f;
        float c0 = 0, c1 = 0, c2 = 0, c3 = 0, d0 = 0, d1 = 0, d2 = 0, d3 = 0, e0 = 0, e1 = 0, e2 = 0, e3 = 0, f0 = 0, f1 = 0, f2 = 0, f3 = 0, g0 = 0, g1 = 0, g2 = 0, g3 = 0, h0 = 0, h1 = 0, h2 = 0, h3 = 0, i0 = 0, i1 = 0, i2 = 0, i3 = 0, j0 = 0, j1 = 0, j2 = 0, j3 = 0;
        for (int r = 0; r < rounds; r++)
        {
            Both(a, b, x, ref c0, ref c1, ref c2, ref c3); Both(a, b, x, ref d0, ref d1, ref d2, ref d3); Both(a, b, x, ref e0, ref e1, ref e2, ref e3); Both(a, b, x, ref f0, ref f1, ref f2, ref f3);
            Both(a, b, x, ref g0, ref g1, ref g2, ref g3); Both(a, b, x, ref h0, ref h1, ref h2, ref h3); Both(a, b, x, ref i0, ref i1, ref i2, ref i3); Both(a, b, x, ref j0, ref j1, ref j2, ref j3);
        }
        o[Grid.IdxX * 256 + Group.IdxX] = c0 + c1 + c2 + c3 + d0 + d1 + d2 + d3 + e0 + e1 + e2 + e3 + f0 + f1 + f2 + f3 + g0 + g1 + g2 + g3 + h0 + h1 + h2 + h3 + i0 + i1 + i2 + i3 + j0 + j1 + j2 + j3;
    }
    static void Both(uint a, uint b, float x, ref float c0, ref float c1, ref float c2, ref float c3)
    {
        CudaAsm.Emit("{ .reg .b32 p, q, z; .reg .b16 h0, h1, h2, h3; mov.b32 z, 0; mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {p, q}, {%4, %4, %4, %4}, {%5, %5}, {z, z}; mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {p, q}, {%5, %4, %4, %4}, {%5, %4}, {p, q}; "
            + "mov.b32 {h0, h1}, p; mov.b32 {h2, h3}, q; cvt.f32.f16 %0, h0; cvt.f32.f16 %1, h1; cvt.f32.f16 %2, h2; cvt.f32.f16 %3, h3; }", out float s0, out float s1, out float s2, out float s3, a, b);
        c0 = float.MultiplyAddEstimate(x, s0, c0); c1 = float.MultiplyAddEstimate(x, s1, c1); c2 = float.MultiplyAddEstimate(x, s2, c2); c3 = float.MultiplyAddEstimate(x, s3, c3);
    }
    public static void S8(ArrayView1D<float, Stride1D.Dense> o, int seed, int rounds)
    {
        uint a = 0x01020301u + (uint)(Group.IdxX & 7) * (uint)seed, b = a ^ 0x00010001u; int c0 = 0, c1 = 0, c2 = 0, c3 = 0, d0 = 0, d1 = 0, d2 = 0, d3 = 0, e0 = 0, e1 = 0, e2 = 0, e3 = 0, f0 = 0, f1 = 0, f2 = 0, f3 = 0, g0 = 0, g1 = 0, g2 = 0, g3 = 0, h0 = 0, h1 = 0, h2 = 0, h3 = 0, i0 = 0, i1 = 0, i2 = 0, i3 = 0, j0 = 0, j1 = 0, j2 = 0, j3 = 0;
        for (int r = 0; r < rounds; r++)
        {
            Int(a, b, ref c0, ref c1, ref c2, ref c3); Int(a, b, ref d0, ref d1, ref d2, ref d3); Int(a, b, ref e0, ref e1, ref e2, ref e3); Int(a, b, ref f0, ref f1, ref f2, ref f3);
            Int(a, b, ref g0, ref g1, ref g2, ref g3); Int(a, b, ref h0, ref h1, ref h2, ref h3); Int(a, b, ref i0, ref i1, ref i2, ref i3); Int(a, b, ref j0, ref j1, ref j2, ref j3);
        }
        o[Grid.IdxX * 256 + Group.IdxX] = c0 ^ c1 ^ c2 ^ c3 ^ d0 ^ d1 ^ d2 ^ d3 ^ e0 ^ e1 ^ e2 ^ e3 ^ f0 ^ f1 ^ f2 ^ f3 ^ g0 ^ g1 ^ g2 ^ g3 ^ h0 ^ h1 ^ h2 ^ h3 ^ i0 ^ i1 ^ i2 ^ i3 ^ j0 ^ j1 ^ j2 ^ j3;
    }
    static void Int(uint a, uint b, ref int c0, ref int c1, ref int c2, ref int c3)
    {
        CudaAsm.Emit("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0, %1, %2, %3}, {%4, %4, %4, %4}, {%5, %5}, {%6, %7, %8, %9};", out int d0, out int d1, out int d2, out int d3, a, b, c0, c1, c2, c3); c0 = d0; c1 = d1; c2 = d2; c3 = d3;
    }
    public static void S8K16(ArrayView1D<float, Stride1D.Dense> o, int seed, int rounds)
    {
        uint a = 0x01020301u + (uint)(Group.IdxX & 7) * (uint)seed, b = a ^ 0x00010001u; int c0 = 0, c1 = 0, c2 = 0, c3 = 0, d0 = 0, d1 = 0, d2 = 0, d3 = 0, e0 = 0, e1 = 0, e2 = 0, e3 = 0, f0 = 0, f1 = 0, f2 = 0, f3 = 0, g0 = 0, g1 = 0, g2 = 0, g3 = 0, h0 = 0, h1 = 0, h2 = 0, h3 = 0, i0 = 0, i1 = 0, i2 = 0, i3 = 0, j0 = 0, j1 = 0, j2 = 0, j3 = 0;
        for (int r = 0; r < rounds; r++)
        {
            IntK16(a, b, ref c0, ref c1, ref c2, ref c3); IntK16(a, b, ref d0, ref d1, ref d2, ref d3); IntK16(a, b, ref e0, ref e1, ref e2, ref e3); IntK16(a, b, ref f0, ref f1, ref f2, ref f3);
            IntK16(a, b, ref g0, ref g1, ref g2, ref g3); IntK16(a, b, ref h0, ref h1, ref h2, ref h3); IntK16(a, b, ref i0, ref i1, ref i2, ref i3); IntK16(a, b, ref j0, ref j1, ref j2, ref j3);
        }
        o[Grid.IdxX * 256 + Group.IdxX] = c0 ^ c1 ^ c2 ^ c3 ^ d0 ^ d1 ^ d2 ^ d3 ^ e0 ^ e1 ^ e2 ^ e3 ^ f0 ^ f1 ^ f2 ^ f3 ^ g0 ^ g1 ^ g2 ^ g3 ^ h0 ^ h1 ^ h2 ^ h3 ^ i0 ^ i1 ^ i2 ^ i3 ^ j0 ^ j1 ^ j2 ^ j3;
    }
    static void IntK16(uint a, uint b, ref int c0, ref int c1, ref int c2, ref int c3)
    {
        CudaAsm.Emit("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 {%0, %1, %2, %3}, {%4, %4}, {%5}, {%6, %7, %8, %9};", out int d0, out int d1, out int d2, out int d3, a, b, c0, c1, c2, c3); c0 = d0; c1 = d1; c2 = d2; c3 = d3;
    }
    public static void I32F32(ArrayView1D<float, Stride1D.Dense> o, int seed, int rounds)
    {
        int a = seed + Group.IdxX, b = a + 1, c = a + 2, d = a + 3, e = a + 4, f = a + 5, g = a + 6, h = a + 7;
        for (int r = 0; r < rounds; r++) { Conv(ref a); Conv(ref b); Conv(ref c); Conv(ref d); Conv(ref e); Conv(ref f); Conv(ref g); Conv(ref h); }
        o[Grid.IdxX * 256 + Group.IdxX] = a ^ b ^ c ^ d ^ e ^ f ^ g ^ h;
    }
    static void Conv(ref int x) { CudaAsm.Emit("{ .reg .f32 f; cvt.rn.f32.s32 f, %1; mov.b32 %0, f; }", out int y, x); x = y; }
    public static void F16ToF32(ArrayView1D<float, Stride1D.Dense> o, int seed, int rounds)
    {
        int a = seed + Group.IdxX, b = a + 1, c = a + 2, d = a + 3, e = a + 4, f = a + 5, g = a + 6, h = a + 7;
        for (int r = 0; r < rounds; r++) { Wide(ref a); Wide(ref b); Wide(ref c); Wide(ref d); Wide(ref e); Wide(ref f); Wide(ref g); Wide(ref h); }
        o[Grid.IdxX * 256 + Group.IdxX] = a ^ b ^ c ^ d ^ e ^ f ^ g ^ h;
    }
    static void Wide(ref int x) { CudaAsm.Emit("{ .reg .f32 f; .reg .b16 l, h; mov.b32 {l, h}, %1; cvt.f32.f16 f, l; mov.b32 %0, f; }", out int y, x); x = y; }
}
