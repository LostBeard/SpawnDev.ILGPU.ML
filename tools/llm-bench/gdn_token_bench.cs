#:project ../../SpawnDev.ILGPU.ML/SpawnDev.ILGPU.ML.csproj
#:property PublishAot=false
// One Gated DeltaNet block (GatedDeltaNetOperator's kernels) at qwen4exp's sizes: 16 key heads and 32 value heads of 128, conv 4 over 8,192 channels. The time
// of each part with a wait after it, for one decoded token and for a prompt, and the whole sequence with one wait at the end.
//
//   dotnet run gdn_token_bench.cs -c Release -- [cuda|opencl] [reps=300]
using System.Diagnostics;
using ILGPU;
using ILGPU.Runtime;
using ILGPU.Runtime.Cuda;
using ILGPU.Runtime.OpenCL;
using SpawnDev.ILGPU.ML;
using SpawnDev.ILGPU.ML.Kernels;

bool cl = args.Length > 0 && args[0] == "opencl"; int reps = args.Length > 1 ? int.Parse(args[1]) : 300;
using var context = MLContext.Create().ToContext();
using Accelerator acc = cl ? context.GetCLDevices()[0].CreateAccelerator(context) : context.CreateCudaAccelerator(0);
const int KH = 16, VH = 32, D = 128, Q = KH * D, V = VH * D, C = 2 * Q + V, L = 4;
var rnd = new Random(5);
MemoryBuffer1D<float, Stride1D.Dense> R(int n, float s = 1f) { var a = new float[n]; for (int i = 0; i < n; i++) a[i] = (float)(rnd.NextDouble() * 2 - 1) * s; return acc.Allocate1D(a); }
using var ops = new GatedDeltaNetOps(acc); using var scan = new GatedDeltaNetKernel(acc);
Console.WriteLine($"{acc.Name} ({acc.AcceleratorType}), median of {reps}");
foreach (int T in new[] { 1, 64, 512 })
{
    using var qkv = R(T * C); using var w = R(C * L); using var hist = R((L - 1) * C); using var q = R(T * Q); using var k = R(T * Q); using var v = R(T * V);
    using var a = R(T * VH); using var b = R(T * VH); using var ssmA = R(VH, 0.5f); using var dt = R(VH, 0.5f); using var norm = R(D); using var z = R(T * V);
    using var state = R(VH * D * D, 0.01f); using var o = R(T * V); using var o2 = R(T * V);
    ssmA.View.CopyFromCPU(Enumerable.Range(0, VH).Select(i => -0.5f - 0.01f * i).ToArray());
    var parts = new (string Name, Action Run)[]
    {
        ("conv + silu + split", () => ops.CausalConvSiluSplitWithHistory(qkv.View, w.View, hist.View, q.View, k.View, v.View, T, Q, Q, V, L)),
        ("L2 norm of q", () => ops.L2NormHeads(q.View, T * KH, D)),
        ("L2 norm of k", () => ops.L2NormHeads(k.View, T * KH, D)),
        ("scan", () => scan.Forward(q.View, k.View, v.View, a.View, b.View, ssmA.View, dt.View, o.View, state.View, T, KH, D, VH, D)),
        ("gated norm", () => ops.GatedRmsNorm(o.View, norm.View, z.View, o2.View, T * VH, D, true)),
    };
    double Median(Action run, int n)
    {
        var us = new double[n]; var sw = new Stopwatch();
        for (int i = -20; i < n; i++) { sw.Restart(); run(); acc.Synchronize(); if (i >= 0) us[i] = sw.Elapsed.TotalMicroseconds; }
        Array.Sort(us); return us[n / 2];
    }
    int count = T == 1 ? reps : Math.Max(20, reps / 10);
    double empty = Median(() => { }, count);
    Console.WriteLine($"{T,4} tokens: all with one wait {Median(() => { foreach (var p in parts) p.Run(); }, count),7:F0} us;  each with its wait: "
        + string.Join(", ", parts.Select(p => $"{p.Name} {Median(p.Run, count):F0}")) + $" (an empty wait {empty:F0})");
}
