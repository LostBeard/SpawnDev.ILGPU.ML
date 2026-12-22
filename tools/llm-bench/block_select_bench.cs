#:project ../../SpawnDev.ILGPU.ML/SpawnDev.ILGPU.ML.csproj
#:property PublishAot=false
// The selection of Qwen4's sparse attention (one attention block: 4 heads of 128, blocks of 4, budget 512) at growing contexts: a decode step and a prompt's last 1,000 positions
//   dotnet run block_select_bench.cs -c Release
using System.Diagnostics;
using ILGPU;
using ILGPU.Runtime;
using ILGPU.Runtime.Cuda;
using SpawnDev.ILGPU.ML;
using SpawnDev.ILGPU.ML.Kernels;
using var context = MLContext.Create().ToContext(); using Accelerator acc = context.CreateCudaAccelerator(0);
var k = new SparseAttentionKernels(acc); var rnd = new Random(1);
float[] R(int n) { var a = new float[n]; for (int i = 0; i < n; i++) a[i] = (float)(rnd.NextDouble() * 2 - 1); return a; }
Console.WriteLine(acc.Name);
foreach (int context2 in new[] { 3000, 8000, 32000, 131072 })
{
    int blocks = context2 / 4; using var keys = acc.Allocate1D(R((int)SparseAttentionKernels.StoreLength(blocks, 128)));
    foreach (int rows in new[] { 1, 1000 })
    {
        using var q = acc.Allocate1D(R(rows * 512)); using var lists = acc.Allocate1D<float>(rows * 512); using var scores = acc.Allocate1D<float>(SparseAttentionKernels.ScoreRoom(rows, blocks));
        var us = new List<double>(); var sw = new Stopwatch();
        for (int i = -5; i < (rows == 1 ? 200 : 15); i++) { sw.Restart(); k.Select(q.View, keys.View, lists.View, scores.View, rows, context2 - rows, 4, 128, 4, 512); acc.Synchronize(); if (i >= 0) us.Add(sw.Elapsed.TotalMicroseconds); }
        Console.WriteLine($"{context2,7:N0} tokens, {rows,5:N0} rows: {us.Order().ElementAt(us.Count / 2),9:N0} us");
    }
}
