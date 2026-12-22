#:project ../../SpawnDev.ILGPU.ML/SpawnDev.ILGPU.ML.csproj
#:property PublishAot=false
// One attention block with a sliding window, and one without, at growing contexts: gpt-oss (64 query heads of 64 on 8 K/V heads, a sink a head, window 128) and Gemma's shape (8 heads of 256 on 4, window 1,024).
// "all keys" is the attention as it was before 2026-12-22 (every query walks every key, no split kernels for these shapes), "now" what it chooses today. A decode step (ten blocks a
// synchronize, as in a token: time a block), four rows, and the last 256 rows of a prompt.
//   dotnet run window_attention_bench.cs -c Release            (ILGPU's CUDA device 0; "fp32" for an fp32 store, default bf16)
using System.Diagnostics;
using ILGPU;
using ILGPU.Runtime;
using ILGPU.Runtime.Cuda;
using SpawnDev.ILGPU.ML;
using SpawnDev.ILGPU.ML.Kernels;

bool low = !args.Contains("fp32"); const int Store = 8192;
using var context = MLContext.Create().ToContext(); using Accelerator acc = context.CreateCudaAccelerator(0);
using var fa = new FusedAttentionKernel(acc); var rnd = new Random(1);
Console.WriteLine($"{acc.Name}, {(low ? "bf16" : "fp32")} store of {Store:N0} tokens; ms a block, median");
foreach (var (model, H, KvH, D, window, sinks) in new[] { ("gpt-oss", 64, 8, 64, 128, 64), ("Gemma", 8, 4, 256, 1024, 0) })
{
    float[] R(int count) { var a = new float[count]; for (int i = 0; i < count; i++) a[i] = (float)(rnd.NextDouble() * 2 - 1); return a; }
    int n = Store * KvH * D; float[] k = R(n), v = R(n);
    using var kf = low ? null : acc.Allocate1D(k); using var vf = low ? null : acc.Allocate1D(v);
    using var kb = low ? acc.Allocate1D(Array.ConvertAll(k, x => (BFloat16)x)) : null; using var vb = low ? acc.Allocate1D(Array.ConvertAll(v, x => (BFloat16)x)) : null;
    using var sink = acc.Allocate1D(R(Math.Max(1, sinks)));
    foreach (int tokens in new[] { 100, 600, 2500, 8000 })
        foreach (int rows in new[] { 1, 4, 256 })
        {
            if (rows > tokens) continue;
            using var q = acc.Allocate1D(R(rows * H * D)); using var o = acc.Allocate1D<float>(rows * H * D);
            double Time(int w, bool now)
            {
                FusedAttentionKernel.EnableWindowKeys = FusedAttentionKernel.EnableSplitKvDecode = FusedAttentionKernel.EnableSplitKeys = now;
                ArrayView1D<float, Stride1D.Dense>? s = sinks > 0 ? sink.View : (ArrayView1D<float, Stride1D.Dense>?)null;
                void Run()
                {
                    if (low) fa.ForwardStrided<BFloat16>(q.View, kb!.View, vb!.View, o.View, H, KvH, rows, tokens, D, true, w, tokens - rows, 0f, Store * D, s, sinks, true, true, true);
                    else fa.ForwardStrided<float>(q.View, kf!.View, vf!.View, o.View, H, KvH, rows, tokens, D, true, w, tokens - rows, 0f, Store * D, s, sinks, true, true, true);
                }
                int blocks = rows <= 4 ? 10 : 1; var ms = new List<double>(); var sw = new Stopwatch(); var all = Stopwatch.StartNew();
                for (int i = -3; i < 60 && (i < 5 || all.Elapsed.TotalSeconds < 0.6); i++)
                {
                    sw.Restart(); for (int b = 0; b < blocks; b++) Run(); acc.Synchronize();
                    if (i >= 0) ms.Add(sw.Elapsed.TotalMilliseconds / blocks);
                }
                return ms.Order().ElementAt(ms.Count / 2);
            }
            double w0 = Time(window, false), w1 = Time(window, true), g0 = Time(int.MaxValue, false), g1 = Time(int.MaxValue, true), w2 = Time(window, true), g2 = Time(int.MaxValue, true);   // the new ones twice: how steady it is
            Console.WriteLine($"{model,-7} {tokens,5:N0} tokens, {rows,3} rows: window of {window,5:N0}: all keys {w0,7:F3}, now {w1,7:F3} / {w2,7:F3} | no window: before {g0,7:F3}, now {g1,7:F3} / {g2,7:F3}");
        }
}
