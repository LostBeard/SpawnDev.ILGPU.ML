#:project ../../SpawnDev.ILGPU.ML/SpawnDev.ILGPU.ML.csproj
#:property PublishAot=false
// One attention block of Qwen4 (16 query heads, 2 K/V heads, 256 a head) over its key list (512 blocks of 4 + the tail) against dense attention, at growing contexts:
// a decode step (ten blocks a synchronize, as in a token: time a block), four rows (a speculative step) and the last 1,000 rows of a prompt. Lists are random and ascending: the keys lie all over the store.
//   dotnet run key_list_attention_bench.cs -c Release            (ILGPU's CUDA device 0; add "bf16" for a bf16 store, "all" for the thread-a-query kernel too: ~40x slower, "regs" for the registers
//   and local memory (spilled registers, arrays that stayed in memory) the driver gave each kernel)
using System.Diagnostics;
using ILGPU;
using ILGPU.Runtime;
using ILGPU.Runtime.Cuda;
using SpawnDev.ILGPU.ML;
using SpawnDev.ILGPU.ML.Kernels;

const int H = 16, KvH = 2, D = 256, Block = 4, Budget = 512, Layers = 10;
bool low = args.Contains("bf16");
if (args.Contains("regs")) { Trace.Listeners.Add(new TextWriterTraceListener(Console.Out)); Trace.AutoFlush = true; CudaAccelerator.VerboseModuleLoad = true; }
using var context = MLContext.Create().ToContext(); using Accelerator acc = context.CreateCudaAccelerator(0);
using var fa = new FusedAttentionKernel(acc); var rnd = new Random(1);
Console.WriteLine($"{acc.Name}, {(low ? "bf16" : "fp32")} store");
foreach (int tokens in new[] { 1024, 2051, 3000, 32000, 131072 })
{
    int n = tokens * KvH * D;
    float[] R(int count) { var a = new float[count]; int own = Math.Min(count, 1 << 20); for (int i = 0; i < own; i++) a[i] = (float)(rnd.NextDouble() * 2 - 1); for (int i = own; i < count; i += own) Array.Copy(a, 0, a, i, Math.Min(own, count - i)); return a; }
    using var kf = low ? null : acc.Allocate1D(R(n)); using var vf = low ? null : acc.Allocate1D(R(n));
    using var kb = low ? acc.Allocate1D(R(n).Select(x => (BFloat16)x).ToArray()) : null; using var vb = low ? acc.Allocate1D(R(n).Select(x => (BFloat16)x).ToArray()) : null;
    foreach (int rows in new[] { 1, 4, 1000 })
    {
        using var q = acc.Allocate1D(R(rows * H * D)); using var o = acc.Allocate1D<float>(rows * H * D);
        var lists = new float[rows * Budget];
        for (int r = 0; r < rows; r++)
        {
            int seen = (tokens - rows + r + 1) / Block, need = Math.Min(Budget, seen), at = r * Budget;
            for (int b = 0; b < seen && need > 0; b++) if (rnd.Next(seen - b) < need) { lists[at++] = b; need--; }   // each choice of `need` blocks equally likely
        }
        using var list = acc.Allocate1D(lists);
        int slice = rows;       // queries an attention call takes: "slices" cuts a prompt into steps of 8, each up to its own last key
        void Run(bool listed) { for (int at = 0; at < rows; at += slice) Part(listed, at, Math.Min(slice, rows - at)); }
        void Part(bool listed, int at, int n)
        {
            ArrayView1D<float, Stride1D.Dense>? l = listed ? list.View.SubView(at * Budget, n * Budget) : (ArrayView1D<float, Stride1D.Dense>?)null;
            var (qv, ov) = (q.View.SubView(at * H * D, n * H * D), o.View.SubView(at * H * D, n * H * D)); int first = tokens - rows + at;
            if (low) fa.ForwardStrided<BFloat16>(qv, kb!.View, vb!.View, ov, H, KvH, n, first + n, D, true, int.MaxValue, first, 0f, tokens * D, null, 0, true, true, true, l, Budget, Block);
            else fa.ForwardStrided<float>(qv, kf!.View, vf!.View, ov, H, KvH, n, first + n, D, true, int.MaxValue, first, 0f, tokens * D, null, 0, true, true, true, l, Budget, Block);
        }
        double Time(bool listed)
        {
            int blocks = rows <= 4 ? Layers : 1; long before = fa.SplitKeysCalls; var ms = new List<double>(); var sw = new Stopwatch(); var all = Stopwatch.StartNew();
            for (int i = -3; i < (rows <= 4 ? 60 : 12) && (i < 3 || all.Elapsed.TotalSeconds < 1.5); i++)
            {
                sw.Restart(); for (int b = 0; b < blocks; b++) Run(listed); acc.Synchronize();
                if (i >= 0) ms.Add(sw.Elapsed.TotalMilliseconds / blocks);
            }
            if (FusedAttentionKernel.EnableSplitKeys != fa.SplitKeysCalls > before) throw new Exception("not on the kernels it was meant for");
            return ms.Order().ElementAt(ms.Count / 2);
        }
        foreach (string kernels in new[] { "keys", "slices", "rows", "register", "lanes", "per query" })
        {
            if (kernels == "keys" && rows > 8 || kernels == "slices" && rows <= 8 || kernels == "rows" && rows < FusedAttentionKernel.GroupRowsMinQueries || kernels == "per query" && !args.Contains("all")) continue;
            FusedAttentionKernel.EnableSplitKeys = kernels is "keys" or "slices"; slice = kernels == "slices" ? 8 : rows; FusedAttentionKernel.EnableGroupRows = kernels == "rows";
            FusedAttentionKernel.EnableRegisterAttention = kernels == "register"; FusedAttentionKernel.EnableLaneSplitAttention = kernels != "per query";
            double chosen = Time(true), dense = rows <= 4 || tokens <= 3000 ? Time(false) : double.NaN;   // 1,000 dense rows over a long context run for seconds
            Console.WriteLine($"{tokens,7:N0} tokens, {rows,5:N0} rows, {kernels,-9} ({fa.LastListedKernel}): listed {chosen,9:F3} ms a block, dense {(double.IsNaN(dense) ? "      -" : $"{dense,9:F3}")}");
        }
    }
}
