#:project ../../SpawnDev.ILGPU.ML/SpawnDev.ILGPU.ML.csproj
#:property PublishAot=false
#:property AssemblyName=SpawnDev.ILGPU.ML.Demo.Shared
// A prompt's attention on CUDA's tensor cores (PromptCores), by turns: through shared memory (MmaFlashHeads), straight into registers with fp32 sums (what ProductRounding.Exact runs) and with fp16 sums of the values (as llama.cpp's).
// The heads of the models we measure, rows behind others. (The assembly has the tests' name to see the library's internals.)
//
//   dotnet run tools/llm-bench/prompt_cores_bench.cs -c Release [sm75] [d=128] [window=0]
using ILGPU; using ILGPU.Runtime; using ILGPU.Runtime.Cuda; using SpawnDev.ILGPU.ML; using SpawnDev.ILGPU.ML.Kernels; using System.Diagnostics; using Half = ILGPU.Half;
int Arg(string name, int other) => args.FirstOrDefault(a => a.StartsWith(name + "=")) is { } a ? int.Parse(a[(name.Length + 1)..]) : other;
FusedDequantMatMul.ForceSm75Mma = args.Contains("sm75"); int only = Arg("d", 0), window = Arg("window", 0) is > 0 and var some ? some : 1 << 30;
using var context = MLContext.Create().ToContext(); using var acc = context.GetCudaDevices()[0].CreateAccelerator(context); var cores = new PromptCores(acc);
Console.WriteLine($"# {acc.Name}, window {window}: us an attention (median of 7) and TMAC/s; shared memory | registers, fp32 sums | registers, fp16 sums");
var ways = new (bool Direct, ProductRounding Rounding)[] { (false, ProductRounding.Exact), (true, ProductRounding.Exact), (true, ProductRounding.LikeLlamaCpp) };
foreach (var (model, H, kvH, D) in new[] { ("Qwen3 4B", 32, 8, 128), ("Ministral 3B", 24, 8, 128), ("SmolLM2 1.7B", 32, 32, 64), ("Gemma 4 E4B", 8, 2, 256), ("Gemma 3 4B", 8, 4, 256), ("Gemma 4 E4B, global", 8, 2, 512) })
{
    if (only > 0 && D != only) continue;
    foreach (var (R, p) in new[] { (64, 0), (64, 1000), (256, 0), (256, 256), (512, 0), (512, 512), (1024, 0), (1024, 1024), (1024, 3072), (64, 4000) })
    {
        int keys = p + R; var rng = new Random(3); float N() => (float)(Math.Sqrt(-2 * Math.Log(1 - rng.NextDouble())) * Math.Cos(6.283185307 * rng.NextDouble())); var some1 = Enumerable.Range(0, 1 << 16).Select(_ => N()).ToArray();
        Half[] Store() { var a = new Half[keys * kvH * D]; for (int i = 0; i < a.Length; i++) a[i] = (Half)some1[(i * 7919L + i / 65536) & 65535]; return a; }
        var qh = new float[R * H * D]; for (int i = 0; i < qh.Length; i++) qh[i] = some1[(i * 104729L + 11) & 65535]; using var q = acc.Allocate1D(qh); using var k = acc.Allocate1D(Store()); using var v = acc.Allocate1D(Store()); using var o = acc.Allocate1D<float>(qh.Length);
        double macs = 2.0 * D * H * Enumerable.Range(0, R).Sum(r => (double)Math.Min(window, p + r + 1)) / 1e6; var times = ways.Select(_ => new List<double>()).ToArray(); int often = 0;
        void Go(int way) { PromptCores.Direct = ways[way].Direct; FusedDequantMatMul.Rounding = ways[way].Rounding; cores.Run(q.View, k.View.BaseView.Cast<uint>(), v.View.BaseView.Cast<uint>(), o.View, R, H, kvH, D, p, window, (float)(1 / Math.Sqrt(D))); }
        for (int way = 0; way < ways.Length; way++) { Go(way); acc.Synchronize(); }
        { long at = Stopwatch.GetTimestamp(); for (int i = 0; i < 5; i++) Go(0); acc.Synchronize(); often = Math.Clamp((int)(5000 / (Stopwatch.GetElapsedTime(at).TotalMicroseconds / 5)), 3, 100); }
        for (int round = 0; round < 7; round++) for (int way = 0; way < ways.Length; way++) { long at = Stopwatch.GetTimestamp(); for (int i = 0; i < often; i++) Go(way); acc.Synchronize(); times[way].Add(Stopwatch.GetElapsedTime(at).TotalMicroseconds / often); }
        Console.WriteLine($"{model,-20} {H,2}/{kvH,-2} heads of {D,-3} {R,4} rows behind {p,4}: " + string.Join(" | ", times.Select(t => t.Order().ElementAt(3)).Select(us => $"{us,6:F0} {macs / us,5:F1}")));
    }
}
