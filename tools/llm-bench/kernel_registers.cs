#:project ../../SpawnDev.ILGPU.ML/SpawnDev.ILGPU.ML.csproj
#:property PublishAot=false
// What CUDA kernels take of a core: registers a thread, shared memory, code, by NVIDIA's own compiler (ptxas -v). A core has 65,536 registers and room for about 100 KB of shared memory: two groups at a time, which hide each other's waits,
// need 2 x threads x registers and 2 x shared memory within that.
//   dotnet run tools/llm-bench/kernel_registers.cs -c Release <folder for .ptx> <Type.Method:threads>...        e.g. MmaS8Gemm.S16Q4KDirect:256 MmaPacked.Q6K:128        env PTXAS, GPU (sm_89)
using ILGPU; using ILGPU.Backends; using ILGPU.Backends.EntryPoints; using ILGPU.Backends.PTX; using ILGPU.Runtime; using ILGPU.Runtime.Cuda; using SpawnDev.ILGPU.ML; using System.Diagnostics; using System.Reflection; using System.Text.RegularExpressions;
using var context = MLContext.Create().ToContext(); using var acc = context.GetCudaDevices()[0].CreateAccelerator(context); string folder = args[0], ptxas = Environment.GetEnvironmentVariable("PTXAS") ?? @"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.2\bin\ptxas.exe", gpu = Environment.GetEnvironmentVariable("GPU") ?? "sm_89";
Directory.CreateDirectory(folder); var backend = (Backend)typeof(Accelerator).GetProperty("Backend", BindingFlags.NonPublic | BindingFlags.Instance)!.GetValue(acc)!;
foreach (string spec in args.Skip(1))
{
    string[] what = spec.Split(':'), name = what[0].Split('.'); int threads = int.Parse(what[1]);
    var type = new[] { typeof(MLContext).Assembly, Assembly.Load("SpawnDev.ILGPU.ML.Kernels") }.SelectMany(a => a.GetTypes()).First(t => t.Name == name[0]);
    var method = type.GetMethod(name[1], BindingFlags.Static | BindingFlags.Public | BindingFlags.NonPublic) ?? throw new Exception($"no {spec}"); if (method.IsGenericMethodDefinition) method = method.MakeGenericMethod(typeof(MLContext).Assembly.GetTypes().Concat(type.Assembly.GetTypes()).First(t => t.Name == "Silu"));
    var kernel = (PTXCompiledKernel)backend.Compile(EntryPointDescription.FromExplicitlyGroupedKernel(method), KernelSpecialization.Empty); string ptx = Path.Combine(folder, name[1] + ".ptx"); File.WriteAllText(ptx, kernel.PTXAssembly);
    var run = Process.Start(new ProcessStartInfo(ptxas, $"-v -m64 --gpu-name {gpu} \"{ptx}\" -o \"{Path.ChangeExtension(ptx, ".cubin")}\"") { RedirectStandardError = true, RedirectStandardOutput = true })!; string said = run.StandardError.ReadToEnd() + run.StandardOutput.ReadToEnd(); run.WaitForExit();
    var regs = Regex.Matches(said, @"Used (\d+) (?:gpr )?registers"); int most = regs.Count == 0 ? 0 : regs.Max(m => int.Parse(m.Groups[1].Value)); var shared = Regex.Matches(said, @"(\d+) bytes smem"); int smem = shared.Count == 0 ? 0 : shared.Max(m => int.Parse(m.Groups[1].Value));
    int byRegs = most == 0 ? 0 : 65536 / (threads * ((most + 7) / 8 * 8)), bySmem = smem == 0 ? 0 : 102400 / smem;
    Console.WriteLine($"{spec,-36} {most,4} registers, {smem,6} bytes shared: {byRegs} groups on a core by registers, {bySmem} by shared memory" + (run.ExitCode == 0 ? "" : $"\n{said}"));
}
