#:project ../../SpawnDev.ILGPU.ML/SpawnDev.ILGPU.ML.csproj
#:property PublishAot=false
// Offline WGSL of one static kernel method of an ML type (no device, no browser), to validate with naga:
//   dotnet run dump_wgsl.cs -c Release -- <TypeName> <MethodName> <groupSize> out.wgsl [half|float]     (TypeName: e.g. SpawnDev.ILGPU.ML.Pipelines.GgufBatchDecoder;
//   the fifth argument instantiates a generic kernel over ILGPU.Half or float; more arguments name nested types for further type parameters)
using ILGPU.Runtime;
using SpawnDev.ILGPU;
using System.Reflection;

var type = typeof(SpawnDev.ILGPU.ML.Pipelines.GgufBatchDecoder).Assembly.GetType(args[0]) ?? throw new Exception($"no type {args[0]}");
var method = type.GetMethod(args[1], BindingFlags.NonPublic | BindingFlags.Public | BindingFlags.Static) ?? throw new Exception($"no method {args[1]}");
if (method.IsGenericMethodDefinition)
{
    // first type argument: half | float | a nested type of TypeName (e.g. Bf16 for PromptAttention); further ones by nested type name of TypeName (e.g. Gqa2 for GgufBatchDecoder+Gqa2)
    var targs = new List<Type> { args.Length > 4 && args[4] == "float" ? typeof(float) : args.Length > 4 && type.GetNestedType(args[4], BindingFlags.NonPublic | BindingFlags.Public) is { } own ? own : typeof(global::ILGPU.Half) };
    for (int i = 5; i < args.Length && targs.Count < method.GetGenericArguments().Length; i++)
        targs.Add(type.GetNestedType(args[i], BindingFlags.NonPublic | BindingFlags.Public) ?? throw new Exception($"no nested type {args[i]} in {type}"));
    method = method.MakeGenericMethod(targs.ToArray());
}
// what Chrome has besides the preset; WGSL_PACKED=0 for the sums a browser without packed dot products gets
if (Environment.GetEnvironmentVariable("WGSL_PACKED") != "0") ((ISet<string>)CapabilityProfiles.WebGPUFull.EnabledFeatures).Add("wgsl:packed_4x8_integer_dot_product");
var g = ShaderCompiler.Generate(method, CapabilityProfiles.WebGPUFull, new KernelSpecialization(int.Parse(args[2]), null));
File.WriteAllText(args[3], g.Source);
Console.WriteLine($"{args[1]}: {g.Source.Length} chars -> {args[3]}");
