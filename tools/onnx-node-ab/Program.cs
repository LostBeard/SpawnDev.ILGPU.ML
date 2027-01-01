// Node-by-node A/B of an ONNX graph against onnxruntime: which node is the FIRST to go wrong.
//
//   dotnet run --project tools/onnx-node-ab -c Release -- <model.onnx> <dir with <input>.npy files> <out.json>
//   env ONNX_AB_DEVICE=cpu|cuda|opencl (default cpu: the debug backend)
//
// Loads the model with optimization OFF (so every ONNX node keeps its own output name; external data from <model>.onnx_data when present),
// feeds each graph input from <dir>/<name>.npy (float32 / int64 / bool), and records every node output's shape and first 64 values through
// GraphExecutor.CapturedOutputs / CapturedNodeInfo. Pair it with a python dump of onnxruntime's intermediates (every node output added as a graph
// output) and compare.py beside this file. Written 2026-12-01 for SAM 2's prompt decoder (zero-size tensors on the no-box path).
using System.Text.Json;
using ILGPU;
using ILGPU.Runtime;
using ILGPU.Runtime.CPU;
using SpawnDev.ILGPU;
using SpawnDev.ILGPU.ML;
using SpawnDev.ILGPU.ML.Graph;
using SpawnDev.ILGPU.ML.Tensors;

if (args.Length < 3) { Console.Error.WriteLine("usage: <model.onnx> <npy dir> <out.json>"); return 2; }
string modelPath = args[0], npyDir = args[1], outPath = args[2];
var device = (Environment.GetEnvironmentVariable("ONNX_AB_DEVICE") ?? "cpu").ToLowerInvariant();

Accelerator accelerator;
if (device == "cpu")
{
    var cpuContext = MLContext.CreatePlainCpuContext();   // the plain interpreting CPU accelerator, as the CPU test lane uses
    accelerator = cpuContext.CreateCPUAccelerator(0);
}
else
{
    var builder = MLContext.Create();
    await builder.AllAcceleratorsAsync();
    var context = builder.ToContext();
    var want = device == "cuda" ? AcceleratorType.Cuda : AcceleratorType.OpenCL;
    var dev = context.Devices.FirstOrDefault(d => d.AcceleratorType == want) ?? throw new Exception($"no {want} device");
    accelerator = dev.CreateAccelerator(context);
}
Console.WriteLine($"device   : {accelerator.AcceleratorType} {accelerator.Name}");

await using var graph = File.OpenRead(modelPath);
var dataPath = modelPath + "_data";
await using var data = File.Exists(dataPath) ? File.OpenRead(dataPath) : null;
// ONNX_AB_OPT=1: load as an application does (optimizer ON) - to reproduce a failure, not to compare nodes (fused nodes lose their ONNX names)
bool opt = Environment.GetEnvironmentVariable("ONNX_AB_OPT") == "1";
using var session = await InferenceSession.CreateFromStreamAsync(accelerator, graph, enableOptimization: opt, externalDataStream: data);
Console.WriteLine($"session  : {session.NodeCount} nodes, inputs [{string.Join(", ", session.InputNames)}]");

var feeds = new Dictionary<string, Tensor>();
var buffers = new List<IDisposable>();
foreach (var name in session.InputNames)
{
    var path = Path.Combine(npyDir, name + ".npy");
    if (!File.Exists(path)) { Console.WriteLine($"input    : {name} has no .npy, skipped"); continue; }
    var (shape, values) = ReadNpy(path);
    var buf = accelerator.Allocate1D<float>(Math.Max(1, values.Length));
    if (values.Length > 0) buf.View.SubView(0, values.Length).CopyFromCPU(values);
    buffers.Add(buf);
    feeds[name] = new Tensor(buf.View, shape);
    Console.WriteLine($"input    : {name} [{string.Join(",", shape)}]");
}

GraphExecutor.CapturedOutputs = new Dictionary<string, float[]>();
GraphExecutor.CapturedNodeInfo = new Dictionary<string, string>();
GraphExecutor.CaptureMaxElements = int.Parse(Environment.GetEnvironmentVariable("ONNX_AB_MOST") ?? "64");      // values of each output; a whole sequence shows what its first 64 (the first token) cannot
string? error = null;
try { await session.RunAsync(feeds); }
catch (Exception ex) { error = ex.ToString(); Console.WriteLine($"run FAILED: {ex.GetType().Name}: {ex.Message.Split('\n')[0]}"); }
var result = new Dictionary<string, object?>
{
    ["error"] = error,
    ["values"] = GraphExecutor.CapturedOutputs.ToDictionary(kv => kv.Key, kv => (object)kv.Value),
    ["info"] = GraphExecutor.CapturedNodeInfo,
};
// NaN / Infinity are real values in a broken run: write them, do not die on them
File.WriteAllText(outPath, JsonSerializer.Serialize(result, new JsonSerializerOptions { NumberHandling = System.Text.Json.Serialization.JsonNumberHandling.AllowNamedFloatingPointLiterals }));
Console.WriteLine($"captured : {GraphExecutor.CapturedOutputs.Count} node outputs -> {outPath}");
foreach (var b in buffers) b.Dispose();
return 0;

// A .npy reader for the dtypes a model input uses (float32, int64, int32, bool); returns the shape and the values as float32.
static (int[] Shape, float[] Values) ReadNpy(string path)
{
    var bytes = File.ReadAllBytes(path);
    int headerLen = bytes[6] == 1 ? BitConverter.ToUInt16(bytes, 8) : (int)BitConverter.ToUInt32(bytes, 8);
    int start = bytes[6] == 1 ? 10 : 12;
    var header = System.Text.Encoding.ASCII.GetString(bytes, start, headerLen);
    string descr = System.Text.RegularExpressions.Regex.Match(header, "'descr':\\s*'([^']+)'").Groups[1].Value;
    var shapeText = System.Text.RegularExpressions.Regex.Match(header, "'shape':\\s*\\(([^)]*)\\)").Groups[1].Value;
    var shape = shapeText.Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries).Select(int.Parse).ToArray();
    int n = shape.Aggregate(1, (a, b) => a * b);
    int off = start + headerLen;
    var v = new float[n];
    for (int i = 0; i < n; i++)
        v[i] = descr switch
        {
            "<f4" => BitConverter.ToSingle(bytes, off + 4 * i),
            "<i8" => BitConverter.ToInt64(bytes, off + 8 * i),
            "<i4" => BitConverter.ToInt32(bytes, off + 4 * i),
            "|b1" => bytes[off + i],
            _ => throw new NotSupportedException($"{path}: dtype {descr}"),
        };
    return (shape.Length == 0 ? new[] { 1 } : shape, v);
}
