using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.Graph;
using SpawnDev.ILGPU.ML.Tensors;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.ML.Demo.Shared.UnitTests;

public abstract partial class MLTestBase
{
    /// <summary>
    /// A session's outputs go back to its pool with ReturnOutputs, and its buffers to the device with ReleaseWorkingMemory. Without the first every run leaks a set of outputs: SpawnScene lost the browser's GPU process at
    /// 7.4 GB (2026-09-23), 90 MB a pass on top of 3.9 GB the pool kept. y = x * w + w with m = x * w an output too, so two buffers a run.
    /// </summary>
    [TestMethod(Timeout = 120000)]
    public async Task Session_ReturnedOutputs_KeepThePoolFlat() => await RunTest(async accelerator =>
    {
        const int n = 1 << 14; var rnd = new Random(7); float[] R() => Enumerable.Range(0, n).Select(_ => (float)rnd.NextDouble() * 2 - 1).ToArray();
        float[] w = R(), x = R(); GraphValueInfo V(string name) => new() { Name = name, Shape = new[] { 1, n } };
        var graph = new ModelGraph
        {
            Name = "outputs", Inputs = { V("x") }, Outputs = { V("m"), V("y") }, Initializers = { ["w"] = new[] { 1, n } },
            Nodes = { new GraphNode { OpType = "Mul", Inputs = { "x", "w" }, Outputs = { "m" } }, new GraphNode { OpType = "Add", Inputs = { "m", "w" }, Outputs = { "y" } } },
        };
        using var weights = new BufferPool(accelerator);
        using var session = InferenceSession.Create(accelerator, graph, new Dictionary<string, Tensor> { ["w"] = weights.AllocatePermanent(w, new[] { 1, n }, "w") });
        using var input = accelerator.Allocate1D(x); using var host = accelerator.Allocate1D<float>(n);
        Task<Dictionary<string, Tensor>> Run() => session.RunAsync(new Dictionary<string, Tensor> { ["x"] = new Tensor(input.View, new[] { 1, n }) });
        async Task Check(Dictionary<string, Tensor> outputs, string when)
        {
            foreach (string name in new[] { "m", "y" })
            {
                await host.View.CopyFromAsync(outputs[name].Data.SubView(0, n)); await accelerator.SynchronizeAsync(); var got = await host.CopyToHostAsync<float>(0, n);
                for (int i = 0; i < n; i++) { float want = x[i] * w[i] + (name == "y" ? w[i] : 0f); if (!(MathF.Abs(got[i] - want) <= 1e-6f)) throw new Exception($"{when}: {name}[{i}] is {got[i]:R}, not {want:R}"); }
            }
        }
        var first = await Run(); await Check(first, "first run"); session.ReturnOutputs(first);
        int warm = session.Executor.AllocatedBufferCount; if (warm == 0) throw new Exception("the first run took nothing from the pool: this test would see no leak");
        // not returned they must cost buffers, or a flat count below would prove nothing
        var kept = new List<Dictionary<string, Tensor>>(); for (int i = 0; i < 4; i++) kept.Add(await Run());
        if (session.Executor.AllocatedBufferCount <= warm) throw new Exception($"four sets of outputs in use at once, and still {warm} buffers");
        foreach (var o in kept) session.ReturnOutputs(o);
        int settled = session.Executor.AllocatedBufferCount;
        for (int i = 0; i < 8; i++)
        {
            var o = await Run(); await Check(o, $"run {i} with returned outputs"); session.ReturnOutputs(o);
            if (session.Executor.AllocatedBufferCount != settled) throw new Exception($"run {i}: {session.Executor.AllocatedBufferCount} buffers, {settled} before");
        }
        // returned twice: the buffer is in the pool once, so the next run's two outputs do not share it
        var twice = await Run(); session.ReturnOutputs(twice); session.ReturnOutputs(twice); var after = await Run(); await Check(after, "after outputs were returned twice"); session.ReturnOutputs(after);

        long free = session.PooledFreeBytes; if (free < 2L * n * sizeof(float)) throw new Exception($"two returned outputs, but {free} free bytes in the pool");
        long released = session.ReleaseWorkingMemory(); if (released != free || session.PooledFreeBytes != 0) throw new Exception($"released {released} of {free} bytes, {session.PooledFreeBytes} left");
        var again = await Run(); await Check(again, "after the memory was released"); session.ReturnOutputs(again);
    });

    /// <summary>
    /// The scratch kernels keep between runs goes back with ReleaseWorkingMemory as the pool does, and nothing is left after Dispose: attention's split or padded keys and values, its chunks' results, WebGL's scores, a
    /// convolution's channels-last copies. The next run gives the bits of the one before. While a captured graph holds the session's buffers nothing may go. Until 2026-12-22 attention's part, hundreds of MB for a long
    /// sequence, stayed until the garbage collector came by.
    /// </summary>
    [TestMethod(Timeout = 300000)]
    public async Task Session_ReleaseWorkingMemory_FreesTheKernelsScratch() => await RunTest(async accelerator =>
    {
        const int heads = 2, keys = 300; const long little = 64 << 10; var wrong = new List<string>(); var notes = new List<string>(); var rnd = new Random(11);
        System.Text.Json.JsonElement J<T>(T v) => System.Text.Json.JsonSerializer.SerializeToElement(v);
        async Task Check(string what, string op, int[][] shapes, int[] outShape, Dictionary<string, System.Text.Json.JsonElement> attributes)
        {
            string[] names = shapes.Select((_, i) => $"in{i}").ToArray();
            var graph = new ModelGraph
            {
                Name = "scratch", Outputs = { new GraphValueInfo { Name = "o", Shape = outShape } }, Nodes = { new GraphNode { OpType = op, Inputs = names.ToList(), Outputs = { "o" }, Attributes = attributes } },
            };
            for (int i = 0; i < names.Length; i++) graph.Inputs.Add(new GraphValueInfo { Name = names[i], Shape = shapes[i] });
            var data = shapes.Select(s => accelerator.Allocate1D(Enumerable.Range(0, s.Aggregate(1, (a, b) => a * b)).Select(_ => (float)rnd.NextDouble() * 2 - 1).ToArray())).ToArray(); int size = outShape.Aggregate(1, (a, b) => a * b);
            try
            {
                await accelerator.SynchronizeAsync(); long before = accelerator.AllocatedDeviceBytes; async Task<long> Now() { await accelerator.SynchronizeAsync(); return accelerator.AllocatedDeviceBytes - before; }
                using (var session = InferenceSession.Create(accelerator, graph, new Dictionary<string, Tensor>()))
                {
                    async Task<float[]> Run()
                    {
                        var o = await session.RunAsync(names.Select((n, i) => (n, i)).ToDictionary(x => x.n, x => new Tensor(data[x.i].View, shapes[x.i]))); await accelerator.SynchronizeAsync();
                        var got = await o["o"].Data.SubView(0, size).CopyToHostAsync(); session.ReturnOutputs(o); return got;
                    }
                    var first = await Run(); long used = await Now(), pool = session.PooledFreeBytes;
                    using (session.PinPools()) { long freed = session.ReleaseWorkingMemory(); if (freed != 0 || await Now() != used) wrong.Add($"{what}: {freed} bytes were freed under a captured graph"); }
                    long released = session.ReleaseWorkingMemory(), kept = await Now(); notes.Add($"{what}: pool {pool >> 10} KB, kernels {(released - pool) >> 10} KB, kept {kept}");
                    if (kept > little) wrong.Add($"{what}: {kept} of {used} bytes stay after ReleaseWorkingMemory: {NewBuffers(session, new())}");
                    if (!(await Run()).AsSpan().SequenceEqual(first)) wrong.Add($"{what}: another result after the memory was released");
                }
                long left = await Now(); if (left > little) wrong.Add($"{what}: {left} bytes stay after Dispose");
            }
            finally { foreach (var b in data) b.Dispose(); }
        }
        bool? prompts = Kernels.FusedAttentionKernel.EnableSplitKeysPrompts;
        try
        {
            Kernels.FusedAttentionKernel.EnableSplitKeysPrompts = true;     // the split-keys kernels for heads that have no tiled ones, however short the sequence
            foreach (int width in new[] { 40, 48, 72, 128 })
                await Check($"attention, heads of {width}", "FusedAttention", new[] { new[] { heads, keys, width }, new[] { heads, keys, width }, new[] { heads, keys, width } }, new[] { heads, keys, width }, new() { ["causal"] = J(0) });
        }
        finally { Kernels.FusedAttentionKernel.EnableSplitKeysPrompts = prompts; }
        await Check("convolution", "Conv", new[] { new[] { 1, 32, 48, 48 }, new[] { 32, 32, 5, 5 } }, new[] { 1, 32, 48, 48 }, new() { ["kernel_shape"] = J(new[] { 5, 5 }), ["pads"] = J(new[] { 2, 2, 2, 2 }), ["strides"] = J(new[] { 1, 1 }) });
        // K split over groups: 64 x 600 x 576 has few tiles and a long K. On CUDA the tensor cores take it, the kernels without them are asked for on their own.
        int[][] linear = { new[] { 64, 600 }, new[] { 600, 576 }, new[] { 576 } }; var relu = new Dictionary<string, System.Text.Json.JsonElement> { ["activation"] = J("relu") };
        await Check("linear", "FusedLinear", linear, new[] { 64, 576 }, relu);
        if (accelerator.AcceleratorType == AcceleratorType.Cuda) { using var _ = PinSimtGemm(); await Check("linear without tensor cores", "FusedLinear", linear, new[] { 64, 576 }, relu); }
        Console.WriteLine($"[scratch] {accelerator.AcceleratorType}: {string.Join("; ", notes)}");
        if (wrong.Count > 0) throw new Exception(string.Join("; ", wrong));
    });

    /// <summary>The same for a model with quantized weights: the packed activations, partial sums and parameter buffers of its products go back to the device with the working memory, and the next run gives the same logits.</summary>
    [TestMethod(Timeout = 120000)]
    public async Task Session_ReleaseWorkingMemory_FreesTheQuantizedScratch() => await RunTest(async accelerator =>
    {
        // the CPU accelerator needs over 300 s for the larger case
        bool few = accelerator.AcceleratorType == AcceleratorType.CPU; int vocab = few ? 32 : 512, tokens = few ? 3 : 24; var rnd = new Random(4); using var ids = accelerator.Allocate1D(Enumerable.Range(0, tokens).Select(_ => (float)rnd.Next(vocab)).ToArray());
        using var session = InferenceSession.CreateFromGGUF(accelerator, BuildTinyQuantizedLlamaGGUF(256, vocab, 320, 64, new Random(3)));
        async Task<float[]> Run()
        {
            var o = await session.RunAsync(new Dictionary<string, Tensor> { ["input_ids"] = new Tensor(ids.View, new[] { 1, tokens }, "input_ids") }); await accelerator.SynchronizeAsync();
            var logits = o.Values.First(); var got = await logits.Data.SubView(0, logits.ElementCount).CopyToHostAsync(); session.ReturnOutputs(o); return got;
        }
        await accelerator.SynchronizeAsync(); long loaded = accelerator.AllocatedDeviceBytes; var had = HeldBuffers(session).Select(b => b.Buffer).ToHashSet();
        var first = await Run(); await accelerator.SynchronizeAsync();
        // what the quantized products hold for themselves; without packed activations (no subgroups) that is only their parameters, too little for the count of bytes below
        List<string> Own() => HeldBuffers(session).Where(b => !had.Contains(b.Buffer) && b.Path.Contains("FusedDequant")).Select(b => $"{b.Path}: {b.Buffer.LengthInBytes}").ToList();
        if (Own().Count == 0) throw new Exception("the quantized products hold no buffer after a run: this tests nothing");
        long used = accelerator.AllocatedDeviceBytes - loaded, pool = session.PooledFreeBytes, released = session.ReleaseWorkingMemory();
        await accelerator.SynchronizeAsync(); long kept = accelerator.AllocatedDeviceBytes - loaded; Console.WriteLine($"[scratch] {accelerator.AcceleratorType}: quantized model: pool {pool >> 10} KB, kernels {(released - pool) >> 10} KB, kept {kept}");
        if (kept > 64 << 10) throw new Exception($"{kept} of {used} bytes stay after ReleaseWorkingMemory: {NewBuffers(session, had)}");
        if (Own() is { Count: > 0 } own) throw new Exception($"after ReleaseWorkingMemory the quantized products still hold {string.Join(", ", own)}");
        if (!(await Run()).AsSpan().SequenceEqual(first)) throw new Exception("other logits after the memory was released");
    });
}
